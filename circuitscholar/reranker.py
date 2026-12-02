"""Rerank hybrid chunks using a pinned, two-layer cross-encoder on CPU."""

import math
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from .chunking import TOKENIZER_SHA256
from .hybrid import HybridRetriever
from .search import validate_query
from .vector_store import file_sha256, validate_top_k

MODEL_ID = "cross-encoder/ms-marco-TinyBERT-L2-v2"
REVISION = "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc"
WEIGHTS_SHA256 = "a0e7364ddf91ff7028f1102e1b91ac7a72e3db4061241bd84efe45c72c9af03a"
DEFAULT_RERANKER = Path("artifacts/models/ms-marco-TinyBERT-L2-v2")
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "vocab.txt", "special_tokens_map.json")
MAX_LENGTH = 512
BATCH_SIZE = 8
RERANK_LIMIT = 15


def download_reranker(folder: Path) -> float:
    from huggingface_hub import snapshot_download

    start = perf_counter()
    snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=folder,
                      allow_patterns=list(MODEL_FILES))
    return perf_counter() - start


class TinyBERTReranker:
    def __init__(self, folder: Path, threads: int = 4, batch_size: int = BATCH_SIZE):
        validate_top_k(threads)
        validate_top_k(batch_size)
        missing = [name for name in MODEL_FILES if not (folder / name).is_file()]
        if missing:
            raise ValueError(f"Missing reranker files: {', '.join(missing)}. "
                             "Run compare_reranking --download-reranker.")
        if (file_sha256(folder / "model.safetensors") != WEIGHTS_SHA256
                or file_sha256(folder / "tokenizer.json") != TOKENIZER_SHA256):
            raise ValueError("Reranker weights or tokenizer differ from the pinned snapshot")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        ).to("cpu").eval()
        self.batch_size = batch_size
        if self.model.config.num_labels != 1 or self.model.config.max_position_embeddings < MAX_LENGTH:
            raise ValueError("Unexpected cross-encoder configuration")

    def score(self, query: str, passages: list[str]) -> list[float]:
        import torch

        validate_query(query)
        query = query.strip()
        query_tokens = self.tokenizer(query, add_special_tokens=False, return_attention_mask=False)
        if len(query_tokens["input_ids"]) + self.tokenizer.num_special_tokens_to_add(pair=True) >= MAX_LENGTH:
            raise ValueError("Query is too long for the cross-encoder to retain a passage")
        scores = []
        with torch.inference_mode():
            for start in range(0, len(passages), self.batch_size):
                batch = passages[start:start + self.batch_size]
                features = self.tokenizer([query] * len(batch), batch, padding=True,
                                          truncation="only_second", max_length=MAX_LENGTH,
                                          return_tensors="pt")
                scores.extend(self.model(**features).logits[:, 0].tolist())
        return scores


def rerank_candidates(query: str, candidates: list[dict], score: Callable,
                      top_k: int = 5) -> list[dict]:
    validate_query(query)
    validate_top_k(top_k)
    if not candidates:
        return []
    scores = list(score(query.strip(), [chunk["text"] for chunk in candidates]))
    if len(scores) != len(candidates) or not all(math.isfinite(value) for value in scores):
        raise ValueError("Expected one finite cross-encoder score per candidate")
    # Stable sort keeps the original RRF order for equal cross-encoder scores.
    ordered = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
    return [{**chunk, "rrf_score": chunk["score"], "score": float(value)}
            for chunk, value in ordered[:top_k]]


class RerankedRetriever:
    def __init__(self, hybrid: HybridRetriever, score: Callable):
        self.hybrid = hybrid
        self.score = score

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        validate_top_k(top_k)
        if top_k > RERANK_LIMIT:
            raise ValueError(f"Reranked search returns at most {RERANK_LIMIT} chunks")
        candidates = self.hybrid.search(query, RERANK_LIMIT)
        return rerank_candidates(query, candidates, self.score, top_k)
