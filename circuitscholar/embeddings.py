"""Pinned BGE passage and query embeddings on CPU."""

import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .chunking import MODEL_LIMIT, TOKENIZER_SHA256, load_tokenizer

MODEL_ID = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DIMENSIONS = 384
WEIGHTS_SHA256 = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_MODEL = Path("artifacts/models/bge-small-en-v1.5")
INGESTION_TOKENIZER = Path("artifacts/ingestion/bge-tokenizer.json")
MODEL_FILES = (
    "model.safetensors", "config.json", "modules.json", "sentence_bert_config.json",
    "config_sentence_transformers.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.txt", "1_Pooling/config.json",
)


def validate_embeddings(vectors: np.ndarray, count: int) -> None:
    if vectors.shape != (count, DIMENSIONS) or vectors.dtype != np.float32:
        raise ValueError(f"Expected {count} float32 vectors of dimension {DIMENSIONS}; got "
                         f"{vectors.shape} ({vectors.dtype})")
    if not np.isfinite(vectors).all():
        raise ValueError("Embedding contains non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0) or not np.allclose(norms, 1, atol=1e-5, rtol=0):
        raise ValueError("Embedding contains zero-norm or unnormalized vectors")


class BGEEmbedder:
    def __init__(self, model_dir: Path, threads: int = 4):
        if threads < 1:
            raise ValueError("CPU thread count must be positive")
        missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
        if missing:
            raise ValueError(f"Model files missing at {model_dir}: {', '.join(missing)}. "
                             "Run build_index --download-model.")
        self.reference_tokenizer = load_tokenizer(model_dir / "tokenizer.json")
        with (model_dir / "model.safetensors").open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHTS_SHA256:
                raise ValueError("Model weights differ from the pinned BGE snapshot")
        from sentence_transformers import SentenceTransformer
        import torch

        torch.set_num_threads(threads)
        self.model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True,
                                         model_kwargs={"use_safetensors": True})
        self.tokenizer = self.model.tokenizer
        if (self.model.get_sentence_embedding_dimension() != DIMENSIONS
                or self.model.max_seq_length != MODEL_LIMIT):
            raise ValueError("Model dimension or sequence length differs from the pinned BGE configuration")

    def verify_tokenizer(self, chunks: list[dict], ingestion_tokenizer: Path) -> None:
        reference = load_tokenizer(ingestion_tokenizer)
        for offset in range(0, len(chunks), 64):
            batch = chunks[offset:offset + 64]
            texts = [chunk["text"].strip() for chunk in batch]
            expected = reference.encode_batch(texts)
            actual = self.tokenizer(texts, truncation=False, padding=False)["input_ids"]
            for chunk, encoding, ids in zip(batch, expected, actual, strict=True):
                if ids != encoding.ids or len(ids) != chunk["token_count"] or len(ids) > MODEL_LIMIT:
                    raise ValueError(f"Incompatible tokenization for chunk {chunk['chunk_id']}")

    def _encode(self, texts: list[str], batch_size: int, progress: bool = False) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=batch_size, precision="float32",
                                    convert_to_numpy=True, normalize_embeddings=True,
                                    show_progress_bar=progress, prompt="")
        validate_embeddings(vectors, len(texts))
        return np.ascontiguousarray(vectors)

    def passages(self, chunks: list[dict], batch_size: int,
                 ingestion_tokenizer: Path = INGESTION_TOKENIZER) -> np.ndarray:
        if batch_size < 1 or not chunks:
            raise ValueError("Passages and a positive batch size are required")
        self.verify_tokenizer(chunks, ingestion_tokenizer)
        return self._encode([chunk["text"] for chunk in chunks], batch_size, progress=True)

    def query(self, query: str) -> np.ndarray:
        if not query.strip():
            raise ValueError("Query must contain text")
        text = QUERY_PREFIX + query.strip()
        if len(self.reference_tokenizer.encode(text).ids) > MODEL_LIMIT:
            raise ValueError("Query exceeds 512 tokens including instruction and special tokens")
        return self._encode([text], 1)

    def evidence_similarity(self, question: str, excerpts: list[str]) -> list[float]:
        vector = self.query(question)[0]
        return (self._encode(excerpts, 16) @ vector).tolist()


def embedding_config() -> dict:
    return {
        "model_id": MODEL_ID, "revision": REVISION, "dimensions": DIMENSIONS, "device": "cpu",
        "precision": "float32", "normalized": True, "max_tokens": MODEL_LIMIT,
        "tokenizer_sha256": TOKENIZER_SHA256, "weights_sha256": WEIGHTS_SHA256,
        "query_instruction": QUERY_PREFIX,
        "sentence_transformers": version("sentence-transformers"), "torch": version("torch"),
        "transformers": version("transformers"),
    }
