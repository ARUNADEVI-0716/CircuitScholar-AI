"""Local Qwen selector for constrained extractive answers."""

from pathlib import Path
from time import perf_counter

from .vector_store import file_sha256

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_GENERATOR = Path("artifacts/models/Qwen2.5-0.5B-Instruct")
MODEL_FILES = ("config.json", "generation_config.json", "merges.txt", "model.safetensors",
               "tokenizer.json", "tokenizer_config.json", "vocab.json")
MAX_PROMPT_TOKENS = 4096
WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def download_generator(folder: Path) -> float:
    from huggingface_hub import snapshot_download

    start = perf_counter()
    snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=folder,
                      allow_patterns=list(MODEL_FILES))
    return perf_counter() - start


class LocalGenerator:
    def __init__(self, folder: Path, threads: int = 4):
        if threads < 1:
            raise ValueError("CPU thread count must be positive")
        missing = [name for name in MODEL_FILES if not (folder / name).is_file()]
        if missing:
            raise ValueError(f"Generator files missing: {', '.join(missing)}. "
                             "Run evaluate_answers --download-generator.")
        if (file_sha256(folder / "model.safetensors") != WEIGHTS_SHA256
                or file_sha256(folder / "tokenizer.json") != TOKENIZER_SHA256):
            raise ValueError("Generator weights or tokenizer differ from the pinned snapshot")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, dtype=torch.float32
        ).to("cpu").eval()

    def choose(self, system: str, data: str, labels: tuple[str, ...]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": data}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        if prompt["input_ids"].shape[-1] > MAX_PROMPT_TOKENS:
            return labels[0]
        with torch.inference_mode():
            logits = self.model(**prompt, use_cache=False, logits_to_keep=1).logits[0, -1]
        scores = []
        for label in labels:
            variants = [self.tokenizer.encode(prefix + label, add_special_tokens=False)
                        for prefix in ("", " ")]
            ids = list(dict.fromkeys(tokens[0] for tokens in variants if len(tokens) == 1))
            if not ids:
                raise ValueError(f"Unsupported selection label {label!r}")
            scores.append(torch.logsumexp(logits[ids], dim=0))
        scores = torch.stack(scores)
        return labels[int(scores.argmax())] if torch.isfinite(scores).all() else labels[0]
