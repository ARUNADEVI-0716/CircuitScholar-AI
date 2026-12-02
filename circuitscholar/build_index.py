"""Create or reuse the local BGE and FAISS vector index."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .embeddings import (
    DEFAULT_MODEL, INGESTION_TOKENIZER, MODEL_FILES, MODEL_ID, REVISION, BGEEmbedder,
)
from .vector_store import DEFAULT_CHUNKS, DEFAULT_INDEX, load_chunks, load_embedding_cache, load_index, save_index


def download_model(folder: Path) -> float:
    from huggingface_hub import snapshot_download

    start = perf_counter()
    snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=folder,
                      allow_patterns=list(MODEL_FILES))
    return round(perf_counter() - start, 3)


def build(dataset: Path, output: Path, model_dir: Path, tokenizer: Path,
          batch_size: int, threads: int, fetch: bool, force: bool) -> tuple[dict, str]:
    if batch_size < 1 or threads < 1:
        raise ValueError("Batch size and CPU thread count must be positive")
    download_seconds = download_model(model_dir) if fetch else None
    chunks, fingerprint = load_chunks(dataset)
    if not force:
        try:
            return load_index(output, dataset).manifest, "reused_index"
        except (FileNotFoundError, ValueError):
            pass
        try:
            manifest, vectors = load_embedding_cache(output, chunks, fingerprint)
        except (FileNotFoundError, ValueError):
            pass
        else:
            return save_index(output, chunks, fingerprint, vectors, manifest["build"]), "reused_embeddings"

    start = perf_counter()
    embedder = BGEEmbedder(model_dir, threads)
    load_seconds = perf_counter() - start
    start = perf_counter()
    vectors = embedder.passages(chunks, batch_size, tokenizer)
    details = {"batch_size": batch_size, "cpu_threads": threads,
               "model_load_seconds": round(load_seconds, 3),
               "download_seconds": download_seconds,
               "embedding_seconds_including_tokenizer_check": round(perf_counter() - start, 3)}
    return save_index(output, chunks, fingerprint, vectors, details), "built"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", type=Path, default=INGESTION_TOKENIZER)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        manifest, status = build(args.chunks, args.output, args.model_dir, args.tokenizer,
                                 args.batch_size, args.threads, args.download_model, args.force)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Index build failed: {exc}\n")
    print(json.dumps({"status": status, "embeddings": len(manifest["chunk_ids"]),
                      **{key: manifest[key] for key in ("dataset_sha256", "embedding", "build", "files")}},
                     indent=2))


if __name__ == "__main__":
    main()
