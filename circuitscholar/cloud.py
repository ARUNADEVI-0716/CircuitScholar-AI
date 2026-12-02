"""Provision a reproducible, text-only knowledge base on ephemeral cloud storage."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from urllib.request import urlopen

from .application import ResourceError, Resources, get_application
from .build_index import build, download_model
from .chunking import TOKENIZER_SHA256, ChunkSettings
from .embeddings import MODEL_FILES as BGE_FILES, WEIGHTS_SHA256 as BGE_SHA
from .ingest import run
from .pdf_extraction import BOOKS
from .process_memory import memory_bytes
from .reranker import MODEL_FILES as RERANKER_FILES, WEIGHTS_SHA256 as RERANKER_SHA, download_reranker
from .vector_store import file_sha256, load_index

AUTHOR = "https://dissidents.com"
BOOK_SOURCES = {
    "fiore-dc": ("DCElectricalCircuitAnalysis.pdf",
                 "02fd707ef19d58d56bda0e7d413dbcef12db68ef6752ce825b5b7a5a596da6e6"),
    "fiore-semiconductor": ("SemiconductorDevices.pdf",
                            "92b35dd15db40f508f4ba7507d82c78b5e976742c49d693186bd5270efa43c38"),
}
DATASET_SHA256 = "92afc35d363d9212323819989285037e8294312f11a10ffbc8a26593995b2877"
LOGGER = logging.getLogger(__name__)
_lock = Lock()
_application = None


def download_book(url: str, destination: Path, expected_sha256: str) -> None:
    limit = 20 * 1024 * 1024
    with urlopen(url, timeout=45) as response, destination.open("wb") as output:
        remaining = limit
        while block := response.read(64 * 1024):
            remaining -= len(block)
            if remaining < 0:
                raise ValueError("Author PDF exceeded the download size limit")
            output.write(block)
    if file_sha256(destination) != expected_sha256:
        raise ValueError(f"Author PDF changed: {destination.name}. Check the pinned edition.")


def ensure_model(folder, files, digest, download) -> None:
    checksums = {"model.safetensors": digest, "tokenizer.json": TOKENIZER_SHA256}

    def valid():
        return (all((folder / name).is_file() for name in files)
                and all(file_sha256(folder / name) == sha for name, sha in checksums.items()))

    if not valid():
        for name, sha in checksums.items():
            path = folder / name
            if path.is_file() and file_sha256(path) != sha:
                path.unlink()
        download(folder)
    if not valid():
        raise ValueError(f"Local snapshot failed verification: {folder.name}")


def provision(root: Path) -> Resources:
    root.mkdir(parents=True, exist_ok=True)
    config = Resources(chunks=root / "processed/chunks.jsonl", index=root / "index",
                       model_dir=root / "bge", reranker_dir=root / "tinybert", threads=2)
    ensure_model(config.model_dir, BGE_FILES, BGE_SHA, download_model)
    ensure_model(config.reranker_dir, RERANKER_FILES, RERANKER_SHA, download_reranker)
    tokenizer = config.model_dir / "tokenizer.json"

    if not config.chunks.is_file() or file_sha256(config.chunks) != DATASET_SHA256:
        with TemporaryDirectory(dir=root) as folder:
            source = Path(folder)
            for book in BOOKS:
                name, digest = BOOK_SOURCES[book.book_id]
                download_book(f"{AUTHOR}/resources/{name}", source / book.source_filename, digest)
            processed = source / "processed"
            run(source, processed, source / "audit", tokenizer, ChunkSettings())
            chunks = processed / "chunks.jsonl"
            if file_sha256(chunks) != DATASET_SHA256:
                raise ValueError("Generated chunks differ from the validated corpus")
            config.chunks.parent.mkdir(parents=True, exist_ok=True)
            chunks.replace(config.chunks)
    build(config.chunks, config.index, config.model_dir, tokenizer,
          batch_size=8, threads=config.threads, fetch=False, force=False)
    load_index(config.index, config.chunks)
    return config


def get_cloud_application():
    global _application
    with _lock:
        if _application is None:
            started = perf_counter()
            try:
                root = Path(__file__).resolve().parents[1] / "artifacts/cloud"
                _application = get_application(provision(root))
            except Exception as exc:
                LOGGER.exception("Cloud initialization failed")
                raise ResourceError("The cloud knowledge base could not initialize. "
                                    "Check the deployment logs and reload to retry.") from exc
            LOGGER.warning("Cloud knowledge base ready in %.1f seconds (peak RSS %.0f MiB)",
                           perf_counter() - started, memory_bytes()["peak_working_set"] / (1024 ** 2))
        return _application
