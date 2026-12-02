"""Persist and query a normalized FAISS CPU index with verified row provenance."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np

from .embeddings import DIMENSIONS, embedding_config, validate_embeddings
from .pdf_extraction import BOOKS

DEFAULT_CHUNKS = Path("data/processed/chunks.jsonl")
DEFAULT_INDEX = Path("artifacts/vector_index")
INDEX_NAME = "index.faiss"
VECTOR_NAME = "embeddings.npy"
MANIFEST_NAME = "manifest.json"


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_chunks(path: Path) -> tuple[list[dict], str]:
    data = path.read_bytes()
    chunks = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    books = {book.book_id: book for book in BOOKS}
    ids = set()
    for row, chunk in enumerate(chunks, 1):
        book = books.get(chunk.get("book_id"))
        chunk_id = chunk.get("chunk_id")
        if (not book or not isinstance(chunk_id, str) or not chunk_id or chunk_id in ids
                or book.textbook_title != chunk.get("textbook_title")
                or book.source_filename != chunk.get("source_filename")
                or type(chunk.get("pdf_page")) is not int or chunk["pdf_page"] < 1
                or not isinstance(chunk.get("text"), str) or not chunk["text"].strip()
                or type(chunk.get("token_count")) is not int
                or not isinstance(chunk.get("quality_flags"), list)
                or "section_heading" not in chunk):
            raise ValueError(f"Invalid metadata or duplicate chunk ID at row {row}")
        ids.add(chunk_id)
    if not chunks:
        raise ValueError("Chunk dataset is empty")
    return chunks, hashlib.sha256(data).hexdigest()


def build_faiss(vectors: np.ndarray) -> faiss.IndexFlatIP:
    validate_embeddings(vectors, len(vectors))
    index = faiss.IndexFlatIP(DIMENSIONS)
    index.add(vectors)
    return index


def save_index(folder: Path, chunks: list[dict], fingerprint: str,
               vectors: np.ndarray, build_info: dict) -> dict:
    validate_embeddings(vectors, len(chunks))
    index = build_faiss(vectors)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        np.save(stage / VECTOR_NAME, vectors, allow_pickle=False)
        faiss.write_index(index, str(stage / INDEX_NAME))
        manifest = {
            "schema_version": 1, "dataset_sha256": fingerprint,
            "chunk_ids": [chunk["chunk_id"] for chunk in chunks], "embedding": embedding_config(),
            "build": build_info,
            "files": {name: {"sha256": file_sha256(stage / name),
                             "bytes": (stage / name).stat().st_size}
                      for name in (VECTOR_NAME, INDEX_NAME)},
        }
        (stage / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in (VECTOR_NAME, INDEX_NAME, MANIFEST_NAME):
            (stage / name).replace(folder / name)
    return manifest


def load_embedding_cache(folder: Path, chunks: list[dict], fingerprint: str) -> tuple[dict, np.ndarray]:
    manifest = json.loads((folder / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("dataset_sha256") != fingerprint:
        raise ValueError("Stale vector index: chunk dataset changed; run build_index")
    if manifest.get("chunk_ids") != [chunk["chunk_id"] for chunk in chunks]:
        raise ValueError("Index chunk IDs differ from the dataset row order")
    if manifest.get("embedding") != embedding_config():
        raise ValueError("Stale vector index: embedding configuration changed; run build_index")
    vector_path = folder / VECTOR_NAME
    if file_sha256(vector_path) != manifest["files"][VECTOR_NAME]["sha256"]:
        raise ValueError("Persisted embedding checksum mismatch")
    vectors = np.load(vector_path, allow_pickle=False)
    validate_embeddings(vectors, len(chunks))
    return manifest, vectors


@dataclass
class VectorStore:
    index: faiss.IndexFlatIP
    chunks: list[dict]
    manifest: dict

    def search(self, vector: np.ndarray, top_k: int) -> list[dict]:
        validate_top_k(top_k)
        validate_embeddings(vector, 1)
        scores, indices = self.index.search(vector, min(top_k, self.index.ntotal))
        return [{**self.chunks[row], "score": float(score)}
                for score, row in zip(scores[0], indices[0], strict=True)]


def validate_top_k(top_k: int) -> None:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top-k must be a positive integer")


def load_index(folder: Path, dataset: Path) -> VectorStore:
    chunks, fingerprint = load_chunks(dataset)
    manifest, vectors = load_embedding_cache(folder, chunks, fingerprint)
    index_path = folder / INDEX_NAME
    if file_sha256(index_path) != manifest["files"][INDEX_NAME]["sha256"]:
        raise ValueError("Persisted FAISS index checksum mismatch")
    index = faiss.read_index(str(index_path))
    if (not isinstance(index, faiss.IndexFlatIP) or index.d != DIMENSIONS
            or index.ntotal != len(chunks) or not np.array_equal(index.reconstruct_n(), vectors)):
        raise ValueError("FAISS shape or row contents differ from validated embeddings")
    return VectorStore(index, chunks, manifest)
