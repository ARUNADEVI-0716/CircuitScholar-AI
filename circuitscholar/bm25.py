"""In-memory BM25 keyword retrieval over the existing chunk corpus."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

from .search import validate_query
from .vector_store import validate_top_k

TERMS = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
K1 = 1.2
B = 0.75


def tokenize(text: str) -> list[str]:
    # Normalize only the search vocabulary. Citation text stays canonical.
    return TERMS.findall(unicodedata.normalize("NFKC", text).casefold())


class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.postings = defaultdict(list)
        lengths = []
        for row, chunk in enumerate(chunks):
            terms = tokenize(chunk["text"])
            lengths.append(len(terms))
            for term, frequency in Counter(terms).items():
                self.postings[term].append((row, frequency))
        average = sum(lengths) / len(lengths) if lengths else 0
        self.norms = [K1 * (1 - B + B * length / average) for length in lengths] if average else []
        size = len(chunks)
        self.idf = {term: math.log1p((size - len(rows) + 0.5) / (len(rows) + 0.5))
                    for term, rows in self.postings.items()}

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        validate_query(query)
        validate_top_k(top_k)
        scores = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            for row, frequency in self.postings.get(term, ()):
                scores[row] += self.idf[term] * frequency * (K1 + 1) / (frequency + self.norms[row])
        ranked = sorted(scores, key=lambda row: (-scores[row], self.chunks[row]["chunk_id"]))
        return [{**self.chunks[row], "score": scores[row]} for row in ranked[:top_k]]
