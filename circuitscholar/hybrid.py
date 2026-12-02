"""Fuse independent retrieval rankings without mixing raw score scales."""

from collections.abc import Callable

from .search import validate_query
from .vector_store import validate_top_k

CANDIDATE_DEPTH = 20
RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[dict]], top_k: int = 5,
                           rank_constant: int = RRF_K) -> list[dict]:
    validate_top_k(top_k)
    if type(rank_constant) is not int or rank_constant < 1:
        raise ValueError("RRF rank constant must be a positive integer")
    scores, best_rank, hits = {}, {}, {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit["chunk_id"]
            if key in seen:
                continue
            seen.add(key)
            hits.setdefault(key, hit)
            scores[key] = scores.get(key, 0.0) + 1 / (rank_constant + rank)
            best_rank[key] = min(best_rank.get(key, rank), rank)
    ranked = sorted(hits, key=lambda key: (-scores[key], best_rank[key], key))
    return [{**hits[key], "score": scores[key]} for key in ranked[:top_k]]


class HybridRetriever:
    def __init__(self, vector: Callable, keyword: Callable, depth: int = CANDIDATE_DEPTH,
                 rank_constant: int = RRF_K):
        validate_top_k(depth)
        if type(rank_constant) is not int or rank_constant < 1:
            raise ValueError("RRF rank constant must be a positive integer")
        self.vector = vector
        self.keyword = keyword
        self.depth = depth
        self.rank_constant = rank_constant

    def rankings(self, query: str, top_k: int) -> list[list[dict]]:
        validate_query(query)
        validate_top_k(top_k)
        depth = max(top_k, self.depth)
        return [self.vector(query, depth), self.keyword(query, depth)]

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return reciprocal_rank_fusion(self.rankings(query, top_k), top_k, self.rank_constant)
