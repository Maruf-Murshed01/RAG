"""Retrieve top-k chunks for a question using cosine similarity."""

from __future__ import annotations

import math
from typing import TypedDict

from embed import EmbedBackend, embed_texts
from store import Index


class RetrievalHit(TypedDict):
    rank: int
    score: float
    id: str
    source: str
    text: str


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Embedding dimension mismatch between query and chunk")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(
    index: Index,
    question: str,
    *,
    top_k: int = 3,
) -> list[RetrievalHit]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    backend: EmbedBackend = index["embed_backend"]  # type: ignore[assignment]
    query_vector = embed_texts(
        [question],
        backend=backend,
        model=index["model"],
    )[0]

    scored: list[tuple[float, dict]] = []
    for chunk in index["chunks"]:
        score = cosine_similarity(query_vector, chunk["embedding"])
        scored.append((score, chunk))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    hits: list[RetrievalHit] = []
    for rank, (score, chunk) in enumerate(scored[:top_k], start=1):
        hits.append(
            {
                "rank": rank,
                "score": score,
                "id": chunk["id"],
                "source": chunk["source"],
                "text": chunk["text"],
            }
        )
    return hits