"""Ingest: chunk documents, embed, save index."""

from __future__ import annotations

from pathlib import Path

from chunk import Chunk, build_chunks
from embed import (
    DEFAULT_EMBED_BACKEND,
    DEFAULT_FASTEMBED_MODEL,
    DEFAULT_GROQ_EMBED_MODEL,
    EmbedBackend,
    embed_texts,
)
from store import Index, save_index


def run_ingest(
    docs_dir: Path,
    out_path: Path,
    *,
    embed_backend: EmbedBackend = DEFAULT_EMBED_BACKEND,
    embed_model: str | None = None,
    batch_size: int = 32,
) -> Index:
    chunks: list[Chunk] = build_chunks(docs_dir)
    if embed_model is None:
        embed_model = (
            DEFAULT_GROQ_EMBED_MODEL if embed_backend == "groq" else DEFAULT_FASTEMBED_MODEL
        )

    if not chunks:
        index: Index = {
            "embed_backend": embed_backend,
            "model": embed_model,
            "chunks": [],
        }
        save_index(out_path, index)
        return index

    texts = [c["text"] for c in chunks]
    vectors = embed_texts(
        texts,
        backend=embed_backend,
        model=embed_model,
        batch_size=batch_size,
    )

    indexed = [
        {
            "id": chunk["id"],
            "source": chunk["source"],
            "text": chunk["text"],
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]

    index = {
        "embed_backend": embed_backend,
        "model": embed_model,
        "chunks": indexed,
    }
    save_index(out_path, index)
    return index