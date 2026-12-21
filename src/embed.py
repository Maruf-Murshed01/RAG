"""Embedding helpers (local fastembed by default; optional Groq API)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Sequence

from groq import Groq

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EmbedBackend = Literal["fastembed", "groq"]

DEFAULT_EMBED_BACKEND: EmbedBackend = "fastembed"
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_GROQ_EMBED_MODEL = "nomic-embed-text-v1_5"
DEFAULT_BATCH_SIZE = 32

_fastembed_models: dict[str, object] = {}


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass


def load_groq_api_key() -> str:
    _load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to your environment or a .env file in the project root."
        )
    if key.startswith("GROQ_API_KEY="):
        raise RuntimeError(
            "GROQ_API_KEY looks malformed. Use one line: GROQ_API_KEY=gsk_... in .env (not .env.example)."
        )
    return key


def create_client() -> Groq:
    return Groq(api_key=load_groq_api_key())


def _embed_fastembed(texts: Sequence[str], model: str) -> list[list[float]]:
    from fastembed import TextEmbedding

    if model not in _fastembed_models:
        _fastembed_models[model] = TextEmbedding(model_name=model)

    embedder = _fastembed_models[model]
    return [vec.tolist() for vec in embedder.embed(texts)]  # type: ignore[union-attr]


def _embed_groq(
    texts: Sequence[str],
    *,
    model: str,
    batch_size: int,
) -> list[list[float]]:
    client = create_client()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        response = client.embeddings.create(
            input=batch,
            model=model,
            encoding_format="float",
        )
        ordered = sorted(response.data, key=lambda row: row.index)
        for row in ordered:
            embedding = row.embedding
            if not isinstance(embedding, list):
                raise RuntimeError("Expected float embeddings from Groq API")
            vectors.append(embedding)
    return vectors


def embed_texts(
    texts: Sequence[str],
    *,
    backend: EmbedBackend = DEFAULT_EMBED_BACKEND,
    model: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    if not texts:
        return []

    if backend == "fastembed":
        resolved = model or DEFAULT_FASTEMBED_MODEL
        return _embed_fastembed(texts, resolved)

    if backend == "groq":
        resolved = model or DEFAULT_GROQ_EMBED_MODEL
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        return _embed_groq(texts, model=resolved, batch_size=batch_size)

    raise ValueError(f"Unknown embed backend: {backend}")