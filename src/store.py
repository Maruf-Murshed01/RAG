"""Persist chunk + embedding index to disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict


class IndexedChunk(TypedDict):
    id: str
    source: str
    text: str
    embedding: list[float]


class Index(TypedDict):
    embed_backend: str
    model: str
    chunks: list[IndexedChunk]


def save_index(path: Path, index: Index) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=2), encoding="utf-8")


def load_index(path: Path) -> Index:
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if "model" not in raw or "chunks" not in raw:
        raise ValueError(f"Invalid index format: {path}")
    return {
        "embed_backend": raw.get("embed_backend", "fastembed"),
        "model": raw["model"],
        "chunks": raw["chunks"],
    }