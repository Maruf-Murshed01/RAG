"""Split document text into retrieval-sized chunks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict


class Chunk(TypedDict):
    id: str
    source: str
    text: str


DEFAULT_MIN_CHARS = 80
DEFAULT_TARGET_CHARS = 600
DEFAULT_MAX_CHARS = 900


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    *,
    min_chars: int = DEFAULT_MIN_CHARS,
    target_chars: int = DEFAULT_TARGET_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[str]:
    """Merge paragraphs into chunks between min_chars and max_chars."""
    if not text:
        return []

    merged: list[str] = []
    current = ""

    for para in _paragraphs(text):
        if not current:
            current = para
            continue

        candidate = f"{current}\n\n{para}"
        if len(candidate) <= target_chars:
            current = candidate
            continue

        if len(current) >= min_chars:
            merged.append(current)
            current = para
        else:
            current = candidate

        if len(current) > max_chars:
            merged.append(current[:max_chars].rstrip())
            remainder = current[max_chars:].lstrip()
            current = remainder

    if current:
        merged.append(current)

    return merged


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    """Return (relative_source, text) for supported files under docs_dir."""
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    extensions = {".txt", ".md"}
    pairs: list[tuple[str, str]] = []

    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        text = _normalize(path.read_text(encoding="utf-8"))
        if not text:
            continue
        source = path.relative_to(docs_dir.parent).as_posix()
        pairs.append((source, text))

    return pairs


def build_chunks(
    docs_dir: Path,
    *,
    min_chars: int = DEFAULT_MIN_CHARS,
    target_chars: int = DEFAULT_TARGET_CHARS,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Chunk]:
    documents = load_documents(docs_dir)
    chunks: list[Chunk] = []
    index = 0

    for source, text in documents:
        for piece in chunk_text(
            text,
            min_chars=min_chars,
            target_chars=target_chars,
            max_chars=max_chars,
        ):
            chunks.append(
                {
                    "id": f"chunk-{index:04d}",
                    "source": source,
                    "text": piece,
                }
            )
            index += 1

    return chunks