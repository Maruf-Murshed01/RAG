"""Generate answers with Groq chat using retrieved context."""

from __future__ import annotations

import os

from embed import create_client
from retrieve import RetrievalHit

DEFAULT_CHAT_MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """You are a helpful assistant answering questions about the user's documents.
Use ONLY the context below. If the context does not contain enough information to answer,
say clearly that you do not know based on the provided documents.
Do not invent facts. Keep answers concise."""


def resolve_chat_model() -> str:
    return os.environ.get("GROQ_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL


def format_context(hits: list[RetrievalHit]) -> str:
    blocks: list[str] = []
    for hit in hits:
        blocks.append(
            f"[{hit['id']} | source: {hit['source']} | score: {hit['score']:.4f}]\n{hit['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    question: str,
    hits: list[RetrievalHit],
    *,
    model: str | None = None,
) -> str:
    if not hits:
        return "I do not know based on the provided documents."

    client = create_client()
    chat_model = model or resolve_chat_model()
    user_content = f"Context:\n{format_context(hits)}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=chat_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
    )

    message = response.choices[0].message.content
    if not message:
        raise RuntimeError("Groq returned an empty answer")
    return message.strip()