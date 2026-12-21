"""Run a single RAG query against a loaded index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from generate import generate_answer, resolve_chat_model
from retrieve import retrieve
from store import Index, load_index


@dataclass(frozen=True)
class QueryOptions:
    top_k: int = 3
    retrieve_only: bool = False
    chat_model: str | None = None
    show_context: bool = False
    compact: bool = False


def load_index_for_query(index_path: Path) -> Index:
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Index not found at {index_path}. Run `python main.py ingest` first."
        )
    index = load_index(index_path)
    if not index["chunks"]:
        raise ValueError("Index has no chunks. Run ingest after adding docs.")
    return index


def run_query(index: Index, question: str, options: QueryOptions) -> None:
    hits = retrieve(index, question, top_k=options.top_k)

    if not options.compact:
        print(f"Question: {question}")

    if options.retrieve_only:
        if not options.compact:
            print(f"Top-{options.top_k} chunks (retrieve only):\n")
        for hit in hits:
            print(f"[{hit['rank']}] score={hit['score']:.4f} | {hit['id']} | {hit['source']}")
            print(hit["text"])
            print()
        return

    answer = generate_answer(question, hits, model=options.chat_model)

    if options.compact:
        print(answer)
    else:
        print(f"Chat model: {options.chat_model or resolve_chat_model()}")
        print("\n--- Answer ---\n")
        print(answer)

    if options.compact:
        sources = ", ".join(f"{hit['source']} ({hit['score']:.2f})" for hit in hits)
        print(f"\nSources: {sources}")
    else:
        print("\n--- Sources ---")
        for hit in hits:
            print(f"- [{hit['rank']}] score={hit['score']:.4f} | {hit['source']}")

    if options.show_context:
        label = f"\n--- Context (top-{options.top_k}) ---\n"
        print(label if not options.compact else "\n--- Context ---\n")
        for hit in hits:
            print(f"[{hit['rank']}] score={hit['score']:.4f} | {hit['id']} | {hit['source']}")
            print(hit["text"])
            print()