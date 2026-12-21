#!/usr/bin/env python3
"""Terminal RAG — chunk documents and build embedding index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from chunk import load_documents  # noqa: E402
from ingest import run_ingest  # noqa: E402
from query import QueryOptions, load_index_for_query, run_query  # noqa: E402


def _query_options_from_args(args: argparse.Namespace) -> QueryOptions:
    return QueryOptions(
        top_k=args.top_k,
        retrieve_only=args.retrieve_only,
        chat_model=args.chat_model,
        show_context=args.show_context,
        compact=False,
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    docs_dir = Path(args.docs).resolve()
    out_path = Path(args.out).resolve()

    try:
        if not load_documents(docs_dir):
            print(
                f"Warning: no .txt or .md files found under {docs_dir}. "
                "Add documents before ingest.",
                file=sys.stderr,
            )
        index = run_ingest(
            docs_dir,
            out_path,
            embed_backend=args.embed_backend,
            embed_model=args.embed_model,
            batch_size=args.batch_size,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    chunks = index["chunks"]
    if not chunks:
        print(f"No chunks from {docs_dir}. Add .txt or .md files and try again.")
        return 1

    dim = len(chunks[0]["embedding"])
    print(f"Embed backend:  {index['embed_backend']}")
    print(f"Embedding model: {index['model']}")
    print(f"Chunks embedded: {len(chunks)}")
    print(f"Vector dimensions: {dim}")
    print(f"Index saved: {out_path}")
    print("--- First chunk ---")
    first = chunks[0]
    print(f"id:     {first['id']}")
    print(f"source: {first['source']}")
    print(f"text:\n{first['text']}")

    if args.verbose and len(chunks) > 1:
        print("\n--- All chunk summaries ---")
        for c in chunks:
            preview = c["text"][:80].replace("\n", " ")
            print(f"{c['id']} | {c['source']} | {len(c['text'])} chars | {preview}...")

    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    index_path = Path(args.index).resolve()
    question = args.question.strip()
    if not question:
        print("Error: question cannot be empty.", file=sys.stderr)
        return 1

    try:
        index = load_index_for_query(index_path)
        print(f"Index:    {index_path}")
        run_query(index, question, _query_options_from_args(args))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    index_path = Path(args.index).resolve()

    try:
        index = load_index_for_query(index_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    options = QueryOptions(
        top_k=args.top_k,
        retrieve_only=args.retrieve_only,
        chat_model=args.chat_model,
        show_context=args.show_context,
        compact=True,
    )

    print(f"RAG chat — index: {index_path}")
    print("Ask questions about your docs. Commands: help, exit (or quit / q).\n")

    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0

        if not line:
            continue

        lowered = line.lower()
        if lowered in {"exit", "quit", "q"}:
            print("Bye.")
            return 0
        if lowered == "help":
            print(
                "Type any question. Options are set at launch:\n"
                f"  --top-k {args.top_k}  "
                f"{'--retrieve-only ' if args.retrieve_only else ''}"
                f"{'--show-context ' if args.show_context else ''}"
                "exit — leave chat"
            )
            continue

        print()
        try:
            run_query(index, line, options)
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
        print()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Simple terminal RAG (learning project)")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser(
        "ingest",
        help="Chunk docs, embed, save index JSON",
    )
    ingest_p.add_argument(
        "--docs",
        default=str(ROOT / "docs"),
        help="Directory containing .txt and .md files (default: ./docs)",
    )
    ingest_p.add_argument(
        "--out",
        default=str(ROOT / "data" / "index.json"),
        help="Output index path (default: ./data/index.json)",
    )
    ingest_p.add_argument(
        "--embed-backend",
        choices=("fastembed", "groq"),
        default="fastembed",
        help="Where to compute embeddings (default: fastembed)",
    )
    ingest_p.add_argument(
        "--embed-model",
        default=None,
        help="Embedding model id (default depends on --embed-backend)",
    )
    ingest_p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Texts per embeddings API request (default: 32)",
    )
    ingest_p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print a summary line for every chunk",
    )
    ingest_p.set_defaults(func=cmd_ingest)

    def add_query_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--index",
            default=str(ROOT / "data" / "index.json"),
            help="Path to index JSON from ingest (default: ./data/index.json)",
        )
        p.add_argument(
            "--top-k",
            type=int,
            default=3,
            help="Number of chunks to retrieve (default: 3)",
        )
        p.add_argument(
            "--retrieve-only",
            action="store_true",
            help="Skip Groq; print ranked chunks only",
        )
        p.add_argument(
            "--chat-model",
            default=None,
            help="Groq chat model (default: env GROQ_CHAT_MODEL or openai/gpt-oss-20b)",
        )
        p.add_argument(
            "--show-context",
            action="store_true",
            help="After the answer, print the retrieved chunk text",
        )

    ask_p = sub.add_parser(
        "ask",
        help="One-shot RAG question (retrieve + Groq answer)",
    )
    ask_p.add_argument(
        "question",
        help='Question in quotes, e.g. "Who is the project lead?"',
    )
    add_query_flags(ask_p)
    ask_p.set_defaults(func=cmd_ask)

    chat_p = sub.add_parser(
        "chat",
        help="Interactive REPL: keep asking questions until exit",
    )
    add_query_flags(chat_p)
    chat_p.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())