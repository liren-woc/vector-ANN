from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.pgvector_store import PgVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search documents stored in pgvector.")
    parser.add_argument("query", help="Natural language query.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of hits to return.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings.from_env()
    embedder = HashingEmbedder(dim=settings.embedding_dim)
    store = PgVectorStore(settings)

    query_vector = embedder.embed_text(args.query)
    results = store.search_documents(query_vector, top_k=args.top_k)

    for idx, result in enumerate(results, start=1):
        print(f"[{idx}] {result.title} | score={result.score:.4f} | doc_id={result.row_id}")
        print(result.content)
        print()


if __name__ == "__main__":
    main()
