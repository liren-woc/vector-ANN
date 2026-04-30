from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.pgvector_store import PgVectorStore


def main() -> None:
    settings = Settings.from_env()
    store = PgVectorStore(settings)
    embedder = HashingEmbedder(dim=settings.embedding_dim)
    corpus_path = Path(__file__).resolve().parents[1] / "data" / "demo_corpus.jsonl"

    rows = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            item = json.loads(raw_line)
            item["embedding"] = embedder.embed_text(item["title"] + " " + item["content"])
            rows.append(item)

    store.ensure_schema()
    store.reset_documents()
    count = store.insert_documents(rows)
    print(f"Loaded {count} demo documents.")


if __name__ == "__main__":
    main()
