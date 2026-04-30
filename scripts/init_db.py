from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.pgvector_store import PgVectorStore


def main() -> None:
    settings = Settings.from_env()
    store = PgVectorStore(settings)
    store.ensure_schema()
    print("Database schema ready.")
    print(f"DATABASE_URL={settings.database_url}")
    print(f"EMBEDDING_DIM={settings.embedding_dim}")


if __name__ == "__main__":
    main()
