from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.embeddings import build_embedder
from app.pgvector_store import PgVectorStore


FULL_CORPUS = ROOT / "collected-md" / "MSMARCO-passage-corpus-full.md"
BATCH_SIZE = 256


def iter_passage_records(path: Path):
    current_doc_id: str | None = None
    current_passage: str | None = None

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith("Doc ID: "):
                current_doc_id = line[len("Doc ID: ") :].strip()
            elif line.startswith("Passage: "):
                current_passage = line[len("Passage: ") :].strip()
            elif not line.strip():
                if current_doc_id and current_passage:
                    yield current_doc_id, current_passage
                current_doc_id = None
                current_passage = None

        if current_doc_id and current_passage:
            yield current_doc_id, current_passage


def flush_batch(
    store: PgVectorStore,
    embedder,
    rows: list[dict[str, object]],
    texts: list[str],
) -> int:
    if not rows:
        return 0

    vectors = embedder.embed_texts(texts)
    for row, vector in zip(rows, vectors, strict=False):
        row["embedding"] = vector
    inserted = store.insert_rag_chunks(rows)
    rows.clear()
    texts.clear()
    return inserted


def main() -> None:
    if not FULL_CORPUS.exists():
        raise FileNotFoundError(f"Missing full corpus: {FULL_CORPUS}")

    settings = Settings.from_env()
    store = PgVectorStore(settings)
    embedder = build_embedder(
        dim=settings.embedding_dim,
        preferred_backend=settings.embedding_backend,
        model_name=settings.embedding_model,
        cache_dir=settings.embedding_cache_dir,
    )

    store.ensure_schema()
    print("Resetting existing RAG tables...")
    store.reset_rag_tables()

    total_inserted = 0
    started = perf_counter()
    rows: list[dict[str, object]] = []
    texts: list[str] = []

    for index, (doc_id, passage) in enumerate(iter_passage_records(FULL_CORPUS), start=1):
        rows.append(
            {
                "doc_name": FULL_CORPUS.name,
                "doc_id": doc_id,
                "chunk_index": 1,
                "content": passage,
            }
        )
        texts.append(passage)

        if len(rows) >= BATCH_SIZE:
            total_inserted += flush_batch(store, embedder, rows, texts)
            if total_inserted % 10240 == 0:
                elapsed = perf_counter() - started
                print(f"Inserted {total_inserted} passages in {elapsed:.1f}s")

    total_inserted += flush_batch(store, embedder, rows, texts)
    elapsed_insert = perf_counter() - started
    print(f"Finished inserts: {total_inserted} passages in {elapsed_insert:.1f}s")

    print("Building HNSW / IVFFLAT indexes...")
    build_stats = store.create_rag_indexes()
    print(build_stats)


if __name__ == "__main__":
    main()
