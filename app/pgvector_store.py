from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import psycopg

from app.config import Settings


def vector_literal(vector: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vector.tolist()) + "]"


@dataclass(slots=True)
class SearchResult:
    row_id: str
    score: float
    title: str | None = None
    content: str | None = None
    metadata: dict[str, Any] | None = None


class PgVectorStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def connect(self) -> psycopg.Connection:
        return psycopg.connect(self.settings.database_url)

    def ensure_schema(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS documents (
                        id BIGSERIAL PRIMARY KEY,
                        doc_id TEXT NOT NULL UNIQUE,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({self.settings.embedding_dim}) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS benchmark_vectors (
                        id INTEGER PRIMARY KEY,
                        bucket INTEGER NOT NULL,
                        embedding vector({self.settings.embedding_dim}) NOT NULL
                    )
                    """
                )
                for table_name in (
                    "ann_demo_flat",
                    "ann_demo_hnsw",
                    "ann_demo_ivfflat",
                ):
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {table_name} (
                            id INTEGER PRIMARY KEY,
                            bucket INTEGER NOT NULL,
                            embedding vector({self.settings.embedding_dim}) NOT NULL
                        )
                        """
                    )
                for table_name in (
                    "rag_chunks_flat",
                    "rag_chunks_hnsw",
                    "rag_chunks_ivfflat",
                ):
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {table_name} (
                            id BIGSERIAL PRIMARY KEY,
                            doc_name TEXT NOT NULL,
                            doc_id TEXT,
                            chunk_index INTEGER NOT NULL,
                            content TEXT NOT NULL,
                            embedding vector({self.settings.embedding_dim}) NOT NULL
                        )
                        """
                    )
                    cur.execute(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS doc_id TEXT")
            conn.commit()

    def reset_documents(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE documents RESTART IDENTITY")
            conn.commit()

    def insert_documents(self, rows: Iterable[dict[str, Any]]) -> int:
        sql = """
            INSERT INTO documents (doc_id, title, content, metadata, embedding)
            VALUES (%s, %s, %s, %s::jsonb, %s::vector)
            ON CONFLICT (doc_id) DO UPDATE
            SET title = EXCLUDED.title,
                content = EXCLUDED.content,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding
        """
        payload = [
            (
                row["doc_id"],
                row["title"],
                row["content"],
                json.dumps(row.get("metadata", {}), ensure_ascii=False),
                vector_literal(np.asarray(row["embedding"], dtype=np.float32)),
            )
            for row in rows
        ]
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(sql, payload)
            conn.commit()
        return len(payload)

    def search_documents(self, query_vector: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        operator = self.settings.distance_operator()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.settings.hnsw_ef_search)}")
                cur.execute(f"SET LOCAL ivfflat.probes = {int(self.settings.ivfflat_probes)}")
                cur.execute(
                    f"""
                    SELECT
                        doc_id,
                        title,
                        content,
                        metadata,
                        1 - (embedding {operator} %s::vector) AS score
                    FROM documents
                    ORDER BY embedding {operator} %s::vector
                    LIMIT %s
                    """,
                    (vector_literal(query_vector), vector_literal(query_vector), top_k),
                )
                rows = cur.fetchall()
        return [
            SearchResult(
                row_id=row[0],
                title=row[1],
                content=row[2],
                metadata=row[3],
                score=float(row[4]),
            )
            for row in rows
        ]

    def reset_benchmark_vectors(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE benchmark_vectors")
            conn.commit()

    def reset_ann_demo_tables(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE ann_demo_flat")
                cur.execute("TRUNCATE TABLE ann_demo_hnsw")
                cur.execute("TRUNCATE TABLE ann_demo_ivfflat")
            conn.commit()

    def reset_rag_tables(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE rag_chunks_flat RESTART IDENTITY")
                cur.execute("TRUNCATE TABLE rag_chunks_hnsw RESTART IDENTITY")
                cur.execute("TRUNCATE TABLE rag_chunks_ivfflat RESTART IDENTITY")
            conn.commit()

    def insert_benchmark_vectors(self, vectors: np.ndarray, buckets: np.ndarray) -> int:
        payload = [
            (int(idx), int(bucket), vector_literal(vector))
            for idx, (bucket, vector) in enumerate(zip(buckets.tolist(), vectors), start=1)
        ]
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO benchmark_vectors (id, bucket, embedding)
                    VALUES (%s, %s, %s::vector)
                    """,
                    payload,
                )
            conn.commit()
        return len(payload)

    def insert_ann_demo_vectors(self, vectors: np.ndarray, buckets: np.ndarray) -> int:
        payload = [
            (int(idx), int(bucket), vector_literal(vector))
            for idx, (bucket, vector) in enumerate(zip(buckets.tolist(), vectors), start=1)
        ]
        with self.connect() as conn:
            with conn.cursor() as cur:
                for table_name in ("ann_demo_flat", "ann_demo_hnsw", "ann_demo_ivfflat"):
                    cur.executemany(
                        f"""
                        INSERT INTO {table_name} (id, bucket, embedding)
                        VALUES (%s, %s, %s::vector)
                        """,
                        payload,
                    )
            conn.commit()
        return len(payload)

    def drop_benchmark_indexes(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DROP INDEX IF EXISTS benchmark_vectors_embedding_hnsw_idx")
                cur.execute("DROP INDEX IF EXISTS benchmark_vectors_embedding_ivfflat_idx")
            conn.commit()

    def create_benchmark_index(self, index_type: str) -> float:
        self.drop_benchmark_indexes()
        if index_type == "flat":
            return 0.0

        operator_class = self.settings.operator_class()
        started = perf_counter()
        with self.connect() as conn:
            with conn.cursor() as cur:
                if index_type == "hnsw":
                    cur.execute(
                        f"""
                        CREATE INDEX benchmark_vectors_embedding_hnsw_idx
                        ON benchmark_vectors
                        USING hnsw (embedding {operator_class})
                        WITH (
                            m = {self.settings.hnsw_m},
                            ef_construction = {self.settings.hnsw_ef_construction}
                        )
                        """
                    )
                elif index_type == "ivfflat":
                    cur.execute(
                        f"""
                        CREATE INDEX benchmark_vectors_embedding_ivfflat_idx
                        ON benchmark_vectors
                        USING ivfflat (embedding {operator_class})
                        WITH (lists = {self.settings.ivfflat_lists})
                        """
                    )
                else:
                    raise ValueError(f"Unsupported index type: {index_type}")
                cur.execute("ANALYZE benchmark_vectors")
            conn.commit()
        return perf_counter() - started

    def create_ann_demo_indexes(self) -> dict[str, float]:
        operator_class = self.settings.operator_class()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DROP INDEX IF EXISTS ann_demo_hnsw_embedding_idx")
                cur.execute("DROP INDEX IF EXISTS ann_demo_ivfflat_embedding_idx")
            conn.commit()

        started_hnsw = perf_counter()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    CREATE INDEX ann_demo_hnsw_embedding_idx
                    ON ann_demo_hnsw
                    USING hnsw (embedding {operator_class})
                    WITH (
                        m = {self.settings.hnsw_m},
                        ef_construction = {self.settings.hnsw_ef_construction}
                    )
                    """
                )
                cur.execute("ANALYZE ann_demo_hnsw")
            conn.commit()
        hnsw_seconds = perf_counter() - started_hnsw

        started_ivfflat = perf_counter()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    CREATE INDEX ann_demo_ivfflat_embedding_idx
                    ON ann_demo_ivfflat
                    USING ivfflat (embedding {operator_class})
                    WITH (lists = {self.settings.ivfflat_lists})
                    """
                )
                cur.execute("ANALYZE ann_demo_ivfflat")
            conn.commit()
        ivfflat_seconds = perf_counter() - started_ivfflat

        return {
            "hnsw_build_seconds": hnsw_seconds,
            "ivfflat_build_seconds": ivfflat_seconds,
        }

    def fetch_ann_demo_row_count(self) -> int:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM ann_demo_flat")
                return int(cur.fetchone()[0])

    def fetch_rag_stats(self) -> dict[str, int]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS chunk_count,
                        COUNT(DISTINCT COALESCE(doc_id, doc_name)) AS doc_count
                    FROM rag_chunks_flat
                    """
                )
                row = cur.fetchone()
        return {"chunk_count": int(row[0]), "doc_count": int(row[1])}

    def fetch_ann_demo_query_vector(self, query_id: int) -> np.ndarray:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT embedding::text FROM ann_demo_flat WHERE id = %s",
                    (query_id,),
                )
                row = cur.fetchone()
        if row is None:
            raise ValueError(f"Query id {query_id} not found")
        vector_text = row[0].strip("[]")
        vector = np.fromstring(vector_text, sep=",", dtype=np.float32)
        return vector

    def ann_demo_query(
        self,
        mode: str,
        query_id: int,
        top_k: int,
    ) -> dict[str, Any]:
        table_mapping = {
            "flat": "ann_demo_flat",
            "hnsw": "ann_demo_hnsw",
            "ivfflat": "ann_demo_ivfflat",
        }
        if mode not in table_mapping:
            raise ValueError(f"Unsupported mode: {mode}")

        table_name = table_mapping[mode]
        operator = self.settings.distance_operator()
        query_vector = self.fetch_ann_demo_query_vector(query_id)
        query_literal = vector_literal(query_vector)
        sql = (
            f"SELECT id, bucket, embedding {operator} '{query_literal}'::vector AS distance "
            f"FROM {table_name} "
            f"ORDER BY embedding {operator} '{query_literal}'::vector "
            f"LIMIT {int(top_k)}"
        )

        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.settings.hnsw_ef_search)}")
                cur.execute(f"SET LOCAL ivfflat.probes = {int(self.settings.ivfflat_probes)}")
                if mode == "flat":
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                    cur.execute("SET LOCAL enable_seqscan = on")
                else:
                    cur.execute("SET LOCAL enable_seqscan = off")

                explain_started = perf_counter()
                cur.execute(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) {sql}")
                plan_rows = [row[0] for row in cur.fetchall()]
                explain_elapsed_ms = (perf_counter() - explain_started) * 1000

                cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.settings.hnsw_ef_search)}")
                cur.execute(f"SET LOCAL ivfflat.probes = {int(self.settings.ivfflat_probes)}")
                if mode == "flat":
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                    cur.execute("SET LOCAL enable_seqscan = on")
                else:
                    cur.execute("SET LOCAL enable_seqscan = off")

                query_started = perf_counter()
                cur.execute(sql)
                rows = cur.fetchall()
                wall_time_ms = (perf_counter() - query_started) * 1000

        execution_time_ms = None
        for line in plan_rows:
            if line.startswith("Execution Time:"):
                execution_time_ms = float(line.split(":", 1)[1].strip().split()[0])
                break

        return {
            "mode": mode,
            "query_id": query_id,
            "top_k": top_k,
            "sql": sql,
            "plan": "\n".join(plan_rows),
            "execution_time_ms": execution_time_ms,
            "wall_time_ms": wall_time_ms,
            "explain_elapsed_ms": explain_elapsed_ms,
            "results": [
                {
                    "id": int(row[0]),
                    "bucket": int(row[1]),
                    "distance": float(row[2]),
                }
                for row in rows
            ],
        }

    def insert_rag_chunks(self, rows: Iterable[dict[str, Any]]) -> int:
        payload = [
            (
                row["doc_name"],
                row.get("doc_id"),
                int(row["chunk_index"]),
                row["content"],
                vector_literal(np.asarray(row["embedding"], dtype=np.float32)),
            )
            for row in rows
        ]
        with self.connect() as conn:
            with conn.cursor() as cur:
                for table_name in ("rag_chunks_flat", "rag_chunks_hnsw", "rag_chunks_ivfflat"):
                    cur.executemany(
                        f"""
                        INSERT INTO {table_name} (doc_name, doc_id, chunk_index, content, embedding)
                        VALUES (%s, %s, %s, %s, %s::vector)
                        """,
                        payload,
                    )
            conn.commit()
        return len(payload)

    def create_rag_indexes(self) -> dict[str, float]:
        operator_class = self.settings.operator_class()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DROP INDEX IF EXISTS rag_chunks_hnsw_embedding_idx")
                cur.execute("DROP INDEX IF EXISTS rag_chunks_ivfflat_embedding_idx")
            conn.commit()

        started_hnsw = perf_counter()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    CREATE INDEX rag_chunks_hnsw_embedding_idx
                    ON rag_chunks_hnsw
                    USING hnsw (embedding {operator_class})
                    WITH (
                        m = {self.settings.hnsw_m},
                        ef_construction = {self.settings.hnsw_ef_construction}
                    )
                    """
                )
                cur.execute("ANALYZE rag_chunks_hnsw")
            conn.commit()
        hnsw_seconds = perf_counter() - started_hnsw

        started_ivfflat = perf_counter()
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    CREATE INDEX rag_chunks_ivfflat_embedding_idx
                    ON rag_chunks_ivfflat
                    USING ivfflat (embedding {operator_class})
                    WITH (lists = {self.settings.ivfflat_lists})
                    """
                )
                cur.execute("ANALYZE rag_chunks_ivfflat")
            conn.commit()
        ivfflat_seconds = perf_counter() - started_ivfflat

        return {
            "hnsw_build_seconds": hnsw_seconds,
            "ivfflat_build_seconds": ivfflat_seconds,
        }

    def rag_query(self, mode: str, query_vector: np.ndarray, top_k: int) -> dict[str, Any]:
        table_mapping = {
            "flat": "rag_chunks_flat",
            "hnsw": "rag_chunks_hnsw",
            "ivfflat": "rag_chunks_ivfflat",
        }
        if mode not in table_mapping:
            raise ValueError(f"Unsupported mode: {mode}")

        table_name = table_mapping[mode]
        operator = self.settings.distance_operator()
        query_literal = vector_literal(query_vector)
        sql = (
            "SELECT id, doc_name, doc_id, chunk_index, content, "
            f"embedding {operator} '{query_literal}'::vector AS distance "
            f"FROM {table_name} "
            f"ORDER BY embedding {operator} '{query_literal}'::vector "
            f"LIMIT {int(top_k)}"
        )

        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.settings.hnsw_ef_search)}")
                cur.execute(f"SET LOCAL ivfflat.probes = {int(self.settings.ivfflat_probes)}")
                if mode == "flat":
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                    cur.execute("SET LOCAL enable_seqscan = on")
                else:
                    cur.execute("SET LOCAL enable_seqscan = off")

                query_started = perf_counter()
                cur.execute(sql)
                rows = cur.fetchall()
                wall_time_ms = (perf_counter() - query_started) * 1000

        return {
            "mode": mode,
            "execution_time_ms": wall_time_ms,
            "wall_time_ms": wall_time_ms,
            "results": [
                {
                    "id": int(row[0]),
                    "doc_name": row[1],
                    "doc_id": row[2],
                    "chunk_index": int(row[3]),
                    "content": row[4],
                    "distance": float(row[5]),
                }
                for row in rows
            ],
        }

    def search_benchmark(self, query_vector: np.ndarray, top_k: int, index_type: str) -> list[int]:
        operator = self.settings.distance_operator()
        with self.connect() as conn:
            with conn.cursor() as cur:
                if index_type == "flat":
                    cur.execute("SET LOCAL enable_indexscan = off")
                    cur.execute("SET LOCAL enable_bitmapscan = off")
                else:
                    cur.execute("SET LOCAL enable_seqscan = off")

                cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.settings.hnsw_ef_search)}")
                cur.execute(f"SET LOCAL ivfflat.probes = {int(self.settings.ivfflat_probes)}")
                cur.execute(
                    f"""
                    SELECT id
                    FROM benchmark_vectors
                    ORDER BY embedding {operator} %s::vector
                    LIMIT %s
                    """,
                    (vector_literal(query_vector), top_k),
                )
                return [row[0] for row in cur.fetchall()]
