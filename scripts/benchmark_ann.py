from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.benchmark import generate_clustered_vectors, run_benchmark
from app.config import Settings
from app.pgvector_store import PgVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark ANN indexes in pgvector.")
    parser.add_argument("--rows", type=int, default=5000, help="Number of benchmark vectors.")
    parser.add_argument("--queries", type=int, default=100, help="Number of query vectors.")
    parser.add_argument("--dim", type=int, default=None, help="Embedding dimension override.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-k for evaluation.")
    parser.add_argument(
        "--index-types",
        nargs="+",
        default=["flat", "hnsw", "ivfflat"],
        choices=["flat", "hnsw", "ivfflat"],
        help="Index types to benchmark.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings.from_env()
    if args.dim is not None:
        settings.embedding_dim = args.dim

    store = PgVectorStore(settings)
    store.ensure_schema()

    vectors, buckets, query_vectors = generate_clustered_vectors(
        rows=args.rows,
        dim=settings.embedding_dim,
        queries=args.queries,
    )

    print(
        f"rows={args.rows} queries={args.queries} dim={settings.embedding_dim} top_k={args.top_k}"
    )
    print(
        "index_type\tbuild_seconds\tmean_latency_ms\tp95_latency_ms\tmean_recall_at_k"
    )

    for index_type in args.index_types:
        stats = run_benchmark(
            store=store,
            vectors=vectors,
            buckets=buckets,
            query_vectors=query_vectors,
            top_k=args.top_k,
            index_type=index_type,
        )
        print(
            f"{stats.index_type}\t"
            f"{stats.build_seconds:.4f}\t"
            f"{stats.mean_latency_ms:.4f}\t"
            f"{stats.p95_latency_ms:.4f}\t"
            f"{stats.mean_recall_at_k:.4f}"
        )


if __name__ == "__main__":
    main()
