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
    parser = argparse.ArgumentParser(description="Sweep ANN query parameters.")
    parser.add_argument(
        "--index-type",
        required=True,
        choices=["hnsw", "ivfflat"],
        help="Index family to evaluate.",
    )
    parser.add_argument(
        "--values",
        nargs="+",
        required=True,
        type=int,
        help="Parameter values. HNSW uses ef_search, IVFFLAT uses probes.",
    )
    parser.add_argument("--rows", type=int, default=5000, help="Number of benchmark vectors.")
    parser.add_argument("--queries", type=int, default=100, help="Number of query vectors.")
    parser.add_argument("--dim", type=int, default=None, help="Embedding dimension override.")
    parser.add_argument("--top-k", type=int, default=10, help="Top-k for evaluation.")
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

    parameter_name = "ef_search" if args.index_type == "hnsw" else "probes"
    print(
        f"index_type={args.index_type} parameter={parameter_name} rows={args.rows} queries={args.queries}"
    )
    print(
        f"{parameter_name}\tbuild_seconds\tmean_latency_ms\tp95_latency_ms\tmean_recall_at_k"
    )

    for value in args.values:
        if args.index_type == "hnsw":
            settings.hnsw_ef_search = value
        else:
            settings.ivfflat_probes = value

        stats = run_benchmark(
            store=store,
            vectors=vectors,
            buckets=buckets,
            query_vectors=query_vectors,
            top_k=args.top_k,
            index_type=args.index_type,
        )
        print(
            f"{value}\t"
            f"{stats.build_seconds:.4f}\t"
            f"{stats.mean_latency_ms:.4f}\t"
            f"{stats.p95_latency_ms:.4f}\t"
            f"{stats.mean_recall_at_k:.4f}"
        )


if __name__ == "__main__":
    main()
