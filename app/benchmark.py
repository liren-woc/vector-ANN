from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from app.pgvector_store import PgVectorStore


@dataclass(slots=True)
class BenchmarkStats:
    index_type: str
    build_seconds: float
    mean_latency_ms: float
    p95_latency_ms: float
    mean_recall_at_k: float


def generate_clustered_vectors(
    rows: int,
    dim: int,
    queries: int,
    clusters: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, dim), dtype=np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    buckets = rng.integers(0, clusters, size=rows)
    vectors = centers[buckets] + 0.08 * rng.standard_normal((rows, dim), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    query_buckets = rng.integers(0, clusters, size=queries)
    query_vectors = centers[query_buckets] + 0.08 * rng.standard_normal((queries, dim), dtype=np.float32)
    query_vectors /= np.linalg.norm(query_vectors, axis=1, keepdims=True)
    return vectors.astype(np.float32), buckets.astype(np.int32), query_vectors.astype(np.float32)


def exact_top_k(vectors: np.ndarray, query_vectors: np.ndarray, top_k: int) -> list[list[int]]:
    similarities = query_vectors @ vectors.T
    top_k_idx = np.argpartition(-similarities, kth=top_k - 1, axis=1)[:, :top_k]
    exact_results: list[list[int]] = []
    for row_similarities, candidates in zip(similarities, top_k_idx, strict=True):
        ordered = candidates[np.argsort(-row_similarities[candidates])]
        exact_results.append((ordered + 1).tolist())
    return exact_results


def recall_at_k(expected: list[int], actual: list[int]) -> float:
    expected_set = set(expected)
    actual_set = set(actual)
    return len(expected_set & actual_set) / max(1, len(expected_set))


def run_benchmark(
    store: PgVectorStore,
    vectors: np.ndarray,
    buckets: np.ndarray,
    query_vectors: np.ndarray,
    top_k: int,
    index_type: str,
) -> BenchmarkStats:
    store.reset_benchmark_vectors()
    store.insert_benchmark_vectors(vectors, buckets)
    build_seconds = store.create_benchmark_index(index_type=index_type)

    exact_results = exact_top_k(vectors, query_vectors, top_k)
    latencies_ms: list[float] = []
    recalls: list[float] = []

    for expected, query_vector in zip(exact_results, query_vectors, strict=True):
        started = perf_counter()
        actual = store.search_benchmark(query_vector, top_k=top_k, index_type=index_type)
        latencies_ms.append((perf_counter() - started) * 1000)
        recalls.append(recall_at_k(expected, actual))

    return BenchmarkStats(
        index_type=index_type,
        build_seconds=build_seconds,
        mean_latency_ms=float(np.mean(latencies_ms)),
        p95_latency_ms=float(np.percentile(latencies_ms, 95)),
        mean_recall_at_k=float(np.mean(recalls)),
    )
