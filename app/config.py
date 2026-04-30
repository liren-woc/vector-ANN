from __future__ import annotations

import os
from dataclasses import dataclass


def _load_dotenv(dotenv_path: str = ".env") -> None:
    if not os.path.exists(dotenv_path):
        return
    with open(dotenv_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


@dataclass(slots=True)
class Settings:
    database_url: str
    embedding_dim: int
    embedding_backend: str
    embedding_model: str
    embedding_cache_dir: str | None
    distance_metric: str
    hnsw_m: int
    hnsw_ef_construction: int
    hnsw_ef_search: int
    ivfflat_lists: int
    ivfflat_probes: int

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        return cls(
            database_url=os.getenv(
                "DATABASE_URL",
                "postgresql://postgres:postgres@localhost:5432/vector_lab",
            ),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "128")),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "fastembed").lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            embedding_cache_dir=os.getenv("EMBEDDING_CACHE_DIR") or None,
            distance_metric=os.getenv("DISTANCE_METRIC", "cosine").lower(),
            hnsw_m=int(os.getenv("HNSW_M", "16")),
            hnsw_ef_construction=int(os.getenv("HNSW_EF_CONSTRUCTION", "64")),
            hnsw_ef_search=int(os.getenv("HNSW_EF_SEARCH", "64")),
            ivfflat_lists=int(os.getenv("IVFFLAT_LISTS", "100")),
            ivfflat_probes=int(os.getenv("IVFFLAT_PROBES", "10")),
        )

    def operator_class(self) -> str:
        mapping = {
            "cosine": "vector_cosine_ops",
            "l2": "vector_l2_ops",
            "ip": "vector_ip_ops",
        }
        if self.distance_metric not in mapping:
            raise ValueError(f"Unsupported DISTANCE_METRIC: {self.distance_metric}")
        return mapping[self.distance_metric]

    def distance_operator(self) -> str:
        mapping = {
            "cosine": "<=>",
            "l2": "<->",
            "ip": "<#>",
        }
        if self.distance_metric not in mapping:
            raise ValueError(f"Unsupported DISTANCE_METRIC: {self.distance_metric}")
        return mapping[self.distance_metric]
