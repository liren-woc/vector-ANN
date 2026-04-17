from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.benchmark import generate_clustered_vectors
from app.config import Settings
from app.pgvector_store import PgVectorStore


settings = Settings.from_env()
store = PgVectorStore(settings)
app = FastAPI(title="Vector ANN Lab Demo")


class GenerateRequest(BaseModel):
    rows: int = Field(default=20000, ge=1000, le=200000)
    dim: int = Field(default=128, ge=16, le=1024)
    clusters: int = Field(default=24, ge=2, le=256)
    seed: int = Field(default=42, ge=0, le=10_000_000)


class QueryRequest(BaseModel):
    mode: Literal["flat", "hnsw", "ivfflat"]
    query_id: int = Field(ge=1)
    top_k: int = Field(default=10, ge=1, le=50)


@app.on_event("startup")
def on_startup() -> None:
    store.ensure_schema()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    html_path = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict[str, object]:
    store.ensure_schema()
    return {
        "rows": store.fetch_ann_demo_row_count(),
        "embedding_dim": settings.embedding_dim,
        "distance_metric": settings.distance_metric,
        "database_url": settings.database_url,
        "hnsw_ef_search": settings.hnsw_ef_search,
        "ivfflat_probes": settings.ivfflat_probes,
    }


@app.post("/api/generate")
def generate_data(payload: GenerateRequest) -> dict[str, object]:
    if payload.dim != settings.embedding_dim:
        raise HTTPException(
            status_code=400,
            detail=f"当前演示系统固定使用 {settings.embedding_dim} 维向量，请保持 dim={settings.embedding_dim}",
        )
    settings.embedding_dim = payload.dim
    store.ensure_schema()
    vectors, buckets, _ = generate_clustered_vectors(
        rows=payload.rows,
        dim=payload.dim,
        queries=8,
        clusters=payload.clusters,
        seed=payload.seed,
    )
    store.reset_ann_demo_tables()
    inserted = store.insert_ann_demo_vectors(vectors, buckets)
    build_stats = store.create_ann_demo_indexes()
    return {
        "rows": inserted,
        "dim": payload.dim,
        "clusters": payload.clusters,
        **build_stats,
    }


@app.post("/api/query")
def run_query(payload: QueryRequest) -> dict[str, object]:
    try:
        return store.ann_demo_query(
            mode=payload.mode,
            query_id=payload.query_id,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
