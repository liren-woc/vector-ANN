from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.benchmark import generate_clustered_vectors
from app.config import Settings
from app.embeddings import build_embedder
from app.pgvector_store import PgVectorStore
from app.rag_eval_utils import parse_claim_markdown, parse_doc_markdown_records
from app.rag_utils import chunk_text, synthesize_answer


settings = Settings.from_env()
store = PgVectorStore(settings)
embedder = build_embedder(
    dim=settings.embedding_dim,
    preferred_backend=settings.embedding_backend,
    model_name=settings.embedding_model,
    cache_dir=settings.embedding_cache_dir,
)
app = FastAPI(title="Vector ANN Lab Demo")
UPLOAD_DIR = Path(__file__).resolve().parents[1] / "data" / "rag_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class GenerateRequest(BaseModel):
    rows: int = Field(default=20000, ge=1000, le=200000)
    dim: int = Field(default=128, ge=16, le=1024)
    clusters: int = Field(default=24, ge=2, le=256)
    seed: int = Field(default=42, ge=0, le=10_000_000)


class QueryRequest(BaseModel):
    mode: Literal["flat", "hnsw", "ivfflat"]
    query_id: int = Field(ge=1)
    top_k: int = Field(default=10, ge=1, le=1000)


class RagQueryRequest(BaseModel):
    mode: Literal["flat", "hnsw", "ivfflat"]
    query_text: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=50)


class AnnPresetRequest(BaseModel):
    preset: Literal["high_recall", "fast_approx"]


@app.on_event("startup")
def on_startup() -> None:
    store.ensure_schema()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    html_path = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/rag", response_class=HTMLResponse)
def rag_page() -> str:
    html_path = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict[str, object]:
    store.ensure_schema()
    rag_stats = store.fetch_rag_stats()
    return {
        "rows": store.fetch_ann_demo_row_count(),
        "rag_chunk_count": rag_stats["chunk_count"],
        "rag_doc_count": rag_stats["doc_count"],
        "embedding_dim": settings.embedding_dim,
        "embedding_backend": embedder.backend_name,
        "embedding_model": settings.embedding_model,
        "distance_metric": settings.distance_metric,
        "database_url": settings.database_url,
        "hnsw_ef_search": settings.hnsw_ef_search,
        "ivfflat_probes": settings.ivfflat_probes,
    }


@app.post("/api/ann/preset")
def set_ann_preset(payload: AnnPresetRequest) -> dict[str, object]:
    if payload.preset == "high_recall":
        settings.hnsw_ef_search = 256
        settings.ivfflat_probes = 12
    elif payload.preset == "fast_approx":
        settings.hnsw_ef_search = 24
        settings.ivfflat_probes = 2
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported preset: {payload.preset}")

    return {
        "preset": payload.preset,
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


@app.post("/api/rag/upload")
async def upload_rag_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=320),
    overlap: int = Form(default=60),
) -> dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing file name")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".txt", ".md"}:
        raise HTTPException(status_code=400, detail="Only .txt and .md files are supported")

    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Please upload UTF-8 encoded text") from exc

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise HTTPException(status_code=400, detail="Uploaded file is empty after chunking")

    safe_name = Path(file.filename).name
    (UPLOAD_DIR / safe_name).write_text(text, encoding="utf-8")

    record_blocks = parse_doc_markdown_records(text) if suffix == ".md" else []
    if record_blocks:
        rows: list[dict[str, object]] = []
        texts_to_fit: list[str] = []
        for record in record_blocks:
            record_chunks = chunk_text(record["content"], chunk_size=chunk_size, overlap=overlap)
            for idx, chunk in enumerate(record_chunks, start=1):
                rows.append(
                    {
                        "doc_name": safe_name,
                        "doc_id": record["doc_id"],
                        "chunk_index": idx,
                        "content": chunk,
                    }
                )
                texts_to_fit.append(chunk)
    else:
        rows = [
            {
                "doc_name": safe_name,
                "doc_id": None,
                "chunk_index": idx,
                "content": chunk,
            }
            for idx, chunk in enumerate(chunks, start=1)
        ]
        texts_to_fit = chunks

    embedder.fit_texts(texts_to_fit)
    for row in rows:
        row["embedding"] = embedder.embed_text(str(row["content"]))

    store.ensure_schema()
    store.reset_rag_tables()
    inserted = store.insert_rag_chunks(rows)
    build_stats = store.create_rag_indexes()
    return {
        "doc_name": safe_name,
        "chunk_count": inserted,
        "chunk_size": chunk_size,
        "overlap": overlap,
        **build_stats,
    }


@app.post("/api/rag/query")
def run_rag_query(payload: RagQueryRequest) -> dict[str, object]:
    query_vector = embedder.embed_text(payload.query_text)
    baseline = store.rag_query("flat", query_vector=query_vector, top_k=payload.top_k)
    if payload.mode == "flat":
        result = baseline
    else:
        result = store.rag_query(payload.mode, query_vector=query_vector, top_k=payload.top_k)

    baseline_ids = {item["id"] for item in baseline["results"]}
    result_ids = {item["id"] for item in result["results"]}
    overlap = len(baseline_ids & result_ids) / max(1, len(baseline_ids))
    answer = synthesize_answer(payload.query_text, result["results"])

    return {
        **result,
        "query_text": payload.query_text,
        "answer": answer,
        "quality_against_flat": overlap,
        "flat_execution_time_ms": baseline["execution_time_ms"],
        "flat_topk_ids": sorted(baseline_ids),
    }


@app.post("/api/rag/evaluate-claims")
async def evaluate_rag_claims(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing file name")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".txt", ".md"}:
        raise HTTPException(status_code=400, detail="Only .txt and .md files are supported")

    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Please upload UTF-8 encoded text") from exc

    claims = parse_claim_markdown(text)
    if not claims:
        raise HTTPException(status_code=400, detail="No claim blocks found in uploaded markdown")

    modes = ("flat", "hnsw", "ivfflat")
    top_k = 3
    summary: dict[str, dict[str, object]] = {}
    for mode in modes:
        total_hit = 0
        total_recall = 0.0
        total_mrr = 0.0
        total_time = 0.0
        samples: list[dict[str, object]] = []

        for claim in claims:
            query_vector = embedder.embed_text(claim.claim_text)
            result = store.rag_query(mode, query_vector=query_vector, top_k=top_k)

            ranked_doc_ids: list[str] = []
            for item in result["results"]:
                doc_id = item.get("doc_id")
                if doc_id and doc_id not in ranked_doc_ids:
                    ranked_doc_ids.append(doc_id)
                if len(ranked_doc_ids) >= top_k:
                    break

            hit = any(doc_id in claim.gold_doc_ids for doc_id in ranked_doc_ids)
            recall = len(set(ranked_doc_ids) & set(claim.gold_doc_ids)) / max(1, len(set(claim.gold_doc_ids)))
            mrr = 0.0
            for rank, doc_id in enumerate(ranked_doc_ids, start=1):
                if doc_id in claim.gold_doc_ids:
                    mrr = 1.0 / rank
                    break

            total_hit += int(hit)
            total_recall += recall
            total_mrr += mrr
            total_time += float(result["execution_time_ms"] or 0.0)

            if len(samples) < 6:
                samples.append(
                    {
                        "claim_id": claim.claim_id,
                        "claim_text": claim.claim_text,
                        "gold_doc_ids": claim.gold_doc_ids,
                        "retrieved_doc_ids": ranked_doc_ids,
                        "hit": hit,
                    }
                )

        n = len(claims)
        summary[mode] = {
            "claim_count": n,
            "top_k": top_k,
            "hit_rate": total_hit / n,
            "avg_recall": total_recall / n,
            "mrr": total_mrr / n,
            "avg_time_ms": total_time / n,
            "samples": samples,
        }

    return {
        "claims_file": Path(file.filename).name,
        "claim_count": len(claims),
        "top_k": top_k,
        "results": summary,
    }
