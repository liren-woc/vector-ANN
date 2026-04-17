# Vector ANN Lab

一个围绕“AI 赋能数据库 / 向量数据库 ANN 查询优化”的可落地项目。它把两个目标放在同一套工程里：

1. 文档检索演示：用 `PostgreSQL + pgvector` 搭一个最小可用的向量检索系统。
2. ANN 优化实验：对比 `Flat / HNSW / IVFFLAT` 的查询延迟、召回率和参数影响，直接为综述/PPT 提供实验素材。
3. Web 可视化演示：浏览器里切换 `Flat / HNSW / IVFFLAT`，展示 SQL、执行计划和耗时差异。

## 项目结构

```text
vector-ann-lab/
├─ app/
│  ├─ benchmark.py
│  ├─ config.py
│  ├─ embeddings.py
│  └─ pgvector_store.py
├─ data/demo_corpus.jsonl
├─ scripts/
│  ├─ benchmark_ann.py
│  ├─ init_db.py
│  ├─ load_demo_corpus.py
│  ├─ search_demo.py
│  ├─ start_web_demo.ps1
│  └─ sweep_ann_params.py
├─ frontend/index.html
├─ sql/001_init.sql
├─ .env.example
└─ requirements.txt
```

## 你能得到什么

- 一个可直接接 PostgreSQL 的向量检索项目骨架
- 一个不依赖大模型 API 的本地哈希嵌入器，便于先跑通链路
- 一个面向 ANN 参数调优的基准测试脚本
- 一套可写入综述的核心指标：`Recall@K`、`P50/P95 latency`、索引构建耗时

## 环境要求

1. Python 3.10+
2. PostgreSQL 15+，并安装 `pgvector` 扩展
3. 可连接的数据库，例如：
   - `postgresql://postgres:postgres@localhost:5432/vector_lab`

当前工作区没有 Docker、也没有 `psql`，所以项目按“外部 PostgreSQL 已就绪”设计。如果你后面装了 PostgreSQL 或 Docker，我可以继续把环境一并落地。

这台机器上我已经补了一套可运行的本地环境：

- PostgreSQL 环境：`D:\vector_ann_lab_conda_pg`
- 数据目录：`D:\vector_ann_lab_pgdata`
- 监听端口：`5433`
- 项目配置文件：[.env](</d:/操作系统/vector-ann-lab/.env>)

## 安装依赖

```powershell
cd d:\操作系统\vector-ann-lab
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

## 初始化数据库

```powershell
python .\scripts\init_db.py
```

这个脚本会：

- 创建 `vector` 扩展
- 创建 `documents` 表
- 创建 `benchmark_vectors` 表

如果你要手动启动/停止本地 PostgreSQL：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_local_pg.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\stop_local_pg.ps1
```

## 载入演示语料并检索

```powershell
python .\scripts\load_demo_corpus.py
python .\scripts\search_demo.py "HNSW 和 IVFFLAT 有什么区别"
```

## 运行 ANN 基准测试

默认会：

- 生成带簇结构的合成向量数据
- 用 numpy 计算精确 Top-K 作为 ground truth
- 分别测试 `flat`、`hnsw`、`ivfflat`
- 输出延迟与平均 `Recall@K`

```powershell
python .\scripts\benchmark_ann.py --rows 5000 --queries 100 --dim 128 --top-k 10
```

如果你要专门研究参数调优：

```powershell
python .\scripts\sweep_ann_params.py --index-type hnsw --values 16 32 64 128
python .\scripts\sweep_ann_params.py --index-type ivfflat --values 4 8 16 32
```

示例输出字段：

- `index_type`
- `build_seconds`
- `mean_latency_ms`
- `p95_latency_ms`
- `mean_recall_at_k`

## 运行 Web 演示

先确认本地 PostgreSQL 已启动。如果你沿用我当前这台机器上的配置：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_local_pg.ps1
```

然后启动 Web 服务：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_demo.ps1
```

浏览器访问：

```text
http://127.0.0.1:8000
```

页面支持：

- 一键生成大规模演示数据
- 切换 `Flat / HNSW / IVFFLAT`
- 展示实际 SQL
- 展示 `EXPLAIN ANALYZE`
- 展示 `DB Execution Time / Wall Time`
- 展示 Top-K 结果

## 适合写进综述/PPT 的实验点

1. `Flat vs HNSW vs IVFFLAT`
2. `HNSW ef_search` 对召回和延迟的影响
3. `IVFFLAT probes` 对召回和延迟的影响
4. 不同数据规模下的转折点：`1e4 / 1e5 / 1e6`
5. 向量维度变化对索引构建与查询性能的影响

## 后续建议扩展

- 扩展为 `RAG demo`：接入真实 embedding 模型与 rerank
- 扩展为 `Hybrid Search`：BM25 + 向量检索 + 元数据过滤
- 扩展为第二项目：`pgvector vs Qdrant` 对比实验，用于“数据库内扩展 vs 专用向量库”讨论

## 参考

- JavaGuide: https://javaguide.cn/ai/rag/rag-vector-store.html
- pgvector: https://github.com/pgvector/pgvector
- ANN Benchmarks: https://ann-benchmarks.com/
