# Checkpoint 1 · Retrieval verification

On 22 November 2026, all four acceptance tests passed using two independently initialized native Windows PostgreSQL 16.15 servers, pgvector 0.8.6 and the pinned BGE and MiniLM CPU checkpoints. The run took 96.43 seconds with cached weights on an AMD Ryzen 7 260. Compose v5.8.0 validated the service definitions. Container boot, tmpfs operation and Phoenix startup remain unverified. The Docker engine pipe was absent and the registered Ubuntu WSL distribution could not mount its missing virtual disk.

## PASS/FAIL checklist

| Check | Pass condition | Native observation |
|---|---|---|
| 1.1 Repeatability | All 20 queries have identical ordered top-20 dense IDs, distances within absolute tolerance 0.000001, and identical final top five after opposite insertion orders | PASS. Largest distance difference was zero. A separate 21-way equal-distance tie at the cutoff also passed. |
| 1.2 Planner | The CI dense query uses a sequential scan. The production dense query uses an index scan on `idx_chunks_hnsw` with strict iterative scanning and `ef_search=100` | PASS. Both JSON plans are in the pytest report. |
| 1.3 Identifier | The unique target for `enable_bitmapscan` ranks first after fusion and reranking, matching or beating the dense rank | PASS. Dense rank 5, fused rank 1, final rank 1. |
| 1.4 ANN fidelity | Mean HNSW Recall@10 across 50 distinct queries ≥ 0.95, with the exact and ANN plans checked for each query | PASS. 1.000, or 500/500 exact neighbor memberships recovered. HNSW P95 1.916 ms and exact P95 1.794 ms. |
| Container acceptance | Both Compose clusters start, schema initializes, all four tests pass with exit code 0 on those clusters | Pending Docker execution log. |

The evidence includes per-query IDs, both cluster identifiers, versions and planned access paths. Latencies include transaction-local planner settings, the dense SELECT and fetching rows over loopback on an open connection. Encoding, connection setup, EXPLAIN, fusion and reranking are outside that timing. The 50 probes are authored test inputs covering the four repository documents. The corpus consists of 22 chunks. Neither the probes nor the content establish production traffic representativeness. [Pytest report](../artifacts/checkpoint_1_report.json) · [Index audit](../artifacts/checkpoint_1_index_audit.json)

## Reproduce with Docker

Use PowerShell from the repository root with a running Linux Docker engine, Docker Compose, and uv. The published image tags in the brief can move. The image-ID command below records the resolved versions. Use the two disposable databases created by these commands. The seeder replaces the selected database's `rag_chunks` in a transaction. The tests create and remove uniquely named databases inside each cluster. The Compose development role has the necessary privileges.

```powershell
uv venv --python 3.11 .venv-cp1
uv pip install --python .venv-cp1/Scripts/python.exe -r requirements-cp1.txt
$py = ".\.venv-cp1\Scripts\python.exe"
$env:OMP_NUM_THREADS = "3"
$env:MKL_NUM_THREADS = "3"

$env:PGPORT_HOST = "55431"
docker compose -p sentinel-cp1-a config --quiet
docker compose -p sentinel-cp1-a up -d --wait postgres phoenix
docker compose -p sentinel-cp1-a images
docker compose -p sentinel-cp1-a exec -T postgres psql -U sentinel_dev -d sentinel_db -c "SELECT version(), extversion FROM pg_extension WHERE extname='vector'"
docker inspect --format '{{json .HostConfig.Tmpfs}}' (docker compose -p sentinel-cp1-a ps -q postgres)
$env:PGPORT_HOST = "55432"
docker compose -p sentinel-cp1-b up -d --wait postgres

$env:DATABASE_URL = "postgresql://sentinel_dev:sentinel_dev_password@127.0.0.1:55431/sentinel_db"
$env:CP1_SECOND_DATABASE_URL = "postgresql://sentinel_dev:sentinel_dev_password@127.0.0.1:55432/sentinel_db"
$env:CI_EXACT_KNN = "true"
New-Item -ItemType Directory -Force artifacts | Out-Null
& $py scripts/seed_ephemeral_db.py
if ($LASTEXITCODE) { throw "Seeding failed" }
& $py -m src.sentinel_rag.db.index_audit --output artifacts/checkpoint_1_cli_audit.json
if ($LASTEXITCODE) { throw "Standalone index audit failed" }
& $py -m pytest tests/test_cp1_db_determinism.py --json-report --json-report-file=artifacts/checkpoint_1_report.json
if ($LASTEXITCODE) { throw "Checkpoint 1 failed" }
```

To release the disposable services after retaining the log and JSON reports:

```powershell
$env:PGPORT_HOST = "55432"
docker compose -p sentinel-cp1-b down
$env:PGPORT_HOST = "55431"
docker compose -p sentinel-cp1-a down
```

The first execution downloads two model snapshots. Keep the Hugging Face cache for repeat runs. Use `HF_HUB_OFFLINE=1` only after the pinned weights have loaded once. A model-load failure is an error on the Checkpoint 1 path. On a port conflict, change the host port and its matching connection URL together. For startup errors, inspect `docker compose -p sentinel-cp1-a logs postgres phoenix`. CPU execution needs no API key or GPU. The checkpoint uses the schema's 384-dimensional vectors. Changing the embedding dimension requires a matching schema, index, validation change and corpus rebuild.
