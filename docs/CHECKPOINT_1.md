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

## Executed architecture

1. The seeder reads four UTF-8 Markdown files in sorted order. Configuration specifies 512-character windows with 64-character overlap. The ID covers source document, chunk ordinal and LF-normalized text in an unambiguous SHA-256 input. The real BGE model encodes each passage. The seeder writes chunks, embeddings, full-text vectors and indexes in PostgreSQL. The repeatability experiment deliberately reverses file order on its second independent server. [Seeder](../scripts/seed_ephemeral_db.py) · [Database schema](../src/sentinel_rag/db/schema.sql)
2. A query enters the same PostgreSQL retriever that the existing graph factory selects when a PostgreSQL URL is configured. It embeds the BGE retrieval instruction plus query, obtains up to 20 dense neighbors and up to 20 English full-text hits from one repeatable-read snapshot, and computes weighted reciprocal rank fusion. The two weights default to 1. Each result retains the available branch ranks, fused score, and cosine distance when the dense list included it. [Retriever](../src/sentinel_rag/db/retriever.py) · [Factory](../src/db/vector_store.py)
3. The neural cross-encoder scores up to 20 fused query-passage pairs. Final results sort by descending rerank score, then fused score, then chunk ID. The normal factory returned the five requested chunks in a separate live production-mode query. Model scores are ordering signals. Calibration as probabilities of relevance would require labeled data. [Reranker](../src/sentinel_rag/reranker/cross_encoder.py)
4. The auditor compares the two dense paths before fusion. It alternates which runs first, checks both plans, and retains raw neighbor IDs and timings. All 50 exact top-ten lists also agreed with an independent NumPy float64 brute-force calculation. Its largest absolute distance discrepancy was 1.80 × 10⁻⁷. [Audit utility](../src/sentinel_rag/db/index_audit.py) · [Queries](../tests/fixtures/cp1_index_queries.txt) · [Acceptance tests](../tests/test_cp1_db_determinism.py)

## Mathematical scope and prior art

Cosine distance is one minus the normalized dot product for finite nonzero vectors. Exact mode sorts by distance and the bytewise chunk ID, which gives a total order on a fixed input. The repeatability result applies to this corpus, software, CPU and pinned models. In production mode the code discourages sequential scans only for the dense search so even the tiny validation corpus exercises HNSW. Iterative scanning can stop at its tuple or memory limit. Strict ordering alone provides no lower bound on filtered recall. [pgvector iterative scans](https://github.com/pgvector/pgvector#iterative-index-scans)

For each candidate, each ranked list containing it contributes its nonnegative weight divided by 60 plus its one-based rank, i.e. `weight / (60 + rank)`. Missing branches contribute zero. Thus a hit with both ranks equal to one attains the maximum possible score of `(w_vec + w_lex) / 61`. ANN Recall@10 is the cardinality of the intersection with the exact ten divided by ten, averaged equally across queries. Short ANN lists lose credit for missing IDs. The audit rejects a corpus too small for a nontrivial comparison. These measures answer different questions from document relevance or answer correctness.

| Source and access | Evidence bearing on this checkpoint |
|---|---|
| Cormack, Clarke and Büttcher, SIGIR 2009. Original two-page paper retrieved. DOI 10.1145/1571941.1572114. | Introduced the reciprocal-rank sum and examined k=60 on TREC and LETOR rankings. Those experiments supply prior art for fusion. They do not measure this corpus. [Paper](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) |
| Malkov and Yashunin, arXiv 2016, revised 2018. Abstract reviewed. | Describes a hierarchical proximity graph and approximate nearest-neighbor experiments. Sentinel uses the pgvector implementation. [Paper](https://arxiv.org/abs/1603.09320) |
| Nogueira and Cho, arXiv 2019. Abstract reviewed. | Demonstrates pretrained query-passage reranking on TREC-CAR and MS MARCO, reporting 27% relative MRR@10 improvement over the earlier MS MARCO result. Different model, dataset and endpoint preclude a numerical comparison here. [Paper](https://arxiv.org/abs/1901.04085) |
| PostgreSQL 16 and pgvector documentation. Relevant implementation sections reviewed. | PostgreSQL implements cover-density ranking through `ts_rank_cd`. Calling it BM25 would misdescribe the scoring rule. pgvector already documents hybrid full-text search, RRF, cross-encoders and exact-versus-approximate recall monitoring. [PostgreSQL ranking](https://www.postgresql.org/docs/16/textsearch-controls.html#TEXTSEARCH-RANKING) · [Hybrid search](https://github.com/pgvector/pgvector#hybrid-search) · [Index monitoring](https://github.com/pgvector/pgvector#monitoring) |
| BAAI and Sentence Transformers model cards. Model identities and revisions checked. | Released neural checkpoints provide both inference stages. Both loaded and consumed the versioned texts locally. [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) · [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) |

Checkpoint 1 is a working integration of established methods on the native test host. It supplies a reproducible insertion-order and index-plan regression test. The narrow prior-art check establishes that the constituent retrieval algorithms and index comparison predate this project. Scientific originality of the full CI system, production superiority, publication readiness and cost savings remain open. A discriminating future experiment would hold corpus and generator fixed, independently vary ANN construction and a true retrieval fault, then measure detection and false-block rates on held-out questions against dense-only, hybrid and exact-reference gates. Filter selectivity, index size and repeated builds matter because 22 chunks fit inside the configured HNSW search breadth of 100.

## Audit findings and boundaries

The starting revision was `79400a4b3d3cbb07a2b187aedc58cf0700c21d93` with 47 tracked files. This checkpoint traced the seeder, storage schema, retrieval, reranking, graph factory, and relevant tests and configuration. The later graph, evaluators, production instrumentation, workflows and benchmark evidence have received an initial source inspection. They still require their own checkpoint audits and executions.

| Severity | Finding at the starting revision | Disposition |
|---|---|---|
| High | `src/db/vector_store.py:78` and `src/reranker/cross_encoder.py:67` silently changed model algorithms on load failure. | Neural paths now propagate model-load errors. Explicit offline fixtures remain available for legacy tests. Pinned real weights were loaded and scored on CPU. |
| High | `src/db/vector_store.py:143` returned a dense list without lexical retrieval or RRF. `src/db/schema.sql` lacked a text-search column and GIN index. | The PostgreSQL factory and canonical schema now use both paths. The identifier improved four ranks on this corpus. |
| Medium | `scripts/seed_ephemeral_db.py:108` truncated the hash to 16 hexadecimal characters. The splitter also discarded configured overlap on separator paths. The original Dockerfile seeded offline JSON during build. | The ephemeral seeder now retains all 64 hex digits, enforces overlap, and validates embeddings. The new Compose seed service targets PostgreSQL at runtime when starting the API stack. Docker runtime confirmation is pending. |
| High | All 100 stored baseline records exactly match a fresh call to the seeded fixture generator in `scripts/synthesize_goldens.py:182`. Lines 53 and 82 of `scripts/fault_injection_benchmark.py` directly perturb metric values. | Historical tables are labeled as simulations. They cannot establish fault detection or causal attribution. |
| High | The PR file contains 100 rows but only 18 distinct prompts after stripping generated variant labels. The nightly file repeats 100 raw prompts across 1,000 rows. | Checkpoint 1 uses a separate versioned set of 50 explicit probes. Validation of real-world query diversity and held-out relevance remains pending. |
| High | The legacy Holm helper continues after a non-rejection. At alpha 0.05 it flags the final two of [0.020, 0.021, 0.022, 0.023] even though the first ordered p-value exceeds 0.05/4. The blocking expression also ignores the computed Holm decision. | Confirmed independently of the retrieval path. Statistical gate repair and evaluation belong to Checkpoint 5. [Gate implementation](../scripts/gatekeeper.py) |
| Open | The existing graph can select a rule-based generator. This run made no generator, judge, Phoenix trace, GitHub Actions, or full API claims. | Checkpoint 2 and later implementation are gated on the user's Docker test log. A system-wide literature search, line-by-line downstream audit and final scientific verdict remain pending. |

The configured lexical branch uses the English text-search dictionary. Subword identifiers, multilingual text, duplicate documents at ANN rank ten, selective filters, empty categories and changes in model revision can affect outcomes. Connection and planner settings are transaction-local and connections close before neural reranking. Load testing, concurrent writes, connection pooling and cross-platform numerical repeatability have yet to be measured. The exact-ID overlap metric counts substitutions at tied distances as misses. [PostgreSQL text search](https://www.postgresql.org/docs/16/textsearch-controls.html)
