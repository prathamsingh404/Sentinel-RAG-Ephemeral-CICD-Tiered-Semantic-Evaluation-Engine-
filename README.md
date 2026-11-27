# Sentinel-RAG: Ephemeral CI/CD & Tiered Semantic Evaluation Engine for Agentic RAG

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20pgvector-336791.svg)](https://github.com/pgvector/pgvector)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%200.2%2B-orange.svg)](https://github.com/langchain-ai/langgraph)
[![DeepEval](https://img.shields.io/badge/Evaluation-DeepEval%20%7C%20Pytest-green.svg)](https://github.com/confident-ai/deepeval)
[![OpenTelemetry](https://img.shields.io/badge/Telemetry-OpenInference%20%26%20Phoenix-blueviolet.svg)](https://github.com/Arize-ai/phoenix)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Verification status.** A native PostgreSQL 16 run completed all 1,000 nightly cases in 28m 50s with HNSW, a rule-based generator and the local lexical evaluator. All 1,000 case IDs and their scores were checked. The 1,000 rows repeat 100 inputs. The PR suite also completed all 100 cases, while its separate semantic gate blocked on the synthetic reference and configured quality floors. Phoenix received a trace linking an API response to its retrieval and generation steps. Docker Compose configuration was checked. Full Compose startup, live OpenAI judge quality, production reliability and cost savings still need independent measurements. [Retrieval audit and reproduction commands](docs/CHECKPOINT_1.md)

On 27 November 2026 the final 100-case PR run scored **0.523 contextual precision** against a 0.700 floor and **0.585 answer relevancy** against a 0.750 floor. Contextual recall averaged 0.700 and also fell below the synthetic reference. Faithfulness averaged 1.000 under the lexical scorer. Those values describe the local generator and scorer on the bundled cases.

**Contribution.** Sentinel-RAG is an integration of established methods. The repository-specific work is the repeatable comparison of exact and approximate retrieval, followed by separate per-case checks and a statistical gate in CI. The graph uses prompted or rule-based critique. The original Self-RAG method trains reflection tokens, and the original CRAG method includes corrective retrieval actions beyond query rewriting. Ragas and DeepEval already provide RAG evaluation and CI workflows. The current evidence supports an engineering demonstration. A research contribution would require a distinct method and controlled comparisons on independent queries. [Self-RAG](https://arxiv.org/abs/2310.11511) · [CRAG](https://arxiv.org/abs/2401.15884) · [Ragas](https://arxiv.org/abs/2309.15217) · [DeepEval CI](https://deepeval.com/docs/evaluation-unit-testing-in-ci-cd)

---

## 1. Executive Summary & Problem Statement

Building a basic Retrieval-Augmented Generation (RAG) prototype is straightforward; maintaining deterministic reliability across continuous production deployments is the defining challenge of modern MLOps.

### 1.1 Why Naive RAG and Traditional CI/CD Fail in Production
1. **Fragility of Linear RAG Pipelines:** Traditional RAG architectures execute a strictly linear retrieve-then-generate Directed Acyclic Graph (DAG). They fail silently when initial vector retrieval surfaces irrelevant chunks, when user prompts require multi-hop synthesis across disparate documents, or when queries are poorly phrased.
2. **Silent Semantic Regressions in CI/CD:** Standard Continuous Integration (CI) pipelines validate syntax, compilation, and HTTP 200 status codes. In AI applications, severe regressions are triggered by non-code changes: tweaking a prompt template, adjusting chunk size from 512 to 256 tokens, swapping embedding models, or modifying top-$K$ reranker thresholds. Traditional unit tests pass completely while the model begins hallucinating or dropping critical context in production.
3. **The Cost and Latency Wall of Naive LLM-as-a-Judge:** Running frontier LLM-as-a-Judge evaluations across thousands of test cases on every single Git commit is financially unsustainable and introduces 20–30 minute CI bottlenecks that paralyze developer velocity. Furthermore, LLM judges exhibit inherent stochastic variance, leniency, and self-preference bias, meaning a single static threshold check often triggers false-positive build failures.
4. **Index Non-Determinism in Vector Databases:** Evaluating retrieval changes against a live, mutating production vector database—or using Approximate Nearest Neighbor (ANN) indices like HNSW with unseeded graph construction—introduces recall variance that makes it impossible to isolate whether an accuracy drop was caused by code changes or index approximation drift.

### 1.2 The Sentinel-RAG Solution
**Project Sentinel-RAG** is a self-correcting Agentic RAG runtime paired with an automated, ephemeral GitOps quality gate and unified OpenTelemetry observability engine. It combines a cyclic **Corrective & Self-Reflective RAG (CRAG + Self-RAG)** state machine with two evaluation workflows in GitHub Actions and optional trace export from the API.

On matching pull requests targeting `main`, GitHub Actions seeds a disposable pgvector database and evaluates 100 synthetic cases. The gate compares four score distributions against a checked-in synthetic reference and reports which metrics triggered a block. GitHub branch protection determines whether a failing check prevents merging.

---

## 2. Architecture and evaluation

```mermaid
flowchart TD
    subgraph PRGate["Tier 1: Ephemeral GitHub Actions PR Gate"]
        A[Git PR Push] --> B[Spin Ephemeral pgvector Container in tmpfs]
        B --> C[Seed Technical Corpus with SHA-256 Hashing]
        C --> D[Force Exact-KNN Scan: SET enable_indexscan = off]
        D --> E[Run 100-Sample Curated Golden Dataset]
        E --> F[Compute RAG Triad: CP, CR, Faithfulness, AR]
        F --> G[Statistical Drift Gatekeeper: Welch t-test + Cohen d]
        G --> H{Statistically Significant Regression?}
        H -- Yes --> I[Publish Report & Fail Check]
        H -- No --> J[Publish Passing Check]
    end

    subgraph AgentRuntime["Sentinel-RAG Cyclic State Machine"]
        K[START] --> L[Retrieve & Cross-Encoder Rerank]
        L --> M[CRAG Retrieval Evaluator]
        M -- Irrelevant --> N[Rewrite Query]
        N --> L
        M -- Relevant / Max Loops --> O[Strictly-Grounded Generator]
        O --> P[Self-RAG Grounding & Hallucination Critic]
        P -- Hallucinated --> O
        P -- Incomplete --> N
        P -- Grounded / Max Loops --> Q[END]
    end
```

1. **Corrective retrieval and self-critique.** A LangGraph state machine grades retrieved passages, can rewrite a query, and checks the generated answer against the retrieved context. Configured retry budgets bound both loops. The local grader uses word overlap. The OpenAI path prompts a model for its verdict.
2. **Ephemeral Vector GitOps with Exact-KNN Determinism:** Disposable PostgreSQL + `pgvector` container seeded from four version-controlled Markdown documents. CI runners execute `SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = off;` and tie-break on `chunk_id ASC`. Checkpoint 1 measured repeatability across two native PostgreSQL clusters using the same corpus and model revisions.
3. **Evaluation and serving:**
   * **Tier 1 (PR gate).** Tests output, retrieval and per-case latency, then evaluates four metrics. The local evaluator uses token overlap. A configured OpenAI key enables the DeepEval judge in the PR workflow.
   * **Tier 2 (nightly stress sweep).** Runs every row in the nightly dataset with HNSW retrieval. The 1,000 IDs repeat the 100 PR inputs ten times. Each cycle has 40 single-hop, 40 multi-hop and 20 refusal cases. The workflow uploads per-case results and uses local scoring by default.
   * **Serving telemetry.** The API supports OpenInference trace export to a configured Phoenix collector. Automated canary promotion, drift alerts and baseline recalibration are outside the implemented workflows.
4. **Statistical Drift Gating (Welch's t-Test + Cohen's $d$ + Holm-Bonferroni):** Replaces brittle hardcoded pass/fail cutoffs with a statistical hypothesis-testing gatekeeper. The gate checks a Holm-adjusted one-sided Welch test and a minimum effect size. Each metric also has an independent hard floor.
5. **Trace inspection.** OpenInference instruments LangGraph calls. The repository builds its golden datasets from authored templates.

---

## 3. Mathematical Foundations

### 3.1 The RAG Triad Decomposition
The report groups four metrics by subsystem to help investigate changes. The formulas below describe the evaluation targets. The local evaluator approximates support with token overlap.

1. **Contextual Precision ($\mathcal{M}_{\text{CP}}$):** Evaluates whether the retriever and cross-encoder reranker place relevant text chunks higher than irrelevant ones in the top-$K$ retrieved list $[c_1, c_2, \dots, c_K]$:
   $$\mathcal{M}_{\text{CP}} = \frac{1}{\sum_{k=1}^{K} r_k} \sum_{k=1}^{K} \left( \frac{\sum_{i=1}^{k} r_i}{k} \times r_k \right)$$
   where $r_k \in \{0, 1\}$ indicates whether chunk $c_k$ is relevant to the ground-truth answer.
2. **Faithfulness / Groundedness ($\mathcal{M}_{\text{Faith}}$):** Extracts atomic factual claims $\mathcal{C}(y) = \{s_1, s_2, \dots, s_m\}$ from the generated response $y$ and verifies what fraction can be logically entailed from the retrieved context $C$:
   $$\mathcal{M}_{\text{Faith}} = \frac{|\{s_j \in \mathcal{C}(y) \mid C \models s_j\}|}{|\mathcal{C}(y)|}$$
3. **Contextual Recall ($\mathcal{M}_{\text{CR}}$):** Measures what fraction of ground-truth statements $\mathcal{E}(y^*)$ are directly supported by context $C$:
   $$\mathcal{M}_{\text{CR}} = \frac{|\{e_i \in \mathcal{E}(y^*) \mid C \models e_i\}|}{|\mathcal{E}(y^*)|}$$
4. **Answer Relevancy ($\mathcal{M}_{\text{AR}}$):** Measures whether the generated answer $y$ directly addresses user query $q$ without evasion or irrelevant filler.

### 3.2 Statistical Drift Gating Mathematics
Given baseline metric scores $X_{\text{base}} = \{x_1, \dots, x_{n_1}\}$ from the configured reference and candidate PR scores $X_{\text{PR}} = \{y_1, \dots, y_{n_2}\}$ over $n = 100$ test cases, the Gatekeeper computes **Welch's t-statistic** for unequal variances:

$$t = \frac{\bar{X}_{\text{PR}} - \bar{X}_{\text{base}}}{\sqrt{\frac{s_{\text{PR}}^2}{n_2} + \frac{s_{\text{base}}^2}{n_1}}}$$

with degrees of freedom approximated via the **Welch–Satterthwaite equation**:

$$\nu \approx \frac{\left(\frac{s_{\text{PR}}^2}{n_2} + \frac{s_{\text{base}}^2}{n_1}\right)^2}{\frac{s_{\text{PR}}^4}{n_2^2(n_2 - 1)} + \frac{s_{\text{base}}^4}{n_1^2(n_1 - 1)}}$$

To ensure we do not block merges over negligible drops (e.g., a $0.002$ drop with tiny variance), we compute **Cohen's $d$** pooled effect size:

$$d = \frac{\bar{X}_{\text{base}} - \bar{X}_{\text{PR}}}{\sqrt{\frac{(n_1 - 1)s_{\text{base}}^2 + (n_2 - 1)s_{\text{PR}}^2}{n_1 + n_2 - 2}}}$$

**Statistical gate.** A valid candidate blocks if a metric misses its configured floor. Above the floor, drift blocks only when all three conditions hold.
1. $\bar{X}_{\text{PR}} < \bar{X}_{\text{base}}$ (performance degraded),
2. Holm-adjusted one-tailed $p < \alpha$ (where $\alpha = 0.05$), AND
3. $d \ge 0.20$ (minimum effect size).

---

## 4. Historical score simulations

These historical values illustrate three synthetic score distributions. The script perturbs scores directly. Its assertions exercise the gate decision. Production accuracy, root-cause attribution and savings require separate measurements.

| Benchmark Scenario | Injected Fault | Contextual Precision ($\mu$) | Contextual Recall ($\mu$) | Faithfulness ($\mu$) | Answer Relevancy ($\mu$) | Welch $p$-val | Cohen's $d$ | Gatekeeper Diagnosis | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Main Baseline** | *Synthetic reference* | `0.873` | `0.859` | `0.914` | `0.893` | - | - | Reference distribution | **PASS** |
| **Fault PR #1** | **Retriever Poisoning** (`chunk_size=64`, overlap=0) | `0.547` (-0.326) | `0.589` (-0.270) | `0.910` (-0.005) | `0.810` (-0.084) | `< 0.0001` | `6.40` | **Retriever / Reranker Regression** | ❌ **FAIL (Blocked)** |
| **Fault PR #2** | **Hallucination Injection** (unconstrained generator) | `0.873` (+0.001) | `0.859` (-0.000) | `0.554` (-0.360) | `0.895` (+0.002) | `< 0.0001` | `6.57` | **Generator Hallucination Regression** | ❌ **FAIL (Blocked)** |
| **Fault PR #3** | **Benign Refactoring** (code clean-up + $\pm 0.015$ noise) | `0.872` (-0.001) | `0.858` (-0.001) | `0.913` (-0.001) | `0.893` (-0.001) | `0.4443` | `0.02` | Noise below effect size floor ($d < 0.20$) | ✅ **PASS (Clean)** |

---

## 5. Repository Directory Structure

```text
sentinel-rag/
├── .github/
│   └── workflows/
│       ├── pr-fast-gate.yml          # Tier 1: Ephemeral pgvector and PR quality gate
│       └── nightly-deep-sweep.yml    # Tier 2: Nightly HNSW stress sweep and result upload
├── config/
│   ├── rag_config.yaml               # Chunk sizes, top_k, reranker model, temperature
│   └── eval_thresholds.yaml          # Statistical alpha, Cohen's d floor, metric minimums
├── data/
│   ├── corpus/                       # Technical markdown documents for seeding
│   │   ├── doc_mla_architecture.md   # Multi-Head Latent Attention internals
│   │   ├── doc_irminsul_cache.md     # Irminsul delta-rotation KV cache
│   │   ├── doc_speculative_decoding.md # Speculative rejection sampling
│   │   └── doc_pgvector_internals.md # HNSW vs Exact-KNN determinism
│   ├── golden_dataset_pr.json        # 100 critical test cases (single-hop, multi-hop, refusal)
│   ├── golden_dataset_nightly.json   # 1,000 synthetic rows across ten cycles
│   └── baseline_metrics_main.json    # Synthetic reference distributions
├── src/
│   ├── __init__.py
│   ├── telemetry.py                  # OpenTelemetry + OpenInference + Arize Phoenix setup
│   ├── db/
│   │   ├── schema.sql                # pgvector table + HNSW index definitions
│   │   └── vector_store.py           # Hybrid retriever (Exact KNN for CI vs HNSW for Prod)
│   ├── reranker/
│   │   └── cross_encoder.py          # ms-marco-MiniLM-L-6-v2 second-stage reranker
│   ├── agent/
│   │   ├── state.py                  # LangGraph TypedDict state schema
│   │   ├── nodes.py                  # Retrieve, Grade, Rewrite, Generate, and Critique nodes
│   │   └── graph.py                  # Cyclic CRAG + Self-RAG compiled state machine
│   └── api/
│       └── main.py                   # FastAPI serving endpoint with OTel middleware
├── scripts/
│   ├── seed_ephemeral_db.py          # Deterministic chunker & pgvector ingestion script
│   ├── synthesize_goldens.py         # Synthetic dataset and reference-score generator
│   ├── gatekeeper.py                 # Statistical comparison and Markdown report
│   └── fault_injection_benchmark.py  # Three simulated sets of metric scores
├── tests/
│   ├── conftest.py                   # Pytest fixtures for ephemeral DB & deterministic seeds
│   ├── eval_evaluators.py            # DeepEval & local mathematical RAG Triad evaluators
│   ├── test_agent_smoke.py           # Smoke test for LangGraph cyclic agent runtime
│   ├── test_tier1_pr_gate.py         # PR schema, latency and scoring suite
│   └── test_tier2_nightly.py         # Nightly stress and scoring suite
├── docker-compose.yml                # Local dev stack: Postgres(pgvector) + Arize Phoenix + API
├── Dockerfile                        # Production container image
├── pyproject.toml                    # Project metadata and pytest configuration
├── requirements.txt                  # Runtime requirements and compatibility constraints
└── README.md
```

---

## 6. Quickstart Guide

### 6.1 Prerequisites
* Python 3.10+
* Docker & Docker Compose (optional for local full-stack run)
* Optional OpenAI API key for hosted generation and judging. The rule-based generator and local scorer run without a key.

### 6.2 Installation
```bash
# Clone the repository
git clone https://github.com/prathamsingh404/Sentinel-RAG-Ephemeral-CICD-Tiered-Semantic-Evaluation-Engine-.git sentinel-rag
cd sentinel-rag

# Install dependencies
pip install -r requirements.txt
```

### 6.3 Seed the technical corpus

Use a disposable PostgreSQL database for `DATABASE_URL`. Seeding replaces its `rag_chunks` table contents. With no database URL this command regenerates the local JSON snapshot.
```bash
python scripts/seed_ephemeral_db.py
```

### 6.4 Run the Tier 1 Quality Gate
```bash
python -m pytest tests/test_tier1_pr_gate.py -v
```

### 6.5 Run the Statistical Drift Gatekeeper
```bash
python scripts/gatekeeper.py
```

### 6.6 Run the Fault-Injection Benchmark Suite
```bash
python scripts/fault_injection_benchmark.py
```

### 6.7 Start Local Docker Stack (Postgres + Phoenix + API)
```bash
docker compose up -d --build
# Phoenix UI available at: http://localhost:6006
# FastAPI Swagger Docs at: http://localhost:8000/docs
```

---

## 7. Citations & References

1. **Corrective RAG (CRAG):** Yan, S. Q., Gu, J. C., Zhu, Y., & Ling, Z. H. (2024). *Corrective Retrieval Augmented Generation.* [arXiv:2401.15884](https://arxiv.org/abs/2401.15884).
2. **Self-RAG:** Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* [arXiv:2310.11511](https://arxiv.org/abs/2310.11511).
3. **RAG Triad & RAGAS:** Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* [arXiv:2309.15217](https://arxiv.org/abs/2309.15217).
4. **Judging LLM-as-a-Judge:** Zheng, L., Chiang, W. L., Sheng, Y., et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* [arXiv:2306.05685](https://arxiv.org/abs/2306.05685).
5. **G-Eval:** Liu, Y., Iter, D., Xu, Y., et al. (2023). *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment.* [arXiv:2303.16634](https://arxiv.org/abs/2303.16634).

---

## 8. License
Distributed under the MIT License. See `LICENSE` for details.
