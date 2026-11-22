# Sentinel-RAG: Ephemeral CI/CD & Tiered Semantic Evaluation Engine for Agentic RAG

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20pgvector-336791.svg)](https://github.com/pgvector/pgvector)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph%200.2%2B-orange.svg)](https://github.com/langchain-ai/langgraph)
[![DeepEval](https://img.shields.io/badge/Evaluation-DeepEval%20%7C%20Pytest-green.svg)](https://github.com/confident-ai/deepeval)
[![OpenTelemetry](https://img.shields.io/badge/Telemetry-OpenInference%20%26%20Phoenix-blueviolet.svg)](https://github.com/Arize-ai/phoenix)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Verification status.** The [Checkpoint 1 audit and reproduction commands](docs/CHECKPOINT_1.md) cover the database and retrieval path. The historical fault-injection tables use simulated score distributions. End-to-end regression detection, cost savings and CI runtime still require measurements from the later checkpoints.

---

## 1. Executive Summary & Problem Statement

Building a basic Retrieval-Augmented Generation (RAG) prototype is straightforward; maintaining deterministic reliability across continuous production deployments is the defining challenge of modern MLOps.

### 1.1 Why Naive RAG and Traditional CI/CD Fail in Production
1. **Fragility of Linear RAG Pipelines:** Traditional RAG architectures execute a strictly linear retrieve-then-generate Directed Acyclic Graph (DAG). They fail silently when initial vector retrieval surfaces irrelevant chunks, when user prompts require multi-hop synthesis across disparate documents, or when queries are poorly phrased.
2. **Silent Semantic Regressions in CI/CD:** Standard Continuous Integration (CI) pipelines validate syntax, compilation, and HTTP 200 status codes. In AI applications, severe regressions are triggered by non-code changes: tweaking a prompt template, adjusting chunk size from 512 to 256 tokens, swapping embedding models, or modifying top-$K$ reranker thresholds. Traditional unit tests pass completely while the model begins hallucinating or dropping critical context in production.
3. **The Cost and Latency Wall of Naive LLM-as-a-Judge:** Running frontier LLM-as-a-Judge evaluations across thousands of test cases on every single Git commit is financially unsustainable and introduces 20–30 minute CI bottlenecks that paralyze developer velocity. Furthermore, LLM judges exhibit inherent stochastic variance, leniency, and self-preference bias, meaning a single static threshold check often triggers false-positive build failures.
4. **Index Non-Determinism in Vector Databases:** Evaluating retrieval changes against a live, mutating production vector database—or using Approximate Nearest Neighbor (ANN) indices like HNSW with unseeded graph construction—introduces recall variance that makes it impossible to isolate whether an accuracy drop was caused by code changes or index approximation drift.

### 1.2 The Sentinel-RAG Solution
**Project Sentinel-RAG** is a self-correcting Agentic RAG runtime paired with an automated, ephemeral GitOps quality gate and unified OpenTelemetry observability engine. It combines a cyclic **Corrective & Self-Reflective RAG (CRAG + Self-RAG)** state machine with a **three-tier CI/CD evaluation cascade** in GitHub Actions.

Upon every Pull Request, Sentinel-RAG spins up an ephemeral, deterministically seeded `pgvector` container, runs a fast evaluation suite via `DeepEval` and `pytest`, applies **Welch's two-sample t-test** with **Cohen's $d$ effect size** against a rolling baseline to filter out judge noise, and automatically posts a granular Root-Cause Analysis (RCA) report directly onto the GitHub Pull Request while blocking merges on verified regressions.

---

## 2. Core Architectural Innovations

```mermaid
flowchart TD
    subgraph PRGate["Tier 1: Ephemeral GitHub Actions PR Gate (< 3 min)"]
        A[Git PR Push] --> B[Spin Ephemeral pgvector Container in tmpfs]
        B --> C[Seed Technical Corpus with SHA-256 Hashing]
        C --> D[Force Exact-KNN Scan: SET enable_indexscan = off]
        D --> E[Run 100-Sample Curated Golden Dataset]
        E --> F[Compute RAG Triad: CP, CR, Faithfulness, AR]
        F --> G[Statistical Drift Gatekeeper: Welch t-test + Cohen d]
        G --> H{Statistically Significant Regression?}
        H -- Yes --> I[Post Diagnostic RCA Table to PR & Block Merge]
        H -- No --> J[Post Clean Pass Report & Allow Merge]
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

1. **Hybrid CRAG + Self-RAG Cyclic State Machine:** Stateful graph compiled in `LangGraph` that couples pre-generation document relevance evaluation and query rewriting (Corrective RAG) with post-generation claim entailment and grounding critique (Self-RAG), bounded by strict loop counters to guarantee termination.
2. **Ephemeral Vector GitOps with Exact-KNN Determinism:** Disposable PostgreSQL + `pgvector` container seeded from a version-controlled Golden Dataset. CI runners execute `SET LOCAL enable_indexscan = off; SET LOCAL enable_bitmapscan = off;` and tie-break on `chunk_id ASC`—guaranteeing 100% deterministic Exact Nearest Neighbor retrieval so test failures are strictly attributable to chunking, embedding, or prompt changes.
3. **Three-Tiered Evaluation Cascade:**
   * **Tier 1 (PR Blocking Gate - under 3 Minutes):** Triggered on PR pushes using GitHub Actions path filtering. Executes deterministic schema checks, latency budgets, local cross-encoder grounding checks, and lightweight RAG Triad metrics on a 100-sample curated critical subset.
   * **Tier 2 (Nightly Comprehensive Sweep - 15 to 30 Minutes):** Triggered via cron on `main`. Executes full Chain-of-Thought (CoT) LLM-as-a-Judge evaluations across 1,000+ multi-hop cases before allowing promotion to staging/canary.
   * **Tier 3 (Live Canary Telemetry):** Exports real-time OpenInference spans to Arize Phoenix for continuous production drift detection.
4. **Statistical Drift Gating (Welch's t-Test + Cohen's $d$ + Holm-Bonferroni):** Replaces brittle hardcoded pass/fail cutoffs with a statistical hypothesis-testing gatekeeper. A PR only fails if metric degradation is both statistically significant ($p < 0.05$) and practically meaningful (effect size $|d| \ge 0.20$), eliminating flaky CI builds caused by LLM judge temperature variance.
5. **Closed-Loop Trace-to-Test Feedback:** Integrates `openinference-instrumentation-langchain` and Arize Phoenix so that every cyclic node transition in `LangGraph` is captured as an OpenTelemetry span.

---

## 3. Mathematical Foundations

### 3.1 The RAG Triad Decomposition
To pinpoint *where* a regression occurred (Retriever vs. Generator), Sentinel-RAG evaluates three orthogonal dimensions:

1. **Contextual Precision ($\mathcal{M}_{\text{CP}}$):** Evaluates whether the retriever and cross-encoder reranker place relevant text chunks higher than irrelevant ones in the top-$K$ retrieved list $[c_1, c_2, \dots, c_K]$:
   $$\mathcal{M}_{\text{CP}} = \frac{1}{\sum_{k=1}^{K} r_k} \sum_{k=1}^{K} \left( \frac{\sum_{i=1}^{k} r_i}{k} \times r_k \right)$$
   where $r_k \in \{0, 1\}$ indicates whether chunk $c_k$ is relevant to the ground-truth answer.
2. **Faithfulness / Groundedness ($\mathcal{M}_{\text{Faith}}$):** Extracts atomic factual claims $\mathcal{C}(y) = \{s_1, s_2, \dots, s_m\}$ from the generated response $y$ and verifies what fraction can be logically entailed from the retrieved context $C$:
   $$\mathcal{M}_{\text{Faith}} = \frac{|\{s_j \in \mathcal{C}(y) \mid C \models s_j\}|}{|\mathcal{C}(y)|}$$
3. **Contextual Recall ($\mathcal{M}_{\text{CR}}$):** Measures what fraction of ground-truth statements $\mathcal{E}(y^*)$ are directly supported by context $C$:
   $$\mathcal{M}_{\text{CR}} = \frac{|\{e_i \in \mathcal{E}(y^*) \mid C \models e_i\}|}{|\mathcal{E}(y^*)|}$$
4. **Answer Relevancy ($\mathcal{M}_{\text{AR}}$):** Measures whether the generated answer $y$ directly addresses user query $q$ without evasion or irrelevant filler.

### 3.2 Statistical Drift Gating Mathematics
Given baseline metric scores $X_{\text{base}} = \{x_1, \dots, x_{n_1}\}$ from `main` and candidate PR scores $X_{\text{PR}} = \{y_1, \dots, y_{n_2}\}$ over $n = 100$ test cases, the Gatekeeper computes **Welch's t-statistic** for unequal variances:

$$t = \frac{\bar{X}_{\text{PR}} - \bar{X}_{\text{base}}}{\sqrt{\frac{s_{\text{PR}}^2}{n_2} + \frac{s_{\text{base}}^2}{n_1}}}$$

with degrees of freedom approximated via the **Welch–Satterthwaite equation**:

$$\nu \approx \frac{\left(\frac{s_{\text{PR}}^2}{n_2} + \frac{s_{\text{base}}^2}{n_1}\right)^2}{\frac{s_{\text{PR}}^4}{n_2^2(n_2 - 1)} + \frac{s_{\text{base}}^4}{n_1^2(n_1 - 1)}}$$

To ensure we do not block merges over negligible drops (e.g., a $0.002$ drop with tiny variance), we compute **Cohen's $d$** pooled effect size:

$$d = \frac{\bar{X}_{\text{base}} - \bar{X}_{\text{PR}}}{\sqrt{\frac{(n_1 - 1)s_{\text{base}}^2 + (n_2 - 1)s_{\text{PR}}^2}{n_1 + n_2 - 2}}}$$

**Hard-Block Condition:** The CI pipeline exits with status code `1` if and only if:
1. $\bar{X}_{\text{PR}} < \bar{X}_{\text{base}}$ (performance degraded),
2. One-tailed $p\text{-value}(t, \nu) < \alpha$ (where $\alpha = 0.05$), AND
3. $d \ge 0.20$ (exceeds small-effect noise floor) OR $\bar{X}_{\text{PR}} < \tau_{\text{hard}}$ (falls below absolute safety floor, e.g., $0.72$).

---

## 4. Empirical Fault-Injection Benchmark Results

To validate the statistical gatekeeper, three fault scenarios were benchmarked across the 100-sample Golden Dataset:

| Benchmark Scenario | Injected Fault | Contextual Precision ($\mu$) | Contextual Recall ($\mu$) | Faithfulness ($\mu$) | Answer Relevancy ($\mu$) | Welch $p$-val | Cohen's $d$ | Gatekeeper Diagnosis | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Main Baseline** | *Nominal Production* | `0.873` | `0.859` | `0.914` | `0.893` | - | - | All components healthy | **PASS** |
| **Fault PR #1** | **Retriever Poisoning** (`chunk_size=64`, overlap=0) | `0.547` (-0.326) | `0.589` (-0.270) | `0.910` (-0.005) | `0.810` (-0.084) | `< 0.0001` | `6.40` | **Retriever / Reranker Regression** | ❌ **FAIL (Blocked)** |
| **Fault PR #2** | **Hallucination Injection** (unconstrained generator) | `0.873` (+0.001) | `0.859` (-0.000) | `0.554` (-0.360) | `0.895` (+0.002) | `< 0.0001` | `6.57` | **Generator Hallucination Regression** | ❌ **FAIL (Blocked)** |
| **Fault PR #3** | **Benign Refactoring** (code clean-up + $\pm 0.015$ noise) | `0.872` (-0.001) | `0.858` (-0.001) | `0.913` (-0.001) | `0.893` (-0.001) | `0.4443` | `0.02` | Noise below effect size floor ($d < 0.20$) | ✅ **PASS (Clean)** |

---

## 5. Repository Directory Structure

```text
sentinel-rag/
├── .github/
│   └── workflows/
│       ├── pr-fast-gate.yml          # Tier 1: Ephemeral pgvector + Fast NLI/DeepEval Gate (<3 min)
│       └── nightly-deep-sweep.yml    # Tier 2: Full LLM-as-a-Judge CoT Sweep on main (15-30 min)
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
│   ├── golden_dataset_nightly.json   # 1,000 synthetic + production-mined cases
│   └── baseline_metrics_main.json    # Rolling baseline distributions from main branch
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
│   ├── synthesize_goldens.py         # Golden dataset synthesizer & baseline calibrator
│   ├── gatekeeper.py                 # Welch's t-test analyzer & GitHub PR comment publisher
│   └── fault_injection_benchmark.py  # Automated proof of CI gate against 3 fault scenarios
├── tests/
│   ├── conftest.py                   # Pytest fixtures for ephemeral DB & deterministic seeds
│   ├── eval_evaluators.py            # DeepEval & local mathematical RAG Triad evaluators
│   ├── test_agent_smoke.py           # Smoke test for LangGraph cyclic agent runtime
│   ├── test_tier1_pr_gate.py         # Fast PR blocking suite (Schema, Latency, NLI, Core Triad)
│   └── test_tier2_nightly.py         # Deep CoT LLM-as-a-Judge suite
├── docker-compose.yml                # Local dev stack: Postgres(pgvector) + Arize Phoenix + API
├── Dockerfile                        # Production container image
├── pyproject.toml                    # Poetry / pip project metadata
├── requirements.txt                  # Locked dependency file
└── README.md
```

---

## 6. Quickstart Guide

### 6.1 Prerequisites
* Python 3.10+
* Docker & Docker Compose (optional for local full-stack run)
* OpenAI or Gemini API Key (optional; engine includes zero-cost local evaluation mode)

### 6.2 Installation
```bash
# Clone the repository
git clone https://github.com/your-username/sentinel-rag.git
cd sentinel-rag

# Install dependencies
pip install -r requirements.txt
```

### 6.3 Seed Technical Corpus
```bash
python scripts/seed_ephemeral_db.py
```

### 6.4 Run the Tier 1 Quality Gate
```bash
pytest tests/test_tier1_pr_gate.py -v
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
docker-compose up -d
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

