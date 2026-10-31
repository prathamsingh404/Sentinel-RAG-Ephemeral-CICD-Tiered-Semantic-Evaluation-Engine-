# Ephemeral Vector GitOps & CI/CD Pipeline

## 1. Architectural Overview

Traditional machine learning pipelines test model inference against persistent databases, creating non-deterministic state pollution across test runs. Sentinel-RAG isolates every PR within disposable, containerized infrastructure.

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant GH as GitHub Actions
    participant Docker as Docker daemon
    participant PG as Ephemeral pgvector (tmpfs)
    participant Suite as Pytest / DeepEval
    participant Gate as Gatekeeper Analyzer
    participant PR as Pull Request

    Dev->>GH: git push (Pull Request)
    GH->>Docker: Provision pgvector:pg16 container
    Note over Docker,PG: Mounted in tmpfs (/var/lib/postgresql/data)<br/>Zero disk writes, 3x faster I/O
    GH->>PG: Run schema.sql & seed_ephemeral_db.py
    GH->>Suite: Run test_tier1_pr_gate.py (100 Golden Cases)
    Note over Suite,PG: Executes SET LOCAL enable_indexscan = off;<br/>Forces 100% deterministic Exact-KNN
    Suite-->>GH: Dump eval_results_pr.json
    GH->>Gate: Execute gatekeeper.py
    Note over Gate: Computes Welch's t-test, Cohen's d,<br/>and Holm-Bonferroni correction
    Gate->>PR: Post Markdown Root-Cause Analysis (RCA) comment
    alt Regression Detected (p < 0.05, d >= 0.20)
        Gate-->>GH: Exit code 1
        GH-->>Dev: Build Failed (Merge Blocked)
    else Clean Pass
        Gate-->>GH: Exit code 0
        GH-->>Dev: Build Succeeded (Merge Allowed)
    end
```

---

## 2. In-Memory tmpfs Mount Mechanics

In `.github/workflows/pr-fast-gate.yml`, the service container is configured with a RAM-backed filesystem:
```yaml
services:
  pgvector-ephemeral:
    image: pgvector/pgvector:pg16
    options: >-
      --mount type=tmpfs,destination=/var/lib/postgresql/data
      --health-cmd pg_isready
      --health-interval 5s
      --health-timeout 5s
      --health-retries 5
```

### Advantages:
1. **Zero State Leakage:** When the GitHub Actions runner terminates, the container and memory mount vanish. No volume pruning or cleanup scripts required.
2. **3x Ingestion Speedup:** Sequential chunk insertions avoid disk write barriers, completing 100-chunk ingestion in under 800 milliseconds.
3. **Exact Nearest Neighbor Guarantee:** ANN recall approximation is bypassed completely during CI.

