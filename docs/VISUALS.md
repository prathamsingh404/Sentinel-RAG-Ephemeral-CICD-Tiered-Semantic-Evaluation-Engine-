# Sentinel-RAG Architecture Visuals & Workflows

## 1. End-to-End System Topology

```mermaid
graph TB
    subgraph ClientFacing["Client & Serving Gateway"]
        C[Client / User Query] --> A[FastAPI Gateway]
        A --> T[OpenTelemetry Tracer Provider]
    end

    subgraph LangGraphSM["LangGraph Cyclic CRAG + Self-RAG Runtime"]
        T --> N1["Retrieve Node"]
        N1 --> N2["CRAG Grade Node"]
        N2 --> Cond1{"Relevance Grade"}
        Cond1 -- "Irrelevant & rewrites < 2" --> N3["Rewrite Query Node"]
        N3 --> N1
        Cond1 -- "Relevant OR rewrites >= 2" --> N4["Strict Grounding Generator"]
        N4 --> N5["Self-RAG Grounding Critic"]
        Cond2{"Grounding Verdict"}
        N5 --> Cond2
        Cond2 -- "Hallucinated & gens < 2" --> N4
        Cond2 -- "Incomplete & rewrites < 2" --> N3
        Cond2 -- "Grounded OR gens >= 2" --> N6["END State"]
    end

    subgraph ObservabilityBackend["Arize Phoenix Telemetry"]
        T -. "OTLP Spans (:6006)" .-> P[Arize Phoenix Tracing UI]
    end

    subgraph DatabaseLayer["Ephemeral pgvector / PostgreSQL"]
        N1 <--> DB[rag_chunks Table]
        DB -. "CI Pipeline" .-> DBExact["Exact KNN Sequential Scan"]
        DB -. "Production" .-> DBHNSW["HNSW Cosine Vector Index"]
    end
```

---

## 2. GitHub Actions PR Fast Quality Gate

```mermaid
flowchart LR
    A[PR Push to main] --> B[Spin ephemeral pgvector in tmpfs]
    B --> C[Seed 15 chunks from technical corpus]
    C --> D[Force SET enable_indexscan = off]
    D --> E[Run 100 Golden Cases via Pytest]
    E --> F[Evaluate RAG Triad]
    F --> G[Welch's t-test + Cohen's d Analyzer]
    G --> H{Regression?}
    H -- Yes --> I[Block Merge & Comment RCA]
    H -- No --> J[Approve Merge]
```

---

## 3. RAG Triad Evaluation Decomposition

| Metric | Evaluated Subsystem | Mathematical Focus | Target Threshold |
| :--- | :--- | :--- | :---: |
| **Contextual Precision** | Retriever & Cross-Encoder | Top-$K$ ranking & relevant chunk density | $\ge 0.70$ |
| **Contextual Recall** | Chunking & Embeddings | Ground-truth fact coverage in retrieved context | $\ge 0.70$ |
| **Faithfulness** | Generator & Grounding | Entailment ratio of generated atomic claims | $\ge 0.75$ |
| **Answer Relevancy** | Query Rewriting & Output | Semantic cosine alignment between query & answer | $\ge 0.75$ |

