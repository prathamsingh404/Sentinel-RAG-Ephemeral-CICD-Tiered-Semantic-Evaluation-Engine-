# Sentinel-RAG Architecture Deep-Dive

## 1. System Overview

Project Sentinel-RAG replaces brittle, linear retrieve-and-generate chains with an autonomous, self-correcting cyclic state machine compiled in `LangGraph`. It operates alongside an ephemeral GitOps testing cascade that runs evaluation checks for pull requests matching configured paths.

```mermaid
flowchart TD
    subgraph Client["Serving & User Layer"]
        User["User / API Client"] --> FastAPIServer["FastAPI Gateway (/v1/rag/query)"]
        FastAPIServer --> OTelMiddleware["OpenTelemetry Instrumentation Middleware"]
    end

    subgraph LangGraphMachine["Cyclic CRAG + Self-RAG Engine"]
        OTelMiddleware --> NodeRetrieve["retrieve_node"]
        NodeRetrieve --> NodeGrade["grade_retrieval_node (CRAG)"]
        
        NodeGrade --> Router1{"Is Context Relevant?"}
        Router1 -- "Yes (or rewrite >= 2)" --> NodeGenerate["generate_node"]
        Router1 -- "No (rewrite < 2)" --> NodeRewrite["rewrite_query_node"]
        NodeRewrite --> NodeRetrieve
        
        NodeGenerate --> NodeCritique["critique_generation_node (Self-RAG)"]
        NodeCritique --> Router2{"Grounding Verdict"}
        Router2 -- "Grounded (or gen >= 2)" --> StateEnd["END (Return Response)"]
        Router2 -- "Hallucinated" --> NodeGenerate
        Router2 -- "Incomplete" --> NodeRewrite
    end

    subgraph Observability["Arize Phoenix Telemetry"]
        NodeRetrieve -. Span .-> PhoenixCollector["Phoenix OTel Collector (:6006)"]
        NodeGrade -. Span .-> PhoenixCollector
        NodeGenerate -. Span .-> PhoenixCollector
        NodeCritique -. Span .-> PhoenixCollector
    end

    subgraph EphemeralStorage["PostgreSQL + pgvector"]
        NodeRetrieve <--> VectorStore["rag_chunks Table"]
        VectorStore -. "CI Exact-KNN" .-> SeqScan["Sequential Scan (enable_indexscan = off)"]
        VectorStore -. "Prod Serving" .-> HNSWIndex["HNSW Cosine Index (m=16, ef=64)"]
    end
```

---

## 2. Cyclic Node State Transitions

The execution is governed by a persistent `AgentState`:
* **`question`**: Original user query.
* **`rewritten_question`**: Multi-hop expanded query produced by `rewrite_query_node`.
* **`retrieved_chunks`**: Candidate text chunks ranked by cosine distance and cross-encoder score.
* **`retrieval_grade`**: Evaluator flag (`"relevant"` | `"irrelevant"`).
* **`generation`**: Model synthesis constrained by retrieved evidence.
* **`grounding_grade`**: Self-reflection verdict (`"grounded"` | `"hallucinated"` | `"incomplete"`).
* **`rewrite_count` & `generation_count`**: Hard iteration guards preventing infinite cycles.

```mermaid
stateDiagram-v2
    [*] --> Retrieve: Query received
    Retrieve --> GradeRetrieval: Fetched top-k chunks
    GradeRetrieval --> Generate: Relevance == relevant OR rewrite_count >= 2
    GradeRetrieval --> RewriteQuery: Relevance == irrelevant AND rewrite_count < 2
    RewriteQuery --> Retrieve: Re-query vector store
    Generate --> Critique: Generated candidate answer
    Critique --> [*]: Grounding == grounded OR gen_count >= 2
    Critique --> Generate: Grounding == hallucinated AND gen_count < 2
    Critique --> RewriteQuery: Grounding == incomplete AND rewrite_count < 2
```

---

## 3. Two-Stage Retrieval & Exact-KNN Determinism

1. **Stage 1 (Vector Search):** The PostgreSQL retriever runs dense cosine and English full-text searches. Weighted reciprocal-rank fusion selects up to 20 candidates.
2. **Stage 2 (Cross-Encoder Reranking):** Cross-encoder (`ms-marco-MiniLM-L-6-v2`) performs joint token-level self-attention over `(query, chunk)` pairs, producing sigmoid ranking scores in $[0, 1]$. Calibration would require labeled relevance data.
3. **Exact-KNN CI Determinism:**
   During test suite runs, PostgreSQL session variables are forced:
   ```sql
   SET LOCAL enable_indexscan = off;
   SET LOCAL enable_bitmapscan = off;
   SET LOCAL enable_seqscan = on;
   ```
   Ties are broken deterministically by appending `chunk_id ASC` to the ordering clause, giving tied distances a stable secondary order. The checkpoint measured repeatability on two native clusters.
