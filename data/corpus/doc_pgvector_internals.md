# PostgreSQL pgvector Internals: HNSW, IVFFlat, and Exact KNN Determinism

## 1. Indexing Tradeoffs: HNSW vs. IVFFlat
The `pgvector` extension provides two primary Approximate Nearest Neighbor (ANN) indexing structures:
1. **IVFFlat (Inverted File with Flat Compression):** Partitions high-dimensional vector space into Voronoi cells using $k$-means clustering. At query time, only vectors inside the closest `probes` cells are scanned. IVFFlat builds quickly and consumes modest RAM but suffers from degraded recall on high-dimensional vectors (>512 dimensions).
2. **HNSW (Hierarchical Navigable Small World):** Constructs a multi-layer graph where bottom layers contain dense local connections and top layers contain long-range skip links. HNSW delivers superior query throughput and high recall (>95%) with sub-10ms latencies, parameterized by $m$ (maximum bidirectional connections per node) and $ef\_construction$ (size of the dynamic candidate list during index build).

## 2. Non-Determinism in Approximate Nearest Neighbor Search
While HNSW is standard in high-traffic production serving, it introduces non-determinism that makes reliable Continuous Integration (CI) evaluation impossible:
* **Graph Entry Point Stochasticity:** The top-layer entry point and greedy routing path depend on vector insertion ordering and concurrent transaction commits.
* **Recall Jitter:** An identical query executed against slightly different graph topologies or with varying candidate queue lengths can return subtly different candidate sets ($c_k$), introducing variance into retrieval metrics like Contextual Precision and Contextual Recall.
* **Float Distance Ties:** When multiple chunks yield identical cosine distances, default PostgreSQL ordering without a deterministic secondary sort key returns arbitrary row permutations.

## 3. Ephemeral CI Isolation via Exact KNN
In Sentinel-RAG, the CI pipeline eliminates ANN approximation drift by forcing Exact Nearest Neighbor sequential scans inside the test transaction:
```sql
BEGIN;
SET LOCAL enable_indexscan = off;
SET LOCAL enable_bitmapscan = off;
SET LOCAL enable_indexonlyscan = off;

SELECT chunk_id, doc_id, content, (embedding <=> $1::vector) AS cosine_dist
FROM rag_chunks
ORDER BY embedding <=> $1::vector, chunk_id ASC
LIMIT 20;
COMMIT;
```
By forcing sequential table scans and tie-breaking on `chunk_id ASC`, the retrieval outcome is 100% mathematically deterministic. Any regression observed in CI is strictly caused by code changes (chunking, embeddings, prompt templates), completely isolating index variance.

