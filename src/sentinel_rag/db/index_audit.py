"""Measure HNSW neighbor overlap and warm-session SQL latency on a single snapshot."""

import argparse
import hashlib
import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from .retriever import MODEL, REVISION, SentenceTransformerEmbedder, dense_search, snapshot, vector_literal
from src.config import RESOURCE_ROOT

ROOT = Path(__file__).resolve().parents[3]
PROBES = RESOURCE_ROOT / "tests/fixtures/cp1_index_queries.txt"
OUTPUT = Path("artifacts/checkpoint_1_index_audit.json")


def read_queries(path=PROBES):
    queries = [q.strip() for q in path.read_text(encoding="utf-8").splitlines() if q.strip()]
    if len(queries) != 50 or len(set(queries)) != 50:
        raise ValueError("The Checkpoint 1 audit requires exactly 50 distinct queries")
    return queries


def verify_plan(plan, exact):
    nodes = [plan]
    scans = []
    while nodes:
        node = nodes.pop()
        if node.get("Relation Name") == "rag_chunks":
            scans.append((node["Node Type"], node.get("Index Name")))
        nodes.extend(node.get("Plans", []))
    required = ("Seq Scan", None) if exact else ("Index Scan", "idx_chunks_hnsw")
    if scans != [required]:
        raise RuntimeError(f"Expected {required}, observed {scans}")


def run_audit(db_url, queries, embedder, output=OUTPUT):
    if len(queries) != 50 or len(set(queries)) != 50:
        raise ValueError("Expected 50 distinct queries")
    vectors = [vector_literal(embedder.embed_query(q)) for q in queries]
    k = 10
    measurements = []
    with snapshot(db_url) as cur:
        cur.execute("SELECT version() AS server, extversion FROM pg_extension WHERE extname='vector'")
        server = dict(cur.fetchone())
        cur.execute("SELECT chunk_id, md5(embedding::text) AS vector_hash FROM rag_chunks ORDER BY chunk_id")
        corpus = cur.fetchall()
        if len(corpus) <= k:
            raise ValueError("Audit needs more than k chunks for a nontrivial neighbor comparison")
        for i, (query, vector) in enumerate(zip(queries, vectors, strict=True)):
            sample = {"query": query}
            for exact in ((True, False) if i % 2 == 0 else (False, True)):
                label = "exact" if exact else "hnsw"
                verify_plan(dense_search(cur, vector, k, exact=exact, explain=True), exact)
                start = perf_counter()
                hits = dense_search(cur, vector, k, exact=exact)
                sample[label + "_ms"] = (perf_counter() - start) * 1000
                sample[label + "_ids"] = [hit["chunk_id"] for hit in hits]
            if len(set(sample["exact_ids"])) != k:
                raise ValueError("Exact reference has fewer than ten distinct neighbors")
            sample["recall_at_10"] = len(set(sample["exact_ids"]) & set(sample["hnsw_ids"])) / k
            measurements.append(sample)
    report = dict(server=server, model=MODEL, revision=REVISION, python=platform.python_version(),
                  dependencies={p: version(p) for p in ("torch", "sentence-transformers", "transformers",
                                                         "psycopg2-binary", "numpy")},
                  corpus_chunks=len(corpus), corpus_digest=hashlib.sha256(json.dumps(corpus).encode()).hexdigest(),
                  query_count=len(queries), k=k, hnsw_recall_at_10=mean(r["recall_at_10"] for r in measurements),
                  latency_scope="Client SET LOCAL, dense SELECT and fetch on an open connection, excluding EXPLAIN and encoding",
                  samples=measurements)
    for label in ("exact", "hnsw"):
        times = sorted(s[label + "_ms"] for s in measurements)
        report[label + "_p95_ms"] = times[math.ceil(0.95 * len(times)) - 1]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=PROBES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = run_audit(os.environ["DATABASE_URL"], read_queries(args.queries), SentenceTransformerEmbedder(), args.output)
    print(json.dumps({k: report[k] for k in ("query_count", "hnsw_recall_at_10", "exact_p95_ms", "hnsw_p95_ms")}))
    return int(report["hnsw_recall_at_10"] < 0.95)


if __name__ == "__main__":
    raise SystemExit(main())
