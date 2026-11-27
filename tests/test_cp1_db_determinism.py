"""Checkpoint 1 acceptance on two newly created databases. Requires CREATEDB."""

import hashlib
import os
import uuid
from contextlib import ExitStack, closing, contextmanager

import psycopg2
import pytest
import yaml
from psycopg2 import sql
from psycopg2.extensions import make_dsn
from psycopg2.extras import RealDictCursor, execute_values

from scripts.seed_ephemeral_db import ROOT, embed_corpus, write_corpus
from src.sentinel_rag.db.index_audit import read_queries, run_audit, verify_plan
from src.sentinel_rag.db.retriever import (
    HybridPGVectorRetriever, MODEL, REVISION, SentenceTransformerEmbedder,
    dense_search, snapshot, vector_literal,
)
from src.sentinel_rag.reranker.cross_encoder import CrossEncoderReranker, REVISION as RERANK_REVISION


@contextmanager
def fresh_database(dsn):
    name = "cp1_" + uuid.uuid4().hex
    with closing(psycopg2.connect(dsn, connect_timeout=10)) as admin:
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(name)))
            try:
                yield make_dsn(dsn, dbname=name)
            finally:
                cur.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


@pytest.fixture(scope="module")
def stack():
    dsns = [os.environ["DATABASE_URL"], os.environ["CP1_SECOND_DATABASE_URL"]]
    systems = []
    for dsn in dsns:
        with snapshot(dsn) as cur:
            cur.execute("SELECT system_identifier FROM pg_control_system()")
            systems.append(cur.fetchone()["system_identifier"])
    assert len(set(systems)) == 2, "Use two independently initialized PostgreSQL clusters"
    paths = sorted((ROOT / "data/corpus").glob("*.md"))
    cfg = yaml.safe_load((ROOT / "config/rag_config.yaml").read_text())["retrieval"]
    assert cfg["embedding_model"] == MODEL
    embedder = SentenceTransformerEmbedder(cfg["embedding_model"])
    reranker = CrossEncoderReranker()
    with ExitStack() as cleanup:
        dbs = []
        for dsn, order in zip(dsns, (paths, paths[::-1]), strict=True):
            db = cleanup.enter_context(fresh_database(dsn))
            write_corpus(db, embed_corpus(order, embedder, cfg))
            dbs.append(db)
        yield dbs, embedder, reranker


def test_exact_repeatability(stack, monkeypatch, json_metadata):
    dbs, embedder, reranker = stack
    monkeypatch.setenv("CI_EXACT_KNN", "true")
    readers = [HybridPGVectorRetriever(db, embedder, reranker) for db in dbs]
    queries = read_queries()[:20]
    largest_error = 0
    cases = []
    system_ids = []
    with snapshot(dbs[0]) as first, snapshot(dbs[1]) as second:
        for cur in (first, second):
            cur.execute("SELECT system_identifier FROM pg_control_system()")
            system_ids.append(cur.fetchone()["system_identifier"])
        for q in queries:
            vec = vector_literal(embedder.embed_query(q))
            a, b = [dense_search(c, vec, 20, exact=True) for c in (first, second)]
            ids = [r["chunk_id"] for r in a]
            assert len(set(ids)) == 20
            assert ids == [r["chunk_id"] for r in b]
            for left, right in zip(a, b, strict=True):
                error = abs(left["cosine_dist"] - right["cosine_dist"])
                assert error <= 1e-6
                largest_error = max(largest_error, error)
            ranked = [[r["chunk_id"] for r in reader.retrieve_and_rerank(q)] for reader in readers]
            assert len(ranked[0]) == 5 and ranked[0] == ranked[1]
            cases.append(dict(query=q, dense_ids=ids, final_ids=ranked[0]))
    # A real BGE embedding shared by 21 test passages creates a tie across LIMIT 20.
    # Use session-local tables so the audit still sees only the versioned corpus.
    keys = sorted(hashlib.sha256(f"tie-fixture-{i}".encode()).hexdigest() for i in range(21))
    vector = vector_literal(embedder.embed_documents(["Identical passage for a cutoff tie."])[0])
    for db, order in zip(dbs, (keys, reversed(keys)), strict=True):
        with closing(psycopg2.connect(db)) as conn, conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("CREATE TEMP TABLE rag_chunks (LIKE public.rag_chunks INCLUDING DEFAULTS) ON COMMIT DROP")
            execute_values(cur, "INSERT INTO rag_chunks (chunk_id, doc_id, content, embedding) VALUES %s",
                           [(key, key, "Identical passage for a cutoff tie.", vector) for key in order])
            hits = dense_search(cur, vector, 20, exact=True)
            assert [r["chunk_id"] for r in hits] == keys[:20]
    json_metadata.update(queries=cases, max_distance_error=largest_error, cluster_ids=system_ids,
                         boundary_tie_candidates=len(keys),
                         file_order=["ascending", "descending"], embedder_revision=REVISION,
                         reranker_revision=RERANK_REVISION)


def test_query_plans(stack, monkeypatch, json_metadata):
    dbs, embedder, _ = stack
    vec = vector_literal(embedder.embed_query("How are nearest neighbors ranked?"))
    with snapshot(dbs[0]) as cur:
        for exact in (True, False):
            monkeypatch.setenv("CI_EXACT_KNN", str(exact).lower())
            reader = HybridPGVectorRetriever(dbs[0], embedder)
            plan = dense_search(cur, vec, 20, exact=reader.is_ci_deterministic, explain=True)
            verify_plan(plan, exact)
            json_metadata["exact" if exact else "production"] = plan
        cur.execute("SHOW hnsw.iterative_scan")
        assert cur.fetchone()["hnsw.iterative_scan"] == "strict_order"
        cur.execute("SHOW hnsw.ef_search")
        assert cur.fetchone()["hnsw.ef_search"] == "100"


def test_identifier_rank(stack, monkeypatch, json_metadata):
    dbs, embedder, reranker = stack
    monkeypatch.setenv("CI_EXACT_KNN", "true")
    reader = HybridPGVectorRetriever(dbs[0], embedder, reranker)
    identifier = "enable_bitmapscan"
    q = identifier
    with snapshot(dbs[0]) as cur:
        cur.execute("SELECT chunk_id FROM rag_chunks WHERE strpos(content,%s)>0", (identifier,))
        targets = cur.fetchall()
        assert len(targets) == 1
        target = targets[0]["chunk_id"]
        dense = dense_search(cur, vector_literal(embedder.embed_query(q)), 20, exact=True)
    dense_rank = next((i for i, r in enumerate(dense, 1) if r["chunk_id"] == target), None)
    fused = reader.candidates(q)
    hits = reader.retrieve_and_rerank(q)
    json_metadata.update(query=q, target=target, dense_rank=dense_rank,
                         fused_ids=[h["chunk_id"] for h in fused], reranked=hits)
    assert fused[0]["chunk_id"] == target
    assert fused[0]["lex_rank"] == 1
    assert hits[0]["chunk_id"] == target
    assert len(hits) == 5
    for hit in fused:
        expected = sum(1 / (60 + r) for r in (hit["vec_rank"], hit["lex_rank"]) if r is not None)
        assert hit["rrf_score"] == pytest.approx(expected)
    assert all(0 <= hit["rerank_score"] <= 1 for hit in hits)
    assert reader.candidates(q, category="absent-category") == []


def test_index_recall(stack, json_metadata, tmp_path):
    dbs, embedder, _ = stack
    report = run_audit(dbs[0], read_queries(), embedder, tmp_path / "audit.json")
    json_metadata.update({k: v for k, v in report.items() if k != "samples"})
    assert report["query_count"] == 50
    assert report["hnsw_recall_at_10"] >= 0.95


def test_lexical_only_retrieval(stack):
    dbs, _, reranker = stack
    # A lexical-only request must work without loading an embedding model.
    reader = HybridPGVectorRetriever(dbs[0], object(), reranker, vec_weight=0,
                                     top_k_initial=2, top_k_final=1)
    results = reader.retrieve_and_rerank("the OR vector OR retrieval OR database")
    assert len(results) == 1
    assert results[0]["lex_rank"] is not None and results[0]["vec_rank"] is None
    assert len(reader.retrieve_and_rerank("the OR vector OR retrieval OR database", top_k_final=3)) == 3
