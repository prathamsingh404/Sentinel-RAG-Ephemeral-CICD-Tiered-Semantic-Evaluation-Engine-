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
