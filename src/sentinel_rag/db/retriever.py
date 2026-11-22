"""Dense cosine search, English cover-density search and weighted rank fusion."""

import math
import os
from contextlib import closing, contextmanager
from functools import cached_property

import psycopg2
from psycopg2.extras import RealDictCursor

from ..reranker.cross_encoder import CrossEncoderReranker

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


class SentenceTransformerEmbedder:
    def __init__(self, model_name=MODEL):
        self.model_name = model_name

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name, device="cpu",
                                   revision=REVISION if self.model_name == MODEL else None)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def embed_query(self, text):
        if not text.strip():
            raise ValueError("Expected a nonempty query")
        if self.model_name == MODEL:
            text = "Represent this sentence for searching relevant passages: " + text
        return self.embed_documents([text])[0]


@contextmanager
def snapshot(db_url):
    with closing(psycopg2.connect(db_url, connect_timeout=10)) as conn:
        conn.set_session(isolation_level="REPEATABLE READ", readonly=True)
        with conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            yield cur


def vector_literal(vector):
    if len(vector) != 384 or not all(map(math.isfinite, vector)) or not any(vector):
        raise ValueError("Cosine search requires a finite, nonzero 384-dimensional embedding")
    return "[" + ",".join(map(str, vector)) + "]"


def dense_search(cur, vector, k, *, exact, category=None, explain=False):
    if k < 1:
        raise ValueError("k must be positive")
    if exact:
        cur.execute("SET LOCAL enable_indexscan = off")
        cur.execute("SET LOCAL enable_bitmapscan = off")
        cur.execute("SET LOCAL enable_seqscan = on")
    else:
        cur.execute("SET LOCAL enable_indexscan = on")
        cur.execute("SET LOCAL hnsw.ef_search = 100")
        cur.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        # Explicit ANN mode, even when a small table is cheaper to scan.
        cur.execute("SET LOCAL enable_seqscan = off")

    stmt = """SELECT chunk_id, doc_id, chunk_index, category, content,
                     embedding <=> %s::vector AS cosine_dist FROM rag_chunks"""
    params = [vector]
    if category is not None:
        stmt += " WHERE category = %s"
        params.append(category)
    stmt += " ORDER BY cosine_dist"
    if exact:
        stmt += ', chunk_id COLLATE "C"'
    stmt += " LIMIT %s"
    params.append(k)
    if explain:
        cur.execute("EXPLAIN (FORMAT JSON) " + stmt, params)
        return cur.fetchone()["QUERY PLAN"][0]["Plan"]
    cur.execute(stmt, params)
    return cur.fetchall()


def fuse(dense, lexical, weights, limit):
    merged = {}
    for rows, field, weight in zip((dense, lexical), ("vec_rank", "lex_rank"), weights):
        if weight == 0:
            continue
        for rank, row in enumerate(rows, 1):
            hit = merged.setdefault(row["chunk_id"], dict(vec_rank=None, lex_rank=None,
                                                         cosine_dist=None, rrf_score=0.0))
            hit.update(row)
            hit[field] = rank
            hit["rrf_score"] += weight / (60 + rank)
    return sorted(merged.values(), key=lambda h: (-h["rrf_score"], h["chunk_id"]))[:limit]
