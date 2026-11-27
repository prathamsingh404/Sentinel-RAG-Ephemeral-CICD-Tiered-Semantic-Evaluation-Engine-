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


class HybridPGVectorRetriever:
    def __init__(self, db_url, embedding_client=None, reranker=None, *, vec_weight=1.0, lex_weight=1.0,
                 top_k_initial=20, top_k_final=5):
        self.db_url = db_url
        self.embedder = embedding_client or SentenceTransformerEmbedder()
        self.reranker = reranker or CrossEncoderReranker()
        self.weights = (vec_weight, lex_weight)
        if not 1 <= top_k_final <= top_k_initial:
            raise ValueError("Expected 1 <= top_k_final <= top_k_initial")
        self.top_k_initial = top_k_initial
        self.top_k_final = top_k_final
        if not all(math.isfinite(w) and w >= 0 for w in self.weights) or not any(self.weights):
            raise ValueError("At least one retrieval weight must be positive and both finite/nonnegative")
        mode = os.getenv("CI_EXACT_KNN", "false").strip().lower()
        if mode not in {"true", "1", "yes", "false", "0", "no"}:
            raise ValueError("Invalid CI_EXACT_KNN setting")
        self.is_ci_deterministic = mode in {"true", "1", "yes"}

    def candidates(self, query, limit=20, *, category=None):
        if limit < 1:
            raise ValueError("Candidate limit must be positive")
        if not query.strip():
            raise ValueError("Expected a nonempty query")
        vec_weight, lex_weight = self.weights
        vector = vector_literal(self.embedder.embed_query(query)) if vec_weight else None
        stmt = """SELECT chunk_id, doc_id, chunk_index, category, content
                  FROM rag_chunks, websearch_to_tsquery('english', %s) AS q
                  WHERE content_tsv @@ q"""
        params = [query]
        if category is not None:
            stmt += " AND category = %s"
            params.append(category)
        stmt += ' ORDER BY ts_rank_cd(content_tsv, q) DESC, chunk_id COLLATE "C" LIMIT %s'
        with snapshot(self.db_url) as cur:
            lexical = []
            if lex_weight:
                cur.execute(stmt, [*params, limit])
                lexical = cur.fetchall()
            dense = []
            if vector is not None:
                dense = dense_search(cur, vector, limit, exact=self.is_ci_deterministic, category=category)
        return fuse(dense, lexical, self.weights, limit)

    def retrieve_and_rerank(self, query, top_k_initial=None, top_k_final=None, *, category=None):
        if top_k_final is None:
            top_k_final = self.top_k_final
        if top_k_initial is None:
            top_k_initial = max(self.top_k_initial, top_k_final)
        if not 1 <= top_k_final <= top_k_initial:
            raise ValueError("Expected 1 <= top_k_final <= top_k_initial")
        hits = self.candidates(query, top_k_initial, category=category)
        scores = self.reranker.predict([(query, hit["content"]) for hit in hits])
        for hit, score in zip(hits, scores, strict=True):
            hit["rerank_score"] = score
        return sorted(hits, key=lambda h: (-h["rerank_score"], -h["rrf_score"], h["chunk_id"]))[:top_k_final]
