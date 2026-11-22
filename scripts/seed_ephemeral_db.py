"""Embed the versioned Markdown corpus and replace the ephemeral corpus atomically."""

import hashlib
import json
import os
import sys
from contextlib import closing
from pathlib import Path

import psycopg2
import yaml
from psycopg2.extras import execute_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sentinel_rag.db.retriever import SentenceTransformerEmbedder, vector_literal

SCHEMA = ROOT / "src/sentinel_rag/db/schema.sql"


def read_chunks(paths, size, overlap):
    """Character offsets count Unicode code points in LF-normalized Markdown."""
    if not 0 <= overlap < size:
        raise ValueError("Expected 0 <= overlap < size")
    chunks = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for index, start in enumerate(range(0, len(text), size - overlap)):
            content = text[start:start + size].strip()
            if content:
                identity = json.dumps([path.stem, index, content], ensure_ascii=False, separators=(",", ":"))
                chunks.append(dict(chunk_id=hashlib.sha256(identity.encode()).hexdigest(),
                                   doc_id=path.stem, chunk_index=index, category="technical", content=content))
            if start + size >= len(text):
                break
    if not chunks:
        raise ValueError("Corpus contains no nonempty chunks")
    return chunks


def embed_corpus(paths, embedder, config):
    chunks = read_chunks(paths, config["chunk_size"], config["chunk_overlap"])
    vectors = embedder.embed_documents([row["content"] for row in chunks])
    for row, vector in zip(chunks, vectors, strict=True):
        vector_literal(vector)
        row["embedding"] = vector
    return chunks


def write_corpus(db_url, chunks):
    with closing(psycopg2.connect(db_url, connect_timeout=10)) as conn, conn, conn.cursor() as cur:
        cur.execute(SCHEMA.read_text(encoding="utf-8"))
        cur.execute("TRUNCATE rag_chunks")
        execute_values(cur, """INSERT INTO rag_chunks
            (chunk_id, doc_id, chunk_index, category, content, embedding) VALUES %s""",
            [(r["chunk_id"], r["doc_id"], r["chunk_index"], r["category"], r["content"],
              vector_literal(r["embedding"])) for r in chunks], template="(%s,%s,%s,%s,%s,%s::vector)")
        cur.execute("ANALYZE rag_chunks")


def seed_database():
    config = yaml.safe_load((ROOT / "config/rag_config.yaml").read_text())["retrieval"]
    paths = sorted((ROOT / "data/corpus").glob("*.md"))
    chunks = embed_corpus(paths, SentenceTransformerEmbedder(config["embedding_model"]), config)
    db_url = os.getenv("DATABASE_URL")
    if db_url:
        write_corpus(db_url, chunks)
    else:
        (ROOT / "data/seeded_chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    print(f"Seeded {len(chunks)} chunks from {len(paths)} Markdown files into "
          f"{'PostgreSQL' if db_url else 'the offline JSON snapshot'}")


if __name__ == "__main__":
    seed_database()
