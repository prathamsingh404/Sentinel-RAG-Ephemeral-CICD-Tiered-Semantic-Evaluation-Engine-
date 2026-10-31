"""Deterministic Seeder for Ephemeral pgvector and Local Testing Environments.

Reads technical corpus markdown files, chunks them according to config/rag_config.yaml,
computes deterministic SHA-256 chunk identifiers, generates embeddings, and inserts
records into PostgreSQL pgvector (or writes to data/seeded_chunks.json for local/CI test mode).
"""

import glob
import hashlib
import json
import logging
import os
import sys
from typing import List, Dict, Any
import yaml

# Ensure project root is in PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.db.vector_store import get_embedder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def recursive_split_text(text: str, chunk_size: int, chunk_overlap: int, separators: List[str]) -> List[str]:
    """Splits text recursively based on markdown structural separators."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chosen_sep = ""
    for sep in separators:
        if sep in text:
            chosen_sep = sep
            break

    if not chosen_sep:
        # Fallback character split
        chunks = []
        start = 0
        while start < len(text):
            chunks.append(text[start : start + chunk_size])
            start += chunk_size - chunk_overlap
        return chunks

    splits = text.split(chosen_sep)
    merged_chunks = []
    current_chunk = []
    current_len = 0

    for s in splits:
        s_len = len(s) + len(chosen_sep)
        if current_len + s_len > chunk_size and current_chunk:
            combined = chosen_sep.join(current_chunk).strip()
            if combined:
                merged_chunks.append(combined)
            current_chunk = [s]
            current_len = s_len
        else:
            current_chunk.append(s)
            current_len += s_len

    if current_chunk:
        combined = chosen_sep.join(current_chunk).strip()
        if combined:
            merged_chunks.append(combined)

    return merged_chunks


def seed_database():
    """Main seeding function."""
    config_path = os.path.join(os.path.dirname(__file__), "..", "config", "rag_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    chunk_size = cfg["retrieval"]["chunk_size"]
    chunk_overlap = cfg["retrieval"]["chunk_overlap"]
    embedding_model = cfg["retrieval"]["embedding_model"]

    logger.info(
        f"Seeding with chunk_size={chunk_size}, chunk_overlap={chunk_overlap}, embedder={embedding_model}"
    )

    embedder = get_embedder(embedding_model)
    corpus_dir = os.path.join(os.path.dirname(__file__), "..", "data", "corpus")
    doc_paths = sorted(glob.glob(os.path.join(corpus_dir, "*.md")))

    if not doc_paths:
        logger.error(f"No markdown documents found in {corpus_dir}")
        sys.exit(1)

    separators = ["\n## ", "\n### ", "\n\n", "\n", " "]
    all_chunks = []

    for path in doc_paths:
        doc_id = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        text_chunks = recursive_split_text(content, chunk_size, chunk_overlap, separators)
        logger.info(f"Document '{doc_id}': generated {len(text_chunks)} chunks.")

        if not text_chunks:
            continue

        vectors = embedder.embed_documents(text_chunks)

        for idx, (chunk_text, vec) in enumerate(zip(text_chunks, vectors)):
            chunk_hash = hashlib.sha256(f"{doc_id}_{idx}_{chunk_text}".encode("utf-8")).hexdigest()[:16]
            all_chunks.append({
                "chunk_id": chunk_hash,
                "doc_id": doc_id,
                "content": chunk_text,
                "embedding": vec,
            })

    logger.info(f"Total chunks generated across corpus: {len(all_chunks)}")

    # Always persist a local JSON copy for in-memory and offline testing
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    seeded_json_path = os.path.join(data_dir, "seeded_chunks.json")
    with open(seeded_json_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)
    logger.info(f"Saved {len(all_chunks)} chunks to {seeded_json_path}")

    # If DATABASE_URL is present, ingest into PostgreSQL + pgvector
    db_url = os.getenv("DATABASE_URL")
    if db_url and db_url.startswith("postgres"):
        import psycopg2

        logger.info(f"Connecting to ephemeral database at {db_url}")
        schema_path = os.path.join(os.path.dirname(__file__), "..", "src", "db", "schema.sql")
        with open(schema_path, "r", encoding="utf-8") as sf:
            schema_sql = sf.read()

        with psycopg2.connect(db_url) as conn:
            with conn.cursor() as cur:
                cur.execute(schema_sql)
                # Clear previous chunks for clean ephemeral isolation
                cur.execute("TRUNCATE TABLE rag_chunks;")

                for c in all_chunks:
                    vec_literal = "[" + ",".join(f"{x:.6f}" for x in c["embedding"]) + "]"
                    cur.execute(
                        """
                        INSERT INTO rag_chunks (chunk_id, doc_id, content, embedding)
                        VALUES (%s, %s, %s, %s::vector)
                        """,
                        (c["chunk_id"], c["doc_id"], c["content"], vec_literal),
                    )
            conn.commit()
        logger.info("Successfully seeded PostgreSQL pgvector table 'rag_chunks'.")
    else:
        logger.info("DATABASE_URL not set or not postgres. Seeded JSON snapshot will be used.")


if __name__ == "__main__":
    seed_database()

