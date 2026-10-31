-- ==========================================================
-- Sentinel-RAG Database Schema (PostgreSQL + pgvector)
-- ==========================================================

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id VARCHAR(64) PRIMARY KEY,
    doc_id VARCHAR(128) NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    embedding vector(384) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_id 
    ON rag_chunks(doc_id);

-- Production HNSW index for sub-10ms Approximate Nearest Neighbor (ANN) search
CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw 
    ON rag_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

