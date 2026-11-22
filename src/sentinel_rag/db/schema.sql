CREATE EXTENSION IF NOT EXISTS vector;

DO $$
DECLARE
    version_parts int[];
BEGIN
    SELECT string_to_array(extversion, '.')::int[] INTO version_parts
    FROM pg_extension WHERE extname = 'vector';
    IF version_parts < ARRAY[0, 8, 0] THEN
        RAISE EXCEPTION 'Checkpoint 1 requires pgvector >= 0.8.0';
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id text PRIMARY KEY,
    doc_id text NOT NULL,
    chunk_index integer CHECK (chunk_index >= 0),
    category text,
    content text NOT NULL,
    embedding vector(384) NOT NULL,
    content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    metadata jsonb DEFAULT '{}'::jsonb,
    created_at timestamptz DEFAULT CURRENT_TIMESTAMP
);

-- Upgrade the original development schema when the ephemeral seeder is reused.
ALTER TABLE rag_chunks ADD COLUMN IF NOT EXISTS chunk_index integer,
                       ADD COLUMN IF NOT EXISTS category text,
                       ADD COLUMN IF NOT EXISTS content_tsv tsvector
                           GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON rag_chunks USING gin (content_tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_hnsw ON rag_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 200);
DROP INDEX IF EXISTS idx_rag_chunks_embedding_hnsw;
CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_id ON rag_chunks (doc_id);
