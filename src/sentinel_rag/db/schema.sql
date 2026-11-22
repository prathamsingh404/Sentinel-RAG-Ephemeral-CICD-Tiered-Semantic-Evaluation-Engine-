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
