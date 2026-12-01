-- 002_fts_weighted_tsv.sql
-- Additive migration: add a title-weighted TSVECTOR (`search_tsv`) on `chunks`
-- so document titles (weight 'A') outrank chunk body text (weight 'B'), backed
-- by a dedicated GIN index while keeping the existing `chunks.tsv` column intact.

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS search_tsv TSVECTOR;

CREATE OR REPLACE FUNCTION compute_chunk_search_tsv(doc_title TEXT, chunk_content TEXT)
RETURNS TSVECTOR
LANGUAGE SQL
IMMUTABLE
AS $$
    SELECT
        setweight(to_tsvector('english', COALESCE(doc_title, '')), 'A') ||
        setweight(to_tsvector('english', COALESCE(chunk_content, '')), 'B');
$$;

CREATE OR REPLACE FUNCTION trg_chunks_set_search_tsv_fn()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    doc_title TEXT;
BEGIN
    SELECT title INTO doc_title FROM documents WHERE id = NEW.document_id;
    NEW.search_tsv := compute_chunk_search_tsv(doc_title, NEW.content);
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_chunks_set_search_tsv ON chunks;
CREATE TRIGGER trg_chunks_set_search_tsv
BEFORE INSERT OR UPDATE OF content, document_id ON chunks
FOR EACH ROW
EXECUTE FUNCTION trg_chunks_set_search_tsv_fn();

CREATE OR REPLACE FUNCTION trg_documents_refresh_chunk_search_tsv_fn()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF NEW.title IS DISTINCT FROM OLD.title THEN
        UPDATE chunks
        SET search_tsv = compute_chunk_search_tsv(NEW.title, content)
        WHERE document_id = NEW.id;
    END IF;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_documents_refresh_chunk_search_tsv ON documents;
CREATE TRIGGER trg_documents_refresh_chunk_search_tsv
AFTER UPDATE OF title ON documents
FOR EACH ROW
EXECUTE FUNCTION trg_documents_refresh_chunk_search_tsv_fn();

UPDATE chunks c
SET search_tsv = compute_chunk_search_tsv(d.title, c.content)
FROM documents d
WHERE d.id = c.document_id
  AND c.search_tsv IS NULL;

CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv
    ON chunks USING GIN (search_tsv);

ANALYZE documents;
ANALYZE chunks;
