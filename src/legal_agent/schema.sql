CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS corpus_revision (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS source_document (
    id text PRIMARY KEY,
    document_id text NOT NULL,
    owner text,
    kind text NOT NULL CHECK (kind IN ('statute', 'case', 'contract')),
    revision bigint NOT NULL REFERENCES corpus_revision(id),
    graph_revision bigint REFERENCES corpus_revision(id),
    disabled boolean NOT NULL DEFAULT false,
    data jsonb NOT NULL
);
ALTER TABLE source_document ADD COLUMN IF NOT EXISTS disabled boolean NOT NULL DEFAULT false;
CREATE TABLE IF NOT EXISTS source_graph_revision (
    document_version text NOT NULL REFERENCES source_document(id),
    revision bigint NOT NULL REFERENCES corpus_revision(id),
    graph_id text NOT NULL,
    PRIMARY KEY (document_version, revision),
    UNIQUE (document_version, graph_id)
);
CREATE TABLE IF NOT EXISTS source_anchor (
    id text PRIMARY KEY,
    document_version text NOT NULL REFERENCES source_document(id),
    data jsonb NOT NULL,
    text_hash text NOT NULL
);
CREATE INDEX IF NOT EXISTS source_anchor_doc_idx ON source_anchor(document_version);
CREATE TABLE IF NOT EXISTS source_vector (
    anchor_id text NOT NULL REFERENCES source_anchor(id),
    encoder text NOT NULL,
    revision bigint NOT NULL REFERENCES corpus_revision(id),
    embedding vector(1024) NOT NULL,
    PRIMARY KEY (anchor_id, encoder)
);
CREATE INDEX IF NOT EXISTS source_vector_encoder_idx ON source_vector(encoder, revision);
CREATE INDEX IF NOT EXISTS source_vector_embedding_hnsw_idx ON source_vector USING hnsw (embedding vector_cosine_ops);
CREATE TABLE IF NOT EXISTS consultation (
    id uuid PRIMARY KEY,
    principal text NOT NULL
);
