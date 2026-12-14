import hashlib
from collections.abc import Sequence
from importlib.resources import files
from threading import Lock
from uuid import UUID
from weakref import WeakSet

import numpy as np
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from .domain import Document, Evidence
from .performance import count, timed


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def document_version(doc: Document) -> str:
    return digest(doc.model_dump_json())


def anchor_id(version: str, locator: str, page: int | None) -> str:
    return digest(f'{version}:{locator}:{page}')


class Store:
    def __init__(self, pool: ConnectionPool):
        self.pool = pool
        self._vector_connections: WeakSet = WeakSet()
        self._vector_lock = Lock()

    def _ensure_vector(self, connection) -> None:
        with self._vector_lock:
            if connection in self._vector_connections:
                return
        register_vector(connection)
        for stmt in ('SET hnsw.ef_search = 200', 'SET hnsw.iterative_scan = relaxed_order'):
            try:
                connection.execute(stmt)
            except Exception:
                pass
        with self._vector_lock:
            self._vector_connections.add(connection)

    def setup(self):
        with self.pool.connection() as connection, connection.transaction():
            connection.execute('SET LOCAL statement_timeout = 0')
            connection.execute(files('legal_agent').joinpath('schema.sql').read_text(encoding='utf-8'))

    def publish(self, doc: Document, embeddings: dict[str, list[list[float]]], graph_id: str | None) -> str:
        version = document_version(doc)
        metadata = doc.model_dump(mode='json', exclude={'anchors', 'owner'})
        anchors = [(anchor_id(version, a.locator, a.page), a) for a in doc.anchors]
        if any(len(vectors) != len(anchors) for vectors in embeddings.values()):
            raise ValueError('向量数量与原文锚点数量不一致')
        with self.pool.connection() as connection, connection.transaction():
            connection.execute('SELECT pg_advisory_xact_lock(150637)')
            existing = connection.execute(
                'SELECT disabled FROM source_document WHERE id = %s', (version,),
            ).fetchone()
            if existing:
                if existing[0]:
                    raise ValueError('此文档版本已撤销，请用新的版本标识重新入库')
                if not embeddings and graph_id is None:
                    return version
            revision = connection.execute('INSERT INTO corpus_revision DEFAULT VALUES RETURNING id').fetchone()[0]
            connection.execute(
                '''INSERT INTO source_document (id, document_id, owner, kind, revision, data)
                   VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING''',
                (version, doc.document_id, doc.owner, doc.kind, revision, Jsonb(metadata)),
            )
            if graph_id:
                connection.execute(
                    '''INSERT INTO source_graph_revision (document_version, revision, graph_id)
                       VALUES (%s,%s,%s) ON CONFLICT (document_version, graph_id) DO NOTHING''',
                    (version, revision, graph_id),
                )
            if embeddings:
                self._ensure_vector(connection)
            with connection.cursor() as cursor:
                cursor.executemany(
                    '''INSERT INTO source_anchor (id, document_version, data, text_hash)
                       VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING''',
                    [(key, version, Jsonb(anchor.model_dump(mode='json')), digest(anchor.text))
                     for key, anchor in anchors],
                )
                for encoder, vectors in embeddings.items():
                    cursor.executemany(
                        '''INSERT INTO source_vector (anchor_id, encoder, revision, embedding)
                           VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING''',
                        [(key, encoder, revision, np.asarray(vector, dtype=np.float32))
                         for (key, _), vector in zip(anchors, vectors, strict=True)],
                    )
        return version

    def snapshot(self) -> int:
        with self.pool.connection() as connection:
            return connection.execute('SELECT COALESCE(max(id),0) FROM corpus_revision').fetchone()[0]

    @timed('db.evidence')
    def list_evidence(self, revision: int, principal: str, contracts: Sequence[str],
                      *, anchor_ids: Sequence[str] | None = None,
                      kinds: Sequence[str] | None = None,
                      law_refs: Sequence[tuple[str, str]] | None = None,
                      private: bool | None = None) -> list[Evidence]:
        if (anchor_ids is not None and not anchor_ids) or (law_refs is not None and not law_refs):
            return []
        anchor_filter = '' if anchor_ids is None else 'AND a.id = ANY(%s)'
        law_filter = ''
        allowed_kinds = None if kinds is None else list(kinds)
        params = (revision, principal, list(contracts), private, private, revision, revision, allowed_kinds, allowed_kinds)
        if anchor_ids is not None:
            params += (list(anchor_ids),)
        if law_refs is not None:
            law_filter = '''AND d.kind = 'statute' AND EXISTS (
                               SELECT 1 FROM unnest(%s::text[], %s::text[]) AS ref(title, locator)
                               WHERE ref.title = d.data->>'title' AND ref.locator = a.data->>'locator'
                           )'''
            titles, locators = zip(*law_refs)
            params += (list(titles), list(locators))
        with self.pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(
                f'''WITH visible AS (
                       SELECT DISTINCT ON (document_id, owner, (data->>'version')) *
                       FROM source_document
                       WHERE NOT disabled AND revision <= %s AND
                             (owner IS NULL OR (owner = %s AND (kind <> 'contract' OR document_id = ANY(%s))))
                             AND (%s::boolean IS NULL OR (owner IS NOT NULL) = %s)
                       ORDER BY document_id, owner, (data->>'version'), revision DESC, id
                   ), graph_versions AS (
                       SELECT d.id,
                              COALESCE(g.graph_id, CASE WHEN d.graph_revision <= %s THEN d.id END) AS graph_version
                       FROM visible d
                       LEFT JOIN LATERAL (
                           SELECT graph_id FROM source_graph_revision
                           WHERE document_version = d.id AND revision <= %s
                           ORDER BY revision DESC LIMIT 1
                       ) g ON true
                   )
                   SELECT a.id, a.document_version AS version_id, a.data AS anchor, a.text_hash, d.data,
                          g.graph_version, d.owner IS NOT NULL AS private
                   FROM visible d JOIN source_anchor a ON d.id = a.document_version
                   JOIN graph_versions g ON g.id = d.id
                   WHERE (%s::text[] IS NULL OR d.kind = ANY(%s))
                   {anchor_filter}
                   {law_filter}
                   ORDER BY a.id''',
                params,
            ).fetchall()
        count('db.evidence_rows', len(rows))
        return [Evidence.model_validate({
            **{key: row['data'][key] for key in (
                'document_id', 'version', 'title', 'kind', 'jurisdiction', 'region',
                'authority', 'official_url', 'verified_on', 'cloud_allowed',
            )},
            'source_note': row['data'].get('source_note'),
            **{key: row[key] for key in ('id', 'version_id', 'anchor', 'text_hash', 'graph_version', 'private')},
        }) for row in rows]

    def list_documents(self, principal: str, kind: str | None, query: str, limit: int, offset: int) -> tuple:
        with self.pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
            count = cursor.execute(
                '''SELECT count(*) AS total FROM source_document d
                   WHERE NOT d.disabled AND (d.owner IS NULL OR d.owner = %s)
                         AND (%s::text IS NULL OR d.kind = %s)
                         AND strpos(lower((d.data->>'title') || ' ' || d.document_id), lower(%s)) > 0''',
                (principal, kind, kind, query),
            ).fetchone()['total']
            rows = cursor.execute(
                '''WITH page AS (
                       SELECT d.* FROM source_document d
                       WHERE NOT d.disabled AND (d.owner IS NULL OR d.owner = %s)
                             AND (%s::text IS NULL OR d.kind = %s)
                             AND strpos(lower((d.data->>'title') || ' ' || d.document_id), lower(%s)) > 0
                       ORDER BY d.revision DESC, d.id LIMIT %s OFFSET %s
                   )
                   SELECT d.id AS version_id, d.document_id, d.kind, d.data->>'title' AS title,
                          d.data->>'version' AS version, d.data->>'publisher' AS publisher,
                          d.data->>'verified_on' AS verified_on, d.owner IS NOT NULL AS private,
                          (d.graph_revision IS NOT NULL OR EXISTS (
                              SELECT 1 FROM source_graph_revision g WHERE g.document_version = d.id
                          )) AS graph_ready,
                          (SELECT count(*) FROM source_anchor a WHERE a.document_version = d.id) AS fragments,
                          ARRAY(SELECT DISTINCT v.encoder FROM source_anchor a
                                JOIN source_vector v ON a.id = v.anchor_id
                                WHERE a.document_version = d.id ORDER BY v.encoder) AS encoders
                   FROM page d ORDER BY d.revision DESC, d.id''',
                (principal, kind, kind, query, limit, offset),
            ).fetchall()
        return count, rows

    def document_fragments(self, version: str, principal: str, limit: int, offset: int) -> dict | None:
        with self.pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
            doc = cursor.execute(
                '''SELECT data->>'title' AS title, data->>'version' AS version, kind,
                          data->>'official_url' AS official_url, data->>'source_note' AS source_note,
                          data->>'verified_on' AS verified_on
                   FROM source_document WHERE id = %s AND NOT disabled AND (owner IS NULL OR owner = %s)''',
                (version, principal),
            ).fetchone()
            if doc is None:
                return None
            fragments = cursor.execute(
                '''SELECT id, data AS anchor FROM source_anchor
                   WHERE document_version = %s
                   ORDER BY (data->>'page')::int NULLS LAST, data->>'locator', id LIMIT %s OFFSET %s''',
                (version, limit + 1, offset),
            ).fetchall()
        return {**doc, 'fragments': fragments[:limit], 'has_more': len(fragments) > limit}

    def account_contracts(self, principal: str) -> list[dict]:
        with self.pool.connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
            return cursor.execute(
                '''SELECT DISTINCT ON (document_id) document_id, data->>'title' AS title
                   FROM source_document WHERE NOT disabled AND kind = 'contract' AND owner = %s
                   ORDER BY document_id, revision DESC''',
                (principal,),
            ).fetchall()

    @timed('db.vector_rank')
    def vector_search_scored(
        self, revision: int, encoder: str, vector: list[float], allowed_ids: list[str], limit: int,
    ) -> list[tuple[str, float]]:
        if not allowed_ids:
            return []
        vec = np.asarray(vector, dtype=np.float32)
        with self.pool.connection() as connection:
            self._ensure_vector(connection)
            if len(allowed_ids) > 2000:
                oversample = min(200, max(limit * 2, 120))
                allowed_set = set(allowed_ids)
                candidates = connection.execute(
                    '''SELECT anchor_id, 1.0 - (embedding <=> %s) AS sim
                       FROM source_vector
                       WHERE encoder = %s AND revision <= %s
                       ORDER BY embedding <=> %s LIMIT %s''',
                    (vec, encoder, revision, vec, oversample),
                ).fetchall()
                filtered = [(aid, float(sim)) for aid, sim in candidates if aid in allowed_set][:limit]
                if len(filtered) >= limit:
                    return filtered
            rows = connection.execute(
                '''SELECT anchor_id, 1.0 - (embedding <=> %s) AS sim
                   FROM source_vector
                   WHERE encoder = %s AND revision <= %s AND anchor_id = ANY(%s)
                   ORDER BY embedding <=> %s, anchor_id LIMIT %s''',
                (vec, encoder, revision, allowed_ids, vec, limit),
            ).fetchall()
            return [(aid, float(sim)) for aid, sim in rows]

    def vector_search(
        self, revision: int, encoder: str, vector: list[float], allowed_ids: list[str], limit: int,
    ) -> list[str]:
        return [aid for aid, _ in self.vector_search_scored(revision, encoder, vector, allowed_ids, limit)]

    def register_thread(self, key: UUID, principal: str):
        with self.pool.connection() as connection:
            connection.execute('INSERT INTO consultation VALUES (%s,%s) ON CONFLICT DO NOTHING', (key, principal))

    def owns_thread(self, key: UUID, principal: str) -> bool:
        with self.pool.connection() as connection:
            return connection.execute(
                'SELECT 1 FROM consultation WHERE id = %s AND principal = %s', (key, principal),
            ).fetchone() is not None

    def revoke_contract(self, document_id: str, principal: str) -> int:
        with self.pool.connection() as connection:
            return connection.execute(
                '''UPDATE source_document SET disabled = true
                   WHERE document_id = %s AND owner = %s AND kind = 'contract' AND NOT disabled''',
                (document_id, principal),
            ).rowcount

    def upsert_anchor_metadata(self, updates: Sequence[tuple[str, str, Sequence[str]]]) -> int:
        """Safely update only hierarchy & doc_queries metadata inside source_anchor.data without touching text_hash."""
        if not updates:
            return 0
        with self.pool.connection() as connection, connection.transaction():
            with connection.cursor() as cursor:
                cursor.executemany(
                    '''UPDATE source_anchor
                       SET data = data || jsonb_build_object('hierarchy', %s::text, 'doc_queries', %s::jsonb)
                       WHERE id = %s''',
                    [(hierarchy or '', Jsonb(list(queries)), aid) for aid, hierarchy, queries in updates],
                )
        return len(updates)

    def list_missing_vector_anchors(
        self,
        revision: int,
        encoder: str,
        *,
        kinds: Sequence[str] = ('statute', 'case'),
        force: bool = False,
    ) -> list[Evidence]:
        """List public statute/case anchors in revision missing embeddings for `encoder` (or all if force=True)."""
        rows = self.list_evidence(revision, '', [], kinds=list(kinds), private=False)
        if force or not rows:
            return rows
        with self.pool.connection() as connection:
            existing = {
                row[0] for row in connection.execute(
                    'SELECT anchor_id FROM source_vector WHERE encoder = %s AND revision <= %s',
                    (encoder, revision),
                ).fetchall()
            }
        return [row for row in rows if row.id not in existing]

    def upsert_vectors(
        self,
        encoder: str,
        revision: int,
        rows: Sequence[tuple[str, Sequence[float]]],
    ) -> int:
        """Insert or update vectors for an encoder without affecting other encoders in source_vector."""
        if not rows:
            return 0
        with self.pool.connection() as connection, connection.transaction():
            self._ensure_vector(connection)
            with connection.cursor() as cursor:
                cursor.executemany(
                    '''INSERT INTO source_vector (anchor_id, encoder, revision, embedding)
                       VALUES (%s, %s, %s, %s)
                       ON CONFLICT (anchor_id, encoder) DO UPDATE
                       SET embedding = EXCLUDED.embedding, revision = EXCLUDED.revision''',
                    [(aid, encoder, revision, np.asarray(vec, dtype=np.float32)) for aid, vec in rows],
                )
        return len(rows)
