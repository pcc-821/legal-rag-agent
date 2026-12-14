import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from .domain import Document
from .store import anchor_id, digest, document_version

AUTHORITY = {
    'law': '法律',
    'admin_regulation': '行政法规',
    'judicial_interpretation': '司法解释',
    'supervisory_regulation': '监察法规',
    'other': '规范性文件',
}


@dataclass
class ArchivedStatute:
    document: Document
    vector_rows: list[int]
    source_hash: str
    source_note: str | None


@dataclass
class PublicSnapshot:
    date: str
    corpus_hash: str
    encoder: str
    statutes: list[ArchivedStatute]
    vectors: np.ndarray


def ollama_digest(models) -> str:
    model = models.settings.ollama_embed_model
    tag = model if ':' in model.rsplit('/', 1)[-1] else model + ':latest'
    result = models.local_http.get(models.settings.ollama_url.rstrip('/') + '/api/tags', timeout=10)
    result.raise_for_status()
    for entry in result.json()['models']:
        if tag in {entry.get('name'), entry.get('model')} and entry.get('digest'):
            return entry['digest']
    raise ValueError(f'本机 Ollama 未找到嵌入模型 {tag}')


def load_public_snapshot(root: Path, model_digest: str, encoder: str) -> PublicSnapshot:
    index = root / 'index'
    manifest = json.loads((index / 'manifest.json').read_text(encoding='utf-8-sig'))
    when = date.fromisoformat(manifest['snapshot_date']).isoformat()
    corpus = (root / 'corpus.jsonl').read_bytes()
    checksum = hashlib.sha256(corpus).hexdigest()
    if manifest.get('corpus_sha256') != checksum:
        raise ValueError('公开语料 SHA-256 与索引清单不一致')
    if (manifest.get('model_digest') != model_digest or manifest.get('dim') != 1024
            or manifest.get('vector_input') != 'title-newline-passage-v1'):
        raise ValueError('快照嵌入模型、维度或文段格式不兼容')

    records = json.loads((index / 'records.json').read_text(encoding='utf-8-sig'))
    vectors = np.load(index / 'vectors.npy', mmap_mode='r', allow_pickle=False)
    if vectors.shape != (len(records), 1024) or len(records) != manifest.get('count'):
        raise ValueError('快照原文记录与向量行数不一致')

    docs = {}
    for line in corpus.decode('utf-8-sig').splitlines():
        if not line:
            continue
        row = json.loads(line)
        if row.get('kind') != 'statute' or row.get('status') != 'current' or not row.get('source_checked_at'):
            continue
        url = urlsplit(row['source_url'])
        if url.scheme == 'https' and url.hostname == 'flk.npc.gov.cn' and not url.username:
            if row['id'] in docs:
                raise ValueError(f'公开快照重复法规标识 {row["id"]}')
            docs[row['id']] = row

    rows_by_doc = defaultdict(list)
    seen = set()
    for i, record in enumerate(records):
        doc_id = record.get('doc_id')
        if doc_id not in docs:
            continue
        source = docs[doc_id]
        meta = record.get('metadata', {})
        if (record.get('chunk_id') in seen or record.get('doc_title') != source['title']
                or meta.get('source_url') != source['source_url'] or meta.get('source_hash') != source['source_hash']
                or meta.get('source_checked_at') != source['source_checked_at']):
            raise ValueError(f'索引文段来源无法与快照对应 {doc_id}')
        seen.add(record['chunk_id'])
        rows_by_doc[doc_id].append((i, record))
    if rows_by_doc.keys() != docs.keys() or not docs:
        raise ValueError('公开快照缺少法规文段')

    statutes = []
    for doc_id, rows in rows_by_doc.items():
        source = docs[doc_id]
        labels = [r.get('article_no') or r.get('section') or '正文' for _, r in rows]
        counts = Counter(labels)
        positions = Counter()
        anchors = []
        for (_, record), label in zip(rows, labels, strict=True):
            positions[label] += 1
            locator = f'{label[:130]}（片段 {positions[label]}）' if counts[label] > 1 else label[:160]
            refs = [f'{alias}{label}' for alias in source.get('aliases', []) if alias][:18]
            anchors.append({'locator': locator, 'text': record['text'],
                            'references': list(dict.fromkeys([label, *refs])),
                            'effective_from': source.get('effective_at') or None})
        document = Document.model_validate({
            'document_id': doc_id,
            'title': source['title'],
            'kind': 'statute',
            'version': f'{when} 公开法规快照',
            'publisher': source['issuing_body'],
            'authority': AUTHORITY.get(source['level'], source['level']),
            'official_url': source['source_url'],
            'verified_on': source['source_checked_at'][:10],
            'anchors': anchors,
        })
        source_name = source.get('source_name')
        source_note = source_name if source_name and source_name != 'flk.npc.gov.cn' else None
        statutes.append(ArchivedStatute(document, [i for i, _ in rows], source['source_hash'], source_note))

    all_rows = [i for statute in statutes for i in statute.vector_rows]
    for start in range(0, len(all_rows), 2048):
        batch = vectors[all_rows[start:start + 2048]]
        if not np.isfinite(batch).all() or not np.any(batch, axis=1).all():
            raise ValueError('快照中存在不可用的向量')
    return PublicSnapshot(when, checksum, encoder, statutes, vectors)


def publish_public_snapshot(store, snapshot: PublicSnapshot, *, expected_revision: int | None = None) -> dict:
    keyed = {document_version(item.document): item for item in snapshot.statutes}
    with store.pool.connection() as connection, connection.transaction():
        connection.execute("SET LOCAL statement_timeout = '5min'")
        connection.execute('SELECT pg_advisory_xact_lock(150637)')
        if expected_revision is not None:
            current = connection.execute('SELECT COALESCE(max(id),0) FROM corpus_revision').fetchone()[0]
            if current != expected_revision:
                raise ValueError(f'知识库已从验收版本 {expected_revision} 变为 {current}，请先复测')
        existing = {row[0] for row in connection.execute(
            'SELECT id FROM source_document WHERE id = ANY(%s)', (list(keyed),),
        ).fetchall()}
        pending = [(key, item) for key, item in keyed.items() if key not in existing]
        if not pending:
            return {'created_documents': 0, 'created_anchors': 0, 'already_present': len(existing)}

        revision = connection.execute('INSERT INTO corpus_revision DEFAULT VALUES RETURNING id').fetchone()[0]
        register_vector(connection)
        with connection.cursor() as cursor:
            cursor.executemany(
                'INSERT INTO source_document (id,document_id,kind,revision,data) VALUES (%s,%s,%s,%s,%s)',
                [(key, item.document.document_id, 'statute', revision, Jsonb({
                    **item.document.model_dump(mode='json', exclude={'anchors', 'owner'}),
                    'source_sha256': item.source_hash, 'archive_sha256': snapshot.corpus_hash,
                    'source_note': item.source_note,
                })) for key, item in pending],
            )
            with cursor.copy('COPY source_anchor (id,document_version,data,text_hash) FROM STDIN') as copy:
                for key, item in pending:
                    for anchor in item.document.anchors:
                        copy.write_row((anchor_id(key, anchor.locator, anchor.page), key,
                                        Jsonb(anchor.model_dump(mode='json')), digest(anchor.text)))
            with cursor.copy(
                'COPY source_vector (anchor_id,encoder,revision,embedding) FROM STDIN (FORMAT BINARY)',
            ) as copy:
                copy.set_types(['text', 'text', 'int8', 'vector'])
                for key, item in pending:
                    for anchor, i in zip(item.document.anchors, item.vector_rows, strict=True):
                        copy.write_row((anchor_id(key, anchor.locator, anchor.page), snapshot.encoder,
                                        revision, snapshot.vectors[i]))
        return {'created_documents': len(pending), 'created_anchors': sum(len(item.vector_rows) for _, item in pending),
                'already_present': len(existing), 'revision': revision}
