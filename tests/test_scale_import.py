import hashlib
import json
from datetime import date

import numpy as np
import pytest

from legal_agent.scale_import import load_public_snapshot


def test_public_archive_reuses_aligned_vectors_and_preserves_check_dates(tmp_path):
    index = tmp_path / 'index'
    index.mkdir()
    source = {
        'id': 'flk-test', 'kind': 'statute', 'status': 'current', 'title': '测试法规',
        'source_url': 'https://flk.npc.gov.cn/test', 'source_hash': 'abc',
        'source_checked_at': '2026-09-26T08:00:00+08:00',
        'issuing_body': '测试发布者', 'level': 'law', 'effective_at': '2026-01-01',
    }
    corpus = (json.dumps(source, ensure_ascii=False) + '\n').encode()
    (tmp_path / 'corpus.jsonl').write_bytes(corpus)
    rows = [{
        'doc_id': 'flk-test', 'doc_title': '测试法规', 'chunk_id': f'entry-{i}',
        'article_no': '第一条', 'text': body,
        'metadata': {key: source[key] for key in ('source_url', 'source_hash', 'source_checked_at')},
    } for i, body in enumerate(('第一段', '第二段'))]
    (index / 'records.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    (index / 'manifest.json').write_text(json.dumps({
        'snapshot_date': '2026-09-30', 'corpus_sha256': hashlib.sha256(corpus).hexdigest(),
        'dim': 1024, 'count': 2, 'model_digest': 'verified-digest', 'vector_input': 'title-newline-passage-v1',
    }), encoding='utf-8')
    np.save(index / 'vectors.npy', np.ones((2, 1024), dtype=np.float32))

    archive = load_public_snapshot(tmp_path, 'verified-digest', 'local:bge-m3')
    statute = archive.statutes[0]
    assert statute.document.verified_on == date(2026, 9, 26)
    assert statute.document.owner is None
    assert [a.locator for a in statute.document.anchors] == ['第一条（片段 1）', '第一条（片段 2）']
    assert statute.vector_rows == [0, 1]
    with pytest.raises(ValueError, match='不兼容'):
        load_public_snapshot(tmp_path, 'different-model', 'local:bge-m3')
