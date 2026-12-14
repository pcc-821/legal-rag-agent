import gzip
import json
import logging
import math
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)
BM25_PARAMS = {'k1': 1.5, 'b': 0.75, 'epsilon': 0.25}


def index_path(directory: Path, tokenizer_key: str, anchors) -> Path:
    key = sha256(f'1:{tokenizer_key}:{BM25_PARAMS}'.encode())
    for anchor in anchors:
        key.update(json.dumps((anchor.id, anchor.text_hash, anchor.title, anchor.anchor.locator,
                               anchor.anchor.references, anchor.anchor.hierarchy,
                               anchor.anchor.doc_queries), ensure_ascii=False).encode())
    return directory / f'bm25-{key.hexdigest()}.json.gz'


def load_index(path: Path, size: int) -> BM25Okapi | None:
    try:
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            data = json.load(stream)
        if data['fingerprint'] != path.stem.removesuffix('.json'):
            raise ValueError('文件与当前索引不匹配')
        lengths, frequencies, idf = data['lengths'], data['frequencies'], data['idf']
        if size != len(lengths) or size != len(frequencies) or not isinstance(idf, dict) or not idf:
            raise ValueError('统计量大小不匹配')
        if not all(type(length) is int and length >= 0 for length in lengths) or not sum(lengths):
            raise ValueError('文档长度无效')
        if any(not isinstance(doc, dict) or any(type(value) is not int or value <= 0 for value in doc.values())
               or sum(doc.values()) != length for length, doc in zip(lengths, frequencies, strict=True)):
            raise ValueError('词频无效')
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in idf.values()):
            raise ValueError('词权重无效')
    except FileNotFoundError:
        return None
    except (OSError, EOFError, ValueError, TypeError, KeyError, OverflowError) as error:
        logger.warning('忽略无法读取的公开 BM25 索引 (%s)', type(error).__name__)
        return None
    index = BM25Okapi.__new__(BM25Okapi)
    index.__dict__.update(BM25_PARAMS, corpus_size=size, doc_len=lengths, doc_freqs=frequencies,
                          idf=idf, avgdl=sum(lengths) / size, tokenizer=None)
    return index


def save_index(path: Path, index: BM25Okapi) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'fingerprint': path.stem.removesuffix('.json'), 'lengths': index.doc_len,
               'frequencies': index.doc_freqs, 'idf': index.idf}
    with NamedTemporaryFile(prefix='bm25-', suffix='.tmp', dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        with gzip.open(pending, 'wt', encoding='utf-8', compresslevel=3) as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
