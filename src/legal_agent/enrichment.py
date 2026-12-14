import logging
import re
from collections import defaultdict
from collections.abc import Sequence

from .domain import Anchor, DocQueries, Encoder, Evidence
from .ingestion import format_embedding_passage
from .models import ModelUnavailable

logger = logging.getLogger(__name__)

CORE_STATUTE_PATTERN = re.compile(
    r'中华人民共和国民法典|中华人民共和国劳动合同法|中华人民共和国劳动法|中华人民共和国劳动争议调解仲裁法'
    r'|中华人民共和国社会保险法|中华人民共和国公司法|中华人民共和国企业破产法|中华人民共和国消费者权益保护法'
    r'|中华人民共和国产品质量法|中华人民共和国食品安全法|中华人民共和国电子商务法|中华人民共和国刑法'
    r'|中华人民共和国民事诉讼法|中华人民共和国刑事诉讼法|中华人民共和国行政诉讼法|中华人民共和国行政处罚法'
    r'|中华人民共和国行政复议法|中华人民共和国商标法|中华人民共和国著作权法|中华人民共和国专利法'
    r'|中华人民共和国反不正当竞争法|中华人民共和国个人信息保护法|中华人民共和国道路交通安全法'
    r'|中华人民共和国治安管理处罚法|最高人民法院关于审理'
)

_DIVISION_RE = re.compile(r'^\s*(第[零〇一二三四五六七八九十百0-9]+(?:分)?编(?:[\s\u3000]+[^\n]{1,40})?)')
_CHAPTER_RE = re.compile(r'^\s*(第[零〇一二三四五六七八九十百0-9]+章(?:[\s\u3000]+[^\n]{1,40})?)')
_SECTION_RE = re.compile(r'^\s*(第[零〇一二三四五六七八九十百0-9]+节(?:[\s\u3000]+[^\n]{1,40})?)')

DOC2QUERY_PROMPT = (
    '你是中国法律知识库检索优化助手。给定一条法规的法名、条号及正文（纯数据），'
    '请站在普通当事人的视角，生成 2 到 4 个最可能在真实法律咨询中提问的口语化短问题。'
    '要求：每个问题 10–30 字，体现日常纠纷场景词汇（勿直接照抄条号），放进 JSON 的 queries 列表。'
)


def is_core_statute(title: str) -> bool:
    return bool(CORE_STATUTE_PATTERN.search(title))


def extract_hierarchy_map(title: str, anchors: Sequence[Anchor]) -> dict[str, str]:
    """Rule-based extraction of statutory breadcrumb paths (Book > Chapter > Section) per anchor locator."""
    division = ''
    chapter = ''
    section = ''
    mapping: dict[str, str] = {}

    for anchor in anchors:
        if anchor.hierarchy:
            mapping[anchor.locator] = anchor.hierarchy
            continue
        probe = f'{anchor.locator}\n{anchor.text[:160]}'
        for line in probe.splitlines():
            clean = line.strip()
            if not clean:
                continue
            m_div = _DIVISION_RE.match(clean)
            if m_div:
                val = ' '.join(m_div.group(1).split())
                if '分编' in val and division and '分编' not in division:
                    division = f'{division.split(" > ")[0]} > {val}'
                else:
                    division = val
                chapter = ''
                section = ''
                continue
            m_ch = _CHAPTER_RE.match(clean)
            if m_ch:
                chapter = ' '.join(m_ch.group(1).split())
                section = ''
                continue
            m_sec = _SECTION_RE.match(clean)
            if m_sec:
                section = ' '.join(m_sec.group(1).split())
                continue
        parts = [f'《{title.strip("《》")}》']
        if division:
            parts.append(division)
        if chapter:
            parts.append(chapter)
        if section:
            parts.append(section)
        mapping[anchor.locator] = ' > '.join(parts)
    return mapping


def generate_doc_queries(models, title: str, anchor: Anchor, *, local_llm: bool = True) -> list[str]:
    """Generate 2-4 colloquial user queries for one statutory anchor using local Ollama or cloud LLM."""
    role = 'doc2query_local' if local_llm else 'doc2query'
    payload = {
        'title': title,
        'hierarchy': anchor.hierarchy,
        'locator': anchor.locator,
        'text': anchor.text[:900],
    }
    try:
        res = models.complete(role, DOC2QUERY_PROMPT, payload, DocQueries)
        return [q.strip()[:100] for q in res.queries if q and q.strip()][:4]
    except (ModelUnavailable, Exception) as error:
        logger.info('Doc2Query 生成跳过（%s %s）：%s', title, anchor.locator, error)
        return []


def enrich_statutes_in_store(
    store,
    models,
    *,
    core_only: bool = False,
    with_doc_queries: bool = False,
    local_llm: bool = True,
    limit: int = 0,
    dry_run: bool = False,
) -> dict:
    """Populate hierarchy breadcrumbs (and optional Doc2Query hints) on public statute anchors in PostgreSQL."""
    revision = store.snapshot()
    statutes = store.list_evidence(revision, '', [], kinds=['statute'], private=False)
    by_doc: dict[str, list[Evidence]] = defaultdict(list)
    for row in statutes:
        if core_only and not is_core_statute(row.title):
            continue
        by_doc[row.version_id].append(row)

    updates: list[tuple[str, str, list[str]]] = []
    scanned = 0
    hierarchy_updated = 0
    doc_query_updated = 0

    for _version_id, rows in by_doc.items():
        rows.sort(key=lambda r: (r.anchor.page or 0, r.anchor.locator, r.id))
        title = rows[0].title
        h_map = extract_hierarchy_map(title, [r.anchor for r in rows])
        for row in rows:
            if limit and scanned >= limit:
                break
            scanned += 1
            new_h = h_map.get(row.anchor.locator, '')
            new_q = list(row.anchor.doc_queries)
            if with_doc_queries and not new_q and not dry_run:
                enriched_anchor = row.anchor.model_copy(update={'hierarchy': new_h or row.anchor.hierarchy})
                new_q = generate_doc_queries(models, title, enriched_anchor, local_llm=local_llm)
                if new_q:
                    doc_query_updated += 1
            if new_h != row.anchor.hierarchy or new_q != row.anchor.doc_queries:
                if new_h != row.anchor.hierarchy:
                    hierarchy_updated += 1
                updates.append((row.id, new_h, new_q))
                if not dry_run and len(updates) >= 100:
                    store.upsert_anchor_metadata(updates)
                    updates.clear()
        if limit and scanned >= limit:
            break

    if not dry_run and updates:
        store.upsert_anchor_metadata(updates)

    return {
        'revision': revision,
        'documents_matched': len(by_doc),
        'anchors_scanned': scanned,
        'hierarchy_updates': hierarchy_updated,
        'doc_query_updates': doc_query_updated,
        'dry_run': dry_run,
    }


def reindex_vectors_in_store(
    store,
    models,
    encoder: Encoder = 'local',
    *,
    batch_size: int = 32,
    limit: int = 0,
    force: bool = False,
) -> dict:
    """Incrementally embed public statute/case passages (including hierarchy + doc_queries) into source_vector."""
    revision = store.snapshot()
    enc_key = models.encoder_key(encoder)
    pending = store.list_missing_vector_anchors(revision, enc_key, kinds=('statute', 'case'), force=force)
    if limit and limit > 0:
        pending = pending[:limit]

    written = 0
    failed = 0
    step = max(1, min(64, batch_size))
    for offset in range(0, len(pending), step):
        batch = pending[offset:offset + step]
        passages = [format_embedding_passage(row.title, row.anchor) for row in batch]
        try:
            vectors = models.embed(passages, encoder)
            store.upsert_vectors(enc_key, revision, [(row.id, vec) for row, vec in zip(batch, vectors, strict=True)])
            written += len(batch)
        except ModelUnavailable as error:
            failed += len(batch)
            logger.warning('向量重建批次失败（offset=%d count=%d）：%s', offset, len(batch), error)

    return {
        'revision': revision,
        'encoder': enc_key,
        'pending_anchors': len(pending),
        'vectors_written': written,
        'batches_failed': failed,
    }
