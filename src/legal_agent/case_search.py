import logging

from .domain import Evidence
from .retrieval import document_tokens, tokenize
from .store import digest

logger = logging.getLogger(__name__)

# High-frequency generic legal words that cause cross-domain false positives when counted as topic overlap.
_CASE_GENERIC_TERMS = frozenset({
    '合同', '解除', '纠纷', '案件', '责任', '赔偿', '损失', '违约', '规定', '法律',
    '法院', '人民法院', '最高人民法院', '当事人', '权利', '义务', '承担', '主张',
    '情形', '行为', '可以', '应当', '问题', '如何', '是否', '哪些', '什么', '没有',
    '需要', '要求', '公司', '单位', '个人', '他人', '中国', '中华人民共和国民法典',
    '民法典', '刑法', '条款', '标准', '条件', '影响', '适用', '依法', '相关',
    '主要', '内容', '情况', '处理', '支付', '提供', '证明', '认定', '关于', '审理',
    '若干', '解释', '指导', '案例', '裁判', '要点', '理由', '结果', '基本', '案情',
    '构成', '合法', '有效', '无效', '请求', '支持', '协议', '约定', '履行', '方式',
})


def format_case_summary(item: Evidence, *, max_chars: int = 500) -> dict:
    """Format a verified public case Evidence item for tool responses or advisory grounding."""
    return {
        'id': item.id,
        'document_id': item.document_id,
        'title': item.title,
        'locator': item.anchor.locator,
        'region': item.region,
        'official_url': item.official_url,
        'references': list(item.anchor.references),
        'excerpt': item.anchor.text[:max_chars],
    }


class CaseSearchService:
    """Hybrid lexical + statute-reference + vector semantic search over verified public cases."""

    def __init__(self, store, models=None):
        self.store = store
        self.models = models

    def _vector_similarities(self, rev: int, query: str, anchor_ids: list[str], limit: int) -> dict[str, float]:
        if self.models is None or not anchor_ids or not hasattr(self.store, 'vector_search_scored'):
            return {}
        embed_fn = getattr(self.models, 'embed_queries', None) or getattr(self.models, 'embed', None)
        if not callable(embed_fn):
            return {}
        provider = getattr(getattr(self.models, 'settings', None), 'primary_embed_provider', 'local')
        try:
            vec = embed_fn([query], provider)[0]
            enc_key = self.models.encoder_key(provider)
            hits = self.store.vector_search_scored(rev, enc_key, vec, anchor_ids, max(limit * 8, 24))
            return {aid: float(sim) for aid, sim in hits}
        except Exception as error:
            logger.info('类案向量检索降级回词法检索：%s', error)
            return {}

    def search(
        self,
        query: str,
        *,
        revision: int | None = None,
        principal: str = '',
        statute_refs: list[str] | None = None,
        limit: int = 3,
        min_similarity: float = 0.62,
    ) -> list[Evidence]:
        if not self.store or limit <= 0 or not query.strip():
            return []
        rev = revision if revision is not None else self.store.snapshot()
        rows = self.store.list_evidence(rev, principal, [], kinds=['case'])
        verified = [
            row for row in rows
            if row.kind == 'case' and not row.private and row.official_url
            and digest(row.anchor.text) == row.text_hash
        ]
        if not verified:
            return []

        q_terms = {term for term in tokenize(query) if len(term) > 1 or term.isalnum()}
        specific_q_terms = {term for term in q_terms if term not in _CASE_GENERIC_TERMS} or q_terms

        ref_terms = set()
        for ref in statute_refs or []:
            ref_terms.update(
                term for term in tokenize(ref)
                if len(term) > 1 and term not in _CASE_GENERIC_TERMS
            )

        vec_sims = self._vector_similarities(rev, query, [row.id for row in verified], limit)
        if not q_terms and not ref_terms and not vec_sims:
            return []

        lex_scores: dict[str, float] = {}
        overlaps: dict[str, tuple[int, int, int, int]] = {}
        for row in verified:
            body_text = ' '.join([row.title, row.anchor.locator, *row.anchor.references, row.anchor.text])
            doc_terms = set(document_tokens(body_text))
            title_terms = set(document_tokens(row.title + ' ' + row.anchor.locator))
            q_overlap = len(q_terms & doc_terms)
            spec_q_overlap = len(specific_q_terms & doc_terms)
            spec_title_overlap = len(specific_q_terms & title_terms)
            ref_overlap = len(ref_terms & doc_terms) if ref_terms else 0
            lex_raw = q_overlap + 1.5 * spec_q_overlap + 2.0 * spec_title_overlap + 2.0 * ref_overlap
            if q_overlap > 0 or ref_overlap >= 2:
                lex_scores[row.id] = lex_raw
                overlaps[row.id] = (q_overlap, spec_q_overlap, spec_title_overlap, ref_overlap)

        max_lex = max(lex_scores.values(), default=0.0) or 1.0
        scored: list[tuple[float, Evidence]] = []
        for row in verified:
            lex_raw = lex_scores.get(row.id, 0.0)
            q_ov, spec_q_ov, spec_title_ov, ref_ov = overlaps.get(row.id, (0, 0, 0, 0))
            sim = vec_sims.get(row.id, 0.0)
            if vec_sims:
                # Strict domain relevance gate: drop weak cross-domain cases instead of padding top-k.
                strong_vec = sim >= 0.72
                domain_vec = sim >= min_similarity and (spec_q_ov >= 1 or spec_title_ov >= 1 or ref_ov >= 1)
                supported_vec = sim >= 0.50 and (spec_title_ov >= 1 or ref_ov >= 2)
                if not (strong_vec or domain_vec or supported_vec):
                    continue
                keypoint_bonus = 0.14 if '裁判要点' in row.anchor.locator else 0.0
                score = 0.65 * sim + 0.45 * (lex_raw / max_lex) + keypoint_bonus
            else:
                if not (q_ov >= 2 or ref_ov >= 2):
                    continue
                keypoint_bonus = 0.5 if '裁判要点' in row.anchor.locator else 0.0
                score = lex_raw + keypoint_bonus
            scored.append((score, row))

        scored.sort(key=lambda pair: (-pair[0], pair[1].id))
        picked: list[Evidence] = []
        seen_docs: set[str] = set()
        for _score, row in scored:
            if row.document_id in seen_docs:
                continue
            seen_docs.add(row.document_id)
            picked.append(row)
            if len(picked) >= limit:
                break
        return picked
