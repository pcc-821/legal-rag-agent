import json
from datetime import date

import httpx
import pytest

from legal_agent.config import Settings
from legal_agent.domain import Anchor, Evidence, Judgment, Task, TriagePlan
from legal_agent.models import InvalidModelOutput, Models, _strip_extra_fields
from legal_agent.retrieval import Retrieval
from legal_agent.statute_links import linked_interpretation_doc_ids
from legal_agent.store import digest


def _statute(eid: str, doc_id: str, title: str, locator: str, text: str, *, hierarchy: str = '') -> Evidence:
    return Evidence(
        id=eid, version_id=f'v-{doc_id}', document_id=doc_id, version='现行有效', title=title,
        kind='statute', jurisdiction='CN_MAINLAND', region='全国', authority='官方发布',
        official_url='https://flk.npc.gov.cn/', verified_on=date(2026, 12, 5), cloud_allowed=True,
        anchor=Anchor(locator=locator, text=text, effective_from=date(2021, 1, 1), hierarchy=hierarchy),
        text_hash=digest(text),
    )


def test_strip_extra_fields_preserves_strict_types_and_removes_llm_extras():
    raw_judgment = json.dumps({
        'decision': 'pass',
        'reasoning': '这是模型多输出的额外字段',
        'issues': [{
            'issue_id': 'I1',
            'status': 'supported',
            'evidence_ids': ['E1'],
            'reason': '证据充分',
            'notes': '内部备注',
            'answer_points': [{
                'point': '解除条件',
                'evidence_id': 'E1',
                'excerpt': '劳动者不能胜任工作，经过培训或者调整工作岗位。',
                'confidence': 0.98,
            }],
        }],
    }, ensure_ascii=False)
    parsed = Models._parse('judge', raw_judgment, Judgment)
    assert parsed.decision == 'pass'
    assert parsed.issues[0].answer_points[0].point == '解除条件'

    # Nested dict stripping still leaves validation strict on missing required fields.
    stripped = _strip_extra_fields({'action': 'plan', 'goal': 'x', 'jurisdiction': 'CN_MAINLAND',
                                    'facts': [{'key': 'k', 'value': 'v', 'extra_k': 1}], 'extra_top': 2}, TriagePlan)
    assert 'extra_top' not in stripped and 'extra_k' not in stripped['facts'][0]

    with pytest.raises(InvalidModelOutput):
        Models._parse('judge', json.dumps({'decision': 'invalid_enum', 'issues': []}), Judgment)


def test_statute_links_maps_main_laws_to_spc_interpretations():
    corpus = {
        'civil': '中华人民共和国民法典',
        'loan_interp': '最高人民法院关于审理民间借贷案件适用法律问题的规定',
        'marriage_interp': '最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（一）',
        'labor_law': '中华人民共和国劳动合同法',
        'labor_interp': '最高人民法院关于审理劳动争议案件适用法律问题的解释（一）',
        'unrelated': '中华人民共和国环境保护法',
    }
    loan_links = linked_interpretation_doc_ids(['中华人民共和国民法典'], corpus, query='民间借贷逾期利率超过LPR', max_extra=2)
    assert loan_links[0] == 'loan_interp'
    assert 'unrelated' not in loan_links

    labor_links = linked_interpretation_doc_ids(['中华人民共和国劳动合同法'], corpus, query='违法解除劳动合同赔偿金')
    assert labor_links == ['labor_interp']


def test_supplement_statutes_links_interpretations_and_does_not_skip_truncated_ranking(monkeypatch):
    top = [_statute(f'm-{i}', 'civil', '中华人民共和国民法典', f'第{i}条', '民间借贷应当遵守法律规定。') for i in range(1, 14)]
    interp = _statute('i-28', 'loan_interp', '最高人民法院关于审理民间借贷案件适用法律问题的规定', '第二十八条',
                      '未约定逾期利率的，可以参照一年期贷款市场报价利率计算逾期利息。')
    next_art = _statute('m-2', 'civil', '中华人民共和国民法典', '第二条', '依照前条规定及后条规定处理。')
    rows = [next_art, *top[1:], interp]
    evidence = {item.id: item for item in rows}

    class FakeStore:
        def vector_search(self, _rev, _enc, _vec, allowed, _limit):
            # Both m-13 (which was truncated at ranking[12:]) and i-28 (linked interpretation) must be in allowed!
            assert 'm-13' in allowed
            assert 'i-28' in allowed
            return ['i-28', 'm-13']

    class FakeModels:
        settings = Settings(_env_file=None)

    retrieval = Retrieval(FakeStore(), FakeModels(), None)
    task = Task(issue_id='I1', issue='民间借贷逾期利息', semantic='民间借贷逾期利率LPR', keywords='借贷 逾期利率', kinds=['statute'])
    ranking = [f'm-{i}' for i in range(1, 14)]
    supp = retrieval.supplement_statutes(1, task, ('local:qwen3', [0.1], True), ranking, [], evidence)
    assert 'i-28' in supp


def test_models_rerank_and_cross_encoder_statute_reranking():
    calls = []

    def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        # Rank index 2 highest, then index 1, then index 0, then index 3
        return httpx.Response(200, json={'results': [
            {'index': 2, 'relevance_score': 0.95},
            {'index': 1, 'relevance_score': 0.45},
            {'index': 0, 'relevance_score': 0.30},
            {'index': 3, 'relevance_score': 0.10},
        ]})

    cfg = Settings(_env_file=None, siliconflow_api_key='sf-test', enable_statute_reranker=True, reranker_top_k=10)
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        models = Models(cfg, client, client)
        retrieval = Retrieval(store=None, models=models, graph=None)
        items = [
            _statute('S0', 'law', '民法典', '第一条', '一般原则。'),
            _statute('S1', 'law', '民法典', '第二条', '民事主体。'),
            _statute('S2', 'law', '民法典', '第一千零一十四条', '不得干涉、盗用、假冒他人姓名权。', hierarchy='人格权编'),
            _statute('S3', 'law', '民法典', '第三条', '其他。'),
        ]
        ev = {it.id: it for it in items}
        task = Task(issue_id='I1', issue='冒名顶替侵犯姓名权', semantic='盗用假冒他人姓名权责任', keywords='姓名权', kinds=['statute'])
        reranked = retrieval.rerank_statutes_cross_encoder(['S0', 'S1', 'S2', 'S3'], ev, task)
        assert reranked[0] == 'S2'
        # Repeated call hits LRU rerank cache
        retrieval.rerank_statutes_cross_encoder(['S0', 'S1', 'S2', 'S3'], ev, task)
        assert len(calls) == 1
