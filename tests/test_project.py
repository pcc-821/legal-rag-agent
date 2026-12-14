import json
import time
from contextlib import contextmanager, nullcontext
from datetime import date
from pathlib import Path
import re
from uuid import UUID

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from neo4j.exceptions import ServiceUnavailable

from legal_agent import api, bankruptcy, labor_dismissal, statute_coverage
from legal_agent.bm25_cache import load_index
from legal_agent.config import Settings
from legal_agent.contract_graph import ContractGraph, GraphShape
from legal_agent.domain import Anchor, Audit, Document, Evidence, Intent, Judgment, Task
from legal_agent.consultation_topics import grounded_guidance, guided_plan, late_payment_calculation, limitation_plan
from legal_agent.evaluation import Scenario, combine_performance, score_coverage
from legal_agent.models import ModelUnavailable, Models
from legal_agent.query_expansion import statute_queries
from legal_agent.retrieval import Retrieval, effective, evidence_for_judge, merge_round, pin_statutes, rrf, rules_route, tokenize
from legal_agent.skill_guidance import CONSULTATION_TOPICS, advisory_blueprint, consultation_guidance, consultation_skills, guidance
from legal_agent.store import digest
from legal_agent.workflow import DISCLAIMER, Consultation, ConsultationRun, exact_statute_request, sanitize_advisory_report


def statute(key, text, locator='第一条'):
    return Evidence(
        id=key, version_id='v1', document_id='test', version='测试版', title='测试规范',
        kind='statute', jurisdiction='CN_MAINLAND', region='全国', authority='测试',
        official_url='https://www.npc.gov.cn/', verified_on=date(2026, 12, 5),
        cloud_allowed=False, anchor=Anchor(locator=locator, text=text, effective_from=date(2020, 1, 1)),
        text_hash=digest(text),
    )


TASK = {'issue_id': 'I1', 'issue': '履行期限', 'semantic': '期限', 'keywords': '付款', 'kinds': ['statute']}
PATCH = {**TASK, 'semantic': '补充法律规范', 'keywords': '履行期限'}
INTENT = {'action': 'plan', 'goal': '履行期限', 'jurisdiction': 'CN_MAINLAND'}


class TestStore:
    __test__ = False

    def __init__(self):
        self.rows = [statute('E1', '第一项资料涉及付款。'), statute('E2', '第二项资料涉及履行期限。', '第二条')]
        self.threads = {}

    def list_evidence(self, _revision, _principal, _contracts, *, anchor_ids=None, kinds=None, law_refs=None, private=None):
        return [row for row in self.rows if (anchor_ids is None or row.id in anchor_ids)
                and (kinds is None or row.kind in kinds)
                and (law_refs is None or (row.title, row.anchor.locator) in law_refs)
                and (private is None or (row.private or row.kind == 'contract') is private)]

    def snapshot(self):
        return 1

    def register_thread(self, key, principal):
        self.threads[key] = principal

    def owns_thread(self, key, principal):
        return self.threads.get(key) == principal


class ScriptedModels:
    def __init__(self, **results):
        self.settings = Settings(_env_file=None, source_freshness_days=3650)
        self.results = {key: iter(values) for key, values in results.items()}
        self.calls = []

    def complete(self, node, _prompt, payload, schema):
        self.calls.append((node, payload))
        try:
            value = next(self.results[node])
        except (KeyError, StopIteration):
            raise ModelUnavailable(node) from None
        if node == 'audit' and 'coverage_issues' in payload and 'coverage' not in value:
            # Existing fixtures model a successful point check unless they explicitly script omissions.
            claims = [item['claim'] for item in payload['claims']]
            value = {**value, 'coverage': [
                {'issue_id': issue, 'points': [{'point': c['text'][:150], 'evidence_id': c['evidence_ids'][0],
                                                'claim_ids': [c['id']]}
                                               for c in claims if c['issue_id'] == issue]}
                for issue in payload['coverage_issues']
            ]}
        return schema.model_validate(value)

    def embed(self, texts, encoder):
        raise ModelUnavailable('离线测试')


def setup_graph(**results):
    store = TestStore()
    models = ScriptedModels(**results)
    graph = Consultation(models, Retrieval(store, models, None)).build(InMemorySaver())
    config = {'configurable': {'thread_id': 'test-thread'}, 'recursion_limit': 48}
    start = {'question': '付款义务', 'as_of': '2026-12-05', 'replies': [],
             'scope': {'snapshot': 1, 'principal': 'u', 'contracts': [], 'allow_cloud_embedding': False},
             'clarification_count': 0, 'round_no': 0}
    return graph, models, store, config, start


def verdict(key='E1'):
    return {'decision': 'pass', 'issues': [{'issue_id': 'I1', 'status': 'supported',
            'evidence_ids': [key], 'reason': '证据充足'}]}


def claim(key='E1'):
    return {'claims': [{'id': 'C1', 'issue_id': 'I1', 'kind': 'rule', 'text': '有付款约定。',
                       'evidence_ids': [key]}]}


def test_consultation_skills_prioritize_the_current_focus_and_limit_prompt_size():
    skills = consultation_skills('我的劳动合同解除，能否起诉要求赔偿？同时有借款。', '遗嘱继承的范围')
    assert skills[:2] == ('legal-consultation', 'family-inheritance')
    assert len(skills) == 4
    assert consultation_skills('请解释一下这是什么意思') == ('legal-consultation',)
    assert consultation_skills('如何判断？', issues=('不动产登记变更',)) == (
        'legal-consultation', 'property-neighborhood',
    )
    for topic in CONSULTATION_TOPICS:
        body = guidance(topic)
        assert '## 检索规划' in body and '## 答复撰写' in body


def test_consultation_skills_reach_planner_and_draft_without_skipping_audit(monkeypatch):
    task = {**TASK, 'issue': '确定遗产范围', 'semantic': '遗产范围', 'keywords': '遗产'}
    draft = claim()
    draft['claims'][0]['text'] = '遗产是自然人死亡时遗留的个人合法财产。'
    graph, models, store, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [task]}], judge=[verdict()], answer=[draft],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    store.rows = [statute('E1', draft['claims'][0]['text'])]
    prompts = {}
    complete = models.complete

    def capture(node, prompt, payload, schema):
        prompts[node] = prompt
        return complete(node, prompt, payload, schema)

    monkeypatch.setattr(models, 'complete', capture)
    question = '祖父去世后，遗嘱继承的遗产范围怎么确定？'
    state = graph.invoke({**start, 'question': question}, config)
    assert prompts['plan'].endswith(consultation_guidance('plan', question))
    assert '# 婚姻家庭与继承' in prompts['answer']
    assert '谁可主张' in prompts['answer']
    assert '# 婚姻家庭与继承' not in prompts['audit']
    assert state['result']['claims'][0]['evidence_ids'] == ['E1']
    assert state['result']['mode'] == 'answer'


INTEREST_ARTICLE = (
    '第二十八条　借贷双方对逾期利率有约定的，从其约定，但是以不超过合同成立时一年期贷款市场报价利率四倍为限。\n'
    '未约定逾期利率或者约定不明的，人民法院可以区分不同情况处理：\n'
    '（一）既未约定借期内利率，也未约定逾期利率，出借人主张借款人自逾期还款之日起参照当时一年期贷款市场报价利率'
    '标准计算的利息承担逾期还款违约责任的，人民法院应予支持；\n'
    '（二）约定了借期内利率但是未约定逾期利率，出借人主张借款人自逾期还款之日起按照借期内利率支付资金占用期间'
    '利息的，人民法院应予支持。'
)


@pytest.mark.parametrize(('question', 'ref', 'article', 'required'), [
    ('什么是职务表演？其权利归谁？', statute_coverage.PERFORMANCE,
     '第四十条　演员为完成本演出单位的演出任务进行的表演为职务表演，演员享有表明身份和保护表演形象不受歪曲的权利，'
     '其他权利归属由当事人约定。当事人没有约定或者约定不明确的，职务表演的权利由演出单位享有。\n'
     '职务表演的权利由演员享有的，演出单位可以在其业务范围内免费使用该表演。',
     ['表明身份和保护表演形象不受歪曲', '其他权利归属由当事人约定', '业务范围内免费使用']),
    ('民间借贷中，逾期利息能否主张？如何计算逾期利息？', statute_coverage.OVERDUE_INTEREST,
     INTEREST_ARTICLE, ['既未约定借期内利率，也未约定逾期利率', '合同成立时一年期贷款市场报价利率四倍',
                        '约定了借期内利率但是未约定逾期利率']),
])
def test_statute_coverage_keeps_all_article_branches_in_review_and_final_answer(question, ref, article, required):
    graph, models, store, config, start = setup_graph(
        query=[{**INTENT, 'action': 'clarify', 'questions': ['有约定吗？']}],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    title, locator = ref
    store.rows = [statute('E1', article, locator).model_copy(update={'title': title})]
    state = graph.invoke({**start, 'question': question}, config)
    assert state['statute_coverage']
    assert state['result']['mode'] == 'answer'
    published, = state['result']['claims']
    assert published['evidence_ids'] == ['E1']
    assert all(phrase in published['text'] for phrase in required)
    assert [node for node, _ in models.calls] == ['query', 'audit']


def test_statute_coverage_repairs_or_withholds_incomplete_interest_branch():
    title, locator = statute_coverage.OVERDUE_INTEREST
    incomplete = INTEREST_ARTICLE.replace('既未约定借期内利率，也未约定逾期利率', '未约定逾期利率')
    draft = claim()
    draft['claims'][0]['text'] = f'民间借贷中的逾期利息规则。{incomplete}'
    graph, models, store, config, start = setup_graph(query=[INTENT], answer=[draft, draft])
    store.rows = [statute('E1', incomplete, locator).model_copy(update={'title': title})]
    state = graph.invoke({**start, 'question': '逾期利息可以主张吗？逾期利息怎么计算？'}, config)
    assert [(node, payload.get('missing_conditions')) for node, payload in models.calls] == [
        ('query', None), ('answer', {}),
        ('answer', {'I1': ['两种利率均未约定时，从逾期日起参照当时一年期贷款市场报价利率']}),
    ]
    assert state['result']['mode'] == 'source_only'
    assert '答复尚未通过法条要点检查' in state['result']['notices'][0]
    assert not statute_coverage.plan('公司欠我工资，逾期利息可以主张吗？逾期利息怎么计算？')


@pytest.mark.parametrize(('conflict', 'notice', 'sources'), [
    (True, '唯一适用条文版本', 2),
    (False, '证据不足', 0),
])
def test_statute_coverage_withholds_answer_without_an_unambiguous_source(conflict, notice, sources):
    title, locator = statute_coverage.OVERDUE_INTEREST
    graph, models, store, config, start = setup_graph(query=[INTENT])
    store.rows = [statute(key, text, locator).model_copy(update={'title': title}) for key, text in (
        ('E1', INTEREST_ARTICLE), ('E2', INTEREST_ARTICLE.replace('利率四倍', '利率三倍')),
    )] if conflict else []
    state = graph.invoke({**start, 'question': '民间借贷逾期利息怎么算？'}, config)
    assert state['result']['mode'] == 'source_only'
    assert len(state['result']['sources']) == sources
    assert notice in state['result']['notices'][0]
    assert [node for node, _ in models.calls] == ['query']


@pytest.mark.parametrize(('with_case', 'conflict', 'missing_optional', 'asks_about_union'), [
    (True, False, False, False), (False, False, True, False),
    (True, True, False, False), (True, False, True, True),
])
def test_performance_dismissal_groups_supported_guidance_and_preserves_core_answer(
        with_case, conflict, missing_optional, asks_about_union):
    graph, models, store, config, start = setup_graph(
        query=[{**INTENT, 'action': 'clarify', 'questions': ['公司是否安排过培训？']}],
    )
    refs = list(dict.fromkeys(ref for task in labor_dismissal.plan() for ref in task.law_refs))
    if missing_optional:
        refs = [ref for ref in refs if ref not in {(labor_dismissal.LABOR, '第三十条'), (labor_dismissal.LABOR, '第四十三条')}]
    store.rows = [statute(f'law{i}', f'{title}{article}测试原文', article).model_copy(update={'title': title})
                  for i, (title, article) in enumerate(refs)]
    if with_case:
        row = statute('guidance', '指导案例对以末位考核解除和调岗原因作出判断。')
        store.rows.append(row.model_copy(update={'kind': 'case', 'title': '指导案例18号',
                                                 'document_id': labor_dismissal.CASE_DOCUMENT,
                                                 'official_url': labor_dismissal.CASE_URL}))
    if conflict:
        row = statute('conflicting-law', '同时有效却内容不一致的测试版本。', '第四十条')
        store.rows.append(row.model_copy(update={'title': labor_dismissal.LABOR}))

    complete = models.complete

    def audit(node, prompt, payload, schema):
        if node == 'audit':
            return schema.model_validate({'items': [
                {'claim_id': row['claim']['id'], 'status': 'supported'} for row in payload['claims']
            ]})
        return complete(node, prompt, payload, schema)

    models.complete = audit
    question = 'HR说我KPI没达标，让我走人，没告知考核标准。是否合法，可以主张哪些权益，应该怎么做？'
    if asks_about_union:
        question += '没有通知工会有影响吗？'
    result = graph.invoke({**start, 'question': question}, config)['result']
    assert result['mode'] == ('partial' if conflict or asks_about_union else 'answer')
    assert bool(result['gaps']) == (conflict or asks_about_union)
    by_issue = {row['issue_id']: row for row in result['claims']}
    assert ('I1' in by_issue) is not conflict
    assert '二倍' in by_issue['I2']['text'] and '继续履行' in by_issue['I2']['text']
    assert ('未结工资' in by_issue['I2']['text']) is not missing_optional
    if not conflict:
        assert ('通知工会' in by_issue['I1']['text']) is not missing_optional
    if asks_about_union:
        assert any('第四十三条' in gap for gap in result['gaps'])
    assert '一年内申请' in by_issue['I4']['text'] and '十五日内' in by_issue['I5']['text']
    assert ('I6' in by_issue) is with_case
    sections = {section['title']: section['issue_ids'] for section in result['sections']}
    assert ('类案参考' in sections) is with_case
    assert sections['现在怎么做'] == ['I4', 'I5']
    assert {row['id'] for row in result['sources']} == {
        key for claim_row in result['claims'] for key in claim_row['evidence_ids']
    }


def test_checkpoint_interrupt_and_resume():
    graph, _, _, config, start = setup_graph(
        query=[{**INTENT, 'action': 'clarify', 'questions': ['哪天发生？']}, INTENT],
        plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    graph.invoke(start, config)
    pending = graph.get_state(config).interrupts[0]
    assert pending.value['questions'] == ['哪天发生？']
    output = graph.invoke(Command(resume={pending.id: '2026年12月1日'}), config)
    assert output['replies'] == ['2026年12月1日']
    assert output['result']['mode'] == 'answer'
    assert output['result']['disclaimer'] == DISCLAIMER


def test_exact_statute_excerpt_selects_current_version_preserves_full_text_and_skips_models():
    graph, models, store, config, start = setup_graph()
    current = statute('current', '第一百八十八条\n' + '条例完整原文。' * 200, '第一百八十八条')
    current.title = '中华人民共和国民法典'
    old = current.model_copy(update={'id': 'old', 'anchor': current.anchor.model_copy(
        update={'effective_until': date(2021, 1, 1), 'text': '旧版文书'})})
    store.rows = [old, current]
    result = graph.invoke({**start, 'question': '请展示《民法典》第188条原文。'}, config)['result']
    assert result['mode'] == 'answer'
    assert result['claims'][0]['text'] == current.anchor.text
    assert [source['id'] for source in result['sources']] == ['current']
    assert models.calls == []


def test_exact_statute_explanation_keeps_independent_audit():
    graph, models, store, config, start = setup_graph(answer=[claim()], audit=[
        {'items': [{'claim_id': 'C1', 'status': 'supported'}]},
    ])
    result = graph.invoke({**start, 'question': '《测试规范》第一条是什么意思？'}, config)['result']
    assert result['mode'] == 'answer'
    assert [role for role, _ in models.calls] == ['answer', 'audit']
    for question in ('《民法典》第188条原文？我的合同适用吗？', '历史版本《民法典》第188条原文',
                     '《民法典》第188条和第195条原文', '美国加州的《民法典》第188条原文'):
        assert exact_statute_request(question) is None


@pytest.mark.parametrize('exact', [False, True])
def test_consultation_can_cite_statute_with_old_verification(exact, monkeypatch):
    monkeypatch.delenv('SOURCE_FRESHNESS_DAYS', raising=False)
    graph, models, store, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    models.settings.source_freshness_days = Settings(_env_file=None).source_freshness_days
    source = store.rows[0].model_copy(update={'verified_on': date(2015, 1, 1)})
    store.rows = [source]
    question = '《测试规范》第一条是什么意思？' if exact else start['question']

    state = graph.invoke({**start, 'question': question}, config)

    assert state['result']['mode'] == 'answer'
    assert state['result']['claims'][0]['evidence_ids'] == [source.id]
    assert not state['result'].get('notices')
    assert [role for role, _ in models.calls][-2:] == ['answer', 'audit']
    assert 'source_recently_verified' not in state['judge_evidence']['I1'][0]


@pytest.mark.parametrize('reason', ['conflict', 'stale'])
def test_exact_statute_discloses_ambiguous_or_stale_sources(reason):
    graph, models, store, config, start = setup_graph()
    if reason == 'conflict':
        store.rows.append(statute('other', '同一个法名条号的不同现行文本。'))
    else:
        store.rows[0].verified_on = date(2015, 1, 1)
    result = graph.invoke({**start, 'question': '《测试规范》第一条是什么意思？'}, config)['result']
    assert result['mode'] == 'source_only' and result['notices']
    assert not models.calls


def test_performance_discerns_bm25_build_cache_hit_and_exact_paths():
    cold = {'stages': {'retrieval.bm25_build': {'calls': 1, 'elapsed_ms': 20}}, 'events': {}}
    warm = {'stages': {'retrieval.bm25': {'calls': 1, 'elapsed_ms': 2}}, 'events': {}}
    assert combine_performance([cold, warm])['index_state'] == 'cold'
    assert combine_performance([warm])['index_state'] == 'warm'
    assert combine_performance([{'stages': {}, 'events': {}}])['index_state'] == 'skipped'


def test_public_candidate_cache_never_reuses_private_scope(monkeypatch):
    store = TestStore()
    calls = []
    public = store.rows[0]
    clause = public.model_copy(update={'id': 'owned', 'document_id': 'contract', 'kind': 'contract', 'private': True})
    authorized = True

    def list_evidence(revision, principal, contracts, *, kinds, private):
        calls.append((revision, private))
        if not private:
            return [public]
        return [clause] if authorized and principal == 'alice' and 'contract' in contracts else []

    monkeypatch.setattr(store, 'list_evidence', list_evidence)
    retrieval = Retrieval(store, ScriptedModels(), None)
    scope = {'snapshot': 1, 'principal': 'alice', 'contracts': ['contract']}
    assert {row.id for row in retrieval.candidates(scope)} == {'E1', 'owned'}
    assert [row.id for row in retrieval.candidates({**scope, 'principal': 'bob'})] == ['E1']
    authorized = False
    assert [row.id for row in retrieval.candidates(scope)] == ['E1']
    retrieval.candidates({**scope, 'snapshot': 2})
    assert [call for call in calls if not call[1]] == [(1, False), (2, False)]


def test_offline_bm25_matches_scores_in_a_new_retrieval_and_ignores_corrupt_files(tmp_path, monkeypatch):
    store = TestStore()
    model = ScriptedModels()
    model.settings.bm25_index_dir = tmp_path
    private = statute('private', '甲方付款。').model_copy(update={'kind': 'contract', 'private': True})
    store.rows.append(private)
    retrieval = Retrieval(store, model, None)
    task = Task.model_validate(TASK)
    public = store.rows[:2]
    expected = retrieval._bm25(task, public)
    memory_index = retrieval._keyword_indexes[tuple(row.id for row in public)]
    report = retrieval.build_public_indexes(1)
    assert [row['anchors'] for row in report] == [2]
    path = Path(report[0]['path'])
    restored = load_index(path, 2)
    assert np.array_equal(restored.get_scores(tokenize(task.keywords)), memory_index.get_scores(tokenize(task.keywords)))

    runtime = Retrieval(store, model, None)
    runtime.preload_public_index()
    with monkeypatch.context() as isolated:
        def unexpected_tokenization(_row):
            raise AssertionError('公共 BM25 索引应从磁盘加载')
        isolated.setattr('legal_agent.retrieval.evidence_tokens', unexpected_tokenization)
        assert runtime._bm25(task, public) == expected
    path.write_bytes(b'not gzip')
    assert Retrieval(store, model, None)._bm25(task, public) == expected
    assert Retrieval(store, model, None)._bm25(task, [private]) == ['private']
    assert len(list(tmp_path.iterdir())) == 1


def test_guided_mixed_issue_requires_both_sources_and_pins_fresh_law():
    question = '这份租赁合同漏水，房东不修，怎么维权？'
    public, mixed = guided_plan(question, False), guided_plan(question, True)
    assert public[0].required_kinds == ['statute']
    assert mixed[0].required_kinds == ['statute', 'contract']
    fresh = statute('fresh', '出租人应当履行租赁物的维修义务。', '第七百一十二条').model_copy(update={'title': '中华人民共和国民法典'})
    stale = fresh.model_copy(update={'id': 'old', 'verified_on': date(2026, 9, 1)})
    contract = statute('clause', '自然老化出租人应维修。').model_copy(update={'kind': 'contract', 'cloud_allowed': True})
    retained = {'I1': ['clause', 'old']}
    pin_statutes([stale, fresh, contract], [mixed[0]], retained, None, date(2026, 12, 6), 30)
    assert retained['I1'] == ['fresh', 'clause', 'old']
    state = {'issues': {'I1': mixed[0].model_dump()}, 'judgment': verdict('fresh'), 'judge_evidence': {'I1': [
        {'id': 'fresh', 'kind': 'statute', 'eligible': True}, {'id': 'clause', 'kind': 'contract', 'eligible': True},
    ]}}
    assert Consultation.approved(state) == {}
    state['judgment']['issues'][0]['evidence_ids'].append('clause')
    assert Consultation.approved(state) == {'I1': ['fresh', 'clause']}


def test_mixed_retrieval_keeps_selected_clause_among_many_statutes():
    task = guided_plan('这份租赁合同漏水，房东不修，怎么维权？', True)[0]
    laws = [statute(f'law-{i}', '出租人维修义务、合同约定和承租人过错。') for i in range(30)]
    clause = statute('lease', '自然老化造成漏水的，由出租人负责维修。').model_copy(
        update={'kind': 'contract', 'private': True, 'cloud_allowed': True})
    private_clause = clause.model_copy(update={'id': 'private', 'cloud_allowed': False})
    documents = [*laws, clause, private_clause]
    retrieval = Retrieval(TestStore(), ScriptedModels(), None)
    batch = retrieval.search('bm25', [task], {'snapshot': 1}, documents)
    assert 'lease' in batch['hits']['I1']
    assert 'private' not in batch['hits']['I1']
    vector_hits = {'hits': {'I1': [row.id for row in laws[:24]]}}
    retained = merge_round({'bm25': batch, 'vector': vector_hits}, [task], documents, {})
    assert retained['I1'][0] == 'lease'


def test_article_reranking_promotes_relevant_clause_before_truncation():
    other = [statute(f'clause-{i:02}', '当事人应当遵守有关合同管理规定。') for i in range(12)]
    relevant = statute('specific-clause', '劳动者违反竞业限制约定的，应当支付违约金。')
    task = Task.model_validate({**TASK, 'issue': '竞业限制违约金', 'keywords': '竞业限制 违约金'})
    first_stage = [row.id for row in [*other, relevant]]
    batches = {channel: {'hits': {'I1': first_stage}} for channel in ('bm25', 'vector')}

    assert len(first_stage) == 13 and relevant.id not in first_stage[:12]
    retained = merge_round(batches, [task], [*other, relevant], {})['I1']
    assert len(retained) == 12
    assert relevant.id in retained[:5]


def test_in_law_supplement_reuses_query_and_reaches_evidence_review(monkeypatch):
    initial = [statute(f'initial-{i:02}', '当事人应依规定履行。', f'第{i}条') for i in range(1, 13)]
    target = statute('supplement', '迟延履行后仍应履行债务。', '第十三条')
    same_article = target.model_copy(update={'id': 'supplement-copy'})
    other_law = target.model_copy(update={'id': 'outside', 'document_id': 'other-law'})
    private = statute('private', '仅本地条文。', '第十四条').model_copy(update={'private': True})
    rows = [*initial, target, same_article, other_law, private]
    store = TestStore()
    retrieval = Retrieval(store, ScriptedModels(), None)
    query = ('encoder', [0.125], False)

    def search(revision, encoder, vector, allowed, limit):
        assert (revision, encoder, vector, limit) == (43, 'encoder', [0.125], 12)
        assert allowed == ['supplement', 'supplement-copy']
        return ['supplement', 'supplement-copy']

    monkeypatch.setattr(store, 'vector_search', search, raising=False)
    hits = {'I1': [row.id for row in initial]}
    batches = {'vector': {'hits': hits, 'statute_queries': {'I1': query}}, 'bm25': {'hits': hits}}
    task = Task.model_validate(TASK)
    baseline = merge_round(batches, [task], rows, {})['I1']
    supplement = {}
    merged = merge_round(batches, [task], rows, {}, retrieval=retrieval, revision=43,
                         supplemental_hits=supplement)

    assert merged['I1'] == [*baseline, target.id]
    assert supplement == {'I1': [target.id]}
    day = date(2026, 12, 5)
    reviewed = evidence_for_judge(rows, merged, {'I1': task}, Intent.model_validate(INTENT), day, 0, supplement)
    assert [row['id'] for row in reviewed['I1']] == [*baseline[:12], target.id]


def test_query_expansion_keeps_legal_terms_and_separate_questions():
    question = '房东可以赶走租客吗？租客能要求赔偿吗？'
    task = Task.model_validate({**TASK, 'issue': question, 'semantic': question, 'keywords': question})
    assert statute_queries(task, question) == [
        '出租人可以赶走承租人吗？承租人能要求赔偿吗？', '房东可以赶走租客吗', '租客能要求赔偿吗',
    ]
    planned = task.model_copy(update={'semantic': '出租人解除租赁合同与损失赔偿'})
    assert question in statute_queries(planned, question)
    assert statute_queries(task.model_copy(update={'exact_ref': '指定法条'}), question) == []
    public_interest = task.model_copy(update={'semantic': '什么是公益诉讼？', 'keywords': '什么是公益诉讼？'})
    assert len(statute_queries(public_interest, public_interest.semantic)) == 2


def test_hybrid_query_expansion_preserves_primary_hits_and_adds_statutes(monkeypatch):
    original = '辞退员工要给钱吗？'
    task = Task.model_validate({**TASK, 'issue': original, 'semantic': original, 'keywords': original})
    formal = '解除劳动合同员工要给钱吗？'
    main = statute('primary', '辞退。')
    other = statute('expanded', '解除劳动合同与经济补偿。', '第二条')
    store, models = TestStore(), ScriptedModels()
    retrieval = Retrieval(store, models, None)
    scope = {'snapshot': 1, 'allow_cloud_embedding': True}
    calls = []

    def embed(texts, provider):
        calls.append((provider, texts))
        return [[1.0], [2.0]]

    def vector_search(_revision, _encoder, vector, allowed, _limit):
        assert set(allowed) == {'primary', 'expanded'}
        return ['primary'] if vector == [1.0] else ['expanded']

    monkeypatch.setattr(models, 'embed', embed)
    monkeypatch.setattr(models, 'encoder_key', lambda provider: provider, raising=False)
    monkeypatch.setattr(store, 'vector_search', vector_search, raising=False)
    assert retrieval.search('bm25', [task], scope, [main, other], original_query=original)['expanded_hits']['I1']
    local = retrieval.search('vector', [task], scope, [main, other], original_query=original)
    assert local['hits'] == {'I1': ['primary']}
    assert local['expanded_hits'] == {'I1': [['expanded']]}
    assert calls == [('local', [original, formal])]
    assert set(merge_round({'vector': local}, [task], [main, other], {})['I1']) == {'primary', 'expanded'}

    def fail_local(texts, provider):
        calls.append((provider, texts))
        if provider == 'local':
            raise ModelUnavailable('暂不可用')
        return [[1.0]]

    monkeypatch.setattr(models, 'embed', fail_local)
    cloud = retrieval.search('vector', [task], scope, [main, other], original_query=original)
    assert cloud == {'hits': {'I1': ['primary']}, 'status': 'ok'}
    assert calls[-1] == ('siliconflow', [original])


def test_topic_expansion_adds_recall_after_the_leading_results():
    task = Task.model_validate({**TASK, 'issue': '公益诉讼', 'keywords': '公益诉讼'})
    original = [statute(f'initial-{i:02}', '适用十日规定。') for i in range(12)]
    extra = statute('public-interest', '人民检察院可以提起公益诉讼。')
    corpus = [*original, extra]
    primary = {'I1': [row.id for row in original]}
    before = merge_round({name: {'hits': primary} for name in ('bm25', 'vector')}, [task], corpus, {})['I1']
    batches = {name: {'hits': primary, 'topic_hits': {'I1': [[extra.id]]}} for name in ('bm25', 'vector')}
    after = merge_round(batches, [task], corpus, {})['I1']

    assert after[:5] == before[:5]
    assert extra.id in after[5:]


@pytest.mark.parametrize('partial_draft', ['', 'conditions', 'medium'])
def test_limitation_question_answers_both_rules_from_current_exact_sources(partial_draft):
    question = '超市拖欠货款，我起诉的诉讼时效是几年？中间发微信催款有用吗？'
    tasks = limitation_plan(question)
    assert len(tasks) == 2
    assert not limitation_plan('我这笔货款是否已经超过诉讼时效？')
    assert not limitation_plan('商标侵权的诉讼时效是几年？')
    assert not limitation_plan('借条未约定还款日期，诉讼时效怎么计算？')
    draft = {'claims': [
        {'id': 'C1', 'issue_id': 'I1', 'kind': 'rule', 'text': '诉讼时效一般是三年。', 'evidence_ids': ['E1']},
        {'id': 'C2', 'issue_id': 'I2', 'kind': 'rule',
         'text': '在诉讼时效期间内通过微信明确要求付款，消息到达或应当到达义务人的，可中断诉讼时效，并自中断时起重新计算。',
         'evidence_ids': ['E2', 'E3']},
    ]}
    both = {'decision': 'clarify', 'questions': ['是哪一天催款的？'], 'issues': [*verdict()['issues'], {
        'issue_id': 'I2', 'status': 'supported', 'evidence_ids': ['E2', 'E3'], 'reason': '两条原文共同支持',
    }]}
    if partial_draft == 'conditions':
        both['issues'] = both['issues'][:1]
    first = draft['claims'][:1]
    if partial_draft == 'conditions':
        first.append({**draft['claims'][1], 'text': '微信催款到达义务人后可中断诉讼时效，并重新计算。'})
    if partial_draft == 'medium':
        first.append({**draft['claims'][1], 'text': draft['claims'][1]['text'].replace('微信', '电子消息')})
    graph, models, store, config, start = setup_graph(
        query=[{**INTENT, 'action': 'clarify', 'questions': ['诉讼时效法条是什么？'],
                **({'event_date': '2026-12-01'} if partial_draft == 'conditions' else {})}],
        judge=[both], answer=[{'claims': first}, {'claims': draft['claims'][1:]}],
        audit=[{'items': [{'claim_id': key, 'status': 'supported'}]} for key in ('C1', 'C2')],
    )
    models.settings.source_freshness_days = 30
    refs = [ref for task in tasks for ref in task.law_refs]
    fresh = [statute(f'current-{i}', f'已核验条文{i}。', locator).model_copy(update={'title': title})
             for i, (title, locator) in enumerate(refs)]
    stale = fresh[1].model_copy(update={'id': 'stale', 'verified_on': date(2026, 9, 26)})
    store.rows = [statute('unrelated', '商标侵权诉讼时效 三年。'), stale, *fresh]
    output = graph.invoke({**start, 'question': question}, config)['result']
    assert output['mode'] == 'answer' and output['gaps'] == []
    assert [source['id'] for source in output['sources']] == ['current-0', 'current-1', 'current-2']
    review = ['judge'] if partial_draft == 'conditions' else []
    assert [role for role, _ in models.calls] == ['query', *review, 'answer', 'audit', 'answer', 'audit']
    answer_payloads = [payload for role, payload in models.calls if role == 'answer']
    assert set(answer_payloads[-1]['rule_issues']) == {'I2'}
    assert set(answer_payloads[-1]['evidence']) == {'I2'}
    assert bool(answer_payloads[-1]['missing_conditions']) == bool(partial_draft)


def test_competing_current_article_versions_stay_visible_to_judge():
    task = limitation_plan('货款的诉讼时效是几年？')[0]
    title, locator = task.law_refs[0]
    candidate = statute('current', '现行条文。', locator).model_copy(update={'title': title})
    conflict = candidate.model_copy(update={'id': 'conflict', 'anchor': candidate.anchor.model_copy(
        update={'text': '现行条文的不同版本。'})})
    retained = {}
    assert not pin_statutes([candidate, conflict], [task], retained, None, date(2026, 12, 6), 30)
    assert set(retained['I1']) == {'current', 'conflict'}


def test_limitation_source_gap_never_asks_user_for_the_law():
    question = '发微信催款能中断诉讼时效吗？'
    task = limitation_plan(question)[0]
    title, locator = task.law_refs[0]
    stale = statute('old', '依法中断。', locator).model_copy(
        update={'title': title, 'verified_on': date(2026, 9, 26)})
    graph, models, store, config, start = setup_graph(query=[INTENT])
    models.settings.source_freshness_days = 30
    store.rows = [stale]
    result = graph.invoke({**start, 'question': question}, config)['result']
    assert result['mode'] == 'source_only'
    assert result['gaps'] == [] and result['sources'] == []
    assert '依据或答复暂未核验完成' in result['notices'][0]


def test_cancellation_guidance_separates_company_and_guarantee_liability():
    question = '超市注销后还欠货款，能不能按合同要求保证人承担责任？'
    tasks = {task.issue_id: task for task in guided_plan(question, True)}
    evidence = {}
    originals = ['股东对公司注销登记前的债务承担连带责任，承诺不实的应承担责任。',
                 '董事为公司清算义务人。', '债权人可以请求保证人在其保证范围内承担保证责任。',
                 '未在保证期间请求保证人承担保证责任的，保证人不再承担保证责任。']
    for task in tasks.values():
        evidence[task.issue_id] = [
            {'id': locator, 'kind': 'statute', 'title': title,
             'anchor': {'locator': locator, 'text': originals.pop(0)}}
            for title, locator in task.law_refs
        ]
    evidence['I2'].append({'id': 'guarantee', 'kind': 'contract',
                           'anchor': {'locator': '第七条', 'text': '王某提供连带责任保证。'}})
    claims = grounded_guidance(question, tasks, evidence, {'issues': []})
    assert [claim.kind for claim in claims] == ['rule', 'application']
    assert 'guarantee' not in claims[0].evidence_ids
    assert {'guarantee', '第六百八十八条'} <= set(claims[1].evidence_ids)
    evidence['I2'][-1]['anchor']['text'] = '王某无需提供连带责任保证。'
    assert len(grounded_guidance(question, tasks, evidence, {'issues': []})) == 1


def test_scenario_coverage_requires_citations_on_the_same_claim():
    scenario = Scenario(id='example', question='如何维权', allowed_source_kinds=['statute'],
                        expected_points=[{'label': '依据', 'patterns': ['补偿'], 'sources': [('甲法', '第一条')]}])
    sources = [{'id': 'wrong', 'title': '乙法', 'locator': '第一条', 'kind': 'statute'},
               {'id': 'right', 'title': '甲法', 'locator': '第一条', 'kind': 'statute'}]
    draft = {'sources': sources, 'claims': [{'text': '有补偿', 'evidence_ids': ['wrong']},
                                           {'text': '其他说明', 'evidence_ids': ['right']}]}
    assert not score_coverage(scenario, draft)['points']['依据']
    draft['claims'][0]['evidence_ids'] = ['right']
    assert score_coverage(scenario, draft)['points']['依据']
    sources[0]['kind'] = 'contract'
    assert score_coverage(scenario, draft)['unexpected_source_kinds'] == ['contract']


def test_late_payment_calculation_uses_explicit_dates_and_approved_daily_rate():
    evidence = {'I1': [{'kind': 'contract', 'id': 'E1',
                        'anchor': {'text': '每逾期一日，按未付金额的万分之五（0.05%）支付违约金。'}}]}
    question = '按合同约定，10万元全程未付，从2026年7月16日到2026年12月5日，首尾均计，逾期违约金多少？'
    assert late_payment_calculation(question, evidence)['total_yuan'] == '7150'
    assert late_payment_calculation(question, evidence)['days'] == 143
    assert late_payment_calculation(question.replace('首尾均计', ''), evidence) == {}


def test_selected_contract_daily_calculation_keeps_a_single_audited_issue():
    clause = statute('clause', '每逾期一日，按未付金额的万分之五（0.05%）支付违约金。', '第五条').model_copy(
        update={'kind': 'contract', 'cloud_allowed': True, 'private': True})
    graph, models, store, config, start = setup_graph(
        query=[{**INTENT, 'action': 'clarify', 'questions': ['违约金约定是什么？']}],
        judge=[verdict()], audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    store.rows.append(clause)
    result = graph.invoke({**start, 'question': '按合同约定，10万元全程未付，逾期一天的违约金怎么算？',
                           'scope': {**start['scope'], 'contracts': ['test']}}, config)['result']
    assert result['mode'] == 'answer'
    assert '50元' in result['claims'][0]['text']
    assert result['claims'][0]['evidence_ids'] == ['clause']
    assert [role for role, _ in models.calls] == ['query', 'judge', 'audit']


def test_supplemented_amount_uses_updated_intent_instead_of_original_calculation():
    clause = statute('clause', '每逾期一日，按未付金额的0.05%支付违约金。', '第五条').model_copy(
        update={'kind': 'contract', 'cloud_allowed': True, 'private': True})
    updated = {**INTENT, 'facts': [{'key': '未付金额', 'value': '20万元'}]}
    task = {**TASK, 'kinds': ['contract'], 'keywords': '违约金'}
    draft = {'claims': [{'id': 'C1', 'issue_id': 'I1', 'kind': 'contract', 'text': '每日违约金为100元。',
                        'evidence_ids': ['E1'], 'fact_keys': ['未付金额']}]}
    graph, models, store, config, start = setup_graph(
        query=[updated], plan=[{'tasks': [task]}], judge=[verdict()], answer=[draft],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    store.rows = [clause]
    result = graph.invoke({**start, 'question': '按合同约定，10万元全程未付，逾期一天的违约金怎么算？',
                           'replies': ['未付金额更正为20万元。'],
                           'scope': {**start['scope'], 'contracts': ['test']}}, config)['result']
    assert result['claims'][0]['text'] == '每日违约金为100元。'
    answer_payload = next(payload for role, payload in models.calls if role == 'answer')
    assert answer_payload['calculation'] == {}
    assert answer_payload['intent']['facts'][0]['value'] == '20万元'


def test_multiscenario_benchmark_sources_and_contract_permissions():
    root = Path(__file__).parents[1] / 'data'
    paths = [root / 'scenarios' / name for name in ('contracts.jsonl', 'public-sources.jsonl', 'limitation-sources.jsonl')]
    docs = [Document.model_validate_json(line) for path in [*paths, root / 'pilot' / 'bankruptcy-sources.jsonl']
            for line in path.read_text(encoding='utf-8').splitlines()]
    known = {(doc.title, anchor.locator) for doc in docs for anchor in doc.anchors}
    contracts = {doc.document_id: doc for doc in docs if doc.kind == 'contract'}
    assert all(doc.owner == 'scenario-eval' for doc in contracts.values())
    assert not contracts['scenario-supply-local'].cloud_allowed
    assert contracts['scenario-supply'].anchors == contracts['scenario-supply-local'].anchors
    scenarios = [Scenario.model_validate_json(line) for name in ('answers-contract.jsonl', 'answers-public.jsonl')
                 for line in (root / 'scenarios' / name).read_text(encoding='utf-8').splitlines()]
    assert len({item.id for item in scenarios}) == len(scenarios)
    for item in scenarios:
        assert set(item.contracts) <= contracts.keys()
        for point in item.expected_points:
            assert point.sources and set(point.sources) <= known
            for pattern in point.patterns:
                re.compile(pattern)


def test_contract_text_only_bypasses_general_law_planner_and_drops_echoed_questions():
    contract = statute('clause', '乙方验收后付款。').model_copy(update={'kind': 'contract', 'cloud_allowed': True})
    good = claim()
    good['claims'][0]['kind'] = 'contract'
    good['claims'].append({**good['claims'][0], 'id': 'C2', 'text': '如何付款？'})
    graph, models, store, config, start = setup_graph(query=[INTENT], judge=[verdict()], answer=[good],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}])
    store.rows = [contract]
    state = graph.invoke({**start, 'question': '只看这份合同，什么时候付款？',
                          'scope': {**start['scope'], 'contracts': ['test']}}, config)
    assert state['result']['mode'] == 'answer'
    assert len(state['result']['claims']) == 1
    assert 'plan' not in [role for role, _ in models.calls]


def test_rewrite_preserves_first_evidence_and_round_cap():
    retry = {'decision': 'retrieve', 'issues': [], 'patches': [PATCH]}
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], rewrite=[{'tasks': [PATCH]}],
        judge=[retry, retry],
    )
    output = graph.invoke(start, config)
    assert output['round_no'] == 2
    second = [data for node, data in models.calls if node == 'judge'][1]
    assert {row['id'] for row in second['evidence']['I1']} == {'E1', 'E2'}
    assert output['result']['mode'] == 'source_only'


def test_bankruptcy_remedy_preserves_both_contract_hooks_and_fresh_statutes():
    question = '买方已被法院受理破产，还欠货款，结合合同该怎么维权？'
    contract = [statute('RET', '甲方未付清货款前，乙方保留所有权。', '第六条').model_copy(
        update={'kind': 'contract', 'private': True, 'cloud_allowed': True}),
        statute('GUA', '保证人提供连带责任保证。', '第七条').model_copy(
        update={'kind': 'contract', 'private': True, 'cloud_allowed': True})]
    graph, models, store, config, start = setup_graph(query=[{
        **INTENT, 'action': 'clarify', 'questions': ['申报期限是多少？'],
    }])
    models.settings.source_freshness_days = 30
    refs = {ref for group in bankruptcy.REFERENCES.values() for ref in group}
    store.rows = [*contract, *[statute(f'LAW{i}', '已核验条文。', locator).model_copy(update={'title': title})
                              for i, (title, locator) in enumerate(sorted(refs))],
                  statute('STALE', '归档条文。', '第四十五条').model_copy(update={
                      'title': bankruptcy.BANKRUPTCY_LAW, 'verified_on': date(2026, 9, 26),
                  })]
    complete = models.complete

    def reply(node, prompt, payload, schema):
        if node == 'judge':
            assert set(payload['evidence']) == {'I1', 'I2', 'I3', 'I4', 'I5'}
            deadline = next(row for row in payload['evidence']['I1']
                            if payload['sources'][row['id']]['anchor']['locator'] == '第四十五条')
            assert deadline['eligible'] and payload['sources'][deadline['id']]['anchor']['text'] == '已核验条文。'
            return schema.model_validate({'decision': 'pass', 'issues': [
                {'issue_id': issue, 'status': 'supported', 'reason': '已有证据',
                 'evidence_ids': [row['id'] for row in evidence[:2]]}
                for issue, evidence in payload['evidence'].items()
            ]})
        if node == 'answer':
            return schema.model_validate({'claims': [
                {'id': f'C{i}', 'issue_id': issue, 'kind': 'application', 'text': '按证据给出有前提的答复。',
                 'evidence_ids': [row['id'] for row in evidence], 'assumptions': ['以核实事实为准']}
                for i, (issue, evidence) in enumerate(payload['evidence'].items(), 1)
            ]})
        if node == 'audit':
            return schema.model_validate({'items': [{'claim_id': row['claim']['id'], 'status': 'supported'}
                                                   for row in payload['claims']]})
        return complete(node, prompt, payload, schema)

    models.complete = reply
    state = graph.invoke({**start, 'question': question,
                          'scope': {**start['scope'], 'contracts': ['test']}}, config)
    assert state['result']['mode'] == 'answer'
    hooks = {claim['issue_id']: claim['evidence_ids'] for claim in state['result']['claims']}
    assert 'RET' in hooks['I3'] and 'GUA' in hooks['I4']


def test_bankruptcy_draft_uses_approved_contract_fields_and_case_amount(monkeypatch):
    source_file = Path(__file__).parents[1] / 'data/pilot/bankruptcy-sources.jsonl'
    sources = {}
    for line in source_file.read_text(encoding='utf-8').splitlines():
        doc = Document.model_validate_json(line)
        for anchor in doc.anchors:
            key = (doc.title, anchor.locator)
            sources[key] = {'id': ' / '.join(key), 'kind': 'statute', 'title': doc.title,
                            'anchor': anchor.model_dump()}
    evidence = {k: [sources[ref] for ref in refs] for k, refs in bankruptcy.REFERENCES.items()}
    for issue, locator, text in (
        ('I2', '第三条', '逾期付款每日支付万分之一违约金。'),
        ('I3', '第五条', '货款结清前，包装箱所有权保留在供货方。'),
        ('I4', '第八条', '示例保证人甲提供连带责任保证。保证期间为付款期限届满之日起一年。'),
    ):
        evidence[issue].append({'id': issue, 'kind': 'contract', 'anchor': {'locator': locator, 'text': text}})
    judgment = {'issues': [{'issue_id': issue, 'assumptions': []} for issue in evidence]}
    question = '买方被法院受理破产，尚欠我三万元货款，结合合同如何维权？'
    claims = {claim.issue_id: claim for claim in bankruptcy.grounded_claims(question, evidence, judgment)}
    assert set(claims) == set(evidence)
    assert '三万元' in claims['I2'].text and '停止计息' in claims['I2'].text
    assert '示例保证人甲' in claims['I4'].text and '之日起一年' in claims['I4'].text
    assert 'I3' in claims['I3'].evidence_ids and 'I4' in claims['I4'].evidence_ids
    no_contract = {**evidence, 'I4': evidence['I4'][:-1]}
    assert all(claim.issue_id != 'I4' for claim in bankruptcy.grounded_claims(question, no_contract, judgment))

    judge_rows = {issue: [{**row, 'eligible': row['anchor']['locator'] != '第四十六条'} for row in rows]
                  for issue, rows in evidence.items()}
    monkeypatch.setattr('legal_agent.workflow.evidence_for_judge', lambda *_: judge_rows)
    models = ScriptedModels(judge=[{'decision': 'partial', 'issues': [], 'conflicts': [
        {'issue_id': 'I4', 'resolved': False, 'reason': '保证文书存在无法解决的冲突。'},
    ]}])
    consult = Consultation(models, Retrieval(TestStore(), models, None))
    state = {'intent': INTENT, 'question': question, 'as_of': '2026-12-05', 'round_no': 1,
             'clarification_count': 0, 'scope': {'snapshot': 1, 'principal': 'demo', 'contracts': ['test']},
             'issues': {key: {**TASK, 'issue_id': key} for key in evidence},
             'retained': {}, 'bankruptcy_remedy': True}
    judged = consult.judge(state)
    assert set(consult.approved(judged)) == {'I1', 'I3', 'I5'}


def test_model_outage_does_not_attach_domestic_sources_to_foreign_only_request():
    graph, _, _, config, start = setup_graph()
    result = graph.invoke({**start, 'question': '请只依据美国加州法解释合同效力。'}, config)['result']
    assert result['mode'] == 'source_only'
    assert result['sources'] == []
    assert '中国大陆' in result['gaps'][0]


@pytest.mark.parametrize('repaired', [True, False])
def test_bad_citation_and_missing_audit_never_publish(repaired):
    graph, _, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()],
        answer=[claim('fabricated'), claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}] if repaired else []}],
    )
    result = graph.invoke(start, config)['result']
    assert bool(result['claims']) is repaired
    assert all(row['id'] != 'fabricated' for row in result['sources'])


def test_short_model_evidence_reference_resolves_to_canonical_anchor():
    graph, models, store, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict('E1')], answer=[claim('E1')],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    key = 'ab' * 32
    store.rows = [store.rows[0].model_copy(update={'id': key})]
    answer = graph.invoke(start, config)['result']
    assert answer['mode'] == 'answer'
    assert [item['id'] for item in answer['sources']] == [key]
    inputs = {node: payload for node, payload in models.calls}
    assert inputs['judge']['evidence']['I1'][0]['id'] == 'E1'
    assert inputs['audit']['claims'][0]['claim']['evidence_ids'] == ['E1']
    assert inputs['audit']['sources']['E1']['anchor']['text'] == store.rows[0].anchor.text


def test_judge_repairs_invalid_reference_before_drafting():
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict('E99'), verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    result = graph.invoke(start, config)['result']

    assert result['mode'] == 'answer'
    assert result['claims'][0]['evidence_ids'] == ['E1']
    checks = [payload for role, payload in models.calls if role == 'judge']
    assert len(checks) == 2 and checks[1]['remaining_rounds'] == 0
    assert list(checks[1]['evidence']) == ['I1']


@pytest.mark.parametrize('initial', ['omitted', 'duplicate', 'empty', 'insufficient'])
def test_judge_rechecks_only_missing_or_malformed_decisions(initial):
    second_task = {**TASK, 'issue_id': 'I2', 'issue': '付款方式',
                   'law_refs': [['检索线索', '第二条']]}
    first = verdict()
    second = {**first['issues'][0], 'issue_id': 'I2'}
    if initial == 'duplicate':
        first['issues'].extend([second, second])
    elif initial in {'empty', 'insufficient'}:
        first['issues'].append({**second, 'evidence_ids': [], **(
            {'status': 'insufficient', 'gap_kind': 'facts'} if initial == 'insufficient' else {}
        )})
    draft = claim()
    if initial != 'insufficient':
        draft['claims'].append({**draft['claims'][0], 'id': 'C2', 'issue_id': 'I2'})
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK, second_task]}],
        judge=[first, {'decision': 'pass', 'issues': [second]}], answer=[draft],
        audit=[{'items': [{'claim_id': c['id'], 'status': 'supported'} for c in draft['claims']]}],
    )
    result = graph.invoke(start, config)['result']
    reviews = [payload for role, payload in models.calls if role == 'judge']

    assert 'law_refs' not in reviews[0]['issues']['I2']
    if initial == 'insufficient':
        assert len(reviews) == 1 and result['mode'] == 'partial'
        assert result['gap_details']['付款方式'].startswith('需要补充事实')
    else:
        assert len(reviews) == 2 and list(reviews[1]['issues']) == ['I2']
        assert result['mode'] == 'answer' and result['gaps'] == []


@pytest.mark.parametrize(('question', 'issue_count'), [
    ('预告登记什么时候生效？', 1),
    ('出租人在哪些情况下可以解除租赁合同？', 1),
    ('这份租赁合同什么时候生效？', 2),
    ('出租人在哪些情况下可以解除租赁合同并要求赔偿？', 2),
])
def test_general_single_rule_keeps_search_terms_without_adding_answer_obligations(question, issue_count):
    first = {**TASK, 'keywords': '付款 规则'}
    second = {**TASK, 'issue_id': 'I2', 'issue': '是否另有条件', 'keywords': '生效 例外'}
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [first, second]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    graph.invoke({**start, 'question': question}, config)
    issues = graph.get_state(config).values['issues']
    assert len(issues) == issue_count
    assert any(role == 'plan' for role, _ in models.calls)
    if issue_count == 1:
        assert issues['I1']['issue'] == question
        assert issues['I1']['keywords'] == '付款 规则 生效 例外'


def test_repair_for_a_general_calculation_explanation_requests_rule_claims():
    calc_task = {**TASK, 'issue_id': 'I2', 'issue': '逾期费用的计算方式是什么？'}
    judged = verdict()
    judged['issues'].append({**judged['issues'][0], 'issue_id': 'I2'})
    added = claim()
    added['claims'][0]['issue_id'] = 'I2'
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK, calc_task]}], judge=[judged], answer=[claim(), added],
        audit=[{'items': [{'claim_id': key, 'status': 'supported'}]} for key in ('C1', 'C2')],
    )
    complete = models.complete

    def check_schema(node, prompt, payload, schema):
        if node == 'answer' and payload['mode'] == 'repair':
            wrongly_typed = {**added['claims'][0], 'kind': 'application'}
            with pytest.raises(ValueError):
                schema.model_validate({'claims': [wrongly_typed]})
        return complete(node, prompt, payload, schema)

    models.complete = check_schema
    result = graph.invoke({**start, 'question': '可以收逾期费用吗？逾期费用怎么计算？'}, config)['result']
    assert result['mode'] == 'answer'
    assert [row['issue_id'] for row in result['claims']] == ['I1', 'I2']


@pytest.mark.parametrize(('assumptions', 'can_publish'), [([], True), (['付款期限已届满'], False)])
def test_conditional_application_needs_only_the_assumptions_the_judge_listed(assumptions, can_publish):
    judged = verdict()
    judged['issues'][0].update(status='conditional', assumptions=assumptions)
    draft = claim()
    draft['claims'][0].update(kind='application', fact_keys=['payment'], text='按你描述，存在付款约定。')
    graph, models, _, config, start = setup_graph(
        query=[{**INTENT, 'facts': [{'key': 'payment', 'value': '合同约定了付款义务'}]}],
        plan=[{'tasks': [TASK]}], judge=[judged], answer=[draft, draft],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    result = graph.invoke(start, config)['result']
    assert bool(result['claims']) is can_publish
    assert any(role == 'audit' for role, _ in models.calls) is can_publish


def test_repair_receives_the_audit_reason_and_verifies_again():
    reason = '原文仅支持付款义务，未规定固定期限。'
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim(), claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'partial', 'reason': reason}]},
               {'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    result = graph.invoke(start, config)['result']

    assert result['mode'] == 'answer'
    drafts = [payload for role, payload in models.calls if role == 'answer']
    assert drafts[0]['issues']['I1']['issue'] == TASK['issue']
    assert drafts[1]['failed_claims'][0]['review_feedback'] == reason
    assert [role for role, _ in models.calls][-2:] == ['answer', 'audit']


def test_requested_tasks_merge_paraphrases_and_keep_independent_remedies():
    from legal_agent.domain import ConsultationPlan
    from legal_agent.workflow import requested_tasks

    base = {**TASK, 'issue': '停水是否合法', 'request_span': '合法吗'}
    duplicate = {**base, 'issue_id': 'I2', 'issue': '物业是否有权停水', 'scope': 'duplicate',
                 'duplicate_of': 'I1', 'keywords': '停止供水'}
    remedy = {**TASK, 'issue_id': 'I3', 'issue': '如何索赔', 'request_span': '如何索赔'}
    extension = {**TASK, 'issue_id': 'I4', 'issue': '物业可能受到什么处罚', 'scope': 'extension'}
    plan = ConsultationPlan.model_validate({'tasks': [base, duplicate, remedy, extension]})
    tasks = requested_tasks(plan, '物业对我停水合法吗？如何索赔？')
    assert [row.issue for row in tasks] == ['停水是否合法', '如何索赔']
    assert '停止供水' in tasks[0].keywords


def test_enumerated_draft_keeps_the_paragraph_after_the_list_and_requires_matching_headings():
    q = '哪些标志不能作为商标注册，也不能作为商标使用？'
    suffix = '县级以上行政区划的地名受到限制，但地名具有其他含义的除外。'
    def row(key, heading, tail=''):
        return {'id': key, 'kind': 'statute', 'anchor': {'locator': '第一条',
                'text': '第一条　' + heading + '：\n（一）示例一；\n（二）示例二。\n' + tail}}
    use = row('E1', '下列标志不得作为商标使用', suffix)
    register = row('E2', '下列标志不得作为商标注册')
    claims = statute_coverage.enumerated_rule_draft(q, {'I1': [use, register]})
    assert [(c.issue_id, c.evidence_ids) for c in claims] == [('I1', ['E1']), ('I1', ['E2'])]
    assert claims[0].text.endswith(suffix)
    assert not statute_coverage.enumerated_rule_draft(q, {'I1': [use]})
    assert not statute_coverage.enumerated_rule_draft(q, {'I1': [use, register, row('E3', '其他')]})
    assert not statute_coverage.enumerated_rule_draft('我的商标可以注册吗？', {'I1': [register]})


def test_mark_registration_and_use_have_independent_scopes():
    tasks = statute_coverage.plan('哪些标志不能作为商标注册，也不能作为商标使用？')
    assert [task.law_refs for task in tasks] == [[statute_coverage.MARK_USE], [statute_coverage.MARK_REGISTRATION]]
    assert not statute_coverage.plan('我的商标能否注册？')
    missing = statute_coverage.missing_points({statute_coverage.MARK_USE}, '不得作为商标使用')
    assert any('地名' in point for point in missing)


def test_fee_question_plans_one_obligation_and_keeps_independent_requests():
    from legal_agent.workflow import fee_allocation_question
    graph, models, _, config, start = setup_graph(query=[INTENT])
    state = graph.invoke({**start, 'question': '业主需要承担二次供水费用吗？'}, config)
    assert [task['issue'] for task in state['issues'].values()] == ['业主需要承担二次供水费用吗？']
    assert not any(role == 'plan' for role, _ in models.calls)
    assert not fee_allocation_question('业主需要承担二次供水费用吗？如何投诉？')


def test_open_ended_contract_uses_the_matching_paragraph():
    title, locator = statute_coverage.OPEN_ENDED_CONTRACT
    q = '用人单位违反劳动法规定不与劳动者订立无固定期限劳动合同，应承担何种责任？'
    task, = statute_coverage.plan(q)
    assert task.law_refs == [(title, locator)]
    rule = '用人单位违反本法规定不与劳动者订立无固定期限劳动合同的，自应当订立无固定期限劳动合同之日起向劳动者每月支付二倍的工资。'
    row = {'id': 'E1', 'kind': 'statute', 'title': title, 'anchor': {'locator': locator,
           'text': locator + '　用人单位未订立书面劳动合同的其他情形。\n' + rule}}
    claim, = statute_coverage.grounded_claims({'I1': [row]})
    assert claim.text == rule
    assert not statute_coverage.plan(q + '还能否要求行政处罚？')


@pytest.mark.parametrize('region', [None, '上海市'])
def test_local_fee_standard_only_prompts_for_an_unknown_location(region):
    reviewed = {**verdict()['issues'][0], 'status': 'insufficient', 'gap_kind': 'evidence',
                'reason': '还需当地收费标准。', 'evidence_ids': []}
    graph, _, store, config, start = setup_graph(query=[{**INTENT, 'region': region}],
        judge=[{'decision': 'insufficient', 'issues': [reviewed]}])
    store.rows = [statute('E1', '业主承担二次供水费用的收费项目需核对当地收费标准。')]
    state = graph.invoke({**start, 'question': '业主需要承担二次供水费用吗？'}, config)
    kinds = state['result']['gap_kinds'].values()
    assert 'evidence' in kinds and ('facts' in kinds) == (region is None)


@pytest.mark.parametrize('repaired', [True, False])
def test_coverage_repairs_only_missing_point_and_keeps_supported_text(repaired):
    old = claim()
    addition = claim()
    addition['claims'][0]['text'] = '还须核对地名规则及其例外。'
    point = {'point': '地名规则及其例外', 'evidence_id': 'E1', 'claim_ids': []}
    def review(key, points):
        return {'items': [{'claim_id': key, 'status': 'supported'}],
                'coverage': [{'issue_id': 'I1', 'points': points}]}
    first = {'point': '一般规则', 'evidence_id': 'E1', 'claim_ids': ['C1']}
    second = {'items': [{'claim_id': 'C2', 'status': 'supported', 'covered_point_ids': ['I1-P1']}]}
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()],
        answer=[old, addition if repaired else old],
        audit=[review('C1', [first, point]), second])
    result = graph.invoke(start, config)['result']
    assert result['mode'] == ('answer' if repaired else 'partial')
    assert len(result['claims']) == (2 if repaired else 1)
    assert result['gaps'] == []
    repair = [payload for role, payload in models.calls if role == 'answer'][-1]
    assert repair['missing_points'] == {'I1': ['地名规则及其例外']}
    assert repair['missing_point_sources'] == {'I1': {'地名规则及其例外': ['E1']}}
    assert repair['existing_claims'] == [old['claims'][0]['text']]
    if not repaired:
        assert any('地名规则及其例外' in notice for notice in result['notices'])


def test_draft_receives_only_approved_points_with_matching_source_excerpts():
    judged = verdict()
    excerpt = '第一项资料涉及付款以及履行期限。'
    judged['issues'][0]['answer_points'] = [
        {'point': '付款期限', 'evidence_id': 'E1', 'excerpt': excerpt},
        {'point': '不存在的义务', 'evidence_id': 'E1', 'excerpt': '这里没有对应原文，因此不能采用。'},
        {'point': '未批准的材料', 'evidence_id': 'E999', 'excerpt': excerpt},
    ]
    graph, models, store, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[judged], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}])
    store.rows = [statute('E1', excerpt)]
    assert graph.invoke(start, config)['result']['mode'] == 'answer'
    draft, = [payload for role, payload in models.calls if role == 'answer']
    assert draft['answer_points'] == {'I1': [{'point': '付款期限', 'evidence_id': 'E1'}]}


def test_unconfirmed_repair_keeps_original_answer_and_does_not_repeat_omission_review():
    added = claim()
    added['claims'][0]['text'] = '按约定方式交付。'
    first = {'items': [{'claim_id': 'C1', 'status': 'supported'}], 'coverage': [
        {'issue_id': 'I1', 'points': [{'point': '付款例外', 'evidence_id': 'E1', 'claim_ids': []}]}]}
    second = {'items': [{'claim_id': 'C2', 'status': 'supported', 'covered_point_ids': ['I2-P1']}]}
    graph, models, _, config, start = setup_graph(query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()],
        answer=[claim(), added], audit=[first, second])
    result = graph.invoke(start, config)['result']
    assert result['mode'] == 'partial'
    assert [row['id'] for row in result['claims']] == ['C1']
    assert any('付款例外' in notice for notice in result['notices'])
    assert [role for role, _ in models.calls].count('coverage') == 0
    audit = [payload for role, payload in models.calls if role == 'audit'][-1]
    assert not audit.get('existing_claims') and 'coverage_issues' not in audit
    assert audit['repair_points']['I1-P1']['evidence_ids'] == ['E1']
    assert [row['claim']['id'] for row in audit['claims']] == ['C2']


@pytest.mark.parametrize('coverage', [[], [{'issue_id': 'I1', 'points': [
    {'point': '一般规则', 'evidence_id': 'E999', 'claim_ids': ['C1']},
]}]])
def test_incomplete_coverage_output_rechecks_only_the_verified_answer(coverage):
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}], 'coverage': coverage}],
        coverage=[{'items': [{'issue_id': 'I1', 'omissions': []}]}])
    result = graph.invoke(start, config)['result']
    assert result['mode'] == 'answer' and result['claims']
    review, = [payload for role, payload in models.calls if role == 'coverage']
    assert set(review['issues']) == {'I1'}
    assert set(review['approved_sources']) == set(review['answer'][0]['evidence_ids'])
    assert sum(role == 'answer' for role, _ in models.calls) == 1


@pytest.mark.parametrize('review', [None, {'items': [{'issue_id': 'I1', 'omissions': [
    {'point': '到期后的责任', 'evidence_id': 'E1', 'excerpt': '约定期限届满未付款时应承担相应责任。'}]}]}])
def test_coverage_retry_distinguishes_unavailable_result_from_concrete_omission(review):
    graph, models, store, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}], 'coverage': []}],
        coverage=[] if review is None else [review])
    store.rows = [statute('E1', '第一项资料涉及付款。约定期限届满未付款时应承担相应责任。')]
    result = graph.invoke(start, config)['result']
    assert result['mode'] == 'partial' and result['claims']
    assert not result['gaps']
    if review is None:
        assert any('暂未核对完成' in notice for notice in result['notices'])
        assert sum(role == 'answer' for role, _ in models.calls) == 1
    else:
        repair = [payload for role, payload in models.calls if role == 'answer'][-1]
        assert repair['missing_points'] == {'I1': ['到期后的责任']}
        assert any('到期后的责任' in notice for notice in result['notices'])


def test_coverage_retry_surfaces_missing_authority_without_requesting_an_unsupported_answer():
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}], 'coverage': []}],
        coverage=[{'items': [{'issue_id': 'I1', 'omissions': [], 'missing_authority': '本项费用的地方承担标准'}]}])
    result = graph.invoke(start, config)['result']
    assert result['mode'] == 'partial' and result['claims']
    assert result['gap_kinds'] == {TASK['issue']: 'evidence'}
    assert '本项费用的地方承担标准' in result['gap_details'][TASK['issue']]
    assert sum(role == 'answer' for role, _ in models.calls) == 1


def test_single_legality_question_drops_unrequested_remedies_even_with_distinct_request_spans():
    from legal_agent.domain import ConsultationPlan
    from legal_agent.workflow import requested_tasks

    plan = ConsultationPlan.model_validate({'tasks': [
        {**TASK, 'issue': '停水停电是否合法', 'request_span': '合法吗'},
        {**TASK, 'issue_id': 'I2', 'issue': '如何索赔', 'request_span': '停水停电'},
    ]})
    assert len(requested_tasks(plan, '没交物业费物业对我停水停电，合法吗？')) == 1
    assert len(requested_tasks(plan, '没交物业费物业对我停水停电，合法吗？如何索赔？')) == 2
    publicity = ConsultationPlan.model_validate({'tasks': [
        {**TASK, 'issue': '新闻报道侵权责任', 'relevant_on': '2026-12-09'},
        {**TASK, 'issue_id': 'I2', 'issue': '新闻报道是否恶意', 'kinds': ['case'], 'required_kinds': ['case']},
    ]})
    result, = requested_tasks(publicity, '进行新闻报道影响他人名誉的，是否承担侵权责任？')
    assert result.kinds == ['statute', 'case'] and 'case' not in result.required_kinds


def test_overdue_interest_plan_recognizes_the_benchmark_question_without_dropping_other_requests():
    question = '民间借贷中，如果借款人到期未还款，出借人可以向借款人主张支付逾期利息吗？逾期利息应该怎么计算？'
    task, = statute_coverage.plan(question)
    assert task.law_refs == [statute_coverage.OVERDUE_INTEREST]
    assert not statute_coverage.plan(question + '我还可以追究保证责任吗？')


def test_work_contract_term_question_uses_the_specific_list_not_the_general_contract_rule():
    task, = statute_coverage.plan('订立承揽合同，合同中需要包括哪些内容？')
    assert task.law_refs == [statute_coverage.WORK_CONTRACT_TERMS]
    assert not statute_coverage.plan('我的承揽合同没有约定验收标准，还有效吗？')


def test_fee_audit_reports_a_source_limitation_as_a_gap():
    response = claim()
    response['claims'][0]['text'] = '一般水费由用水人缴纳。'
    omission = {'point': '答案未明确该费用是否由业主承担，但条文未明确责任方。', 'evidence_id': 'E1', 'claim_ids': []}
    graph, models, store, config, start = setup_graph(query=[INTENT], judge=[verdict()], answer=[response],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}],
                'coverage': [{'issue_id': 'I1', 'points': [omission]}]}])
    store.rows = [statute('E1', '二次供水费用应按规定收取。一般水费由用水人缴纳。')]
    result = graph.invoke({**start, 'question': '业主需要承担二次供水费用吗？'}, config)['result']
    assert result['mode'] == 'partial' and result['claims']
    assert result['gap_kinds'] == {'业主需要承担二次供水费用吗？': 'evidence'}
    assert not any('答案未明确' in notice for notice in result.get('notices', []))
    assert sum(role == 'answer' for role, _ in models.calls) == 1


def test_conditional_answer_can_identify_a_decisive_fact():
    judged = verdict()
    judged['issues'][0].update(status='conditional', gap_kind='facts',
                               reason='请确认是哪家单位向业主收取该费用，以判断收费主体。')
    graph, _, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[judged], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}])
    result = graph.invoke(start, config)['result']
    assert result['mode'] == 'partial' and result['claims']
    assert result['gap_kinds'] == {TASK['issue']: 'facts'}
    assert '哪家单位' in result['gap_details'][TASK['issue']]


@pytest.mark.parametrize(('question', 'mode'), [
    ('进行新闻报道影响他人名誉的，是否承担侵权责任？', 'answer'),
    ('某记者昨天进行新闻报道影响他人名誉的，是否承担侵权责任？', 'partial'),
])
def test_general_liability_rule_can_be_complete_without_case_facts(question, mode):
    judged = verdict()
    judged['issues'][0].update(status='conditional', gap_kind='facts', missing_fact='报道是否基于真实事实？')
    draft = claim()
    draft['claims'].append({**draft['claims'][0], 'id': 'C2', 'kind': 'application',
                            'text': '单凭主观恶意即可认定侵权。', 'fact_keys': ['未知事实']})
    graph, _, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[judged], answer=[draft],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}], 'coverage': []}],
        coverage=[{'items': [{'issue_id': 'I1', 'omissions': []}]}])
    state = graph.invoke({**start, 'question': question}, config)
    result = state['result']
    assert result['mode'] == mode
    assert [row['id'] for row in result['claims']] == ['C1']
    assert [row['id'] for row in state['failed']] == ['C2']
    assert bool(result['gaps']) == (mode == 'partial')


def test_mixed_gaps_survive_a_draft_outage_and_have_separate_actions():
    judged = verdict()
    judged['issues'][0].update(status='conditional', missing_fact='请确认收费单位及收费项目。',
                               missing_authority='需要当地适用的二次供水收费标准。')
    graph, _, _, config, start = setup_graph(query=[INTENT], plan=[{'tasks': [TASK]}], judge=[judged])
    result = graph.invoke(start, config)['result']
    assert result['mode'] == 'source_only'
    assert set(result['gap_kinds'].values()) == {'facts', 'evidence'}
    assert any('答复模型' in notice for notice in result['notices'])


@pytest.mark.parametrize(('gap_kind', 'prefix'), [('evidence', '证据不足'), ('facts', '需要补充事实')])
def test_incomplete_consultation_explains_the_gap(gap_kind, prefix):
    reviewed = {**verdict()['issues'][0], 'status': 'insufficient', 'gap_kind': gap_kind,
                'reason': '需要合同约定的付款日期。', 'evidence_ids': []}
    graph, _, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[{'decision': 'insufficient', 'issues': [reviewed]}],
    )
    result = graph.invoke(start, config)['result']

    assert result['mode'] == 'source_only' and result['gaps'] == [TASK['issue']]
    assert result['gap_details'][TASK['issue']].startswith(prefix)
    assert '需要合同约定的付款日期' in result['gap_details'][TASK['issue']]


def test_audit_outage_retries_same_draft_without_regenerating():
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    complete = models.complete
    audit_attempts = []

    def transient_outage(node, prompt, payload, schema):
        if node == 'audit':
            audit_attempts.append(payload)
            if len(audit_attempts) == 1:
                raise ModelUnavailable('temporarily unavailable')
        return complete(node, prompt, payload, schema)

    models.complete = transient_outage
    assert graph.invoke(start, config)['result']['mode'] == 'answer'
    assert audit_attempts[0] == audit_attempts[1]
    assert len([role for role, _ in models.calls if role == 'answer']) == 1


def test_review_provider_outage_uses_local_judge_and_audit():
    calls = []

    def respond(req):
        calls.append(req.url.path)
        if req.url.path.endswith('/chat/completions'):
            return httpx.Response(429, json={'error': {'code': 'quota'}})
        data = json.loads(req.content)
        assert data['model'] == 'review-local' and data['format']
        result = verdict() if data['format']['title'] == 'Judgment' else {
            'items': [{'claim_id': 'C1', 'status': 'supported'}],
        }
        return httpx.Response(200, json={'message': {'content': json.dumps(result)}})

    cfg = Settings(_env_file=None, siliconflow_api_key='test', ollama_review_model='review-local')
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        models = Models(cfg, client)
        assert models.complete('judge', '审查', {}, Judgment).decision == 'pass'
        assert models.complete('audit', '复核', {}, Audit).items[0].status == 'supported'
    assert calls == ['/v1/chat/completions', '/api/chat', '/api/chat']


def test_judge_gets_only_eligible_sources_and_outage_is_a_service_notice():
    graph, models, store, config, start = setup_graph(query=[INTENT], plan=[{'tasks': [TASK]}])
    stale = store.rows[0].model_copy(update={'id': 'stale', 'verified_on': date(2000, 1, 1)})
    store.rows.append(stale)
    output = graph.invoke(start, config)['result']
    data = next(payload for role, payload in models.calls if role == 'judge')
    assert all(row['eligible'] for row in data['evidence']['I1'])
    assert len(data['sources']) == 1
    assert any(row['id'] == 'stale' and not row['eligible']
               for row in graph.get_state(config).values['judge_evidence']['I1'])
    assert output['mode'] == 'source_only' and not output['gaps']
    assert '证据审查模型' in output['notices'][0]


def test_missing_approved_issue_is_repaired_without_replacing_verified_claim():
    tasks = [TASK, {**TASK, 'issue_id': 'I2', 'issue': '付款方式', 'semantic': '付款方式'}]
    approved = verdict()
    approved['issues'].append({**approved['issues'][0], 'issue_id': 'I2'})
    second = claim()
    second['claims'][0]['issue_id'] = 'I2'
    graph, models, _, cfg, start = setup_graph(
        query=[INTENT], plan=[{'tasks': tasks}], judge=[approved], answer=[claim(), second],
        audit=[{'items': [{'claim_id': key, 'status': 'supported'}]} for key in ('C1', 'C2')],
    )
    result = graph.invoke(start, cfg)['result']
    assert result['mode'] == 'answer' and result['gaps'] == []
    assert [(row['id'], row['issue_id']) for row in result['claims']] == [('C1', 'I1'), ('C2', 'I2')]
    repair = [payload for role, payload in models.calls if role == 'answer'][-1]
    assert list(repair['evidence']) == ['I2'] and repair['missing_issues'] == {'I2': '付款方式'}
    assert repair['existing_claims'] == [result['claims'][0]['text']]


def test_single_rule_lookup_uses_a_rule_only_output_schema():
    graph, models, _, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    complete = models.complete

    def check_schema(node, prompt, payload, schema):
        if node == 'answer':
            invalid = claim()
            invalid['claims'].append({**invalid['claims'][0], 'id': 'C2'})
            with pytest.raises(ValueError):
                schema.model_validate(invalid)
            assert payload['question'] == start['question']
        return complete(node, prompt, payload, schema)

    models.complete = check_schema
    start['question'] = '请仅按《测试规范》第一条说明付款规则。'
    assert graph.invoke(start, config)['result']['mode'] == 'answer'


def test_temporal_filter_and_contract_route():
    row = statute('E1', '测试规则')
    row.anchor.effective_until = date(2024, 1, 1)
    assert effective(row, date(2023, 1, 1), date(2026, 12, 5), 30)
    assert not effective(row, date(2024, 1, 1), date(2026, 12, 5), 30)
    assert not effective(row, date(2023, 1, 1), date(2027, 12, 5), 30)
    assert effective(row, date(2023, 1, 1), date(2027, 12, 5), 0)
    assert not effective(row, date(2024, 1, 1), date(2027, 12, 5), 0)
    task = Task.model_validate({**TASK, 'kinds': ['contract'], 'semantic': '合同诈骗罪怎么定性'})
    assert rules_route(task, has_contract=True) is False
    task.semantic = '本合同约定的付款期限'
    assert rules_route(task, has_contract=True) is True
    assert rrf(['a', 'b'], ['b', 'c'])[0] == 'b'


def test_vector_fallback_uses_correct_index_for_cloud(monkeypatch):
    store = TestStore()
    calls = []
    embedding_calls = []

    def search(_revision, encoder, _vector, ids, _limit):
        calls.append(encoder)
        return [ids[0]]

    monkeypatch.setattr(store, 'vector_search', search, raising=False)
    models = ScriptedModels()

    def embed(texts, encoder):
        embedding_calls.append((encoder, texts))
        if encoder == 'local':
            raise ModelUnavailable('local down')
        return [[1.0] * 1024 for _ in texts]

    monkeypatch.setattr(models, 'embed', embed)
    monkeypatch.setattr(models, 'encoder_key', lambda encoder: encoder, raising=False)
    retrieval = Retrieval(store, models, None)
    task = Task.model_validate(TASK)
    other = Task.model_validate({**PATCH, 'issue_id': 'I2'})
    assert retrieval._vectors([(task, store.rows), (other, store.rows)], 1, True) == {
        'hits': {'I1': ['E1'], 'I2': ['E1']}, 'status': 'ok',
    }
    assert embedding_calls == [(provider, [task.semantic, other.semantic]) for provider in ('local', 'siliconflow')]
    assert calls == ['siliconflow', 'siliconflow']
    assert retrieval._vectors([(task, store.rows)], 1, False) == {'hits': {'I1': []}, 'status': 'degraded'}


def test_model_endpoints_and_config():
    received = []

    def handle(request):
        data = json.loads(request.content)
        received.append((request.url.host, data))
        if request.url.path == '/api/chat':
            return httpx.Response(200, json={'message': {'content': json.dumps(INTENT)}})
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
            'message': {'content': json.dumps(INTENT), 'reasoning_content': 'not a result'}}]})

    settings = Settings(_env_file=None, zhipu_api_key='test', siliconflow_api_key='test')
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        models = Models(settings, client)
        models.complete('rewrite', '提示', {}, Intent)
        models.complete('judge', '提示', {}, Intent)
        models.complete('extract', '提示', {}, Intent)
    assert [req['model'] for _, req in received] == [
        'glm-4.7-flash', 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B', 'qwen3:8b',
    ]
    assert [host for host, _ in received] == ['open.bigmodel.cn', 'api.siliconflow.cn', 'localhost']
    assert received[1][1]['temperature'] == 0


def test_light_model_retries_temporary_capacity_with_same_model():
    calls = []

    def handle(request):
        calls.append(json.loads(request.content)['model'])
        if len(calls) == 1:
            return httpx.Response(429, headers={'Retry-After': '0'})
        return httpx.Response(200, json={'choices': [{
            'finish_reason': 'stop', 'message': {'content': json.dumps(INTENT)},
        }]})

    settings = Settings(_env_file=None, zhipu_api_key='test')
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        model = Models(settings, client)
        assert model.complete('query', '提示', {}, Intent).action == 'plan'
    assert calls == ['glm-4.7-flash', 'glm-4.7-flash']


def test_zhipu_overload_switches_to_local_and_recovers(monkeypatch):
    from types import SimpleNamespace
    import legal_agent.models as model_module

    clock = [100.0]
    monkeypatch.setattr(model_module, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    calls = []

    def handle(request):
        host = request.url.host
        calls.append((host, json.loads(request.content)['model']))
        if host == 'open.bigmodel.cn' and clock[0] < 160:
            return httpx.Response(429, json={'error': {'code': '1305'}})
        if host == 'localhost':
            assert 'Authorization' not in request.headers
            return httpx.Response(200, json={'message': {'content': json.dumps(INTENT)}})
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(INTENT)}}]})

    cfg = Settings(_env_file=None, zhipu_api_key='test', siliconflow_api_key='test',
                   ollama_fallback_model='qwen3:8b')
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        models = Models(cfg, client)
        models.complete('query', '提示', {}, Intent)
        models.complete('plan', '提示', {}, Intent)
        models.complete('judge', '提示', {}, Intent)
        clock[0] = 161
        models.complete('query', '提示', {}, Intent)
    assert calls == [
        ('open.bigmodel.cn', 'glm-4.7-flash'), ('localhost', 'qwen3:8b'), ('localhost', 'qwen3:8b'),
        ('api.siliconflow.cn', cfg.judge_model), ('open.bigmodel.cn', 'glm-4.7-flash'),
    ]


@pytest.mark.parametrize(('retry_after', 'recovers'), [('60', True), ('120', False)])
def test_local_timeout_retries_cloud_only_after_retry_after(monkeypatch, retry_after, recovers):
    from types import SimpleNamespace
    import legal_agent.models as model_module

    clock = [100.0]
    monkeypatch.setattr(model_module, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    hosts = []

    def handle(request):
        hosts.append(request.url.host)
        if request.url.host == 'localhost':
            clock[0] += 90
            raise httpx.ReadTimeout('timed out locally', request=request)
        if len(hosts) == 1:
            return httpx.Response(429, headers={'Retry-After': retry_after}, json={'error': {'code': '1305'}})
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(INTENT)}}]})

    cfg = Settings(_env_file=None, zhipu_api_key='test', ollama_fallback_model='qwen3:8b')
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        models = Models(cfg, client)
        if recovers:
            assert models.complete('query', '提示', {}, Intent).action == 'plan'
            assert hosts == ['open.bigmodel.cn', 'localhost', 'open.bigmodel.cn']
        else:
            with pytest.raises(ModelUnavailable, match='ReadTimeout'):
                models.complete('query', '提示', {}, Intent)
            assert hosts == ['open.bigmodel.cn', 'localhost']


def test_local_queue_keeps_inference_timeout_separate_for_chat_and_embedding():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    chat_running = Event()
    release_chat = Event()
    embedding_requested = Event()
    embedding_running = Event()

    def handle(request):
        if request.url.path == '/api/chat':
            chat_running.set()
            assert release_chat.wait(2)
            return httpx.Response(200, json={'message': {'content': json.dumps(INTENT)}})
        embedding_running.set()
        assert request.extensions['timeout']['read'] == 0.02
        return httpx.Response(200, json={'embeddings': [[1] * 1024]})

    cfg = Settings(_env_file=None, ollama_embed_timeout=0.02, ollama_queue_timeout=2)
    with httpx.Client(transport=httpx.MockTransport(handle)) as client, ThreadPoolExecutor(max_workers=2) as pool:
        models = Models(cfg, client)

        def embed():
            embedding_requested.set()
            return models.embed(['测试'], 'local')

        chat = pool.submit(models.complete, 'extract', '提取', {}, Intent)
        try:
            assert chat_running.wait(2)
            embedding = pool.submit(embed)
            assert embedding_requested.wait(2)
            assert not embedding_running.wait(0.06)
        finally:
            release_chat.set()
        assert chat.result(timeout=2).action == 'plan'
        assert len(embedding.result(timeout=2)[0]) == 1024


def test_full_local_queue_has_a_distinct_timeout_and_does_not_dispatch():
    def handle(request):
        pytest.fail('request reached Ollama while all local slots were occupied')

    cfg = Settings(_env_file=None, ollama_queue_timeout=0.01)
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        models = Models(cfg, client)
        with models._ollama_slots:
            with pytest.raises(ModelUnavailable, match='等待可用推理位置超时'):
                models.complete('extract', '提取', {}, Intent)


def test_zhipu_fallback_does_not_mask_authentication_error():
    def handle(request):
        assert request.url.host == 'open.bigmodel.cn'
        return httpx.Response(401, json={'error': {'code': '1000'}})

    cfg = Settings(_env_file=None, zhipu_api_key='test', ollama_fallback_model='qwen3:8b')
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ModelUnavailable, match='401'):
            Models(cfg, client).complete('query', '提示', {}, Intent)


def test_zhipu_schema_mismatch_retries_with_local_model():
    hosts = []

    def handle(request):
        hosts.append(request.url.host)
        if request.url.host == 'open.bigmodel.cn':
            return httpx.Response(200, json={'choices': [{'message': {'content': '{}'}}]})
        return httpx.Response(200, json={'message': {'content': json.dumps(INTENT)}})

    cfg = Settings(_env_file=None, zhipu_api_key='test', ollama_fallback_model='qwen3:8b')
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        result = Models(cfg, client).complete('query', '提示', {}, Intent)
    assert result.action == INTENT['action']
    assert hosts == ['open.bigmodel.cn', 'localhost']


def test_graph_keeps_anchored_facts_after_optional_role_hallucination():
    doc = Document(document_id='demo', version='v1', title='虚构合同', kind='contract', owner='demo',
                   anchors=[Anchor(locator='第一条', text='乙方：示例公司。'),
                            Anchor(locator='第二条', text='乙方应在三日内交付设备。')])
    facts = [
        {'key': 'p', 'anchor_id': '1', 'kind': 'Party', 'quote': '乙方：示例公司',
         'value': '示例公司', 'role': '供应方'},
        {'key': 'o', 'anchor_id': '2', 'kind': 'Obligation', 'quote': '乙方应在三日内交付设备',
         'value': '交付设备', 'actor_role': '供应方', 'beneficiary_role': '采购方'},
        {'key': 'd', 'anchor_id': '2', 'kind': 'Deadline', 'quote': '乙方应在三日内交付设备',
         'value': '三日内', 'parent_key': 'o'},
        {'key': 'invalid', 'anchor_id': '2', 'kind': 'Amount', 'quote': '乙方应在三日内交付设备',
         'value': '一万元'},
    ]
    graph = ContractGraph(None, 'neo4j', 2)
    rows = graph._extract(doc, ScriptedModels(extract=[{'facts': facts}]), 'graph-v2')
    assert [row['kind'] for row in rows] == ['Party', 'Obligation', 'Deadline']
    assert rows[0]['role'] == rows[1]['actor_role'] == '乙方'
    assert rows[1]['beneficiary_role'] is None
    assert rows[2]['parent_id'] == rows[1]['id']


def test_graph_template_allowlist_has_scoped_read_only_query():
    class Session:
        def run(self, query, **params):
            assert str(query).startswith('MATCH (cv:ContractVersion) WHERE cv.id IN $versions')
            assert params == {'versions': ['v1'], 'role': '乙方', 'limit': 8}
            assert '乙方' not in str(query)
            return [{'id': 'E1'}]

    class Driver:
        def session(self, **_params):
            return nullcontext(Session())

    graph = ContractGraph(Driver(), 'neo4j', 2)
    assert graph.search(GraphShape(template='obligation', role='乙方'), ['v1']) == ['E1']
    with pytest.raises(ValueError):
        GraphShape.model_validate({'template': 'party', 'cypher': 'unregistered'})


def test_manual_graph_retrieval_does_not_call_a_cloud_model():
    class FixedGraph:
        def search(self, shape, versions):
            assert shape.template == 'obligation'
            assert shape.role == '乙方' and versions == ['graph-v1']
            return ['E1', 'foreign-anchor']

    store = TestStore()
    store.rows = [store.rows[0].model_copy(update={'kind': 'contract', 'graph_version': 'graph-v1'})]
    models = ScriptedModels()
    retrieval = Retrieval(store, models, FixedGraph())
    task = Task.model_validate({**TASK, 'kinds': ['contract']})
    result = retrieval.search('graph', [task], {
        'snapshot': 1, 'principal': 'demo', 'contracts': ['test'], 'allow_cloud_embedding': False,
    }, shape=GraphShape(template='obligation', role='乙方'))
    assert result['hits']['I1'] == ['E1']
    assert not models.calls


def test_graph_outage_keeps_text_evidence():
    class UnavailableGraph:
        def search(self, _shape, _versions):
            raise ServiceUnavailable('offline')

    store = TestStore()
    store.rows = [store.rows[0].model_copy(
        update={'kind': 'contract', 'graph_version': 'v1', 'cloud_allowed': True},
    )]
    contract_task = {**TASK, 'semantic': '本合同约定的付款义务', 'kinds': ['contract']}
    contract_claim = claim()
    contract_claim['claims'][0]['kind'] = 'contract'
    models = ScriptedModels(
        query=[INTENT], plan=[{'tasks': [contract_task]}],
        cypher=[{'template': 'obligation'}], judge=[verdict()], answer=[contract_claim],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    graph = Consultation(models, Retrieval(store, models, UnavailableGraph())).build(InMemorySaver())
    result = graph.invoke(
        {'question': '本合同约定的付款义务', 'as_of': '2026-12-05', 'replies': [],
         'scope': {'snapshot': 1, 'principal': 'u', 'contracts': ['test'], 'allow_cloud_embedding': False},
         'clarification_count': 0, 'round_no': 0},
        {'configurable': {'thread_id': 'test-graph-outage'}, 'recursion_limit': 48},
    )
    assert result['batches']['1:graph']['status'] == 'degraded'
    assert result['result']['mode'] == 'answer'
    assert result['result']['sources'][0]['id'] == 'E1'


def test_api_auth_resume_and_revoked_source(monkeypatch):
    graph, _, store, _, _ = setup_graph(
        query=[{**INTENT, 'action': 'clarify', 'questions': ['公司是否已破产？']},
               {**INTENT, 'action': 'clarify', 'questions': ['有哪些债权凭证？']}, INTENT],
        plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    store.account_contracts = lambda owner: [{'document_id': 'support-fixture'}] if owner == 'alice' else []

    @contextmanager
    def factory(_config):
        yield store, graph

    monkeypatch.setattr(api, 'thread_lock', lambda *_: nullcontext())
    settings = Settings(_env_file=None, api_tokens={'alice': 'alice-test', 'bob': 'bob-test'})
    alice, bob = [{'Authorization': f'Bearer {person}-test'} for person in ('alice', 'bob')]
    with TestClient(api.create_app(settings, factory)) as client:
        assert client.get('/').status_code == 200
        assert client.post('/api/consultations', json={'question': '付款义务'}).status_code == 401
        pending = client.post('/api/consultations', headers=alice, json={'question': '付款义务'}).json()
        assert pending['status'] == 'clarification'
        path = '/api/consultations/' + pending['thread_id']
        assert client.get(path, headers=bob).status_code == 404
        first_reply = {'reply': '还不清楚法院是否已受理破产', 'interrupt_id': pending['interrupt_id']}
        next_pending = client.post(path + '/resume', headers=alice, json=first_reply).json()
        assert next_pending['status'] == 'clarification'
        assert next_pending['thread_id'] == pending['thread_id']
        assert next_pending['interrupt_id'] != pending['interrupt_id']
        assert next_pending['questions'] == ['有哪些债权凭证？']
        assert client.post(path + '/resume', headers=alice, json=first_reply).json() == next_pending
        final = client.post(path + '/resume', headers=alice, json={
            'reply': '我有供货合同和签收单', 'interrupt_id': next_pending['interrupt_id'],
            'contracts': ['support-fixture'],
        }).json()
        assert final['mode'] == 'answer' and final['contracts'] == ['support-fixture']
        assert client.get(path + '/sources/E1', headers=alice).status_code == 200
        store.rows = []
        assert client.get(path + '/sources/E1', headers=alice).status_code == 404
        assert client.get(path, headers=alice).json()['mode'] == 'source_only'


@pytest.mark.parametrize('initial_mode', ['partial', 'source_only'])
def test_insufficient_consultation_accepts_new_material_in_same_thread(monkeypatch, initial_mode):
    first_tasks = [TASK, {**PATCH, 'issue_id': 'I2', 'issue': '确认交付凭证'}]
    incomplete = {'issue_id': 'I2', 'status': 'insufficient', 'evidence_ids': [], 'reason': '缺少交付凭证'}
    payment = verdict()['issues'][0] if initial_mode == 'partial' else {**incomplete, 'issue_id': 'I1'}
    initial = {'decision': 'partial' if initial_mode == 'partial' else 'insufficient',
               'issues': [payment, incomplete]}
    new_claim = claim()
    new_claim['claims'][0].update(kind='contract', text='补充合同约定了交付。')
    first_claims = [claim()] if initial_mode == 'partial' else []
    outcomes = [{'items': [{'claim_id': 'C1', 'status': 'supported'}]}] * (len(first_claims) + 1)
    graph, models, store, _, _ = setup_graph(
        query=[INTENT, INTENT],
        plan=[{'tasks': first_tasks}, {'tasks': [{**TASK, 'kinds': ['contract'], 'keywords': '交付'}]}],
        judge=[initial, verdict()], answer=[*first_claims, new_claim], audit=outcomes,
    )
    original_rows = store.rows
    new_row = statute('NEW', '补充合同约定乙方交付。').model_copy(update={
        'document_id': 'added-contract', 'kind': 'contract', 'private': True, 'cloud_allowed': True,
    })
    revision = 1

    def list_evidence(at, principal, contracts, *, anchor_ids=None, kinds=None, private=None):
        rows = [*original_rows, new_row] if at >= 2 and principal == 'alice' and 'added-contract' in contracts else original_rows
        return [row for row in rows if (anchor_ids is None or row.id in anchor_ids)
                and (kinds is None or row.kind in kinds) and (private is None or row.private is private)]

    store.list_evidence = list_evidence
    store.snapshot = lambda: revision
    store.account_contracts = lambda owner: [{'document_id': 'added-contract'}] if owner == 'alice' else []

    @contextmanager
    def factory(_config):
        yield store, graph

    monkeypatch.setattr(api, 'thread_lock', lambda *_: nullcontext())
    settings = Settings(_env_file=None, api_tokens={'alice': 'alice-test', 'bob': 'bob-test'})
    headers = {'Authorization': 'Bearer alice-test'}
    with TestClient(api.create_app(settings, factory), headers=headers) as client:
        first = client.post('/api/consultations', json={'question': '什么时候交付？'}).json()
        assert first['mode'] == initial_mode and first['can_continue'] and first['turn'] == 1
        path = '/api/consultations/' + first['thread_id']
        assert client.post(path + '/continue', json={'turn': 1}).status_code == 422
        assert client.post(path + '/continue', json={'turn': 1, 'focus': '其他问题'}).status_code == 422
        extra = {'turn': 1, 'reply': '我刚补充了交付合同。', 'focus': '确认交付凭证', 'contracts': ['added-contract']}
        assert client.post(path + '/continue', json={**extra, 'contracts': ['other-account']}).status_code == 422
        assert client.post(path + '/continue', headers={'Authorization': 'Bearer bob-test'}, json=extra).status_code == 404
        revision = 2
        second = client.post(path + '/continue', json=extra).json()
        assert second['thread_id'] == first['thread_id'] and second['turn'] == 2
        assert second['mode'] == 'answer' and not second['can_continue']
        assert [row['id'] for row in second['sources']] == ['NEW']
        assert [row['text'] for row in second['claims']] == ['补充合同约定了交付。']
        query = [data for node, data in models.calls if node == 'query'][-1]
        assert query['question'] == '什么时候交付？' and query['replies'] == ['我刚补充了交付合同。']
        assert query['followup']['focus'] == '确认交付凭证'
        assert client.post(path + '/continue', json=extra).json() == second
        ended = client.post(path + '/end', json={'turn': 2}).json()
        assert ended['status'] == 'ended' and ended['claims'] == second['claims']
        assert client.get(path).json() == ended
        assert client.post(path + '/continue', json={**extra, 'turn': 2}).json() == ended
        assert client.get(path + '/sources/NEW').status_code == 200


def test_pending_clarification_can_end_without_running_models_again(monkeypatch):
    graph, models, store, _, _ = setup_graph(query=[{**INTENT, 'action': 'clarify', 'questions': ['有合同吗？']}])

    @contextmanager
    def factory(_config):
        yield store, graph

    monkeypatch.setattr(api, 'thread_lock', lambda *_: nullcontext())
    settings = Settings(_env_file=None, api_tokens={'alice': 'test-key'})
    with TestClient(api.create_app(settings, factory), headers={'Authorization': 'Bearer test-key'}) as client:
        pending = client.post('/api/consultations', json={'question': '如何维权？'}).json()
        path = '/api/consultations/' + pending['thread_id']
        ended = client.post(path + '/end', json={'turn': 1}).json()
        assert ended['status'] == 'ended' and client.get(path).json() == ended
        assert client.post(path + '/resume', json={'interrupt_id': pending['interrupt_id'], 'reply': '有合同'}).json() == ended
        assert [node for node, _ in models.calls] == ['query']


def test_reference_to_unlinked_contract_surfaces_selection_instead_of_clause_gap(monkeypatch):
    contract_issue = {**TASK, 'issue_id': 'I2', 'issue': '合同有没有优先受偿约定？', 'kinds': ['contract']}
    graph, models, store, _, _ = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK, contract_issue]}],
        judge=[verdict()], answer=[claim()], audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    store.account_contracts = lambda owner: []

    @contextmanager
    def factory(_config):
        yield store, graph

    monkeypatch.setattr(api, 'thread_lock', lambda *_: nullcontext())
    settings = Settings(_env_file=None, api_tokens={'alice': 'test-key'})
    question = '超市被法院受理破产，结合这份合同怎么维权？'
    with TestClient(api.create_app(settings, factory), headers={'Authorization': 'Bearer test-key'}) as client:
        assert client.post('/api/consultations', json={'question': question, 'contracts': ['gone']}).status_code == 422
        result = client.post('/api/consultations', json={'question': question}).json()
        assert result['mode'] == 'partial' and result['can_continue'] and result['needs_contract']
        assert result['contracts'] == [] and result['gaps'] == []
        payload = next(data for node, data in models.calls if node == 'judge')
        assert set(payload['issues']) == {'I1'}

        # A saved result from before the fix may still contain the old contract-only task.
        saved = api.graph_config(UUID(result['thread_id']))
        state = graph.get_state(saved).values
        graph.update_state(saved, {'issues': {**state['issues'], 'I2': contract_issue},
                                  'result': {**state['result'], 'gaps': [contract_issue['issue']]}}, as_node='render')
        reopened = client.get('/api/consultations/' + result['thread_id']).json()
        assert reopened['needs_contract'] and reopened['gaps'] == []
        ended = client.post('/api/consultations/' + result['thread_id'] + '/end', json={'turn': 1}).json()
        assert ended['status'] == 'ended' and ended['needs_contract'] and not ended['can_continue']
        assert ended['gaps'] == []


def test_workspace_import_owns_uploaded_document_and_job():
    store = TestStore()
    published = []

    def publish(doc, vectors, graph):
        published.append((doc, vectors, graph))
        return 'version-id'

    store.publish = publish
    models = ScriptedModels()
    retrieval = Retrieval(store, models, None)

    @contextmanager
    def factory(_config):
        yield store, None, retrieval

    settings = Settings(_env_file=None, api_tokens={'alice': 'alice-test', 'bob': 'bob-test'})
    auth = {'Authorization': 'Bearer alice-test'}
    with TestClient(api.create_app(settings, factory)) as client:
        for path in ('/documents', '/ingest', '/retrieval', '/consultation', '/assets/workspace.js'):
            assert client.get(path).status_code == 200
        assert client.get('/api/workspace/session').status_code == 401
        submission = client.post('/api/workspace/imports', headers=auth, json={
            'documents': [{'document_id': 'demo-import', 'title': '虚构合同', 'version': 'v1',
                           'kind': 'contract', 'owner': 'bob', 'cloud_allowed': True,
                           'anchors': [{'locator': '第一条', 'text': '乙方交付。'}]}],
            'text_only': True,
        })
        assert submission.status_code == 202
        path = '/api/workspace/imports/' + submission.json()['id']
        assert client.get(path, headers={'Authorization': 'Bearer bob-test'}).status_code == 404
        for _ in range(30):
            job = client.get(path, headers=auth).json()
            if job['state'] == 'complete':
                break
            time.sleep(.02)
        assert job['items'][0]['version_id'] == 'version-id'
        assert published[0][0].owner == 'alice'
        assert not published[0][0].cloud_allowed


def test_keyword_index_reuse_respects_the_visible_anchors(monkeypatch):
    import legal_agent.retrieval as module

    real = module.BM25Okapi
    builds = []

    def count_build(tokens, **options):
        builds.append(len(tokens))
        return real(tokens, **options)

    monkeypatch.setattr(module, 'BM25Okapi', count_build)
    store = TestStore()
    retrieval = Retrieval(store, ScriptedModels(), None)
    task = Task.model_validate(TASK)
    assert retrieval._bm25(task, store.rows) == retrieval._bm25(task, store.rows)
    assert set(retrieval._bm25(task, store.rows[:1])) <= {store.rows[0].id}
    assert builds == [2, 1]


def test_private_statute_without_consent_stays_out_of_cloud_judgment():
    local = statute('E1', '只允许本地检索。').model_copy(update={'private': True})
    public = statute('E2', '可供线上审查的公开条文。')
    today = date(2026, 12, 5)
    result = evidence_for_judge(
        [local, public], {'I1': ['E1', 'E2']}, {'I1': Task.model_validate(TASK)},
        Intent.model_validate(INTENT), today, 30,
    )
    assert [item['id'] for item in result['I1']] == ['E2']


def test_fast_bm25_postings_match_bm25okapi_ranking_on_large_corpus():
    rows = [
        statute(f'doc-{i:03}', f'合同纠纷处理规范第{i}项，关于违约金和诉讼时效的一般条款。' if i % 7 == 0
                else f'普通行政备案说明第{i}项。', f'第{i + 1}条')
        for i in range(120)
    ]
    rows[83] = statute('doc-083', '劳动者违反竞业限制约定的，应当按照约定向用人单位支付违约金。', '第八十四条')
    store = TestStore()
    store.rows = rows
    retrieval = Retrieval(store, ScriptedModels(), None)
    task = Task.model_validate({**TASK, 'keywords': '竞业限制 违约金 诉讼时效'})
    fast_hits = retrieval._bm25(task, rows)
    index = retrieval._keyword_indexes[tuple(row.id for row in rows)]
    query = tokenize(task.keywords)
    scores = index.get_scores(query)
    terms = set(query)
    expected = [rows[i].id for i in np.argsort(-scores, kind='stable') if terms.intersection(index.doc_freqs[i])][:24]
    assert fast_hits == expected
    assert fast_hits[0] == 'doc-083'


def test_models_embedding_cache_audit_routing_and_dynamic_local_ctx():
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append((request.url.host, request.url.path, body))
        if request.url.path == '/api/embed':
            return httpx.Response(200, json={'embeddings': [[float(i + 1)] * 1024 for i in range(len(body['input']))]})
        if request.url.path == '/api/chat':
            return httpx.Response(200, json={'message': {'content': json.dumps(INTENT)}})
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(INTENT)}}]})

    cfg = Settings(
        _env_file=None, zhipu_api_key='z', siliconflow_api_key='s',
        audit_provider='zhipu', audit_model='glm-4.7-flash',
        ollama_fallback_model='qwen3:8b', ollama_keep_alive='15m', embed_cache_size=16,
    )
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        models = Models(cfg, client)
        first = models.embed(['甲', '乙'], 'local')
        second = models.embed(['乙', '甲', '丙'], 'local')
        assert second[0] == first[1] and second[1] == first[0]
        assert requests[0][2]['input'] == ['甲', '乙'] and requests[0][2]['keep_alive'] == '15m'
        assert requests[1][2]['input'] == ['丙']

        models.complete('audit', '审查提示', {'x': 1}, Intent)
        assert requests[2][0] == 'open.bigmodel.cn' and requests[2][2]['model'] == 'glm-4.7-flash'

        models.complete('extract', '抽取', {'x': 1}, Intent)
        assert requests[3][1] == '/api/chat'
        assert 4096 <= requests[3][2]['options']['num_ctx'] <= 8192
        assert requests[3][2]['keep_alive'] == '15m'


def test_cross_reference_supplement_prioritizes_referenced_article(monkeypatch):
    top = statute('a-10', '违反本法第九条规定或者依照前条规定处理的，承担相应责任。', '第十条')
    prev = statute('a-09', '当事人应当遵守第九条规定的禁止事项。', '第九条')
    other = statute('a-11', '其他一般规定。', '第十一条')
    store = TestStore()
    retrieval = Retrieval(store, ScriptedModels(), None)
    monkeypatch.setattr(store, 'vector_search', lambda *_args: ['a-11', 'a-09'], raising=False)
    task = Task.model_validate(TASK)
    evidence = {item.id: item for item in (top, prev, other)}
    hits = retrieval.supplement_statutes(1, task, ('local:bge-m3', [0.1], True), ['a-10'], [], evidence)
    assert hits[0] == 'a-09'


def test_tolerant_alias_normalized_assumptions_and_multi_issue_sections():
    t1 = {**TASK, 'issue_id': 'I1', 'issue': '责任主体与赔偿范围', 'keywords': '付款'}
    t2 = {**TASK, 'issue_id': 'I2', 'issue': '维权途径与时效', 'keywords': '履行期限'}
    judged = {
        'decision': 'pass',
        'issues': [
            {'issue_id': 'I1', 'status': 'conditional', 'evidence_ids': ['[E1]'], 'reason': 'ok',
             'assumptions': ['以合同有效且未超过履行期为前提']},
            {'issue_id': 'I2', 'status': 'supported', 'evidence_ids': ['E2'], 'reason': 'ok', 'assumptions': []},
        ],
    }
    draft = {'claims': [
        {'id': 'C1', 'issue_id': 'I1', 'kind': 'application', 'text': '按约定需承担违约责任。',
         'evidence_ids': ['[E1]'], 'fact_keys': [], 'assumptions': ['以合同有效且未超过履行期为前提。']},
        {'id': 'C2', 'issue_id': 'I2', 'kind': 'rule', 'text': '可在法定时效内主张权利。',
         'evidence_ids': ['E2'], 'fact_keys': [], 'assumptions': []},
    ]}
    audit_resp = {'items': [
        {'claim_id': 'C1', 'status': 'supported'},
        {'claim_id': 'C2', 'status': 'supported'},
    ], 'coverage': [
        {'issue_id': 'I1', 'points': [{'point': '违约责任', 'evidence_id': '[E1]', 'claim_ids': ['C1']}]},
        {'issue_id': 'I2', 'points': [{'point': '维权时效', 'evidence_id': 'E2', 'claim_ids': ['C2']}]},
    ]}
    graph, _, store, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [t1, t2]}], judge=[judged], answer=[draft], audit=[audit_resp],
    )
    anchor_queries = 0
    original_list = store.list_evidence

    def tracked_list(*args, **kwargs):
        nonlocal anchor_queries
        if kwargs.get('anchor_ids') is not None:
            anchor_queries += 1
        return original_list(*args, **kwargs)

    store.list_evidence = tracked_list
    result = graph.invoke(start, config, context=ConsultationRun())['result']
    assert result['mode'] == 'answer'
    assert [section['title'] for section in result['sections']] == ['责任主体与赔偿范围', '维权途径与时效']
    assert anchor_queries == 0


def test_parse_coerces_judgment_decision_synonym_and_dateless_event_date():
    raw = json.dumps({
        'decision': 'supported',
        'issues': [{'issue_id': 'I1', 'status': 'supported', 'evidence_ids': ['E1'], 'reason': 'ok',
                    'missing_fact': None, 'missing_authority': None, 'assumptions': None,
                    'answer_points': [{'point': '短', 'evidence_id': 'E1', 'excerpt': '太短'},
                                      {'point': '有效要点', 'evidence_id': 'E1', 'excerpt': '这是一段长度足够的有效法条摘录原文。'}]}],
        'gaps': None, 'conflicts': None, 'patches': None, 'questions': None,
    }, ensure_ascii=False)
    parsed = Models._parse('judge', raw, Judgment)
    assert parsed.decision == 'pass'
    assert len(parsed.issues[0].answer_points) == 1

    # A small model echoing as_of into event_date on a dateless general rule question must not break statute_coverage.
    title, locator = statute_coverage.OVERDUE_INTEREST
    article = ('第二十八条 民间借贷出借人与借款人既约定了逾期利率，又约定了违约金或者其他费用，'
               '逾期利率有约定的从其约定，但是以不超过合同成立时一年期贷款市场报价利率四倍为限。'
               '既未约定借期内利率，也未约定逾期利率，自逾期还款之日起参照当时一年期贷款市场报价利率标准计算。'
               '约定了借期内利率但是未约定逾期利率，自逾期还款之日起按照借期内利率计算。')
    graph, _, store, config, start = setup_graph(
        query=[{**INTENT, 'event_date': '2026-12-05'}],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    store.rows = [statute('E1', article, locator).model_copy(update={'title': title})]
    res = graph.invoke({**start, 'question': '民间借贷中，逾期利息能否主张？如何计算逾期利息？'}, config)['result']
    assert res['mode'] == 'answer'


def test_hyde_retrieval_expands_statutes_caches_and_degrades_safely(monkeypatch):
    store = TestStore()
    store.rows = [
        statute('A1', '一般教育管理规定。', '第一条').model_copy(update={'title': '教育管理条例'}),
        statute('A2', '任何组织或者个人不得以干涉、盗用、假冒等方式侵害他人的姓名权或者名称权。', '第一千零一十四条')
        .model_copy(update={'title': '中华人民共和国民法典'}),
    ]
    models = ScriptedModels(hyde=[{
        'laws': ['中华人民共和国民法典'],
        'concepts': '姓名权 盗用 假冒 侵害姓名权',
        'hyde_article': '任何组织或者个人不得以盗用、假冒等方式侵害他人的姓名权。',
    }])
    models.settings.enable_hyde_retrieval = True
    retrieval = Retrieval(store, models, None)
    task = Task.model_validate({**TASK, 'issue': '顶替他人入学承担什么责任', 'semantic': '顶替他人入学承担什么责任', 'keywords': '顶替 入学 责任'})
    scope = {'snapshot': 1, 'principal': '', 'contracts': [], 'allow_cloud_embedding': False}
    bm = retrieval.search('bm25', [task], scope, store.rows, original_query=task.semantic)
    assert bm['hyde_hits']['I1'][0][0] == 'A2'
    assert bm['hyde_laws']['I1'] == ['中华人民共和国民法典']
    # Second call for the same query hits LRU cache and makes no extra LLM call.
    retrieval.search('bm25', [task], scope, store.rows, original_query=task.semantic)
    assert sum(1 for role, _ in models.calls if role == 'hyde') == 1
    # Graceful fallback when HyDE model is unavailable.
    def fail_hyde(role, *args, **kwargs):
        raise ModelUnavailable('timeout')
    monkeypatch.setattr(models, 'complete', fail_hyde)
    assert retrieval.expand_hyde('另一个全新问题') is None


def test_deepseek_provider_routes_official_api_for_chat_and_reasoner():
    received = []

    def handle(request):
        received.append((request.url.host, request.headers.get('authorization'), json.loads(request.content)))
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(INTENT)}}]})

    cfg = Settings(
        _env_file=None, deepseek_api_key='ds-secret',
        light_provider='deepseek', light_model='deepseek-chat',
        answer_provider='deepseek', answer_model='deepseek-chat',
        judge_provider='deepseek', judge_model='deepseek-reasoner',
        audit_provider='deepseek', audit_model='deepseek-chat',
    )
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        models = Models(cfg, client)
        models.complete('query', '意图', {'q': 'a'}, Intent)
        models.complete('judge', '审查', {'q': 'a'}, Intent)
        models.complete('audit', '复核', {'q': 'a'}, Intent)
    assert [host for host, _, _ in received] == ['api.deepseek.com'] * 3
    assert all(auth == 'Bearer ds-secret' for _, auth, _ in received)
    assert received[0][2]['model'] == 'deepseek-chat'
    assert received[0][2]['response_format'] == {'type': 'json_object'}
    assert received[0][2]['temperature'] == 0.1
    assert 'thinking' not in received[0][2]
    assert received[1][2]['model'] == 'deepseek-reasoner'
    assert 'temperature' not in received[1][2]
    assert received[1][2]['max_tokens'] >= 4096
    assert received[2][2]['model'] == 'deepseek-chat'
    assert received[2][2]['temperature'] == 0


def test_store_setup_disables_statement_timeout_for_ddl():
    from legal_agent.store import Store

    executed = []
    in_tx = []

    class FakeConn:
        def __init__(self):
            self.active = False

        @contextmanager
        def transaction(self):
            self.active = True
            try:
                yield
            finally:
                self.active = False

        def execute(self, sql):
            in_tx.append(self.active)
            executed.append(sql)

    class FakePool:
        @contextmanager
        def connection(self):
            yield FakeConn()

    Store(FakePool()).setup()
    assert executed[0] == 'SET LOCAL statement_timeout = 0'
    assert 'source_vector_embedding_hnsw_idx' in executed[1]
    assert in_tx == [True, True]


def test_unified_triage_reuses_tasks_without_second_plan_call():
    graph, models, _, config, start = setup_graph(
        triage=[{**INTENT, 'tasks': [TASK]}],
        judge=[verdict()],
        answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    models.settings.enable_unified_triage = True
    state = graph.invoke(start, config)
    called_roles = [role for role, _ in models.calls]
    assert 'triage' in called_roles
    assert 'plan' not in called_roles
    assert state['result']['mode'] == 'answer'
    assert state['result']['claims'][0]['evidence_ids'] == ['E1']


def test_advisory_report_generation_and_hallucination_guard():
    graph, models, store, config, start = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    models.settings.enable_advisory_report = True
    drafts = iter([
        '## 一、核心结论\n\n> 第一项资料涉及付款 [1]。[99]\n\n| 要件 | 说明 |\n| :--- | :--- |\n| 付款 | 核验通过 |\n',
        '## 一、核心结论\n\n引用未核实案例（2023）粤0103民初20011号，判决赔偿金 26,706 元。[1]\n',
    ])
    models.complete_text = lambda role, _prompt, _payload: next(drafts)

    first = graph.invoke(start, config)['result']
    assert 'report_markdown' in first
    assert '[1]' in first['report_markdown']
    assert '[99]' not in first['report_markdown']

    second_cfg = {'configurable': {'thread_id': 'test-advisory-hallucination'}, 'recursion_limit': 48}
    graph2, models2, _, _, _ = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    models2.settings.enable_advisory_report = True
    models2.complete_text = lambda role, _prompt, _payload: next(drafts)
    second = graph2.invoke(start, second_cfg)['result']
    assert 'report_markdown' not in second
    assert second['mode'] == 'answer'

    # Case numbers genuinely present in verified sources pass sanitization.
    case_ev = Evidence(
        id='C_REF', version_id='v1', document_id='case1', version='v1',
        title='（2023）粤0103民初20011号民事判决书', kind='case',
        jurisdiction='CN_MAINLAND', region='广东', authority='法院',
        official_url='https://wenshu.court.gov.cn/', verified_on=date(2026, 12, 5),
        cloud_allowed=True, anchor=Anchor(locator='裁判结果', text='判决赔偿金 26,706 元。'),
        text_hash=digest('判决赔偿金 26,706 元。'),
    )
    valid = sanitize_advisory_report(
        '## 二、类案参考\n\n| 案例 | 裁判观点 |\n| :--- | :--- |\n| （2023）粤0103民初20011号 | 违法解除赔偿 [1] |\n',
        [{'id': 'C_REF', 'title': case_ev.title, 'locator': '裁判结果', 'kind': 'case'}],
        {'C_REF': case_ev},
    )
    assert valid is not None and '（2023）粤0103民初20011号' in valid


def test_advisory_blueprint_selects_domain_playbooks():
    dismissal = advisory_blueprint('公司以工作表现不符合要求辞退我，是否合法？')
    contract = advisory_blueprint('对方逾期未付货款构成违约吗？')
    tort = advisory_blueprint('网购商品存在质量缺陷致人损害，能主张什么赔偿？')
    general = advisory_blueprint('帮我分析一下这个法律概念。')
    assert '绩效解除答复' in dismissal and '严禁编造案号或金额' in dismissal
    assert '合同与债务' in contract
    assert '侵权与消费者权益' in tort
    assert '法律咨询' in general


def test_revoked_contract_strips_advisory_report(monkeypatch):
    graph, models, store, _, _ = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    models.settings.enable_advisory_report = True
    models.complete_text = lambda *_args: (
        '## 一、核心结论与法律依据\n\n> 第一项资料涉及付款义务约定 [1]。\n\n'
        '结合现有资料，您可依据上述已核验条款主张相应付款权利 [1]。'
    )

    @contextmanager
    def factory(_config):
        yield store, graph

    monkeypatch.setattr(api, 'thread_lock', lambda *_: nullcontext())
    settings = Settings(_env_file=None, api_tokens={'alice': 'alice-test'})
    headers = {'Authorization': 'Bearer alice-test'}
    with TestClient(api.create_app(settings, factory)) as client:
        res = client.post('/api/consultations', headers=headers, json={'question': '付款义务'}).json()
        assert 'report_markdown' in res
        store.rows = []
        revoked = client.get('/api/consultations/' + res['thread_id'], headers=headers).json()
        assert revoked['mode'] == 'source_only'
        assert 'report_markdown' not in revoked


def test_consultation_stream_emits_stage_and_done_events(monkeypatch):
    graph, models, store, _, _ = setup_graph(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    models.settings.enable_advisory_report = True
    models.complete_text = lambda *_args: (
        '## 一、核心结论与法律依据\n\n> 第一项资料涉及付款义务约定 [1]。\n\n'
        '结合现有资料，您可依据上述已核验条款主张相应付款权利 [1]。'
    )

    @contextmanager
    def factory(_config):
        yield store, graph

    monkeypatch.setattr(api, 'thread_lock', lambda *_: nullcontext())
    settings = Settings(_env_file=None, api_tokens={'alice': 'alice-test'})
    headers = {'Authorization': 'Bearer alice-test'}
    with TestClient(api.create_app(settings, factory)) as client:
        with client.stream('POST', '/api/consultations/stream', headers=headers,
                           json={'question': '付款义务'}) as response:
            assert response.status_code == 200
            assert 'text/event-stream' in response.headers['content-type']
            body = ''.join(response.iter_text())
        assert 'event: stage' in body
        assert 'event: done' in body
        done_line = [line for line in body.splitlines() if line.startswith('data:')][-1]
        done_payload = json.loads(done_line.removeprefix('data:').strip())
        assert done_payload['mode'] == 'answer'
        assert 'report_markdown' in done_payload
