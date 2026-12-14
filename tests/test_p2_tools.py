from contextlib import contextmanager
from datetime import date
import json
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient

import legal_agent.api as api
from legal_agent.case_search import CaseSearchService
from legal_agent.config import Settings
from legal_agent.document_drafting import DOC_TEMPLATES, draft_legal_document, suggest_counselor_actions
from legal_agent.domain import Anchor, Evidence, TriagePlan
from legal_agent.legal_tools import calculate_labor_compensation
from legal_agent.models import Models
from legal_agent.skill_guidance import advisory_blueprint, is_general_rule_consultation
from legal_agent.store import digest
from legal_agent.workflow import sanitize_advisory_report


def test_draft_legal_document_all_templates_preserve_placeholders():
    calc = calculate_labor_compensation(monthly_salary=12000, years=2, months=8, mode='illegal_2n')
    for doc_type, meta in DOC_TEMPLATES.items():
        res = draft_legal_document(
            doc_type=doc_type,
            applicant='张某某',
            respondent='示例科技有限公司',
            facts='2023年入职，公司未告知考核标准即通知违法解除。',
            calculations=[calc],
            sources=[{'id': 's1', 'title': '劳动合同法', 'locator': '第四十条'}],
            verified_claims=[{'text': '用人单位未履行培训或调岗程序直接解除构成违法解除。'}],
            use_llm=False,
        )
        assert res['doc_type'] == doc_type
        assert res['title'] == meta['title']
        assert res['generated_by'] == 'template'
        assert '72,000.00' in res['markdown']
        assert '张某某' in res['markdown']
        assert '示例科技有限公司' in res['markdown']
        if doc_type != 'negotiation_outline':
            assert '[待填写：' in res['markdown']
        assert '正式提交前建议由执业律师复核' in res['disclaimer']

    blank_neg = draft_legal_document(doc_type='negotiation_outline', use_llm=False)
    assert '[待填写：' in blank_neg['markdown']


def test_draft_legal_document_llm_polished_and_hallucination_guard():
    class CleanModels:
        def complete_text(self, role, system, payload):
            assert role == 'advisory'
            return (
                '# 民事起诉状\n\n'
                '- **原告**：王某，[待填写：身份证号]\n'
                '- **被告**：某商贸公司\n\n'
                '## 诉讼请求\n\n'
                '1. 判令被告支付欠款 100,000.00 元。\n\n'
                '## 事实与理由\n\n'
                '被告逾期未付款，应当承担违约责任。'
            )

    clean = draft_legal_document(
        doc_type='civil_complaint',
        applicant='王某',
        respondent='某商贸公司',
        facts='借款10万元逾期未还。',
        amount_yuan=100000,
        models=CleanModels(),
        use_llm=True,
    )
    assert clean['generated_by'] == 'llm'
    assert '判令被告支付欠款 100,000.00 元' in clean['markdown']

    class HallucinatingModels:
        def complete_text(self, role, system, payload):
            return (
                '# 民事起诉状\n\n'
                '参照最高院（2024）京0105民初99999号判决，被告应全额赔付。'
                '原告要求判令被告偿还本金及利息共计 100,000.00 元。'
            )

    guarded = draft_legal_document(
        doc_type='civil_complaint',
        applicant='王某',
        respondent='某商贸公司',
        facts='借款10万元逾期未还。',
        amount_yuan=100000,
        models=HallucinatingModels(),
        use_llm=True,
    )
    assert guarded['generated_by'] == 'template'
    assert '99999号' not in guarded['markdown']


def test_suggest_counselor_actions_domain_routing():
    labor_actions = suggest_counselor_actions('公司以不能胜任工作辞退我，未培训调岗', 'answer')
    assert any(a.get('doc_type') == 'labor_arbitration' for a in labor_actions)
    assert any(a.get('tool') == 'labor_compensation' for a in labor_actions)

    debt_actions = suggest_counselor_actions('欠款20万元逾期未付怎么催告和起诉', 'answer')
    assert any(a.get('doc_type') == 'lawyer_letter' for a in debt_actions)
    assert any(a.get('tool') == 'overdue_interest' for a in debt_actions)


def test_tools_api_routes_and_calculators():
    @contextmanager
    def fake_factory(_config):
        store = SimpleNamespace(snapshot=lambda: 1, owns_thread=lambda *_: False)
        graph = SimpleNamespace()
        yield store, graph

    settings = Settings(_env_file=None, api_tokens={'alice': 'alice-key'})
    headers = {'Authorization': 'Bearer alice-key'}
    with TestClient(api.create_app(settings, fake_factory)) as client:
        page = client.get('/tools')
        assert page.status_code == 200
        assert 'data-page="tools"' in page.text
        assert '办案工具箱' in page.text

        assert client.get('/api/tools/templates').status_code == 401
        tpl = client.get('/api/tools/templates', headers=headers)
        assert tpl.status_code == 200
        assert len(tpl.json()['templates']) == 4

        assert client.post('/api/tools/calculate', json={'tool': 'litigation_fee', 'amount_yuan': 100000}).status_code == 401

        labor = client.post('/api/tools/calculate', headers=headers, json={
            'tool': 'labor_compensation', 'monthly_salary': 12000, 'years': 2, 'months': 8, 'mode': 'illegal_2n',
        })
        assert labor.status_code == 200
        assert labor.json()['results']['total_yuan'] == 72000.0

        fee = client.post('/api/tools/calculate', headers=headers, json={
            'tool': 'litigation_fee', 'amount_yuan': 100000,
        })
        assert fee.status_code == 200
        assert fee.json()['results']['standard_fee_yuan'] == 2300.0

        interest = client.post('/api/tools/calculate', headers=headers, json={
            'tool': 'overdue_interest', 'principal': 100000, 'days': 365, 'annual_rate_pct': 24, 'lpr_pct': 3.1,
        })
        assert interest.status_code == 200
        assert interest.json()['results']['exceeds_4x_lpr'] is True

        deadline = client.post('/api/tools/calculate', headers=headers, json={
            'tool': 'legal_deadline', 'event_date': '2026-01-10', 'deadline_type': 'labor_arbitration_1y', 'as_of': '2026-06-01',
        })
        assert deadline.status_code == 200
        assert deadline.json()['results']['deadline_date'] == '2027-01-10'

        bad = client.post('/api/tools/calculate', headers=headers, json={'tool': 'labor_compensation'})
        assert bad.status_code == 422


def test_tools_api_draft_document_thread_binding_and_revoked_contract_isolation():
    thread_id = uuid4()
    statute_ev = Evidence(
        id='S1', version_id='labor-law-v1', document_id='labor-law', title='中华人民共和国劳动合同法',
        version='2012', kind='statute', jurisdiction='CN', region='全国', authority='全国人大常委会',
        official_url='https://flk.npc.gov.cn', verified_on='2026-01-01',
        private=False, cloud_allowed=True, text_hash='h1',
        anchor=Anchor(locator='第八十七条', text='用人单位违反本法规定解除或者终止劳动合同的，应当依照规定支付赔偿金。'),
    )
    contract_ev = Evidence(
        id='C_SECRET', version_id='secret-v1', document_id='secret-contract', title='高管保密赔偿补充协议',
        version='v1', kind='contract', jurisdiction='CN', region='全国', authority='双方签署',
        official_url=None, verified_on=None,
        private=True, cloud_allowed=False, text_hash='h2',
        anchor=Anchor(locator='第五条', text='保密违约金为秘密条款金额888888元。'),
    )
    visible_rows = {'S1': statute_ev, 'C_SECRET': contract_ev}

    class StubStore:
        def snapshot(self):
            return 1

        def owns_thread(self, tid, owner):
            return str(tid) == str(thread_id) and owner == 'alice'

        def list_evidence(self, _snapshot, _principal, _contracts, *, anchor_ids=None):
            return [visible_rows[k] for k in (anchor_ids or []) if k in visible_rows]

    calc = calculate_labor_compensation(monthly_salary=12000, years=2, months=8, mode='illegal_2n')
    state_values = {
        'scope': {'snapshot': 1, 'principal': 'alice', 'contracts': ['secret-contract']},
        'question': '月工资12000元工作2年8个月被违法辞退，怎么维权？',
        'replies': [],
        'result': {
            'claims': [
                {'id': 'CL1', 'text': '可依法主张二倍赔偿金72,000元。', 'evidence_ids': ['S1']},
                {'id': 'CL2', 'text': '依保密补充协议另有秘密违约金888888元。', 'evidence_ids': ['C_SECRET']},
            ],
            'sources': [
                {'id': 'S1', 'title': '中华人民共和国劳动合同法', 'locator': '第八十七条', 'kind': 'statute'},
                {'id': 'C_SECRET', 'title': '高管保密赔偿补充协议', 'locator': '第五条', 'kind': 'contract'},
            ],
            'calculations': [calc],
        },
    }

    class StubGraph:
        def get_state(self, _config):
            return SimpleNamespace(values=state_values)

    @contextmanager
    def fake_factory(_config):
        yield StubStore(), StubGraph()

    settings = Settings(_env_file=None, api_tokens={'alice': 'alice-key', 'bob': 'bob-key'})
    alice = {'Authorization': 'Bearer alice-key'}
    bob = {'Authorization': 'Bearer bob-key'}
    with TestClient(api.create_app(settings, fake_factory)) as client:
        # Non-owner cannot draft from Alice's thread
        assert client.post('/api/tools/draft-document', headers=bob, json={
            'doc_type': 'labor_arbitration', 'thread_id': str(thread_id), 'use_llm': False,
        }).status_code == 404

        # Owner gets verified claims, sources, and calculated 72,000.00
        ok = client.post('/api/tools/draft-document', headers=alice, json={
            'doc_type': 'labor_arbitration', 'thread_id': str(thread_id), 'use_llm': False,
        })
        assert ok.status_code == 200
        md = ok.json()['markdown']
        assert '72,000.00' in md
        assert '中华人民共和国劳动合同法第八十七条' in md
        assert '高管保密赔偿补充协议第五条' in md

        # Simulate revoking the private contract: subsequent document draft MUST NOT leak contract or dependent claim
        visible_rows.pop('C_SECRET')
        revoked = client.post('/api/tools/draft-document', headers=alice, json={
            'doc_type': 'labor_arbitration', 'thread_id': str(thread_id), 'use_llm': False,
        })
        assert revoked.status_code == 200
        revoked_md = revoked.json()['markdown']
        assert '中华人民共和国劳动合同法第八十七条' in revoked_md
        assert '高管保密赔偿补充协议' not in revoked_md
        assert '888888' not in revoked_md


def test_case_search_similarity_and_domain_specificity_gate():
    class ScoredStore:
        def __init__(self, rows):
            self.rows = rows

        def snapshot(self):
            return 1

        def list_evidence(self, _rev, _p, _c, *, kinds=None):
            return [r for r in self.rows if kinds is None or r.kind in kinds]

        def vector_search_scored(self, _rev, _enc, _vec, _allowed, _limit):
            # Weak cross-domain case (0.48 with only generic word "合同/解除") vs strong travel case (0.64).
            return [('C_WEAK', 0.48), ('C_STRONG', 0.64)]

    class StubModels:
        settings = Settings(_env_file=None)

        def embed_queries(self, texts, _enc):
            return [[0.5] * 1024 for _ in texts]

        def encoder_key(self, enc):
            return f'{enc}:test'

    rows = [
        Evidence(
            id='C_WEAK', version_id='v1', document_id='case-67', title='指导案例67号：股权转让纠纷案',
            version='2016', kind='case', jurisdiction='CN_MAINLAND', region='全国', authority='最高法',
            official_url='https://www.court.gov.cn/1', verified_on=date(2026, 1, 1), cloud_allowed=True,
            anchor=Anchor(locator='裁判要点', text='分期支付股权转让款违约时合同解除限制。'),
            text_hash=digest('分期支付股权转让款违约时合同解除限制。'),
        ),
        Evidence(
            id='C_STRONG', version_id='v2', document_id='case-111', title='指导案例111号：旅游合同违约案',
            version='2019', kind='case', jurisdiction='CN_MAINLAND', region='全国', authority='最高法',
            official_url='https://www.court.gov.cn/2', verified_on=date(2026, 1, 1), cloud_allowed=True,
            anchor=Anchor(locator='裁判要点', text='旅行社与旅游者解除旅游合同后的费用退还标准。'),
            text_hash=digest('旅行社与旅游者解除旅游合同后的费用退还标准。'),
        ),
    ]
    hits = CaseSearchService(ScoredStore(rows), StubModels()).search('旅行社在哪些情况下可以解除合同？', limit=3)
    assert [item.id for item in hits] == ['C_STRONG']


def test_models_parse_coerces_8b_triage_plan_output():
    raw = json.dumps({
        'action': 'plan',
        'tasks': [{
            'request_span': '用人单位违反劳动法规定不与劳动者订立无固定期限劳动合同',
            'I1': '用人单位未依法订立无固定期限劳动合同的责任',
            'kinds': ['statute'],
            'semantic': '不订立无固定期限劳动合同的二倍工资责任',
            'keywords': ['劳动合同法', '无固定期限劳动合同', '二倍工资'],
            'exact_ref': None,
            'law_refs': ['劳动法', ['中华人民共和国劳动合同法', '第十四条']],
            'rule_only': False,
        }],
        'followup': {'focus': '不订立无固定期限劳动合同责任', 'previous_gaps': []},
        'remaining_clarifications': 2,
    }, ensure_ascii=False)
    parsed = Models._parse('triage', raw, TriagePlan)
    assert parsed.action == 'plan'
    assert parsed.jurisdiction == 'CN_MAINLAND'
    assert parsed.goal == '不订立无固定期限劳动合同责任'
    assert len(parsed.tasks) == 1
    assert parsed.tasks[0].issue_id == 'I1'
    assert parsed.tasks[0].issue == '用人单位未依法订立无固定期限劳动合同的责任'
    assert parsed.tasks[0].keywords == '劳动合同法 无固定期限劳动合同 二倍工资'
    assert parsed.tasks[0].law_refs == [('中华人民共和国劳动合同法', '第十四条')]


def test_sanitize_advisory_report_cleans_headers_repealed_laws_and_ungrounded_articles():
    ev = Evidence(
        id='S1', version_id='civil-v1', document_id='civil', title='中华人民共和国民法典',
        version='2020', kind='statute', jurisdiction='CN_MAINLAND', region='全国', authority='全国人大',
        official_url='https://flk.npc.gov.cn', verified_on=date(2026, 1, 1), cloud_allowed=True,
        anchor=Anchor(locator='第一千零二十五条', text='行为人为公共利益实施新闻报道影响他人名誉的，不承担民事责任。'),
        text_hash=digest('行为人为公共利益实施新闻报道影响他人名誉的，不承担民事责任。'),
    )
    sources = [{'id': 'S1', 'title': '中华人民共和国民法典', 'locator': '第一千零二十五条', 'kind': 'statute'}]
    corpus = {'S1': ev}

    # Table-header-as-heading removed + abbreviated Arabic article preserved + unverified extra article scrubbed.
    cleaned = sanitize_advisory_report(
        '## 一、分析\n\n依据《民法典》第1025条 [1]，新闻报道通常不担责，另可参考《民法典》第215条。\n\n'
        '### 案例 | 核心裁判观点 | 结果\n\n| 案例 | 核心裁判观点 |\n|---|---|\n| 指导案例 | 观点 |\n',
        sources, corpus,
    )
    assert cleaned is not None
    assert '### 案例 | 核心裁判观点' not in cleaned
    assert '《民法典》第1025条' in cleaned
    assert '第215条' not in cleaned
    assert '相关法律规定' in cleaned

    # Repealed statute not in whitelist triggers rejection (returns None).
    rejected = sanitize_advisory_report(
        '## 一、分析\n\n未办理抵押登记不影响合同效力，依据《物权法》第十五条 [1]，应当承担全部违约责任。',
        sources, corpus,
    )
    assert rejected is None


def test_general_rule_vs_dispute_advisory_blueprint():
    assert is_general_rule_consultation('旅行社在哪些情况下可以解除合同？') is True
    concise = advisory_blueprint('旅行社在哪些情况下可以解除合同？', concise_rule_mode=True)
    assert '一般法律规则精简解析' in concise
    assert '500–1,000 字' in concise

    assert is_general_rule_consultation('我被公司以表现不好辞退，月薪12000，怎么办？') is False
    assert is_general_rule_consultation('借款逾期利息怎么算？', calculations=[{'tool': 'calc_overdue_interest'}]) is False
    assert is_general_rule_consultation('合同解除条件是什么？', contracts=['c1']) is False
    assert is_general_rule_consultation('合同解除条件是什么？', replies=['补充合同约定如下']) is False


def test_case_search_tightened_threshold_blocks_weak_vector_overlap():
    class TightStore:
        def __init__(self, rows):
            self.rows = rows

        def snapshot(self):
            return 1

        def list_evidence(self, _rev, _p, _c, *, kinds=None):
            return [r for r in self.rows if kinds is None or r.kind in kinds]

        def vector_search_scored(self, _rev, _enc, _vec, _allowed, _limit):
            # 0.59 cross-domain case below 0.62 & 0 specific overlap -> rejected; 0.64 with domain term -> kept.
            return [('C_CROSS', 0.59), ('C_MATCH', 0.64)]

    class StubModels:
        settings = Settings(_env_file=None)

        def embed_queries(self, texts, _enc):
            return [[0.5] * 1024 for _ in texts]

        def encoder_key(self, enc):
            return f'{enc}:test'

    rows = [
        Evidence(
            id='C_CROSS', version_id='v1', document_id='case-exec', title='指导案例34号：执行复议案',
            version='2014', kind='case', jurisdiction='CN_MAINLAND', region='全国', authority='最高法',
            official_url='https://www.court.gov.cn/34', verified_on=date(2026, 1, 1), cloud_allowed=True,
            anchor=Anchor(locator='裁判要点', text='执行程序中拍卖成交后的财产移交。'),
            text_hash=digest('执行程序中拍卖成交后的财产移交。'),
        ),
        Evidence(
            id='C_MATCH', version_id='v2', document_id='case-loan', title='指导案例168号：金融借款合同纠纷案',
            version='2021', kind='case', jurisdiction='CN_MAINLAND', region='全国', authority='最高法',
            official_url='https://www.court.gov.cn/168', verified_on=date(2026, 1, 1), cloud_allowed=True,
            anchor=Anchor(locator='裁判要点', text='民间借贷与债权转让给网贷平台的利息保护边界。'),
            text_hash=digest('民间借贷与债权转让给网贷平台的利息保护边界。'),
        ),
    ]
    hits = CaseSearchService(TightStore(rows), StubModels()).search('出借人是否可以将债权转让给网贷平台？', limit=3)
    assert [item.id for item in hits] == ['C_MATCH']


def test_tools_api_stream_emits_token_deltas():
    statute_ev = Evidence(
        id='S1', version_id='civil-v1', document_id='civil', title='中华人民共和国民法典',
        version='2020', kind='statute', jurisdiction='CN_MAINLAND', region='全国', authority='全国人大',
        official_url='https://flk.npc.gov.cn', verified_on=date(2026, 1, 1), cloud_allowed=True,
        anchor=Anchor(locator='第五百四十五条', text='债权人可以将债权的全部或者部分转让给第三人。'),
        text_hash=digest('债权人可以将债权的全部或者部分转让给第三人。'),
    )

    class StreamStore:
        def snapshot(self):
            return 1

        def register_thread(self, *_args):
            pass

        def account_contracts(self, _owner):
            return []

        def list_evidence(self, _snapshot, _principal, _contracts, *, anchor_ids=None):
            return [statute_ev] if anchor_ids and 'S1' in anchor_ids else []

    class StreamGraph:
        def stream(self, initial_state, _settings, *, stream_mode='updates', context=None):
            yield {'query': {}}
            if context and context.on_advisory_delta:
                context.on_advisory_delta('## 一、核心结论\n\n')
                context.on_advisory_delta('债权人可以依法转让债权 [1]。')
            yield {'render': {}}

        def get_state(self, _settings):
            return SimpleNamespace(interrupts=[], values={
                'scope': {'snapshot': 1, 'principal': 'alice', 'contracts': []},
                'turn': 1, 'ended': False, 'intent': {'jurisdiction': 'CN_MAINLAND'},
                'result': {
                    'mode': 'answer', 'gaps': [], 'disclaimer': '仅供参考',
                    'claims': [{'id': 'C1', 'text': '可以转让债权。', 'evidence_ids': ['S1']}],
                    'sources': [{'id': 'S1', 'title': '中华人民共和国民法典', 'locator': '第五百四十五条', 'kind': 'statute'}],
                    'report_markdown': '## 一、核心结论\n\n债权人可以依法转让债权 [1]。',
                },
            })

    @contextmanager
    def fake_factory(_config):
        yield StreamStore(), StreamGraph()

    settings = Settings(_env_file=None, api_tokens={'alice': 'alice-key'})
    with TestClient(api.create_app(settings, fake_factory)) as client:
        resp = client.post('/api/consultations/stream',
                           headers={'Authorization': 'Bearer alice-key'},
                           json={'question': '债权可以转让吗？'})
        assert resp.status_code == 200
        body = resp.text
        assert 'event: stage' in body
        assert 'event: token' in body
        assert '"delta": "## 一、核心结论\\n\\n"' in body
        assert '"delta": "债权人可以依法转让债权 [1]。"' in body
        assert 'event: done' in body


def test_approved_accepts_eligible_sibling_issue_statutes():
    from legal_agent.workflow import Consultation

    state = {
        'issues': {
            'I1': {'kinds': ['statute'], 'required_kinds': ['statute'], 'law_refs': []},
            'I2': {'kinds': ['statute', 'contract'], 'required_kinds': ['statute', 'contract'], 'law_refs': []},
        },
        'judgment': {
            'issues': [
                {'issue_id': 'I1', 'status': 'supported', 'evidence_ids': ['S1', 'S2']},
                {'issue_id': 'I2', 'status': 'supported', 'evidence_ids': ['S2']},
            ],
            'conflicts': [],
        },
        'judge_evidence': {
            'I1': [
                {'id': 'S1', 'kind': 'statute', 'eligible': True, 'title': '保险法', 'anchor': {'locator': '第十七条'}},
                {'id': 'BAD', 'kind': 'statute', 'eligible': False, 'title': '保险法', 'anchor': {'locator': '第一条'}},
            ],
            'I2': [
                {'id': 'S2', 'kind': 'statute', 'eligible': True, 'title': '保险法解释二', 'anchor': {'locator': '第十三条'}},
                {'id': 'C1', 'kind': 'contract', 'eligible': True, 'title': '合同', 'anchor': {'locator': '第三条'}},
            ],
        },
    }
    approved = Consultation.approved(state)
    # Cross-issue eligible statute S2 is accepted for I1; I2 still fails because required contract is omitted.
    assert approved == {'I1': ['S1', 'S2']}
    state['judgment']['issues'][0]['evidence_ids'] = ['S1', 'BAD']
    assert Consultation.approved(state) == {}


def test_requested_tasks_drops_unrequested_case_requirement():
    from legal_agent.domain import ConsultationPlan
    from legal_agent.workflow import requested_tasks

    base_task = {
        'issue_id': 'I1',
        'issue': '免责条款是否有效',
        'semantic': '免责条款效力',
        'keywords': '免责条款 效力',
        'kinds': ['statute', 'case'],
        'required_kinds': ['statute', 'case'],
        'request_span': '有效吗',
        'scope': 'requested',
    }
    plan = ConsultationPlan.model_validate({'tasks': [base_task]})
    non_case = requested_tasks(plan, '免责条款有效吗？')
    assert non_case[0].kinds == ['statute', 'case']
    assert non_case[0].required_kinds == ['statute']

    explicit_case = requested_tasks(plan, '有相关的指导性案例说明免责条款是否有效吗？')
    assert explicit_case[0].required_kinds == ['statute', 'case']


def test_all_domain_skills_provide_advisory_blueprints_and_checklists():
    from legal_agent.skill_guidance import advisory_blueprint, consultation_guidance, guidance

    all_domains = (
        'legal-consultation',
        'labor-dismissal',
        'labor-disputes',
        'contract-debt',
        'tort-consumer',
        'family-inheritance',
        'business-disputes',
        'property-neighborhood',
        'criminal-procedure',
        'intellectual-property',
        'administrative-remedies',
        'civil-procedure',
    )
    for skill in all_domains:
        text = guidance(skill)
        assert '## 办案事实清单' in text, f'{skill} missing checklist'
        assert '## 顾问报告结构' in text, f'{skill} missing advisory blueprint'

    samples = {
        'family-inheritance': ('我与配偶离婚后发现对方隐匿夫妻共同财产和婚后购房出资，怎么分割并主张补偿？', '婚姻家庭与继承（顾问报告结构）'),
        'business-disputes': ('公司其他股东未实缴出资且拒绝我查阅财务账簿，我作为小股东怎么维权？', '公司与商事纠纷（顾问报告结构）'),
        'property-neighborhood': ('邻居装修擅自封堵小区公共通道，物业不管，我可以要求恢复原状吗？', '房产、物业与相邻纠纷（顾问报告结构）'),
        'criminal-procedure': ('家人涉嫌诈骗被公安刑事拘留，我怎么申请取保候审和委托辩护？', '刑事法律与程序（顾问报告结构）'),
        'intellectual-property': ('他人未经许可在商业推广中使用我的注册商标与专利技术，我该如何固定证据维权？', '知识产权（顾问报告结构）'),
        'administrative-remedies': ('监管部门对我公司作出行政处罚决定且未组织听证，我该如何申请行政复议撤销？', '行政争议与救济（顾问报告结构）'),
        'civil-procedure': ('我已经向法院申请诉前财产保全并准备起诉立案，诉讼时效、举证期限与管辖异议怎么处理？', '诉讼与执行程序（顾问报告结构）'),
    }
    for _domain, (question, expected_heading) in samples.items():
        bp = advisory_blueprint(question)
        assert expected_heading in bp, f'Expected {expected_heading} in blueprint for {question}'
        assert '### 办案关键事实核对项' in bp
        assert consultation_guidance('plan', question).strip()
        assert consultation_guidance('answer', question).strip()




