import io
import json
import math
from datetime import date

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from legal_agent.bm25_cache import index_path
from legal_agent.case_import import parse_guiding_case_html
from legal_agent.case_search import CaseSearchService
from legal_agent.config import Settings
from legal_agent.domain import Anchor, Evidence, Task
from legal_agent.enrichment import enrich_statutes_in_store, extract_hierarchy_map, is_core_statute, reindex_vectors_in_store
from legal_agent.ingestion import format_embedding_passage
from legal_agent.legal_tools import (
    auto_calculate_from_context,
    calculate_labor_compensation,
    calculate_legal_deadline,
    calculate_litigation_fee,
    calculate_overdue_interest,
)
from legal_agent.mcp_server import MCPToolRegistry, handle_jsonrpc_message, serve_stdio
from legal_agent.models import Models
from legal_agent.retrieval import Retrieval, tokenizer_fingerprint
from legal_agent.store import digest
from legal_agent.workflow import Consultation


def _statute(eid: str, title: str, locator: str, text: str, *, hierarchy: str = '', doc_queries: list[str] | None = None) -> Evidence:
    return Evidence(
        id=eid, version_id='v-doc', document_id='doc-1', version='现行有效', title=title,
        kind='statute', jurisdiction='CN_MAINLAND', region='全国', authority='全国人大',
        official_url='https://flk.npc.gov.cn/', verified_on=date(2026, 12, 5), cloud_allowed=True,
        anchor=Anchor(
            locator=locator, text=text, effective_from=date(2021, 1, 1),
            hierarchy=hierarchy, doc_queries=doc_queries or [],
        ),
        text_hash=digest(text),
    )


def _case(eid: str, doc_id: str, title: str, locator: str, text: str, *,
          refs: list[str] | None = None, url: str | None = 'https://wenshu.court.gov.cn/',
          private: bool = False, tamper: bool = False) -> Evidence:
    return Evidence(
        id=eid, version_id=f'v-{doc_id}', document_id=doc_id, version='公开裁判', title=title,
        kind='case', jurisdiction='CN_MAINLAND', region='北京', authority='最高人民法院',
        official_url=url, verified_on=date(2026, 12, 5), cloud_allowed=True, private=private,
        anchor=Anchor(locator=locator, text=text, references=refs or []),
        text_hash=digest(text if not tamper else text + 'X'),
    )


def test_labor_compensation_calculator_rules_and_dual_cap():
    # 2年6个月按3个月折算（六个月以上不满一年按一年计算），2N = 12000 * 3 * 2 = 72000
    res = calculate_labor_compensation(monthly_salary=12000, years=2, months=6, mode='illegal_2n')
    assert res['results']['n_months'] == 3.0
    assert res['results']['total_yuan'] == 72000.0
    assert res['results']['capped_by_3x_avg'] is False

    # 2年3个月按2.5个月折算（不满六个月算0.5）
    res_half = calculate_labor_compensation(monthly_salary=10000, years=2, months=3, mode='n_plus_1')
    assert res_half['results']['n_months'] == 2.5
    assert res_half['results']['severance_yuan'] == 25000.0
    assert res_half['results']['notice_pay_yuan'] == 10000.0
    assert res_half['results']['total_yuan'] == 35000.0

    # 高薪触发 3 倍社平工资 + 12 年双封顶
    capped = calculate_labor_compensation(
        monthly_salary=50000, start_date='2010-01-01', end_date='2025-06-01',
        mode='severance_n', local_avg_salary=10000,
    )
    assert capped['results']['capped_by_3x_avg'] is True
    assert capped['results']['base_salary_yuan'] == 30000.0
    assert capped['results']['effective_n_months'] == 12.0
    assert capped['results']['total_yuan'] == 360000.0


def test_interest_litigation_fee_deadline_and_auto_context_calculators():
    interest = calculate_overdue_interest(principal=100000, days=365, annual_rate_pct=18, lpr_pct=3.1)
    assert interest['results']['exceeds_4x_lpr'] is True
    assert interest['results']['interest_yuan'] == 18000.0
    assert interest['results']['max_4x_lpr_rate_pct'] == 12.4
    assert interest['results']['protected_interest_yuan'] == 12400.0

    fee_100k = calculate_litigation_fee(amount_yuan=100000, simplified=False)
    assert fee_100k['results']['standard_fee_yuan'] == 2300.0
    assert fee_100k['results']['half_fee_yuan'] == 1150.0
    fee_500k = calculate_litigation_fee(amount_yuan=500000, simplified=True)
    assert fee_500k['results']['standard_fee_yuan'] == 8800.0
    assert fee_500k['results']['effective_fee_yuan'] == 4400.0

    leap = calculate_legal_deadline(event_date='2024-02-29', deadline_type='labor_arbitration_1y', as_of='2025-02-01')
    assert leap['results']['deadline_date'] == '2025-02-28'
    assert leap['results']['expired'] is False
    assert leap['results']['remaining_days'] == 27

    auto = auto_calculate_from_context(
        '公司以不能胜任为由辞退我，月工资12000元，工作了2年6个月，怎么赔偿？',
        replies=[], facts=[], as_of='2026-12-13',
    )
    assert len(auto) == 1
    assert auto[0]['tool'] == 'calc_labor_compensation'
    assert auto[0]['results']['total_yuan'] == 72000.0


def test_case_search_service_filters_verified_public_cases_and_dedups():
    class FakeStore:
        def __init__(self, rows):
            self.rows = rows

        def snapshot(self):
            return 1

        def list_evidence(self, _rev, _principal, _contracts, *, kinds=None):
            return [r for r in self.rows if kinds is None or r.kind in kinds]

    rows = [
        _case('C1', 'case-a', '（2023）粤0103民初20011号 劳动争议案', '裁判要点',
              '公司未告知考核标准且未履行培训或调岗程序直接以不能胜任解除构成违法解除，判令支付赔偿金。',
              refs=['《劳动合同法》第四十条']),
        _case('C1B', 'case-a', '（2023）粤0103民初20011号 劳动争议案', '基本案情',
              '员工工作表现不符合要求但公司无考核标准。'),
        _case('C2', 'case-priv', '内部案例', '正文', '不能胜任解除', private=True),
        _case('C3', 'case-tamper', '（2024）京01民终99号', '正文', '不能胜任解除', tamper=True),
        _case('C4', 'case-other', '（2023）沪01民终111号 房屋租赁案', '裁判要点', '承租人逾期支付租金解除租赁合同。'),
    ]
    hits = CaseSearchService(FakeStore(rows)).search('不能胜任工作 考核标准 违法解除', statute_refs=['第四十条'], limit=3)
    assert [h.id for h in hits] == ['C1']


def test_mcp_jsonrpc_protocol_and_stdio_loop():
    registry = MCPToolRegistry()
    init_resp = handle_jsonrpc_message(registry, {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize'})
    assert init_resp['result']['protocolVersion'] == '2024-11-05'
    assert handle_jsonrpc_message(registry, {'jsonrpc': '2.0', 'method': 'notifications/initialized'}) is None
    tools_resp = handle_jsonrpc_message(registry, {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})
    names = {t['name'] for t in tools_resp['result']['tools']}
    assert {'calc_labor_compensation', 'calc_overdue_interest', 'calc_litigation_fee',
            'calc_legal_deadline', 'search_similar_cases', 'search_statutes'} <= names

    stdin = io.StringIO(
        json.dumps({'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                    'params': {'name': 'calc_litigation_fee', 'arguments': {'amount_yuan': 100000}}}) + '\n'
        + json.dumps({'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call',
                      'params': {'name': 'calc_labor_compensation', 'arguments': {'monthly_salary': -1}}}) + '\n'
        + json.dumps({'jsonrpc': '2.0', 'id': 5, 'method': 'unknown/op'}) + '\n'
    )
    stdout = io.StringIO()
    serve_stdio(registry, stdin=stdin, stdout=stdout)
    lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert lines[0]['result']['isError'] is False
    assert json.loads(lines[0]['result']['content'][0]['text'])['results']['standard_fee_yuan'] == 2300.0
    assert lines[1]['result']['isError'] is True
    assert lines[2]['error']['code'] == -32601


def test_enrichment_hierarchy_doc_queries_bm25_and_reindex(tmp_path):
    anchors = [
        Anchor(locator='第一条', text='第一编 总则\n第一章 基本规定\n第一条 为了保护民事主体的合法权益……'),
        Anchor(locator='第二条', text='第二条 民法调整平等主体的自然人……'),
        Anchor(locator='第一千零一十四条', text='第七章 人格权\n第一千零一十四条 任何组织或者个人不得侵害他人姓名权……'),
    ]
    h_map = extract_hierarchy_map('中华人民共和国民法典', anchors)
    assert h_map['第一条'] == '《中华人民共和国民法典》 > 第一编 总则 > 第一章 基本规定'
    assert h_map['第二条'] == '《中华人民共和国民法典》 > 第一编 总则 > 第一章 基本规定'
    assert h_map['第一千零一十四条'] == '《中华人民共和国民法典》 > 第一编 总则 > 第七章 人格权'
    assert is_core_statute('中华人民共和国民法典') and not is_core_statute('某某地方临时通告')

    ev_plain = _statute('S1', '民法典', '第一千零一十四条', '任何组织或者个人不得干涉他人姓名权。')
    ev_rich = _statute('S1', '民法典', '第一千零一十四条', '任何组织或者个人不得干涉他人姓名权。',
                       hierarchy='《中华人民共和国民法典》 > 人格权编',
                       doc_queries=['被人冒名顶替上学怎么维权'])
    assert index_path(tmp_path, tokenizer_fingerprint(), [ev_plain]) != index_path(tmp_path, tokenizer_fingerprint(), [ev_rich])
    passage = format_embedding_passage(ev_rich.title, ev_rich.anchor)
    assert '人格权编' in passage and '被人冒名顶替上学怎么维权' in passage

    # Test Retrieval hits colloquially enriched doc_queries via BM25 with 0 online LLM calls.
    class FakeModels:
        settings = Settings(_env_file=None)
        def complete(self, role, _p, _d, schema):
            assert role == 'doc2query_local'
            return schema.model_validate({'queries': ['被人冒名顶替上学怎么维权']})
        def embed(self, texts, _enc):
            return [[1.0] + [0.0] * 1023 for _ in texts]
        def encoder_key(self, enc):
            return f'{enc}:test'

    class FakeStore:
        def __init__(self):
            self.rows = [_statute('S1', '中华人民共和国民法典', '第一千零一十四条', '任何组织或者个人不得以盗用、假冒等方式侵害他人的姓名权。')]
            self.vectors = {}
        def snapshot(self):
            return 1
        def list_evidence(self, _r, _p, _c, *, kinds=None, private=None, **_kw):
            return self.rows
        def upsert_anchor_metadata(self, updates):
            by_id = {aid: (h, q) for aid, h, q in updates}
            self.rows = [
                r.model_copy(update={'anchor': r.anchor.model_copy(update={'hierarchy': by_id[r.id][0], 'doc_queries': list(by_id[r.id][1])})})
                if r.id in by_id else r
                for r in self.rows
            ]
            return len(updates)
        def list_missing_vector_anchors(self, _rev, enc, *, kinds=None, force=False):
            return [r for r in self.rows if force or (r.id, enc) not in self.vectors]
        def upsert_vectors(self, enc, _rev, pairs):
            for aid, vec in pairs:
                self.vectors[(aid, enc)] = vec
            return len(pairs)

    store = FakeStore()
    models = FakeModels()
    stats = enrich_statutes_in_store(store, models, core_only=True, with_doc_queries=True, local_llm=True)
    assert stats['doc_query_updates'] == 1
    rstats = reindex_vectors_in_store(store, models, 'local')
    assert rstats['vectors_written'] == 1
    retrieval = Retrieval(store, models, None)
    bm = retrieval.search('bm25', [Task(issue_id='I1', issue='冒名顶替上学', semantic='冒名顶替上学', keywords='冒名顶替 上学', kinds=['statute'])],
                          {'snapshot': 1, 'principal': '', 'contracts': [], 'allow_cloud_embedding': False}, store.rows)
    assert bm['hits']['I1'] == ['S1']


def test_qwen3_instruction_embedding_mrl_and_local_normalization():
    captured = []

    def handle(request):
        if request.url.path == '/api/embed':
            body = json.loads(request.content)
            captured.append(('local', body))
            # Return 2560-dim unnormalized vector to verify MRL slicing + L2 normalization to 1024 dims.
            vec = [3.0 if i == 0 else (4.0 if i == 1 else 0.0) for i in range(2560)]
            return httpx.Response(200, json={'embeddings': [vec for _ in body['input']]})
        body = json.loads(request.content)
        captured.append(('siliconflow', body))
        return httpx.Response(200, json={'data': [{'index': i, 'embedding': [1.0] + [0.0] * 1023} for i, _ in enumerate(body['input'])]})

    cfg = Settings(
        _env_file=None,
        siliconflow_api_key='sf-test',
        siliconflow_embed_model='Qwen/Qwen3-Embedding-4B',
        ollama_embed_model='qwen3-embedding:4b',
        embed_dimensions=1024,
    )
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        models = Models(cfg, client, client)
        q_sf = models.embed_queries(['劳动解除'], 'siliconflow')
        d_local = models.embed(['劳动合同法原文'], 'local')
        q_local = models.embed_queries(['劳动解除'], 'local')

    assert captured[0][1]['dimensions'] == 1024
    assert captured[0][1]['input'][0].startswith('Instruct: ')
    assert q_sf[0][0] == 1.0
    assert len(d_local[0]) == 1024
    assert math.isclose(sum(v * v for v in d_local[0]), 1.0, rel_tol=1e-6)
    assert captured[1][1]['input'] == ['劳动合同法原文']
    assert captured[2][1]['input'][0].startswith('Instruct: ')

    # Verify BAAI/bge-m3 never sends `dimensions` (which causes HTTP 400).
    captured.clear()
    cfg_bge = Settings(_env_file=None, siliconflow_api_key='sf-test', siliconflow_embed_model='BAAI/bge-m3')
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        Models(cfg_bge, client, client).embed_queries(['测试'], 'siliconflow')
    assert 'dimensions' not in captured[0][1]


def test_workflow_integrates_calculator_and_case_enrichment():
    from tests.test_project import INTENT, ScriptedModels, TASK, claim, statute, verdict

    class TestStoreWithCases:
        def __init__(self):
            self.rows = [
                statute('E1', '用人单位违反本法规定解除劳动合同，应当支付二倍赔偿金。', '第八十七条'),
                _case('CASE1', 'guiding-case-18', '（2023）粤0103民初20011号 劳动争议案', '裁判要点',
                      '公司未告知考核标准且未培训调岗直接解除构成违法解除，判令支付赔偿金。'),
            ]

        def snapshot(self):
            return 1

        def list_evidence(self, _rev, _p, _c, *, anchor_ids=None, kinds=None, law_refs=None, private=None):
            return [
                r for r in self.rows
                if (anchor_ids is None or r.id in anchor_ids)
                and (kinds is None or r.kind in kinds)
                and (private is None or r.private is private)
            ]

    store = TestStoreWithCases()
    models = ScriptedModels(
        query=[INTENT], plan=[{'tasks': [TASK]}], judge=[verdict()], answer=[claim()],
        audit=[{'items': [{'claim_id': 'C1', 'status': 'supported'}]}],
    )
    models.settings.enable_advisory_report = True
    models.settings.enable_legal_calculator = True
    models.settings.enable_case_enrichment = True

    seen_payloads = []

    def fake_complete_text(_role, _prompt, payload):
        seen_payloads.append(payload)
        return (
            '## 一、核心结论\n\n违法解除应支付二倍赔偿金 [1]。\n\n'
            '## 二、类案参考\n\n（2023）粤0103民初20011号 判令支付赔偿金 [2]。\n\n'
            '## 三、赔偿测算\n\n经确定性核算，2N 赔偿金为 72,000.00 元 [1]。'
        )

    models.complete_text = fake_complete_text
    graph = Consultation(models, Retrieval(store, models, None)).build(InMemorySaver())
    res = graph.invoke({
        'question': '公司无故单方解除劳动合同，月薪12000元，工作了2年6个月，怎么赔偿？',
        'as_of': '2026-12-13', 'replies': [],
        'scope': {'snapshot': 1, 'principal': 'u', 'contracts': [], 'allow_cloud_embedding': False},
        'clarification_count': 0, 'round_no': 0,
    }, {'configurable': {'thread_id': 'p1-e2e'}, 'recursion_limit': 48})['result']

    assert res['calculations'][0]['results']['total_yuan'] == 72000.0
    assert any(s['id'] == 'CASE1' for s in res['sources'])
    assert seen_payloads[0]['has_case_sources'] is True
    assert '72,000.00 元' in res['report_markdown']
    assert '（2023）粤0103民初20011号' in res['report_markdown']


def test_parse_guiding_case_html_extracts_sections_refs_and_validates_document():
    sample_html = '''
    <html><head>
    <title>指导性案例67号：汤长龙诉周士海股权转让纠纷案 - 中华人民共和国最高人民法院</title>
    </head><body>
    <div class="txt_txt">
      <p>指导案例67号</p>
      <p>（最高人民法院审判委员会讨论通过2016年9月19日发布）</p>
      <p>关键词</p>
      <p>民事 股权转让 分期付款 合同解除</p>
      <p>裁判要点</p>
      <p>有限责任公司的股权分期支付转让款中发生延迟或拒付等违约情形，股权转让人要求解除双方签订的股权转让合同的，不适用《中华人民共和国合同法》第一百六十七条关于分期付款买卖解除合同的规定。</p>
      <p>相关法条</p>
      <p>《中华人民共和国合同法》第一百六十七条、《中华人民共和国公司法》第七十一条</p>
      <p>基本案情</p>
      <p>原告汤长龙与被告周士海签订股权转让协议，约定分期付款。</p>
      <p>裁判结果</p>
      <p>驳回原告要求解除股权转让合同的诉讼请求。</p>
      <p>裁判理由</p>
      <p>法院认为股权转让不同于一般消费品买卖。</p>
    </div>
    </body></html>
    '''
    doc = parse_guiding_case_html('https://www.court.gov.cn/shenpan/xiangqing/12345.html', sample_html)
    assert doc is not None
    assert doc.document_id == 'guiding-case-67'
    assert doc.kind == 'case'
    assert doc.version == '2016-09-19'
    assert doc.publisher == '最高人民法院'
    assert len(doc.anchors) == 3
    assert doc.anchors[0].locator == '指导案例67号 · 裁判要点'
    assert doc.anchors[0].hierarchy == '最高人民法院指导性案例 > 公司与破产'
    assert '《中华人民共和国合同法》第一百六十七条' in doc.anchors[0].references
    assert '基本案情' in doc.anchors[1].text and '裁判结果' in doc.anchors[1].text


def test_case_search_hybrid_vector_and_lexical_fusion():
    class HybridCaseStore:
        def __init__(self, rows):
            self.rows = rows

        def snapshot(self):
            return 1

        def list_evidence(self, _rev, _p, _c, *, kinds=None):
            return [r for r in self.rows if kinds is None or r.kind in kinds]

        def vector_search_scored(self, _rev, _enc, _vec, _allowed, _limit):
            # High semantic score for CASE_VEC even when wording differs; low score for unrelated CASE_LOW.
            return [('CASE_VEC', 0.84), ('CASE_LOW', 0.21)]

    class HybridModels:
        settings = Settings(_env_file=None)

        def embed_queries(self, texts, _enc):
            return [[1.0] * 1024 for _ in texts]

        def encoder_key(self, enc):
            return f'{enc}:test'

    rows = [
        _case('CASE_VEC', 'guiding-case-67', '指导案例67号：汤长龙诉周士海股权转让纠纷案', '指导案例67号 · 裁判要点',
              '有限责任公司股权分期支付转让款迟延履行解除权规则。'),
        _case('CASE_LOW', 'guiding-case-999', '指导案例999号：某海事案件', '指导案例999号 · 裁判要点',
              '海上货物运输提单纠纷。'),
    ]
    hits = CaseSearchService(HybridCaseStore(rows), HybridModels()).search('股东分批转让出资逾期未付能不能解约', limit=3)
    assert [h.id for h in hits] == ['CASE_VEC']

