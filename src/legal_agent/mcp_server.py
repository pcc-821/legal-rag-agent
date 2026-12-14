import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .case_search import CaseSearchService, format_case_summary
from .domain import Task
from .legal_tools import (
    calculate_labor_compensation,
    calculate_legal_deadline,
    calculate_litigation_fee,
    calculate_overdue_interest,
)

logger = logging.getLogger(__name__)
MCP_PROTOCOL_VERSION = '2024-11-05'


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


class MCPToolRegistry:
    """In-process registry for PRC legal calculators, case search, and statute lookup MCP tools."""

    def __init__(self, *, store=None, retrieval=None):
        self.store = store
        self.retrieval = retrieval
        models = getattr(retrieval, 'models', None)
        self._case_search = CaseSearchService(store, models=models) if store is not None else None
        self.tools: dict[str, ToolSpec] = {}
        self._register_defaults()

    def register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                'name': spec.name,
                'description': spec.description,
                'inputSchema': spec.input_schema,
            }
            for spec in self.tools.values()
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = self.tools.get(name)
        if spec is None:
            raise KeyError(f'未知工具：{name}')
        return spec.handler(arguments or {})

    def _register_defaults(self) -> None:
        self.register(ToolSpec(
            name='calc_labor_compensation',
            description='按《劳动合同法》第47、87条精确计算经济补偿金（N）、违法解除赔偿金（2N）及代通知金（N+1），支持三倍社平工资与十二年双封顶。',
            input_schema={
                'type': 'object',
                'properties': {
                    'monthly_salary': {'type': 'number', 'description': '离职前12个月平均月工资（元）'},
                    'years': {'type': 'number', 'description': '工作整年数', 'default': 0},
                    'months': {'type': 'number', 'description': '不足一年的剩余月数', 'default': 0},
                    'start_date': {'type': 'string', 'description': '可选，入职日期 YYYY-MM-DD'},
                    'end_date': {'type': 'string', 'description': '可选，离职/解除日期 YYYY-MM-DD'},
                    'mode': {'type': 'string', 'enum': ['illegal_2n', 'severance_n', 'n_plus_1'], 'default': 'illegal_2n'},
                    'local_avg_salary': {'type': 'number', 'description': '可选，当地上年度职工月平均工资（元）'},
                },
                'required': ['monthly_salary'],
            },
            handler=lambda args: calculate_labor_compensation(**args),
        ))
        self.register(ToolSpec(
            name='calc_overdue_interest',
            description='按实际逾期天数计算逾期利息并对照同期一年期 LPR 四倍司法保护上限。',
            input_schema={
                'type': 'object',
                'properties': {
                    'principal': {'type': 'number', 'description': '欠付本金（元）'},
                    'days': {'type': 'integer', 'description': '逾期天数'},
                    'annual_rate_pct': {'type': 'number', 'description': '可选，合同约定年利率（百分数，如 12 表示 12%）'},
                    'lpr_pct': {'type': 'number', 'description': '同期一年期 LPR 年利率（百分数）', 'default': 3.1},
                },
                'required': ['principal', 'days'],
            },
            handler=lambda args: calculate_overdue_interest(**args),
        ))
        self.register(ToolSpec(
            name='calc_litigation_fee',
            description='按《诉讼费用交纳办法》第13条精确计算财产案件诉讼受理费及简易程序减半收费。',
            input_schema={
                'type': 'object',
                'properties': {
                    'amount_yuan': {'type': 'number', 'description': '诉讼标的额（元）'},
                    'simplified': {'type': 'boolean', 'description': '是否适用简易程序或调解减半', 'default': False},
                },
                'required': ['amount_yuan'],
            },
            handler=lambda args: calculate_litigation_fee(**args),
        ))
        self.register(ToolSpec(
            name='calc_legal_deadline',
            description='计算普通民事诉讼时效（3年）、劳动仲裁申请时效（1年）及不服仲裁起诉期限（15日）。',
            input_schema={
                'type': 'object',
                'properties': {
                    'event_date': {'type': 'string', 'description': '知道/应当知道权利受损日或收到裁决书日 YYYY-MM-DD'},
                    'deadline_type': {'type': 'string', 'enum': ['civil_3y', 'labor_arbitration_1y', 'labor_lawsuit_15d']},
                    'as_of': {'type': 'string', 'description': '可选，参照对比日期 YYYY-MM-DD'},
                },
                'required': ['event_date', 'deadline_type'],
            },
            handler=lambda args: calculate_legal_deadline(**args),
        ))
        self.register(ToolSpec(
            name='search_similar_cases',
            description='从已核验公开司法案例库中检索高相关类似判例（带案号/标题、裁判要点摘要与官方来源链接）。',
            input_schema={
                'type': 'object',
                'properties': {
                    'query': {'type': 'string', 'description': '争议事实与核心法律问题关键词'},
                    'statute_refs': {'type': 'array', 'items': {'type': 'string'}, 'description': '可选，相关法名/条号'},
                    'limit': {'type': 'integer', 'default': 3, 'minimum': 1, 'maximum': 8},
                },
                'required': ['query'],
            },
            handler=self._handle_case_search,
        ))
        self.register(ToolSpec(
            name='search_statutes',
            description='检索中国大陆现行法律法规条文原文及官方核验信息。',
            input_schema={
                'type': 'object',
                'properties': {
                    'query': {'type': 'string', 'description': '法律问题描述或条文关键词'},
                    'exact_ref': {'type': 'string', 'description': '可选，如 劳动合同法第四十条'},
                    'limit': {'type': 'integer', 'default': 5, 'minimum': 1, 'maximum': 15},
                },
                'required': ['query'],
            },
            handler=self._handle_statute_search,
        ))

    def _handle_case_search(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._case_search is None:
            return {'cases': [], 'notice': '当前服务以独立计算器模式运行，未连接案例知识库。'}
        query = str(args.get('query', '')).strip()
        if not query:
            raise ValueError('query 不能为空')
        limit = max(1, min(8, int(args.get('limit', 3))))
        statute_refs = args.get('statute_refs') or []
        hits = self._case_search.search(query, statute_refs=statute_refs, limit=limit)
        return {'cases': [format_case_summary(item) for item in hits], 'count': len(hits)}

    def _handle_statute_search(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.retrieval is None or self.store is None:
            return {'statutes': [], 'notice': '当前服务以独立计算器模式运行，未连接法规知识库。'}
        query = str(args.get('query', '')).strip()
        if not query:
            raise ValueError('query 不能为空')
        limit = max(1, min(15, int(args.get('limit', 5))))
        exact_ref = args.get('exact_ref') or None
        scope = {'snapshot': self.store.snapshot(), 'principal': '', 'contracts': [], 'allow_cloud_embedding': False}
        task = Task(issue_id='I1', issue=query[:250], semantic=query[:450],
                    keywords=query[:300], kinds=['statute'], exact_ref=exact_ref)
        corpus = self.retrieval.candidates(scope, ['statute'])
        by_id = {row.id: row for row in corpus}
        bm25 = self.retrieval.search('bm25', [task], scope, corpus, original_query=query)
        ranked = bm25.get('hits', {}).get('I1', [])[:limit]
        items = []
        for eid in ranked:
            ev = by_id.get(eid)
            if ev is None:
                continue
            items.append({
                'id': ev.id,
                'title': ev.title,
                'locator': ev.anchor.locator,
                'hierarchy': ev.anchor.hierarchy,
                'official_url': ev.official_url,
                'text': ev.anchor.text[:500],
            })
        return {'statutes': items, 'count': len(items)}


def handle_jsonrpc_message(registry: MCPToolRegistry, message: dict[str, Any]) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 request or notification."""
    method = message.get('method', '')
    msg_id = message.get('id')
    is_notification = 'id' not in message or msg_id is None

    def ok(result: dict[str, Any]) -> dict[str, Any]:
        return {'jsonrpc': '2.0', 'id': msg_id, 'result': result}

    def err(code: int, text: str) -> dict[str, Any]:
        return {'jsonrpc': '2.0', 'id': msg_id, 'error': {'code': code, 'message': text}}

    if method == 'initialize':
        result = {
            'protocolVersion': MCP_PROTOCOL_VERSION,
            'capabilities': {'tools': {}},
            'serverInfo': {'name': 'cn-legal-agent-mcp', 'version': '0.1.0'},
        }
        return None if is_notification else ok(result)
    if method == 'notifications/initialized' or method.startswith('notifications/'):
        return None
    if method == 'ping':
        return None if is_notification else ok({})
    if method == 'tools/list':
        return None if is_notification else ok({'tools': registry.list_tools()})
    if method == 'tools/call':
        if is_notification:
            return None
        params = message.get('params') or {}
        tool_name = params.get('name', '')
        arguments = params.get('arguments') or {}
        try:
            payload = registry.call_tool(tool_name, arguments)
            return ok({
                'content': [{'type': 'text', 'text': json.dumps(payload, ensure_ascii=False, indent=2)}],
                'isError': False,
            })
        except (KeyError, TypeError, ValueError) as error:
            return ok({
                'content': [{'type': 'text', 'text': str(error)}],
                'isError': True,
            })
    return None if is_notification else err(-32601, f'Method not found: {method}')


def serve_stdio(registry: MCPToolRegistry, stdin=None, stdout=None) -> None:
    """Run an NDJSON stdio MCP server loop."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': f'Parse error: {error}'}}
            out_stream.write(json.dumps(resp, ensure_ascii=False) + '\n')
            out_stream.flush()
            continue
        if not isinstance(message, dict):
            resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid Request'}}
            out_stream.write(json.dumps(resp, ensure_ascii=False) + '\n')
            out_stream.flush()
            continue
        response = handle_jsonrpc_message(registry, message)
        if response is not None:
            out_stream.write(json.dumps(response, ensure_ascii=False) + '\n')
            out_stream.flush()
