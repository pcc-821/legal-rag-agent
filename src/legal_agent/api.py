import json
import logging
import queue
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from importlib.resources import files
from typing import Annotated, Literal
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.types import Command
from pydantic import Field
from psycopg_pool import PoolTimeout

from .config import Settings
from .document_drafting import DOC_TEMPLATES, DocType, draft_legal_document
from .domain import Record
from .legal_tools import (
    calculate_labor_compensation,
    calculate_legal_deadline,
    calculate_litigation_fee,
    calculate_overdue_interest,
)
from .performance import collect, snapshot as performance_snapshot
from .runtime import services
from .store import digest
from .workflow import ConsultationRun, missing_contract_selection, reset_research
from .workspace import ImportJobs, workspace_router

bearer = HTTPBearer(auto_error=False)
logger = logging.getLogger(__name__)
_STAGE_LABELS = {
    'query': '正在理解问题并制定检索方案…',
    'plan': '正在拆解法律争点与检索任务…',
    'rewrite': '正在优化检索条件补充查证…',
    'route': '正在调度法规、案例与合同检索…',
    'worker': '正在检索相关法条、案例与合同依据…',
    'merge': '正在汇总并筛选候选证据…',
    'judge': '正在核验法条效力与证据充分性…',
    'answer': '正在推演法律结论并对齐证据…',
    'repair': '正在补全核验未通过的要点…',
    'verify': '正在逐条核验引用真实性与完整性…',
    'render': '正在撰写结构化法律顾问意见书…',
}


class StartConsultation(Record):
    question: str = Field(min_length=1, max_length=4000)
    contracts: list[str] = Field(default_factory=list, max_length=12)
    allow_cloud_embedding: bool = False


class ConsultationSupplement(Record):
    reply: str = Field(default='', max_length=4000)
    contracts: list[str] = Field(default_factory=list, max_length=12)


class ResumeConsultation(ConsultationSupplement):
    interrupt_id: str = Field(min_length=1, max_length=128)


class ContinueConsultation(ConsultationSupplement):
    turn: int = Field(ge=1)
    focus: str = Field(default='', max_length=1000)


class EndConsultation(Record):
    turn: int = Field(ge=1)


class CalculateRequest(Record):
    tool: Literal['labor_compensation', 'overdue_interest', 'litigation_fee', 'legal_deadline']
    monthly_salary: float | None = None
    years: float = 0
    months: float = 0
    start_date: str | None = None
    end_date: str | None = None
    mode: Literal['illegal_2n', 'severance_n', 'n_plus_1'] = 'illegal_2n'
    local_avg_salary: float | None = None
    principal: float | None = None
    days: int | None = None
    annual_rate_pct: float | None = None
    lpr_pct: float = 3.1
    amount_yuan: float | None = None
    simplified: bool = False
    event_date: str | None = None
    deadline_type: Literal['civil_3y', 'labor_arbitration_1y', 'labor_lawsuit_15d'] = 'civil_3y'
    as_of: str | None = None


class DraftDocumentRequest(Record):
    doc_type: DocType
    thread_id: UUID | None = None
    applicant: str = Field(default='', max_length=200)
    respondent: str = Field(default='', max_length=200)
    facts: str = Field(default='', max_length=6000)
    requests: str = Field(default='', max_length=3000)
    amount_yuan: float | None = Field(default=None, ge=0)
    use_llm: bool = True


def today() -> str:
    return datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat()


@contextmanager
def thread_lock(config, thread: UUID):
    lock_id = int.from_bytes(thread.bytes[:8], byteorder='big', signed=True)
    with psycopg.connect(config.checkpoint_dsn.get_secret_value(), autocommit=True, connect_timeout=3) as connection:
        locked, = connection.execute('SELECT pg_try_advisory_lock(%s)', (lock_id,)).fetchone()
        if not locked:
            raise HTTPException(409, '该咨询正在处理')
        yield


def graph_config(thread: UUID) -> dict:
    return {'configurable': {'thread_id': str(thread)}, 'recursion_limit': 48, 'max_concurrency': 3}


def create_app(settings: Settings | None = None, service_factory=services):
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        app.state.workflow_loaded_at = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        with service_factory(config) as (store, graph, *extra), ThreadPoolExecutor(max_workers=6) as workers:
            app.state.store = store
            app.state.graph = graph
            app.state.retrieval = extra[0] if extra else None
            app.state.search_workers = workers
            jobs = ImportJobs(config, extra[0]) if extra else None
            app.state.import_jobs = jobs
            try:
                yield
            finally:
                if jobs:
                    jobs.close()

    app = FastAPI(title='中文法律咨询 Agent', lifespan=lifespan)

    @app.middleware('http')
    async def measure_request(request, call_next):
        if request.headers.get('X-Legal-Performance') == '1':
            with collect():
                return await call_next(request)
        return await call_next(request)

    def principal(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> str:
        if credentials:
            for owner, token in config.api_tokens.items():
                expected = token.get_secret_value()
                if expected and secrets.compare_digest(expected.encode(), credentials.credentials.encode()):
                    return owner
        raise HTTPException(401, '请输入有效的项目访问密钥', headers={'WWW-Authenticate': 'Bearer'})

    def owned(request: Request, thread: UUID, owner: str):
        if not request.app.state.store.owns_thread(thread, owner):
            raise HTTPException(404, '未找到咨询')
        return request.app.state.graph, graph_config(thread)

    def current_sources(request, state, ids):
        scope = state['scope']
        return {item.id: item for item in request.app.state.store.list_evidence(
            scope['snapshot'], scope['principal'], scope['contracts'], anchor_ids=ids,
        )}

    def event(request, thread, snapshot):
        state = snapshot.values
        ended = state.get('ended', False)
        domestic = state.get('intent', {}).get('jurisdiction') != 'OTHER'
        needs_contract = domestic and missing_contract_selection(state)
        base = {'thread_id': str(thread), 'turn': state.get('turn', 1),
                'contracts': state.get('scope', {}).get('contracts', []), 'needs_contract': needs_contract}
        if snapshot.interrupts and not ended:
            pending = snapshot.interrupts[0]
            performance = performance_snapshot()
            if performance is not None:
                base['performance'] = performance
            return {**base, 'status': 'clarification',
                    'interrupt_id': pending.id, 'questions': pending.value['questions']}
        result = state.get('result')
        if not result:
            return {**base, 'status': 'ended' if ended else 'running'}
        visible = current_sources(request, state, [item['id'] for item in result['sources']])
        claims = [value for value in result['claims'] if set(value['evidence_ids']) <= visible.keys()]
        hidden = len(claims) < len(result['claims'])
        sources = [value for value in result['sources'] if value['id'] in visible]
        mode = ('partial' if claims else 'source_only') if hidden or needs_contract else result['mode']
        gaps = result['gaps']
        gap_details = result.get('gap_details', {})
        if needs_contract:
            unavailable_issues = {task['issue'] for task in state.get('issues', {}).values() if task['kinds'] == ['contract']}
            gaps = [gap for gap in gaps if gap.removesuffix('（事实）').removesuffix('（依据）') not in unavailable_issues]
            gap_details = {gap: detail for gap, detail in gap_details.items() if gap in gaps}
        notices = list(result.get('notices', []))
        if any(detail.startswith('证据不足') for detail in gap_details.values()):
            notices.append('证据不足，详见待补充证据下的具体说明。')
        performance = performance_snapshot()
        if performance is not None:
            base['performance'] = performance
        safe_result = {
            key: value for key, value in result.items()
            if key != 'report_markdown' or (not hidden and claims)
        }
        return {**safe_result, **base, 'status': 'ended' if ended else 'complete', 'sources': sources, 'claims': claims,
                'mode': mode, 'can_continue': not ended and domestic and mode in {'partial', 'source_only'},
                **({'notices': notices} if notices else {}),
                **({'gap_details': gap_details} if 'gap_details' in result else {}),
                **({'gap_kinds': {gap: kind for gap, kind in result['gap_kinds'].items() if gap in gaps}}
                   if 'gap_kinds' in result else {}),
                'gaps': gaps + (['有引用资料已撤销访问。'] if hidden else [])}

    def validate_contracts(db, owner, contracts):
        if contracts:
            available = {row['document_id'] for row in db.account_contracts(owner)}
            if not set(contracts) <= available:
                raise HTTPException(422, '选中的合同已无法访问，请刷新合同列表并重新选择')

    def supplement_scope(request, state, owner, extra_contracts):
        db = request.app.state.store
        scope = state['scope']
        validate_contracts(db, owner, extra_contracts)
        contracts = list(dict.fromkeys([*scope['contracts'], *extra_contracts]))
        if len(contracts) > 12:
            raise HTTPException(422, '同一咨询最多关联 12 份合同')
        return {**scope, 'snapshot': db.snapshot(), 'contracts': contracts}

    async def storage_error(_request, _error):
        return JSONResponse(status_code=503, content={'detail': '知识库或会话数据库暂不可用'})

    app.add_exception_handler(psycopg.Error, storage_error)
    app.add_exception_handler(PoolTimeout, storage_error)

    @app.get('/', response_class=HTMLResponse, include_in_schema=False)
    @app.get('/documents', response_class=HTMLResponse, include_in_schema=False)
    @app.get('/ingest', response_class=HTMLResponse, include_in_schema=False)
    @app.get('/retrieval', response_class=HTMLResponse, include_in_schema=False)
    @app.get('/consultation', response_class=HTMLResponse, include_in_schema=False)
    @app.get('/tools', response_class=HTMLResponse, include_in_schema=False)
    def index():
        return files('legal_agent').joinpath('index.html').read_text(encoding='utf-8')

    @app.get('/assets/workspace.css', include_in_schema=False)
    def stylesheet():
        return Response(files('legal_agent').joinpath('workspace.css').read_text(encoding='utf-8'), media_type='text/css')

    @app.get('/assets/workspace.js', include_in_schema=False)
    def script():
        return Response(files('legal_agent').joinpath('workspace.js').read_text(encoding='utf-8'), media_type='text/javascript')

    @app.get('/health')
    def health(request: Request):
        return {'knowledge_snapshot': request.app.state.store.snapshot(),
                'workflow_loaded_at': request.app.state.workflow_loaded_at}

    def prepare_start(db, owner: str, body: StartConsultation):
        thread = uuid4()
        validate_contracts(db, owner, body.contracts)
        db.register_thread(thread, owner)
        initial_state = {
            'scope': {'snapshot': db.snapshot(), 'principal': owner,
                      'contracts': list(dict.fromkeys(body.contracts)),
                      'allow_cloud_embedding': body.allow_cloud_embedding},
            'as_of': today(), 'question': body.question, 'replies': [],
            'clarification_count': 0, 'round_no': 0, 'turn': 1,
        }
        return thread, initial_state

    @app.post('/api/consultations')
    def start(body: StartConsultation, request: Request, owner: Annotated[str, Depends(principal)]):
        thread, initial_state = prepare_start(request.app.state.store, owner, body)
        graph = request.app.state.graph
        settings = graph_config(thread)
        graph.invoke(initial_state, settings, context=ConsultationRun())
        return event(request, thread, graph.get_state(settings))

    @app.post('/api/consultations/stream')
    def stream_start(body: StartConsultation, request: Request, owner: Annotated[str, Depends(principal)]):
        thread, initial_state = prepare_start(request.app.state.store, owner, body)
        graph = request.app.state.graph
        settings = graph_config(thread)

        def sse(event_name: str, data: dict) -> str:
            return f'event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n'

        def generate():
            events_q: queue.Queue = queue.Queue()
            last_label = {'value': None}
            label_lock = threading.Lock()

            def emit_stage(node_name: str, label: str) -> None:
                with label_lock:
                    if label and label != last_label['value']:
                        last_label['value'] = label
                        events_q.put(('stage', {'node': node_name, 'label': label}))

            def emit_delta(delta: str) -> None:
                emit_stage('render', _STAGE_LABELS['render'])
                events_q.put(('token', {'delta': delta}))

            def run_stream() -> None:
                try:
                    emit_stage('start', '已受理咨询，正在启动法律分析流程…')
                    run_ctx = ConsultationRun(on_advisory_delta=emit_delta)
                    for update in graph.stream(initial_state, settings, stream_mode='updates', context=run_ctx):
                        if not isinstance(update, dict):
                            continue
                        for node_name in update:
                            label = _STAGE_LABELS.get(node_name)
                            if label:
                                emit_stage(node_name, label)
                    events_q.put(('done', event(request, thread, graph.get_state(settings))))
                except Exception as error:
                    logger.exception('流式咨询执行异常')
                    events_q.put(('error', {'detail': f'咨询处理异常：{error}'}))
                finally:
                    events_q.put(None)

            worker = threading.Thread(target=run_stream, daemon=True)
            worker.start()
            try:
                while True:
                    item = events_q.get()
                    if item is None:
                        break
                    yield sse(item[0], item[1])
            finally:
                worker.join(timeout=1.0)

        return StreamingResponse(generate(), media_type='text/event-stream', headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
        })

    @app.get('/api/consultations/{thread}')
    def inspect(thread: UUID, request: Request, owner: Annotated[str, Depends(principal)]):
        graph, settings = owned(request, thread, owner)
        return event(request, thread, graph.get_state(settings))

    @app.post('/api/consultations/{thread}/resume')
    def resume(thread: UUID, body: ResumeConsultation, request: Request, owner: Annotated[str, Depends(principal)]):
        graph, settings = owned(request, thread, owner)
        with thread_lock(config, thread):
            snapshot = graph.get_state(settings)
            if snapshot.values.get('ended'):
                return event(request, thread, snapshot)
            if snapshot.interrupts and snapshot.interrupts[0].id == body.interrupt_id:
                if not body.reply and not body.contracts:
                    raise HTTPException(422, '请补充说明或选择已入库合同')
                scope = supplement_scope(request, snapshot.values, owner, body.contracts)
                graph.invoke(Command(resume={body.interrupt_id: {
                    'reply': body.reply, 'scope': scope, 'as_of': today(),
                }}), settings, context=ConsultationRun())
                snapshot = graph.get_state(settings)
            elif snapshot.next and not snapshot.interrupts:
                graph.invoke(None, settings, context=ConsultationRun())
                snapshot = graph.get_state(settings)
            return event(request, thread, snapshot)

    @app.post('/api/consultations/{thread}/continue')
    def continue_consultation(thread: UUID, body: ContinueConsultation, request: Request,
                              owner: Annotated[str, Depends(principal)]):
        graph, settings = owned(request, thread, owner)
        with thread_lock(config, thread):
            snapshot = graph.get_state(settings)
            state = snapshot.values
            turn = state.get('turn', 1)
            if state.get('ended'):
                return event(request, thread, snapshot)
            if body.turn != turn:
                if body.turn + 1 == turn and snapshot.next and not snapshot.interrupts:
                    graph.invoke(None, settings, context=ConsultationRun())
                    snapshot = graph.get_state(settings)
                return event(request, thread, snapshot)
            current = event(request, thread, snapshot)
            if not current.get('can_continue'):
                raise HTTPException(409, '当前咨询未开放补充，请刷新查看最新状态')
            if body.focus and body.focus not in current['gaps']:
                raise HTTPException(422, '请选择当前答复中列出的争点')
            if not (body.reply or body.contracts or body.focus):
                raise HTTPException(422, '请补充说明、选择待查争点或关联已入库合同')
            scope = supplement_scope(request, state, owner, body.contracts)
            graph.invoke({**reset_research(), 'turn': turn + 1, 'scope': scope, 'as_of': today(),
                          'questions': [], 'clarification_count': 0,
                          'replies': [*state.get('replies', []), *([body.reply] if body.reply else [])],
                          'followup': {'focus': body.focus, 'previous_gaps': current['gaps'][:10]}},
                         settings, context=ConsultationRun())
            return event(request, thread, graph.get_state(settings))

    @app.post('/api/consultations/{thread}/end')
    def end_consultation(thread: UUID, body: EndConsultation, request: Request,
                         owner: Annotated[str, Depends(principal)]):
        graph, settings = owned(request, thread, owner)
        with thread_lock(config, thread):
            snapshot = graph.get_state(settings)
            if not snapshot.values.get('ended') and body.turn == snapshot.values.get('turn', 1):
                graph.update_state(settings, {'ended': True}, as_node='render')
                snapshot = graph.get_state(settings)
            return event(request, thread, snapshot)

    @app.get('/api/consultations/{thread}/sources/{source_id}')
    def source(thread: UUID, source_id: str, request: Request, owner: Annotated[str, Depends(principal)]):
        graph, settings = owned(request, thread, owner)
        state = graph.get_state(settings).values
        allowed = {item['id'] for item in state.get('result', {}).get('sources', [])}
        item = current_sources(request, state, [source_id]).get(source_id) if source_id in allowed else None
        if item is None or digest(item.anchor.text) != item.text_hash:
            raise HTTPException(404, '未找到引用原文')
        return {'title': item.title, 'version': item.version, 'anchor': item.anchor,
                'official_url': item.official_url, 'kind': item.kind,
                'source_note': item.source_note, 'verified_on': item.verified_on}

    @app.get('/api/tools/templates')
    def tool_templates(_owner: Annotated[str, Depends(principal)]):
        return {'templates': list(DOC_TEMPLATES.values())}

    @app.post('/api/tools/calculate')
    def run_calculator(body: CalculateRequest, _owner: Annotated[str, Depends(principal)]):
        try:
            if body.tool == 'labor_compensation':
                if body.monthly_salary is None:
                    raise ValueError('请填写月工资')
                return calculate_labor_compensation(
                    monthly_salary=body.monthly_salary,
                    years=body.years,
                    months=body.months,
                    start_date=body.start_date,
                    end_date=body.end_date,
                    mode=body.mode,
                    local_avg_salary=body.local_avg_salary,
                )
            if body.tool == 'overdue_interest':
                if body.principal is None or body.days is None:
                    raise ValueError('请填写本金和逾期天数')
                return calculate_overdue_interest(
                    principal=body.principal,
                    days=body.days,
                    annual_rate_pct=body.annual_rate_pct,
                    lpr_pct=body.lpr_pct,
                )
            if body.tool == 'litigation_fee':
                if body.amount_yuan is None:
                    raise ValueError('请填写争议标的额')
                return calculate_litigation_fee(amount_yuan=body.amount_yuan, simplified=body.simplified)
            if not body.event_date:
                raise ValueError('请填写起算日期')
            return calculate_legal_deadline(
                event_date=body.event_date,
                deadline_type=body.deadline_type,
                as_of=body.as_of or today(),
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post('/api/tools/draft-document')
    def draft_document(body: DraftDocumentRequest, request: Request, owner: Annotated[str, Depends(principal)]):
        claims: list[dict] = []
        sources: list[dict] = []
        visible: dict = {}
        calculations: list[dict] = []
        facts = body.facts.strip()
        if body.thread_id is not None:
            graph, settings = owned(request, body.thread_id, owner)
            state = graph.get_state(settings).values
            result = state.get('result') or {}
            raw_sources = result.get('sources') or []
            visible = current_sources(request, state, [item['id'] for item in raw_sources]) if raw_sources else {}
            claims = [item for item in (result.get('claims') or []) if set(item['evidence_ids']) <= visible.keys()]
            sources = [item for item in raw_sources if item['id'] in visible]
            calculations = list(result.get('calculations') or [])
            if not facts:
                facts = '\n'.join(part for part in [state.get('question', ''), *(state.get('replies') or [])] if part)
        models = getattr(getattr(request.app.state, 'retrieval', None), 'models', None)
        try:
            return draft_legal_document(
                doc_type=body.doc_type,
                applicant=body.applicant,
                respondent=body.respondent,
                facts=facts,
                requests=body.requests,
                amount_yuan=body.amount_yuan,
                calculations=calculations,
                verified_claims=claims,
                sources=sources,
                corpus=visible,
                models=models,
                use_llm=body.use_llm,
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    app.include_router(workspace_router(config, principal))
    return app


app = create_app()
