import logging
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Lock
from time import monotonic
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import Field, ValidationError

from .contract_graph import GraphShape
from .domain import Document, Kind, Record, Task
from .ingestion import publish_document
from .performance import measure, snapshot as performance_snapshot
from .retrieval import merge_round, rrf

logger = logging.getLogger(__name__)


class ImportRequest(Record):
    documents: list[dict] = Field(min_length=1, max_length=20)
    text_only: bool = False
    with_graph: bool = False
    allow_cloud: bool = False


class SearchRequest(Record):
    query: str = Field(min_length=1, max_length=300)
    kind: Kind | None = None
    mode: Literal['hybrid', 'bm25', 'vector', 'graph'] = 'hybrid'
    contracts: list[str] = Field(default_factory=list, max_length=12)
    exact_ref: str | None = Field(default=None, max_length=160)
    limit: int = Field(12, ge=1, le=24)
    include_graph: bool = False
    graph_template: Literal['auto', 'party', 'obligation', 'remedy', 'guarantee', 'amount', 'deadline'] = 'auto'
    graph_role: Literal['甲方', '乙方', '丙方', '丁方'] | None = None
    allow_cloud_embedding: bool = False


class ImportJobs:
    def __init__(self, config, retrieval):
        self.config = config
        self.retrieval = retrieval
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='legal-import')
        self.lock = Lock()
        self.jobs: dict[UUID, dict] = {}

    def close(self):
        self.executor.shutdown()

    def submit(self, owner, docs, options):
        with self.lock:
            active = sum(job['state'] in {'queued', 'running'} for job in self.jobs.values())
            if active >= 6:
                raise HTTPException(429, '入库队列已满，请稍后提交')
            while len(self.jobs) >= 100:
                completed = next(key for key, value in self.jobs.items() if value['state'] == 'complete')
                self.jobs.pop(completed)
            key = uuid4()
            self.jobs[key] = {'owner': owner, 'id': str(key), 'state': 'queued', 'total': len(docs),
                              'items': [], 'current': None}
        self.executor.submit(self._run, key, docs, options)
        return self.get(key, owner)

    def get(self, key, owner):
        with self.lock:
            job = self.jobs.get(key)
            if job is None or job['owner'] != owner:
                raise HTTPException(404, '未找到该入库任务')
            return {**{k: v for k, v in job.items() if k != 'owner'}, 'items': list(job['items'])}

    def _run(self, key, docs, options):
        with self.lock:
            self.jobs[key]['state'] = 'running'
        for doc in docs:
            with self.lock:
                self.jobs[key]['current'] = doc.title
            try:
                item = publish_document(
                    self.config, self.retrieval.store, self.retrieval.models, doc, text_only=options.text_only,
                    with_graph=options.with_graph and doc.kind == 'contract',
                )
            except ValueError as error:
                item = {'document_id': doc.document_id, 'title': doc.title, 'error': str(error)}
            except Exception as error:
                logger.error('文档发布失败 (%s)', type(error).__name__)
                item = {'document_id': doc.document_id, 'title': doc.title, 'error': '发布失败，请检查数据库后重试'}
            with self.lock:
                self.jobs[key]['items'].append(item)
        with self.lock:
            self.jobs[key].update(state='complete', current=None)


def workspace_router(config, principal):
    router = APIRouter(prefix='/api/workspace')
    Account = Annotated[str, Depends(principal)]

    @router.get('/session')
    def session(request: Request, owner: Account):
        retrieval = request.app.state.retrieval
        return {'principal': owner, 'graph_enabled': retrieval is not None and retrieval.graph is not None}

    @router.get('/documents')
    def documents(
        request: Request, owner: Account, kind: Kind | None = None,
        q: Annotated[str, Query(max_length=200)] = '', limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        store = request.app.state.store
        total, rows = store.list_documents(owner, kind, q.strip(), limit, offset)
        return {'total': total, 'documents': rows, 'snapshot': store.snapshot()}

    @router.get('/documents/{version_id}/fragments')
    def fragments(
        version_id: str, request: Request, owner: Account, offset: Annotated[int, Query(ge=0)] = 0,
    ):
        data = request.app.state.store.document_fragments(version_id, owner, 25, offset)
        if data is None:
            raise HTTPException(404, '未找到文档版本')
        return data

    @router.get('/contracts')
    def contracts(request: Request, owner: Account):
        return request.app.state.store.account_contracts(owner)

    @router.post('/imports', status_code=202)
    def start_import(body: ImportRequest, request: Request, owner: Account):
        jobs = request.app.state.import_jobs
        if jobs is None:
            raise HTTPException(503, '入库服务暂不可用')
        docs = []
        for index, raw in enumerate(body.documents, 1):
            try:
                docs.append(Document.model_validate({**raw, 'owner': owner, 'cloud_allowed': body.allow_cloud}))
            except ValidationError as error:
                first = error.errors(include_input=False, include_context=False)[0]
                field = '.'.join(str(value) for value in first['loc'])
                raise HTTPException(422, f'第 {index} 份文档 {field}：{first["msg"]}') from error
        if sum(len(doc.anchors) for doc in docs) > 2400:
            raise HTTPException(422, '一次最多提交 2400 个原文片段')
        return jobs.submit(owner, docs, body)

    @router.get('/imports/{job_id}')
    def import_status(job_id: UUID, request: Request, owner: Account):
        jobs = request.app.state.import_jobs
        if jobs is None:
            raise HTTPException(503, '入库服务暂不可用')
        return jobs.get(job_id, owner)

    @router.post('/retrieval')
    def search(body: SearchRequest, request: Request, owner: Account):
        retrieval = request.app.state.retrieval
        if retrieval is None:
            raise HTTPException(503, '检索服务暂不可用')
        snapshot = retrieval.store.snapshot()
        scope = {'snapshot': snapshot, 'principal': owner, 'contracts': body.contracts,
                 'allow_cloud_embedding': body.allow_cloud_embedding}
        kinds = [body.kind] if body.kind else ['statute', 'case', 'contract']
        task = Task(issue_id='I1', issue=body.query[:200], semantic=body.query, keywords=body.query,
                    kinds=kinds, exact_ref=body.exact_ref)
        corpus = retrieval.candidates(scope, kinds)
        channels = ['bm25', 'vector'] if body.mode == 'hybrid' else [body.mode]
        batches = {}
        if body.mode == 'graph' or (body.mode == 'hybrid' and body.include_graph):
            can_graph = retrieval.graph is not None and any(
                item.graph_version and item.kind in kinds for item in corpus
            )
            if not can_graph:
                batches['graph'] = {'hits': {}, 'status': 'unavailable', 'elapsed_ms': 0}
            elif body.mode == 'graph' or retrieval.route([task], corpus):
                channels = list(dict.fromkeys([*channels, 'graph']))
            else:
                batches['graph'] = {'hits': {}, 'status': 'skipped', 'elapsed_ms': 0}
        channels = [key for key in channels if key not in batches]
        shape = None
        if body.mode == 'graph' and body.graph_template != 'auto':
            shape = GraphShape(template=body.graph_template, role=body.graph_role)

        def run(channel):
            started = monotonic()
            with measure('retrieval.' + channel):
                data = retrieval.search(channel, [task], scope, corpus, shape,
                                        keep_statute_queries=channel == 'vector' and body.mode == 'hybrid',
                                        original_query=body.query if body.mode == 'hybrid' else None)
            return {**data, 'elapsed_ms': round((monotonic() - started) * 1000)}

        executor = request.app.state.search_workers
        pending = {key: executor.submit(copy_context().run, run, key) for key in channels}
        batches.update({key: future.result() for key, future in pending.items()})
        ranked = {key: value['hits'].get('I1', []) for key, value in batches.items()}
        if body.mode == 'hybrid' or body.exact_ref:
            supplemental = {}
            keys = merge_round(batches, [task], corpus, {}, retrieval=retrieval, revision=snapshot,
                               supplemental_hits=supplemental).get('I1', [])
            expansions = rrf(*(ranking for batch in batches.values()
                               for field in ('expanded_hits', 'topic_hits', 'hyde_hits')
                               for ranking in batch.get(field, {}).get('I1', [])))
            if expansions:
                primary = {key for channel in ('bm25', 'vector') for key in ranked.get(channel, [])}
                ranked['query_expansion'] = [key for key in expansions if key not in primary]
            if 'I1' in supplemental:
                ranked['statute_supplement'] = supplemental['I1']
        else:
            keys = ranked.get(body.mode, [])
        by_key = {item.id: item for item in corpus}
        missing = [key for key in keys if key not in by_key]
        if missing:
            for item in retrieval.store.list_evidence(snapshot, owner, body.contracts, anchor_ids=missing):
                by_key[item.id] = item
        hits = []
        for key in keys:
            item = by_key.get(key)
            if item:
                row = item.model_dump(mode='json', exclude={'text_hash', 'cloud_allowed', 'graph_version'})
                row['ranks'] = {channel: ids.index(key) + 1 for channel, ids in ranked.items() if key in ids}
                hits.append(row)
                if len(hits) == body.limit:
                    break
        statuses = {key: {'status': value['status'], 'elapsed_ms': value['elapsed_ms'], 'count': len(ranked[key])}
                    for key, value in batches.items()}
        performance = performance_snapshot()
        return {'snapshot': snapshot, 'channels': statuses, 'hits': hits,
                **({'performance': performance} if performance is not None else {})}

    return router
