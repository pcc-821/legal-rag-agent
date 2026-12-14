import argparse
import json
import sys
from pathlib import Path

from psycopg import Error as DatabaseError
from psycopg_pool import PoolTimeout

from .case_import import sync_guiding_cases
from .config import Settings
from .domain import Document
from .enrichment import enrich_statutes_in_store, reindex_vectors_in_store
from .evaluation import evaluate, evaluate_retrieval
from .ingestion import publish_document
from .mcp_server import MCPToolRegistry, serve_stdio
from .retrieval import Retrieval
from .runtime import checkpoints, core
from .scale_import import load_public_snapshot, ollama_digest, publish_public_snapshot


def build_public_bm25(store, models, *, publication=False):
    try:
        revision = store.snapshot()
        paths = Retrieval(store, models, None).build_public_indexes(revision)
    except (DatabaseError, PoolTimeout, OSError) as error:
        if not publication:
            raise
        print(f'资料已发布，公开 BM25 索引构建未完成 ({type(error).__name__})。可用 build-bm25 重试。', file=sys.stderr)
        return None
    return {'snapshot': revision, 'indexes': paths}


def ingest(config, path, text_only, silicon_vectors, with_graph):
    doc = Document.model_validate_json(path.read_text(encoding='utf-8-sig'))
    with core(config) as (store, models, _):
        result = publish_document(config, store, models, doc, text_only=text_only,
                                  silicon_vectors=silicon_vectors, with_graph=with_graph and doc.kind == 'contract')
        if doc.owner is None and doc.kind in {'statute', 'case'}:
            build_public_bm25(store, models, publication=True)
    for notice in result['notices']:
        print(notice, file=sys.stderr)
    print(f'文档 {doc.document_id} 版本 {result["version_id"]}')
    print(f'本次写入的向量 {", ".join(result["encoders"]) or "无"}，图谱 {"就绪" if result["graph_ready"] else "未构建"}')


def ingest_batch(config, opts):
    docs = [Document.model_validate_json(line) for line in
            opts.path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    with core(config) as (store, models, _):
        for doc in docs:
            if opts.contract_owner and doc.kind == 'contract':
                doc = doc.model_copy(update={'owner': opts.contract_owner})
            result = publish_document(config, store, models, doc, text_only=opts.text_only,
                                      with_graph=opts.graph and doc.kind == 'contract')
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if any(doc.owner is None and doc.kind in {'statute', 'case'} for doc in docs):
            build_public_bm25(store, models, publication=True)


def main():
    parser = argparse.ArgumentParser(description='中文法律咨询资料和数据库管理')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('init-db')
    sub.add_parser('build-bm25', help='离线构建当前公开法规和案例的 BM25 索引')
    load = sub.add_parser('ingest')
    load.add_argument('path', type=Path)
    load.add_argument('--text-only', action='store_true')
    load.add_argument('--silicon-vectors', action='store_true')
    load.add_argument('--graph', action='store_true')
    batch = sub.add_parser('ingest-batch')
    batch.add_argument('path', type=Path)
    batch.add_argument('--text-only', action='store_true')
    batch.add_argument('--graph', action='store_true')
    batch.add_argument('--contract-owner')
    public = sub.add_parser('ingest-public-snapshot')
    public.add_argument('path', type=Path)
    public.add_argument('--apply', action='store_true')
    public.add_argument('--expected-revision', type=int, help='仅在知识库仍为指定验收版本时发布')
    revoke = sub.add_parser('revoke-contract')
    revoke.add_argument('document_id')
    revoke.add_argument('--owner', required=True)
    sub.add_parser('mcp-server', help='启动标准 stdio JSON-RPC 2.0 法律计算器/类案/法条 MCP 服务')
    enrich = sub.add_parser('enrich-statutes', help='离线提取法条编章节层级与 Doc2Query 口语问法（支持本机零成本 Ollama）')
    enrich.add_argument('--core-only', action='store_true', help='仅增强高频核心法律与司法解释')
    enrich.add_argument('--doc-queries', action='store_true', help='额外生成 Doc2Query 口语问法')
    enrich.add_argument('--cloud-llm', action='store_true', help='改用云端 light 模型生成 Doc2Query（默认使用本机 Ollama）')
    enrich.add_argument('--limit', type=int, default=0, help='最多处理条文数（0 表示不限）')
    enrich.add_argument('--dry-run', action='store_true')
    reindex = sub.add_parser('reindex-vectors', help='断点续跑重建本地/云端向量索引（支持 MRL 1024 维共存）')
    reindex.add_argument('--encoder', choices=('local', 'siliconflow'), default='local')
    reindex.add_argument('--batch-size', type=int, default=32)
    reindex.add_argument('--limit', type=int, default=0)
    reindex.add_argument('--force', action='store_true')
    cases_cmd = sub.add_parser('sync-guiding-cases', help='从最高人民法院官网同步公开指导性案例并向量化入库')
    cases_cmd.add_argument('--output', type=Path, default=Path('data/cases/spc-guiding-cases.jsonl'))
    cases_cmd.add_argument('--max-pages', type=int, default=16)
    cases_cmd.add_argument('--limit', type=int, default=0)
    cases_cmd.add_argument('--dry-run', action='store_true')
    for command in ('eval', 'eval-retrieval'):
        evaluation = sub.add_parser(command)
        evaluation.add_argument('path', type=Path)
        evaluation.add_argument('--url', default='http://127.0.0.1:8000')
        evaluation.add_argument('--owner', default='demo')
        evaluation.add_argument('--check', action='store_true')
        if command == 'eval':
            evaluation.add_argument('--case', action='append', help='只评测所选题号，允许重复指定')
            evaluation.add_argument('--repeat', type=int, default=1, help='在同一服务上重复整套选题')
    opts = parser.parse_args()
    config = Settings()
    if opts.command == 'init-db':
        with core(config) as (store, _, _), checkpoints(config) as saver:
            store.setup()
            saver.setup()
    elif opts.command == 'build-bm25':
        with core(config) as (store, models, _):
            print(json.dumps(build_public_bm25(store, models), ensure_ascii=False, indent=2))
    elif opts.command == 'mcp-server':
        try:
            with core(config) as (store, models, _):
                store.snapshot()
                retrieval = Retrieval(store, models, None)
                serve_stdio(MCPToolRegistry(store=store, retrieval=retrieval))
        except (DatabaseError, PoolTimeout, OSError):
            print('知识库暂不可用，MCP 服务降级为独立计算器模式运行。', file=sys.stderr)
            serve_stdio(MCPToolRegistry())
    elif opts.command == 'enrich-statutes':
        with core(config) as (store, models, _):
            summary = enrich_statutes_in_store(
                store, models,
                core_only=opts.core_only,
                with_doc_queries=opts.doc_queries,
                local_llm=not opts.cloud_llm,
                limit=opts.limit,
                dry_run=opts.dry_run,
            )
            if not opts.dry_run:
                summary['bm25'] = build_public_bm25(store, models, publication=True)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif opts.command == 'reindex-vectors':
        with core(config) as (store, models, _):
            summary = reindex_vectors_in_store(
                store, models, opts.encoder,
                batch_size=opts.batch_size, limit=opts.limit, force=opts.force,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif opts.command == 'sync-guiding-cases':
        with core(config) as (store, models, _):
            summary = sync_guiding_cases(
                config, store, models,
                output_path=opts.output,
                max_pages=opts.max_pages,
                limit=opts.limit,
                dry_run=opts.dry_run,
            )
            if not opts.dry_run and summary['published_cases'] > 0:
                summary['bm25'] = build_public_bm25(store, models, publication=True)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif opts.command == 'revoke-contract':
        with core(config) as (store, _, _):
            print(f'已撤销 {store.revoke_contract(opts.document_id, opts.owner)} 个合同版本')
    elif opts.command in {'eval', 'eval-retrieval'}:
        if opts.command == 'eval':
            result = evaluate(config, opts.path, opts.url, opts.owner, case_ids=opts.case, repeats=opts.repeat)
        else:
            result = evaluate_retrieval(config, opts.path, opts.url, opts.owner)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if opts.check and not result['passed']:
            raise SystemExit(1)
    elif opts.command == 'ingest-batch':
        ingest_batch(config, opts)
    elif opts.command == 'ingest-public-snapshot':
        with core(config) as (store, models, _):
            snapshot = load_public_snapshot(opts.path, ollama_digest(models), models.encoder_key('local'))
            result = {
                'snapshot_date': snapshot.date, 'public_statutes': len(snapshot.statutes),
                'anchors': sum(len(item.vector_rows) for item in snapshot.statutes),
                'source_checked_from': min(item.document.verified_on for item in snapshot.statutes).isoformat(),
                'source_checked_through': max(item.document.verified_on for item in snapshot.statutes).isoformat(),
                'dry_run': not opts.apply,
            }
            if opts.apply:
                result.update(publish_public_snapshot(store, snapshot, expected_revision=opts.expected_revision))
                indexes = build_public_bm25(store, models, publication=True)
                if indexes is not None:
                    result['bm25'] = indexes
            print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        ingest(config, opts.path, opts.text_only, opts.silicon_vectors, opts.graph)


if __name__ == '__main__':
    main()
