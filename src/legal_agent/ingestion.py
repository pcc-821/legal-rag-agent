from contextlib import ExitStack

from neo4j.exceptions import DriverError, Neo4jError

from .domain import Anchor, Document
from .models import ModelUnavailable
from .runtime import graph_client


def format_embedding_passage(title: str, anchor: Anchor) -> str:
    """Format an anchor passage for embedding, including optional hierarchy breadcrumb and Doc2Query hints."""
    parts = [title]
    if anchor.hierarchy:
        parts.append(anchor.hierarchy)
    parts.append(anchor.locator)
    parts.append(anchor.text)
    if anchor.doc_queries:
        parts.append('常见咨询：' + '；'.join(anchor.doc_queries))
    return '\n'.join(parts)


def publish_document(config, store, models, doc: Document, *, text_only=False, silicon_vectors=False, with_graph=False):
    if silicon_vectors and doc.owner and not doc.cloud_allowed:
        raise ValueError('未授权发送云端的文档不能生成硅基向量')
    if with_graph and doc.kind != 'contract':
        raise ValueError('合同类型支持图谱抽取')
    embeddings = {}
    notices = []
    encoders = [] if text_only else ['local']
    if silicon_vectors:
        encoders.append('siliconflow')
    for encoder in encoders:
        vectors = []
        for offset in range(0, len(doc.anchors), 16):
            batch = doc.anchors[offset:offset + 16]
            try:
                vectors.extend(models.embed([format_embedding_passage(doc.title, a) for a in batch], encoder))
            except ModelUnavailable:
                notices.append(f'{encoder} 嵌入不可用，本次未写入该通道')
                break
        if len(vectors) == len(doc.anchors):
            embeddings[models.encoder_key(encoder)] = vectors
    graph_id = None
    if with_graph:
        with ExitStack() as stack:
            graph = graph_client(stack, config, write=True)
            if graph is None:
                notices.append('缺少 Neo4j 写入凭证，已发布合同全文')
            else:
                try:
                    graph.prepare()
                    graph_id = graph.build(doc, models)
                    if not graph_id:
                        notices.append('没有通过原文校验的图谱事实，已发布合同全文')
                except (DriverError, Neo4jError, ModelUnavailable, ValueError) as error:
                    notices.append(f'图谱构建延后，已发布合同全文（{type(error).__name__}）')
    key = store.publish(doc, embeddings, graph_id)
    return {'document_id': doc.document_id, 'version_id': key, 'title': doc.title,
            'encoders': list(embeddings), 'graph_ready': bool(graph_id), 'notices': notices}
