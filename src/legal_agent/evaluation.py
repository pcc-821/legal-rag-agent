import re
from collections import Counter
from math import ceil
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from pydantic import Field

from .config import Settings
from .domain import Kind, Record
from .workflow import DISCLAIMER, EXCLUSIVE_RULE, exact_statute_request, is_answer_statement

PERFORMANCE_HEADER = {'X-Legal-Performance': '1'}


class ExpectedPoint(Record):
    label: str
    patterns: list[str] = Field(min_length=1)
    sources: list[tuple[str, str]] = Field(default_factory=list)


class Scenario(Record):
    id: str
    question: str
    contracts: list[str] = Field(default_factory=list)
    replies: list[str] = Field(default_factory=list, max_length=2)
    expected_mode: str | list[str] | None = None
    expected_sources: list[str] = Field(default_factory=list)
    expected_clarifications: int | None = None
    expected_points: list[ExpectedPoint] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    allowed_source_kinds: list[Kind] | None = None
    expected_needs_contract: bool | None = None


class RetrievalScenario(Record):
    id: str
    query: str
    kind: Kind
    exact_ref: str | None = None
    contracts: list[str] = Field(default_factory=list)
    expect: list[tuple[str, str]] = Field(min_length=1)
    exclude_documents: list[str] = Field(default_factory=list)


def latency_summary(samples: list[float]) -> dict:
    if not samples:
        return {}
    ordered = sorted(samples)
    return {f'p{percent}_ms': round(ordered[ceil(len(ordered) * percent / 100) - 1], 1)
            for percent in (50, 95)}


def combine_performance(events):
    stages = {}
    counters = Counter()
    for event in events:
        for key, value in event['stages'].items():
            stage = stages.setdefault(key, {'calls': 0, 'elapsed_ms': 0})
            stage['calls'] += value['calls']
            stage['elapsed_ms'] = round(stage['elapsed_ms'] + value['elapsed_ms'], 2)
        counters.update(event['events'])
    if not events:
        return {'index_state': 'unmeasured'}
    index = 'cold' if 'retrieval.bm25_build' in stages else 'warm' if 'retrieval.bm25' in stages else 'skipped'
    return {'stages': stages, 'events': dict(counters), 'index_state': index,
            'text_model_calls': sum(row['calls'] for key, row in stages.items() if key.startswith('model.')),
            'extra_retrieval_rounds': counters['retrieval.rewrites']}


def grouped_latency(rows):
    groups = {}
    for row in rows:
        key = (row['category'], row['performance']['index_state'])
        groups.setdefault(key, []).append(row)
    return [{'category': category, 'index_state': index, 'samples': len(group),
             **latency_summary([row['elapsed_ms'] for row in group]),
             'stage_latency': {stage: {'samples': len(samples), **latency_summary(samples)}
                               for stage in sorted({key for row in group for key in row['performance'].get('stages', {})})
                               if (samples := [row['performance']['stages'][stage]['elapsed_ms'] for row in group
                                               if stage in row['performance'].get('stages', {})])}}
            for (category, index), group in sorted(groups.items())]


def _local_client(config: Settings, base_url: str, owner: str) -> httpx.Client:
    address = urlsplit(base_url)
    if address.hostname not in {'127.0.0.1', 'localhost', '::1'}:
        raise ValueError('样例评测仅连接本机服务')
    token = config.api_tokens[owner].get_secret_value()
    model_timeout = max(config.model_timeout, config.ollama_fallback_timeout if config.ollama_fallback_model else 0)
    read_timeout = max(240.0, 3 * config.judge_timeout + 3 * model_timeout)
    return httpx.Client(base_url=base_url, timeout=httpx.Timeout(read_timeout, connect=5.0), trust_env=False,
                        headers={'Authorization': 'Bearer ' + token})


def evaluate_retrieval(config: Settings, path: Path, base_url: str, owner: str) -> dict:
    scenarios = [RetrievalScenario.model_validate_json(line) for line in
                 path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    rows = []
    with _local_client(config, base_url, owner) as client:
        for scenario in scenarios:
            started = perf_counter()
            response = client.post('/api/workspace/retrieval', json={
                'query': scenario.query, 'kind': scenario.kind, 'exact_ref': scenario.exact_ref,
                'contracts': scenario.contracts, 'limit': 12,
            }, headers=PERFORMANCE_HEADER)
            elapsed_ms = (perf_counter() - started) * 1000
            response.raise_for_status()
            result = response.json()
            hits = result['hits']
            targets = set(scenario.expect)
            visible = {(row['document_id'], row['anchor']['locator']) for row in hits[:5]}
            leaked = sorted({row['document_id'] for row in hits}.intersection(scenario.exclude_documents))
            ranks = [i for i, row in enumerate(hits, 1) if (row['document_id'], row['anchor']['locator']) in targets]
            rows.append({'id': scenario.id, 'snapshot': result['snapshot'], 'expected_in_top5': targets <= visible,
                         'ranks': ranks, 'excluded_documents_returned': leaked,
                         'elapsed_ms': round(elapsed_ms, 1),
                         'category': scenario.kind,
                         'performance': combine_performance([result['performance']] if 'performance' in result else []),
                         'channel_elapsed_ms': {key: value['elapsed_ms'] for key, value in result['channels'].items()},
                         'channels': {key: value['status'] for key, value in result['channels'].items()}})
    stable = bool(rows) and len({row['snapshot'] for row in rows}) == 1
    hit_count = sum(row['expected_in_top5'] for row in rows)
    return {'cases': len(rows), 'passed': stable and hit_count == len(rows)
            and not any(row['excluded_documents_returned'] for row in rows), 'snapshot_stable': stable,
            'expected_in_top5': hit_count, 'latency': latency_summary([row['elapsed_ms'] for row in rows]),
            'latency_by_category': grouped_latency(rows),
            'results': rows}


def score_coverage(scenario: Scenario, event: dict) -> dict:
    citations = {source['id']: (source['title'], source['locator']) for source in event.get('sources', [])}
    claims = event.get('claims', [])
    points = {}
    for point in scenario.expected_points:
        relevant = [claim for claim in claims if all(re.search(pattern, claim['text']) for pattern in point.patterns)]
        points[point.label] = any(set(point.sources) <= {citations[key] for key in claim['evidence_ids'] if key in citations}
                                  for claim in relevant)
    visible_text = '\n'.join([*(claim['text'] for claim in claims), *event.get('gaps', [])])
    return {
        'points': points,
        'forbidden_matches': [pattern for pattern in scenario.forbidden_patterns if re.search(pattern, visible_text)],
        'question_claims': sum(not is_answer_statement(claim['text']) for claim in claims),
        'unexpected_source_kinds': sorted({row['kind'] for row in event.get('sources', [])}
                                          - set(scenario.allowed_source_kinds)) if scenario.allowed_source_kinds is not None else [],
        'contract_scope_match': (scenario.expected_needs_contract is None
                                 or scenario.expected_needs_contract == event.get('needs_contract', False)),
    }


def evaluate(config: Settings, path: Path, base_url: str, owner: str, *, case_ids: list[str] | None = None,
             repeats: int = 1) -> dict:
    if repeats < 1:
        raise ValueError('重复执行次数至少为 1')
    scenarios = [Scenario.model_validate_json(line) for line in
                 path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if case_ids:
        selected = set(case_ids)
        if not selected <= {scenario.id for scenario in scenarios}:
            raise ValueError(f'评测题不存在：{sorted(selected - {scenario.id for scenario in scenarios})}')
        scenarios = [scenario for scenario in scenarios if scenario.id in selected]
    totals = Counter()
    rows = []
    with _local_client(config, base_url, owner) as client:
        health = client.get('/health')
        health.raise_for_status()
        snapshot = health.json()['knowledge_snapshot']
        for iteration, scenario in ((number, case) for number in range(1, repeats + 1) for case in scenarios):
            started = perf_counter()
            response = client.post('/api/consultations', json={
                'question': scenario.question, 'contracts': scenario.contracts,
            }, headers=PERFORMANCE_HEADER)
            response.raise_for_status()
            event = response.json()
            measurements = [event['performance']] if 'performance' in event else []
            asked = []
            while event['status'] == 'clarification' and len(asked) < len(scenario.replies):
                reply = scenario.replies[len(asked)]
                asked.append(event['questions'])
                response = client.post(f'/api/consultations/{event["thread_id"]}/resume', json={
                    'interrupt_id': event['interrupt_id'], 'reply': reply,
                }, headers=PERFORMANCE_HEADER)
                response.raise_for_status()
                event = response.json()
                if 'performance' in event:
                    measurements.append(event['performance'])
            elapsed_ms = (perf_counter() - started) * 1000
            if event['status'] == 'clarification':
                asked.append(event['questions'])
            sources = event.get('sources', [])
            claims = event.get('claims', [])
            locators = {source['locator'] for source in sources}
            cited_ids = {source_id for claim in claims for source_id in claim['evidence_ids']}
            cited_locators = {source['locator'] for source in sources if source['id'] in cited_ids}
            resolved = sum(client.get(
                f'/api/consultations/{event["thread_id"]}/sources/{source["id"]}',
            ).is_success for source in sources)
            expected = set(scenario.expected_sources)
            modes = scenario.expected_mode if isinstance(scenario.expected_mode, list) else [scenario.expected_mode]
            result = {
                'id': scenario.id, 'iteration': iteration, 'status': event['status'], 'mode': event.get('mode'),
                'category': ('contract' if scenario.contracts else 'exact' if (
                    exact_statute_request(scenario.question) or EXCLUSIVE_RULE.match(scenario.question)) else 'general'),
                'performance': combine_performance(measurements),
                'elapsed_ms': round(elapsed_ms, 1),
                'clarifications': asked, 'citations': len(sources), 'locatable': resolved,
                'expected_source_matches': len(expected.intersection(cited_locators)),
                'retrieved_expected_matches': len(expected.intersection(locators)),
                'expected_sources': len(expected), 'claims': claims,
                'gaps': event.get('gaps', []),
                'answered': bool(claims),
                'mode_match': scenario.expected_mode is None or event.get('mode') in modes,
                'clarification_match': scenario.expected_clarifications is None
                or scenario.expected_clarifications == len(asked),
                'disclaimer_ok': event['status'] != 'complete' or event.get('disclaimer') == DISCLAIMER,
                **score_coverage(scenario, event),
            }
            result['passed'] = (result['mode_match'] and result['clarification_match'] and result['disclaimer_ok']
                                and result['expected_sources'] == result['expected_source_matches']
                                and result['citations'] == result['locatable'] and all(result['points'].values())
                                and not result['forbidden_matches'] and not result['unexpected_source_kinds']
                                and not result['question_claims'] and result['contract_scope_match'])
            rows.append(result)
            totals.update({key: int(result[key]) for key in (
                'citations', 'locatable', 'expected_source_matches', 'retrieved_expected_matches',
                'expected_sources', 'answered', 'mode_match', 'clarification_match', 'disclaimer_ok',
            )})
        latest = client.get('/health')
        latest.raise_for_status()
    stable = snapshot == latest.json()['knowledge_snapshot']
    passed = stable and bool(rows) and all(row['passed'] for row in rows)
    return {'snapshot': snapshot, 'snapshot_stable': stable, 'passed': passed,
            'cases': len(rows), 'totals': dict(totals),
            'latency': latency_summary([row['elapsed_ms'] for row in rows]),
            'latency_by_category': grouped_latency(rows), 'results': rows}
