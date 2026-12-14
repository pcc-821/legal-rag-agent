import logging
import operator
import re
from collections import Counter
from datetime import date
from threading import Lock
from time import perf_counter
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Overwrite, Send, interrupt

from . import bankruptcy, consultation_topics, labor_dismissal, prompts, statute_coverage
from .case_search import CaseSearchService
from .domain import Audit, Claim, ConsultationAudit, ConsultationPlan, CoverageAudit, Draft, Intent, Judgment, Plan, RepairAudit, RuleDraft, RuleSetDraft, ScopedTask, Task, TriagePlan
from .legal_tools import auto_calculate_from_context
from .models import ModelUnavailable, Models
from .performance import count, measure, timed
from .retrieval import Retrieval, effective, evidence_for_judge, in_force, merge_round, pin_statutes
from .skill_guidance import advisory_blueprint, consultation_guidance, guidance, is_general_rule_consultation
from .store import digest

logger = logging.getLogger(__name__)
DISCLAIMER = '仅供参考，不构成正式法律意见'
EXPLICIT_FOREIGN_LAW = re.compile(
    r'^\s*(?:请\s*)?(?:只|仅)(?:依据|适用|按|根据)'
    r'(?:美国(?:加州|加利福尼亚州)?|英国|日本|韩国|法国|德国|加拿大|澳大利亚|新加坡)(?:的)?(?:法律|法)'
)
EXCLUSIVE_CASE = re.compile(r'^\s*(?:请\s*)?(?:仅|只)(?:介绍|说明|解读)\s*(指导性?案例\s*\d+\s*号)')
SPECIFIC_CONTRACT = re.compile(r'(?:这份|该份?|本份?|上述|所选|选中的|我(?:已)?上传的)[^，。！？、\s]{0,12}?合同(?!法)')
CONTRACT_TEXT_ONLY = re.compile(
    r'(?:只|仅)(?:看|核对|按|依据|根据|回答|对照)(?:\s*(?:这份|该份?|本份?|所选|选中的)[^，。！？、\s]{0,12}?)?\s*合同(?!法)'
    r'|(?:按|依据)[\s这所选中的份该本]{0,10}合同(?:的)?(?:文字|原文)'
)
EXCLUSIVE_RULE = re.compile(
    r'^\s*(?:请\s*)?(?:仅|只)(?:依据|按|根据)\s*《[^》]{1,100}》\s*'
    r'第[零〇一二三四五六七八九十百千0-9]+条(?:第[零〇一二三四五六七八九十百千0-9]+款)?\s*'
    r'(?:说明|解释|介绍|列出)'
)
EXACT_RULE_QUESTION = re.compile(
    r'\s*(?:请\s*)?(?:(?:仅|只)(?:依据|按|根据)\s*)?《([^《》]{1,100})》\s*'
    r'(第[零〇一二三四五六七八九十百千0-9]+条)\s*'
    r'(?:(?:说明|解释|介绍)(?:一下)?(?:该条规定|本条规定|条文含义|该条|本条)?|是什么意思|怎么理解)\s*[。！？!?]?\s*'
)
SINGLE_GENERAL_RULE_QUESTION = re.compile(
    r'(?:[^，。；！？、,:;?!]{1,28}(?:(?:何时|什么时候)(?:成立|设立|生效|消灭|终止)'
    r'|在(?:什么|哪些|哪几种)(?:情况|情形)下(?:可以|应当|能够|有权)[^，。；！？、,:;?!]{1,28})'
    r'|在?(?:什么|哪些|哪几种)(?:情况|情形)下[^，。；！？、,:;?!]{1,28}(?:成立|设立|生效|消灭|终止))[？?]?'
)
SPECIFIC_SITUATION = re.compile(r'我|本人|本案|该案|这份|该份|本份|这笔|上述|已经|此前|去年|今年|\d')
SINGLE_RULE_EXCLUSIONS = re.compile(
    r'双方|如果|假如|并|以及|同时|或者|还是|另一个|分别|如何|怎么|是否|能否|案例|判决'
)
RULE_CALCULATION = re.compile(r'(?:如何|怎么)计算|计算(?:方式|方法|规则)')
EXPLICIT_DATE_CUE = re.compile(r'\d{4}|(?:去|今|明|前|本)年|\d{1,2}\s*[月日号天]|昨天|前天|上周|上月|当时|此前')
EXACT_TEXT_QUESTION = re.compile(
    r'\s*(?:请\s*)?(?:展示|显示|列出|查看|查阅|贴出|给我看|只看|看一下)?\s*'
    r'《([^《》]{1,100})》\s*(第[零〇一二三四五六七八九十百千0-9]+条)\s*(?:的)?(?:原文|全文)\s*[。！？!?]?\s*'
)
STATUTE_NAMES = {
    '民法典': consultation_topics.CIVIL,
    '劳动合同法': consultation_topics.LABOR,
    '劳动争议调解仲裁法': consultation_topics.ARBITRATION,
    '消费者权益保护法': consultation_topics.CONSUMER,
    '公司法': consultation_topics.COMPANY,
    '企业破产法': consultation_topics.BANKRUPTCY,
}


def exact_statute_request(question: str):
    match = EXACT_TEXT_QUESTION.fullmatch(question)
    if not match:
        match = EXACT_RULE_QUESTION.fullmatch(question)
        mode = 'explain'
    else:
        mode = 'text'
    if not match:
        return None
    title, locator = match.groups()
    if locator[1:-1].isascii():
        number = int(locator[1:-1])
        if not 0 < number < 10000:
            return None
        parts = []
        gap = False
        for digit, unit in zip(str(number), '千百十个'[-len(str(number)):], strict=True):
            if digit == '0':
                gap = bool(parts)
                continue
            if gap:
                parts.append('零')
                gap = False
            if digit != '1' or unit != '十' or parts:
                parts.append('零一二三四五六七八九'[int(digit)])
            if unit != '个':
                parts.append(unit)
        locator = '第' + ''.join(parts) + '条'
    return mode, STATUTE_NAMES.get(title, title), locator


def is_single_general_rule(question: str) -> bool:
    return bool(SINGLE_GENERAL_RULE_QUESTION.fullmatch(question.strip())
                and not (SPECIFIC_SITUATION.search(question) or SINGLE_RULE_EXCLUSIONS.search(question)))


def _issue_ngrams(text: str) -> set[str]:
    clean = re.sub(r'[\s，,。！？?!；;、：:（）()《》“”"\'的与及和是否能否可以]+', '', text)
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i:i + 2] for i in range(len(clean) - 1)}


def _similar_issue(a: str, b: str) -> bool:
    if a.strip() == b.strip():
        return True
    ga, gb = _issue_ngrams(a), _issue_ngrams(b)
    if not ga or not gb:
        return False
    inter = len(ga & gb)
    union = len(ga | gb)
    return (inter / union) >= 0.72 or (min(len(ga), len(gb)) >= 4 and inter / min(len(ga), len(gb)) >= 0.85)


def requested_tasks(plan, question):
    """Use explicit links for paraphrases. Keep distinct requests even if they cite the same article."""
    tasks = {}
    for row in plan.tasks:
        task = Task.model_validate(row.model_dump(include=set(Task.model_fields)))
        if row.scope == 'extension':
            continue
        duplicate = tasks.get(row.duplicate_of) if row.scope == 'duplicate' else None
        if duplicate is None:
            duplicate = next((item for item in tasks.values() if _similar_issue(item.issue, task.issue)), None)
        if duplicate and (set(duplicate.required_kinds) == set(task.required_kinds)
                          and duplicate.relevant_on == task.relevant_on and duplicate.exact_ref == task.exact_ref):
            tasks[duplicate.issue_id] = duplicate.model_copy(update={
                'keywords': ' '.join(dict.fromkeys([duplicate.keywords, task.keywords]))[:300],
                'law_refs': list(dict.fromkeys([*duplicate.law_refs, *task.law_refs]))[:6],
                'kinds': list(dict.fromkeys([*duplicate.kinds, *task.kinds])),
            })
        else:
            tasks.setdefault(task.issue_id, task)
    # A bare request for the legal basis supports the substantive answer through its citations.
    if len(tasks) > 1:
        basis = [key for key, task in tasks.items() if re.fullmatch(
            r'(?:[^，。！？]{0,16}的)?(?:相关|适用|其|相应|具体|直接|该行为的|上述行为的)*(?:的)?'
            r'(?:法律|法规|法条)依据(?:上的差异|是什么|有哪些|为何)?[？?]?',
            task.issue.strip()) and set(task.kinds) <= {'case', 'statute'}]
        if basis and len(tasks) - len(basis) >= 1:
            primary_key = next(key for key in tasks if key not in basis)
            primary = tasks[primary_key]
            keywords = [primary.keywords]
            refs = list(primary.law_refs)
            for key in basis:
                extra = tasks.pop(key)
                keywords.extend(filter(None, [extra.exact_ref, extra.keywords]))
                refs.extend(extra.law_refs)
            tasks[primary.issue_id] = primary.model_copy(update={
                'keywords': ' '.join(dict.fromkeys(keywords))[:300], 'law_refs': list(dict.fromkeys(refs))[:6],
            })
    # A single request for legality, validity, liability, target party, or rule comparison is one answer obligation.
    normalized_q = ' '.join(question.strip().splitlines())
    first_line = question.strip().splitlines()[0].strip() if question.strip() else ''
    candidate_q = first_line if len(first_line) >= 8 and first_line.endswith(('?', '？')) else normalized_q
    single = re.fullmatch(
        r'([^。！？!?；;]{1,220}?)(?:合法吗|是否合法|有效吗|是否有效|无效吗|是否无效|成立吗|是否成立'
        r'|是否成立[/、或]有效|应承担何种责任|(?:是否|应否|需要)?承担[^，,？?；;]{0,14}(?:责任|义务|赔偿)吗?'
        r'|(?:可以|能否|能不能|有权)[^，,？?；;]{1,22}吗|可以告谁|告谁|由谁(?:承担|负责)'
        r'|有什么(?:差别|区别|不同|影响|后果)吗?)[？?]?',
        candidate_q,
    )
    first = next(iter(tasks.values()), None)
    dates = {task.relevant_on for task in tasks.values() if task.relevant_on}
    if (len(tasks) > 1 and single
            and not re.search(r'分别|如何|怎么|哪些|能否|是否|能不能|可不可以|以及|各自|还是|吗|案例|判决|裁定|[、]', single[1])
            and any('statute' in task.kinds for task in tasks.values())
            and len(dates) <= 1 and all(set(task.kinds) <= {'case', 'statute'} for task in tasks.values())):
        refs = {task.exact_ref for task in tasks.values()}
        return [first.model_copy(update={
            'issue': candidate_q, 'semantic': candidate_q,
            'exact_ref': first.exact_ref if len(refs) == 1 else None,
            'relevant_on': next(iter(dates), None),
            'keywords': ' '.join(dict.fromkeys(value for task in tasks.values()
                                               for value in (task.exact_ref, task.keywords) if value))[:300],
            'kinds': list(dict.fromkeys(kind for task in tasks.values() for kind in task.kinds)),
            'required_kinds': ['statute'] if any('statute' in task.required_kinds for task in tasks.values()) else [],
            'law_refs': list(dict.fromkeys(ref for task in tasks.values() for ref in task.law_refs))[:6],
        })]
    asks_for_case = bool(re.search(r'案例|判例|类案|指导性案例|裁判规则|司法实践|判决|裁定|法院怎么判', question))
    result_tasks = []
    for task in tasks.values():
        if not asks_for_case and 'statute' in task.kinds and 'case' in task.required_kinds:
            task = task.model_copy(update={'required_kinds': [k for k in task.required_kinds if k != 'case']})
        result_tasks.append(task)
    return result_tasks


def fee_allocation_question(question):
    return re.fullmatch(r'(?:请问)?[^，,、；;和或与？?。]{1,15}(?:需要|是否需要|是否应当)承担'
                        r'[^，,、；;和或与？?。]{1,20}费(?:用)?吗?[？?]?', question.strip()) is not None


FEE_SOURCE_LIMIT = re.compile(
    r'但(?:条文|原文|材料|依据)?(?:未|没有)(?:明确|指定|规定|说明)'
    r'[^。；;]{0,35}(?:责任[方人]|承担|分担|收费标准|费用标准|具体情况)'
)


def asks_for_general_rule(question):
    if re.search(r'昨天|前天|上周|上月|当天|当时|这次|这起|这名|这家|该次|该报道|该记者|某人|某甲|某乙|某记者|某报', question):
        return False
    return is_single_general_rule(question) or (
        not SPECIFIC_SITUATION.search(question)
        and re.fullmatch(r'[^。！？?!；;]{1,180}的[，,](?:是否|应否)承担[^。！？?!；;，,]{1,15}责任[？?]?',
                         question.strip()) is not None
    )


class ConsultationState(TypedDict, total=False):
    scope: dict
    question: str
    as_of: str
    intent: dict
    triage_tasks: list[dict]
    replies: list[str]
    questions: list[str]
    clarification_count: int
    tasks: list[dict]
    issues: dict[str, dict]
    attempted: list[str]
    round_no: int
    graph_issues: list[str]
    retained: dict[str, list[str]]
    confirmed_rules: dict[str, list[str]]
    batches: Annotated[dict, operator.or_]
    supplemental_statutes: dict[str, list[str]]
    judgment: dict
    judge_evidence: dict
    claims: list[dict]
    accepted: list[dict]
    failed: list[dict]
    verification_feedback: dict[str, dict[str, str]]
    removed_issues: list[str]
    missing_issues: list[str]
    coverage_gaps: dict[str, list[str]]
    coverage_point_sources: dict[str, dict[str, list[str]]]
    coverage_unchecked: list[str]
    coverage_authority_gaps: dict[str, str]
    coverage_confirmed: list[str]
    repaired: bool
    audit_retried: bool
    bankruptcy_remedy: bool
    guided_topics: bool
    labor_performance_dismissal: bool
    statute_coverage: bool
    outcome: str
    unavailable_stage: str
    result: dict
    lookup_notice: str
    turn: int
    ended: bool
    followup: dict


class ConsultationRun:
    """Share candidates within one invocation without putting raw text in worker checkpoints."""

    def __init__(self, *, on_advisory_delta=None):
        self._lock = Lock()
        self._key = None
        self._corpus = []
        self._scope_key = None
        self._by_id = {}
        self.on_advisory_delta = on_advisory_delta

    def corpus(self, retrieval, scope, round_no, kinds):
        scope_key = (scope['snapshot'], scope['principal'], tuple(scope['contracts']))
        key = (round_no, *scope_key)
        with self._lock:
            if key != self._key:
                started = perf_counter()
                self._corpus = retrieval.candidates(scope, kinds)
                self._key = key
                if scope_key != self._scope_key:
                    self._scope_key = scope_key
                    self._by_id = {}
                for item in self._corpus:
                    self._by_id[item.id] = item
                logger.info('咨询语料加载：round=%d anchors=%d elapsed_ms=%.1f',
                            round_no, len(self._corpus), (perf_counter() - started) * 1000)
            return self._corpus

    def by_ids(self, store, scope, anchor_ids):
        if not anchor_ids:
            return []
        scope_key = (scope['snapshot'], scope['principal'], tuple(scope['contracts']))
        ordered_ids = list(dict.fromkeys(anchor_ids))
        with self._lock:
            if scope_key != self._scope_key:
                self._scope_key = scope_key
                self._by_id = {}
            missing = [key for key in ordered_ids if key not in self._by_id]
        if missing:
            loaded = store.list_evidence(scope['snapshot'], scope['principal'], scope['contracts'],
                                         anchor_ids=missing)
            with self._lock:
                if scope_key == self._scope_key:
                    for item in loaded:
                        self._by_id[item.id] = item
        else:
            count('workflow.evidence_cache_hit', len(ordered_ids))
        with self._lock:
            return [self._by_id[key] for key in ordered_ids if key in self._by_id]


def missing_contract_selection(state) -> bool:
    return not state.get('scope', {}).get('contracts') and bool(SPECIFIC_CONTRACT.search(state.get('question', '')))


def reset_research() -> dict:
    return {'round_no': 0, 'attempted': [], 'tasks': [], 'triage_tasks': [], 'issues': {}, 'graph_issues': [], 'confirmed_rules': {},
            'batches': Overwrite({}), 'supplemental_statutes': {},
            'judgment': {}, 'judge_evidence': {}, 'accepted': [], 'claims': [],
            'failed': [], 'verification_feedback': {}, 'removed_issues': [], 'missing_issues': [],
            'repaired': False, 'audit_retried': False, 'coverage_gaps': {}, 'coverage_point_sources': {},
            'coverage_unchecked': [],
            'coverage_authority_gaps': {}, 'coverage_confirmed': [],
            'bankruptcy_remedy': False, 'guided_topics': False, 'labor_performance_dismissal': False,
            'statute_coverage': False,
            'unavailable_stage': '', 'lookup_notice': '', 'result': {}}


def recent_replies(state) -> list[str]:
    replies = []
    remaining = 8000
    for reply in reversed(state.get('replies', [])):
        if len(reply) > remaining:
            break
        replies.append(reply)
        remaining -= len(reply)
    return replies[::-1]


def has_followup_context(state) -> bool:
    return bool(state.get('replies') or state.get('followup', {}).get('focus'))


def fingerprint(task: Task) -> str:
    return digest('|'.join(
        ' '.join(str(part or '').casefold().split())
        for part in (task.issue_id, task.semantic, task.keywords, sorted(task.kinds),
                     task.exact_ref, task.relevant_on, sorted(task.required_kinds), sorted(task.law_refs), task.rule_only)
    ))


def evidence_aliases(evidence: dict) -> dict[str, str]:
    keys = dict.fromkeys(row['id'] for rows in evidence.values() for row in rows)
    return {key: f'E{i}' for i, key in enumerate(keys, 1)}


def compact_evidence(row: dict, aliases: dict[str, str]) -> dict:
    drop_keys = {
        'id', 'version_id', 'document_id', 'text_hash', 'graph_version',
        'cloud_allowed', 'private', 'jurisdiction',
    }
    if row.get('kind') != 'case':
        drop_keys.add('official_url')
    compacted = {}
    for key, value in row.items():
        if key in drop_keys:
            continue
        if key in {'source_note', 'authority'} and not value:
            continue
        if key == 'anchor' and isinstance(value, dict):
            anchor = {k: v for k, v in value.items()
                      if v is not None and (k != 'references' or v)}
            compacted['anchor'] = anchor
        else:
            compacted[key] = value
    compacted['id'] = aliases[row['id']]
    return compacted


def _normalize_alias(ref: str, aliases: dict[str, str]) -> str:
    if ref in aliases:
        return aliases[ref]
    cleaned = ref.strip().strip('[]【】()（）"\' ')
    if cleaned in aliases:
        return aliases[cleaned]
    return 'UNKNOWN_EVIDENCE'


def _resolve_alias_list(refs: list[str], aliases: dict[str, str]) -> list[str]:
    resolved = []
    for ref in refs:
        if ref in aliases:
            resolved.append(aliases[ref])
            continue
        cleaned = ref.strip().strip('[]【】()（）"\' ')
        if cleaned in aliases:
            resolved.append(aliases[cleaned])
            continue
        parts = [part.strip().strip('[]【】()（）"\' ') for part in re.split(r'[、,，;\s]+', cleaned) if part.strip()]
        if len(parts) > 1 and all(part in aliases for part in parts):
            resolved.extend(aliases[part] for part in parts)
        else:
            resolved.append('UNKNOWN_EVIDENCE')
    return list(dict.fromkeys(resolved))


def _norm_assumption(value: str) -> str:
    return re.sub(r'[\s，,。；;、：:（）()]+', '', value).casefold()


def _assumption_covered(required: str, provided: list[str]) -> bool:
    target = _norm_assumption(required)
    if not target:
        return True
    for item in provided:
        candidate = _norm_assumption(item)
        if not candidate:
            continue
        if candidate == target:
            return True
        if len(target) >= 4 and len(candidate) >= 4 and (target in candidate or candidate in target):
            return True
    return False


def judge_sources(evidence, aliases):
    qualification = {'eligible', 'relevant_on', 'in_force_on_relevant_date', 'source_recently_verified', 'region_matches'}
    sources = {}
    by_issue = {}
    for issue, rows in evidence.items():
        by_issue[issue] = []
        for row in rows:
            alias = aliases[row['id']]
            by_issue[issue].append({'id': alias, **{key: row[key] for key in qualification if key in row}})
            if alias not in sources:
                sources[alias] = {key: value for key, value in compact_evidence(row, aliases).items()
                                  if key not in qualification}
    return sources, by_issue


def judge_tasks(tasks):
    return {key: {name: value for name, value in task.items()
                  if name in {'issue', 'required_kinds', 'rule_only'} or (name == 'law_refs' and task.get('rule_only'))}
            for key, task in tasks.items()}


def remap_refs(row: dict, aliases: dict[str, str]) -> dict:
    mapped = {**row, 'evidence_ids': _resolve_alias_list(row['evidence_ids'], aliases)}
    if 'answer_points' in row:
        mapped['answer_points'] = [{**point, 'evidence_id': _normalize_alias(point['evidence_id'], aliases)}
                                   for point in row['answer_points']]
    return mapped


def contains_excerpt(text: str, excerpt: str) -> bool:
    quote = ''.join(excerpt.split())
    return bool(quote) and quote in ''.join(text.split())


def classify_fee_gaps(gaps, authority_gaps):
    for issue, points in list(gaps.items()):
        actionable = [point for point in points if not FEE_SOURCE_LIMIT.search(point)]
        if len(actionable) != len(points):
            authority_gaps.setdefault(issue, '还需核对直接规定该收费项目由谁承担的适用收费标准或合同约定。')
            if actionable:
                gaps[issue] = actionable
            else:
                gaps.pop(issue)


def is_answer_statement(text: str) -> bool:
    return not text.rstrip().endswith(('?', '？'))


def required_rule_refs(task: dict) -> set[tuple[str, str]]:
    return {tuple(ref) for ref in task['law_refs']} if task.get('rule_only') else set()


def covered_issues(claims, tasks, source_kinds) -> set[str]:
    return {claim['issue_id'] for claim in claims
            if set(tasks.get(claim['issue_id'], {}).get('required_kinds', []))
            <= {source_kinds.get(key) for key in claim['evidence_ids']}}


def rule_only_issues(state) -> dict[str, str]:
    issues = state.get('issues', {})
    return {key: task['issue'] for key, task in issues.items()} if all(
        task.get('rule_only') for task in issues.values()
    ) else {}


_CASE_NO_PATTERN = re.compile(r'[（(]\s*\d{4}\s*[）)][^）)\s，。；、|]{1,24}[民刑行执赔特][^号\s，。；、|]{0,12}号')
_TABLE_HEADING_PATTERN = re.compile(r'(?m)^#{1,4}\s+[^\n]*\|[^\n]*\n+')
_REPEALED_STATUTE_PATTERN = re.compile(
    r'《(?:中华人民共和国)?(?:物权法|合同法|侵权责任法|婚姻法|继承法|收养法|担保法|民法总则|民法通则)》'
)
_ARTICLE_CITE_PATTERN = re.compile(
    r'《([^》\n]{2,45})》\s*第([零〇一二三四五六七八九十百千万0-9]+)条(?:之([零〇一二三四五六七八九十百0-9]+))?'
)
_LOCATOR_NUM_PATTERN = re.compile(
    r'第([零〇一二三四五六七八九十百千万0-9]+)条(?:之([零〇一二三四五六七八九十百0-9]+))?'
)
_CN_DIGITS = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
_CN_UNITS = {'十': 10, '百': 100, '千': 1000, '万': 10000}


def _parse_cn_or_arabic_int(raw: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    total = 0
    current = 0
    for ch in text:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if unit == 10000:
                total = (total + current) * unit
            else:
                total += (current or 1) * unit
            current = 0
        else:
            return None
    return total + current


def _article_key(article_str: str, sub_str: str | None = None) -> tuple[int, int] | None:
    main = _parse_cn_or_arabic_int(article_str)
    if main is None:
        return None
    sub = (_parse_cn_or_arabic_int(sub_str) or 0) if sub_str else 0
    return main, sub


def _norm_law_title(title: str) -> str:
    cleaned = re.sub(r'[〈〉《》〈〉\s·•]', '', title)
    return cleaned.removeprefix('中华人民共和国')


def _titles_compatible(cite_title: str, source_title: str) -> bool:
    a = _norm_law_title(cite_title)
    b = _norm_law_title(source_title)
    if not a or not b:
        return False
    if a == b or a in b or b in a:
        return True
    # Match concise abbreviations like "盗窃解释" against "...关于办理盗窃刑事案件适用法律若干问题的解释".
    core_a = a.removesuffix('解释').removesuffix('规定')
    return len(core_a) >= 2 and core_a in b and (('解释' in a) == ('解释' in b) or ('规定' in a) == ('规定' in b))


def _norm_case_no(text: str) -> str:
    return re.sub(r'\s+', '', text).replace('(', '（').replace(')', '）')


def sanitize_advisory_report(markdown: str, sources: list[dict], corpus: dict) -> str | None:
    """Validate and clean LLM-drafted Markdown report against grounded citations, repealed laws, and case numbers."""
    if not isinstance(markdown, str):
        return None
    cleaned = markdown.strip()
    cleaned = re.sub(r'^\x60{3}(?:markdown|md)?\s*(.*?)\s*\x60{3}$', r'\1', cleaned, flags=re.S | re.I).strip()
    cleaned = _TABLE_HEADING_PATTERN.sub('', cleaned).strip()
    if len(cleaned) < 40:
        return None
    max_idx = len(sources)
    cleaned = re.sub(r'\[(\d+)\](?!\()', lambda m: m.group(0) if 1 <= int(m.group(1)) <= max_idx else '', cleaned)

    whitelist_parts: list[str] = []
    grounded_articles: list[tuple[str, tuple[int, int]]] = []
    for item in sources:
        title = item.get('title', '') or ''
        locator = item.get('locator', '') or ''
        whitelist_parts.extend([title, locator])
        loc_match = _LOCATOR_NUM_PATTERN.search(locator)
        if title and loc_match:
            art = _article_key(loc_match.group(1), loc_match.group(2))
            if art is not None:
                grounded_articles.append((title, art))
        ev = corpus.get(item.get('id'))
        if ev is not None:
            whitelist_parts.append(ev.anchor.text)
            if ev.anchor.references:
                whitelist_parts.extend(ev.anchor.references)
    raw_whitelist = ' '.join(part for part in whitelist_parts if part)
    whitelist = _norm_case_no(raw_whitelist)
    for match in _ARTICLE_CITE_PATTERN.finditer(raw_whitelist):
        art = _article_key(match.group(2), match.group(3))
        if art is not None:
            grounded_articles.append((match.group(1), art))

    for match in _REPEALED_STATUTE_PATTERN.finditer(cleaned):
        name = match.group(0)
        prefixed = name if '中华人民共和国' in name else f'《中华人民共和国{name.strip("《》")}》'
        if name not in raw_whitelist and prefixed not in raw_whitelist:
            logger.warning('顾问报告包含未核实已废止旧法 %s，已回退到逐条核验结果', name)
            return None

    for match in _CASE_NO_PATTERN.finditer(cleaned):
        candidate = _norm_case_no(match.group(0))
        if candidate not in whitelist:
            logger.warning('顾问报告包含未核实案号 %s，已回退到逐条核验结果', match.group(0))
            return None

    if sources:
        def _keep_grounded_article(match: re.Match[str]) -> str:
            title, main_s, sub_s = match.group(1), match.group(2), match.group(3)
            art = _article_key(main_s, sub_s)
            if art is None:
                return match.group(0)
            for src_title, src_art in grounded_articles:
                if src_art == art and _titles_compatible(title, src_title):
                    return match.group(0)
            return '相关法律规定'

        cleaned = _ARTICLE_CITE_PATTERN.sub(_keep_grounded_article, cleaned)
    return cleaned


class Consultation:
    def __init__(self, models: Models, retrieval: Retrieval):
        self.models = models
        self.retrieval = retrieval
        self.store = retrieval.store
        self.options = models.settings

    def corpus(self, state, *, anchor_ids=None, kinds=None, law_refs=None, runtime=None):
        scope = state['scope']
        if law_refs is not None:
            return self.store.list_evidence(scope['snapshot'], scope['principal'], scope['contracts'],
                                            kinds=['statute'], law_refs=law_refs)
        if anchor_ids is not None and kinds is None and runtime is not None and runtime.context is not None:
            return runtime.context.by_ids(self.store, scope, anchor_ids)
        return self.store.list_evidence(scope['snapshot'], scope['principal'], scope['contracts'],
                                        anchor_ids=anchor_ids, kinds=kinds)

    def round_corpus(self, state, runtime):
        kinds = sorted({kind for task in state.get('issues', {}).values() for kind in task['kinds']}) or state.get('kinds')
        if runtime.context is not None:
            return runtime.context.corpus(self.retrieval, state['scope'], state['round_no'], kinds)
        return self.retrieval.candidates(state['scope'], kinds)

    def safe_complete(self, node, prompt, payload, schema):
        started = perf_counter()
        status = 'ok'
        try:
            return self.models.complete(node, prompt, payload, schema)
        except ModelUnavailable as error:
            status = 'degraded'
            logger.info('%s 失效：%s', node, error)
            return None
        finally:
            logger.info('咨询模型调用：stage=%s status=%s elapsed_ms=%.1f',
                        node, status, (perf_counter() - started) * 1000)

    @timed('workflow.query')
    def query(self, state):
        request = exact_statute_request(state['question']) if not has_followup_context(state) else None
        if request:
            result = self.exact_statute(state, *request)
            if result:
                return result
        if EXPLICIT_FOREIGN_LAW.match(state['question']):
            intent = Intent(action='limit', goal=state['question'][:1500], jurisdiction='OTHER')
            return {'intent': intent.model_dump(mode='json'), 'questions': [], 'outcome': 'limit',
                    'judgment': {}, 'judge_evidence': {}, 'unavailable_stage': ''}
        room = self.options.max_clarifications - state['clarification_count']
        focus = state.get('followup', {}).get('focus', '')
        query_payload = {
            'question': state['question'], 'replies': recent_replies(state),
            'followup': state.get('followup', {}),
            'as_of': state['as_of'], 'remaining_clarifications': room,
            'prior_questions': state.get('questions', []),
            'contracts_selected': bool(state['scope']['contracts']),
        }
        triage_tasks: list[dict] = []
        if self.options.enable_unified_triage:
            triage_prompt = prompts.TRIAGE + consultation_guidance('plan', state['question'], focus)
            triage_result = self.safe_complete('triage', triage_prompt, query_payload, TriagePlan)
            unavailable_stage = '意图模型' if triage_result is None else ''
            if triage_result is None:
                intent = Intent(action='plan', goal=state['question'][:1500], jurisdiction='UNCERTAIN')
            else:
                intent = Intent.model_validate(triage_result.model_dump(include=set(Intent.model_fields)))
                if triage_result.tasks:
                    triage_tasks = [task.model_dump(mode='json') for task in triage_result.tasks]
        else:
            intent = self.safe_complete('query', prompts.QUERY, query_payload, Intent)
            unavailable_stage = '意图模型' if intent is None else ''
            if intent is None:
                # A bounded text lookup can still expose source material during a model outage.
                intent = Intent(action='plan', goal=state['question'][:1500], jurisdiction='UNCERTAIN')
        if (intent.event_date is not None and intent.event_date.isoformat() == state['as_of']
                and not EXPLICIT_DATE_CUE.search(' '.join([state['question'], *recent_replies(state)]))):
            intent = intent.model_copy(update={'event_date': None})
        action = intent.action
        if intent.jurisdiction == 'OTHER':
            action = 'limit'
        contracts = state['scope']['contracts']
        text_lookup = contracts and (CONTRACT_TEXT_ONLY.search(state['question'])
                                     or consultation_topics.late_payment_inputs(state['question']))
        if (action == 'clarify' and intent.jurisdiction == 'CN_MAINLAND' and not has_followup_context(state)
                and (text_lookup or (not contracts and fee_allocation_question(state['question']))
                     or bankruptcy.applies(state['question'], contracts)
                     or consultation_topics.limitation_plan(state['question'])
                     or (not contracts and (labor_dismissal.applies(state['question'])
                                            or statute_coverage.plan(state['question']))))):
            action = 'plan'
        if action == 'clarify' and (not intent.questions or room <= 0):
            action = 'plan' if intent.jurisdiction == 'CN_MAINLAND' else 'limit'
        if action != 'plan':
            triage_tasks = []
        return {'intent': intent.model_dump(mode='json'), 'triage_tasks': triage_tasks,
                'questions': intent.questions, 'outcome': action, 'judgment': {}, 'judge_evidence': {},
                'unavailable_stage': unavailable_stage}

    @timed('retrieval.exact_statute')
    def exact_statute(self, state, mode, title, locator):
        as_of = date.fromisoformat(state['as_of'])
        corpus = self.corpus(state, law_refs=[(title, locator)])
        if any(row.private or row.region != '全国' or row.jurisdiction != 'CN_MAINLAND' for row in corpus):
            return None
        ref = title + locator
        intent = Intent(action='plan', goal=ref, jurisdiction='CN_MAINLAND')
        current = [row for row in corpus if in_force(row, as_of) and digest(row.anchor.text) == row.text_hash]
        available = {'intent': intent.model_dump(mode='json'), 'retained': {'I1': [row.id for row in corpus]}}
        count('path.exact_' + mode)
        if len({''.join(row.anchor.text.split()) for row in current}) != 1:
            notice = '找到同一定位的多个现行文本，请通过原文入口核对版本。' if current else f'暂未定位到《{title}》{locator}的可核验现行原文。'
            return {**available, 'lookup_notice': notice, 'outcome': 'limit'}
        source = max(current, key=lambda row: (effective(row, as_of, as_of, self.options.source_freshness_days),
                                               row.verified_on or date.min, row.id))
        task = Task(issue_id='I1', issue=ref, semantic=ref, keywords=ref, kinds=['statute'],
                    required_kinds=['statute'], law_refs=[(title, locator)], rule_only=True)
        available['retained'] = {'I1': [source.id]}
        fresh = effective(source, as_of, as_of, self.options.source_freshness_days)
        if mode == 'text':
            quote = {'id': 'C1', 'issue_id': 'I1', 'kind': 'rule', 'text': source.anchor.text, 'verbatim': True,
                     'evidence_ids': [source.id], 'fact_keys': [], 'assumptions': []}
            return {**available, 'accepted': [quote], 'outcome': 'limit',
                    'lookup_notice': '' if fresh else '该原文的来源核验已超出窗口，请核对官方链接。'}
        if not fresh:
            return {**available, 'lookup_notice': '条文已定位，来源复核期限已过，可查看原文和官方链接。', 'outcome': 'limit'}
        evidence = evidence_for_judge([source], available['retained'], {'I1': task}, intent, as_of,
                                      self.options.source_freshness_days)
        judgment = {'issues': [{'issue_id': 'I1', 'status': 'supported', 'evidence_ids': [source.id],
                                'reason': '已核对条文、日期及授权', 'assumptions': []}], 'conflicts': [], 'gaps': []}
        return {**available, 'issues': {'I1': task.model_dump(mode='json')}, 'judge_evidence': evidence,
                'judgment': judgment, 'outcome': 'answer'}

    def clarify(self, state):
        response = interrupt({'questions': state['questions']})
        reply = response if isinstance(response, str) else response['reply']
        updated_scope = {} if isinstance(response, str) else {'scope': response['scope'], 'as_of': response['as_of']}
        return {**reset_research(), **updated_scope, 'replies': [*state['replies'], *([reply] if reply else [])],
                'clarification_count': state['clarification_count'] + 1}

    @timed('workflow.plan')
    def plan(self, state):
        if state['round_no'] >= self.options.max_rounds:
            return {'outcome': 'limited'}
        initial_question = not has_followup_context(state)
        scoped_case = initial_question and EXCLUSIVE_CASE.match(state['question'])
        contracts = state['scope']['contracts']
        calculation = initial_question and len(contracts) == 1 and consultation_topics.late_payment_inputs(state['question'])
        contract_text_only = initial_question and bool(contracts and (calculation or CONTRACT_TEXT_ONLY.search(state['question'])))
        bankruptcy_remedy = initial_question and not scoped_case and not contract_text_only and bankruptcy.applies(state['question'], contracts)
        explicit_rule = EXCLUSIVE_RULE.match(state['question'])
        labor_performance = (initial_question and not (contracts or scoped_case or explicit_rule)
                             and labor_dismissal.applies(state['question']))
        article_tasks = statute_coverage.plan(state['question']) if (
            initial_question and not (contracts or scoped_case or explicit_rule or labor_performance)
        ) else []
        rules = article_tasks or (consultation_topics.limitation_plan(state['question']) if (
            initial_question and not (scoped_case or bankruptcy_remedy or contract_text_only or explicit_rule or labor_performance)
        ) else [])
        guided = [] if not initial_question or scoped_case or bankruptcy_remedy or explicit_rule or rules else (
            consultation_topics.guided_plan(state['question'], bool(state['scope']['contracts']))
        )
        result = None
        if scoped_case:
            question = state['question']
            explicit = re.sub(r'\s+', '', scoped_case[1])
            exact = explicit + ('裁判要点' if '裁判要点' in question else '')
            result = Plan(tasks=[Task(issue_id='I1', issue=question[:250], semantic=question[:450],
                                      keywords=question[:300], kinds=['case'], exact_ref=exact)])
        elif bankruptcy_remedy:
            result = Plan(tasks=bankruptcy.plan(state['question'], self.corpus(state, kinds=['contract'])))
        elif labor_performance:
            result = Plan(tasks=labor_dismissal.plan())
        elif contract_text_only:
            question = state['question']
            locator = re.search(r'第[零〇一二三四五六七八九十百千0-9]+条', question)
            query = '逾期付款 违约金 每日 未付金额' if calculation else question
            result = Plan(tasks=[Task(issue_id='I1', issue=question[:250], semantic=question[:450],
                                      keywords=query[:300], kinds=['contract'], required_kinds=['contract'],
                                      exact_ref=locator[0] if locator else None)])
        elif rules or guided:
            result = Plan(tasks=rules or guided)
        elif initial_question and not contracts and fee_allocation_question(state['question']):
            question = state['question'].strip()
            result = Plan(tasks=[Task(issue_id='I1', issue=question, semantic=question,
                                      keywords=question + ' 收费项目 负担主体 当地收费标准 收费约定',
                                      kinds=['statute'], required_kinds=['statute'])])
        elif state.get('triage_tasks'):
            focus = state.get('followup', {}).get('focus', '')
            try:
                triage_plan = ConsultationPlan(tasks=[ScopedTask.model_validate(item) for item in state['triage_tasks']])
                scoped = requested_tasks(triage_plan, focus or state['question'])
                result = Plan(tasks=scoped) if scoped else None
            except Exception as error:
                logger.info('复用统一分诊检索计划失败，回退常规规划：%s', error)
                result = None
        if result is None and not (
            scoped_case or bankruptcy_remedy or labor_performance or contract_text_only or rules or guided
            or (initial_question and not contracts and fee_allocation_question(state['question']))
        ):
            focus = state.get('followup', {}).get('focus', '')
            topic = (state['intent']['goal'],)
            prompt = prompts.PLANNER + consultation_guidance('plan', state['question'], focus, topic)
            result = self.safe_complete('plan', prompt, {
                'question': state['question'], 'intent': state['intent'], 'as_of': state['as_of'],
                'followup': state.get('followup', {}),
                'previous_issues': state.get('issues', {}),
                'contracts_selected': bool(state['scope']['contracts']),
            }, ConsultationPlan)
            if result:
                scoped = requested_tasks(result, focus or state['question'])
                result = Plan(tasks=scoped) if scoped else None
        if result:
            tasks = result.tasks if rules else [task.model_copy(update={'rule_only': False}) for task in result.tasks]
        else:
            query = state['intent']['goal']
            kinds = ['statute', 'case', 'contract'] if state['scope']['contracts'] else ['statute', 'case']
            tasks = [Task(issue_id='I1', issue=query[:250], semantic=query[:450], keywords=query[:300], kinds=kinds)]
        question = state['question'].strip()
        if (len(tasks) > 1 and initial_question and not (contracts or scoped_case or rules or guided or labor_performance)
                and is_single_general_rule(question)
                and all('statute' in task.kinds and set(task.required_kinds) <= {'statute'} for task in tasks)):
            # Keep planned search terms for this rule, with one answer obligation matching the question.
            keywords = ' '.join(dict.fromkeys(task.keywords for task in tasks))
            tasks = [tasks[0].model_copy(update={'issue': question, 'keywords': keywords[:300]})]
        # A factual clarification restarts the plan's local IDs. Preserve the underlying sources for review.
        prior_ids = list(dict.fromkeys(key for keys in state.get('retained', {}).values() for key in keys))
        update = self.schedule(state, tasks, {})
        update['bankruptcy_remedy'] = bankruptcy_remedy
        update['guided_topics'] = bool(guided) and not (contract_text_only or labor_performance)
        update['labor_performance_dismissal'] = labor_performance
        update['statute_coverage'] = bool(article_tasks)
        if update['outcome'] == 'retrieve' and prior_ids:
            update['retained'] = {task.issue_id: prior_ids for task in tasks}
        return update

    def schedule(self, state, tasks, issues):
        seen = set(state.get('attempted', []))
        chosen = {}
        unlinked_contract = not state['scope']['contracts']
        for task in tasks:
            if unlinked_contract and 'contract' in task.kinds:
                kinds = [kind for kind in task.kinds if kind != 'contract']
                if not kinds:
                    continue
                task = task.model_copy(update={'kinds': kinds,
                                              'required_kinds': [kind for kind in task.required_kinds if kind != 'contract']})
            signature = fingerprint(task)
            if signature in seen or task.issue_id in chosen:
                continue
            seen.add(signature)
            chosen[task.issue_id] = task.model_dump(mode='json')
        if not chosen:
            return {'outcome': 'limited'}
        return {'tasks': list(chosen.values()), 'issues': {**issues, **chosen},
                'attempted': sorted(seen), 'round_no': state['round_no'] + 1, 'outcome': 'retrieve'}

    @timed('workflow.rewrite')
    def rewrite(self, state):
        verdict = Judgment.model_validate(state['judgment'])
        target_issues = {patch.issue_id for patch in verdict.patches} & state['issues'].keys()
        revised = self.safe_complete('rewrite', prompts.REWRITE, {
            'intent': state['intent'], 'gaps': verdict.gaps, 'proposals': verdict.patches,
            'previous_tasks': state['tasks'],
        }, Plan)
        suggestions = [*revised.tasks, *verdict.patches] if revised else verdict.patches
        patches = []
        for patch in suggestions:
            if patch.issue_id in target_issues:
                original = Task.model_validate(state['issues'][patch.issue_id])
                patches.append(patch.model_copy(update={
                    'issue': original.issue,
                    'kinds': original.kinds if original.rule_only else list(dict.fromkeys([*patch.kinds, *original.required_kinds])),
                    'required_kinds': original.required_kinds, 'law_refs': original.law_refs or patch.law_refs,
                    'rule_only': original.rule_only,
                }))
        output = self.schedule(state, patches, state['issues'])
        if output['outcome'] == 'retrieve':
            count('retrieval.rewrites')
        if output['outcome'] == 'limited' and self.approved(state):
            output['outcome'] = 'answer'
        return output

    def route(self, state, runtime: Runtime[ConsultationRun]):
        tasks = [Task.model_validate(task) for task in state['tasks']]
        if not state['scope']['contracts'] or all('contract' not in task.kinds for task in tasks):
            return {'graph_issues': []}
        return {'graph_issues': self.retrieval.route(tasks, self.round_corpus(state, runtime))}

    def fanout(self, state):
        tasks = [task for task in state['tasks'] if not task.get('rule_only')]
        if not tasks or state.get('labor_performance_dismissal'):
            return 'merge'
        payload = {'scope': state['scope'], 'round_no': state['round_no'],
                   'kinds': sorted({kind for task in state['issues'].values() for kind in task['kinds']}),
                   'original_query': state['question'] if state['round_no'] == 1 and not has_followup_context(state) else None}
        sends = [Send('worker', {**payload, 'channel': channel, 'tasks': tasks}) for channel in ('vector', 'bm25')]
        graph_tasks = [task for task in tasks if task['issue_id'] in state['graph_issues']]
        if graph_tasks:
            sends.append(Send('worker', {**payload, 'channel': 'graph', 'tasks': graph_tasks}))
        return sends

    def worker(self, payload, runtime: Runtime[ConsultationRun]):
        started = perf_counter()
        channel = payload['channel']
        tasks = [Task.model_validate(task) for task in payload['tasks']]
        with measure('retrieval.' + channel):
            result = self.retrieval.search(channel, tasks, payload['scope'], self.round_corpus(payload, runtime),
                                           keep_statute_queries=channel == 'vector', original_query=payload.get('original_query'))
        if result['status'] != 'ok':
            count(f'retrieval.{channel}.{result["status"]}')
        logger.info('咨询检索通道：round=%d channel=%s status=%s elapsed_ms=%.1f',
                    payload['round_no'], channel, result['status'], (perf_counter() - started) * 1000)
        return {'batches': {f'{payload["round_no"]}:{channel}': result}}

    @timed('workflow.merge')
    def merge(self, state, runtime: Runtime[ConsultationRun]):
        count('retrieval.rounds')
        prefix = f'{state["round_no"]}:'
        batches = {key.removeprefix(prefix): value for key, value in state.get('batches', {}).items()
                   if key.startswith(prefix)}
        tasks = [Task.model_validate(task) for task in state['tasks']]
        if state.get('labor_performance_dismissal'):
            law_tasks = [task.model_copy(update={'rule_only': True}) for task in tasks if task.law_refs]
            refs = sorted({ref for task in law_tasks for ref in task.law_refs})
            sources = self.corpus(state, law_refs=refs)
            intent = Intent.model_validate(state['intent'])
            as_of = date.fromisoformat(state['as_of'])
            retained = {}
            pin_statutes(sources, law_tasks, retained, intent.event_date, as_of, self.options.source_freshness_days)
            cases = [item.id for item in self.corpus(state, kinds=['case']) if not item.private
                     and item.document_id == labor_dismissal.CASE_DOCUMENT
                     and item.official_url == labor_dismissal.CASE_URL and in_force(item, as_of)]
            if len(cases) == 1:
                retained[labor_dismissal.CASE_ID] = cases
            return {'retained': retained, 'confirmed_rules': {}, 'supplemental_statutes': {}}
        if all(task.rule_only for task in tasks):
            started = perf_counter()
            refs = sorted({ref for task in tasks for ref in task.law_refs})
            corpus = self.corpus(state, law_refs=refs)
            logger.info('咨询定向条文查询：round=%d refs=%d anchors=%d elapsed_ms=%.1f',
                        state['round_no'], len(refs), len(corpus), (perf_counter() - started) * 1000)
        else:
            corpus = self.round_corpus(state, runtime)
        supplemental = {}
        retained = merge_round(batches, tasks, corpus, state.get('retained', {}), retrieval=self.retrieval,
                               revision=state['scope']['snapshot'], supplemental_hits=supplemental)
        previous_supplements = state.get('supplemental_statutes', {})
        supplemental = {issue: list(dict.fromkeys([*keys, *previous_supplements.get(issue, [])]))
                        for issue, keys in (previous_supplements | supplemental).items()}
        confirmed = {key: ids for key, ids in state.get('confirmed_rules', {}).items()
                     if key not in {task.issue_id for task in tasks}}
        if any(task.law_refs for task in tasks):
            intent = Intent.model_validate(state['intent'])
            confirmed.update(pin_statutes(corpus, tasks, retained, intent.event_date, date.fromisoformat(state['as_of']),
                                          self.options.source_freshness_days))
        if state.get('bankruptcy_remedy'):
            issues = {key: Task.model_validate(value) for key, value in state['issues'].items()}
            intent = Intent.model_validate(state['intent'])
            preferred = bankruptcy.preferred_evidence(corpus, issues, intent.event_date,
                                                      date.fromisoformat(state['as_of']),
                                                      self.options.source_freshness_days)
            for issue, ids in preferred.items():
                if ids:
                    extra = retained.get(issue, []) if state['round_no'] > 1 else []
                    retained[issue] = list(dict.fromkeys([*ids, *extra]))
        return {'retained': retained, 'confirmed_rules': confirmed, 'supplemental_statutes': supplemental}

    @timed('workflow.judge')
    def judge(self, state, runtime: Runtime[ConsultationRun] | None = None):
        intent = Intent.model_validate(state['intent'])
        tasks = {key: Task.model_validate(value) for key, value in state['issues'].items()}
        retained = state['retained']
        corpus = self.corpus(state, anchor_ids=list({key for ids in retained.values() for key in ids}), runtime=runtime)
        scoped_case = not has_followup_context(state) and EXCLUSIVE_CASE.match(state['question'])
        result = None
        if scoped_case:
            exact = re.sub(r'\s+', '', scoped_case[1]).replace('指导性案例', '指导案例')
            corpus = [item for item in corpus if item.kind == 'case'
                      and exact in re.sub(r'\s+', '', item.title).replace('指导性案例', '指导案例')]
        evidence = evidence_for_judge(
            corpus, retained, tasks, intent, date.fromisoformat(state['as_of']),
            self.options.source_freshness_days, state.get('supplemental_statutes'),
        )
        eligibility = {issue: [row for row in rows if row['eligible']] for issue, rows in evidence.items()}
        if intent.jurisdiction != 'CN_MAINLAND' or not any(eligibility.values()):
            return {'outcome': 'limited', 'judgment': {}, 'judge_evidence': evidence}
        confirmed = state.get('confirmed_rules', {})
        if state.get('labor_performance_dismissal'):
            return self.review_labor_performance(state['question'], evidence, eligibility, corpus)
        if (confirmed.keys() == tasks.keys() and all(task.rule_only for task in tasks.values())
                and not state['scope']['contracts'] and intent.event_date is None and not has_followup_context(state)):
            valid_public = {item.id for item in corpus if not item.private and item.kind == 'statute'
                            and item.official_url and digest(item.anchor.text) == item.text_hash}
            if all(set(ids) <= valid_public & {row['id'] for row in evidence.get(issue, []) if row['eligible']}
                   for issue, ids in confirmed.items()):
                judgment = {'issues': [{'issue_id': issue, 'status': 'supported', 'evidence_ids': ids,
                                        'reason': '已核对指定的公开法条和适用版本', 'assumptions': []}
                                       for issue, ids in confirmed.items()], 'conflicts': [], 'gaps': []}
                data = {'judgment': judgment, 'judge_evidence': evidence}
                if self.approved({**state, **data}).keys() == tasks.keys():
                    count('judge.exact_rules')
                    return {**data, 'outcome': 'answer'}
        if state.get('statute_coverage'):
            return {'outcome': 'limited', 'judgment': {}, 'judge_evidence': evidence,
                    'lookup_notice': '暂未确认可用于答复的唯一适用条文版本。'}
        aliases = evidence_aliases(evidence)
        prompt = prompts.JUDGE + (prompts.BANKRUPTCY_JUDGE if state.get('bankruptcy_remedy') else '')
        if fee_allocation_question(state['question']):
            prompt += ('\n先判断能否直接回答该项费用由谁承担。一般水费或设施维护规则只能说明相应范围。'
                       '需要根据具体账单判断时，请将尚未知晓且决定适用范围的收费项目、主体或地区写入 missing_fact，'
                       '将缺少的适用收费标准或约定写入 missing_authority。')
        sources, by_issue = judge_sources(eligibility, aliases)
        verdict = self.safe_complete('judge', prompt, {
            'question': state['question'], 'intent': state['intent'], 'issues': judge_tasks(state['issues']),
            'replies': recent_replies(state),
            'followup': state.get('followup', {}),
            'evidence': by_issue, 'sources': sources,
            'as_of': state['as_of'], 'remaining_rounds': self.options.max_rounds - state['round_no'],
            'remaining_clarifications': self.options.max_clarifications - state['clarification_count'],
        }, Judgment)
        if not verdict:
            return {'outcome': 'limited', 'judgment': {}, 'judge_evidence': evidence,
                    'unavailable_stage': '证据审查模型'}
        judgment = verdict.model_dump(mode='json')
        canonical = {alias: key for key, alias in aliases.items()}
        for field in ('issues', 'conflicts'):
            judgment[field] = [remap_refs(row, canonical) for row in judgment[field]]
        reviewed = {row['issue_id'] for row in judgment['issues']} | {row['issue_id'] for row in judgment['conflicts']}
        for issue, ids in state.get('confirmed_rules', {}).items():
            if issue not in reviewed and set(ids) <= {row['id'] for row in eligibility.get(issue, [])}:
                judgment['issues'].append({'issue_id': issue, 'status': 'supported', 'evidence_ids': ids,
                                           'reason': '已定位全部所需的规则原文，均符合证据资格且版本一致。', 'assumptions': []})
        grounded = self.grounded_draft(state, eligibility, judgment)
        if grounded:
            conflicts = {row['issue_id'] for row in judgment['conflicts'] if not row['resolved']}
            checked = {claim.issue_id: {
                'issue_id': claim.issue_id, 'status': 'conditional' if claim.assumptions else 'supported',
                'evidence_ids': claim.evidence_ids, 'reason': '已按有效条文和原文核对该项答复的必要证据。',
                'assumptions': claim.assumptions,
            } for claim in grounded if claim.issue_id not in conflicts}
            judgment['issues'] = [row for row in judgment['issues'] if row['issue_id'] not in checked] + list(checked.values())
        data = {'judgment': judgment, 'judge_evidence': evidence}
        approved = self.approved({**state, **data})
        rules_only = all(task.rule_only for task in tasks.values())
        if rules_only and approved.keys() == tasks.keys():
            return {**data, 'outcome': 'answer'}
        if grounded and approved.keys() == tasks.keys():
            material = {issue: [row for row in evidence[issue] if row['id'] in ids] for issue, ids in approved.items()}
            covered = self.grounded_draft(state, material, judgment)
            if {claim.issue_id for claim in covered} == tasks.keys():
                return {**data, 'outcome': 'answer'}
        if not approved and not rules_only and not state.get('bankruptcy_remedy') and verdict.decision == 'clarify' and verdict.questions and (
            state['clarification_count'] < self.options.max_clarifications
        ) and verdict.questions != state.get('questions'):
            followup = self.safe_complete('query', prompts.QUERY, {
                'question': state['question'], 'replies': recent_replies(state),
                'followup': state.get('followup', {}),
                'contracts_selected': bool(state['scope']['contracts']),
                'as_of': state['as_of'], 'missing_facts': verdict.questions,
                'prior_questions': state.get('questions', []),
                'remaining_clarifications': self.options.max_clarifications - state['clarification_count'],
            }, Intent)
            if followup and followup.action == 'clarify':
                questions = [item for item in followup.questions if item not in state.get('questions', [])]
                if questions:
                    return {**data, 'outcome': 'clarify', 'questions': questions}
        if verdict.decision == 'retrieve' and verdict.patches and state['round_no'] < self.options.max_rounds:
            return {**data, 'outcome': 'rewrite'}
        repaired = self.repair_judgment(state, judgment, eligibility, approved)
        if repaired is not judgment:
            data['judgment'] = repaired
            approved = self.approved({**state, **data})
        return {**data, 'outcome': 'answer' if approved else 'limited'}

    def review_labor_performance(self, question, evidence, eligibility, corpus):
        versions = Counter((item.title, item.anchor.locator) for item in corpus if item.kind == 'statute')
        verified = {item.id for item in corpus if not item.private and item.official_url
                    and digest(item.anchor.text) == item.text_hash
                    and (item.kind != 'statute' or versions[item.title, item.anchor.locator] == 1)}
        scoped = {key: [row for row in rows if row['id'] in verified]
                  for key, rows in eligibility.items()}
        claims = labor_dismissal.grounded_claims(scoped)
        reviewed = {claim.issue_id: {'issue_id': claim.issue_id, 'status': 'supported',
                                    'evidence_ids': claim.evidence_ids, 'assumptions': [],
                                    'reason': '已核对与本项直接相关的公开依据。'} for claim in claims}
        for key in labor_dismissal.RULES:
            if key not in reviewed:
                reviewed[key] = {'issue_id': key, 'status': 'insufficient', 'evidence_ids': [], 'assumptions': [],
                                 'gap_kind': 'evidence', 'reason': '缺少可核对的相应条文，或存在不同的有效版本。'}
        gaps = labor_dismissal.missing_requested_rules(question, scoped)
        return {'judgment': {'issues': list(reviewed.values()), 'conflicts': [], 'gaps': gaps},
                'judge_evidence': evidence, 'outcome': 'answer' if claims else 'limited'}

    def repair_judgment(self, state, judgment, eligibility, approved):
        conflicts = {row['issue_id'] for row in judgment['conflicts'] if not row['resolved']}
        insufficient = {row['issue_id'] for row in judgment['issues'] if row['status'] == 'insufficient'}
        tasks = state['issues']
        pending = {issue: rows for issue, rows in eligibility.items()
                   if rows and issue in tasks and issue not in approved and issue not in conflicts
                   and issue not in insufficient
                   and set(tasks[issue].get('required_kinds', [])) <= {item['kind'] for item in rows}}
        if not pending:
            return judgment

        count('judge.reference_repair')
        aliases = evidence_aliases(pending)
        sources, by_issue = judge_sources(pending, aliases)
        verdict = self.safe_complete('judge', prompts.JUDGE + '\n本轮逐项复审遗漏或引用不合格的争点。'
                                     '每个证据 ID 必须从该争点的 evidence 列表逐字复制。'
                                     '证据不能支持相关结论时判 insufficient，并写清实际缺口。', {
            'question': state['question'], 'intent': state['intent'],
            'issues': judge_tasks({key: tasks[key] for key in pending}), 'followup': state.get('followup', {}),
            'evidence': by_issue, 'sources': sources, 'as_of': state['as_of'],
            'remaining_rounds': 0, 'remaining_clarifications': 0,
        }, Judgment)
        if verdict is None:
            return judgment

        canonical = {alias: key for key, alias in aliases.items()}
        revised = verdict.model_dump(mode='json')
        candidates = [remap_refs(row, canonical) for row in revised['issues'] if row['issue_id'] in pending]
        replacement_conflicts = [remap_refs(row, canonical) for row in revised['conflicts'] if row['issue_id'] in pending]
        checked = {**judgment, 'issues': candidates, 'conflicts': [*judgment['conflicts'], *replacement_conflicts]}
        valid = self.approved({**state, 'judgment': checked, 'judge_evidence': eligibility})
        missing = {row['issue_id'] for row in candidates if row['status'] == 'insufficient' and row['gap_kind']
                   and sum(other['issue_id'] == row['issue_id'] for other in candidates) == 1}
        replaced = valid.keys() | missing
        if not replaced:
            return judgment
        if valid:
            count('judge.reference_repaired_issues', len(valid))
        return {**judgment, 'issues': [*(row for row in judgment['issues'] if row['issue_id'] not in replaced),
                                      *(row for row in candidates if row['issue_id'] in replaced)]}

    def grounded_draft(self, state, evidence, judgment) -> list[Claim]:
        question = state['question']
        if state.get('labor_performance_dismissal'):
            return labor_dismissal.grounded_claims(evidence)
        if state.get('statute_coverage'):
            return statute_coverage.grounded_claims(evidence)
        if state.get('bankruptcy_remedy'):
            return bankruptcy.grounded_claims(question, evidence, judgment)
        if state.get('guided_topics'):
            tasks = {key: Task.model_validate(value) for key, value in state['issues'].items()}
            return consultation_topics.grounded_guidance(question, tasks, evidence, judgment)
        if len(evidence) == 1 and len(state['scope']['contracts']) == 1 and not has_followup_context(state):
            calculation = consultation_topics.late_payment_calculation(question, evidence)
            if calculation:
                issue, rows = next(iter(evidence.items()))
                cited = next(row for row in rows if row['id'] in calculation['evidence_ids'])
                text = (f'按合同{cited["anchor"]["locator"]}的每日{calculation["daily_rate_percent"]}%约定，'
                        f'以{calculation["base_yuan"]}元全程未付计算，每日违约金为{calculation["daily_yuan"]}元。'
                        f'按{calculation["day_count"]}计算{calculation["days"]}天，合计{calculation["total_yuan"]}元。')
                return [Claim(id='C1', issue_id=issue, kind='contract', text=text, evidence_ids=[cited['id']])]
        return []

    @staticmethod
    def approved(state) -> dict[str, list[str]]:
        judgment = state.get('judgment', {})
        results = judgment.get('issues', [])
        evidence = state.get('judge_evidence', {})
        unique = {row['issue_id'] for row in results if
                  sum(other['issue_id'] == row['issue_id'] for other in results) == 1}
        unresolved = {row['issue_id'] for row in judgment.get('conflicts', []) if not row['resolved']}
        all_eligible = {
            item['id']: item
            for rows in evidence.values()
            for item in rows
            if item['eligible']
        }
        approved = {}
        for row in results:
            issue = row['issue_id']
            if issue not in unique or issue in unresolved or row['status'] not in {'supported', 'conditional'}:
                continue
            task = state.get('issues', {}).get(issue, {})
            allowed_kinds = set(task.get('kinds', [])) or {'statute', 'case', 'contract'}
            eligible = {
                key: item for key, item in all_eligible.items()
                if item['kind'] in allowed_kinds
            }
            eligible.update({item['id']: item for item in evidence.get(issue, []) if item['eligible']})
            ids = set(row['evidence_ids'])
            required = set(task.get('required_kinds', []))
            if not ids or not ids <= eligible.keys() or not required <= {eligible[key]['kind'] for key in ids}:
                continue
            refs = required_rule_refs(task)
            if not refs or refs <= {(eligible[key]['title'], eligible[key]['anchor']['locator']) for key in ids}:
                approved[issue] = list(dict.fromkeys(row['evidence_ids']))
        return approved

    @timed('workflow.answer')
    def answer(self, state, repair=False):
        approved = self.approved(state)
        aliases = evidence_aliases(state['judge_evidence'])
        retrieved = {row['id']: row for rows in state['judge_evidence'].values() for row in rows}
        evidence = {issue: [compact_evidence(retrieved[key], aliases) for key in keys]
                    for issue, keys in approved.items()}
        judgment = {'issues': [remap_refs(row, aliases) for row in state['judgment']['issues']
                               if row['issue_id'] in approved]}
        question = state['question']
        stated_rule = (len(approved) == 1 and not has_followup_context(state)
                       and (EXCLUSIVE_RULE.match(question) or EXACT_RULE_QUESTION.fullmatch(question))
                       and not re.search(r'本案|该案|案例|实际|本人|我|\d+(?:\.\d+)?[元万元]', question)
                       and all(item['kind'] == 'statute' for rows in evidence.values() for item in rows))
        prompt = prompts.RULE_ANSWER if stated_rule else prompts.ANSWER
        if state.get('bankruptcy_remedy'):
            prompt += prompts.BANKRUPTCY_ANSWER
        if state.get('labor_performance_dismissal'):
            prompt += guidance('labor-dismissal')
        grounded = self.grounded_draft(state, evidence, judgment) if not repair else []
        if not (grounded or repair or has_followup_context(state) or state['scope']['contracts']) and all(
            row['status'] == 'supported' for row in judgment['issues']
        ):
            grounded = statute_coverage.enumerated_rule_draft(question, evidence)
        supplied = {claim.issue_id for claim in grounded}
        rules = rule_only_issues(state)
        if repair and rules:
            supplied.update(claim['issue_id'] for claim in state.get('accepted', []))
        pending = {issue: sources for issue, sources in evidence.items() if issue not in supplied}
        missing = set(state.get('missing_issues', [])) if repair else set()
        failed_issues = {item['issue_id'] for item in state.get('failed', [])} - set(state.get('coverage_confirmed', []))
        if repair and not rules:
            pending = {issue: sources for issue, sources in pending.items() if issue in missing | failed_issues}
        general_rules = (pending and not has_followup_context(state) and not state['scope']['contracts']
                         and all(row['kind'] == 'statute' for rows in pending.values() for row in rows)
                         and (is_single_general_rule(question) or (
                             RULE_CALCULATION.search(question) and not SPECIFIC_SITUATION.search(question)
                             and all(RULE_CALCULATION.search(state['issues'][key]['issue']) for key in pending))))
        feedback = state.get('verification_feedback', {})
        failed_claims = [{**remap_refs(row, aliases), 'review_feedback': feedback.get(row['id'], {}).get('reason', '')}
                         for row in state.get('failed', []) if row['issue_id'] in pending] if repair else []
        draft = None
        if pending and rules and not stated_rule:
            missing_conditions = {}
            for row in state.get('failed', []):
                issue = row['issue_id']
                if issue not in pending:
                    continue
                refs = required_rule_refs(state['issues'][issue])
                missing_conditions[issue] = (statute_coverage.missing_points(refs, row['text'])
                                             if state.get('statute_coverage') else
                                             consultation_topics.missing_rule_conditions(refs, question, row['text']))
            rule_prompt = prompts.RULE_SET_ANSWER
            if state.get('statute_coverage'):
                rule_prompt += guidance('statute-coverage')
            draft = self.safe_complete('answer', rule_prompt, {
                'question': question, 'evidence': pending,
                'rule_issues': {key: rules[key] for key in pending},
                'missing_conditions': missing_conditions,
                'failed_claims': failed_claims,
            }, RuleSetDraft)
        elif pending:
            calculation = (consultation_topics.late_payment_calculation(question, pending)
                           if len(state['scope']['contracts']) == 1 and not has_followup_context(state) else {})
            if (not (stated_rule or state.get('bankruptcy_remedy') or state.get('labor_performance_dismissal'))
                    and any(row['kind'] != 'contract' for rows in pending.values() for row in rows)):
                focus = state.get('followup', {}).get('focus', '')
                topics = tuple(state['issues'][key]['issue'] for key in pending)
                prompt += consultation_guidance('answer', question, focus, topics)
            if general_rules and not stated_rule:
                prompt += ('\n本轮只说明一般法律规则。按条文分别给出影响结论的条件、例外和计算分支。'
                           '所有声明使用 kind=rule，fact_keys 和 assumptions 留空。')
            schema = RuleDraft if stated_rule else RuleSetDraft if general_rules else Draft
            answer_points = {}
            if not repair:
                for row in judgment['issues']:
                    issue = row['issue_id']
                    by_id = {source['id']: source['anchor']['text'] for source in pending.get(issue, [])}
                    points = {point['point']: point['evidence_id'] for point in row.get('answer_points', [])
                              if point['evidence_id'] in by_id
                              and contains_excerpt(by_id[point['evidence_id']], point['excerpt'])}
                    if points:
                        answer_points[issue] = [{'point': point, 'evidence_id': ref} for point, ref in points.items()]
            draft = self.safe_complete('answer', prompt, {
                'question': question, 'intent': state['intent'], 'evidence': pending,
                'judgment': {'issues': [{key: value for key, value in row.items() if key != 'answer_points'}
                                        for row in judgment['issues'] if row['issue_id'] in pending]},
                'issues': {key: {'issue': state['issues'][key]['issue'], 'required_kinds': state['issues'][key]['required_kinds']}
                           for key in pending},
                **({'answer_points': answer_points} if answer_points else {}),
                'followup': state.get('followup', {}),
                'calculation': calculation,
                'mode': 'repair' if repair else 'draft',
                'failed_claims': failed_claims,
                'missing_issues': {key: state['issues'][key]['issue'] for key in pending if key in missing},
                'missing_points': {key: points for key, points in state.get('coverage_gaps', {}).items()
                                   if repair and key in pending},
                **({'missing_point_sources': {
                    key: {point: [aliases[ref] for ref in refs if ref in aliases and ref in approved[key]]
                          for point, refs in points.items() if point in state.get('coverage_gaps', {}).get(key, [])}
                    for key, points in state.get('coverage_point_sources', {}).items() if key in pending}
                } if repair else {}),
                **({'existing_claims': [row['text'] for row in state.get('accepted', [])]} if repair else {}),
            }, schema)
        generated = [claim for claim in draft.claims if claim.issue_id in pending and is_answer_statement(claim.text)] if draft else []
        if rules:
            generated = [claim.model_copy(update={'id': 'C' + claim.issue_id[1:]}) for claim in generated
                         if sum(other.issue_id == claim.issue_id for other in generated) == 1]
        claims = [*grounded, *generated]
        if grounded:
            ordered = sorted(claims, key=lambda claim: claim.issue_id)
            claims = [claim.model_copy(update={'id': f'C{i}'}) for i, claim in enumerate(ordered, 1)]
        if repair and not rules:
            failed = {item['id']: item['issue_id'] for item in state['failed']}
            repaired = [claim for claim in claims if failed.get(claim.id) == claim.issue_id]
            repaired_ids = {claim.id for claim in repaired}
            prior = state.get('accepted', [])
            used = set(failed) | {claim['id'] for claim in prior}
            fresh_ids = (f'C{i}' for i in range(1, 100) if f'C{i}' not in used)
            seen_text = {(row['issue_id'], ''.join(row['text'].split())) for row in prior}
            added = []
            for claim in claims:
                key = (claim.issue_id, ''.join(claim.text.split()))
                if claim.issue_id in missing and claim.id not in repaired_ids and key not in seen_text:
                    added.append(claim.model_copy(update={'id': next(fresh_ids)}))
                    seen_text.add(key)
            claims = [*repaired, *added]
            removed = list({issue for key, issue in failed.items() if key not in repaired_ids})
        else:
            removed = []
        canonical = {alias: key for key, alias in aliases.items()}
        return {'claims': [remap_refs(claim.model_dump(mode='json'), canonical) for claim in claims], 'repaired': repair,
                'removed_issues': removed, 'unavailable_stage': '答复模型' if pending and draft is None else ''}

    @timed('workflow.verify')
    def verify(self, state, runtime: Runtime[ConsultationRun] | None = None):
        claims = [Claim.model_validate(claim) for claim in state['claims']]
        approved = self.approved(state)
        source_ids = {key for ids in approved.values() for key in ids}
        evidence = {item.id: item for item in self.corpus(state, anchor_ids=list(source_ids), runtime=runtime)}
        aliases = evidence_aliases(state['judge_evidence'])
        input_facts = {item['key'] for item in state['intent']['facts']}
        conditions = {row['issue_id']: set(row['assumptions']) for row in state['judgment']['issues']
                      if row['status'] == 'conditional'}
        previously_seen = {row['id']: row['text_hash'] for rows in state['judge_evidence'].values() for row in rows}
        prepared = []
        invalid = []
        feedback = {}

        def reject(claim, reason, stage='draft'):
            invalid.append(claim)
            feedback[claim.id] = {'stage': stage, 'reason': reason}

        for claim in claims:
            if sum(other.id == claim.id for other in claims) != 1:
                continue
            ids = set(claim.evidence_ids)
            if not ids <= set(approved.get(claim.issue_id, [])) or not set(claim.fact_keys) <= input_facts:
                reject(claim, '请使用本争点批准的证据和已提供的事实编号。')
                continue
            sources = [evidence.get(key) for key in claim.evidence_ids]
            if any(source is None or digest(source.anchor.text) != source.text_hash
                   or previously_seen.get(source.id) != source.text_hash
                   or not source.remote_allowed for source in sources):
                reject(claim, '原引用已无法核对，请改用本争点中可核对的依据。')
                continue
            if claim.kind == 'application' and (
                not (claim.fact_keys or claim.assumptions) or not any(source.kind == 'statute' for source in sources)
            ):
                reject(claim, '若仅说明一般规则，请将类型改为 rule；判断个案时，须引用适用法条并列明已知事实或明确前提。')
                continue
            task = state.get('issues', {}).get(claim.issue_id, {})
            refs = required_rule_refs(task)
            if refs and (claim.kind != 'rule' or not refs <= {(source.title, source.anchor.locator) for source in sources}):
                reject(claim, '请用指定条文给出规则，并引用本争点要求的全部条文。')
                continue
            if refs and consultation_topics.missing_rule_conditions(refs, state['question'], claim.text):
                reject(claim, '法条说明遗漏了用户所问的必要条件或时点。')
                continue
            if state.get('statute_coverage'):
                missing_points = statute_coverage.missing_points(refs, claim.text)
                if missing_points:
                    reject(claim, '法条答复尚缺' + '、'.join(missing_points) + '。')
                    continue
            required = set(task.get('required_kinds', []))
            if claim.kind == 'application' and not required <= {source.kind for source in sources}:
                reject(claim, '请在同一条适用结论中引用该争点需要的各类依据。')
                continue
            if claim.kind == 'application' and any(
                not _assumption_covered(req, claim.assumptions) for req in conditions.get(claim.issue_id, set())
            ):
                reject(claim, '请保留证据审查给出的全部实质前提。')
                continue
            if claim.kind in {'rule', 'case', 'contract'} and not any(
                source.kind == ('statute' if claim.kind == 'rule' else claim.kind) for source in sources
            ):
                reject(claim, '请引用与声明类型对应的法条、合同条款或案例。')
                continue
            prepared.append((claim, sources))
        rules = rule_only_issues(state)
        originals = {source.id: source for _, sources in prepared for source in sources}
        coverage_issues = {}
        repair_points = {}
        # Older checkpoints can contain a technical message where a concrete omission is expected.
        gaps = {issue: [point for point in points if point != '该事项的必答要点尚未核对完成']
                for issue, points in state.get('coverage_gaps', {}).items()}
        gaps = {issue: points for issue, points in gaps.items() if points}
        point_sources = {issue: dict(points) for issue, points in state.get('coverage_point_sources', {}).items()}
        unchecked = set(state.get('coverage_unchecked', []))
        authority_gaps = dict(state.get('coverage_authority_gaps', {}))
        confirmed = set(state.get('coverage_confirmed', []))
        accepted = list(state.get('accepted', []))
        repaired = state.get('repaired', False)
        evidence_limits = {row['issue_id']: {field: row[field] for field in ('missing_fact', 'missing_authority', 'reason')
                                            if row.get(field)}
                           for row in state['judgment']['issues'] if row['status'] == 'conditional'
                           and any(row.get(field) for field in ('gap_kind', 'missing_fact', 'missing_authority'))}
        # Dedicated workflows already check their enumerated rule elements. General answers need a scope check.
        if not (rules or state.get('labor_performance_dismissal') or state.get('bankruptcy_remedy')):
            for issue in dict.fromkeys(claim.issue_id for claim, _ in prepared):
                points = gaps.get(issue, [])
                ids = approved[issue]
                if repaired and points:
                    for index, point in enumerate(points, 1):
                        known_sources = point_sources.get(issue, {}).get(point, ids)
                        repair_points[f'{issue}-P{index}'] = {'issue_id': issue, 'point': point,
                            'evidence_ids': [aliases[key] for key in known_sources if key in originals and key in ids]}
                    continue
                for key in ids:
                    source = evidence.get(key)
                    if (source and source.remote_allowed and previously_seen.get(key) == source.text_hash
                            and digest(source.anchor.text) == source.text_hash):
                        originals[key] = source
                coverage_issues[issue] = {'issue': state['issues'][issue]['issue'],
                                          'evidence_ids': [aliases[key] for key in ids if key in originals],
                                          'outstanding_points': points}
        sources = {aliases[key]: compact_evidence(source.model_dump(mode='json'), aliases)
                   for key, source in originals.items()}
        audit_prompt = prompts.AUDIT
        if coverage_issues:
            audit_prompt += prompts.COVERAGE_AUDIT
        if repair_points:
            audit_prompt += prompts.REPAIR_AUDIT
        checked = self.safe_complete('audit', audit_prompt, {
            'claims': [{'claim': remap_refs(claim.model_dump(mode='json'), aliases),
                        **({'rule_issue': rules[claim.issue_id]} if claim.issue_id in rules else {})}
                       for claim, _ in prepared],
            'sources': sources,
            'question': state['question'], 'intent': state['intent'], 'as_of': state['as_of'],
            **({'coverage_issues': coverage_issues, 'followup': state.get('followup', {}),
                'evidence_limits': {issue: evidence_limits[issue] for issue in coverage_issues if issue in evidence_limits},
                'existing_claims': [remap_refs(row, aliases) for row in accepted if row['issue_id'] in coverage_issues]}
               if coverage_issues else {}),
            **({'repair_points': repair_points} if repair_points else {}),
        }, RepairAudit if repair_points else ConsultationAudit if coverage_issues else Audit) if prepared else None
        if prepared and checked is None:
            if not state.get('audit_retried', False):
                return {'audit_retried': True, 'outcome': 'verify'}
            return {'failed': [claim.model_dump(mode='json') for claim in claims],
                    'outcome': 'render', 'unavailable_stage': '引用复核模型'}
        repair_issues = {point['issue_id'] for point in repair_points.values()}
        matched_sources = {}
        corrected = {row['id'] for row in state.get('failed', [])} if repair_points else set()
        for claim, _ in prepared:
            reviews = [item for item in checked.items if item.claim_id == claim.id] if checked else []
            if len(reviews) == 1 and reviews[0].status == 'supported':
                if not any(row['issue_id'] == claim.issue_id and row['text'].strip() == claim.text.strip()
                           and set(row['evidence_ids']) == set(claim.evidence_ids) for row in accepted):
                    if claim.issue_id in repair_issues:
                        cited = {aliases[key] for key in claim.evidence_ids}
                        matched = False
                        for key in reviews[0].covered_point_ids:
                            point = repair_points.get(key)
                            if point and point['issue_id'] == claim.issue_id:
                                supported = cited.intersection(point['evidence_ids'])
                                if supported:
                                    matched_sources.setdefault(key, set()).update(supported)
                                    matched = True
                        if not matched and claim.id not in corrected:
                            count('audit.unconfirmed_repair_claims')
                            continue
                    accepted.append(claim.model_dump(mode='json'))
            else:
                reason = reviews[0].reason if len(reviews) == 1 else ''
                reject(claim, reason or '请逐项核对声明与引用原文，只保留原文直接支持的部分。', 'audit')
        failed = [item.model_dump(mode='json') for item in invalid]
        source_kinds = {item['id']: item['kind'] for rows in state['judge_evidence'].values() for item in rows}
        covered = covered_issues(accepted, state.get('issues', {}), source_kinds)
        for key, refs in matched_sources.items():
            point = repair_points[key]
            issue, name = point['issue_id'], point['point']
            required = point_sources.get(issue, {}).get(name, [])
            if all(aliases.get(ref) in refs for ref in required):
                gaps[issue].remove(name)
                count('audit.coverage_repaired_points')
        for issue in repair_issues:
            if not gaps[issue]:
                gaps.pop(issue)
                if issue in covered and issue not in unchecked and issue not in authority_gaps:
                    confirmed.add(issue)
        needs_review = {}
        canonical = {alias: key for key, alias in aliases.items()}
        for issue, task in coverage_issues.items():
            if issue not in covered:
                continue
            confirmed.discard(issue)
            claim_rows = [row for row in accepted if row['issue_id'] == issue]
            reviews = [row for row in checked.coverage if row.issue_id == issue]
            if len(reviews) != 1 or not (reviews[0].points or reviews[0].missing_authority):
                count('audit.coverage_issue_missing_or_duplicate')
                needs_review[issue] = task
                continue
            review = reviews[0]
            task_aliases = {key: key for key in task['evidence_ids']}
            normalized_points = []
            invalid_source = False
            for point in review.points:
                norm_id = _normalize_alias(point.evidence_id, task_aliases)
                if norm_id == 'UNKNOWN_EVIDENCE':
                    invalid_source = True
                    break
                normalized_points.append((point, norm_id))
            if invalid_source:
                count('audit.coverage_invalid_source')
                needs_review[issue] = task
                continue
            if review.missing_authority:
                authority_gaps[issue] = review.missing_authority
            cited = {row['id']: set(row['evidence_ids']) for row in claim_rows}
            missing_points = dict.fromkeys(task['outstanding_points'])
            refs_by_point = point_sources.setdefault(issue, {})
            matched_sources = {}
            disputed = set()
            for point, norm_id in normalized_points:
                ref = canonical[norm_id]
                phrase = point.point.strip('。！？ ，')
                supported = {key for key in point.claim_ids if ref in cited.get(key, ())}
                if not supported and len(phrase) >= 6:
                    supported = {row['id'] for row in claim_rows if phrase in row['text'] and ref in cited[row['id']]}
                if supported:
                    matched_sources.setdefault(point.point, set()).add(ref)
                    continue
                disputed.add(point.point)
                missing_points[point.point] = None
                refs = refs_by_point.setdefault(point.point, [])
                if ref not in refs:
                    refs_by_point[point.point] = [*refs, ref]
            resolved = {point for point, refs in matched_sources.items()
                        if point not in disputed and set(refs_by_point.get(point, [])) <= refs}
            for point in resolved:
                missing_points.pop(point, None)
                refs_by_point.pop(point, None)
            if missing_points:
                gaps[issue] = list(missing_points)
            else:
                gaps.pop(issue, None)
                if issue not in authority_gaps:
                    confirmed.add(issue)
            unchecked.discard(issue)
        if repaired:
            unchecked.update(needs_review)
            needs_review.clear()
        if needs_review:
            count('audit.coverage_retry_issues', len(needs_review))
            review_source_ids = dict.fromkeys(key for task in needs_review.values() for key in task['evidence_ids'])
            followup = self.safe_complete('coverage', prompts.CHECK_OMISSIONS, {
                'question': state['question'], 'followup': state.get('followup', {}),
                'issues': needs_review,
                'evidence_limits': {issue: evidence_limits[issue] for issue in needs_review if issue in evidence_limits},
                'approved_sources': {key: {field: sources[key][field] for field in ('title', 'kind', 'anchor')}
                                     for key in review_source_ids},
                'answer': [remap_refs(row, aliases) for row in accepted if row['issue_id'] in needs_review],
            }, CoverageAudit)
            for issue, task in needs_review.items():
                reviews = [row for row in followup.items if row.issue_id == issue] if followup else []
                if len(reviews) != 1 or any(point.evidence_id not in task['evidence_ids']
                                            or not contains_excerpt(sources[point.evidence_id]['anchor']['text'], point.excerpt)
                                            for point in reviews[0].omissions):
                    unchecked.add(issue)
                    continue
                unchecked.discard(issue)
                omissions = [point for point in task['outstanding_points'] if point not in reviews[0].resolved_points]
                omissions.extend(point.point for point in reviews[0].omissions)
                refs_by_point = point_sources.setdefault(issue, {})
                for point in reviews[0].omissions:
                    ref = canonical[point.evidence_id]
                    refs = refs_by_point.setdefault(point.point, [])
                    if ref not in refs:
                        refs_by_point[point.point] = [*refs, ref]
                authority = reviews[0].missing_authority
                if authority:
                    authority_gaps[issue] = authority
                else:
                    authority_gaps.pop(issue, None)
                if omissions:
                    gaps[issue] = list(dict.fromkeys(omissions))
                else:
                    gaps.pop(issue, None)
                    if not authority:
                        confirmed.add(issue)
        if fee_allocation_question(state['question']):
            classify_fee_gaps(gaps, authority_gaps)
        point_sources = {issue: {point: refs for point, refs in point_sources.get(issue, {}).items() if point in points}
                         for issue, points in gaps.items()}
        missing = approved.keys() - covered - {row['issue_id'] for row in failed}
        missing |= gaps.keys()
        needs_repair = missing or any(row['issue_id'] not in confirmed for row in failed)
        outcome = 'repair' if needs_repair and not repaired else 'render'
        return {'accepted': accepted, 'failed': failed, 'verification_feedback': feedback,
                'coverage_gaps': gaps, 'coverage_point_sources': point_sources, 'coverage_unchecked': sorted(unchecked),
                'coverage_authority_gaps': authority_gaps,
                'coverage_confirmed': sorted(confirmed),
                'missing_issues': sorted(missing), 'outcome': outcome}

    def render(self, state, runtime: Runtime[ConsultationRun] | None = None):
        accepted = state.get('accepted', [])
        retained = list(dict.fromkeys(key for ids in state.get('retained', {}).values() for key in ids))
        checked_ids = list({*retained, *(key for claim in accepted for key in claim['evidence_ids'])})
        corpus = {item.id: item for item in self.corpus(state, anchor_ids=checked_ids, runtime=runtime)}
        claims = [claim for claim in accepted if set(claim['evidence_ids']) <= corpus.keys()]
        judgment = state.get('judgment', {})
        gaps = list(dict.fromkeys(judgment.get('gaps', []))) if (
            state.get('labor_performance_dismissal') or state.get('bankruptcy_remedy')) else []
        unavailable = state.get('unavailable_stage')
        if state.get('intent', {}).get('jurisdiction') == 'OTHER':
            gaps.insert(0, '该问题超出当前中国大陆法律资料的覆盖范围。')
        issues = state.get('issues', {})
        optional = {labor_dismissal.CASE_ID} if state.get('labor_performance_dismissal') else set()
        issue_names = {key: item['issue'] for key, item in issues.items() if key not in optional}
        answered = covered_issues(claims, issues, {key: item.kind for key, item in corpus.items()})
        if state.get('bankruptcy_remedy'):
            for issue, kinds in {'I1': {'statute'}, 'I2': {'statute'}, 'I3': {'statute', 'contract'},
                                 'I4': {'statute', 'contract'}, 'I5': {'statute'}}.items():
                if not any(claim['issue_id'] == issue and kinds <= {corpus[key].kind for key in claim['evidence_ids']}
                           for claim in claims):
                    answered.discard(issue)
        confirmed = set(state.get('coverage_confirmed', [])) if len(claims) == len(accepted) else set()
        unverified = (set(state.get('removed_issues', [])) | {row['issue_id'] for row in state.get('failed', [])}) - confirmed
        rows_by_issue = state.get('judge_evidence', {})
        reviewed = {row['issue_id']: row for row in judgment.get('issues', [])}
        conflicts = {row['issue_id']: row['reason'] for row in judgment.get('conflicts', []) if not row['resolved']}
        approved = self.approved(state)
        gap_details = {}
        gap_kinds = {}
        notices = [state['lookup_notice']] if state.get('lookup_notice') else []
        coverage_gaps = {key: list(points) for key, points in state.get('coverage_gaps', {}).items()}
        unchecked = set(state.get('coverage_unchecked', []))
        authority_gaps = dict(state.get('coverage_authority_gaps', {}))
        fee_question = fee_allocation_question(state['question'])
        if fee_question:
            classify_fee_gaps(coverage_gaps, authority_gaps)
        general_rule = (not has_followup_context(state) and not state['scope'].get('contracts')
                        and not state.get('intent', {}).get('event_date') and asks_for_general_rule(state['question']))
        for key, name in issue_names.items():
            review = reviewed.get(key, {})
            reason = review.get('reason', '').strip()
            facts_are_material = not (general_rule and key in answered)
            if key in coverage_gaps:
                notices.append(f'“{name}”尚需核对以下答复要点：' + '、'.join(p.rstrip('。') for p in coverage_gaps[key]) + '。')
            if (review.get('status') in {'insufficient', 'conditional'} or key in authority_gaps) and key not in conflicts:
                fact = review.get('missing_fact', '') if facts_are_material else ''
                authority = review.get('missing_authority') or authority_gaps.get(key, '')
                if (not fact and fee_question and not has_followup_context(state)
                        and not state['intent'].get('region') and not re.search(r'省|市|自治区|县|区的', state['question'])
                        and re.search(r'地方|当地|本地', authority or reason)):
                    authority = authority or reason
                    fact = '如需判断具体账单，请提供收费所在地，以便核对适用的地方收费规定。'
                for label, text, kind in [('需要补充事实。', fact, 'facts'), ('证据不足。', authority, 'evidence')]:
                    if text:
                        title = name if not (fact and authority) else f'{name}（{"事实" if kind == "facts" else "依据"}）'
                        gaps.append(title)
                        gap_details[title] = label + text
                        gap_kinds[title] = kind
                if fact or authority:
                    continue
            if key in conflicts:
                detail = f'依据存在待解决的冲突。{conflicts[key]}'
            elif (facts_are_material and review.get('gap_kind') == 'facts'
                  and review.get('status') in {'insufficient', 'conditional'}):
                detail = f'需要补充事实。{reason or "请提供会影响本事项判断的事实或凭证。"}'
            elif key in unverified or key in approved and key not in answered:
                if not (unavailable or key in coverage_gaps or rule_only_issues(state)):
                    notices.append(f'“{name}”的部分内容尚未通过引用复核。')
                continue
            elif key in answered or unavailable and not review:
                continue
            elif review.get('status') == 'insufficient' or not any(row['eligible'] for row in rows_by_issue.get(key, [])):
                required = issues[key].get('required_kinds') or issues[key].get('kinds', [])
                labels = {'statute': '适用条文', 'contract': '合同条款', 'case': '案例材料'}
                wanted = '、'.join(labels[kind] for kind in required)
                detail = '证据不足。' + (reason or f'当前缺少可直接回答“{name}”的{wanted}。')
            else:
                notices.append(f'“{name}”已有候选材料，证据审查尚未确认可引用的依据。')
                continue
            gaps.append(name)
            gap_details[name] = detail
            gap_kinds[name] = 'facts' if detail.startswith('需要补充事实') else 'evidence'
        if any(key in answered & unchecked and key not in coverage_gaps and name not in gap_details
               for key, name in issue_names.items()):
            notices.append('已核对所展示结论的引用依据。答复是否覆盖所有问题，暂未核对完成。')
        source_ids = list(dict.fromkeys(key for claim in claims for key in claim['evidence_ids']))
        if not claims:
            source_ids = [key for key in retained if key in corpus][:5]
            if not (gaps or notices or unavailable):
                gaps.append('缺少可完成核验的证据，或问题超出当前法域覆盖范围。')
        stale_only = {key for key, rows in rows_by_issue.items() if rows and not any(row['eligible'] for row in rows)
                      and any(row.get('source_recently_verified') is False
                              and row.get('in_force_on_relevant_date') and row.get('region_matches') for row in rows)}
        if unavailable:
            notices.append(f'{unavailable}暂未完成处理。可以稍后重试；已核验的结论会先展示。')
        elif state.get('statute_coverage'):
            if approved.keys() - answered:
                notices.append('已找到适用条文，答复尚未通过法条要点检查或引用复核。')
            elif issue_names.keys() - answered - stale_only and not notices:
                notices.append('证据不足，当前知识库未找到符合引用要求的适用条文。')
            gaps = []
        elif rule_only_issues(state):
            notices.extend(f'{issue_names[key]}的依据或答复暂未核验完成。' for key in issue_names
                           if key not in answered and key not in stale_only)
            gaps = []
        stale_only -= optional
        if stale_only:
            notices.extend(f'{issue_names[key]}检索到的法规来源需要重新核验。'
                           for key in issue_names if key in stale_only)
            gaps = [gap for gap in gaps if gap not in {issue_names[key] for key in stale_only if key in issue_names}]
        gap_details = {gap: gap_details[gap] for gap in gaps if gap in gap_details}
        failed_required = any(row['issue_id'] not in optional | confirmed for row in state.get('failed', []))
        mode = 'answer' if claims and not (gaps or notices or failed_required) else ('partial' if claims else 'source_only')
        source_meta = [{
            'id': key, 'title': corpus[key].title, 'version': corpus[key].version,
            'locator': corpus[key].anchor.locator, 'page': corpus[key].anchor.page, 'kind': corpus[key].kind,
            'official_url': corpus[key].official_url,
        } for key in source_ids]
        if optional:
            sections = [{'title': title, 'issue_ids': keys} for title, keys in labor_dismissal.SECTIONS
                        if answered.intersection(keys)]
        elif len(answered) >= 2:
            sections = [{'title': issue_names[key], 'issue_ids': [key]}
                        for key in issue_names if key in answered]
        else:
            sections = []
        unique_gaps = list(dict.fromkeys(gaps))
        calculations: list[dict] = []
        if self.options.enable_legal_calculator and claims:
            calculations = auto_calculate_from_context(
                state['question'], state.get('replies', []),
                state.get('intent', {}).get('facts', []), state['as_of'],
            )
        if (self.options.enable_case_enrichment and claims
                and not (len(claims) == 1 and claims[0].get('verbatim'))
                and not any(item['kind'] == 'case' for item in source_meta)):
            existing_ids = {item['id'] for item in source_meta}
            statute_refs = [f"{item['title']}{item['locator']}" for item in source_meta if item['kind'] == 'statute']
            try:
                matched_cases = CaseSearchService(self.store, self.models).search(
                    state['question'],
                    revision=state['scope']['snapshot'],
                    principal=state['scope']['principal'],
                    statute_refs=statute_refs,
                    limit=3,
                )
            except Exception as error:
                logger.info('类案检索补充跳过：%s', error)
                matched_cases = []
            for ev in matched_cases:
                if ev.id in existing_ids:
                    continue
                existing_ids.add(ev.id)
                corpus[ev.id] = ev
                source_meta.append({
                    'id': ev.id, 'title': ev.title, 'version': ev.version,
                    'locator': ev.anchor.locator, 'page': ev.anchor.page,
                    'kind': ev.kind, 'official_url': ev.official_url,
                })
        report_markdown = None
        if (self.options.enable_advisory_report and claims
                and not (len(claims) == 1 and claims[0].get('verbatim'))):
            on_delta = runtime.context.on_advisory_delta if runtime and runtime.context else None
            report_markdown = self._synthesize_advisory_report(
                state, claims, source_meta, corpus, unique_gaps, gap_details,
                tuple(issue_names.values()), calculations=calculations, on_delta=on_delta,
            )
        return {'result': {'mode': mode, 'claims': claims, 'gaps': unique_gaps,
                           **({'sections': sections} if sections and claims else {}),
                           **({'notices': notices} if notices else {}),
                           **({'gap_details': gap_details} if gap_details else {}),
                           **({'gap_kinds': {gap: gap_kinds[gap] for gap in gap_details}} if gap_details else {}),
                           **({'calculations': calculations} if calculations else {}),
                           **({'report_markdown': report_markdown} if report_markdown else {}),
                           'sources': source_meta, 'disclaimer': DISCLAIMER}}

    def _synthesize_advisory_report(self, state, claims: list[dict], source_meta: list[dict], corpus: dict,
                                    gaps: list[str], gap_details: dict, issue_titles: tuple[str, ...],
                                    *, calculations: list[dict] | None = None, on_delta=None) -> str | None:
        complete_text = getattr(self.models, 'complete_text', None)
        if not callable(complete_text):
            return None
        source_index = {item['id']: index for index, item in enumerate(source_meta, 1)}
        advisory_sources = [{
            'index': index,
            'title': item['title'],
            'locator': item['locator'],
            'kind': item['kind'],
            'text': corpus[item['id']].anchor.text[:500] if item['id'] in corpus else '',
        } for index, item in enumerate(source_meta, 1)]
        advisory_claims = [{
            'id': claim['id'],
            'kind': claim['kind'],
            'text': claim['text'],
            'citations': [source_index[key] for key in claim['evidence_ids'] if key in source_index],
            **({'assumptions': claim['assumptions']} if claim.get('assumptions') else {}),
        } for claim in claims]
        focus = state.get('followup', {}).get('focus', '')
        concise_rule = is_general_rule_consultation(
            state['question'],
            replies=state.get('replies'),
            event_date=state.get('intent', {}).get('event_date'),
            contracts=state.get('scope', {}).get('contracts'),
            calculations=calculations,
            labor_dismissal_mode=bool(state.get('labor_performance_dismissal')),
        )
        blueprint = advisory_blueprint(
            state['question'], focus, issue_titles,
            labor_dismissal_mode=bool(state.get('labor_performance_dismissal')),
            concise_rule_mode=concise_rule,
        )
        max_tokens = 1536 if concise_rule else 3072
        payload = {
            'question': state['question'],
            'as_of': state['as_of'],
            'facts': state.get('intent', {}).get('facts', []),
            'assumptions': state.get('intent', {}).get('assumptions', []),
            'verified_claims': advisory_claims,
            'sources': advisory_sources,
            'gaps': gaps,
            'gap_details': gap_details,
            'has_case_sources': any(item['kind'] == 'case' for item in source_meta),
            **({'verified_calculations': calculations} if calculations else {}),
        }
        started = perf_counter()
        status = 'ok'
        try:
            try:
                raw = complete_text(
                    'advisory', prompts.ADVISORY_REPORT + blueprint, payload,
                    on_delta=on_delta, max_tokens=max_tokens,
                )
            except TypeError:
                raw = complete_text('advisory', prompts.ADVISORY_REPORT + blueprint, payload)
        except ModelUnavailable as error:
            status = 'degraded'
            logger.info('顾问报告生成失效，降级返回核验结论：%s', error)
            return None
        cleaned = sanitize_advisory_report(raw, source_meta, corpus)
        if cleaned is None:
            status = 'rejected'
        logger.info('咨询顾问报告生成：status=%s elapsed_ms=%.1f', status, (perf_counter() - started) * 1000)
        return cleaned

    def build(self, checkpointer):
        graph = StateGraph(ConsultationState, context_schema=ConsultationRun)
        for name in ('query', 'clarify', 'plan', 'rewrite', 'route', 'worker', 'merge', 'judge', 'answer', 'verify', 'render'):
            graph.add_node(name, getattr(self, name))
        graph.add_node('repair', lambda state: self.answer(state, repair=True))
        graph.add_edge(START, 'query')
        graph.add_conditional_edges('query', operator.itemgetter('outcome'),
                                    {'plan': 'plan', 'clarify': 'clarify', 'limit': 'render', 'answer': 'answer'})
        graph.add_edge('clarify', 'query')
        graph.add_conditional_edges('plan', operator.itemgetter('outcome'),
                                    {'retrieve': 'route', 'limited': 'render'})
        graph.add_conditional_edges('rewrite', operator.itemgetter('outcome'),
                                    {'retrieve': 'route', 'limited': 'render', 'answer': 'answer'})
        graph.add_conditional_edges('route', self.fanout, ['worker', 'merge'])
        graph.add_edge('worker', 'merge')
        graph.add_edge('merge', 'judge')
        graph.add_conditional_edges('judge', operator.itemgetter('outcome'),
                                    {'clarify': 'clarify', 'rewrite': 'rewrite', 'answer': 'answer', 'limited': 'render'})
        graph.add_edge('answer', 'verify')
        graph.add_edge('repair', 'verify')
        graph.add_conditional_edges('verify', operator.itemgetter('outcome'),
                                    {'verify': 'verify', 'repair': 'repair', 'render': 'render'})
        graph.add_edge('render', END)
        return graph.compile(checkpointer=checkpointer)
