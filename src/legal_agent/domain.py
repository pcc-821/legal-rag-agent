import re
from datetime import date
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

Kind = Literal['statute', 'case', 'contract']
Encoder = Literal['local', 'siliconflow']
Jurisdiction = Literal['CN_MAINLAND', 'OTHER', 'UNCERTAIN']


class Record(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class Anchor(Record):
    locator: str = Field(min_length=1, max_length=160)
    text: str = Field(min_length=1, max_length=3600)
    page: int | None = Field(default=None, ge=1)
    references: list[str] = Field(default_factory=list, max_length=20)
    effective_from: date | None = None
    effective_until: date | None = None
    hierarchy: str = Field(default='', max_length=240)
    doc_queries: list[str] = Field(default_factory=list, max_length=8)

    @model_validator(mode='after')
    def validate_interval(self) -> Self:
        if self.effective_from and self.effective_until and self.effective_from >= self.effective_until:
            raise ValueError('生效日期必须早于失效日期')
        return self


class Document(Record):
    document_id: str = Field(pattern=r'^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$')
    version: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=200)
    kind: Kind
    jurisdiction: str = 'CN_MAINLAND'
    region: str = '全国'
    authority: str = ''
    official_url: str | None = None
    publisher: str = ''
    verified_on: date | None = None
    owner: str | None = None
    cloud_allowed: bool = False
    anchors: list[Anchor] = Field(min_length=1, max_length=2000)

    @model_validator(mode='after')
    def validate_source(self) -> Self:
        if self.kind == 'contract':
            if not self.owner:
                raise ValueError('合同必须指定 owner')
        else:
            if not self.official_url or not self.publisher or not self.verified_on:
                raise ValueError('法规和案例必须包含官方链接、发布者和核验日期')
            url = urlsplit(self.official_url)
            host = url.hostname or ''
            if url.scheme != 'https' or url.username or not host.endswith(('.gov.cn', '.npc.gov.cn', '.court.gov.cn')):
                raise ValueError('只接受官方机构 HTTPS 链接')
        keys = [(a.locator, a.page) for a in self.anchors]
        if len(keys) != len(set(keys)):
            raise ValueError('同一版本内的条款定位必须唯一')
        return self


class Evidence(Record):
    id: str
    version_id: str
    document_id: str
    version: str
    title: str
    kind: Kind
    jurisdiction: str
    region: str
    authority: str
    official_url: str | None
    verified_on: date | None
    cloud_allowed: bool
    private: bool = False
    anchor: Anchor
    text_hash: str
    graph_version: str | None = None
    source_note: str | None = None

    @property
    def remote_allowed(self) -> bool:
        return self.cloud_allowed or (self.kind != 'contract' and not self.private)


class Fact(Record):
    key: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=500)


class Intent(Record):
    action: Literal['plan', 'clarify', 'limit']
    goal: str = Field(min_length=1, max_length=1500)
    jurisdiction: Jurisdiction
    facts: list[Fact] = Field(default_factory=list, max_length=15)
    event_date: date | None = None
    region: str | None = None
    assumptions: list[str] = Field(default_factory=list, max_length=8)
    questions: list[str] = Field(default_factory=list, max_length=2)


class Task(Record):
    issue_id: str = Field(pattern=r'^I[1-9][0-9]?$')
    issue: str = Field(min_length=1, max_length=250)
    semantic: str = Field(min_length=1, max_length=450)
    keywords: str = Field(min_length=1, max_length=300)
    kinds: list[Kind] = Field(min_length=1, max_length=3)
    exact_ref: str | None = Field(default=None, max_length=160)
    relevant_on: date | None = None
    required_kinds: list[Kind] = Field(default_factory=list, max_length=3)
    law_refs: list[tuple[str, str]] = Field(default_factory=list, max_length=6)
    rule_only: bool = False

    @model_validator(mode='after')
    def validate_required_kinds(self) -> Self:
        if not set(self.required_kinds) <= set(self.kinds):
            raise ValueError('必要依据类型必须属于检索范围')
        if self.rule_only and (self.kinds != ['statute'] or not self.law_refs):
            raise ValueError('定向规则查询必须指定法规条文')
        return self


class Plan(Record):
    tasks: list[Task] = Field(min_length=1, max_length=6)


class ScopedTask(Task):
    request_span: str = Field(default='', max_length=250)
    scope: Literal['requested', 'duplicate', 'extension'] = 'requested'
    duplicate_of: str | None = None


class ConsultationPlan(Plan):
    tasks: list[ScopedTask] = Field(min_length=1, max_length=6)


class TriagePlan(Intent):
    tasks: list[ScopedTask] = Field(default_factory=list, max_length=6)


class Route(Record):
    graph_issue_ids: list[str] = Field(max_length=6)


class HydeExpansion(Record):
    laws: list[str] = Field(default_factory=list, max_length=4)
    concepts: str = Field(default='', max_length=300)
    hyde_article: str = Field(default='', max_length=600)


class DocQueries(Record):
    queries: list[str] = Field(default_factory=list, max_length=6)


class SourcedAnswerPoint(Record):
    point: str = Field(min_length=1, max_length=150)
    evidence_id: str
    excerpt: str = Field(min_length=12, max_length=1200)


class IssueResult(Record):
    issue_id: str
    status: Literal['supported', 'conditional', 'insufficient']
    evidence_ids: list[str] = Field(max_length=12)
    reason: str = Field(min_length=1, max_length=500)
    assumptions: list[str] = Field(default_factory=list, max_length=6)
    gap_kind: Literal['evidence', 'facts'] | None = None
    missing_fact: str = Field(default='', max_length=200)
    missing_authority: str = Field(default='', max_length=200)
    answer_points: list[SourcedAnswerPoint] = Field(default_factory=list, max_length=8)


class Conflict(Record):
    issue_id: str
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)
    resolved: bool
    reason: str = Field(min_length=1, max_length=500)


class Judgment(Record):
    decision: Literal['pass', 'retrieve', 'clarify', 'partial', 'insufficient']
    issues: list[IssueResult] = Field(max_length=6)
    gaps: list[str] = Field(default_factory=list, max_length=10)
    conflicts: list[Conflict] = Field(default_factory=list, max_length=10)
    patches: list[Task] = Field(default_factory=list, max_length=6)
    questions: list[str] = Field(default_factory=list, max_length=2)


class Claim(Record):
    id: str = Field(pattern=r'^C[1-9][0-9]?$')
    issue_id: str
    kind: Literal['rule', 'application', 'contract', 'case']
    text: str = Field(min_length=1, max_length=1200)
    evidence_ids: list[str] = Field(min_length=1, max_length=8)
    fact_keys: list[str] = Field(default_factory=list, max_length=8)
    assumptions: list[str] = Field(default_factory=list, max_length=6)


class Draft(Record):
    claims: list[Claim] = Field(max_length=16)


class RuleClaim(Claim):
    kind: Literal['rule']
    fact_keys: list[str] = Field(default_factory=list, max_length=0)
    assumptions: list[str] = Field(default_factory=list, max_length=0)


class RuleDraft(Draft):
    claims: list[RuleClaim] = Field(max_length=1)


class RuleSetDraft(Draft):
    claims: list[RuleClaim] = Field(max_length=6)


class AuditItem(Record):
    claim_id: str
    status: Literal['supported', 'partial', 'unsupported']
    reason: str = Field(default='', max_length=300)


class Audit(Record):
    items: list[AuditItem] = Field(max_length=16)


class AnswerPoint(Record):
    point: str = Field(min_length=1, max_length=150)
    evidence_id: str
    claim_ids: list[str] = Field(max_length=16)


class IssueCoverage(Record):
    issue_id: str
    points: list[AnswerPoint] = Field(max_length=24)
    missing_authority: str = Field(default='', max_length=200)


class ConsultationAudit(Audit):
    coverage: list[IssueCoverage] = Field(default_factory=list, max_length=6)


class RepairAuditItem(AuditItem):
    covered_point_ids: list[str] = Field(default_factory=list, max_length=24)


class RepairAudit(ConsultationAudit):
    items: list[RepairAuditItem] = Field(max_length=16)


class CoverageDecision(Record):
    issue_id: str
    omissions: list[SourcedAnswerPoint] = Field(max_length=24)
    resolved_points: list[str] = Field(default_factory=list, max_length=24)
    missing_authority: str = Field(default='', max_length=200)


class CoverageAudit(Record):
    items: list[CoverageDecision] = Field(max_length=6)


def normalize_ref(value: str) -> str:
    import unicodedata

    return re.sub(r'[\s《》]', '', unicodedata.normalize('NFKC', value)).casefold()
