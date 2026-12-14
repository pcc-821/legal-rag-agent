import re
from datetime import date

from .domain import Claim, Evidence, Task
from .retrieval import effective


BANKRUPTCY_LAW = '中华人民共和国企业破产法'
BANKRUPTCY_RULES = '最高人民法院关于适用《中华人民共和国企业破产法》若干问题的规定（二）'
CIVIL_CODE = '中华人民共和国民法典'
GUARANTEE_RULES = '最高人民法院关于适用《中华人民共和国民法典》有关担保制度的解释'

ACCEPTED = re.compile(r'法院.{0,12}(?:受理|裁定受理).{0,8}破产|破产(?:申请|案件)?.{0,12}受理')
REMEDIES = re.compile(r'维权|怎么办|怎么处理|如何处理|怎么追回|如何追回|怎么追讨|如何追讨|采取什么措施|有哪些途径')
CLAUSES = {
    'I2': (re.compile(r'付款义务与期限|结清期限|应.{0,25}支付.{0,6}货款'),
           re.compile(r'(?:逾期|迟延).{0,30}违约金')),
    'I3': (re.compile(r'所有权保留|所有权(?:仍归|归|由.{0,8}保留)|保留.{0,8}所有权'),),
    'I4': (re.compile(r'连带(?:责任)?保证|保证(?:人|期间|担保)'),),
}
ISSUES = {
    'I1': ('债权申报期限、起算日和申报对象', '企业破产法 第四十五条 第四十八条 债权申报 公告 管理人 补充申报'),
    'I2': ('货款及逾期违约金申报范围和停止计息', '企业破产法 第四十六条 第四十九条 货款 逾期付款违约金 停止计息 受理日'),
    'I3': ('合同所有权保留、库存核验及向管理人主张取回权', '买受人破产 所有权保留 库存货物 取回权 继续履行 解除合同'),
    'I4': ('依据合同保证条款向保证人主张责任及保证期间', '债务人破产 连带责任保证 保证期间 保证人 担保制度解释'),
    'I5': ('未获其他清偿的普通货款债权顺位及按比例分配', '企业破产法 第一百一十三条 普通破产债权 清偿顺位 按比例分配'),
}
REFERENCES = {
    'I1': ((BANKRUPTCY_LAW, '第四十五条'), (BANKRUPTCY_LAW, '第四十八条'),
           (BANKRUPTCY_LAW, '第十四条'), (BANKRUPTCY_LAW, '第五十六条')),
    'I2': ((BANKRUPTCY_LAW, '第四十六条'), (BANKRUPTCY_LAW, '第四十九条'), (CIVIL_CODE, '第五百八十五条')),
    'I3': ((BANKRUPTCY_LAW, '第三十八条'), (CIVIL_CODE, '第六百四十一条'),
           (BANKRUPTCY_RULES, '第三十四条'), (BANKRUPTCY_RULES, '第三十七条'),
           (BANKRUPTCY_RULES, '第三十八条'), (BANKRUPTCY_RULES, '第二十六条')),
    'I4': ((CIVIL_CODE, '第六百八十八条'), (CIVIL_CODE, '第六百九十三条'),
           (GUARANTEE_RULES, '第二十三条'), (GUARANTEE_RULES, '第二十二条'),
           (BANKRUPTCY_LAW, '第一百二十四条'), (CIVIL_CODE, '第六百九十一条')),
    'I5': ((BANKRUPTCY_LAW, '第一百一十三条'),),
}


def applies(question: str, contracts: list[str]) -> bool:
    return bool(len(contracts) == 1 and ACCEPTED.search(question) and REMEDIES.search(question)
                and re.search(r'货款|供货|买卖|付款', question))


def contract_clauses(corpus: list[Evidence], issue_id: str) -> list[Evidence]:
    selected = [item for item in corpus if item.kind == 'contract']
    hits = []
    for pattern in CLAUSES.get(issue_id, ()):
        matching = [item for item in selected if pattern.search(item.anchor.text)]
        # A discrete clause is more useful than an undivided copy of the document.
        matching.sort(key=lambda item: len(item.anchor.text))
        hits.extend(matching[:2])
    return list({item.id: item for item in hits}.values())[:3]


def plan(question: str, contracts: list[Evidence]) -> list[Task]:
    visible = [item for item in contracts if item.remote_allowed]
    tasks = []
    for issue_id, (issue, query) in ISSUES.items():
        if issue_id == 'I3' and not (contract_clauses(visible, issue_id) or re.search(r'取回|所有权保留', question)):
            continue
        if issue_id == 'I4' and not (contract_clauses(visible, issue_id) or re.search(r'保证|担保', question)):
            continue
        tasks.append(Task(issue_id=issue_id, issue=issue, semantic=query, keywords=query,
                          kinds=['statute', 'contract'] if issue_id in CLAUSES else ['statute']))
    return tasks


def preferred_evidence(corpus: list[Evidence], tasks: dict[str, Task], event_date: date | None,
                       as_of: date, freshness_days: int) -> dict[str, list[str]]:
    indexed = {}
    for item in corpus:
        if item.kind == 'statute' and item.jurisdiction == 'CN_MAINLAND' and item.region == '全国':
            indexed.setdefault((item.title, item.anchor.locator), []).append(item)
    preferred = {}
    for issue_id, task in tasks.items():
        day = task.relevant_on or event_date or as_of
        ids = [item.id for item in contract_clauses(corpus, issue_id)]
        for ref in REFERENCES[issue_id]:
            choices = indexed.get(ref, [])
            if choices:
                best = max(choices, key=lambda item: (
                    effective(item, day, as_of, freshness_days), item.verified_on or date.min, item.id,
                ))
                ids.append(best.id)
        preferred[issue_id] = ids
    return preferred


UNPAID_AMOUNT = re.compile(
    r'欠\s*(?:我方|我们|我|供货方)?\s*(?:的)?\s*(?:货款)?\s*(?:人民币)?\s*'
    r'([0-9０-９,，.零〇一二两三四五六七八九十百千\s]+(?:万\s*)?元)'
)
LATE_PENALTY = CLAUSES['I2'][1]
RETAINED_UNTIL_PAID = re.compile(r'(?:未付清|(?:付清|结清).{0,16}前)[^。\n；]{0,75}所有权(?:仍归|仍属|保留)')
JOINT_GUARANTEE = re.compile(r'[^。\n；;]{0,160}(?:提供|承担|作出)\s*连带(?:责任)?保证[^。\n；;]{0,60}')
NEGATIVE_GUARANTEE = re.compile(r'(?:不|无须|无需)(?:再|予|应)?(?:提供|承担|作出)|不构成|免除')
GUARANTEE_PERIOD = re.compile(r'保证期间(?:为|是|[：:])[^。\n；;]{1,90}')


def provision_in(rows: list[dict], title: str, locator: str, *phrases: str):
    return next((row for row in rows if row['kind'] == 'statute' and row['title'] == title
                 and row['anchor']['locator'] == locator
                 and all(phrase in row['anchor']['text'] for phrase in phrases)), None)


def declaration_sources(rows: list[dict]) -> list[dict]:
    found = [provision_in(rows, BANKRUPTCY_LAW, '第四十五条', '发布受理破产申请公告', '三十日', '三个月'),
             provision_in(rows, BANKRUPTCY_LAW, '第四十八条', '向管理人申报债权'),
             provision_in(rows, BANKRUPTCY_LAW, '第十四条', '公告应当载明', '申报债权的期限')]
    return found if all(found) else []


def grounded_claims(question: str, evidence: dict[str, list[dict]], judgment: dict) -> list[Claim]:
    """Compose supported steps from exact approved provisions and selected contract passages."""
    conditions = {row['issue_id']: row['assumptions'] for row in judgment['issues']}
    claims = []

    def provision(issue: str, title: str, locator: str, *phrases: str):
        return provision_in(evidence.get(issue, []), title, locator, *phrases)

    def clause(issue: str, pattern: re.Pattern):
        return next((row for row in evidence.get(issue, []) if row['kind'] == 'contract'
                     and pattern.search(row['anchor']['text'])), None)

    def add(issue: str, kind, text: str, *sources):
        if sources and all(sources):
            claims.append(Claim(id=f'C{issue[1:]}', issue_id=issue, kind=kind, text=text,
                                evidence_ids=list(dict.fromkeys(row['id'] for row in sources)),
                                assumptions=(conditions.get(issue) or ['以你描述的破产受理和欠款情况属实为前提'])
                                if kind == 'application' else []))

    add('I1', 'rule', '法院确定本案债权申报期限，自发布受理破产申请公告之日起算，最短三十日，最长三个月。'
        '在公告载明的申报期限内向管理人申报。',
        *declaration_sources(evidence.get('I1', [])))

    amount = UNPAID_AMOUNT.search(question)
    penalty = clause('I2', LATE_PENALTY)
    if amount and penalty:
        add('I2', 'application', f'按你描述，申报未付货款本金{amount[1].strip()}。'
            f'按合同{penalty["anchor"]["locator"]}另列破产申请受理前已经发生的逾期付款违约金，'
            '提供计算依据和相关证据，由管理人审查。附利息的债权自破产申请受理时起停止计息。',
            penalty, provision('I2', BANKRUPTCY_LAW, '第四十六条', '停止计息'),
            provision('I2', BANKRUPTCY_LAW, '第四十九条', '债权的数额', '提交有关证据'),
            provision('I2', CIVIL_CODE, '第五百八十五条', '违约金'))

    retained = clause('I3', RETAINED_UNTIL_PAID)
    if retained:
        add('I3', 'application', f'依据合同{retained["anchor"]["locator"]}的所有权保留约定，'
            '尽快向管理人申请核对库存，就仍可识别、尚未转移所有权的未付清货物主张取回。'
            '管理人解除合同的，可依法主张取回。若管理人决定继续履行，应及时付款。其无正当理由未及时付款并造成损害时，'
            '也可主张取回，但已付款达到总价款百分之七十五或第三人已善意取得所有权等法定例外除外。',
            retained, provision('I3', BANKRUPTCY_LAW, '第三十八条', '通过管理人取回'),
            provision('I3', BANKRUPTCY_RULES, '第三十七条', '继续履行', '百分之七十五', '第三人善意取得'),
            provision('I3', BANKRUPTCY_RULES, '第三十八条', '决定解除', '主张取回'))

    guarantee = clause('I4', JOINT_GUARANTEE)
    if guarantee and not NEGATIVE_GUARANTEE.search(JOINT_GUARANTEE.search(guarantee['anchor']['text'])[0]):
        agreement = JOINT_GUARANTEE.search(guarantee['anchor']['text'])[0].strip()
        agreement = re.sub(r'^\d+(?:\.\d+)+\s*', '', agreement)
        period = GUARANTEE_PERIOD.search(guarantee['anchor']['text'])
        period_text = period[0] if period else ''
        timing = f'合同写明“{period_text}”。' if period_text and period_text not in agreement else ''
        add('I4', 'application', f'合同{guarantee["anchor"]["locator"]}写明“{agreement}”。{timing}'
            '若保证已有效成立，且仍在保证期间，可书面要求保证人在约定范围内承担连带保证责任，并留存送达凭证。'
            '在破产程序申报债权后，可依法起诉保证人，无需等到破产分配结束。已获清偿的部分应计入总受偿额。',
            guarantee,
            provision('I4', CIVIL_CODE, '第六百八十八条', '保证范围内', '承担保证责任'),
            provision('I4', CIVIL_CODE, '第六百九十三条', '未在保证期间'),
            provision('I4', GUARANTEE_RULES, '第二十三条', '申报债权后', '超出债权'))

    add('I5', 'rule', '被确认为普通破产债权的货款余额，在破产费用、共益债务以及法定职工债权、相关社保费用和欠税之后清偿。'
        '财产不足以清偿同一顺位债权的，按比例分配。',
        provision('I5', BANKRUPTCY_LAW, '第一百一十三条', '普通破产债权', '按照比例分配'))
    return claims
