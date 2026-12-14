import re

from .domain import Claim, Task


PERFORMANCE = ('中华人民共和国著作权法', '第四十条')
OVERDUE_INTEREST = ('最高人民法院关于审理民间借贷案件适用法律若干问题的规定', '第二十八条')
MARK_USE = ('中华人民共和国商标法', '第十条')
MARK_REGISTRATION = ('中华人民共和国商标法', '第十一条')
OPEN_ENDED_CONTRACT = ('中华人民共和国劳动合同法', '第八十二条')
WORK_CONTRACT_TERMS = ('中华人民共和国民法典', '第七百七十一条')
PERFORMANCE_PARTS = re.compile(
    r'什么是职务表演|如何认定职务表演|职务表演(?:是什么|如何认定)|'
    r'(?:职务表演(?:的)?|其)?权利(?:归属于谁|归谁(?:所有)?|归属如何(?:确定)?|如何归属|由谁享有)'
)
INTEREST_PARTS = re.compile(
    r'(?:逾期利息(?:能否主张|(?:可以|能)主张吗|(?:应当|应该)?(?:怎么计算|怎么算|如何计算|如何计息))|'
    r'(?:出借人)?(?:可以|能否|能不能)(?:向借款人)?主张(?:支付)?逾期利息吗?|(?:怎么|如何)计算逾期利息)'
)

# Retain statutory qualifiers together in each branch, including the applicable rate date.
POINTS = {
    WORK_CONTRACT_TERMS: {
        '通常约定的项目及其范围': r'一般包括.*?标的.*?数量.*?质量.*?报酬.*?承揽方式.*?材料的提供.*?履行期限.*?验收标准和方法',
    },
    OPEN_ENDED_CONTRACT: {
        '违反规定未订立无固定期限合同': r'违反本法规定不与劳动者订立无固定期限劳动合同',
        '从应当订立之日起每月支付二倍工资': r'自应当订立无固定期限劳动合同之日起向劳动者每月支付二倍的工资',
    },
    MARK_USE: {
        '禁止使用的标志及列举范围': r'不得作为商标使用.*?红十字.*?民族歧视.*?不良影响',
        '地名范围、其他含义及集体或证明商标例外': r'县级以上行政区划的地名.*?公众知晓的外国地名.*?其他含义.*?集体商标.*?证明商标.*?除外',
        '已注册地名商标继续有效': r'已经注册.*?地名.*?继续有效',
    },
    MARK_REGISTRATION: {
        '禁止注册的标志': r'不得作为商标注册.*?通用名称.*?缺乏显著特征',
        '使用取得显著特征的注册例外': r'经过使用取得显著特征.*?便于识别.*?可以作为商标注册',
    },
    PERFORMANCE: {
        '认定职务表演的演出任务': r'演员为完成本演出单位的演出任务',
        '演员表明身份及保护表演形象不受歪曲的权利': r'表明身份[^。；]*和保护表演形象不受歪曲',
        '其他权利由当事人约定': r'其他权利[^。；]*由当事人约定',
        '无约定或约定不明时由演出单位享有': r'没有约定或者约定不明确[^。；]*由演出单位享有',
        '权利归演员时演出单位可在业务范围内免费使用': r'由演员享有[^。；]*业务范围内免费使用',
    },
    OVERDUE_INTEREST: {
        '说明民间借贷适用范围': r'民间借贷',
        '从约定并适用合同成立时的一年期贷款市场报价利率四倍上限':
            r'逾期利率有约定[^。；]*从其约定[^。；]*合同成立时一年期贷款市场报价利率四倍',
        '两种利率均未约定时，从逾期日起参照当时一年期贷款市场报价利率':
            r'既未约定借期内利率[，、]?也未约定逾期利率[^。；]*自逾期还款之日起[^。；]*当时一年期贷款市场报价利率',
        '已约定借期内利率但未约定逾期利率时，从逾期日起按借期内利率':
            r'约定了借期内利率但是未约定逾期利率[^。；]*自逾期还款之日起[^。；]*按照借期内利率',
    },
}


def plan(question: str) -> list[Task]:
    text = re.sub(r'\s+', '', question).strip('，,。？?；;')
    text = re.sub(r'^(?:请问|请说明|请解释)[：:，,]?', '', text)
    parts = re.split(r'[，,。？?；;、]+', text)
    mark_question = re.fullmatch(
        r'哪些标志(?:不能|不得)作为商标(注册|使用)[，,]?(?:也|且|并且)?(?:不能|不得)作为商标(注册|使用)', text)
    if mark_question and len(set(mark_question.groups())) == 2:
        return [Task(issue_id=f'I{i}', issue=f'哪些标志不得作为商标{action}，有哪些例外',
                     semantic=f'商标{action}的禁止情形及例外', keywords=f'商标 {action} {ref[1]}',
                     kinds=['statute'], required_kinds=['statute'], law_refs=[ref], rule_only=True)
                for i, (action, ref) in enumerate([('使用', MARK_USE), ('注册', MARK_REGISTRATION)], 1)]
    if re.fullmatch(r'(?:订立|签订)?承揽合同(?:[，,]合同)?(?:中|的内容)?'
                    r'(?:一般)?(?:需要|应当|应)?(?:包括|包含|约定|有哪些)(?:哪些)?(?:内容|条款|事项)?', text):
        ref, issue = WORK_CONTRACT_TERMS, '承揽合同通常包括的条款'
    elif re.fullmatch(r'用人单位(?:违反(?:劳动(?:合同)?法|法律)规定|未依法|依法应当但)?'
                    r'(?:不与劳动者订立|未与劳动者订立)无固定期限劳动合同[，,]?'
                    r'(?:应当|应|需要)?承担(?:何种|什么|哪些)(?:法律)?责任', text):
        ref, issue = OPEN_ENDED_CONTRACT, '违反规定未订立无固定期限劳动合同的责任及起算点'
    elif '职务表演' in text and all(PERFORMANCE_PARTS.fullmatch(part) for part in parts):
        ref, issue = PERFORMANCE, '职务表演的认定、权利归属与单位使用权'
    else:
        interest = re.sub(r'^民间借贷(?:中|的)?[，,]?', '', text)
        interest = re.sub(r'^(?:如果|若)借款人(?:到期|逾期)未(?:还款|偿还借款)[，,]', '', interest)
        if not all(INTEREST_PARTS.fullmatch(part) for part in re.split(r'[，,。？?；;、]+', interest)):
            return []
        ref, issue = OVERDUE_INTEREST, '民间借贷逾期利息的主张与计算'
    query = f'{ref[0]}{ref[1]} {issue}'
    return [Task(issue_id='I1', issue=issue, semantic=query, keywords=query, kinds=['statute'],
                 law_refs=[ref], required_kinds=['statute'], rule_only=True)]


def missing_points(refs: set[tuple[str, str]], text: str) -> list[str]:
    compact = re.sub(r'\s+', '', text)
    return [point for ref in sorted(refs) for point, pattern in POINTS.get(ref, {}).items()
            if not re.search(pattern, compact)]


def enumerated_rule_draft(question: str, evidence: dict[str, list[dict]]) -> list[Claim]:
    """For a closed list question, match the statutory list heading and keep the entire article."""
    question = question.strip('。？? ').removeprefix('请问').replace('不能', '不得')
    request = re.fullmatch(r'哪些([^，、。？?]{1,12}?)(不得[^？?。]+)', question)
    if not request or len(evidence) != 1:
        return []
    subject, predicates = request.groups()
    actions = re.split(r'[，,](?:也|且|并且)?', predicates)
    headings = {f'下列{subject}{action}' for action in actions}
    issue, rows = next(iter(evidence.items()))
    by_heading = {}
    for row in rows:
        if row['kind'] != 'statute':
            return []
        anchor = row['anchor']
        article = anchor['text'].strip().removeprefix(anchor['locator']).strip()
        heading = re.split(r'[:：]', article, maxsplit=1)[0].strip()
        if heading not in headings or len(article) > 1200 or '（一）' not in article:
            return []
        previous = by_heading.get(heading)
        if previous and previous[0] != article:
            return []
        by_heading[heading] = (article, row['id'])
    if by_heading.keys() != headings:
        return []
    return [Claim(id=f'C{i}', issue_id=issue, kind='rule', text=article, evidence_ids=[key])
            for i, (article, key) in enumerate(by_heading.values(), 1)]


def grounded_claims(evidence: dict[str, list[dict]]) -> list[Claim]:
    claims = []
    for issue, rows in evidence.items():
        if len(rows) != 1:
            continue
        row = rows[0]
        locator = row['anchor']['locator']
        ref = (row['title'], locator)
        if ref not in POINTS or row['kind'] != 'statute':
            continue
        text = row['anchor']['text'].strip().removeprefix(locator).lstrip()
        if ref == OPEN_ENDED_CONTRACT:
            text = next((sentence.strip() + '。' for sentence in text.split('。')
                         if not missing_points({ref}, sentence)), '')
        if ref == OVERDUE_INTEREST:
            text = '如果是民间借贷，可以按以下规则主张逾期利息。\n\n' + text
        if len(text) <= 1200 and not missing_points({ref}, text):
            claims.append(Claim(id=f'C{issue[1:]}', issue_id=issue, kind='rule',
                                text=text, evidence_ids=[row['id']]))
    return claims
