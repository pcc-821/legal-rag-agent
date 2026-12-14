import re
from importlib.resources import files
from typing import Literal


CONSULTATION_TOPICS = {
    'labor-disputes': re.compile(r'劳动合同|劳动法|劳动争议|劳动仲裁|劳动关系|劳动者|工伤|雇主|辞退|被开除|裁员|辞职|离职|欠薪|'
                                r'加班|社保|社会保险|拖欠工资|最低工资|降薪|试用期|竞业限制|劳务派遣|经济补偿金'),
    'contract-debt': re.compile(r'(?<!劳动)合同(?!法|工)|协议|借款|借钱|债[务权]|买卖|欠款|逾期利息|违约|租赁|租房|房东|'
                               r'租金|出租人|承租人|保证人|担保|抵押|质押|质权|留置[物权]|交付|定金|货款|返还押金|'
                               r'仓储|寄存人|保管人|放贷|砍头息|保险人|供电|供热|供气'),
    'family-inheritance': re.compile(r'离婚|结婚|婚姻|彩礼|夫妻|配偶|监护|抚养|探望|赡养|继承|遗嘱|遗产|收养|家庭暴力|同居|'
                                     r'共同还贷|共同财产|婚前|婚后'),
    'tort-consumer': re.compile(r'侵权|人身损害|人身安全|伤残|交通事故|医疗损害|医疗事故|产品(?:缺陷|质量)|归责|过错责任|'
                                r'消费者|网购|退货|退款|售假|假冒商品|价格欺诈|食品安全|人格权|肖像|名誉|隐私|个人信息|高空抛物|'
                                r'旅游|航班|机票|快递|动物.{0,12}(?:损害|伤人)|高度危险|环境污染|生态破坏|尸体.{0,8}火化|法人.{0,8}(?:名称|简称)'),
    'property-neighborhood': re.compile(r'物业(?!服务合同)|小区|业主|停车位|相邻关系|宅基地|承包地|房屋(?:质量|漏水|过户|所有权)|'
                                        r'不动产登记|地役权|通行权|(?:邻居|隔壁).{0,32}(?:通道|通行|围墙|装修|气味|出入|果园)'),
    'business-disputes': re.compile(r'股东|股权|出资|董事|监事|公司决议|合伙|企业破产|破产|公司.{0,8}(?:注销|清算|解散)|'
                                    r'债权申报|个体工商户|营业执照|法定代表人'),
    'intellectual-property': re.compile(r'知识产权|著作权|版权|职务表演|专利|商标|商业秘密|不正当竞争|开源许可|商业标识|注册的标识'),
    'administrative-remedies': re.compile(r'行政|政府信息公开|征收|征地|拆迁|强拆|听证|政务|处罚决定|(?:执法|监管部门).{0,10}罚款'),
    'criminal-procedure': re.compile(r'犯罪|刑事|刑罚|罪名|诈骗罪|盗窃|抢夺|抢劫|寻衅滋事|缓刑|取保候审|逮捕|检察院|追诉|谅解书|被告人|'
                                     r'公安.{0,10}(?:立案|拘留|侦查)'),
    'civil-procedure': re.compile(r'诉讼时效|民事诉讼|起诉|立案|(?:劳动|商事)?仲裁|管辖|送达|上诉|再审|保全|强制执行|'
                                  r'执行异议|举证|证据期限|支付令'),
    'case-analysis': re.compile(r'类案|判例|指导性?案例|裁判要点|裁判观点|案例分析|案例检索|相似案件|类似判决|裁判规律|裁判文书'),
}


_LABOR_DISMISSAL_CUE = re.compile(
    r'(?:不能胜任|(?:绩效|工作表现|表现|考核|业绩).{0,10}(?:不合格|不达标|不符合|不佳|不好|未通过)|末位淘汰)'
)
_DISPUTE_PERSONAL_CUE = re.compile(
    r'我|本人|我们|公司通知|辞退|离职|开除|拖欠|维权|怎么办|怎么维权|如何维权|应该怎么做|'
    r'起诉|仲裁|索赔|要求赔偿|已保留|合同约定|对方|老板|朋友向我|网购|买到|被抓|欠我|赔偿金'
)
_CONCISE_RULE_BLUEPRINT = """# 一般法律规则精简解析（顾问报告结构）
请直接面向法律规则本身作专业、克制的精简解析，**不要套用冗长的“财产保全、催告函、取证清单”诉讼模板**，全篇控制在高信息密度 500–1,000 字内：
## 一、核心结论与法律依据
- 直接给出明确结论，摘录最核心的 1–2 条现行法条原文（使用 `>` 引用块并标注 `[1]`）。
## 二、法定情形、构成要件与例外
- 用简洁 Markdown 表格或要点列明适用条件、法定情形、例外边界及法律后果（每条附 `[1]` 编号）；若 `has_case_sources=true`，在此补充 1–2 句相关指导案例要点，若无则跳过案例维度。
## 三、实务要点与风险提示
- 给出 2–4 条紧扣本规则的实务注意要点与常见抗辩/例外风险；结尾用 1 句话提示如需结合具体案情或金额测算可继续补充事实。"""


def guidance(skill: str) -> str:
    resource = files('legal_agent').joinpath('skills', skill, 'SKILL.md')
    _, _, body = resource.read_text(encoding='utf-8').split('---', 2)
    return '\n\n' + body.strip()


def _extract_skill_section(skill: str, heading: str) -> tuple[str, str]:
    body = guidance(skill)
    title, marker, section = body.partition(f'\n## {heading}\n')
    if not marker:
        return '', ''
    text = section.partition('\n## ')[0].strip()
    heading_title = title.strip().splitlines()[0] if title.strip() else f'# {skill}'
    return heading_title, text


def consultation_skills(question: str, focus: str = '', issues: tuple[str, ...] = ()) -> tuple[str, ...]:
    matches = []
    for name, pattern in CONSULTATION_TOPICS.items():
        priority = (bool(pattern.search(focus)), bool(pattern.search(question)),
                    any(pattern.search(issue) for issue in issues))
        if any(priority):
            matches.append((priority, name))
    matches.sort(key=lambda match: match[0], reverse=True)
    return ('legal-consultation', *(name for _, name in matches[:3]))


def consultation_guidance(stage: Literal['plan', 'answer'], question: str, focus: str = '',
                          issues: tuple[str, ...] = ()) -> str:
    heading = '检索规划' if stage == 'plan' else '答复撰写'
    sections = []
    for skill in consultation_skills(question, focus, issues):
        heading_title, text = _extract_skill_section(skill, heading)
        if not text:
            raise ValueError(f'{skill} 缺少 {heading} 小节')
        sections.append(f'{heading_title}\n{text}')
    return '\n\n' + '\n\n'.join(sections)


def is_general_rule_consultation(
    question: str,
    *,
    replies: list | None = None,
    event_date: str | None = None,
    contracts: list | None = None,
    calculations: list | None = None,
    labor_dismissal_mode: bool = False,
) -> bool:
    """Return True for concise general-rule inquiries without concrete personal dispute/remedy facts."""
    if labor_dismissal_mode or contracts or calculations or replies or event_date:
        return False
    text = (question or '').strip()
    if not text or len(text) > 90:
        return False
    return not _DISPUTE_PERSONAL_CUE.search(text)


def advisory_blueprint(question: str, focus: str = '', issues: tuple[str, ...] = (),
                       *, labor_dismissal_mode: bool = False, concise_rule_mode: bool = False) -> str:
    """Return the most specific domain ## 顾问报告结构 section, or concise general-rule blueprint."""
    if concise_rule_mode and not labor_dismissal_mode:
        return '\n\n' + _CONCISE_RULE_BLUEPRINT
    combined = f'{focus}\n{question}'
    candidates: list[str] = []
    if labor_dismissal_mode or _LABOR_DISMISSAL_CUE.search(combined):
        candidates.append('labor-dismissal')
    for skill in consultation_skills(question, focus, issues):
        if skill != 'legal-consultation' and skill not in candidates:
            candidates.append(skill)
    candidates.append('legal-consultation')
    parts: list[str] = []
    for skill in candidates:
        title, structure = _extract_skill_section(skill, '顾问报告结构')
        if structure:
            _, checklist = _extract_skill_section(skill, '办案事实清单')
            block = [f'{title}（顾问报告结构）', structure]
            if checklist:
                block.extend(['### 办案关键事实核对项', checklist])
            parts.append('\n'.join(block))
            break
    if not parts:
        return ''
    return '\n\n' + '\n\n'.join(parts)
