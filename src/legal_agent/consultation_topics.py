import re
from datetime import date
from decimal import Decimal

from .bankruptcy import JOINT_GUARANTEE, NEGATIVE_GUARANTEE
from .domain import Claim, Task


CIVIL = '中华人民共和国民法典'
LABOR = '中华人民共和国劳动合同法'
ARBITRATION = '中华人民共和国劳动争议调解仲裁法'
LABOR_RULES = '最高人民法院关于审理劳动争议案件适用法律问题的解释（二）'
CONSUMER = '中华人民共和国消费者权益保护法'
COMPANY = '中华人民共和国公司法'
BANKRUPTCY = '中华人民共和国企业破产法'
LIMITATION_RULES = '最高人民法院关于审理民事案件适用诉讼时效制度若干问题的规定'
ELECTRONIC_DEMAND_REFS = ((CIVIL, '第一百九十五条'), (LIMITATION_RULES, '第八条'))
DEMAND_MEDIUM = re.compile(r'微信|短信|电子邮件|电邮|邮件')


def limitation_plan(question: str) -> list[Task]:
    if not re.search(r'诉讼时效|起诉.{0,12}(?:时效|期限)', question):
        return []
    if re.search(r'劳动仲裁|行政诉讼|行政复议|除斥期间|刑事|海商|涉外|仲裁时效|合同撤销|担保期间|保证期间'
                 r'|专利|商标|著作权|国际货物买卖|技术进出口|环境损害'
                 r'|是否(?:已经|已)?(?:过了|超过)|是不是(?:已经|已)?过了|现在还能.{0,4}(?:告|起诉)|具体.{0,5}(?:哪天|到期)'
                 r'|届满后|已经超过|未约定.{0,8}(?:期|日期)|没.{0,5}约定.{0,8}(?:期|日期)|分期履行|分期付款', question):
        return []
    duration = re.search(r'几年|多少年|多长|多久|起算|从何时|从哪天|怎么计算|怎么算', question)
    request = re.search(r'催款|催收|催要|催讨|履行请求|主张.{0,6}还款', question)
    if not duration and not request:
        return []
    tasks = []
    if duration:
        query = '中华人民共和国民法典 第一百八十八条 普通民事债权 诉讼时效 三年 知道或者应当知道 权利受损 义务人'
        tasks.append(Task(issue_id='I1', issue='普通民事债权的诉讼时效期间与起算',
                          semantic=query, keywords=query, kinds=['statute'], required_kinds=['statute'],
                          law_refs=[(CIVIL, '第一百八十八条')], rule_only=True))
    if request:
        query = '民法典 第一百九十五条 向义务人请求履行 催款 时效中断 重新计算'
        refs = [(CIVIL, '第一百九十五条')]
        issue = '时效期间内向义务人催款的中断条件，以及从中断时起重新计算'
        if re.search(r'微信|短信|聊天|电邮|邮件|数据电文|信件', question):
            query += ' 诉讼时效规定 第八条 数据电文 到达或者应当到达'
            refs = list(ELECTRONIC_DEMAND_REFS)
            medium = DEMAND_MEDIUM.search(question)
            channel = medium[0] if medium else '消息或信件'
            issue = f'时效期间内通过{channel}明确催款、到达或应当到达义务人，以及从中断时起重新计算'
        tasks.append(Task(issue_id=f'I{len(tasks) + 1}', issue=issue,
                          semantic=query, keywords=query, kinds=['statute'], required_kinds=['statute'],
                          law_refs=refs, rule_only=True))
    return tasks


def missing_rule_conditions(refs: set[tuple[str, str]], question: str, text: str) -> list[str]:
    if not set(ELECTRONIC_DEMAND_REFS) <= refs:
        return []
    conditions = {
        '催款发生在诉讼时效期间内': r'时效(?:期间|期限|期)?内|时效(?:期间)?(?:届满前|尚未届满|未届满)',
        '消息明确请求付款或履行债务': r'明确.{0,16}(?:要求|请求|付款|支付|偿还|履行|催款|催收)|(?:提出|发出).{0,10}(?:付款|履行)请求',
        '消息到达或应当到达义务人': r'(?:应当|应该|应|理应)(?:已)?(?:到达|送达|收到)',
        '时效中断并从中断时起重新计算': r'(?:从|自).{0,8}中断.{0,6}起.{0,14}(?:重算|重新|再计算)',
    }
    missing = [description for description, pattern in conditions.items() if not re.search(pattern, text)]
    medium = DEMAND_MEDIUM.search(question)
    if medium and medium[0] not in text:
        missing.append(f'直接说明{medium[0]}催款如何适用该规则')
    return missing


def guided_plan(question: str, has_contract: bool) -> list[Task]:
    """Select independently searchable issues for common fact patterns."""
    if re.search(r'只看|仅看|只按合同|只回答合同|不分析(?:法律|效力)', question):
        return []
    def issue(number, label, keywords, *refs, mixed=False):
        kinds = ['statute', 'contract'] if mixed and has_contract else ['statute']
        return Task(issue_id=f'I{number}', issue=label, semantic=keywords, keywords=keywords,
                    kinds=kinds, required_kinds=kinds, law_refs=list(refs))

    broad = re.search(r'维权|怎么办|怎么处理|怎么追|如何|有哪些|能否|能不能|可以|怎么申报|我要', question)
    if re.search(r'破产', question) and re.search(r'申报.{0,8}(?:期限|多久)|债权.{0,8}申报.{0,6}(?:期限|多久)', question):
        return [issue(1, '申报债权的起算、法定区间、提交对象', '企业破产法 债权申报 受理公告 三十日 三个月 管理人',
                      (BANKRUPTCY, '第四十五条'), (BANKRUPTCY, '第四十八条'), (BANKRUPTCY, '第十四条'))]
    if '破产' in question and '普通债权' in question and re.search(r'顺位|顺序|比例', question):
        return [issue(1, '普通破产债权的清偿顺位和同顺位分配', '企业破产法 普通破产债权 分配顺序 按比例',
                      (BANKRUPTCY, '第一百一十三条'))]
    if not has_contract and '破产' in question and '受理' in question and re.search(r'供货|货款|供应商', question) and broad:
        return [issue(1, '申报期限、起算和提交对象', '破产 债权申报 受理公告 管理人 申报期限',
                      (BANKRUPTCY, '第四十五条'), (BANKRUPTCY, '第四十八条'), (BANKRUPTCY, '第十四条')),
                issue(2, '申报金额、证据和停止计息时点', '书面申报 债权数额 担保 举证 受理 停止计息',
                      (BANKRUPTCY, '第四十九条'), (BANKRUPTCY, '第四十六条')),
                issue(3, '普通货款债权的分配顺位', '普通破产债权 清偿顺序 按比例',
                      (BANKRUPTCY, '第一百一十三条'))]
    if '劳动合同' in question and re.search(r'未签|没签|未订立|没有签', question) and re.search(r'二倍|两倍|双倍', question):
        return [issue(1, '未签书面劳动合同的二倍工资起止条件', '未订立书面劳动合同 用工 超过一个月 不满一年 二倍工资',
                      (LABOR, '第八十二条'), (LABOR, '第十条')),
                issue(2, '二倍工资的司法解释例外和计算条件', '劳动争议司法解释 二倍工资 不可抗力 故意 重大过失',
                      (LABOR_RULES, '第七条'), (LABOR_RULES, '第八条'))]
    if re.search(r'拖欠(?:.{0,8})?工资|欠薪|欠(?:我.{0,8})?工资|不发工资', question) and (broad or '仲裁' in question):
        return [issue(1, '追索工资的依据及劳动关系或工资证据', '欠薪 及时足额 支付劳动报酬 工资记录',
                      (LABOR, '第三十条'), mixed=has_contract),
                issue(2, '申请劳动仲裁的途径、材料和时效', '劳动报酬争议 申请劳动仲裁 终止 一年 申请书 证据',
                      (ARBITRATION, '第五条'), (ARBITRATION, '第二十七条'), (ARBITRATION, '第二十八条'))]
    if re.search(r'出租人|房东|租赁', question) and re.search(r'漏水|不修|维修|维修费', question) and broad:
        return [issue(1, '租赁物的维修责任、约定及例外', '租赁物 维修义务 出租人 承租人 另有约定 过错',
                      (CIVIL, '第七百一十二条'), (CIVIL, '第七百一十三条'), mixed=has_contract),
                issue(2, '通知后自行维修、费用和受影响的租金或租期', '合理期限维修 自行维修 费用 减少租金 延长租期',
                      (CIVIL, '第七百一十三条'))]
    if re.search(r'网购|网上买|线上买', question) and re.search(r'退货|退钱|退款', question):
        tasks = [issue(1, '网购无理由退货的起算、条件和例外', '消费者 网购 七日无理由退货 收到商品 完好 例外',
                       (CONSUMER, '第二十五条'))]
        if re.search(r'运费|退款|店家.{0,6}不退|卖家.{0,6}不退|维权|怎么办', question):
            tasks.append(issue(2, '退回运费、退款时点及争议处理途径', '退货运费 七日返还 消费争议 协商 申诉',
                               (CONSUMER, '第二十五条'), (CONSUMER, '第三十九条')))
        return tasks
    if '注销' in question and re.search(r'股东|董事|清算|欠款|货款|保证人', question) and broad:
        tasks = [issue(1, '区分简易注销虚假承诺与怠于清算的责任', '公司注销 简易注销 承诺不实 股东连带责任 董事 清算义务 损失',
                       (COMPANY, '第二百四十条'), (COMPANY, '第二百三十二条'))]
        if has_contract:
            tasks.append(issue(2, '核对保证人、保证范围和保证期间', '注销后 债权人 请求 保证人 连带责任保证 保证期间',
                               (CIVIL, '第六百八十八条'), (CIVIL, '第六百九十三条'), mixed=True))
        return tasks
    if re.search(r'商场|超市|酒店|餐厅', question) and re.search(r'滑倒|摔倒|摔伤', question) and broad:
        return [issue(1, '经营场所的安全保障义务与责任条件', '商场安全保障义务 湿滑 摔伤 经营者 损害 过错',
                      (CIVIL, '第一千一百九十八条'), (CIVIL, '第一千一百七十三条')),
                issue(2, '人身损害赔偿项目及证据', '人身损害赔偿 医疗费 护理费 误工 证据',
                      (CIVIL, '第一千一百七十九条'))]
    return []


def late_payment_inputs(question: str) -> tuple[Decimal, int, str] | None:
    if not re.search(r'按(?:照)?合同|依(?:照|据)合同|根据合同', question):
        return None
    if not all(word in question for word in ('逾期', '违约金')) or not re.search(r'未付|欠款', question):
        return None
    if re.search(r'破产|调减|司法调整|解除|加付|同时主张|能否主张|可否主张|是否合法|是否有效', question):
        return None
    amounts = re.findall(r'(\d[\d,]*(?:\.\d+)?)\s*(万)?\s*元', question)
    if len(amounts) != 1:
        return None
    amount, unit = amounts[0]
    base = Decimal(amount.replace(',', '')) * (10000 if unit else 1)
    dates = re.findall(r'(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日', question)
    if not dates:
        return (base, 1, '逾期一日') if re.search(r'逾期(?:一|1)[天日]', question) else None
    if len(dates) != 2 or not re.search(r'首尾均计|含首尾|首尾都计', question):
        return None
    try:
        start, end = [date(*map(int, parts)) for parts in dates]
    except ValueError:
        return None
    return (base, (end - start).days + 1, '起算日与截止日均计入') if end >= start else None


def late_payment_calculation(question: str, evidence: dict[str, list[dict]]) -> dict:
    inputs = late_payment_inputs(question)
    if not inputs:
        return {}
    base, days, day_count = inputs
    rates = {}
    for rows in evidence.values():
        for row in rows:
            if row['kind'] == 'contract':
                rate = re.search(r'(?:每日|每天|每逾期一日)[^。；\n]{0,55}?(\d+(?:\.\d+)?)\s*%', row['anchor']['text'])
                if rate:
                    rates.setdefault(Decimal(rate[1]), set()).add(row['id'])
    if len(rates) != 1:
        return {}
    rate, ids = next(iter(rates.items()))
    daily = base * rate / 100
    return {'evidence_ids': sorted(ids), 'assumption': '按用户给出的全程未付金额与合同日违约金进行算术计算',
            'base_yuan': str(base), 'daily_rate_percent': str(rate), 'days': days,
            'daily_yuan': format(daily.normalize(), 'f'), 'total_yuan': format((daily * days).normalize(), 'f'),
            'day_count': day_count}


def grounded_guidance(question: str, tasks: dict[str, Task], evidence: dict[str, list[dict]], judgment: dict) -> list[Claim]:
    """Compose scoped guidance where the approved clauses directly support each step."""
    conditions = {row['issue_id']: row.get('assumptions', []) for row in judgment['issues']}
    claims = []
    for key, task in tasks.items():
        by_ref = {}
        for row in evidence.get(key, []):
            if row['kind'] == 'statute':
                by_ref.setdefault((row['title'], row['anchor']['locator']), row)
        refs = task.law_refs
        if not refs or not set(refs) <= by_ref.keys():
            continue
        laws = [by_ref[ref] for ref in refs]
        law, article = refs[0]
        original = laws[0]['anchor']['text']
        text = ''
        contract = None
        clause_text = ''
        if (law, article) == (BANKRUPTCY, '第四十五条') and all(s in original for s in ('公告', '三十日', '三个月')):
            text = '法院确定本案申报期限，自发布受理破产申请公告之日起算，最短三十日、最长三个月。在本案公告载明的期间内向管理人申报。'
        elif (law, article) == (BANKRUPTCY, '第四十九条') and '提交有关证据' in original:
            text = '申报时应书面说明债权数额及有无财产担保，并提交有关证据。可用订单、签收或对账记录和付款流水核对未付本金。附利息的债权自法院受理破产申请时起停止计息。'
        elif (law, article) == (BANKRUPTCY, '第一百一十三条') and '按照比例分配' in original:
            text = '破产费用和共益债务优先。其后依次为法定职工债权、其他法定社保费用和欠税、普通破产债权。同顺位财产不足时按比例分配。'
        elif (law, article) == (CIVIL, '第七百一十二条') and '另有约定' in original:
            clause_text = r'[^。；\n]{0,70}(?:出租人|房东)[^。；\n]{0,12}(?:负责|承担|履行)[^。；\n]{0,16}维修[^。；\n]{0,30}'
            text = '出租人原则上负责维修，合同另有约定或因承租人过错导致需要维修的，应按相应条件判断。先核实漏水原因并保留通知记录。'
        elif (law, article) == (CIVIL, '第七百一十三条') and '合理期限' in original and '自行维修' in original:
            text = '应先通知出租人在合理期限内维修。出租人未履行其维修义务时，承租人可自行维修，维修费用由出租人负担。'
            text += '维修影响使用的，可以主张相应减少租金或者延长租期。可留存维修前后照片、通知和合理费用凭证。'
        elif (law, article) == (LABOR, '第三十条') and '及时足额' in original:
            clause_text = r'[^。；\n]{0,70}(?:工资|报酬)[^。；\n]{0,80}(?:支付|发放)[^。；\n]{0,35}'
            text = '用人单位应按约定及时足额支付劳动报酬。可追索有证据证明的欠付工资，先按工资明细、考勤和转账记录核对期间与金额。'
        elif (law, article) == (LABOR, '第八十二条') and '超过一个月不满一年' in original:
            text = '建立劳动关系时应签书面劳动合同，最迟应在用工之日起一个月内补签。自用工起超过一个月、不满一年仍未订立的，用人单位应按月支付二倍工资。可先核实实际用工日期、签订记录和各月工资。'
        elif (law, article) == (LABOR_RULES, '第七条') and '重大过失' in original:
            text = '用人单位能举证证明未签约是因不可抗力、劳动者故意或重大过失，或属于其他法定例外的，二倍工资请求可能不获支持。已有劳动合同依法自动续延的情形，不按未订立书面劳动合同处理。'
        elif (law, article) == (ARBITRATION, '第五条') and '申请仲裁' in original:
            text = '可以向劳动争议仲裁委员会申请仲裁，列明欠薪期间、请求金额和证据。'
            text += '劳动关系终止后追索拖欠的劳动报酬，应自劳动关系终止之日起一年内申请；如存在有效主张权利等情况，还要核对时效是否中断。'
        elif (law, article) == (CONSUMER, '第二十五条') and '七日' in original and '定作' in original:
            if (CONSUMER, '第三十九条') in refs:
                text = '依法无理由退货时，经营者应自收到退回商品之日起七日内返还价款。退货运费一般由消费者承担，有约定的按约定。发生争议可先协商，也可依法投诉或申请调解。'
            elif re.search(r'定作|定制|按尺寸', question):
                text = '消费者定作的商品是七日无理由退货的例外。按你描述的定制且质量合格情形，仅因不喜欢不适用该项无理由退货规则。'
            else:
                text = '网购商品一般可自收到商品之日起七日内无理由退货，退货商品应当完好。定作、鲜活易腐等商品，以及按规定经购买时确认不宜退货的商品属于例外。'
        elif (law, article) == (COMPANY, '第二百四十条') and '承诺不实' in original:
            text = '公司简易注销时，如果股东关于无债务或债务已清偿的承诺不实，可以主张相关股东对注销前债务承担连带责任。'
            text += '如果作为清算义务人的董事未及时履行义务并因此造成损失，可另行核对其赔偿责任。可先查注销档案、承诺书和债权凭证。'
        elif (law, article) == (CIVIL, '第六百八十八条') and '保证范围内' in original:
            clause_text = JOINT_GUARANTEE
            text = '保证有效成立且仍在保证期间时，可直接要求保证人在约定范围内承担连带保证责任。应核对保证签署、付款期限、保证期间及是否已在期间内向保证人提出请求。'
        elif (law, article) == (CIVIL, '第一千一百九十八条') and '安全保障义务' in original:
            text = '商场等经营场所经营者未尽安全保障义务并因此造成损害的，应承担侵权责任。若受害人对损害发生或扩大也有过错，经营者的责任可以减轻。可保留积水、警示标志、事发经过及伤情证据，并及时要求保留监控。'
        elif (law, article) == (CIVIL, '第一千一百七十九条') and '误工' in original:
            text = '可主张有证据的合理医疗费、护理费、交通费等支出，以及因误工减少的收入。保留病历、发票、护理和误工收入证明；赔偿额还要结合实际损失和责任比例。'
        if not text:
            continue
        if 'contract' in task.required_kinds:
            matches = [(row, re.search(clause_text, row['anchor']['text'])) for row in evidence.get(key, [])
                       if row['kind'] == 'contract' and clause_text]
            excerpts = {match[0]: row for row, match in matches
                        if match and (clause_text != JOINT_GUARANTEE or not NEGATIVE_GUARANTEE.search(match[0]))}
            if len(excerpts) != 1:
                continue
            excerpt, contract = next(iter(excerpts.items()))
            text = f'合同{contract["anchor"]["locator"]}约定“{excerpt.strip()}”。' + text
        kind = 'application' if contract else 'rule'
        sources = [*([contract] if contract else []), *laws]
        claims.append(Claim(id=f'C{key[1:]}', issue_id=key, kind=kind, text=text,
                            evidence_ids=[row['id'] for row in sources],
                            assumptions=(conditions.get(key) or ['以所述事实及相关合同有效为前提']) if contract else []))
    return claims
