import re

from .domain import Claim, Task


LABOR = '中华人民共和国劳动合同法'
ARBITRATION = '中华人民共和国劳动争议调解仲裁法'
BURDEN_OF_PROOF = '最高人民法院关于审理劳动争议案件适用法律问题的解释（一）'
CASE_ID = 'I6'
CASE_DOCUMENT = 'guiding-case-18'
CASE_URL = 'https://www.court.gov.cn/shenpan/xiangqing/6002.html'

SECTIONS = (
    ('解除是否合法', ['I1']),
    ('可主张的权益与计算', ['I2']),
    ('类案参考', [CASE_ID]),
    ('举证与证据清单', ['I3']),
    ('现在怎么做', ['I4', 'I5']),
)

RULES = {
    'I1': ('解除理由、不能胜任的认定和解除程序',
           [(LABOR, '第四十条')]),
    'I2': ('继续履行、违法解除赔偿金、合法解除经济补偿以及欠薪',
           [(LABOR, article) for article in ('第四十七条', '第四十八条', '第八十七条')]),
    'I3': ('单位的举证责任和劳动者应准备的证据',
           [(BURDEN_OF_PROOF, '第四十四条')]),
    'I4': ('申请劳动仲裁的入口、管辖、时效、材料和费用',
           [(ARBITRATION, article) for article in ('第五条', '第二十一条', '第二十七条')]),
    'I5': ('劳动者不服仲裁裁决的起诉期限',
           [(ARBITRATION, article) for article in ('第四十八条', '第五十条')]),
}

SUPPLEMENTS = {
    'I1': (
        ((LABOR, '第四条'), '若公司以其规章制度作依据，还应核对制度的制定和公示或告知。', r'规章制度|考核标准'),
        ((LABOR, '第四十二条'), '同时核对是否属于《劳动合同法》第四十二条的保护情形。', r'孕期|产期|哺乳|疾病|工伤|医疗期'),
        ((LABOR, '第四十三条'), '已建立工会的单位还应核对是否事先将解除理由通知工会。', r'工会'),
        ((LABOR, '第三十九条'), '如果通知载明的是试用期不符合录用条件、严重违纪等其他理由，应按通知载明的理由另行判断。', r'违纪|违反.*规章'),
    ),
    'I2': (
        ((LABOR, '第四十六条'), '若公司依法按第四十条解除，可核对并主张相应经济补偿。', r'经济补偿|合法解除.*补偿'),
        ((LABOR, '第三十条'), '有未结工资的，可用工资与支付记录核对差额，一并主张。', r'欠薪|欠.*工资|未发.*工资|拖欠.*工资|未结.*工资'),
    ),
    'I3': (
        ((ARBITRATION, '第六条'), '考核底稿、培训或调岗记录由公司掌握的，可以在仲裁中要求其提供；公司不提供可能承担不利后果。', r'举证|证据'),
    ),
    'I4': (
        ((ARBITRATION, '第二十八条'), '准备仲裁申请书，列明请求、事实理由、证据和来源。', r'仲裁.*材料|材料.*仲裁|申请书'),
        ((ARBITRATION, '第五十三条'), '劳动仲裁不收费。', r'仲裁.*费用|仲裁.*收费|仲裁.*免费'),
    ),
}

TEXT = {
    'I1': (
        '先确认公司是在提出协商离职，还是已经作出单方解除决定。若公司已以不能胜任工作为由单方解除，'
        '却拿不出可靠的考核证据，或没有先培训或调整岗位就解除，这一解除很可能被认定为违法。\n\n'
        '按《劳动合同法》第四十条第二项，公司应能说明岗位要求及考核依据，证明员工起初不能胜任、经过培训或调岗后仍不能胜任，'
        '并提前三十日书面通知本人或额外支付一个月工资。'
    ),
    'I2': (
        '若认定违法解除，可以根据意愿和履行条件请求继续履行劳动合同。若不要求继续履行，或合同已无法继续履行，可以请求违法解除赔偿金。\n\n'
        '赔偿金按经济补偿标准的二倍计算。经济补偿通常以解除前十二个月平均工资为基数，'
        '本单位工作每满一年计一个月，剩余满六个月按一年计，不满六个月按半个月计。'
        '月工资超过当地上年度职工月平均工资三倍的，按三倍作为基数，补偿年限最高十二年。请用实际入职日、解除日和工资记录核算。'
    ),
    'I3': (
        '因公司作出解除决定发生争议时，公司对该决定的依据负举证责任。\n\n'
        '把已有的劳动合同、工资流水和日常沟通按日期整理。优先保存解除通知、送达记录或公司要求停止上班的聊天记录，'
        '再补充岗位职责、工作成果，以及你收到过的考核反馈、培训或调岗通知。保留原始文件及形成时间。'
    ),
    'I4': (
        '第一步，书面请公司确认是否单方解除、解除日期和具体理由，并保留送达记录。\n\n'
        '第二步，可向劳动合同履行地或用人单位所在地的劳动争议仲裁委员会申请仲裁；双方分别申请时，由合同履行地管辖。'
        '仲裁一般从知道或应当知道权利被侵害之日起一年内申请，存在时效中断等事实时另行核对。'
    ),
    'I5': '第三步，收到裁决书后先确认裁决类型。劳动者对法定终局裁决不服，或对非终局裁决不服，一般可自收到裁决书之日起十五日内向法院起诉。',
}


def applies(question: str) -> bool:
    performance = re.search(r'不能胜任|不胜任|末位淘汰|低绩效|工作表现|考核标准|没过考核|未通过考核'
                            r'|绩效.{0,12}(?:不合格|不达标|不符合|不佳|不好|未达|考核|差)'
                            r'|考核.{0,6}(?:不合格|不达标|没过|末位)|KPI.{0,8}(?:没过|[不没未]达标|没达成)', question, re.I)
    employer = re.search(r'公司|单位|企业|雇主|老板|厂里|工厂|人事|HR', question, re.I)
    dismissal = re.search(r'(?:通知|要求|让|劝).{0,12}(?:离职|辞职|辞退|走人)|辞退|解雇|开除|解除.{0,4}劳动合同|被裁', question)
    advice = re.search(r'合法|维权|权益|赔偿|补偿|合法吗|合理吗|怎么办|怎么做|如何处理|怎么处理|能否解除', question)
    other = re.search(r'试用期|退休|劳务派遣|合同.{0,8}到期|不续签|在国外|境外'
                      r'|(?:按|依据|适用).{0,16}(?:香港|台湾|澳门|美国|日本|英国|法国|德国|澳大利亚).{0,8}法', question)
    return bool(performance and employer and dismissal and advice and not other)


def plan() -> list[Task]:
    tasks = [Task(issue_id=key, issue=title, semantic=title, keywords=title, kinds=['statute'],
                  required_kinds=['statute'], law_refs=[*refs, *(ref for ref, _, _ in SUPPLEMENTS.get(key, ()))])
             for key, (title, refs) in RULES.items()]
    title = '不能胜任工作与绩效排名的指导案例'
    return [*tasks, Task(issue_id=CASE_ID, issue=title, semantic=title,
                         keywords='指导案例18号 末位考核 不能胜任工作 单方解除', kinds=['case'],
                         required_kinds=['case'])]


def grounded_claims(evidence: dict[str, list[dict]]) -> list[Claim]:
    claims = []
    for key, (_, refs) in RULES.items():
        sources = {(row['title'], row['anchor']['locator']): row['id'] for row in evidence.get(key, [])
                   if row['kind'] == 'statute'}
        if set(refs) <= sources.keys():
            notes = [(ref, text) for ref, text, _ in SUPPLEMENTS.get(key, ()) if ref in sources]
            claims.append(Claim(id=f'C{key[1:]}', issue_id=key, kind='rule',
                                text=TEXT[key] + (('\n\n' + ''.join(text for _, text in notes)) if notes else ''),
                                evidence_ids=[*(sources[ref] for ref in refs), *(sources[ref] for ref, _ in notes)]))
    rows = evidence.get(CASE_ID, [])
    if len(rows) == 1 and rows[0]['kind'] == 'case' and rows[0]['official_url'] == CASE_URL:
        claims.append(Claim(id='C6', issue_id=CASE_ID, kind='case', evidence_ids=[rows[0]['id']],
                            text='最高人民法院指导案例18号中，公司以绩效末等并曾转岗为由解除。法院认为，末等排名不足以证明不能胜任，'
                                 '且该案的岗位变动并非因不能胜任安排。对照你的情况，可重点核对考核能否证明不能胜任，'
                                 '以及培训或调岗是否针对这一问题。'))
    return claims


def missing_requested_rules(question: str, evidence: dict[str, list[dict]]) -> list[str]:
    gaps = []
    for key, notes in SUPPLEMENTS.items():
        sources = {(row['title'], row['anchor']['locator']) for row in evidence.get(key, [])}
        gaps.extend(f'尚未核实本争点涉及的《{title}》{article}。' for (title, article), _, trigger in notes
                    if (title, article) not in sources and re.search(trigger, question))
    return gaps
