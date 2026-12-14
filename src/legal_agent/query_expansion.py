"""Bounded local reformulations for public statute retrieval."""

import re

from .domain import Task, normalize_ref


LEGAL_TERMS = tuple((re.compile(pattern), replacement) for pattern, replacement in (
    (r'老板', '用人单位'), (r'辞退|开除', '解除劳动合同'), (r'主动离职|辞职', '劳动者解除劳动合同'),
    (r'欠薪|拖欠工资', '未及时足额支付劳动报酬'), (r'双倍工资|两倍工资', '二倍工资'),
    (r'(?:没签|不签)劳动合同', '未订立书面劳动合同'), (r'裁员', '经济性裁员'),
    (r'房东', '出租人'), (r'租客|房客', '承租人'), (r'擅自转给他人租住|转租给别人', '转租'),
    (r'二房东', '转租人'), (r'租的房子', '租赁房屋'), (r'退房租', '返还租金'),
    (r'拖欠货款|欠付货款|欠货款', '买卖合同未支付价款'), (r'迟交货|晚交货', '迟延交付'),
    (r'口头协议', '口头形式订立合同'),
    (r'网购', '网络购物'), (r'假货', '假冒商品'), (r'快递丢件|快递丢失', '寄递物品丢失'),
    (r'物业费', '物业服务费'), (r'高空抛物', '从建筑物中抛掷物品'),
    (r'催款|催债', '请求履行债务'), (r'还不起债', '不能清偿到期债务'),
    (r'老赖', '失信被执行人'), (r'监护人不管', '监护人未尽监护职责'),
    (r'找工作时', '招用劳动者时'),
    (r'(?:没|没有|不)交社保', '未依法缴纳社会保险费'), (r'工伤赔偿', '工伤保险待遇'),
    (r'工作没多久', '劳动关系持续期间'), (r'借钱不还', '借款合同到期未履行还款义务'),
    (r'借条', '借条 借款合同'), (r'欠条', '欠条 债权债务关系'),
    (r'业委会', '业主委员会'), (r'告到法院|上法院告', '提起诉讼'),
    (r'申请执行判决', '申请强制执行生效裁判'), (r'把财产转走|转移财产', '转移财产 债权人撤销权 财产保全'),
    (r'倒闭', '停业 破产清算'), (r'停工停产', '停工停产 工资支付'),
    (r'解除婚姻', '离婚'), (r'离婚后孩子归谁', '离婚 子女直接抚养'),
    (r'分家产', '财产分割'), (r'遗产怎么分', '遗产分配 法定继承'),
    (r'霸王条款', '格式条款 提示说明义务 无效'),
    (r'押金不退|不退押金|扣押金', '租赁合同 返还押金 违约'),
    (r'退彩礼|返还彩礼', '婚约财产 彩礼 返还'),
    (r'不给加班费|拖欠加班费', '延长工作时间 支付加班费 劳动报酬'),
    (r'竞业协议', '竞业限制 经济补偿 违约金'),
    (r'网络暴力|网上造谣', '名誉权 侮辱 诽谤 侵权责任'),
    (r'货不对板', '商品质量 欺诈 违约责任'),
))

QUESTION_BOUNDARY = re.compile(r'[？?；;。\n]+|[，,](?=另外|其次|同时是否|以及是否|还(?:能否|可以|需不需要))')
QUESTION_CUE = re.compile(r'吗$|么$|如何|怎么|能否|是否|可否|需不需要|应当怎样|什么|哪些|多少|多久|为何|为什么')
QUESTION_FILLER = re.compile(r'^(?:请问[，,：:]?|我想问(?:一下)?[，,：:]?|根据(?:我国)?(?:相关)?法律规定[，,]?)')

# Issue vocabulary helps retrieve statutes that express the same topic in different terms.
ISSUE_TERMS = tuple((re.compile(pattern), terms) for pattern, terms in (
    (r'公益诉讼', ('民事诉讼 社会公共利益 人民检察院 提起诉讼', '行政诉讼 行政机关 不依法履职 检察建议')),
    (r'个体工商户', ('自然人 登记经营 经营者 民事责任', '诉讼当事人 字号 营业执照 债务承担')),
    (r'产品(?:侵权|缺陷|质量|责任)|商品缺陷', ('缺陷产品 损害赔偿 生产者 销售者 证明责任',)),
    (r'承包地|农村土地|农村.{0,8}承包|承包.{0,8}民主议定', ('农村集体土地 承包经营 发包 集体经济组织',)),
    (r'供水|供热|供气|供电|用水量|水费|电费', ('供用合同 履行义务 计量 费用 通知',)),
    (r'广告.{0,8}侵权|商标.{0,8}侵权|搜索关键词', ('商业标识 经营者 混淆 不正当竞争',)),
    (r'名誉|肖像|隐私|逝者|死者.{0,8}火化', ('人格权益 人格权 侵权责任 近亲属',)),
    (r'诉讼时效|超过.{0,5}起诉期限', ('请求权 行使权利 时效期间 起算 中止 中断',)),
    (r'仲裁时效|劳动争议', ('劳动争议 仲裁申请 受理范围 管辖',)),
    (r'执行异议|执行标的|执行和解', ('强制执行 当事人 案外人 执行程序',)),
    (r'环境污染|生态破坏|环境侵权', ('污染环境 破坏生态 环境损害 侵权责任',)),
    (r'公司注销|公司清算|股东出资', ('公司债务 债权人 出资义务 清算责任',)),
    (r'试用期.{0,8}(?:解除|辞退|开除)|不胜任工作|违法解除', ('试用期 不符合录用条件 解除劳动合同 经济补偿 赔偿金',)),
    (r'加班费|延长工作时间|带薪年休假', ('工作时间 延长工作时间 工资报酬 加班费 年休假',)),
    (r'竞业限制|竞业协议|商业秘密', ('竞业限制 经济补偿 违约金 保密义务',)),
    (r'工伤(?:认定|赔偿|待遇)?|上下班途中', ('工伤认定 劳动能力鉴定 工伤保险待遇 一次性伤残补助金',)),
    (r'彩礼|婚约财产|夫妻共同(?:财产|债务)|离婚.{0,8}(?:财产|抚养)', ('婚姻家庭 夫妻共同财产 共同债务 子女抚养 返还彩礼',)),
    (r'定金(?:罚则)?|双倍返还|格式条款|霸王条款', ('合同订立 格式条款 提示说明 定金 双倍返还 违约责任',)),
    (r'交通事故|车祸|医疗损害|医疗事故', ('机动车交通事故责任 损害赔偿 过错责任 医疗损害责任',)),
    (r'正当防卫|紧急避险|寻衅滋事|取保候审', ('刑事责任 正当防卫 紧急避险 强制措施 刑事诉讼',)),
    (r'行政处罚|行政复议|行政诉讼|政府信息公开', ('行政行为 行政复议 行政诉讼 申请期限 救济途径',)),
))


def statute_queries(task: Task, original: str, *, include_topics: bool = True) -> list[str]:
    if 'statute' not in task.kinds or task.exact_ref or task.rule_only:
        return []

    original = original[:300].strip()
    base = task.semantic[:300].strip()
    formal = base
    for pattern, replacement in LEGAL_TERMS:
        formal = pattern.sub(replacement, formal)
    formal = QUESTION_FILLER.sub('', formal).strip()

    variants = [formal, original]
    if normalize_ref(original) == normalize_ref(base):
        clauses = [clause.strip(' ，,') for clause in QUESTION_BOUNDARY.split(original)]
        questions = [clause for clause in clauses if len(clause) >= 7 and QUESTION_CUE.search(clause)]
        if len(questions) >= 2:
            variants.extend(questions[:2])
        elif questions and len(questions[0]) >= 14 and len(original) - len(questions[0]) >= 8:
            variants.append(questions[0])
        elif '，' in original and len(original) >= 36:
            focus = original.rsplit('，', 1)[-1].strip()
            if len(focus) >= 16 and QUESTION_CUE.search(focus):
                variants.append(focus)
    if include_topics:
        for pattern, terms in ISSUE_TERMS:
            if pattern.search(base):
                variants.extend(f'{base[:210]} {words}' for words in terms)
                break

    seen = {normalize_ref(task.semantic)}
    result = []
    for text in variants:
        key = normalize_ref(text)
        if key and key not in seen:
            result.append(text)
            seen.add(key)
    return result[:3]
