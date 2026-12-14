import re
from collections.abc import Sequence

MAIN_TO_INTERP_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r'中华人民共和国民法典'), (
        '总则编', '合同编通则', '物权编', '婚姻家庭编', '继承编', '侵权责任编',
        '担保制度', '时间效力', '买卖合同纠纷', '民间借贷', '诉讼时效',
        '商品房买卖', '建设工程施工合同', '城镇房屋租赁合同', '人身损害赔偿', '精神损害赔偿',
    )),
    (re.compile(r'中华人民共和国劳动合同法|中华人民共和国劳动法'), (
        '审理劳动争议案件适用法律问题的解释', '劳动争议调解仲裁法',
    )),
    (re.compile(r'中华人民共和国公司法'), (
        '适用《中华人民共和国公司法》', '公司法》时间效力', '外商投资企业纠纷',
    )),
    (re.compile(r'中华人民共和国企业破产法'), (
        '适用《中华人民共和国企业破产法》',
    )),
    (re.compile(r'中华人民共和国消费者权益保护法'), (
        '食品药品纠纷', '网络消费纠纷', '消费民事公益诉讼',
    )),
    (re.compile(r'中华人民共和国民事诉讼法'), (
        '适用《中华人民共和国民事诉讼法》的解释',
    )),
    (re.compile(r'中华人民共和国行政诉讼法'), (
        '适用《中华人民共和国行政诉讼法》的解释',
    )),
    (re.compile(r'中华人民共和国土地管理法'), (
        '土地管理法实施条例', '农村土地承包纠纷', '征收农村集体土地',
    )),
    (re.compile(r'中华人民共和国商标法'), (
        '商标民事纠纷', '商标授权确权',
    )),
    (re.compile(r'中华人民共和国著作权法'), (
        '著作权民事纠纷', '信息网络传播权',
    )),
    (re.compile(r'中华人民共和国专利法'), (
        '侵犯专利权纠纷', '审理专利纠纷',
    )),
    (re.compile(r'中华人民共和国保险法'), (
        '适用《中华人民共和国保险法》',
    )),
    (re.compile(r'中华人民共和国道路交通安全法'), (
        '道路交通事故损害赔偿',
    )),
)

_SUBTOPIC_CUES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r'借[款钱贷]|利息|LPR|逾期'), ('民间借贷', '担保制度', '合同编通则')),
    (re.compile(r'保证|抵押|质押|留置|担保|定金'), ('担保制度', '物权编', '合同编通则')),
    (re.compile(r'时效|催款|催收|中断|中止'), ('诉讼时效', '总则编')),
    (re.compile(r'买卖|交货|验货|买受人|出卖人|商品房'), ('买卖合同', '商品房买卖', '合同编通则')),
    (re.compile(r'租[赁房]|房东|承租人|出租人'), ('城镇房屋租赁', '合同编通则')),
    (re.compile(r'建设工程|施工|发包人|承包人|挂靠'), ('建设工程', '合同编通则')),
    (re.compile(r'离婚|彩礼|夫妻|抚养|赡养|继承|遗嘱|遗产'), ('婚姻家庭编', '继承编')),
    (re.compile(r'侵权|人身损害|伤残|误工|精神损害|高空抛物|动物'), ('侵权责任编', '人身损害赔偿', '精神损害赔偿')),
    (re.compile(r'物权|所有权|占有|善意取得|相邻|小区|业主'), ('物权编', '建筑物区分所有权')),
    (re.compile(r'合同|违约|解除|格式条款|缔约过失|代位权|撤销权'), ('合同编通则', '买卖合同')),
    (re.compile(r'劳动|辞退|加班|工伤|欠薪|未签'), ('劳动争议', '劳动争议调解仲裁法')),
    (re.compile(r'股东|股权|出资|公司|清算|注销|破产'), ('公司法', '企业破产法', '外商投资')),
)


def linked_interpretation_doc_ids(
    law_titles: Sequence[str],
    corpus_by_doc: dict[str, str],
    *,
    query: str = '',
    max_extra: int = 8,
) -> list[str]:
    """Find related SPC judicial interpretations / implementing regulations for leading main statutes."""
    if not law_titles or not corpus_by_doc or max_extra <= 0:
        return []

    candidate_keywords: list[str] = []
    for title in law_titles:
        for pattern, keywords in MAIN_TO_INTERP_PATTERNS:
            if pattern.search(title):
                for kw in keywords:
                    if kw not in candidate_keywords:
                        candidate_keywords.append(kw)
    if not candidate_keywords:
        return []

    boost_keywords: set[str] = set()
    if query:
        for q_pat, cues in _SUBTOPIC_CUES:
            if q_pat.search(query):
                boost_keywords.update(cues)

    scored: list[tuple[int, str]] = []
    seen_docs: set[str] = set()
    for doc_id, doc_title in corpus_by_doc.items():
        if doc_id in seen_docs or doc_title in law_titles:
            continue
        matched = [kw for kw in candidate_keywords if kw in doc_title]
        if not matched:
            continue
        score = len(matched) * 10
        if boost_keywords and any(bk in doc_title for bk in boost_keywords):
            score += 50
        if '解释' in doc_title or '规定' in doc_title or '实施条例' in doc_title:
            score += 5
        scored.append((score, doc_id))
        seen_docs.add(doc_id)

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [doc_id for _score, doc_id in scored[:max_extra]]
