"""Deterministic + AI-assisted legal document drafting engine with strict anti-hallucination guards."""

import logging
import re
from typing import Any, Literal

from .models import ModelUnavailable

logger = logging.getLogger(__name__)

DocType = Literal['labor_arbitration', 'civil_complaint', 'lawyer_letter', 'negotiation_outline']

DOC_TEMPLATES: dict[str, dict[str, str]] = {
    'labor_arbitration': {
        'id': 'labor_arbitration',
        'title': '劳动人事争议仲裁申请书',
        'subtitle': '适用于违法解除赔偿金、未付工资、未休年假及加班费等劳动仲裁立案',
        'audience': '劳动人事争议仲裁委员会',
        'default_requests': (
            '1. 裁决被申请人向申请人支付违法解除劳动合同赔偿金（或经济补偿金）[待填写：金额] 元；\n'
            '2. 裁决被申请人支付拖欠工资/未休年休假工资差额/加班费等 [待填写：金额或无则删去] 元；\n'
            '3. 裁决被申请人依法为申请人出具解除劳动合同证明并办理档案、社保关系转移手续。'
        ),
    },
    'civil_complaint': {
        'id': 'civil_complaint',
        'title': '民事起诉状',
        'subtitle': '适用于合同违约、欠款追偿、股权转让纠纷及侵权赔偿等民事诉讼',
        'audience': '有管辖权的人民法院',
        'default_requests': (
            '1. 判令被告向原告支付本金/欠款/赔偿款人民币 [待填写：金额] 元；\n'
            '2. 判令被告支付逾期付款利息/违约金（暂计至起诉之日为 [待填写：利息金额] 元，后续顺延至实际清偿之日）；\n'
            '3. 本案诉讼费用、保全费由被告承担。'
        ),
    },
    'lawyer_letter': {
        'id': 'lawyer_letter',
        'title': '律师函 / 催告履行函',
        'subtitle': '适用于诉前正式书面催告、固定违约通知证据、中断诉讼时效',
        'audience': '致函对方当事人',
        'default_requests': (
            '请贵方/你方于收到本函之日起 [待填写：7] 个工作日内，足额履行合同义务并向委托方/致函方支付款项人民币 [待填写：金额] 元，'
            '否则将依法采取申请仲裁、提起诉讼及财产保全等法律措施。'
        ),
    },
    'negotiation_outline': {
        'id': 'negotiation_outline',
        'title': '协商谈判方案与核心话术要点',
        'subtitle': '适用于和解谈判前的底线测算、筹码梳理与分段沟通策略',
        'audience': '内部协商沟通预案',
        'default_requests': (
            '明确己方核心底线与分步让步区间，结合法定赔偿测算与证据清单争取在仲裁/诉讼前达成高比例书面和解。'
        ),
    },
}

DRAFT_DOCUMENT_PROMPT = """你是一位资深的中国执业法律顾问。请根据提供的基础事实、已核验的法律结论、确定性计算结果以及模板框架，撰写一份规范、严谨、可直接核对补全使用的中文法律文书草稿（Markdown 格式）。

严格约束（违反任何一条都将导致文书不可用）：
1. 只能依据输入的 `facts`、`verified_claims`、`sources`、`verified_calculations` 和 `draft_scaffold` 展开事实与理由。
2. 严禁编造任何未提供给你的个人隐私或案件具体标识信息：包括身份证号、统一社会信用代码、住所地、手机号、银行账号、合同编号、具体入职/落款年月日、或法院/仲裁案号；任何缺失项必须原样保留 `[待填写：...]` 占位符！
3. 严禁编造 `sources` 中不存在的裁判案号或法律条文。
4. 诉求金额和计算过程必须与 `verified_calculations` 或 `amount_yuan` 保持完全一致。
5. 仅输出最终规范的 Markdown 文书正文，不要包含代码块围栏或多余开场白。"""


def suggest_counselor_actions(
    question: str,
    mode: str,
    calculations: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Return contextual counselor quick-action descriptors for the UI/workflow."""
    text = question or ''
    actions: list[dict[str, str]] = []
    if re.search(r'劳动|辞退|解雇|离职|解除劳动合同|仲裁|加班|补偿金|赔偿金|绩效', text):
        actions.append({'type': 'draft', 'doc_type': 'labor_arbitration', 'label': '一键起草《劳动仲裁申请书》'})
        actions.append({'type': 'draft', 'doc_type': 'negotiation_outline', 'label': '生成协商谈判方案'})
        actions.append({'type': 'calc', 'tool': 'labor_compensation', 'label': '精算 2N / N+1 赔偿金'})
    elif re.search(r'借款|欠款|货款|违约|股权|租金|合同|催告|赔偿|损失|利息', text):
        actions.append({'type': 'draft', 'doc_type': 'lawyer_letter', 'label': '一键起草《催告函 / 律师函》'})
        actions.append({'type': 'draft', 'doc_type': 'civil_complaint', 'label': '一键起草《民事起诉状》'})
        actions.append({'type': 'calc', 'tool': 'overdue_interest', 'label': '测算逾期利息与 4 倍 LPR'})
        actions.append({'type': 'calc', 'tool': 'litigation_fee', 'label': '估算诉讼费'})
    else:
        actions.append({'type': 'draft', 'doc_type': 'civil_complaint', 'label': '一键起草《民事起诉状》'})
        actions.append({'type': 'draft', 'doc_type': 'lawyer_letter', 'label': '一键起草《催告函》'})
        actions.append({'type': 'calc', 'tool': 'litigation_fee', 'label': '测算财产诉讼费'})
    if calculations and not any(a['type'] == 'calc' for a in actions):
        actions.append({'type': 'calc', 'tool': 'litigation_fee', 'label': '法律计算器'})
    if mode == 'source_only' and not actions:
        actions.append({'type': 'draft', 'doc_type': 'negotiation_outline', 'label': '整理谈判要点'})
    return actions


def _format_yuan(amount_yuan: float | None) -> str:
    if amount_yuan is None:
        return '[待填写：具体金额]'
    return f'{amount_yuan:,.2f}'


def _resolved_amount(amount_yuan: float | None, calculations: list[dict[str, Any]] | None) -> float | None:
    if amount_yuan is not None:
        return amount_yuan
    for calc in calculations or []:
        results = calc.get('results') or {}
        if 'total_yuan' in results:
            return float(results['total_yuan'])
        if 'protected_interest_yuan' in results:
            return float(results['protected_interest_yuan'])
    return None


def _evidence_checklist(doc_type: DocType) -> list[str]:
    if doc_type == 'labor_arbitration':
        return [
            '劳动合同、入职登记表或工牌、工作证等证明劳动关系的材料；',
            '近 12 个月银行工资流水、个税 APP 纳税记录或工资条；',
            '解除/辞退通知书、微信/邮件/钉钉沟通记录及考勤打卡记录；',
            '仲裁委要求的其他身份及送达地址确认材料。',
        ]
    if doc_type == 'civil_complaint':
        return [
            '双方签署的合同/协议/借据原件或加盖公章的扫描件；',
            '付款凭证、银行转账回单、交货单、验收单或结算对账单；',
            '违约沟通记录、催告函及邮政/电子送达回执；',
            '原告与被告主体资格证明（身份证或国家企业信用信息公示系统打印件）。',
        ]
    if doc_type == 'lawyer_letter':
        return [
            '核心合同/欠款/交接依据文件复印件或扫描件（供备查核验）；',
            '既往催收/沟通过程的微信、邮件及签收记录；',
            '收件方准确的注册地址、法定代表人/实际经办人联系方式。',
        ]
    return [
        '按“赔偿基数 × 倍数 + 欠付工资/利息”分项核算的完整清单；',
        '关键违约或违法解除事实的时间线与截图备份；',
        '可供立即提交仲裁委或法院的立案材料备选包（形成谈判威慑力）。',
    ]


def _render_template_draft(
    *,
    doc_type: DocType,
    applicant: str,
    respondent: str,
    facts: str,
    requests: str,
    amount_yuan: float | None,
    calculations: list[dict[str, Any]] | None,
    verified_claims: list[dict[str, Any]] | None,
    sources: list[dict[str, Any]] | None,
) -> str:
    tpl = DOC_TEMPLATES[doc_type]
    resolved_amt = _resolved_amount(amount_yuan, calculations)
    amt_display = _format_yuan(resolved_amt)
    party_a = applicant.strip() or '[待填写：己方姓名/公司全称]'
    party_b = respondent.strip() or '[待填写：对方姓名/公司全称]'
    facts_text = facts.strip() or '[待填写：按时间先后客观陈述双方合同签订/入职时间、履行经过及争议核心事实]'

    if requests.strip():
        req_block = requests.strip()
    else:
        req_block = tpl['default_requests'].replace('[待填写：金额]', amt_display)

    statute_lines: list[str] = []
    seen_statutes: set[str] = set()
    for src in sources or []:
        title = str(src.get('title', '')).strip()
        locator = str(src.get('locator', '')).strip()
        if not title:
            continue
        label = f'{title}{locator}'
        if label not in seen_statutes:
            seen_statutes.add(label)
            statute_lines.append(f'- {label}')

    calc_lines = [f'- {calc["title"]}：{calc["summary"]}' for calc in (calculations or []) if calc.get('summary')]
    claim_lines = [f'- {claim["text"]}' for claim in (verified_claims or [])[:6] if claim.get('text')]

    if doc_type in {'labor_arbitration', 'civil_complaint'}:
        a_role = '申请人' if doc_type == 'labor_arbitration' else '原告'
        b_role = '被申请人' if doc_type == 'labor_arbitration' else '被告'
        doc_action = '仲裁请求' if doc_type == 'labor_arbitration' else '诉讼请求'
        header_section = (
            f'## 一、当事人信息\n\n'
            f'- **{a_role}**：{party_a}，[待填写：性别/出生年月/民族 或 法定代表人]，'
            f'[待填写：身份证号 / 统一社会信用代码]，住所地：[待填写：详细地址]，联系电话：[待填写：手机号]\n'
            f'- **{b_role}**：{party_b}，[待填写：统一社会信用代码 / 身份信息]，'
            f'法定代表人/负责人：[待填写：姓名]，住所地：[待填写：注册地址或经常居住地]，联系电话：[待填写：联系电话]'
        )
        closing = (
            f'此致\n\n'
            f'[待填写：具体管辖名称] {tpl["audience"]}\n\n'
            f'{a_role}：{party_a}（签字/盖章）\n\n'
            f'日期：[待填写： 年 月 日]'
        )
    elif doc_type == 'lawyer_letter':
        header_section = (
            f'## 一、致函对象与事由\n\n'
            f'- **致函方（委托方）**：{party_a}（联系电话：[待填写：联系电话]）\n'
            f'- **收函方**：{party_b}（地址：[待填写：工商注册地址/送达地址]）\n'
            f'- **涉案争议标的**：暂计人民币 {amt_display} 元'
        )
        closing = (
            f'特此函告！\n\n'
            f'致函方/代理律师：{party_a} / [待填写：律师事务所及执业律师]\n\n'
            f'日期：[待填写： 年 月 日]'
        )
    else:
        header_section = (
            f'## 一、协商基本盘与锚定区间\n\n'
            f'- **己方**：{party_a} ｜ **对方**：{party_b}\n'
            f'- **法定主张全额基准**：{amt_display} 元\n'
            f'- **建议谈判区间**：优先争取法定全额 **80%–100%** 一次性支付；底线方案可设定分期担保条款并保留未按期履行的违约加速条款。'
        )
        closing = '> **提示**：正式签署《和解协议》前，务必核验付款时间节点、违约责任及“一次性了结”条款的适用范围。'

    reason_parts = [facts_text]
    if claim_lines:
        reason_parts.append('**【核心法律要点归纳】**\n' + '\n'.join(claim_lines))
    if calc_lines:
        reason_parts.append('**【确定性金额测算】**\n' + '\n'.join(calc_lines))
    if statute_lines:
        reason_parts.append('**【引用法规与案例依据】**\n' + '\n'.join(statute_lines))

    evidence_section = '\n'.join(f'{idx}. {line}' for idx, line in enumerate(_evidence_checklist(doc_type), 1))
    section_two_title = '## 二、谈判目标与核心诉求' if doc_type == 'negotiation_outline' else (
        '## 二、催告要求' if doc_type == 'lawyer_letter' else f'## 二、{doc_action}'
    )
    section_three_title = '## 三、沟通策略、话术要点与法律依据' if doc_type == 'negotiation_outline' else '## 三、事实与理由'

    return '\n\n'.join([
        f'# {tpl["title"]}',
        header_section,
        f'{section_two_title}\n\n{req_block}',
        f'{section_three_title}\n\n' + '\n\n'.join(reason_parts),
        f'## 四、建议准备并核对的证据清单\n\n{evidence_section}',
        f'---\n\n{closing}',
    ])


def draft_legal_document(
    *,
    doc_type: DocType,
    applicant: str = '',
    respondent: str = '',
    facts: str = '',
    requests: str = '',
    amount_yuan: float | None = None,
    calculations: list[dict[str, Any]] | None = None,
    verified_claims: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
    corpus: dict[str, Any] | None = None,
    models: Any = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate a grounded Chinese legal document draft with deterministic fallback and anti-hallucination guard."""
    if doc_type not in DOC_TEMPLATES:
        raise ValueError(f'不支持的文书类型：{doc_type}')

    template_md = _render_template_draft(
        doc_type=doc_type,
        applicant=applicant,
        respondent=respondent,
        facts=facts,
        requests=requests,
        amount_yuan=amount_yuan,
        calculations=calculations,
        verified_claims=verified_claims,
        sources=sources,
    )

    final_md = template_md
    generated_by = 'template'
    complete_text = getattr(models, 'complete_text', None) if models is not None else None
    if use_llm and callable(complete_text):
        from .workflow import sanitize_advisory_report

        payload = {
            'doc_type': doc_type,
            'title': DOC_TEMPLATES[doc_type]['title'],
            'applicant': applicant.strip() or '[待填写：己方姓名/公司全称]',
            'respondent': respondent.strip() or '[待填写：对方姓名/公司全称]',
            'facts': facts.strip(),
            'requests': requests.strip(),
            'amount_yuan': _resolved_amount(amount_yuan, calculations),
            'verified_calculations': calculations or [],
            'verified_claims': verified_claims or [],
            'sources': sources or [],
            'draft_scaffold': template_md,
        }
        try:
            raw = complete_text('advisory', DRAFT_DOCUMENT_PROMPT, payload)
            cleaned = sanitize_advisory_report(raw, sources or [], corpus or {})
            if cleaned:
                final_md = cleaned
                generated_by = 'llm'
        except ModelUnavailable as error:
            logger.info('文书起草模型暂不可用，使用确定性模板草稿：%s', error)

    return {
        'doc_type': doc_type,
        'title': DOC_TEMPLATES[doc_type]['title'],
        'markdown': final_md,
        'generated_by': generated_by,
        'disclaimer': '本文书草稿基于当前提供的事实与已核验资料生成，标注“[待填写：…]”处须结合真实凭证核对补全；正式提交前建议由执业律师复核。',
    }
