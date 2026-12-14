import re
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal

from .domain import Fact

_TWO_DP = Decimal('0.01')
_ONE_DP = Decimal('0.1')


def _dec(value: float | int | str | Decimal) -> Decimal:
    return Decimal(str(value))


def _round2(value: Decimal) -> float:
    return float(value.quantize(_TWO_DP, rounding=ROUND_HALF_UP))


def _add_years(base: date, years: int) -> date:
    try:
        return base.replace(year=base.year + years)
    except ValueError:
        return base.replace(year=base.year + years, day=28)


def _elapsed_months(start: date, end: date) -> tuple[int, int]:
    """Return (whole_months, extra_days) between start and end (end >= start)."""
    whole = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        whole -= 1
    anchor_year = start.year + (start.month - 1 + whole) // 12
    anchor_month = (start.month - 1 + whole) % 12 + 1
    try:
        anchor = date(anchor_year, anchor_month, start.day)
    except ValueError:
        # Handle month-end clamping (e.g., Jan 31 + 1 month -> Feb 28/29)
        next_m = anchor_month % 12 + 1
        next_y = anchor_year + (1 if next_m == 1 else 0)
        anchor = date(next_y, next_m, 1) - timedelta(days=1)
    return whole, max(0, (end - anchor).days)


def _statutory_n_months(whole_months: int, extra_days: int = 0) -> Decimal:
    if whole_months <= 0 and extra_days <= 0:
        return Decimal('0')
    years = whole_months // 12
    rem_months = whole_months % 12
    if rem_months == 0 and extra_days == 0:
        return Decimal(years)
    if rem_months < 6:
        return Decimal(years) + Decimal('0.5')
    return Decimal(years + 1)


def calculate_labor_compensation(
    *,
    monthly_salary: float,
    years: float = 0,
    months: float = 0,
    start_date: str | None = None,
    end_date: str | None = None,
    mode: Literal['illegal_2n', 'severance_n', 'n_plus_1'] = 'illegal_2n',
    local_avg_salary: float | None = None,
) -> dict:
    """Compute statutory labor severance / illegal-dismissal compensation per Labor Contract Law Art. 47 & 87."""
    if monthly_salary <= 0:
        raise ValueError('月工资必须大于 0')
    if years < 0 or months < 0:
        raise ValueError('工作年限与月数不能为负数')
    if local_avg_salary is not None and local_avg_salary <= 0:
        raise ValueError('当地上年度职工月平均工资必须大于 0')

    extra_days = 0
    if start_date and end_date:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        if end < start:
            raise ValueError('离职/解除日期不能早于入职日期')
        whole_months, extra_days = _elapsed_months(start, end)
    else:
        total = _dec(years) * 12 + _dec(months)
        whole_months = int(total)
        if total > whole_months:
            extra_days = 1

    raw_n = _statutory_n_months(whole_months, extra_days)
    salary_dec = _dec(monthly_salary)
    capped = False
    base_salary = salary_dec
    effective_n = raw_n
    if local_avg_salary is not None:
        triple = _dec(local_avg_salary) * 3
        if salary_dec > triple:
            capped = True
            base_salary = triple
            effective_n = min(raw_n, Decimal('12'))

    severance = base_salary * effective_n
    if mode == 'illegal_2n':
        total_amount = severance * 2
        notice_pay = Decimal('0')
        title = '违法解除劳动合同赔偿金（2N）'
    elif mode == 'n_plus_1':
        notice_pay = salary_dec
        total_amount = severance + notice_pay
        title = '无过失性辞退经济补偿 + 代通知金（N+1）'
    else:
        notice_pay = Decimal('0')
        total_amount = severance
        title = '合法解除经济补偿金（N）'

    total_months_disp = whole_months + (1 if extra_days > 0 else 0)
    span_desc = f'{whole_months}个月' + (f'零{extra_days}天' if extra_days else '')
    summary = (
        f'{title}：折算工作年限 {float(raw_n):g} 个月'
        + (f'（封顶后 {float(effective_n):g} 个月，基数封顶为 {_round2(base_salary):,.2f} 元/月）'
           if capped else f'（实际工龄约 {span_desc}，按计薪基数 {_round2(base_salary):,.2f} 元/月）')
        + f'，经济补偿 N = {_round2(severance):,.2f} 元'
        + (f'，2N 赔偿金 = {_round2(total_amount):,.2f} 元' if mode == 'illegal_2n'
           else f'，代通知金 = {_round2(notice_pay):,.2f} 元，合计 = {_round2(total_amount):,.2f} 元' if mode == 'n_plus_1'
           else '')
        + f'（注：折算按满1年计1个月、6个月以上不满1年计1个月、不满6个月计0.5个月，累计输入月数口径={total_months_disp}）'
    )
    return {
        'tool': 'calc_labor_compensation',
        'title': title,
        'formula': 'N × 月工资 × 2' if mode == 'illegal_2n' else ('N × 月工资 + 1个月工资' if mode == 'n_plus_1' else 'N × 月工资'),
        'inputs': {
            'monthly_salary': monthly_salary,
            'whole_months': whole_months,
            'extra_days': extra_days,
            'mode': mode,
            'local_avg_salary': local_avg_salary,
        },
        'results': {
            'n_months': float(raw_n),
            'effective_n_months': float(effective_n),
            'base_salary_yuan': _round2(base_salary),
            'capped_by_3x_avg': capped,
            'severance_yuan': _round2(severance),
            'notice_pay_yuan': _round2(notice_pay),
            'total_yuan': _round2(total_amount),
        },
        'statute_refs': ['《中华人民共和国劳动合同法》第四十七条', '《中华人民共和国劳动合同法》第八十七条'],
        'summary': summary,
    }


def calculate_overdue_interest(
    *,
    principal: float,
    days: int,
    annual_rate_pct: float | None = None,
    lpr_pct: float = 3.1,
) -> dict:
    """Compute overdue interest and compare against the 4x LPR judicial protection ceiling."""
    if principal <= 0:
        raise ValueError('本金必须大于 0')
    if days < 0:
        raise ValueError('逾期天数不能为负数')
    if lpr_pct <= 0:
        raise ValueError('LPR 年利率必须大于 0')
    if annual_rate_pct is not None and annual_rate_pct < 0:
        raise ValueError('约定年利率不能为负数')

    rate = _dec(lpr_pct if annual_rate_pct is None else annual_rate_pct)
    max_rate = _dec(lpr_pct) * 4
    p = _dec(principal)
    d = _dec(days)
    interest = p * (rate / Decimal('100')) * d / Decimal('365')
    max_interest = p * (max_rate / Decimal('100')) * d / Decimal('365')
    exceeds = rate > max_rate
    protected_interest = min(interest, max_interest)

    summary = (
        f'本金 {_round2(p):,.2f} 元，逾期 {days} 天，按年利率 {float(rate):g}% 计算利息为 {_round2(interest):,.2f} 元；'
        f'同期一年期 LPR（{lpr_pct:g}%）四倍上限（{float(max_rate):g}%）对应利息为 {_round2(max_interest):,.2f} 元'
        + ('（已超过 4 倍 LPR 上限，司法实践中超出部分通常不予支持）。' if exceeds else '（未超过 4 倍 LPR 上限）。')
    )
    return {
        'tool': 'calc_overdue_interest',
        'title': '逾期利息与 4 倍 LPR 上限测算',
        'formula': '本金 × 年利率 × 逾期天数 / 365',
        'inputs': {'principal': principal, 'days': days, 'annual_rate_pct': float(rate), 'lpr_pct': lpr_pct},
        'results': {
            'interest_yuan': _round2(interest),
            'max_4x_lpr_rate_pct': float(max_rate.quantize(_TWO_DP, rounding=ROUND_HALF_UP)),
            'max_4x_lpr_interest_yuan': _round2(max_interest),
            'protected_interest_yuan': _round2(protected_interest),
            'exceeds_4x_lpr': exceeds,
        },
        'statute_refs': ['《最高人民法院关于审理民间借贷案件适用法律问题的规定》第二十八条'],
        'summary': summary,
    }


def calculate_litigation_fee(*, amount_yuan: float, simplified: bool = False) -> dict:
    """Compute PRC court acceptance fee for property cases per the 2007 Litigation Fee Measures Art. 13."""
    if amount_yuan < 0:
        raise ValueError('争议标的额不能为负数')
    amt = _dec(amount_yuan)
    if amt <= Decimal('10000'):
        standard = Decimal('50')
    else:
        brackets = [
            (Decimal('100000'), Decimal('0.025')),
            (Decimal('200000'), Decimal('0.020')),
            (Decimal('500000'), Decimal('0.015')),
            (Decimal('1000000'), Decimal('0.010')),
            (Decimal('2000000'), Decimal('0.009')),
            (Decimal('5000000'), Decimal('0.008')),
            (Decimal('10000000'), Decimal('0.007')),
            (Decimal('20000000'), Decimal('0.006')),
        ]
        standard = Decimal('50')
        prev = Decimal('10000')
        remaining = True
        for limit, rate in brackets:
            if amt <= limit:
                standard += (amt - prev) * rate
                remaining = False
                break
            standard += (limit - prev) * rate
            prev = limit
        if remaining:
            standard += (amt - Decimal('20000000')) * Decimal('0.005')

    half = standard * Decimal('0.5')
    effective = half if simplified else standard
    summary = (
        f'诉讼标的额 {_round2(amt):,.2f} 元：普通程序案件受理费 {_round2(standard):,.2f} 元，'
        f'适用简易程序、调解结案或撤诉减半收取为 {_round2(half):,.2f} 元。'
    )
    return {
        'tool': 'calc_litigation_fee',
        'title': '财产案件诉讼费计算',
        'formula': '超额累进分段费率（≤1万元 50 元，超过部分分段递减）',
        'inputs': {'amount_yuan': amount_yuan, 'simplified': simplified},
        'results': {
            'standard_fee_yuan': _round2(standard),
            'half_fee_yuan': _round2(half),
            'effective_fee_yuan': _round2(effective),
        },
        'statute_refs': ['《诉讼费用交纳办法》第十三条'],
        'summary': summary,
    }


def calculate_legal_deadline(
    *,
    event_date: str,
    deadline_type: Literal['civil_3y', 'labor_arbitration_1y', 'labor_lawsuit_15d'],
    as_of: str | None = None,
) -> dict:
    """Compute statutory limitation / arbitration / appeal filing deadlines."""
    start = date.fromisoformat(event_date)
    ref = date.fromisoformat(as_of) if as_of else date.today()
    if deadline_type == 'civil_3y':
        end = _add_years(start, 3)
        label = '一般民事诉讼时效（3年）'
        statutes = ['《中华人民共和国民法典》第一百八十八条']
    elif deadline_type == 'labor_arbitration_1y':
        end = _add_years(start, 1)
        label = '劳动争议仲裁申请时效（1年）'
        statutes = ['《中华人民共和国劳动争议调解仲裁法》第二十七条']
    elif deadline_type == 'labor_lawsuit_15d':
        end = start + timedelta(days=15)
        label = '不服劳动仲裁裁决起诉期限（15日）'
        statutes = ['《中华人民共和国劳动争议调解仲裁法》第四十八条', '《中华人民共和国劳动争议调解仲裁法》第五十条']
    else:
        raise ValueError(f'不支持的期限类型：{deadline_type}')

    remaining = (end - ref).days
    expired = remaining < 0
    summary = (
        f'{label}：自 {start.isoformat()} 起算，法定届满日为 {end.isoformat()}；'
        + (f'截至 {ref.isoformat()} 已超过期限 {abs(remaining)} 天（注意核查是否存在中止、中断或延长事由）。'
           if expired else f'截至 {ref.isoformat()} 尚余 {remaining} 天。')
    )
    return {
        'tool': 'calc_legal_deadline',
        'title': label,
        'formula': '起算日 + 法定期间',
        'inputs': {'event_date': event_date, 'deadline_type': deadline_type, 'as_of': ref.isoformat()},
        'results': {
            'deadline_date': end.isoformat(),
            'remaining_days': remaining,
            'expired': expired,
        },
        'statute_refs': statutes,
        'summary': summary,
    }


def _parse_yuan(num_str: str, unit_wan: str) -> float:
    val = float(num_str)
    return val * 10000 if unit_wan else val


def auto_calculate_from_context(
    question: str,
    replies: list[str] | None = None,
    facts: list[dict | Fact] | None = None,
    as_of: str | None = None,
) -> list[dict]:
    """Deterministically run legal calculators when explicit numeric inputs are present in user context."""
    parts = [question, *(replies or [])]
    for fact in facts or []:
        if isinstance(fact, Fact):
            parts.append(f'{fact.key} {fact.value}')
        elif isinstance(fact, dict):
            parts.append(f'{fact.get("key", "")} {fact.get("value", "")}')
    corpus = '\n'.join(part for part in parts if part)
    results: list[dict] = []

    if re.search(r'劳动|辞退|离职|解雇|解除劳动合同|不能胜任|经济补偿|赔偿金', corpus):
        sal_m = re.search(
            r'(?:月薪|月工资|月均工资|平均工资|工资(?:标准)?|税前工资|月收入)'
            r'(?:为|是|约|达|人民币)?\s*[:：]?\s*(\d+(?:\.\d+)?)\s*(万)?\s*元?',
            corpus,
        )
        ym_m = re.search(r'(?:工作|入职|工龄|在职|任职)(?:了|满|共计)?\s*(\d+)\s*年(?:\s*零?\s*(\d+)\s*个?月)?', corpus)
        m_only = None if ym_m else re.search(r'(?:工作|工龄|在职)(?:了|满|共计)?\s*(\d+)\s*个月', corpus)
        if sal_m and (ym_m or m_only):
            salary = _parse_yuan(sal_m.group(1), sal_m.group(2) or '')
            yrs = int(ym_m.group(1)) if ym_m else 0
            mos = int(ym_m.group(2) or 0) if ym_m else int(m_only.group(1))
            avg_m = re.search(r'(?:社平工资|职工月平均工资)(?:为|是)?\s*(\d+(?:\.\d+)?)\s*(万)?\s*元?', corpus)
            local_avg = _parse_yuan(avg_m.group(1), avg_m.group(2) or '') if avg_m else None
            mode: Literal['illegal_2n', 'severance_n', 'n_plus_1'] = 'illegal_2n'
            if '经济补偿' in corpus and '违法解除' not in corpus and '赔偿金' not in corpus:
                mode = 'n_plus_1' if '代通知金' in corpus else 'severance_n'
            if salary >= 500 and (yrs > 0 or mos > 0):
                results.append(calculate_labor_compensation(
                    monthly_salary=salary, years=yrs, months=mos,
                    mode=mode, local_avg_salary=local_avg,
                ))

    if re.search(r'借款|欠款|货款|本金|违约金|逾期利息', corpus):
        prin_m = re.search(r'(?:本金|借款|欠款|货款|拖欠金额)(?:为|是|共计)?\s*(\d+(?:\.\d+)?)\s*(万)?\s*元', corpus)
        days_m = re.search(r'逾期(?:了|已|共)?\s*(\d+)\s*[天日]', corpus)
        rate_m = re.search(r'(?:年利率|年息|利率)(?:为|按)?\s*(\d+(?:\.\d+)?)\s*%', corpus)
        if prin_m and days_m:
            principal = _parse_yuan(prin_m.group(1), prin_m.group(2) or '')
            days = int(days_m.group(1))
            rate = float(rate_m.group(1)) if rate_m else None
            if principal > 0 and days > 0:
                results.append(calculate_overdue_interest(
                    principal=principal, days=days, annual_rate_pct=rate,
                ))

    if re.search(r'诉讼费|受理费', corpus):
        amt_m = re.search(r'(?:标的(?:额)?|争议金额|起诉金额)(?:为|是)?\s*(\d+(?:\.\d+)?)\s*(万)?\s*元', corpus)
        if amt_m:
            amt = _parse_yuan(amt_m.group(1), amt_m.group(2) or '')
            if amt > 0:
                results.append(calculate_litigation_fee(amount_yuan=amt))

    return results
