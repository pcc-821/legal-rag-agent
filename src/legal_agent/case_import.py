import html
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import httpx

from .domain import Anchor, Document
from .ingestion import publish_document

logger = logging.getLogger(__name__)

LIST_BASE_URL = 'https://www.court.gov.cn/shenpan/gengduo/77.html'
_SECTION_HEADERS = ('关键词', '裁判要点', '相关法条', '基本案情', '裁判结果', '裁判理由')
_LAW_REF_RE = re.compile(
    r'《[^》]{2,60}》(?:第[零〇一二三四五六七八九十百千0-9]+条(?:第[零〇一二三四五六七八九十百千0-9]+款)?)?'
)
_CASE_NUM_RE = re.compile(r'指导性?案例\s*([0-9零〇一二三四五六七八九十百]+)\s*号')
_CN_MAP = {'零': 0, '〇': 0, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}


def _parse_case_num(raw: str) -> int | None:
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    total = 0
    cur = 0
    for ch in raw:
        if ch in _CN_MAP:
            cur = _CN_MAP[ch]
        elif ch == '十':
            total += (cur or 1) * 10
            cur = 0
        elif ch == '百':
            total += (cur or 1) * 100
            cur = 0
        else:
            return None
    val = total + cur
    return val if val > 0 else None


class _CourtTextExtractor(HTMLParser):
    """Extract clean line-separated text inside court.gov.cn article body containers."""

    def __init__(self, target_class: str = 'txt_txt', target_id: str | None = None):
        super().__init__()
        self.target_class = target_class
        self.target_id = target_id
        self.depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        attrs_d = dict(attrs)
        if self.depth > 0:
            self.depth += 1
            if tag in ('p', 'br', 'div', 'li', 'tr', 'h1', 'h2', 'h3', 'h4'):
                self.parts.append('\n')
        elif tag == 'div' and (
            (self.target_class and self.target_class in attrs_d.get('class', '').split())
            or (self.target_id and attrs_d.get('id') == self.target_id)
        ):
            self.depth = 1

    def handle_endtag(self, tag):
        if self.depth > 0:
            if tag in ('p', 'div', 'li', 'tr', 'h1', 'h2', 'h3', 'h4'):
                self.parts.append('\n')
            self.depth -= 1

    def handle_data(self, data):
        if self.depth > 0:
            self.parts.append(data)

    def get_text(self) -> str:
        return ''.join(self.parts)


def _split_chunks(text: str, max_chars: int = 3200) -> list[str]:
    clean = '\n'.join(line.strip() for line in text.splitlines() if line.strip()).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for para in clean.splitlines():
        if cur_len and cur_len + 1 + len(para) > max_chars:
            chunks.append('\n'.join(cur))
            cur = []
            cur_len = 0
        while len(para) > max_chars:
            chunks.append(para[:max_chars])
            para = para[max_chars:]
        if para:
            cur.append(para)
            cur_len += len(para) + 1
    if cur:
        chunks.append('\n'.join(cur))
    return chunks


def _infer_category(keywords_text: str, title: str) -> str:
    combined = f'{keywords_text} {title}'
    if any(k in combined for k in ('劳动', '工伤', '人事争议')):
        return '劳动争议'
    if any(k in combined for k in ('公司', '股东', '股权', '破产')):
        return '公司与破产'
    if any(k in combined for k in ('著作权', '专利', '商标', '不正当竞争', '植物新品种', '知识产权')):
        return '知识产权'
    if any(k in combined for k in ('侵权', '损害', '交通', '医疗', '消费', '产品责任')):
        return '侵权与消费'
    if any(k in combined for k in ('婚姻', '继承', '抚养', '离婚')):
        return '婚姻家庭与继承'
    if any(k in combined for k in ('合同', '借款', '买卖', '租赁', '担保', '借贷', '建设工程', '保险')):
        return '合同与商事'
    if '行政' in combined:
        return '行政审判'
    if '刑事' in combined:
        return '刑事审判'
    return '民商事与综合'


def parse_guiding_case_html(url: str, html_text: str, *, verified_on: date | None = None) -> Document | None:
    """Parse one court.gov.cn guiding case detail HTML into a schema-validated Document."""
    title_m = re.search(r'<title>(.*?)</title>', html_text, re.S | re.I)
    raw_title = html.unescape(title_m.group(1)) if title_m else ''
    clean_title = re.sub(r'\s*[-–—]\s*中华人民共和国最高人民法院.*$', '', ' '.join(raw_title.split())).strip()

    extractor = _CourtTextExtractor('txt_txt')
    extractor.feed(html_text)
    body = extractor.get_text().strip()
    if not body:
        extractor = _CourtTextExtractor('', target_id='zoom')
        extractor.feed(html_text)
        body = extractor.get_text().strip()
    lines = [re.sub(r'\s+', ' ', line).strip() for line in body.splitlines() if line.strip()]
    if not lines:
        return None

    num = None
    for probe in (clean_title, *lines[:5]):
        m = _CASE_NUM_RE.search(probe)
        if m:
            num = _parse_case_num(m.group(1))
            if num is not None:
                break
    if num is None:
        return None

    if not clean_title or len(clean_title) < 6:
        clean_title = ' '.join(lines[:3])[:180]
    clean_title = clean_title[:200]

    pub_m = re.search(r'(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日\s*发布', '\n'.join(lines[:10]))
    version = f'{int(pub_m.group(1)):04d}-{int(pub_m.group(2)):02d}-{int(pub_m.group(3)):02d}' if pub_m else '最高人民法院指导性案例'

    sections: dict[str, list[str]] = {}
    current_sec: str | None = None
    for line in lines:
        normalized = re.sub(r'[\s　：:]+', '', line)
        matched_header = next((h for h in _SECTION_HEADERS if normalized == h), None)
        if matched_header:
            current_sec = matched_header
            sections.setdefault(current_sec, [])
            continue
        if current_sec is not None:
            sections[current_sec].append(line)

    kw_text = ' '.join(sections.get('关键词', []))
    category = _infer_category(kw_text, clean_title)
    hierarchy = f'最高人民法院指导性案例 > {category}'

    law_source = '\n'.join(sections.get('相关法条', [])) or '\n'.join(lines)
    refs = list(dict.fromkeys([
        f'指导案例{num}号',
        f'指导性案例{num}号',
        *(m.group(0) for m in _LAW_REF_RE.finditer(law_source)),
    ]))[:20]

    anchors: list[Anchor] = []
    seen_locators: set[str] = set()

    def add_section_anchors(label: str, text: str) -> None:
        chunks = _split_chunks(text)
        for idx, chunk in enumerate(chunks, 1):
            loc = f'指导案例{num}号 · {label}' + (f'（续 {idx}）' if len(chunks) > 1 else '')
            loc = loc[:160]
            if loc in seen_locators:
                continue
            seen_locators.add(loc)
            anchors.append(Anchor(locator=loc, text=chunk, references=refs, hierarchy=hierarchy))

    keypoints_parts: list[str] = []
    if kw_text:
        keypoints_parts.append(f'关键词：{kw_text}')
    if sections.get('裁判要点'):
        keypoints_parts.append('裁判要点：\n' + '\n'.join(sections['裁判要点']))
    if sections.get('相关法条'):
        keypoints_parts.append('相关法条：' + '；'.join(sections['相关法条']))
    if keypoints_parts:
        add_section_anchors('裁判要点', '\n'.join(keypoints_parts))

    facts_parts: list[str] = []
    if sections.get('基本案情'):
        facts_parts.append('基本案情：\n' + '\n'.join(sections['基本案情']))
    if sections.get('裁判结果'):
        facts_parts.append('裁判结果：\n' + '\n'.join(sections['裁判结果']))
    if facts_parts:
        add_section_anchors('基本案情与裁判结果', '\n'.join(facts_parts))

    if sections.get('裁判理由'):
        add_section_anchors('裁判理由', '裁判理由：\n' + '\n'.join(sections['裁判理由']))

    if not anchors:
        add_section_anchors('案例正文', '\n'.join(lines))

    return Document.model_validate({
        'document_id': f'guiding-case-{num}',
        'version': version[:100],
        'title': clean_title,
        'kind': 'case',
        'jurisdiction': 'CN_MAINLAND',
        'region': '全国',
        'authority': '最高人民法院',
        'publisher': '最高人民法院',
        'official_url': url,
        'verified_on': verified_on or date.today(),
        'cloud_allowed': True,
        'anchors': [a.model_dump() for a in anchors],
    })


def crawl_guiding_cases(
    *,
    max_pages: int = 16,
    limit: int = 0,
    existing_numbers: set[int] | None = None,
    workers: int = 4,
) -> tuple[list[tuple[int, Document]], list[dict]]:
    """Crawl official court.gov.cn guiding cases across paginated listing pages."""
    skip = existing_numbers or set()
    candidates: list[tuple[int, str, str]] = []
    seen_urls: set[str] = set()

    with httpx.Client(timeout=15, follow_redirects=True, trust_env=False, headers={'User-Agent': 'Mozilla/5.0'}) as client:
        for page in range(1, max_pages + 1):
            page_url = LIST_BASE_URL if page == 1 else LIST_BASE_URL.replace('77.html', f'77_{page}.html')
            try:
                resp = client.get(page_url)
                if resp.status_code != 200:
                    break
            except httpx.HTTPError as error:
                logger.warning('抓取指导案例列表页失败（%s）：%s', page_url, error)
                break
            links = re.findall(r'href="([^"]*xiangqing/[^"]+)"[^>]*>([^<]+)<', resp.text)
            if not links:
                break
            for href, raw_name in links:
                full_url = urljoin(page_url, href)
                if full_url in seen_urls:
                    continue
                seen_urls.add(full_url)
                name = html.unescape(' '.join(raw_name.split())).strip()
                m = _CASE_NUM_RE.search(name)
                if not m:
                    continue
                num = _parse_case_num(m.group(1))
                if num is None or num in skip:
                    continue
                candidates.append((num, full_url, name))

        if limit and limit > 0:
            candidates = candidates[:limit]

        parsed: list[tuple[int, Document]] = []
        errors: list[dict] = []

        def fetch_one(item: tuple[int, str, str]) -> tuple[int, Document | None, str | None]:
            num, url, _name = item
            try:
                r = client.get(url)
                r.raise_for_status()
                doc = parse_guiding_case_html(url, r.text)
                if doc is None:
                    return num, None, '正文解析为空'
                return num, doc, None
            except Exception as exc:
                return num, None, f'{type(exc).__name__}: {exc}'

        with ThreadPoolExecutor(max_workers=max(1, min(8, workers))) as pool:
            futures = [pool.submit(fetch_one, item) for item in candidates]
            for fut in as_completed(futures):
                num, doc, err = fut.result()
                if doc is not None:
                    parsed.append((num, doc))
                else:
                    errors.append({'case_number': num, 'error': err})

    parsed.sort(key=lambda pair: pair[0])
    return parsed, errors


def sync_guiding_cases(
    config,
    store,
    models,
    *,
    output_path: Path | None = None,
    max_pages: int = 16,
    limit: int = 0,
    dry_run: bool = False,
) -> dict:
    """Sync missing official Supreme People's Court guiding cases into the store and vector index."""
    rev = store.snapshot()
    existing_docs = store.list_evidence(rev, '', [], kinds=['case'], private=False)
    existing_numbers: set[int] = set()
    for row in existing_docs:
        m = _CASE_NUM_RE.search(row.title) or _CASE_NUM_RE.search(row.document_id.replace('-', ''))
        if m:
            num = _parse_case_num(m.group(1))
            if num is not None:
                existing_numbers.add(num)
        num_m = re.search(r'guiding-case-(\d+)|pilot-case-(\d+)', row.document_id)
        if num_m:
            existing_numbers.add(int(num_m.group(1) or num_m.group(2)))

    parsed, errors = crawl_guiding_cases(max_pages=max_pages, limit=limit, existing_numbers=existing_numbers)
    docs = [doc for _num, doc in parsed]

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            ''.join(doc.model_dump_json() + '\n' for doc in docs),
            encoding='utf-8',
        )

    published = 0
    publish_errors: list[dict] = []
    if not dry_run:
        for idx, doc in enumerate(docs, 1):
            try:
                publish_document(config, store, models, doc, text_only=False)
                published += 1
                if idx % 25 == 0:
                    logger.info('指导性案例入库进度：%d/%d', idx, len(docs))
            except Exception as error:
                publish_errors.append({'document_id': doc.document_id, 'error': f'{type(error).__name__}: {error}'})

    return {
        'already_in_store': sorted(existing_numbers),
        'crawled_cases': len(docs),
        'crawl_errors': len(errors),
        'published_cases': published,
        'publish_errors': publish_errors[:10],
        'output_path': str(output_path) if output_path else None,
        'dry_run': dry_run,
    }
