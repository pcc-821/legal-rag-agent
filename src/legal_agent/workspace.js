'use strict';

const byId = id => document.getElementById(id);
const page = ({'/ingest': 'ingest', '/retrieval': 'retrieval', '/consultation': 'consultation', '/tools': 'tools'})[location.pathname] || 'documents';
const pages = {documents: '知识库', ingest: '文档入库', retrieval: '检索验证', consultation: '法律咨询', tools: '办案工具箱'};
const kinds = {statute: '法规', case: '案例', contract: '合同'};
const channelNames = {bm25: '关键词 BM25', vector: '向量检索', graph: '合同图谱',
  statute_supplement: '法规内补检', query_expansion: '扩展查询'};
const channelStates = {ok: '已执行', degraded: '已降级', unavailable: '不可用', skipped: '本次未触发'};
const account = {token: sessionStorage.getItem('legal-access') || '', name: ''};
let activeJob = null;
let consultThread = null;
let consultInterrupt = null;
let consultTurn = 1;
let consultStatus = 'new';
let consultCanContinue = false;
let consultWorking = false;
let consultContracts = [];
let importMode = 'json';
let catalogOffset = 0;
let catalogFilters = {q: '', kind: ''};
let activeCalcTool = 'labor_compensation';
let activeDocType = 'labor_arbitration';
let lastDraftMarkdown = '';
let lastDraftTitle = '法律文书草稿';

function add(parent, tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}
function status(id, text, error = false) {
  const node = byId(id);
  node.textContent = text;
  node.classList.toggle('error', error);
}
function action(parent, text, handler, className = 'button neutral') {
  const button = add(parent, 'button', text, className);
  button.type = 'button';
  button.addEventListener('click', handler);
  return button;
}
function selectedOptions(id) {
  const field = byId(id);
  return id.startsWith('consult-') ? [...field.querySelectorAll('input:checked')].filter(item => !item.disabled)
    : [...field.selectedOptions];
}
function selectValues(id) {
  const options = selectedOptions(id).map(node => node.value).filter(Boolean);
  if (options.length > 12) throw new Error('一次最多选择 12 份合同');
  return options;
}
async function streamConsultation(path, body, onStage, token = account.token, onToken = null) {
  if (!token) {
    byId('auth-dialog').showModal();
    throw new Error('请先设置项目访问密钥');
  }
  const response = await fetch(path, {
    method: 'POST',
    headers: {Authorization: 'Bearer ' + token, 'Content-Type': 'application/json', Accept: 'text/event-stream'},
    cache: 'no-store',
    body: JSON.stringify(body),
  });
  const contentType = response.headers?.get?.('content-type') || '';
  if (!response.ok || !contentType.includes('text/event-stream') || !response.body) {
    const fallbackData = await response.json().catch(() => ({}));
    if (!response.ok) {
      const reason = typeof fallbackData.detail === 'string' ? fallbackData.detail : (fallbackData.detail?.[0]?.msg || '请求无法处理');
      throw new Error(reason);
    }
    return fallbackData;
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finalData = null;
  let streamError = null;
  function handleBlock(block) {
    let eventName = 'message';
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith('event:')) eventName = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    const payload = JSON.parse(dataLines.join('\n'));
    if (eventName === 'stage' && payload.label) onStage(payload.label);
    else if (eventName === 'token' && typeof payload.delta === 'string' && onToken) onToken(payload.delta);
    else if (eventName === 'done') finalData = payload;
    else if (eventName === 'error') streamError = payload.detail || '流式咨询失败';
  }
  while (true) {
    const {value, done} = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, {stream: true});
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || '';
    for (const part of parts) if (part.trim()) handleBlock(part);
  }
  if (buffer.trim()) handleBlock(buffer);
  if (streamError) throw new Error(streamError);
  if (!finalData) throw new Error('未收到完整咨询结果');
  return finalData;
}
function splitTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
  return trimmed.split('|').map(cell => cell.trim());
}
function appendInlineMarkdown(parent, text, sourceList, makeRef) {
  const pattern = /\*\*([^*]+)\*\*|`([^`]+)`|\[(\d+)\](?!\()/g;
  let last = 0;
  let match;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) add(parent, 'span', text.slice(last, match.index));
    if (match[1] !== undefined) {
      const strong = add(parent, 'strong');
      appendInlineMarkdown(strong, match[1], sourceList, makeRef);
    } else if (match[2] !== undefined) {
      add(parent, 'code', match[2]);
    } else if (match[3] !== undefined) {
      const idx = Number(match[3]);
      const entry = sourceList[idx - 1];
      if (entry) makeRef(parent, entry, true);
      else add(parent, 'span', match[0]);
    }
    last = pattern.lastIndex;
  }
  if (last < text.length) add(parent, 'span', text.slice(last));
}
function renderMarkdown(parent, markdown, sourceList, makeRef) {
  const lines = markdown.replace(/\r\n?/g, '\n').split('\n');
  const tableSep = /^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$/;
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) { i++; continue; }
    if (/^[-*_]{3,}\s*$/.test(trimmed)) {
      add(parent, 'hr');
      i++;
      continue;
    }
    const heading = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (heading) {
      const node = add(parent, heading[1].length <= 2 ? 'h3' : 'h4');
      appendInlineMarkdown(node, heading[2], sourceList, makeRef);
      i++;
      continue;
    }
    if (trimmed.startsWith('>')) {
      const bq = add(parent, 'blockquote');
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        const text = lines[i].trim().replace(/^>\s?/, '');
        if (text) appendInlineMarkdown(add(bq, 'p'), text, sourceList, makeRef);
        i++;
      }
      continue;
    }
    if (trimmed.includes('|') && i + 1 < lines.length && tableSep.test(lines[i + 1])) {
      const wrap = add(parent, 'div', undefined, 'table-wrap');
      const table = add(wrap, 'table', undefined, 'advisory-table');
      const thead = add(table, 'thead');
      const headRow = add(thead, 'tr');
      for (const cell of splitTableRow(line)) appendInlineMarkdown(add(headRow, 'th'), cell, sourceList, makeRef);
      i += 2;
      const tbody = add(table, 'tbody');
      while (i < lines.length && lines[i].trim().includes('|') && !tableSep.test(lines[i])) {
        const row = add(tbody, 'tr');
        for (const cell of splitTableRow(lines[i])) appendInlineMarkdown(add(row, 'td'), cell, sourceList, makeRef);
        i++;
      }
      continue;
    }
    const ulMatch = /^\s*[-*]\s+(.+)$/.exec(line);
    if (ulMatch) {
      const ul = add(parent, 'ul');
      while (i < lines.length) {
        const m = /^\s*[-*]\s+(.+)$/.exec(lines[i]);
        if (!m) break;
        appendInlineMarkdown(add(ul, 'li'), m[1], sourceList, makeRef);
        i++;
      }
      continue;
    }
    const olMatch = /^\s*\d+\.\s+(.+)$/.exec(line);
    if (olMatch) {
      const ol = add(parent, 'ol');
      while (i < lines.length) {
        const m = /^\s*\d+\.\s+(.+)$/.exec(lines[i]);
        if (!m) break;
        appendInlineMarkdown(add(ol, 'li'), m[1], sourceList, makeRef);
        i++;
      }
      continue;
    }
    const para = [];
    while (i < lines.length) {
      const cur = lines[i].trim();
      if (!cur || /^[-*_]{3,}\s*$/.test(cur) || /^(#{1,4})\s+/.test(cur) || cur.startsWith('>')
          || /^\s*[-*]\s+/.test(lines[i]) || /^\s*\d+\.\s+/.test(lines[i])
          || (cur.includes('|') && i + 1 < lines.length && tableSep.test(lines[i + 1]))) break;
      para.push(cur);
      i++;
    }
    if (para.length) appendInlineMarkdown(add(parent, 'p'), para.join(' '), sourceList, makeRef);
  }
}
async function api(path, body, token = account.token) {
  if (!token) {
    byId('auth-dialog').showModal();
    throw new Error('请先设置项目访问密钥');
  }
  const headers = {Authorization: 'Bearer ' + token};
  if (body !== undefined) headers['Content-Type'] = 'application/json';
  const response = await fetch(path, {
    method: body === undefined ? 'GET' : 'POST', headers, cache: 'no-store',
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) {
    const reason = typeof data.detail === 'string' ? data.detail : (data.detail?.[0]?.msg || '请求无法处理');
    throw new Error(reason);
  }
  return data;
}
function showOfficial(parent, source) {
  if (source.verified_on) add(parent, 'p', '来源核验日期 ' + source.verified_on, 'muted');
  if (source.source_note) add(parent, 'p', source.source_note, 'muted');
  if (!source.official_url) return;
  const link = add(parent, 'a', source.source_note ? '查看关联官方来源' : '查看官方来源');
  link.href = source.official_url;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
}
function showFragment(parent, anchor, title = anchor.locator) {
  const item = add(parent, 'article', undefined, 'fragment');
  add(item, 'h3', title + (anchor.page ? ' · 第 ' + anchor.page + ' 页' : ''));
  if (anchor.effective_from || anchor.effective_until) {
    add(item, 'p', '生效 ' + (anchor.effective_from || '未标注') + ' · 失效 ' + (anchor.effective_until || '未标注'), 'muted');
  }
  add(item, 'p', anchor.text, 'preview');
}
function detail(title) {
  byId('detail-title').textContent = title;
  const body = byId('detail-body');
  body.replaceChildren();
  if (!byId('detail-dialog').open) byId('detail-dialog').showModal();
  return add(body, 'div');
}
async function documentDetail(doc) {
  const body = detail(doc.title);
  const path = '/api/workspace/documents/' + encodeURIComponent(doc.version_id) + '/fragments';
  let offset = 0;
  let more;
  async function load() {
    if (more) more.disabled = true;
    try {
      const data = await api(path + '?offset=' + offset);
      if (!offset) {
        add(body, 'p', data.version + ' · ' + kinds[data.kind], 'muted');
        showOfficial(body, data);
      }
      if (more) more.remove();
      for (const fragment of data.fragments) showFragment(body, fragment.anchor);
      offset += data.fragments.length;
      if (data.has_more) more = action(body, '加载更多片段', load);
    } catch (error) {
      add(body, 'p', error.message, 'error');
      if (more) more.disabled = false;
    }
  }
  await load();
}

async function loadCatalog() {
  const rows = byId('catalog-rows');
  rows.replaceChildren();
  byId('catalog-pages').hidden = true;
  if (!account.token) return status('catalog-status', '连接项目后查看已导入文档。');
  const token = account.token;
  status('catalog-status', '正在读取文档…');
  const params = new URLSearchParams({...catalogFilters, offset: catalogOffset, limit: 20});
  if (!catalogFilters.kind) params.delete('kind');
  try {
    const data = await api('/api/workspace/documents?' + params);
    if (token !== account.token) return;
    status('catalog-status', '共 ' + data.total + ' 份文档 · 知识库版本 ' + data.snapshot);
    if (!data.documents.length) {
      const cell = add(add(rows, 'tr'), 'td', '当前条件下没有文档。', 'muted');
      cell.colSpan = 5;
    }
    for (const doc of data.documents) {
      const row = add(rows, 'tr');
      const name = add(row, 'td');
      add(name, 'strong', doc.title);
      add(name, 'small', doc.version + ' · ' + doc.document_id + ' · ' + (doc.private ? '当前账号' : '共享资料'));
      add(row, 'td', kinds[doc.kind]);
      add(row, 'td', String(doc.fragments));
      add(row, 'td', ['全文', doc.encoders.length && '向量', doc.graph_ready && '图谱'].filter(Boolean).join(' · '));
      action(add(row, 'td'), '查看原文', () => documentDetail(doc), 'link-button');
    }
    byId('catalog-pages').hidden = catalogOffset === 0 && data.total <= 20;
    byId('catalog-page').textContent = '第 ' + (Math.floor(catalogOffset / 20) + 1) + ' 页';
    byId('catalog-prev').disabled = catalogOffset === 0;
    byId('catalog-next').disabled = catalogOffset + 20 >= data.total;
  } catch (error) { if (token === account.token) status('catalog-status', error.message, true); }
}

async function fillContracts(...ids) {
  const token = account.token;
  try {
    const rows = account.token ? await api('/api/workspace/contracts') : [];
    if (token !== account.token) return;
    for (const id of ids) {
      const select = byId(id);
      const forConsultation = id.startsWith('consult-');
      const selected = new Set(selectedOptions(id).map(option => option.value));
      select.replaceChildren();
      if (!rows.length) {
        const item = add(select, forConsultation ? 'p' : 'option', account.token ? '当前账号没有合同' : '连接项目后显示可选合同');
        item.disabled = true;
      }
      for (const row of rows) {
        if (forConsultation) {
          const label = add(select, 'label', undefined, 'checkbox');
          const box = add(label, 'input');
          box.type = 'checkbox';
          box.value = row.document_id;
          box.dataset.title = row.title;
          box.checked = selected.has(row.document_id);
          add(label, 'span', row.title);
        } else {
          const option = add(select, 'option', row.title + ' · ' + row.document_id);
          option.value = row.document_id;
          option.selected = selected.has(row.document_id);
        }
      }
    }
    if (ids.includes('consult-add-contracts')) updateSupplementContracts();
    if (ids.includes('consult-contracts')) updateContractSummary('consult-contracts');
  } catch (error) {
    if (token !== account.token) return;
    for (const id of ids) {
      const select = byId(id);
      if (id.startsWith('consult-')) {
        status('consult-status', error.message, true);
        continue;
      }
      select.replaceChildren();
      add(select, 'option', error.message).disabled = true;
    }
  }
}
function updateAccount() {
  byId('user-label').textContent = account.name || '设置访问密钥';
  byId('sign-out').hidden = !account.name;
  byId('auth-dot').classList.toggle('connected', Boolean(account.name));
}
function setConsultStage(label, visible) {
  const banner = byId('consult-stage');
  banner.hidden = !visible;
  if (label) byId('consult-stage-text').textContent = label;
}
async function copyText(text, statusId = '') {
  if (!text) return;
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    if (statusId) status(statusId, '已复制到剪贴板。');
  }
}
function downloadMarkdown(filename, content) {
  if (typeof Blob === 'undefined' || typeof URL === 'undefined' || !content) return;
  const url = URL.createObjectURL(new Blob([content], {type: 'text/markdown;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function refreshPage() {
  if (page === 'documents') return loadCatalog();
  if (page === 'retrieval') return fillContracts('search-contracts');
  if (page === 'ingest') {
    const saved = sessionStorage.getItem('legal-import');
    if (account.token && saved && !activeJob) {
      activeJob = saved;
      byId('import-submit').disabled = true;
      await pollJob(saved);
    }
    return;
  }
  if (page === 'tools') {
    const savedThread = sessionStorage.getItem('legal-consult') || '';
    if (savedThread && !byId('draft-thread').value) byId('draft-thread').value = savedThread;
    return;
  }
  await fillContracts('consult-contracts', 'consult-add-contracts');
  const id = sessionStorage.getItem('legal-consult');
  if (account.token && id) {
    try { renderConsult(await api('/api/consultations/' + id)); }
    catch (error) { status('consult-status', error.message, true); }
  }
}

byId('auth-open').onclick = () => {
  byId('auth-token').value = '';
  status('auth-status', '');
  byId('auth-dialog').showModal();
};
byId('auth-close').onclick = () => byId('auth-dialog').close();
byId('detail-close').onclick = () => byId('detail-dialog').close();
byId('sign-out').onclick = () => {
  for (const key of ['legal-access', 'legal-consult', 'legal-import']) sessionStorage.removeItem(key);
  location.reload();
};
byId('auth-form').onsubmit = async event => {
  event.preventDefault();
  const entered = byId('auth-token').value.trim();
  if (!entered) return;
  const button = byId('auth-submit');
  button.disabled = true;
  try {
    const session = await api('/api/workspace/session', undefined, entered);
    if (account.token !== entered) {
      sessionStorage.removeItem('legal-consult');
      sessionStorage.removeItem('legal-import');
      if (page === 'consultation') {
        for (const id of ['consult-contracts', 'consult-add-contracts']) byId(id).replaceChildren();
        resetConsult();
      }
      if (page === 'ingest') {
        activeJob = null;
        byId('import-result').hidden = true;
        byId('import-submit').disabled = false;
      }
      if (page === 'retrieval') {
        byId('search-summary').replaceChildren();
        byId('search-results').replaceChildren();
        status('search-status', '');
      }
      byId('detail-body').replaceChildren();
      byId('detail-dialog').close();
    }
    account.token = entered;
    account.name = session.principal;
    sessionStorage.setItem('legal-access', entered);
    byId('auth-token').value = '';
    byId('auth-dialog').close();
    updateAccount();
    await refreshPage();
  } catch (error) { status('auth-status', error.message, true); }
  finally { button.disabled = false; }
};

function changeImportMode(mode) {
  importMode = mode;
  document.querySelectorAll('[data-import]').forEach(item => {
    item.classList.toggle('active', item.dataset.import === mode);
    item.setAttribute('aria-pressed', String(item.dataset.import === mode));
  });
  byId('import-json').hidden = mode !== 'json';
  byId('import-text').hidden = mode !== 'text';
}
async function readJsonFiles() {
  const files = [...byId('json-files').files];
  if (!files.length) throw new Error('请选择一个 JSON 或 JSONL 文件');
  if (files.reduce((total, file) => total + file.size, 0) > 8 * 1024 * 1024) throw new Error('本次导入文件总大小不能超过 8 MB');
  const result = [];
  for (const file of files) {
    const text = (await file.text()).replace(/^\uFEFF/, '');
    let data;
    try {
      data = file.name.toLowerCase().endsWith('.jsonl')
        ? text.split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line))
        : JSON.parse(text);
    } catch { throw new Error(file.name + ' 的 JSON 格式有误'); }
    result.push(...(Array.isArray(data) ? data : [data]));
  }
  if (!result.length || result.length > 20) throw new Error('每批需包含 1 至 20 份文档');
  return result;
}
function textAnchors(text) {
  const result = [];
  let title = '';
  let lines = [];
  const allLines = text.replace(/\r\n?/g, '\n').split('\n');
  const heading = /^\s*(第[零〇一二三四五六七八九十百千0-9]+条|基本案情|裁判要点|裁判理由|裁判结果)(?![人场件])/;
  function flush() {
    const part = lines.join('\n').trim();
    if (part) {
      let index = 1;
      const characters = Array.from(part);
      for (let offset = 0; offset < characters.length; offset += 3200) {
        const label = title ? title + (index > 1 ? '（续 ' + index + '）' : '') : '原文片段 ' + (result.length + 1);
        const fragment = characters.slice(offset, offset + 3200).join('').trim();
        if (fragment) {
          result.push({locator: label, text: fragment});
          index++;
        }
      }
    }
    lines = [];
  }
  for (const line of allLines) {
    const match = line.match(heading);
    if (match) { flush(); title = match[1]; }
    if (line.trim() || lines.length) lines.push(line);
  }
  flush();
  const counts = new Map();
  return result.map(anchor => {
    const count = (counts.get(anchor.locator) || 0) + 1;
    counts.set(anchor.locator, count);
    return count === 1 ? anchor : {...anchor, locator: anchor.locator + '（' + count + '）'};
  });
}
function makeDocument() {
  const title = byId('import-title').value.trim();
  const version = byId('import-version').value.trim();
  const kind = byId('import-kind').value;
  const text = byId('import-body').value.trim();
  if (!title || !version || !text) throw new Error('请填写标题、版本和原文');
  const document_id = byId('import-id').value.trim() || 'web-' + crypto.randomUUID();
  const doc = {document_id, title, version, kind, anchors: textAnchors(text)};
  if (kind !== 'contract') {
    doc.publisher = byId('import-publisher').value.trim();
    doc.official_url = byId('import-url').value.trim();
    doc.verified_on = byId('import-verified').value;
    doc.region = byId('import-region').value.trim() || '全国';
    if (!doc.publisher || !doc.official_url || !doc.verified_on) throw new Error('请填写发布机关、官方链接和核验日期');
  }
  if (kind === 'statute') {
    const effective_from = byId('import-effective').value;
    const effective_until = byId('import-expires').value || null;
    if (!effective_from) throw new Error('请输入法规生效日期');
    doc.anchors = doc.anchors.map(anchor => ({...anchor, effective_from, effective_until}));
  }
  return doc;
}
function showJob(job) {
  byId('import-result').hidden = false;
  byId('import-progress').max = job.total;
  byId('import-progress').value = job.items.length;
  const failed = job.items.filter(item => item.error).length;
  status('import-status', job.state === 'complete'
    ? '已结束 · ' + (job.items.length - failed) + ' 份成功，' + failed + ' 份失败'
    : (job.current ? '正在处理 ' + job.current : '排队中') + ' · 已完成 ' + job.items.length + '/' + job.total,
  failed > 0 && job.state === 'complete');
  const items = byId('import-items');
  items.replaceChildren();
  for (const item of job.items) {
    const row = add(items, 'article', undefined, 'fragment');
    add(row, 'h3', item.title);
    if (item.error) {
      add(row, 'p', item.error, 'error');
    } else {
      add(row, 'p', ['已入库全文', item.encoders.length && '向量 ' + item.encoders.join('、'),
        item.graph_ready && '图谱就绪'].filter(Boolean).join(' · '), 'muted');
      for (const notice of item.notices) add(row, 'p', notice, 'muted');
    }
  }
  if (job.state === 'complete') add(items, 'a', '在知识库中查看').href = '/documents';
}
async function pollJob(id) {
  if (activeJob !== id) return;
  try {
    const job = await api('/api/workspace/imports/' + id);
    if (activeJob !== id) return;
    showJob(job);
    if (job.state !== 'complete') setTimeout(() => pollJob(id), 1200);
    else {
      activeJob = null;
      byId('import-submit').disabled = false;
    }
  } catch (error) {
    if (activeJob !== id) return;
    status('import-status', error.message, true);
    byId('import-result').hidden = false;
    activeJob = null;
    byId('import-submit').disabled = false;
  }
}

function renderSearch(result) {
  const metrics = byId('search-summary');
  const list = byId('search-results');
  metrics.replaceChildren();
  list.replaceChildren();
  for (const [key, row] of Object.entries(result.channels)) {
    const box = add(metrics, 'div', undefined, 'metric');
    add(box, 'h3', channelNames[key]);
    add(box, 'p', row.count + ' 条 · ' + channelStates[row.status], 'muted');
    if (row.elapsed_ms) add(box, 'p', row.elapsed_ms + ' ms', 'muted');
  }
  status('search-status', '返回 ' + result.hits.length + ' 条 · 知识库版本 ' + result.snapshot);
  if (!result.hits.length) add(list, 'p', '没有命中证据。', 'muted');
  for (const row of result.hits) {
    const card = add(list, 'article', undefined, 'card hit');
    const title = add(card, 'div', undefined, 'split-title');
    add(title, 'h2', row.title);
    action(title, '查看原文', () => {
      const box = detail(row.title);
      add(box, 'p', row.version + ' · ' + kinds[row.kind], 'muted');
      showOfficial(box, row);
      showFragment(box, row.anchor);
    });
    const rankings = Object.entries(row.ranks).map(([key, rank]) => channelNames[key] + ' #' + rank);
    add(card, 'p', [row.anchor.locator, row.version, kinds[row.kind], ...rankings].join(' · '), 'muted');
    add(card, 'p', row.anchor.text.slice(0, 230) + (row.anchor.text.length > 230 ? '…' : ''), 'preview');
  }
}

async function consultSource(source) {
  const box = detail(source.title);
  try {
    const data = await api('/api/consultations/' + consultThread + '/sources/' + source.id);
    add(box, 'p', data.version + ' · ' + kinds[data.kind], 'muted');
    showOfficial(box, data);
    showFragment(box, data.anchor);
  } catch (error) { add(box, 'p', error.message, 'error'); }
}
function updateContractSummary(id) {
  const names = selectedOptions(id).map(item => item.dataset.title);
  status(id + '-summary', names.length ? '已选定 ' + names.join('、')
    : (id === 'consult-contracts' ? '未选择合同' : '未选择追加合同'));
}
function updateSupplementContracts() {
  for (const box of byId('consult-add-contracts').querySelectorAll('input')) {
    box.disabled = consultContracts.includes(box.value);
    if (box.disabled) box.checked = true;
  }
  updateContractSummary('consult-add-contracts');
}
function updateConsultControls() {
  const supplement = consultStatus === 'clarification' || consultCanContinue;
  const blocked = consultWorking || (consultStatus !== 'new' && !supplement);
  const input = byId('message');
  input.disabled = byId('consult-submit').disabled = blocked;
  input.required = consultStatus === 'new';
  input.placeholder = supplement ? '补充相关事实、材料摘录或想优先核实的问题。' : '描述发生了什么，以及你想了解的问题。';
  byId('message-label').textContent = supplement ? '补充证据或说明' : '你的问题';
  byId('consult-submit').textContent = supplement ? '补充后继续' : '提交问题';
  byId('consult-submit').hidden = consultStatus === 'ended' || (consultStatus === 'complete' && !supplement);
  byId('consult-options').hidden = consultStatus !== 'new';
  byId('consult-supplement').hidden = !supplement;
  byId('consult-focus-field').hidden = !consultCanContinue || (byId('consult-focus').options?.length ?? 0) < 2;
  for (const id of ['consult-file', 'consult-focus', 'consult-refresh-contracts', 'consult-end', 'consult-reset']) {
    byId(id).disabled = consultWorking;
  }
  for (const id of ['consult-contracts', 'consult-add-contracts']) {
    for (const box of byId(id).querySelectorAll('input')) box.disabled = consultWorking || consultContracts.includes(box.value);
  }
  byId('consult-end').hidden = !['clarification', 'complete'].includes(consultStatus);
  byId('consult-reset').hidden = consultStatus === 'new';
}

function formatAmountYuan(value) {
  return Number(value).toLocaleString('zh-CN', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + ' 元';
}
function primaryCalcMetric(calc) {
  const results = calc?.results || {};
  if (results.total_yuan !== undefined) return formatAmountYuan(results.total_yuan);
  if (results.protected_interest_yuan !== undefined) return formatAmountYuan(results.protected_interest_yuan);
  if (results.effective_fee_yuan !== undefined) return formatAmountYuan(results.effective_fee_yuan);
  if (results.deadline_date) return results.deadline_date + (results.expired ? '（已届满）' : '（剩余 ' + results.remaining_days + ' 天）');
  return '';
}
function renderCalculations(parent, calculations) {
  if (!Array.isArray(calculations) || !calculations.length) return;
  const grid = add(parent, 'div', undefined, 'calc-summary');
  for (const calc of calculations) {
    const card = add(grid, 'div', undefined, 'calc-card');
    const head = add(card, 'div', undefined, 'calc-card-head');
    add(head, 'strong', calc.title || '精确测算');
    const metric = primaryCalcMetric(calc);
    if (metric) add(card, 'div', metric, 'calc-amount');
    if (calc.formula) add(card, 'p', '计算公式：' + calc.formula);
    if (calc.summary) add(card, 'p', calc.summary);
    if (Array.isArray(calc.statute_refs) && calc.statute_refs.length) {
      add(card, 'div', '依据：' + calc.statute_refs.join('、'), 'calc-refs');
    }
  }
}
function inferCounselorDraftActions(data) {
  const haystack = [
    ...(data.claims || []).map(c => c.text || ''),
    data.report_markdown || '',
    ...(data.calculations || []).map(c => c.tool || ''),
  ].join('\n');
  if (/劳动合同|违法解除|辞退|解雇|离职|赔偿金|calc_labor_compensation/.test(haystack)) {
    return [
      {docType: 'labor_arbitration', label: '一键起草《劳动仲裁申请书》'},
      {docType: 'negotiation_outline', label: '生成协商谈判方案'},
    ];
  }
  if (/借款|欠款|货款|违约|股权|逾期利息|calc_overdue_interest/.test(haystack)) {
    return [
      {docType: 'lawyer_letter', label: '一键起草《催告函 / 律师函》'},
      {docType: 'civil_complaint', label: '一键起草《民事起诉状》'},
    ];
  }
  return [
    {docType: 'civil_complaint', label: '一键起草《民事起诉状》'},
    {docType: 'lawyer_letter', label: '一键起草《催告函 / 律师函》'},
  ];
}
async function openDraftModal(docType) {
  const box = detail('法律文书草稿');
  const note = add(box, 'p', '正在结合当前已核验结论与计算结果生成文书草稿…', 'muted');
  try {
    const draft = await api('/api/tools/draft-document', {doc_type: docType, thread_id: consultThread});
    byId('detail-title').textContent = draft.title;
    box.replaceChildren();
    const toolbar = add(box, 'div', undefined, 'report-toolbar');
    add(toolbar, 'span', draft.generated_by === 'llm' ? 'AI 顾问润色 · 已核验约束' : '标准结构化模板', 'mode-badge');
    const btns = add(toolbar, 'div', undefined, 'buttons');
    const copyBtn = action(btns, '复制文书', async () => {
      await copyText(draft.markdown);
      copyBtn.textContent = '已复制';
    });
    action(btns, '导出 .md', () => downloadMarkdown(draft.title + '.md', draft.markdown));
    if (draft.disclaimer) add(box, 'p', draft.disclaimer, 'muted');
    const preview = add(box, 'div', undefined, 'advisory-report');
    renderMarkdown(preview, draft.markdown, [], () => {});
  } catch (error) {
    note.textContent = error.message;
    note.className = 'error';
  }
}

function renderConsult(data) {
  setConsultStage('', false);
  consultThread = data.thread_id;
  consultInterrupt = data.status === 'clarification' ? data.interrupt_id : null;
  consultTurn = data.turn || 1;
  consultStatus = data.status;
  consultContracts = data.contracts || [];
  consultCanContinue = data.status === 'complete' && Boolean(data.can_continue);
  sessionStorage.setItem('legal-consult', consultThread);
  const box = byId('consult-answer');
  box.replaceChildren();
  box.hidden = false;
  updateSupplementContracts();
  const focus = byId('consult-focus');
  focus.replaceChildren();
  if (consultCanContinue && data.gaps.length) {
    add(focus, 'option', data.gap_kinds ? '所有待补充事项' : '所有待补充证据项').value = '';
    for (const gap of data.gaps) add(focus, 'option', gap).value = gap;
  }
  updateConsultControls();
  if (data.needs_contract && ['clarification', 'complete'].includes(consultStatus)) {
    const notice = add(box, 'p', '这轮没有关联具体合同。请在「追加已入库合同」勾选要分析的合同，再点击「补充后继续」。');
    action(notice, '选择合同', () => byId('consult-add-contracts').querySelector('input:not(:disabled)')?.focus(), 'link-button');
  } else if (data.needs_contract && consultStatus === 'ended') {
    add(box, 'p', '本轮未关联具体合同。', 'muted');
  } else if (consultContracts.length && consultStatus !== 'running') {
    const choices = [...byId('consult-contracts').querySelectorAll('input'), ...byId('consult-add-contracts').querySelectorAll('input')];
    const names = new Map(choices.map(box => [box.value, box.dataset.title]));
    add(box, 'p', '本轮已关联 ' + consultContracts.map(id => names.get(id) || id).join('、'), 'muted');
  }
  if (consultStatus === 'clarification') {
    add(box, 'h2', '请补充信息');
    for (const question of data.questions) add(box, 'p', question);
    return;
  }
  if (data.status === 'running') {
    add(box, 'p', '咨询正在处理。');
    const thread = consultThread;
    setTimeout(async () => {
      if (consultThread !== thread) return;
      try {
        const next = await api('/api/consultations/' + thread);
        if (consultThread === thread) renderConsult(next);
      } catch (error) {
        if (consultThread === thread) status('consult-status', error.message, true);
      }
    }, 2000);
  } else if (data.mode) {
    const modeLabels = {answer: '咨询答复', partial: '部分争点答复', source_only: '可查阅的材料'};
    add(box, 'h2', modeLabels[data.mode]);
    const sources = new Map(data.sources.map((item, index) => [item.id, {item, index: index + 1}]));
    const sourceList = [...sources.values()];
    function ref(parent, entry, inline = false) {
      const label = inline ? '[' + entry.index + ']' : '[' + entry.index + '] ' + entry.item.locator;
      const btn = action(parent, label, () => consultSource(entry.item), inline ? 'ref ref-inline' : 'ref');
      if (inline) btn.setAttribute('title', entry.item.title + ' · ' + entry.item.locator);
    }
    function renderClaim(parent, claim) {
      const node = add(parent, 'p', claim.text, claim.verbatim ? 'preview' : 'consult-claim');
      if (claim.assumptions.length) add(node, 'span', ' 前提：' + claim.assumptions.join('、'), 'muted');
      for (const id of claim.evidence_ids) if (sources.has(id)) ref(node, sources.get(id));
    }
    if (data.report_markdown) {
      const toolbar = add(box, 'div', undefined, 'report-toolbar');
      add(toolbar, 'span', modeLabels[data.mode] + ' · 法律顾问意见书', 'mode-badge');
      const btns = add(toolbar, 'div', undefined, 'buttons');
      const copyBtn = action(btns, '复制意见书', async () => {
        await copyText(data.report_markdown, 'consult-status');
        copyBtn.textContent = '已复制';
      });
      action(btns, '导出 .md', () => downloadMarkdown('法律顾问意见书.md', data.report_markdown));
    }
    if (Array.isArray(data.calculations) && data.calculations.length) {
      renderCalculations(box, data.calculations);
    }
    let claimTarget = box;
    if (data.report_markdown) {
      const reportBox = add(box, 'div', undefined, 'advisory-report');
      renderMarkdown(reportBox, data.report_markdown, sourceList, ref);
      const actionsBar = add(box, 'div', undefined, 'counselor-actions');
      add(actionsBar, 'span', '顾问下一步维权行动', 'counselor-actions-title');
      const actionBtns = add(actionsBar, 'div', undefined, 'buttons');
      for (const act of inferCounselorDraftActions(data)) {
        action(actionBtns, act.label, () => openDraftModal(act.docType), 'button accent');
      }
      const toolsLink = add(actionBtns, 'a', '打开计算器与完整文书台', 'button neutral');
      toolsLink.href = '/tools';
      if (data.claims.length) {
        claimTarget = add(box, 'details', undefined, 'verified-claims');
        add(claimTarget, 'summary', '查看逐条核验依据（' + data.claims.length + ' 条）');
      }
    }
    const shown = new Set();
    for (const section of data.sections || []) {
      const claims = data.claims.filter(claim => section.issue_ids.includes(claim.issue_id) && !shown.has(claim.id));
      if (!claims.length) continue;
      const block = add(claimTarget, 'section', '', 'consult-section');
      add(block, 'h3', section.title);
      for (const claim of claims) {
        renderClaim(block, claim);
        shown.add(claim.id);
      }
    }
    for (const claim of data.claims) if (!shown.has(claim.id)) renderClaim(claimTarget, claim);
    if (!data.claims.length) for (const entry of sourceList) ref(box, entry);
    for (const notice of data.notices || []) add(box, 'p', notice, 'muted');
    for (const kind of ['facts', 'evidence']) {
      const gaps = data.gaps.filter(gap => (data.gap_kinds?.[gap] || 'evidence') === kind);
      if (!gaps.length) continue;
      add(box, 'p', kind === 'facts' ? '待确认事实' : '待补充证据');
      const ul = add(box, 'ul');
      for (const gap of gaps) {
        const item = add(ul, 'li', gap);
        const detail = data.gap_details?.[gap];
        if (consultCanContinue) {
          const label = kind === 'facts' ? '补充事实' :
            detail?.startsWith('已有草稿') || detail?.startsWith('依据已通过') ? '继续核对' : '补充证据';
          action(item, label, () => {
            focus.value = gap;
            byId('message').focus();
          }, 'link-button').setAttribute('aria-label', label + '「' + gap + '」');
        }
        if (detail) add(item, 'p', detail, 'muted');
      }
    }
    add(box, 'p', data.disclaimer, 'muted');
  }
  if (consultStatus === 'ended') add(box, 'p', '本次咨询已结束。', 'muted');
}
function resetConsult() {
  setConsultStage('', false);
  consultThread = consultInterrupt = null;
  consultTurn = 1;
  consultStatus = 'new';
  consultCanContinue = false;
  consultContracts = [];
  sessionStorage.removeItem('legal-consult');
  byId('consult-answer').hidden = true;
  byId('message').value = '';
  byId('consult-file').value = '';
  for (const id of ['consult-contracts', 'consult-add-contracts']) {
    for (const box of byId(id).querySelectorAll('input')) box.checked = false;
  }
  updateSupplementContracts();
  updateConsultControls();
  updateContractSummary('consult-contracts');
  status('consult-status', '');
}

function bindPage() {
  if (page === 'documents') {
    byId('catalog-form').onsubmit = event => {
      event.preventDefault();
      catalogFilters = {q: byId('catalog-query').value, kind: byId('catalog-kind').value};
      catalogOffset = 0;
      loadCatalog();
    };
    byId('catalog-prev').onclick = () => { catalogOffset = Math.max(0, catalogOffset - 20); loadCatalog(); };
    byId('catalog-next').onclick = () => { catalogOffset += 20; loadCatalog(); };
  } else if (page === 'ingest') {
    document.querySelectorAll('[data-import]').forEach(item => item.onclick = () => changeImportMode(item.dataset.import));
    byId('json-files').onchange = () => status('json-summary', '已选择 ' + byId('json-files').files.length + ' 个文件');
    byId('import-kind').onchange = () => {
      const kind = byId('import-kind').value;
      byId('official-fields').hidden = kind === 'contract';
      byId('effective-field').hidden = byId('expiry-field').hidden = kind !== 'statute';
    };
    byId('text-file').onchange = async () => {
      const file = byId('text-file').files[0];
      if (!file) return;
      const text = file.size <= 720000 ? await file.text() : null;
      if (text !== null && text.length <= 180000) byId('import-body').value = text;
      else {
        byId('import-result').hidden = false;
        status('import-status', '文本文件过大，请拆分后导入。', true);
      }
    };
    byId('download-template').onclick = () => {
      const doc = {document_id: 'import-example', title: '设备采购合同示例', version: 'v1', kind: 'contract',
        anchors: [{locator: '第一条 交付', text: '乙方应在收到订单后十个工作日内交付。', page: 1}]};
      const url = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], {type: 'application/json'}));
      const link = document.createElement('a');
      link.href = url;
      link.download = 'document-template.json';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    byId('import-form').onsubmit = async event => {
      event.preventDefault();
      if (activeJob) return;
      const button = byId('import-submit');
      button.disabled = true;
      byId('import-result').hidden = false;
      byId('import-items').replaceChildren();
      byId('import-progress').value = 0;
      status('import-status', '正在校验文件…');
      const token = account.token;
      try {
        const documents = importMode === 'json' ? await readJsonFiles() : [makeDocument()];
        if (token !== account.token) return;
        const job = await api('/api/workspace/imports', {documents, text_only: byId('import-text-only').checked,
          with_graph: byId('import-graph').checked, allow_cloud: byId('import-cloud').checked});
        if (token !== account.token) return;
        activeJob = job.id;
        sessionStorage.setItem('legal-import', job.id);
        showJob(job);
        await pollJob(job.id);
      } catch (error) {
        if (token === account.token) {
          status('import-status', error.message, true);
          button.disabled = false;
        }
      }
    };
  } else if (page === 'retrieval') {
    function graphOptions() {
      const graphOnly = byId('search-mode').value === 'graph';
      byId('graph-controls').hidden = !graphOnly;
      byId('graph-role-field').hidden = byId('search-template').value !== 'obligation';
      byId('search-query').required = !graphOnly || byId('search-template').value === 'auto';
    }
    byId('search-mode').onchange = byId('search-template').onchange = graphOptions;
    graphOptions();
    byId('search-form').onsubmit = async event => {
      event.preventDefault();
      byId('search-summary').replaceChildren();
      byId('search-results').replaceChildren();
      byId('search-submit').disabled = true;
      status('search-status', '正在检索…');
      const token = account.token;
      try {
        const term = byId('search-query').value.trim();
        const mode = byId('search-mode').value;
        const template = byId('search-template').value;
        const query = term || (mode === 'graph' && template !== 'auto'
          ? byId('search-template').selectedOptions[0].textContent : '');
        if (!query) throw new Error('请输入检索词');
        const data = await api('/api/workspace/retrieval', {query,
          kind: byId('search-kind').value || null, mode, ...(mode === 'hybrid' ? {limit: 15} : {}),
          exact_ref: byId('search-exact').value.trim() || null, contracts: selectValues('search-contracts'),
          graph_template: mode === 'graph' ? template : 'auto',
          graph_role: mode === 'graph' && template === 'obligation' ? (byId('search-role').value || null) : null,
          include_graph: byId('search-graph').checked, allow_cloud_embedding: byId('search-cloud').checked});
        if (token === account.token) renderSearch(data);
      } catch (error) { if (token === account.token) status('search-status', error.message, true); }
      finally { byId('search-submit').disabled = false; }
    };
  } else if (page === 'tools') {
    function setCalcTool(tool) {
      activeCalcTool = tool;
      for (const btn of byId('calc-tabs').children || []) {
        const active = btn.dataset?.calcTool === tool;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      }
      byId('calc-panel-labor').hidden = tool !== 'labor_compensation';
      byId('calc-panel-interest').hidden = tool !== 'overdue_interest';
      byId('calc-panel-fee').hidden = tool !== 'litigation_fee';
      byId('calc-panel-deadline').hidden = tool !== 'legal_deadline';
      status('calc-status', '');
    }
    function setDocType(docType) {
      activeDocType = docType;
      for (const btn of byId('draft-templates').children || []) {
        const active = btn.dataset?.docType === docType;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', String(active));
      }
    }
    byId('calc-tabs').onclick = event => {
      const btn = event?.target?.closest?.('[data-calc-tool]') || (event?.target?.dataset?.calcTool ? event.target : null);
      if (btn?.dataset?.calcTool) setCalcTool(btn.dataset.calcTool);
    };
    byId('draft-templates').onclick = event => {
      const btn = event?.target?.closest?.('[data-doc-type]') || (event?.target?.dataset?.docType ? event.target : null);
      if (btn?.dataset?.docType) setDocType(btn.dataset.docType);
    };
    byId('calc-form').onsubmit = async event => {
      event.preventDefault();
      const button = byId('calc-submit');
      button.disabled = true;
      status('calc-status', '正在精确测算…');
      try {
        const body = {tool: activeCalcTool};
        if (activeCalcTool === 'labor_compensation') {
          body.monthly_salary = Number(byId('calc-salary').value);
          body.years = Number(byId('calc-years').value || 0);
          body.months = Number(byId('calc-months').value || 0);
          body.mode = byId('calc-labor-mode').value;
          const avg = byId('calc-avg-salary').value.trim();
          if (avg) body.local_avg_salary = Number(avg);
        } else if (activeCalcTool === 'overdue_interest') {
          body.principal = Number(byId('calc-principal').value);
          body.days = Number(byId('calc-days').value);
          const rate = byId('calc-rate').value.trim();
          if (rate) body.annual_rate_pct = Number(rate);
          body.lpr_pct = Number(byId('calc-lpr').value || 3.1);
        } else if (activeCalcTool === 'litigation_fee') {
          body.amount_yuan = Number(byId('calc-amount').value);
          body.simplified = byId('calc-simplified').checked;
        } else {
          body.event_date = byId('calc-event-date').value;
          body.deadline_type = byId('calc-deadline-type').value;
          const refDate = byId('calc-as-of').value;
          if (refDate) body.as_of = refDate;
        }
        const calc = await api('/api/tools/calculate', body);
        const out = byId('calc-output');
        out.replaceChildren();
        out.hidden = false;
        renderCalculations(out, [calc]);
        status('calc-status', '测算完成。');
      } catch (error) {
        status('calc-status', error.message, true);
      } finally {
        button.disabled = false;
      }
    };
    byId('draft-form').onsubmit = async event => {
      event.preventDefault();
      const button = byId('draft-submit');
      button.disabled = true;
      status('draft-status', '正在起草法律文书…');
      try {
        const amountRaw = byId('draft-amount').value.trim();
        const threadRaw = byId('draft-thread').value.trim();
        const draft = await api('/api/tools/draft-document', {
          doc_type: activeDocType,
          applicant: byId('draft-applicant').value.trim(),
          respondent: byId('draft-respondent').value.trim(),
          facts: byId('draft-facts').value.trim(),
          requests: byId('draft-requests').value.trim(),
          ...(amountRaw ? {amount_yuan: Number(amountRaw)} : {}),
          ...(threadRaw ? {thread_id: threadRaw} : {}),
          use_llm: byId('draft-use-llm').checked,
        });
        lastDraftMarkdown = draft.markdown;
        lastDraftTitle = draft.title;
        byId('draft-badge').textContent = draft.generated_by === 'llm' ? 'AI 顾问润色 · 已核验约束' : '标准结构化模板';
        byId('draft-disclaimer').textContent = draft.disclaimer;
        const preview = byId('draft-preview');
        preview.replaceChildren();
        renderMarkdown(preview, draft.markdown, [], () => {});
        byId('draft-output').hidden = false;
        status('draft-status', '文书草稿已生成。');
      } catch (error) {
        status('draft-status', error.message, true);
      } finally {
        button.disabled = false;
      }
    };
    byId('draft-copy').onclick = () => copyText(lastDraftMarkdown, 'draft-status');
    byId('draft-download').onclick = () => downloadMarkdown(lastDraftTitle + '.md', lastDraftMarkdown);
  } else if (page === 'consultation') {
    byId('consult-examples').onclick = event => {
      const target = event?.target?.closest?.('[data-example]') || (event?.target?.dataset?.example ? event.target : null);
      const text = target?.dataset?.example;
      if (!text || consultWorking || byId('message').disabled) return;
      byId('message').value = text;
      byId('message').focus();
    };
    byId('consult-reset').onclick = resetConsult;
    for (const id of ['consult-contracts', 'consult-add-contracts']) {
      byId(id).onchange = () => updateContractSummary(id);
    }
    byId('consult-refresh-contracts').onclick = () => fillContracts('consult-add-contracts');
    byId('consult-file').onchange = async () => {
      const file = byId('consult-file').files[0];
      if (!file) return;
      const thread = consultThread;
      const turn = consultTurn;
      try {
        if (!/\.(txt|md)$/i.test(file.name) || file.size > 16000) throw new Error('请选择不超过 4,000 字的 TXT 或 Markdown 文件。');
        const text = (await file.text()).trim();
        if (thread !== consultThread || turn !== consultTurn || consultWorking) return;
        const input = byId('message');
        const combined = [input.value.trim(), text].filter(Boolean).join('\n\n');
        if (!text) throw new Error('文件中没有可读取的文字。');
        if (combined.length > 4000) throw new Error('补充说明和文件文字合计超过 4,000 字，请缩短后重试。');
        input.value = combined;
        status('consult-status', '已读取文件，可在编辑框核对后提交。');
        input.focus();
      } catch (error) { status('consult-status', error.message, true); }
      finally { byId('consult-file').value = ''; }
    };
    byId('consult-end').onclick = async () => {
      if (!consultThread || consultWorking) return;
      const token = account.token;
      consultWorking = true;
      updateConsultControls();
      try {
        const data = await api('/api/consultations/' + consultThread + '/end', {turn: consultTurn}, token);
        if (token !== account.token) return;
        renderConsult(data);
        byId('message').value = '';
        status('consult-status', '');
      } catch (error) { if (token === account.token) status('consult-status', error.message, true); }
      finally { consultWorking = false; updateConsultControls(); }
    };
    byId('consult').onsubmit = async event => {
      event.preventDefault();
      if (consultWorking || byId('message').disabled) return;
      const message = byId('message').value.trim();
      let chosen;
      try { chosen = selectValues(consultThread ? 'consult-add-contracts' : 'consult-contracts'); }
      catch (error) { return status('consult-status', error.message, true); }
      const focus = consultCanContinue ? byId('consult-focus').value : '';
      if (!(message || (consultThread && chosen.length) || focus)) return status('consult-status', '请填写问题、补充证据、选择本轮重点或关联材料。', true);
      consultWorking = true;
      updateConsultControls();
      status('consult-status', '正在检索并核对证据…');
      setConsultStage('已受理咨询，正在检索法规、案例与合同依据…', true);
      const token = account.token;
      try {
        let data;
        if (consultInterrupt) {
          data = await api('/api/consultations/' + consultThread + '/resume', {
            reply: message, interrupt_id: consultInterrupt, ...(chosen.length ? {contracts: chosen} : {}),
          });
        } else if (consultCanContinue) {
          data = await api('/api/consultations/' + consultThread + '/continue', {reply: message, focus, contracts: chosen, turn: consultTurn});
        } else if (typeof window !== 'undefined' && typeof ReadableStream !== 'undefined' && typeof TextDecoder !== 'undefined') {
          let streamBuffer = '';
          let streamBody = null;
          let streamRenderedAt = 0;
          data = await streamConsultation('/api/consultations/stream', {
            question: message, contracts: chosen, allow_cloud_embedding: byId('consult-cloud').checked,
          }, label => {
            if (token === account.token) {
              status('consult-status', label);
              setConsultStage(label, true);
            }
          }, token, delta => {
            if (token !== account.token || !delta) return;
            streamBuffer += delta;
            if (!streamBody) {
              const box = byId('consult-answer');
              box.replaceChildren();
              box.hidden = false;
              const draftWrap = add(box, 'div', undefined, 'stream-draft');
              const bar = add(draftWrap, 'div', undefined, 'report-toolbar');
              add(bar, 'span', '正在实时撰写法律顾问意见书 · 完成后自动核验防幻觉', 'mode-badge');
              streamBody = add(draftWrap, 'div', undefined, 'advisory-report stream-body');
              add(draftWrap, 'span', '', 'stream-cursor');
            }
            const now = Date.now();
            if (streamRenderedAt === 0 || now - streamRenderedAt >= 60) {
              streamRenderedAt = now;
              streamBody.replaceChildren();
              renderMarkdown(streamBody, streamBuffer, [], () => {});
            }
          });
        } else {
          data = await api('/api/consultations', {question: message, contracts: chosen,
            allow_cloud_embedding: byId('consult-cloud').checked});
        }
        if (token !== account.token) return;
        renderConsult(data);
        byId('message').value = '';
        status('consult-status', '');
      } catch (error) { if (token === account.token) status('consult-status', error.message, true); }
      finally {
        setConsultStage('', false);
        consultWorking = false;
        updateConsultControls();
        if (!byId('message').disabled && consultStatus !== 'new' && token === account.token) byId('message').focus();
      }
    };
  }
}

document.querySelector('[data-page=' + page + ']').hidden = false;
document.querySelector('[data-nav=' + page + ']').setAttribute('aria-current', 'page');
byId('path-label').textContent = pages[page];
document.title = pages[page] + ' · 法律资料工作台';
bindPage();
(async () => {
  if (account.token) {
    try {
      const info = await api('/api/workspace/session');
      account.name = info.principal;
    } catch {
      account.token = '';
      sessionStorage.removeItem('legal-access');
    }
  }
  updateAccount();
  await refreshPage();
})();
