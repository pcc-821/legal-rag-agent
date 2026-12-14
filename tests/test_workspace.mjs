import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {createContext, runInContext} from 'node:vm';

async function workspace(replies, token, pathname = '/consultation') {
  const makeElement = tag => ({
    tag, disabled: false, value: '', selectedOptions: [], children: [], handlers: {}, dataset: {}, classList: {toggle() {}},
    get options() { return this.children; },
    append(child) { this.children.push(child); }, replaceChildren() { this.children = []; },
    addEventListener(event, handler) { this.handlers[event] = handler; }, setAttribute() {}, focus() {},
    querySelectorAll(selector) {
      const matches = this.children.filter(child => child.tag === 'input' && (!selector.includes(':checked') || child.checked));
      return [...matches, ...this.children.flatMap(child => child.querySelectorAll(selector))];
    },
  });
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, makeElement());
    return elements.get(id);
  };
  const storage = new Map();
  if (token) storage.set('legal-access', token);
  const timers = [];
  const requests = [];
  const context = createContext({
    location: {pathname},
    document: {getElementById: element, querySelector: makeElement, createElement: makeElement},
    sessionStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key)},
    setTimeout: callback => timers.push(callback),
    fetch: async (path, request) => {
      requests.push({path, body: request.body && JSON.parse(request.body)});
      return {ok: true, json: async () => replies.shift()};
    },
  });
  const script = readFileSync(new URL('../src/legal_agent/workspace.js', import.meta.url), 'utf8');
  await runInContext(script, context);
  runInContext("account.token = 'test-token'", context);

  async function submit(value) {
    assert.equal(element('message').disabled, false);
    assert.equal(element('consult-submit').disabled, false);
    element('message').value = value;
    await element('consult').onsubmit({preventDefault() {}});
  }
  return {element, makeElement, requests, timers, storage, submit};
}

test('structured advice renders only populated sections and keeps the matching citation', async () => {
  const {element, submit} = await workspace([{
    status: 'complete', thread_id: 'labor', mode: 'answer', gaps: [],
    sections: [{title: '解除是否合法', issue_ids: ['I1']}, {title: '类案参考', issue_ids: ['I6']},
      {title: '现在怎么做', issue_ids: ['I4', 'I5']}],
    claims: [{id: 'C1', issue_id: 'I1', text: '核对是否已培训或调岗。', evidence_ids: ['a'], assumptions: []},
      {id: 'C4', issue_id: 'I4', text: '准备劳动仲裁申请。', evidence_ids: ['b'], assumptions: []}],
    sources: [{id: 'a', locator: '第四十条'}, {id: 'b', locator: '第五条'}],
  }]);
  await submit('公司以工作表现不好辞退，怎么做？');
  const sections = element('consult-answer').children.filter(child => child.tag === 'section');
  assert.deepEqual(sections.map(section => section.children[0].textContent), ['解除是否合法', '现在怎么做']);
  assert.equal(sections[0].children[1].children[0].textContent, '[1] 第四十条');
  assert.equal(sections[1].children[1].children[0].textContent, '[2] 第五条');
});

test('facts and supporting authorities have separate prompts while technical notices stay outside both lists', async () => {
  const {element, submit} = await workspace([{
    status: 'complete', thread_id: 'fees', mode: 'source_only', can_continue: true, claims: [], sources: [],
    gaps: ['收费人', '当地标准'], gap_kinds: {'收费人': 'facts', '当地标准': 'evidence'},
    gap_details: {'收费人': '需要补充事实。谁收的费？', '当地标准': '证据不足。需核对当地标准。'},
    notices: ['答复模型暂未完成处理。'],
  }]);
  await submit('业主需要承担二次供水费用吗？');
  const children = element('consult-answer').children;
  const lists = children.filter(child => child.tag === 'ul');
  assert.deepEqual(lists.map(list => list.children[0].children[0].textContent), ['补充事实', '补充证据']);
  assert.ok(children.some(child => child.textContent === '答复模型暂未完成处理。'));
  assert.equal(element('consult-focus').options.length, 3);
});

test('a second clarification received by polling enables input and uses the new interrupt', async () => {
  const {element, requests, timers, submit} = await workspace([
    {status: 'clarification', thread_id: 't1', interrupt_id: 'first', questions: ['公司是否已破产？']},
    {status: 'running', thread_id: 't1'},
    {status: 'clarification', thread_id: 't1', interrupt_id: 'second', questions: ['有哪些债权凭证？']},
    {status: 'complete', thread_id: 't1', mode: 'answer', claims: [], sources: [], gaps: []},
  ]);

  await submit('某超市公司因倒闭拖欠货款10万元，我应如何维权？');
  await submit('还不清楚法院是否已受理破产');
  assert.equal(element('message').disabled, true);
  assert.equal(timers.length, 1);
  await timers.shift()();
  await submit('我有供货合同和签收单');
  assert.deepEqual(requests.slice(1), [
    {path: '/api/consultations/t1/resume', body: {reply: '还不清楚法院是否已受理破产', interrupt_id: 'first'}},
    {path: '/api/consultations/t1', body: undefined},
    {path: '/api/consultations/t1/resume', body: {reply: '我有供货合同和签收单', interrupt_id: 'second'}},
  ]);
  assert.equal(element('message').disabled, true);
  assert.equal(element('consult-submit').disabled, true);
});

test('an incomplete answer accepts a focus, text file and new contract, then can be ended', async () => {
  const first = {status: 'complete', thread_id: 't2', turn: 1, mode: 'source_only', can_continue: true,
    contracts: ['earlier'], claims: [], sources: [], gaps: ['交付凭证', '付款日期'],
    gap_details: {'交付凭证': '证据不足。请提供签收凭证。'}};
  const second = {...first, turn: 2, mode: 'partial', contracts: ['earlier', 'new-contract'], gaps: ['付款日期']};
  const {element, makeElement, requests, storage, submit} = await workspace([
    first, second, {...second, status: 'ended', can_continue: false},
  ]);
  await submit('请核对发货后的付款期限');
  assert.equal(element('consult-supplement').hidden, false);
  assert.equal(element('consult-focus-field').hidden, false);
  assert.equal(element('consult-end').hidden, false);
  assert.ok(element('consult-answer').children.some(child => child.textContent === '待补充证据'));
  assert.equal(element('consult-focus').options[0].textContent, '所有待补充证据项');
  const gap = element('consult-answer').children.flatMap(child => child.children).find(child => child.textContent === '交付凭证');
  assert.equal(gap.children[0].textContent, '补充证据');
  assert.equal(gap.children[1].textContent, '证据不足。请提供签收凭证。');
  gap.children[0].handlers.click();
  assert.equal(element('consult-focus').value, '交付凭证');
  const option = makeElement('input');
  Object.assign(option, {value: 'new-contract', checked: true, dataset: {title: '新合同'}});
  element('consult-add-contracts').append(option);
  element('message').value = '补充交付凭证';
  element('consult-file').files = [{name: '收货说明.txt', size: 100, text: async () => '收货人已签收。'}];
  await element('consult-file').onchange();
  await submit(element('message').value);
  assert.deepEqual(requests[1], {path: '/api/consultations/t2/continue', body: {
    reply: '补充交付凭证\n\n收货人已签收。', focus: '交付凭证', contracts: ['new-contract'], turn: 1,
  }});
  assert.equal(element('message').disabled, false);
  await element('consult-end').onclick();
  assert.deepEqual(requests[2], {path: '/api/consultations/t2/end', body: {turn: 2}});
  assert.equal(storage.get('legal-consult'), 't2');
  assert.equal(element('consult-answer').hidden, false);
  assert.equal(element('message').disabled, true);
  assert.equal(element('consult-end').hidden, true);
  element('consult-reset').onclick();
  assert.equal(storage.has('legal-consult'), false);
  assert.equal(element('message').disabled, false);
});

test('a checked contract reaches the consultation request independently of cloud embedding', async () => {
  const {element, requests, submit} = await workspace([
    {principal: 'demo'}, [{document_id: 'contract-example', title: '超市供货演示合同'}],
    {status: 'complete', thread_id: 't3', mode: 'answer', contracts: ['contract-example'], claims: [], sources: [], gaps: []},
  ], 'test-token');
  const list = element('consult-contracts');
  const box = list.querySelectorAll('input')[0];
  assert.equal(box.checked, false);
  box.checked = true;
  list.onchange();
  assert.equal(element('consult-contracts-summary').textContent, '已选定 超市供货演示合同');
  element('consult-cloud').checked = false;
  const question = '超市被法院受理破产，结合这份合同怎么维权？';
  await submit(question);
  assert.deepEqual(requests.at(-1), {path: '/api/consultations', body: {
    question, contracts: ['contract-example'], allow_cloud_embedding: false,
  }});
  assert.ok(element('consult-answer').children.some(child => child.textContent === '本轮已关联 超市供货演示合同'));
});

test('advisory report renders Markdown headings, blockquotes, tables, clickable inline refs and collapsible verified claims', async () => {
  const {element, submit} = await workspace([{
    status: 'complete', thread_id: 'adv1', mode: 'answer', gaps: [],
    claims: [{id: 'C1', issue_id: 'I1', text: '不能胜任工作须先培训或调岗。', evidence_ids: ['s1'], assumptions: []}],
    sources: [{id: 's1', title: '劳动合同法', version: 'v1', locator: '第四十条'}],
    report_markdown: [
      '## 一、解除合法性分析',
      '',
      '> 经过培训或者调整工作岗位，仍不能胜任工作的 [1]。',
      '',
      '| 要件 | 说明 | 举证责任 |',
      '| :--- | :--- | :--- |',
      '| **考核标准** | 须明确告知 | 用人单位 |',
      '',
      '- **劳动合同**（已保留 ✅）',
    ].join('\n'),
  }]);
  await submit('公司以工作表现不符合要求辞退是否合法？');
  const box = element('consult-answer');
  const report = box.children.find(child => child.className === 'advisory-report');
  assert.ok(report);
  assert.equal(report.children[0].tag, 'h3');
  assert.equal(report.children[1].tag, 'blockquote');
  const inlineRef = report.children[1].children[0].children.find(node => node.className === 'ref ref-inline');
  assert.equal(inlineRef.textContent, '[1]');
  const tableWrap = report.children.find(child => child.className === 'table-wrap');
  assert.ok(tableWrap);
  assert.equal(tableWrap.children[0].tag, 'table');
  const details = box.children.find(child => child.tag === 'details');
  assert.ok(details);
  assert.equal(details.children[0].textContent, '查看逐条核验依据（1 条）');
});

test('consultation renders deterministic calculations, report toolbar and one-click document drafting modal', async () => {
  const {element, requests, submit} = await workspace([
    {
      status: 'complete', thread_id: 'adv-calc', mode: 'answer', gaps: [],
      claims: [{id: 'C1', issue_id: 'I1', text: '违法解除应支付2倍赔偿金。', evidence_ids: ['s1'], assumptions: []}],
      sources: [{id: 's1', title: '劳动合同法', version: '2012', locator: '第八十七条'}],
      calculations: [{
        tool: 'calc_labor_compensation',
        title: '违法解除劳动合同赔偿金（2N）',
        formula: 'N × 月工资 × 2',
        results: {total_yuan: 72000},
        statute_refs: ['《中华人民共和国劳动合同法》第八十七条'],
        summary: '2N 赔偿金 = 72,000.00 元',
      }],
      report_markdown: '## 一、法律定性\n\n> 构成违法解除 [1]。',
    },
    {
      doc_type: 'labor_arbitration',
      title: '劳动人事争议仲裁申请书',
      generated_by: 'template',
      disclaimer: '请核对占位符后提交。',
      markdown: '# 劳动人事争议仲裁申请书\n\n请求支付赔偿金 72,000.00 元。',
    },
  ]);
  await submit('月工资12000元工作2年8个月被违法辞退怎么办？');
  const box = element('consult-answer');
  const toolbar = box.children.find(c => c.className === 'report-toolbar');
  assert.ok(toolbar);
  const calcWrap = box.children.find(c => c.className === 'calc-summary');
  assert.ok(calcWrap);
  assert.equal(calcWrap.children[0].children[1].textContent, '72,000.00 元');
  const actionsBar = box.children.find(c => c.className === 'counselor-actions');
  assert.ok(actionsBar);
  const draftBtn = actionsBar.children[1].children[0];
  assert.equal(draftBtn.textContent, '一键起草《劳动仲裁申请书》');
  element('detail-dialog').showModal = () => { element('detail-dialog').open = true; };
  await draftBtn.handlers.click();
  assert.deepEqual(requests.at(-1), {
    path: '/api/tools/draft-document',
    body: {doc_type: 'labor_arbitration', thread_id: 'adv-calc'},
  });
  assert.equal(element('detail-title').textContent, '劳动人事争议仲裁申请书');
  assert.ok(element('detail-body').children[0].children.some(c => c.className === 'advisory-report'));
});

test('tools page runs deterministic calculator request and renders numeric card', async () => {
  const {element, requests} = await workspace([
    {
      tool: 'calc_litigation_fee',
      title: '财产案件诉讼费计算',
      formula: '超额累进分段费率',
      results: {standard_fee_yuan: 2300, half_fee_yuan: 1150, effective_fee_yuan: 2300},
      statute_refs: ['《诉讼费用交纳办法》第十三条'],
      summary: '普通程序案件受理费 2,300.00 元。',
    },
  ], undefined, '/tools');
  element('calc-tabs').onclick({target: {dataset: {calcTool: 'litigation_fee'}}});
  assert.equal(element('calc-panel-fee').hidden, false);
  assert.equal(element('calc-panel-labor').hidden, true);
  element('calc-amount').value = '100000';
  element('calc-simplified').checked = false;
  await element('calc-form').onsubmit({preventDefault() {}});
  assert.deepEqual(requests.at(-1), {
    path: '/api/tools/calculate',
    body: {tool: 'litigation_fee', amount_yuan: 100000, simplified: false},
  });
  assert.equal(element('calc-output').hidden, false);
  const calcWrap = element('calc-output').children.find(c => c.className === 'calc-summary');
  assert.equal(calcWrap.children[0].children[1].textContent, '2,300.00 元');
});

test('consultation streams SSE token deltas progressively before settling final verified report', async () => {
  const sseChunks = [
    'event: stage\ndata: {"node":"query","label":"正在理解问题并制定检索方案…"}\n\n',
    'event: token\ndata: {"delta":"## 一、核心结论\\n\\n"}\n\n',
    'event: token\ndata: {"delta":"债权人可以依法转让债权 [1]。"}\n\n',
    'event: done\ndata: ' + JSON.stringify({
      status: 'complete', thread_id: 'stream-1', mode: 'answer', gaps: [], disclaimer: '仅供参考',
      claims: [{id: 'C1', issue_id: 'I1', text: '可以转让债权。', evidence_ids: ['s1'], assumptions: []}],
      sources: [{id: 's1', title: '民法典', version: '2020', locator: '第五百四十五条'}],
      report_markdown: '## 一、核心结论\n\n> 可以转让债权 [1]。',
    }) + '\n\n',
  ];
  const makeElement = tag => ({
    tag, disabled: false, value: '', selectedOptions: [], children: [], handlers: {}, dataset: {}, classList: {toggle() {}},
    get options() { return this.children; },
    append(child) { this.children.push(child); }, replaceChildren() { this.children = []; },
    addEventListener(event, handler) { this.handlers[event] = handler; }, setAttribute() {}, focus() {},
    querySelectorAll(selector) {
      const matches = this.children.filter(child => child.tag === 'input' && (!selector.includes(':checked') || child.checked));
      return [...matches, ...this.children.flatMap(child => child.querySelectorAll(selector))];
    },
  });
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, makeElement());
    return elements.get(id);
  };
  const storage = new Map();
  const observedSnapshots = [];
  const encoder = new TextEncoder();
  const context = createContext({
    window: {},
    ReadableStream,
    TextDecoder,
    location: {pathname: '/consultation'},
    document: {getElementById: element, querySelector: makeElement, createElement: makeElement},
    sessionStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key)},
    setTimeout: () => {},
    fetch: async () => ({
      ok: true,
      headers: {get: () => 'text/event-stream'},
      body: {
        getReader() {
          let i = 0;
          return {
            async read() {
              if (i >= sseChunks.length) return {value: undefined, done: true};
              const chunk = sseChunks[i++];
              if (i === 3) observedSnapshots.push(element('consult-answer').children[0]?.className);
              return {value: encoder.encode(chunk), done: false};
            },
          };
        },
      },
    }),
  });
  const script = readFileSync(new URL('../src/legal_agent/workspace.js', import.meta.url), 'utf8');
  await runInContext(script, context);
  runInContext("account.token = 'test-token'", context);
  element('message').value = '债权可以转让吗？';
  await element('consult').onsubmit({preventDefault() {}});

  assert.equal(observedSnapshots[0], 'stream-draft');
  const box = element('consult-answer');
  const report = box.children.find(c => c.className === 'advisory-report');
  assert.ok(report);
  assert.equal(report.children[1].tag, 'blockquote');
  assert.equal(element('consult-stage').hidden, true);
});
