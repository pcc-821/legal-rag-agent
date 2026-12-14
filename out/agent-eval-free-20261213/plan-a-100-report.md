# 咨询百题（`consultations-100`）README 方案 A（¥0 免费模型）全量评估报告

- **评估时间**：2026-12-13 至 2026-12-14（含 56/100 断点续跑补齐）
- **评估对象**：[`data/benchmarks/consultations-100.jsonl`](file:///d:/projects/legal-rag/data/benchmarks/consultations-100.jsonl)（共 100 题，知识库快照 `323`）
- **模型配置（README 方案 A，API 成本 ¥0）**：
  - `light` / `answer` / `audit` / `advisory`：`siliconflow:Qwen/Qwen3-8B`（`answer_thinking=False`）
  - `judge`：`siliconflow:deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`
  - `embed`：`local:qwen3-embedding:4b`（本地 Ollama）
  - `reranker`：`False`（禁用付费 Cross-Encoder 重排）
- **盲评裁判**：`siliconflow:deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`（¥0 免费，100/100 全部一次通过 1–5 分有效性校验，零降级）
- **原始结果文件**：
  - 逐题明细：[`plan-a-100.jsonl`](file:///d:/projects/legal-rag/out/agent-eval-free-20261213/plan-a-100.jsonl)
  - 汇总指标：[`plan-a-100-summary.json`](file:///d:/projects/legal-rag/out/agent-eval-free-20261213/plan-a-100-summary.json)
  - 合规与幻觉审计：[`plan-a-100-audit.json`](file:///d:/projects/legal-rag/out/agent-eval-free-20261213/plan-a-100-audit.json)
  - 5 维盲评明细：[`plan-a-100-quality.json`](file:///d:/projects/legal-rag/out/agent-eval-free-20261213/plan-a-100-quality.json)

---

## 一、核心对比总览（同题百题配对：历史基线 vs 当前方案 A）

| 指标 | 历史基线（Baseline） | 当前方案 A（Plan A） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 有效完成题数（`ok / n`） | 100 / 100 | **100 / 100** | — |
| 完整答复率（`answer` 模式） | 4 / 100（4.0%） | **61 / 100（61.0%）** | **+57.0 pp（15.25×）** |
| 部分答复率（`partial` 模式） | 82 / 100（82.0%） | **28 / 100（28.0%）** | -54.0 pp |
| 仅法源降级率（`source_only` 模式） | 14 / 100（14.0%） | **11 / 100（11.0%）** | -3.0 pp |
| 有实质答复率（`any_replies = answer + partial`） | 86 / 100（86.0%） | **89 / 100（89.0%）** | +3.0 pp |
| 检索金标命中（`gold_hit`） | 71 / 100（71.0%） | **85 / 100（85.0%）** | **+14.0 pp** |
| 引用金标命中（`cited_gold`） | 56 / 100（56.0%） | **64 / 100（64.0%）** | **+8.0 pp** |
| 顾问级报告生成（`report_generated`） | 0 / 100 | **88 / 100（88.0%）** | 新增能力（含 61 `answer` + 27 `partial`） |
| 端到端耗时 P50 | 309,923.2 ms（309.9s） | **203,110.3 ms（203.1s）** | **-34.5%（快 106.8s）** |
| 端到端耗时 P95 | 450,705.6 ms（450.7s） | **354,001.0 ms（354.0s）** | **-21.5%（快 96.7s）** |

---

## 二、5 维盲评质量对比（Baseline = A vs Plan A = B）

由免费推理模型 `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` 在隐藏模型身份的条件下对 100 道配对样本（均附带参考法条与人工评审要点）进行盲评：

- **胜负统计（`n = 100`）**：
  - **方案 A 胜出（B 胜）**：**88 / 100（88.0%）**
  - **平局（tie）**：**9 / 100（9.0%）**
  - **历史基线胜出（A 胜）**：**3 / 100（3.0%）**——`L1526`、`L0355`、`L1120` 均因当前方案 A 退化为 `source_only` 且未生成报告（`report_chars = 0`）而失分。

| 评估维度（1–5 分） | 历史基线均分（A） | 当前方案 A 均分（B） | 净提升 |
| :--- | :---: | :---: | :---: |
| **准确性（accuracy）** | 2.63 | **3.97** | **+1.34** |
| **完整性（completeness）** | 2.60 | **3.99** | **+1.39** |
| **引用保真度（citation_fidelity）** | 2.96 | **4.02** | **+1.06** |
| **清晰度（clarity）** | 2.74 | **3.98** | **+1.24** |
| **可操作性（actionability）** | 2.50 | **3.86** | **+1.36** |

---

## 三、确定性合规与反幻觉审计

基于 [`plan-a-100-audit.json`](file:///d:/projects/legal-rag/out/agent-eval-free-20261213/plan-a-100-audit.json) 对全部 100 题输出进行静态规则扫描：

1. **红线合规零违规**：
   - 报告引用已废止法律（`repealed_laws_in_report`）：**0 / 100**
   - 表格/标题解析异常（`table_heading_bugs`）：**0 / 100**
   - 未经核验的案号幻觉（`unverified_case_numbers`）：**0 / 100**
2. **顾问报告结构与自适应详略**：
   - 共生成 **88** 份顾问式报告（平均长度 **1,212 字符**）。
   - **简洁规则类报告**：**67** 份，平均 **916 字符**（避免一般法条咨询冗长铺陈）。
   - **完整争议意见书**：**21** 份，平均 **2,154 字符**。
   - **类案检索增强命中（`case_enriched`）**：**19 / 100**（已通过主题相关性与相似度阈值过滤跨领域噪声）。
   - **确定性算例触发（`calculations_triggered`）**：**0 / 100**（`consultations-100` 以一般规则咨询为主）。
3. **非完整答复归因（`non_answer_count = 39`，含 `28 partial + 11 source_only`）**：
   - **证据不足 / 候选材料无法闭环验证**：**17** 次
   - **免费端模型暂不可用 / 熔断冷却**：证据审查模型 **7** 次、答复模型 **1** 次（统计中出现 `model_error.ReadTimeout: 24`、`model_fallback.answer.temporary: 8`、`model_fallback.answer.cooldown: 8`、`model_fallback.audit.cooldown: 8`）
   - **Judge 未放行 / 引用复核未全通过**：`Judge未放行` **5** 次、`引用复核未全通过` **5** 次（合计 `judge_fail_total = 38`，触发 8B 裁判非法格式/空返回兜底重试）

---

## 四、各阶段耗时分布与性能瓶颈（P50）

全量 100 题总挂钟耗时 `3,426.7s`（断点后 `44` 题 `workers=3`），单题文本模型平均调用 **7.5 次**（平均规划子议题 **1.38 个**）。

| 阶段 / 组件 | P50 耗时 | 占比与诊断 |
| :--- | :---: | :--- |
| `workflow.judge` / `model.judge` | **66.8s / 69.7s** | **第一大延迟瓶颈**：`DeepSeek-R1-0528-Qwen3-8B` 思维链推理耗时高且出现 `38` 次结构化输出兜底（`model_fallback.judge.invalid_output: 38`）。 |
| `workflow.verify` / `model.audit` | **31.2s / 31.2s** | 逐句核验与修复声明（`audit.unconfirmed_repair_claims: 27`）。 |
| `workflow.answer` / `model.answer` | **26.7s / 27.8s** | `Qwen3-8B` 生成要点式取证答复；含 8 次临时错误/冷却兜底。 |
| `model.advisory` | **19.6s** | 分流至 3 段式简洁规则模板后，耗时保持在 20s 内。 |
| `workflow.query` / `model.triage` | **16.1s / 16.1s** | **高稳定性**：100 题仅 `1` 次分诊兜底（`triage_fail_total = 1`）。 |
| `model.coverage` | **15.7s** | 缺口检测补充调用（覆盖修复点 `15` 次）。 |
| `model.queue.local` | **11.1s** | 本地模型/队列排队等待。 |
| `retrieval.vector`（含本地 `qwen3-embedding:4b` `2.9s` + pgvector `0.24s`） | **3.0s** | 本地向量化与数据库检索仅占总耗时 ~1.5%。 |
| `retrieval.bm25` | **0.08s** | 内存/磁盘倒排缓存命中（`bm25.cache_hit: 241`），检索本身极快。 |

---

## 五、结论与后续优化方向

1. **方案 A（¥0 免费栈）已具备强可用性**：在零 API 费用前提下，百题完整答复率由 **4% 提升至 61%**，检索金标命中率由 **71% 提升至 85%**，盲评 5 维度均分全面从 `2.50–2.96` 跃升至 **`3.86–4.02`**，并对历史基线取得 **88 胜 9 平 3 负**，且 **废止法条 / 案号幻觉 / 表格错乱全部为 0**。
2. **剩余核心短板**：
   - **最大耗时与稳定性瓶颈在 `judge`（P50 69.7s、`judge_fail_total = 38`）**：`DeepSeek-R1-0528-Qwen3-8B` 占整链路超过 1/3 的时间并导致多次 `ReadTimeout`（24 次）与冷却降级。
   - **若对时延和通过率有更高要求**：建议按 [`README.md`](file:///d:/projects/legal-rag/README.md) 的 **方案 B（高质量付费配置）** 优先替换 `judge` / `answer` / `audit` 为更快、更稳的高配模型（并启用 `Qwen3-Reranker-4B`），或在不改免费栈的前提下针对 `judge` 输入裁剪与提示词精简做专项优化，降低超时与重试。
