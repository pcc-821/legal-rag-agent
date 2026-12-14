# 中文法律咨询 Agent（Legal Counselor RAG Workbench）

基于 **LangGraph + PostgreSQL (pgvector + PostgresSaver) + Jieba/BM25 + Neo4j（可选）+ MCP** 构建的中国大陆法律咨询与办案工作台。系统坚持**先查证后作答、逐条声明可溯源、确定性金额零估算、私密合同严格权限隔离**，并提供从**提问分诊 → 混合检索 → 证据审查 → 顾问意见书 → 一键法律文书起草**的完整闭环体验。

---

## 一、系统整体架构

### 1.1 端到端业务与推理流水线

```mermaid
flowchart TD
    UI["Web 工作台 5 大页面\n(/documents · /ingest · /retrieval · /consultation · /tools)"] --> API["FastAPI + SSE 进度流\n(api.py · workspace.py)"]
    MCP["外部客户端 / Agent\n(stdio JSON-RPC 2.0 · mcp_server.py)"] --> Tools["确定性计算器 / 混合检索\n(legal_tools.py · case_search.py)"]

    API -->|"提问 / 补充 / 合同权限校验"| Triage["统一分诊与规划\n[LIGHT: query+plan / clarify]"]
    Triage -->|"需补充关键事实"| Interrupt["暂停澄清 (PostgresSaver Interrupt)"]
    Interrupt -->|"用户补充后恢复"| Triage

    Triage -->|"制定 1-6 项检索任务"| Route["检索路由 route"]
    Route --> BM25["关键词检索\nJieba 倒排 BM25\n(bm25_cache.py)"]
    Route --> Vec["向量语义检索\nOllama qwen3-embedding:4b\n+ pgvector HNSW + Doc2Query"]
    Route --> Graph["合同图谱检索\nNeo4j 只读模板\n(contract_graph.py)"]

    BM25 & Vec & Graph --> Merge["多路融合与关联增强\n加权融合 + 司法解释联动 (statute_links.py)\n+ 法规交叉引用补检 + 可选 Reranker"]
    Merge --> Judge["证据审查与效力过滤\n[JUDGE: 时效 / 地域 / 冲突 / 充分性]"]
    Judge -->|"证据不足且有轮次"| Rewrite["改写检索条件 rewrite"]
    Rewrite --> Route

    Judge -->|"通过审查"| Answer["循证结论合成\n[ANSWER: 逐声明绑定 evidence_id]"]
    Answer --> Verify["独立引用复核与覆盖检查\n[AUDIT: supported 校验 + 漏点修复]"]

    Verify --> Enrich["后处理与顾问增强\n1. 确定性法律计算器 (2N / 利息 / 诉讼费 / 时效)\n2. 高相关指导性案例补充 (case_search.py)\n3. 法律顾问意见书合成 [ADVISORY] + 防幻觉守卫"]
    Enrich --> Output["结构化意见书 + 逐条核验抽屉\n+ 一键起草仲裁书 / 起诉状 / 律师函 (document_drafting.py)"]
```

### 1.2 核心代码目录与模块职责

| 模块路径 | 职责说明 |
|---|---|
| `src/legal_agent/workflow.py` | LangGraph 状态机核心编排、领域 Skill 注入、定性裁决、引用修复与 `sanitize_advisory_report` 防幻觉/废止旧法守卫 |
| `src/legal_agent/models.py` | 多提供方统一模型调度（智谱 / 硅基流动 / DeepSeek / Ollama）、流式聚合、Schema 归一化与容错、429 冷却与本机兜底 |
| `src/legal_agent/retrieval.py` | 混合检索核心：BM25 + pgvector HNSW 加权融合、法条号重排、同法交叉引用优先补检、`statute_links` 联动、HyDE 扩展与 Reranker |
| `src/legal_agent/store.py` | PostgreSQL + pgvector 存储层，维护版本快照、`HNSW ef_search=200`、私有合同权限过滤与线程归属验证 |
| `src/legal_agent/bm25_cache.py` | 倒排索引加速器 `_FastBM25` 及磁盘缓存（`.gz`），冷启动直接加载预建索引 |
| `src/legal_agent/case_search.py` | 最高法公开指导案例混合检索引擎（`qwen3-embedding` 语义 + 去泛词词法 + 相关性门槛过滤弱相关跨领域案例） |
| `src/legal_agent/legal_tools.py` | `Decimal` 确定性法律计算器：违法解除赔偿金 (`2N`/`N+1`/`N`)、民间借贷逾期利息与 4 倍 LPR 上限、诉讼费分段累进、法定时效 |
| `src/legal_agent/document_drafting.py` | 一键法律文书起草引擎（《劳动仲裁申请书》《民事起诉状》《律师函/催告函》《协商谈判方案》），严格隐私占位与防幻觉校验 |
| `src/legal_agent/statute_links.py` | 主法律与 413 部最高法司法解释映射关系表 |
| `src/legal_agent/enrichment.py` | 离线知识库增强：法条编章节层级抽取 + 本机 Ollama Doc2Query 口语问法生成 |
| `src/legal_agent/case_import.py` | 最高人民法院指导性案例官网增量爬取、三段式锚点切分与法条提取 |
| `src/legal_agent/mcp_server.py` | 零依赖 `MCP 2024-11-05` 标准 `stdio` JSON-RPC 2.0 服务端（暴露计算器、类案检索与法条检索工具） |
| `src/legal_agent/api.py` / `workspace.py` | FastAPI 服务端、`/api/consultations/stream` SSE 流式推送、`/api/tools/*` 计算与文书接口、工作台管理接口 |
| `src/legal_agent/index.html` / `workspace.css` / `workspace.js` | 零 `innerHTML` 安全渲染的律所级工作台前端（含 5 大功能页面与实时进展条） |
| `src/legal_agent/skills/*/SKILL.md` | 全覆盖 12 大高频法律领域 SOP、办案事实清单与结构化顾问意见书蓝图（含通用规则精简分流，覆盖劳动/合同/侵权/家事/公司商事/房产相邻/刑事/知产/行政/民诉等） |

---

## 二、Agent 模型角色分工详解

系统采用**按阶段拆分的异构模型路由架构**，每个角色均可独立绑定提供方（`zhipu` / `siliconflow` / `deepseek`）与模型名：

| 角色名 | 环境变量 | 承担阶段与核心任务 | 输出协议与特性 |
|---|---|---|---|
| **轻量调度 (`LIGHT`)** | `LIGHT_PROVIDER` / `LIGHT_MODEL` | 统一分诊 (`triage`: 意图识别 + 任务拆分)、问题改写 (`rewrite`)、图谱模板选择 (`route`)、Text2Cypher | 严格 JSON Schema；调用频次最高，要求低延迟、JSON 稳定性强 |
| **结论合成 (`ANSWER`)** | `ANSWER_PROVIDER` / `ANSWER_MODEL` | 基于审查通过的法条/合同/案例原文合成法律结论与修复 (`answer` / `repair`) | JSON Schema；每条 `claim` 强制绑定精确 `evidence_id` |
| **证据审查 (`JUDGE`)** | `JUDGE_PROVIDER` / `JUDGE_MODEL` | 逐项评估候选证据对争点的充分性、时效效力、适用地域与冲突 (`judge`) | 严格 JSON；决定是否打回重检、追问事实或放行作答，最吃推理严谨度 |
| **引用复核 (`AUDIT`)** | `AUDIT_PROVIDER` / `AUDIT_MODEL` | 对草稿声明与引用原文做独立二次核验 (`audit`) 及必答要点覆盖检查 (`coverage`) | 严格 JSON；防止张冠李戴与关键分支遗漏 |
| **顾问意见 (`ADVISORY`)** | `ADVISORY_PROVIDER` / `ADVISORY_MODEL` | 结合领域 Skill 蓝图、确定性计算结果与核验依据，撰写多段落结构化 Markdown 意见书，并润色工具箱文书 | 流式自由文本 + `sanitize_advisory_report` 后置防幻觉拦截 |
| **假想法条 (`HYDE`)** | `ENABLE_HYDE_RETRIEVAL` / `HYDE_*` | 可选：将口语化提问翻译为专业法学关键词与假想条文表述，缩小语义鸿沟（超时 12s 自动无缝降级） | 结构化 JSON，带内存 LRU 缓存 |
| **二次重排 (`RERANKER`)** | `ENABLE_STATUTE_RERANKER` / `RERANKER_MODEL` | 可选：Cross-Encoder（`Qwen/Qwen3-Reranker-4B`）对前 36 条初排法条精排 | `/rerank` 接口，显著拉升 Top-1 / Top-5 命中率 |
| **向量嵌入 (`EMBED`)** | `PRIMARY_EMBED_PROVIDER` / `OLLAMA_EMBED_MODEL` / `SILICONFLOW_EMBED_MODEL` | 本地 Ollama `qwen3-embedding:4b`（MRL 1024 维 + 指令前缀，常驻 `keep_alive=15m` + LRU 缓存）；开启云端勾选后支持硅基兜底 | 离线零费用、响应 ~20–80ms |
| **本机兜底 (`OLLAMA_*`)** | `OLLAMA_EXTRACT_MODEL` / `OLLAMA_FALLBACK_MODEL` | 离线合同图谱实体抽取（`qwen3:8b`）；当云端遭遇 HTTP 429/5xx/超时/JSON 解析失败时按队列并发自动在本机兜底 | 支持结构化输出；受 `OLLAMA_MAX_CONCURRENCY` 保护 |

---

## 三、模型配置方案（免费版 vs 高质量付费版）

> **选型提示**：在免费模型实测中，智谱 `glm-4.7-flash` 高频返回 `HTTP 429 (1305 访问量过大)` 导致频繁触发 60 秒冷却并回退单线程本地 Ollama；而硅基流动免费模型 `Qwen/Qwen3-8B` + `DeepSeek-R1-0528-Qwen3-8B`（配合本轮优化的 `TriagePlan` 容错与类案门槛）可实现全流程云端免费跑通。

### 方案 A：零成本纯免费方案（¥0，个人学习 / 测试 / 轻量使用）

全链路使用 **硅基流动免费推理模型 + 本地 Ollama 向量与兜底**，单问 API 费用 **¥0**：

```dotenv
# ===== 方案 A：零成本纯免费方案（¥0）=====
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_API_KEY=填写你的硅基流动Key
SILICONFLOW_STRICT_SCHEMA=false

LIGHT_PROVIDER=siliconflow
LIGHT_MODEL=Qwen/Qwen3-8B
ANSWER_PROVIDER=siliconflow
ANSWER_MODEL=Qwen/Qwen3-8B
ANSWER_THINKING=false

JUDGE_PROVIDER=siliconflow
JUDGE_MODEL=deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
JUDGE_TEMPERATURE=0
JUDGE_TIMEOUT=90
JUDGE_THINKING_BUDGET=512

AUDIT_PROVIDER=siliconflow
AUDIT_MODEL=Qwen/Qwen3-8B
ADVISORY_PROVIDER=siliconflow
ADVISORY_MODEL=Qwen/Qwen3-8B
ADVISORY_TIMEOUT=90

# 开启顾问增强与本地 Qwen3 向量（关闭付费二次重排）
ENABLE_UNIFIED_TRIAGE=true
ENABLE_ADVISORY_REPORT=true
ENABLE_LEGAL_CALCULATOR=true
ENABLE_CASE_ENRICHMENT=true
ENABLE_STATUTE_RERANKER=false

# 本地 Ollama 向量与限流兜底
OLLAMA_URL=http://localhost:11434
OLLAMA_KEEP_ALIVE=15m
OLLAMA_EMBED_MODEL=qwen3-embedding:4b
OLLAMA_EXTRACT_MODEL=qwen3:8b
OLLAMA_FALLBACK_MODEL=qwen3:8b
PRIMARY_EMBED_PROVIDER=local
EMBED_DIMENSIONS=1024
```

### 方案 B：高质量生产付费方案（低延迟 + 高严谨度，推荐上线）

结合高性价比大模型与 `Qwen3-Reranker-4B` Cross-Encoder 重排，千题检索与百题咨询准确率最佳；**只需配置 DeepSeek 官方 Key 或硅基流动余额即可**：

```dotenv
# ===== 方案 B：高质量生产方案（低延迟 + 最高质量）=====
# 方式 B1（推荐）：全链路使用 DeepSeek 官方 API（deepseek-chat / deepseek-reasoner）
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_API_KEY=填写你的DeepSeek官方Key

LIGHT_PROVIDER=deepseek
LIGHT_MODEL=deepseek-chat
ANSWER_PROVIDER=deepseek
ANSWER_MODEL=deepseek-chat
JUDGE_PROVIDER=deepseek
JUDGE_MODEL=deepseek-chat
JUDGE_TIMEOUT=60
AUDIT_PROVIDER=deepseek
AUDIT_MODEL=deepseek-chat
ADVISORY_PROVIDER=deepseek
ADVISORY_MODEL=deepseek-chat
ADVISORY_TIMEOUT=90

# 方式 B2（替代）：硅基流动 72B + DeepSeek-V3 + Qwen3-Reranker-4B
# LIGHT_PROVIDER=siliconflow / LIGHT_MODEL=Qwen/Qwen3-8B
# ANSWER_PROVIDER=siliconflow / ANSWER_MODEL=Qwen/Qwen2.5-72B-Instruct
# JUDGE_PROVIDER=siliconflow / JUDGE_MODEL=Qwen/Qwen2.5-72B-Instruct
# AUDIT_PROVIDER=siliconflow / AUDIT_MODEL=Qwen/Qwen2.5-72B-Instruct
# ADVISORY_PROVIDER=siliconflow / ADVISORY_MODEL=deepseek-ai/DeepSeek-V3

# 开启全套检索与顾问能力（含 Cross-Encoder 重排与可选 HyDE）
ENABLE_UNIFIED_TRIAGE=true
ENABLE_ADVISORY_REPORT=true
ENABLE_LEGAL_CALCULATOR=true
ENABLE_CASE_ENRICHMENT=true
ENABLE_STATUTE_RERANKER=true
RERANKER_MODEL=Qwen/Qwen3-Reranker-4B
RERANKER_TOP_K=36
RERANKER_TIMEOUT=15
# 开启 HyDE 假想法条扩展以匹配 B1+HyDE 百题实测配置（约 +¥0.005/问）
ENABLE_HYDE_RETRIEVAL=true
HYDE_PROVIDER=deepseek
HYDE_MODEL=deepseek-chat
HYDE_TIMEOUT=15

OLLAMA_URL=http://localhost:11434
OLLAMA_KEEP_ALIVE=15m
OLLAMA_EMBED_MODEL=qwen3-embedding:4b
PRIMARY_EMBED_PROVIDER=local
EMBED_DIMENSIONS=1024
```

---

## 四、实测性能与质量参考

| 维度 | 方案配置 | 关键实测指标 |
|---|---|---|
| **千题法规检索（200 题均匀抽样）** | 本地 `qwen3-embedding:4b` + BM25 融合 + 层级/Doc2Query + 司法解释联动 | **Recall@15 = 75.08%**，**Recall@5 = 60.08%**，检索 P50 = **623 ms**（¥0） |
| **千题法规检索（开启 Cross-Encoder 重排）** | 同上 + `Qwen/Qwen3-Reranker-4B` (Top-36) | **Recall@15 = 80.73%**，**Recall@12 = 79.03%**，**Recall@5 = 68.34%** |
| **百题咨询全量（免费方案 A vs 历史基线）** | `Qwen/Qwen3-8B` + `DeepSeek-R1-0528-Qwen3-8B` + 本地 `qwen3-embedding:4b`（¥0） | 完整答复 **61%**（基线 4%），检索金标 **85%**（基线 71%），P50 **203.1s**（基线 309.9s），免费 5 维盲评 **88 胜 9 平 3 负**（均分 3.86–4.02） |
| **百题咨询全量（付费方案 B1 + HyDE）** | 全链路 `deepseek:deepseek-chat` + `Qwen/Qwen3-Reranker-4B`（百题含盲评实付 ¥5.80） | P50 **25.6s**（比基线快 **12.1×**、比 A 快 **7.9×**），引用金标 **76%**，实质答复 **95%**，顾问报告 **94%**，零结构化失败；`deepseek-chat` 盲评胜方案 A **92 胜 2 平 6 负**（均分 **4.12–4.50/5.0**），零未核验案号 |

---

## 五、快速启动与日常运维

### 5.1 初始化环境与数据库

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
Copy-Item .env.example .env
# 生成工作台访问密钥并填入 .env 的 API_TOKENS={"demo":"<TOKEN>"}
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"

# 启动 PostgreSQL (pgvector) 与 Neo4j（可选）
docker compose up -d postgres neo4j

# 拉取本地向量与抽取/兜底模型
ollama pull qwen3-embedding:4b
ollama pull qwen3:8b

# 初始化表结构与基础示例语料
.\.venv\Scripts\legal-agent.exe init-db
.\.venv\Scripts\legal-agent.exe ingest examples/civil-code.json
.\.venv\Scripts\legal-agent.exe ingest examples/guiding-case-249.json
.\.venv\Scripts\legal-agent.exe ingest examples/demo-contract.json --graph
```

### 5.2 启动 Web 工作台与页面功能

```powershell
.\.venv\Scripts\python.exe -m uvicorn legal_agent.api:app --host 127.0.0.1 --port 8000
```

### 5.2.1 Docker 一键编排部署（推荐服务器 / 团队分发）

项目已内置 [`Dockerfile`](Dockerfile) 与 [`compose.yaml`](compose.yaml)，填写 `.env`（API Key 与 `API_TOKENS`）后即可一键拉起 `postgres + app`：

```powershell
# 构建并启动应用与 PostgreSQL（如需合同图谱可追加 neo4j）
# 国内网络若直连 Docker Hub / PyPI 超时，可先设置环境变量：
# $env:DOCKER_BASE_IMAGE="m.daocloud.io/docker.io/library/python:3.12-slim"; $env:PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
docker compose up -d --build app

# 首次部署初始化数据库表结构
docker compose exec app legal-agent init-db

# 查看实时日志（容器默认通过 host.docker.internal:11434 访问宿主机 Ollama；
# Linux/Windows/macOS 如需自定义宿主机 Ollama 地址，可设置 DOCKER_OLLAMA_URL）
docker compose logs -f app
```

打开 `http://127.0.0.1:8000` 并填写 `.env` 中设置的访问密钥，包含 5 个核心功能页与 `/docs` OpenAPI 文档：

| 路径 | 页面名称 | 核心功能 |
|---|---|---|
| `/documents` | **知识库** | 分页浏览法规、官方指导案例与私有合同，查看原文片段、效力区间与索引状态 |
| `/ingest` | **文档入库** | 支持 JSON/JSONL 批量导入或纯文本智能条款切分入库，并按需构建向量与合同图谱 |
| `/retrieval` | **检索验证** | 独立验证混合检索、BM25、向量与合同图谱各通道命中排名及原文溯源 |
| `/consultation` | **法律咨询** | 典型场景速填、SSE 实时进度条、多轮澄清/追加合同、结构化顾问意见书、确定性测算卡、一键起草文书弹窗 |
| `/tools` | **办案工具箱** | 四合一确定性法律计算器（2N 赔偿/逾期利息/诉讼费/法定时效）+ 四类高频法律文书一键起草与 `.md` 导出 |

### 5.3 常用 CLI 维护与 MCP 服务

```powershell
# 1. 同步最高人民法院指导性案例并向量化入库
.\.venv\Scripts\legal-agent.exe sync-guiding-cases

# 2. 为存量法规补充编章节层级与本地 Doc2Query 口语问法
.\.venv\Scripts\legal-agent.exe enrich-statutes --core-only --doc-queries

# 3. 使用最新本地嵌入模型（如 qwen3-embedding:4b）断点续跑重建向量与 BM25 索引
.\.venv\Scripts\legal-agent.exe reindex-vectors --encoder local
.\.venv\Scripts\legal-agent.exe build-bm25

# 4. 启动标准 stdio MCP Server（供外部 AI 客户端调用计算器/类案/法条检索）
.\.venv\Scripts\legal-agent.exe mcp-server
```

---

## 六、自动化测试与权限边界

```powershell
# Python 单元测试与 API 集成测试
.\.venv\Scripts\python.exe -m pytest -q

# 前端工作台零依赖状态机与渲染测试
node --test tests/test_workspace.mjs
```

- **私有合同严格隔离**：网页或 CLI 导入的合同强制绑定 `owner` 账号；仅在勾选授权并显式关联当前咨询时才进入检索与模型视野。通过 `legal-agent revoke-contract <id> --owner <owner>` 撤权后，原咨询回看、引用原文查看及一键起草文书都会立即隐藏并拦截已撤权内容。
- **防幻觉硬约束**：所有裁判案号必须在核验来源中真实存在，禁止输出未核实的已废止旧法名称与未授权法条号；文书草稿中未提供的当事人身份、住所地、账号等隐私字段统一保留 `[待填写：...]` 占位符。
