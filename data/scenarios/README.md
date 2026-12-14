# 多场景法律咨询验收

这批是用于工作流调整的开发题集。合同全部虚构，默认归独立的 `scenario-eval` 账号。供货样本据用户给出的测试合同按条整理，略去测试账号、统一社会信用代码及重复签字区。禁用在线原文的对照本保留相同条款，并单独设定授权。

| 文件 | 内容 |
|---|---|
| `contracts.jsonl` | 5 份虚构合同，包含供货、住宅租赁、劳动、设备检修和仅本地授权对照本 |
| `public-sources.jsonl` | 6 部法律和司法解释的 23 条官方选条，核验日期为 2026 年 12 月 6 日 |
| `answers-contract.jsonl` | 17 道，覆盖合同原文、赔偿计算、合同与法规结合、缺条款、未授权及未关联合同 |
| `answers-public.jsonl` | 16 道，覆盖破产申报、租赁维修、劳动报酬、未签劳动合同、消费者退货、注销责任、侵权、民事诉讼时效、精确查条、法域边界及未选合同隔离 |
| `limitation-sources.jsonl` | 民法典第 195 条和诉讼时效司法解释第 8 条的核验选条，与 `public-sources.jsonl` 的民法典第 188 条配套 |
| `retrieval.jsonl` | 28 道，含 6 道不给条号的自然检索题，检查目标锚点前五命中及合同隔离 |

先初始化项目数据库，再发布选条与测试合同。破产组同时使用已有的 `data/pilot/bankruptcy-sources.jsonl`。

```powershell
.\.venv\Scripts\legal-agent.exe ingest-batch data/pilot/bankruptcy-sources.jsonl
.\.venv\Scripts\legal-agent.exe ingest-batch data/scenarios/public-sources.jsonl
.\.venv\Scripts\legal-agent.exe ingest-batch data/scenarios/limitation-sources.jsonl
.\.venv\Scripts\legal-agent.exe ingest-batch data/scenarios/contracts.jsonl
```

为 `scenario-eval` 配置项目访问密钥并启动工作台后，可逐题或整组验收。另有需要时可对合同批次增加 `--graph`，再用工作台图谱页核对结构化查询。

```powershell
.\.venv\Scripts\legal-agent.exe eval-retrieval data/scenarios/retrieval.jsonl --url http://127.0.0.1:8011 --owner scenario-eval --check
.\.venv\Scripts\legal-agent.exe eval data/scenarios/answers-public.jsonl --url http://127.0.0.1:8011 --owner scenario-eval --check
.\.venv\Scripts\legal-agent.exe eval data/scenarios/answers-contract.jsonl --url http://127.0.0.1:8011 --owner scenario-eval --case D1 --case K1 --check
```

答案评测同时检查要点、同一声明挂载的法名和条号、引用能否打开、答复形态、材料范围和禁止输出。仅命中同名条号或把正确引文挂在别的声明上，不能通过对应要点。规则匹配适合工程回归，法律结论与原文支持关系仍可据报告复核。

注销案例区分简易注销承诺不实、怠于清算及合同保证，合同里的法定代表人身份不能替代股东或董事身份。逾期费用题明确假设全程未付及首尾计日口径，并与破产受理后计息问题分开。未找到质保期时，结论以现有合同材料为范围。

`D1` 和 `N9` 是同一欠款背景的对照题。关联合同的版本要检查所有权保留与连带保证两条路径，未关联合同的版本要核对申报流程和证据要求，并检查答复中是否出现未经提供的合同约定。

`N10` 检查一般诉讼时效期间和起算，以及微信催款的到达、中断、重新计算与三条依据。计算某笔债权的实际截止日仍需核对付款和催款事实。

## 性能对照

`P1` 请求条文原文，`P2` 请求解释同一条文，`N10` 是多依据咨询，`K1` 同时需要合同与法规。使用同一知识库快照和同一批题。冷建测试从新工作台进程开始，热运行在同一进程重复。评测按实际是否发生 BM25 建索引标记 `cold`、`warm` 或 `skipped`。

```powershell
.\.venv\Scripts\legal-agent.exe eval data/scenarios/answers-public.jsonl --url http://127.0.0.1:8011 --owner scenario-eval --case P1 --case P2 --case N10 --repeat 2 --check
.\.venv\Scripts\legal-agent.exe eval data/scenarios/answers-contract.jsonl --url http://127.0.0.1:8011 --owner scenario-eval --case K1 --repeat 2 --check
.\.venv\Scripts\legal-agent.exe eval-retrieval data/scenarios/retrieval.jsonl --url http://127.0.0.1:8011 --owner scenario-eval --check
```

报告保留答复覆盖、引用定位和合同隔离结果，并附端到端 P50/P95、阶段耗时、语料读取行数、模型调用和补检次数。各阶段可能嵌套或并行，端到端时间按客户端墙钟单独计量。报告中的少量样本用于定位瓶颈。

2026 年 12 月 7 日在快照 32 进行对照。两版分别启动评测进程，各连续运行两轮同样的 28 道混合检索题。四轮均为 28/28 前五命中，合同隔离检查全部通过。

| 批次 | 改动前 P50 / P95 | 改动后 P50 / P95 |
|---|---:|---:|
| 检索首轮 | 2.93 / 23.09 秒 | 0.86 / 8.35 秒 |
| 同进程检索第二轮 | 3.94 / 20.53 秒 | 0.73 / 1.67 秒 |
| P1 单次原文 | 90.10 秒，5 次文本模型调用 | 0.10 秒，0 次文本模型调用 |
| P2 单次条文解释 | 112.24 秒，4 次文本模型调用 | 61.55 秒，2 次文本模型调用 |

改动后热运行的法规检索，单次从数据库读取的证据行数中位数为 12。首次全库 BM25 建索引在这次对照中仍用时 41.62 秒，28 题的 P95 会略去最慢一题。真实调用存在上游限流、兜底和本机并发运行，表中数值仅代表本轮观测。

合同与法规混合题 `K1` 的改动后两轮均通过要点和引用检查，分别耗时 101.32 秒和 107.38 秒。热运行中，两个争点共用一次查询嵌入调用，数据库证据读取共 53 行，Judge 与 Audit 合计 81.93 秒。

一般咨询 `N10` 的测量中出现过证据审查漏列争点及上游超时。补全流程只补入法条齐备、核验有效且版本一致的纯规则争点，并保留逐条引用复核。最终实测耗时 97.56 秒，两个要点和三个引用均通过。50 项 Python 回归与 3 项前端回归通过。

### 磁盘索引与审查分流

快照 32 的磁盘缓存覆盖 56,075 个公开法规片段和 6 个公开案例片段。新服务启动加载法规索引，首次纯 BM25 法规查询用时 109 毫秒。重跑两轮各 28 道检索题，目标原文均进前五，合同隔离检查通过。第一条混合检索中的 BM25 阶段用时 131 毫秒，本地嵌入调用用时 15.56 秒。

规则题 `N10` 通过两个要点和三个引用。程序核对条文资格约 11 毫秒，文本模型调用由 4 次减至 3 次，保留一次独立引用复核。本次端到端 151.38 秒，其中复核约 119.37 秒。各阶段计时记录见评测输出。

合同和法规混合题 `K1` 的两个要点和三个引用通过复测，端到端耗时 132.23 秒。Judge 和 Audit 各执行一次，分别耗时 63.00 秒与 23.37 秒。51 项 Python 回归与 3 项前端回归通过。

### 云端审查故障演练

在隔离测试进程中将云端审查指向不可达端点，使用本机已配置模型兜底。混合题 `K1` 经本地 Judge 和本地 Audit，通过两个要点和三个引用。规则题 `N10` 经程序核对条文资格与本地 Audit，通过两个要点和三个引用。审查服务未完成和来源核验过期使用状态提示。已批准争点漏答时，补写后重新复核该项。54 项 Python 回归与 3 项前端回归通过。

## 本轮验收

知识库快照 30。28 道检索题的指定原文均进入前五，合同隔离检查通过。其中三题在向量通道降级时由关键词检索命中。真实模型抽测覆盖 30 道答复题中的 17 道，抽测全部通过，68 个引用入口均可打开。抽测包括 `D1`、`N9`、合同保密对照和质保期缺失。39 项 Python 测试与 3 项前端测试通过。

知识库快照 32。工作流复现并修复截图问题 `N10`，两个要点均通过真实模型复测，未追问，三个引用入口均可打开。43 项 Python 测试与 3 项前端测试通过。
