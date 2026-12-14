# 合同与劳动争议首批验收语料

本批次包含 3 份法规选条、3 份公开指导案例摘编、2 份虚构合同。配合项目已有 3 份基础示例，覆盖合同履行、租赁价款、书面劳动合同、经济补偿、仲裁时效、新业态劳动关系等主题。案例片段标注为摘要，并保留官方原文链接。

## 来源

- 合同编选条。 [《中华人民共和国民法典》](https://www.court.gov.cn/zixun/xiangqing/233181.html)
- 书面劳动合同、辞职通知、经济补偿及二倍工资。 [《中华人民共和国劳动合同法》](https://www.szgm.gov.cn/szgm/132104/132207/132452/content/post_8481567.html)
- 劳动争议申请仲裁的一般时效及欠付劳动报酬规则。 [《中华人民共和国劳动争议调解仲裁法》](https://rsj.sh.gov.cn/tgjfl_17254/20200617/t0035_1388236.html)
- 合作经营、配送外包、主播经纪三类真实案情。 [指导案例 179 号](https://www.court.gov.cn/shenpan/xiangqing/364631.html) · [指导性案例 237 号](https://www.court.gov.cn/shenpan/xiangqing/450721.html) · [指导性案例 239 号](https://www.court.gov.cn/shenpan/xiangqing/450741.html)

## 验收门槛

- 将 `documents.jsonl` 导入知识库。两份虚构合同默认归 `demo`，CLI 的 `--contract-owner` 可指定其他账号。核验日期记录的是本批来源检查时间。
- `retrieval.jsonl` 的 14 条检索测试要求指定文档与锚点出现在前 5 项。合同隔离案例同时要求范围外合同无命中。报告保留排名、快照和渠道降级状态。
- `answers.jsonl` 的 6 条测试要求答复形态、必要引用、引文可定位、追问次数和固定提示都符合预期。需要回答的题若只返回原文，结论验收失败。答复内容正确性仍须逐条对照正式原文和事实前提。
- 检索和答复两道门槛通过后再扩大语料。请保持验收题文件独立，入库时只选择文档文件。

## 破产供货维权的法规补充

`bankruptcy-sources.jsonl` 包含从官方正文核对的 20 个条文，涵盖申报、计息、所有权保留、保证责任和分配顺位。使用 `legal-agent ingest-batch data/pilot/bankruptcy-sources.jsonl` 将选条发布为新版本。来源核验日期为 2026 年 12 月 5 日。后续更新须重新核对条文和效力，再记录新的核验日期。

[企业破产法](https://xzfy.moj.gov.cn/c/2021-01-06/487747.shtml) · [破产法司法解释（二）修正决定](https://www.court.gov.cn/fabu/xiangqing/282631.html) · [民法典](https://www.court.gov.cn/zixun/xiangqing/233181.html) · [民法典担保制度司法解释](https://www.court.gov.cn/zixun/xiangqing/282721.html)
