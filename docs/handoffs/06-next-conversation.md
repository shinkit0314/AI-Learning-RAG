# 阶段 6 · 答案质量评估交接草稿

## 启动条件与 Git 状态

以[完整路线图](../DEVELOPMENT_ROADMAP.md)为准。阶段 5.4 已于 2026-12-07 通过人工验收，合并由 [#36](https://github.com/shinkit0314/AI-Learning-RAG/issues/36)
跟踪。5.4 合入最新 `develop` 后启动阶段 6。预留分支为 `codex/answer-evaluation`。

2026-12-07 核对时，仓库远端为 `shinkit0314/AI-Learning-RAG`。阶段 5.4 托管工作树
`C:/Users/shinkit/.codex/worktrees/hybrid-retrieval/AI-Learning-RAG` 位于 `codex/retrieval-reranking`。
HEAD、其基点和远端 `develop` 均为 5.3 的合并提交 `f169642`。5.4 的代码和文档仍在本地工作树，
远端尚无 5.4 分支和 PR。原项目目录 `D:/github/AI-Learning-RAG` 存放实验报告及另一工作树的本地改动。

## 已确认的检索设置

- 日常查询和阶段 6 答案评测默认使用精确向量 Top-5。基线沿用 600 字符切分上限、Qwen 默认查询指令
  和固定 v1.0.0 检索材料。
- 正式 PDF 问答提供默认关闭的开关。显式开启后，取向量 Top-50，用本地
  `Qwen/Qwen3-Reranker-0.6B` 重排，取前 5 条生成答案并保留 PDF 来源。阶段 6 的答案评测可使用
  两条路径对照同一问题。正式入口形式、失败处理和交付安排随接入设计确认。
- 真实对照中，Recall@3 从 0.9511 提升到 0.9733，Recall@5 持平。系统设计题的两处遗漏均进入候选，
  重排后仍在前五之外。本机串行每题额外耗时中位数为 627.60 毫秒。此结果来自 15 道正式题和
  3 道诊断题，可作为新一轮答案评测的对照起点。详见[阶段 5.4 设计](../design/05-04-retrieval-reranking.md)。

## 已完成验证

- Ruff 格式和静态检查通过，pytest 331 项通过，默认测试跳过 1 项显式 PostgreSQL 集成模块。
- #35 使用真实 PostgreSQL/pgvector 和 Qwen 模型跑完整对照，另验证缺模型的失败报告。用户已确认
  #35 人工验收和 5.4 阶段总验收。正式报告和原文回查记录位于原项目的 `output/stage54/20261130-real-reranking`，
  故障报告位于 `output/stage54/20261130-missing-checkpoint`。
- [#32](https://github.com/shinkit0314/AI-Learning-RAG/issues/32)、
  [#33](https://github.com/shinkit0314/AI-Learning-RAG/issues/33)、
  [#34](https://github.com/shinkit0314/AI-Learning-RAG/issues/34)、
  [#35](https://github.com/shinkit0314/AI-Learning-RAG/issues/35) 均已关闭且看板为 Done。
  #36 开放且为 In Progress，验收记录和交接已勾选。2026-12-08 用户授权提交、推送并创建 PR。
  合并后按清单回查 Git、文档和[看板](https://github.com/users/shinkit0314/projects/1/views/2)。

## 接收对话提示

继续 AI-Learning-RAG 阶段 6 的设计。先读 `AGENTS.md`、完整路线图和本交接，再核对实际工作树、
HEAD、远端 `develop` 及 #36。若 5.4 尚未合并，请留在 5.4 跟踪验收和发布。
启动阶段 6 后，先与用户确认最小答案评测集要覆盖的失败情形，确保能区分「检索没有找到证据」与
「证据已找到但答案生成或引用有误」。沿用已确认的默认检索，并将开关设计覆盖正式 PDF 问答的按需
重排。按项目流程逐项确认设计、编码与发布授权。
