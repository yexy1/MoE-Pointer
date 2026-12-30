# `research_agent` — 反例证伪驱动的科研综述与专利查新 Agent

[返回项目主页](../../README.md) · [课程综合报告](../../report.md) · [查新综述报告](../agent产生的相关进展综述.md) · [检索与反例筛选日志 (`queries.md`)](queries.md)

---

## 1. 设计核心：从一个可以被证伪的想法开始

如果直接宣称“用强化学习调度两级无人机配送”或“把混合专家（MoE）加进路径规划网络”是创新，查新 Agent 会立即指出直接反例：[`CN113283827A`](https://patents.google.com/patent/CN113283827A/zh) 早已公开两阶段 DRL 无人机物流规划，`MVMoE`（ICML 2024）与种子论文 `MoE-Pointer`（KDD 2026）早已将 MoE 引入路由解码，[`CN109032177B`](https://patents.google.com/patent/CN109032177B/zh) 早已公开低电量切换中继站补能。

本模块参考 **NTU《机器学习（2026 春）》HW2（AI Agent as an AI Engineer：Context Engineering + Harness Engineering）** 构建，将**反例证伪（Falsification）**、**零幻觉引文护栏（`CitationGuardrail`）**与**杭州 20 天（4,400 单）实测违约代价复算**闭环耦合：

| 文件 | 工程定位 | 核心职责 |
| :--- | :--- | :--- |
| [`AGENTS.md`](AGENTS.md) | **Context Engineering** | 定义 Agent 角色、5 大检索脉络、专利法 22 条三性判据与零幻觉边界 |
| [`novelty_engine.py`](novelty_engine.py) | **Falsification & Scoring** | 维护 14 项受控技术词表（`TERMS`）、13 张带原文定位的证据卡（`EVIDENCE_CARDS`）、`H1→H5` 五步证伪演进树、单篇反例匹配器（`challenge_claim`）与 20 天违约代价复算器（`evaluate_frozen_results`） |
| [`tools.py`](tools.py) | **Live Tool Integration** | 封装 OpenAlex API、arXiv Atom API、Google Patents 抓取与安全沙箱文件读写 |
| [`harness.py`](harness.py) | **Harness Engineering** | `TraceLogger`（含 SHA-256 输入快照清单的 JSONL 轨迹）、`ContextManager`、`CitationGuardrail`（DOI / arXiv / Patent 零幻觉拦截门） |
| [`report_builder.py`](report_builder.py) | **Grounded Synthesis** | 将已核验文献、反例辨析表、专利三性论证及杭州 20 天实测配对统计渲染为 [`../agent产生的相关进展综述.md`](../agent产生的相关进展综述.md) |
| [`agent.py`](agent.py) | **CLI Orchestrator** | 支持离线秒级复现 `run`/`--mode pipeline`、实时联机 `--refresh`、大模型 `--mode llm` 及 `challenge` / `search` / `evaluate` 三大交互子命令 |
| [`test_agent.py`](test_agent.py) | **Verification Suite** | 9 项自动化单元测试（引文护栏、上下文裁剪、路径越权拦截、单篇反例证伪、组合保留、代价交点计算） |

---

## 2. 离线一键复现与交互式查新命令（无需 API Key、无需外网、无需 GPU）

在仓库根目录或 `agent开发/` 目录下均可直接运行：

```powershell
# 1. 运行全部 9 项 Agent 单元测试
cd agent开发
..\.venv\Scripts\python.exe -m unittest research_agent/test_agent.py -v

# 2. 从 SHA-256 核验快照与杭州 20 天冻结实测表离线重建《agent产生的相关进展综述.md》与轨迹日志
..\.venv\Scripts\python.exe -B -X utf8 -m research_agent.agent run

# 3. 交互式反例证伪：检验宽泛主张（触发 CN113283827A / MVMoE 反例） vs 检验 SyncDual-MoE 完整组合（0 单篇反例）
..\.venv\Scripts\python.exe -B -X utf8 -m research_agent.agent challenge "两级配送 无人机 深度强化学习"
..\.venv\Scripts\python.exe -B -X utf8 -m research_agent.agent challenge "双条件约束对偶门控 原对偶软掩码 阶段积压势能塑形 自回归跨站接力"

# 4. 交互式检索本地证据卡与题录快照（支持 --kind patent / paper / dataset / all）
..\.venv\Scripts\python.exe -B -X utf8 -m research_agent.agent search "站点拥堵 电池续航 混合专家" --kind all

# 5. 交互式改变站点拥堵与紧急换电违约代价，实时重算杭州 20 天测试集各策略排名与无差异交点 λ*
..\.venv\Scripts\python.exe -B -X utf8 -m research_agent.agent evaluate --penalty-cong 6.0 --penalty-bat 15.0
```

如需联网重新抓取最新 OpenAlex / arXiv / Google Patents 数据，附加 `--refresh`；如需启动 OpenAI 兼容大模型自主 ReAct 工具循环，复制 `.env.example` 为 `.env` 后运行 `python -m research_agent.agent --mode llm`。
