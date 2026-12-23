# `research_agent` — 科研进展综述与专利查新 Agent

本模块仿照 **NTU《机器学习（2026 春）》HW2（AI Agent as an AI Engineer）** 思路构建，将 **Context Engineering** 与 **Harness Engineering** 引入多级空地协同路径规划领域的文献调研与专利级创新点查新工作流。

## 1. 架构设计与模块说明

| 文件 | 工程定位 | 核心职责 |
| :--- | :--- | :--- |
| `AGENTS.md` | **Context Engineering** | 定义 Agent 角色、5 大检索主题脉络、专利法第 22 条“三性”查新规则、零幻觉引用约束与 6 节强制输出结构 |
| `tools.py` | **Tool Integration** | 封装真实外部学术/专利接口（`search_openalex`、`search_arxiv`、`check_novelty_queries`、`fetch_patent_metadata`）与安全本地文件读写（`read_local_file`、`save_markdown`） |
| `harness.py` | **Harness Engineering** | 提供 `TraceLogger`（JSONL 结构化轨迹记录）、`ContextManager`（上下文窗口与超长返回裁剪）、`CitationGuardrail`（DOI / arXiv / Google Patents 白名单零幻觉审计） |
| `report_builder.py` | **Grounded Synthesis** | 将已核验文献、查新统计、专利数据与本地源码核查结果渲染为完整综述报告（支持 `SyncDual-MoE` 数学公式、Mermaid 流程图与专利权利要求草案） |
| `agent.py` | **Agent Orchestrator** | 提供 `--mode pipeline`（无外部 LLM Key 也可完整运行真实检索+护栏审计）与 `--mode llm`（OpenAI 兼容 ReAct 工具循环 + `CitationGuardrail` 保存拦截门）双模式入口 |
| `test_agent.py` | **Verification Suite** | 对引文护栏、上下文裁剪、轨迹日志和文件访问边界进行自动化单元测试 |

## 2. 安装与运行方法

### 安装 Agent 依赖
```bash
pip install -r agent开发/research_agent/requirements-agent.txt
```

### 运行单元测试（验证 Harness 与 Guardrail）
```bash
cd agent开发
python -m unittest research_agent/test_agent.py -v
```

### 运行 Agent 生成 `agent产生的相关进展综述.md`

- **模式 A（Pipeline 确定性真实检索模式，默认，无需 API Key）**：
  ```bash
  cd agent开发
  python -m research_agent.agent --mode pipeline
  ```
- **模式 B（LLM ReAct 自主工具调用模式，需配置 `.env`）**：
  ```bash
  cd agent开发
  copy research_agent\.env.example research_agent\.env
  # 在 research_agent/.env 中填入 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
  python -m research_agent.agent --mode llm --max-steps 24
  ```

## 3. 输出产物
- Agent 工作目录（`agent开发/`）：`agent产生的相关进展综述.md`
- 轨迹与实证缓存（`research_agent/outputs/`）：
  - `agent_trace.jsonl`（每一步规划、工具调用与审计轨迹）
  - `evidence.json`（5 大脉络与种子基线真实文献数据）
  - `novelty_checks.json`（6 组 OpenAlex + arXiv 布尔查新结果）
  - `patents.json`（Google Patents 实证核验结果）
  - `audit_report.json`（`CitationGuardrail` 最终审计报告）
