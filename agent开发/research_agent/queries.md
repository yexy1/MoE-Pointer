# 查新检索过程、反例筛选记录与证据边界说明 (`queries.md`)

[返回项目主页](../../README.md) · [课程综合报告](../../report.md) · [Agent 综述与查新报告](../agent产生的相关进展综述.md) · [Agent 使用说明](README.md)

---

## 1. 检索方法论：先找能推翻初始设想的反例

本查新工作流参考 **NTU《机器学习（2026 春）》HW2（AI Agent as an AI Engineer）** 的 **Context Engineering + Harness Engineering** 架构设计。为避免“把几篇不相干文献拼凑成伪创新”或“把已有专利早已公开的常规手段包装为首创”，Agent 严格执行两层规则：

1. **零幻觉引文护栏（`CitationGuardrail`）**：报告中出现的每一条 `DOI`、`arXiv` 编号与 `Google Patents` 专利号，必须存在于工具真实返回的 JSON 快照白名单（[`outputs/evidence.json`](outputs/evidence.json)、[`outputs/novelty_checks.json`](outputs/novelty_checks.json)、[`outputs/patents.json`](outputs/patents.json)）中，违者拦截保存（当前核验 **50 条引文，`ungrounded = []`**）。
2. **单篇完整覆盖反例判据（`challenge` 子命令）**：判定某项技术主张是否已被现有技术公开时，要求**同一份证据卡（单篇论文或单项专利）同时具备该主张声明的全部核心技术要素标签**，才判定为直接反例（破坏新颖性）；若多篇文献各自覆盖一部分要素，则进入《专利法》第 22 条第 3 款“三步法”创造性组合启示审查。

---

## 2. 学术数据库检索快照清单（OpenAlex + arXiv 双源）

### 2.1 五大主题脉络检索记录（保存在 [`outputs/evidence.json`](outputs/evidence.json)）

| 脉络代号 | 主题方向 | OpenAlex 检索式 | OpenAlex 命中数 | arXiv Atom 检索式 | arXiv 命中数 | 去重入库代表作 |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: |
| `track1` | 多级路径与空地接力 | `two-echelon vehicle routing drone relay delivery` | 208 | `all:"two-echelon" AND (all:"drone" OR all:"relay")` | 4 | 6 篇 |
| `track2` | 动态取送深度强化学习 | `reinforcement learning dynamic pickup and delivery vehicle routing` | 3,370 | `(all:"pickup and delivery" OR all:"vehicle routing") AND all:"reinforcement learning" AND all:"dynamic"` | 42 | 6 篇 |
| `track3` | 混合专家与关系 Transformer | `mixture of experts transformer vehicle routing combinatorial optimization` | 707 | `(all:"mixture of experts" OR all:"relational attention") AND (all:"vehicle routing" OR all:"combinatorial optimization")` | 4 | 5 篇 |
| `track4` | 约束强化学习与动作掩码 | `constrained reinforcement learning lagrangian action mask vehicle routing` | 367 | `(all:"constrained reinforcement learning" OR all:"lagrangian" OR all:"action mask") AND (all:"vehicle routing" OR all:"drone")` | 23 | 6 篇 |
| `track5` | 车载无人机与移动枢纽协同 | `flying sidekick traveling salesman truck drone collaborative routing` | 529 | `(all:"flying sidekick" OR (all:"truck" AND all:"drone")) AND (all:"routing" OR all:"path planning")` | 49 | 6 篇 |
| `seed_refs` | 种子基线与核心先驱核验 | 精确题名检索 `LaDe`, `MAPDP`, `PARCO`, `DeepSeekMoE`, `Attention VRP`, `Zhou TR-B 2023`, `He & Zhen TR-B 2025` | 7 组全命中 | — | — | 7 篇 |

### 2.2 六组递进式布尔查新检索式（保存在 [`outputs/novelty_checks.json`](outputs/novelty_checks.json)）

| 查新编号 | 对应假设节点 | OpenAlex 布尔/关键词检索式 | OpenAlex 命中 | arXiv 严格布尔检索式 | arXiv 命中 | 筛选结论 |
| :---: | :---: | :--- | :---: | :--- | :---: | :--- |
| `Q1` | 节点 H1（宽泛两级无人机 RL） | `two-echelon drone delivery reinforcement learning` | **652** | `all:"two-echelon" AND all:"drone" AND all:"reinforcement learning"` | **0** | 已有大量两级车机 RL 先例，**撤回宽泛主张** |
| `Q2` | 节点 H2（MoE 求解路径规划） | `mixture of experts vehicle routing` | **43,515** | `all:"mixture of experts" AND all:"vehicle routing"` | **3** | 命中 `MVMoE` (ICML'24) 与 `Miao et al.` (2026)，**撤回单纯引入 MoE 主张** |
| `Q3` | 节点 H3（原对偶/拉格朗日+指针路由） | `primal-dual lagrangian pointer network routing` | **131** | `(all:"primal-dual" OR all:"lagrangian") AND all:"pointer" AND all:"routing"` | **0** | 命中 `Bi et al.` (NeurIPS'24) 与 `Tang et al.` (2022)，单级软约束 VRP 已有先例 |
| `Q4` | 节点 H4（接力拥堵+混合专家） | `courier-drone relay station congestion mixture of experts` | **7** | `(all:"courier-drone" OR all:"drone relay") AND all:"congestion" AND all:"mixture of experts"` | **0** | 唯一直接相关命中即种子论文 `MoE-Pointer` 本身（仅静态门控，无拥堵对偶反馈） |
| `Q5` | 节点 H4b（势能奖励塑形+多级无人机） | `potential-based reward shaping multi-echelon drone delivery` | **165** | `all:"reward shaping" AND all:"multi-echelon" AND all:"drone"` | **0** | 命中综述与单级塑形，未见按跨阶段实时积压比自适应分配势能权重 |
| `Q6` | **节点 H5（主推组合 `SyncDual-MoE`）** | `dual-conditioned mixture of experts primal-dual soft mask courier-drone` | **0** | `all:"dual-conditioned" AND all:"mixture of experts" AND all:"soft mask" AND all:"drone"` | **0** | **双库零重合命中**，进入权利要求细化与杭州 20 天实测验证 |

---

## 3. 专利文献追踪、纳入与排除理由（保存在 [`outputs/patents.json`](outputs/patents.json)）

| 证据代号 | 专利公开/授权号 | 公开/公告日 | 纳入查新原因与原文关键段落定位 | 排除其破坏 `SyncDual-MoE` 新颖性的核心差异点 |
| :---: | :--- | :---: | :--- | :--- |
| `P1` | [`CN113283827A`](https://patents.google.com/patent/CN113283827A/zh) | 2021-04-16 | 公开“基于深度强化学习的两阶段无人机物流路径规划”，直接推翻“用 DRL 做两阶段无人机配送”的宽泛设想（节点 H1） | 采用离线+在线分阶段独立价值估计，无自回归三阶段联合指针解码，更无 MoE 专家门控与站点排队对偶乘子 |
| `P2` | [`CN116415882A`](https://patents.google.com/patent/CN116415882A/zh) | 2023-03-08 | 公开多智能体骑手-无人车即时配送订单分配仿真与最大效用派单 | 仅覆盖地面骑手与无人车派单，未涉及固定起降站无人机中继容量上限 $\kappa$ 与续航安全软掩码 |
| `P3` | [`CN119168528B`](https://patents.google.com/patent/CN119168528B/zh) | 2024-11-20 | 授权发明专利，公开时变交通流下 DRL 车辆-无人机协同路径优化及超时固定惩罚奖励 | 依赖固定系数过期惩罚项处理约束，未采用在线拉格朗日对偶乘子驱动解码器专家门控与指数软掩码 |
| `P4` | [`CN115268493B`](https://patents.google.com/patent/CN115268493B/zh) | 2022-07-25 | 授权发明专利，上层采用 Transformer 分配多无人机任务、下层规划单机路径 | 上下层分而治之解耦，缺乏单步内“派单→骑手→无人机”链式条件概率分解与任务感知 MoE |
| `P5` | [`CN109032177B`](https://patents.google.com/patent/CN109032177B/zh) | 2018-07-28 | 授权发明专利，公开当无人机剩余电量不足以飞完订单距离时自动检索并切换中继补能站点 | 属于确定性规则阈值触发，推翻“低电量切换站点本身”的宽泛主张；但未与神经指针分布软掩码及拥堵排队对偶价格联合优化 |
| `P6` | [`CN120178761A`](https://patents.google.com/patent/CN120178761A/zh) | 2025-05-19 | 公开多地面站多无人机的站点接入与通信切换控制 | 聚焦通信链路层 SSID 漫游控制，不涉及组合优化容量拥堵对偶调度 |

---

## 4. 检索局限与合规声明

1. 学术检索基于 OpenAlex 与 arXiv 公开题名、摘要及元数据索引；部分仅在正文附录出现的算法细节可能未被摘要检索捕获。
2. 专利检索基于 Google Patents 公开中文/英文说明书摘要与权利要求索引；若拟推进正式发明专利实质审查申报，仍需在国家知识产权局（CNIPA）、WIPO PATENTSCOPE 与 Espacenet 中补充 IPC 分类号（如 `G06Q10/04`、`G06Q10/083`、`G06N3/092`、`B64U10/13`）同族专利及引证链全文比对。
