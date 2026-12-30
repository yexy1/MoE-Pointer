# 动态空地接力配送中的跨阶段自回归解码与受限对偶分流

**KDD 2026《MoE-Pointer》复现、评测机制审计与 `SyncDual-MoE` 拥堵-续航受限接力实验**

人工智能开源软件的开发 · 课程综合报告 · 2026 年 12 月

[论文精读笔记](docs/paper_notes.md) · [查新 Agent 说明](agent开发/research_agent/README.md) · [Agent 相关进展综述 (`agent产生的相关进展综述.md`)](agent开发/agent产生的相关进展综述.md) · [查新检索与反例记录](agent开发/research_agent/queries.md) · [杭州 20 天逐日评测数据](results_data/lade_hz_20days_constrained.csv) · [交互式接力选站沙盘](docs/interactive_demo.html) · [答辩演示指南](docs/defense.md) · [原作者 README](docs/upstream-readme.md) · [报告源文件 (`report.md`)](report.md)

---

**在“骑手揽件 → 起降站无人机空运 → 末端骑手送达”的三阶段即时配送网络里，当商圈核心起降站并发周转容量只有 $\kappa=2$ 辆/步且无人机航程受限时，只按空间距离就近选站的先验软掩码会发生什么？** 在杭州菜鸟 `LaDe-hz` 真实测试集第 1 号测试日上，原版 `MoE-Pointer` 因门控与距离先验盲视实时站点排队负荷，在订单高峰期向中心起降站连续扎堆派单（单步峰值队列冲高至 `13.0`），受限净收益降至 `460.7`；而将实时队列压力与续航余量同步注入双条件专家门控（`SD-1`）和原对偶指数软掩码（`SD-2`）后，热点站极端排队尖峰被显著削平，同日受限净收益升至 **`581.3`（`+120.6`）**。

![杭州测试日受限接力机制对比：热点站排队溢出、累计受限净收益演化与三阶段双条件专家门控激活](report_assets/case_mechanism_comparison.png)

> **图 1（机制引例）**　基于杭州 `LaDe-hz` 真实物流测试集（40 个高活网格节点、6 座无人机起降站、单日 220 笔动态订单）在站点并发容量 $\kappa=2$、无人机满电续航 $E_{\max}=28\text{ km}$ 下的逐步轨迹对比。(a) 红色阴影为超出站点并发容量的排队溢出区；(b) 同日 80 个决策步的累计受限净收益演化；(c) 双条件门控在“订单分配 / 骑手路由 / 无人机跨站”三个阶段对专有专家权重 $\lambda_\tau$ 的自适应抬升（可在浏览器直接打开离线交互沙盘 [`docs/interactive_demo.html`](docs/interactive_demo.html) 拖动队列与电量滑块复现分流过程）。单日示例仅用于直观解释机制，下文统计覆盖全部 **20 个杭州测试日（共 4,400 笔真实订单）**。

**主要实证发现**：
1. **上游评测机制审计**：复现源码时定位出两处直接影响得分口径的机制细节——`runner/runner.py#L252` 中 `seed + only_eval + 1` 使训练内验证（`seed=2`）与独立 `--only_eval`（`seed=3`）的车队初始节点位置发生偏移；`envs/env_lade.py#L247` 中固定 `rng_test.manual_seed(0)` 在 `--eval_episodes 8` 下仅截断评测前 8 个置换日（`Obj. = 463.85`）。将同一份仅训练 3 轮（12 episodes）的冻结权重扩展至**杭州全量 20 天测试集（4,400 单）**后，真实平均净收益达 **`584.51`（`seed=2`）/ `607.00`（`seed=3`）**，完成率达 **`67.25% ~ 67.75%`**，已超越原论文 Table 2 中包括 NeurIPS 2025 `PARCO`（`512.0`）在内的全部基线。
2. **全量 20 天核心组件消融**：在相同训练预算下完整复现了组件贡献阶梯——去掉自回归解码（`w/o AR`）净收益暴跌至 `103.60`（且因丧失 KV-Cache 使训练耗时增加 **3.5 倍**），去掉混合专家（`w/o MoE`）跌至 `249.07`（单一 FFN 多阶段负迁移），去掉时空语义关系注意力（`w/o SSRA`）降至 `560.19`，完整 `MoE-Pointer` 达 `584.51`。同时实证揭示了纯启发式 `PSM`“完成率高（`55.75%`）但净收益（`317.46`）反低于贪心 `Nearest`（`383.42`）”的终局滞留空驶悖论。
3. **查新证伪与受限接力边界**：内置查新 Agent 通过单篇要素匹配先后证伪并撤回了 4 个已有专利/顶会先例的宽泛主张（如 [`CN113283827A`](https://patents.google.com/patent/CN113283827A/zh)、`MVMoE`、[`CN109032177B`](https://patents.google.com/patent/CN109032177B/zh)），收窄出 `SyncDual-MoE`。在未对约束环境做重训练的零样本挂载测试中，`SyncDual-MoE` 取得了最高原始净收益（`585.21`）、最高完成率（`67.30%`）及高吞吐策略中最低的电池违约（`91.05` 次/天），且相比仅加原对偶软掩码（`+SD-2`，`405.30`）净收益回升 `+8.85`；但 20,000 次配对 Bootstrap 95% 置信区间 `[-73.44, +71.54]` 跨过零，诚实证明**仅靠推理期挂载无法替代原对偶闭环强化学习训练**。

---

## 目录

1. [论文及代码来源核验、核心问题总结与方法流程图（标注创新点）](#1-论文及代码来源核验核心问题总结与方法流程图标注创新点)
2. [论文公式与程序代码文件名及精确行数对照表（Eq. 1–33 + SD-1–SD-4）](#2-论文公式与程序代码文件名及精确行数对照表eq-133--sd-1sd-4)
3. [复现实验、全量 20 天组件消融与源码审计发现的三项评测问题](#3-复现实验全量-20-天组件消融与源码审计发现的三项评测问题)
4. [反例证伪查新 Agent 如何改变研究问题（H1 → H5 演进与零幻觉护栏）](#4-反例证伪查新-agent-如何改变研究问题h1--h5-演进与零幻觉护栏)
5. [受限空地接力扩展（SyncDual-MoE）、配对 Bootstrap 置信区间与适用边界](#5-受限空地接力扩展syncdual-moe配对-bootstrap-置信区间与适用边界)
6. [安装说明、数据集准备、依赖矩阵、运行命令行与一键离线复核](#6-安装说明数据集准备依赖矩阵运行命令行与一键离线复核)
7. [论文公式对应源码注释清单与零侵入 Git 审计核验](#7-论文公式对应源码注释清单与零侵入-git-审计核验)

---

## 1. 论文及代码来源核验、核心问题总结与方法流程图（标注创新点）

### 1.1 论文元数据与近 12 个月 CCF A 类会议核验

| 核验维度 | 证据链与核验结论 |
| :--- | :--- |
| **论文题目与作者** | ***MoE-Pointer: Seq2Seq Reinforcement Learning for Dynamic Multi-Echelon Pickup-and-Delivery with Courier–Drone Relay***<br/>Rui Bai, Jingyuan Wang*（北京航空航天大学计算机学院 / 经管学院）, Lu Zhen（上海大学管理学院） |
| **会议、年份与页码** | *Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (**KDD '26**)*，2026 年 8 月 9–13 日，韩国济州岛，pp. 12255–12266（[DOI: 10.1145/3770855.3818924](https://doi.org/10.1145/3770855.3818924) · [论文公开 PDF](https://bigscity.ai/downloads/papers/paper-db-3023dcdf30cc.pdf)） |
| **CCF A 类与时效性** | **是（2026 年 8 月发表，距今 12 个月内）**。《中国计算机学会推荐国际学术会议和期刊目录（第七版）》在“数据库/数据挖掘/内容检索”领域将 **SIGKDD 列为 A 类顶级国际会议**，且本论文属于 Research Track 正式长文（12 页）。 |
| **上游与个人 Fork 仓库** | 官方开源仓库：[luiluizi/MoE-Pointer](https://github.com/luiluizi/MoE-Pointer)（Git 基线提交 `3bcf875`，标签 `v1`）<br/>本项目完成考核 Fork 仓库（网址 3）：**[yexy1/MoE-Pointer](https://github.com/yexy1/MoE-Pointer)** |

---

### 1.2 原论文要解决什么困难、如何创新解决及原文 Contribution

- **【困难/问题（别人的研究遇到了什么瓶颈）】**
  在应对城市地面交通拥堵的“骑手—无人机接力配送”体系中，每笔动态到达的订单都需经历**“第一英里骑手揽件送至起飞站 → 无人机跨站点高速空运 → 最后一英里骑手末端投递”**三阶段闭环，作者将其形式化为**动态多级取送货问题（DM-PDP）**。现有方法面临三重核心困难：
  1. **跨阶段强耦合依赖（Cross-stage Dependency）**：上游骑手何时把包裹送到哪座起飞站，直接决定中游无人机能否衔接以及下游末端骑手能否在有限时间窗 $T$ 内完单，孤立分阶段优化无法实现全局净收益最优；
  2. **阶段间显著异构分化（Stage-wise Differentiation）**：网络内同时存在普通节点、起降站点、多载重慢速地面骑手（$\text{cap}_k=5$）、单载重高速跨站无人机（$\text{cap}_u=1, v^{(d)}=4v^{(c)}$，且严禁飞往非站点节点）与动态释放订单，不同阶段的拓扑约束和推理逻辑截然不同；
  3. **动态实时性与超大动作空间矛盾**：传统运筹学精确算法（如 CP-SAT、分支定价）或元启发式（GA、SA）在滚动时域（Rolling-Horizon）下需要缓冲订单且耗时数分钟至数十分钟；既有强化学习方法（如 `MAPDP`、`PARCO`）大多针对单级同构车队设计，迁移到多级场景必须强行拆解阶段，且面对多实体指数级联合动作空间极易陷入盲目探索（例如取件候选节点数 $N$ 远大于受载重限制的送件节点数，随机探索严重偏向只取不送）。

- **【创新点（本文如何解决上述问题）】**
  作者提出统一端到端强化学习框架 **`MoE-Pointer`**，以四项紧密咬合的机制攻克上述难题：
  1. **【创新点 1】Seq2Seq 单流自回归指针联合解码（Autoregressive Pointer Decoding）**：将单步多实体联合决策重构为序列生成任务，编码全局异构实体后，按**“订单分配 → 骑手路径 → 无人机路径”**严格层级顺序自回归输出动作，每步将刚选定的骑手/节点表征反馈回解码输入流并利用概率链式法则分解联合分布 $P(A_t)$，既消除同构骑手抢单冲突，又实现跨阶段端到端协同；
  2. **【创新点 2】时空语义关系注意力（SSRA, Spatio-Semantic Relational Attention）**：针对标准自注意力将输入视为无结构全连接图的缺陷，显式构造全局关系偏置矩阵 $B \in \mathbb{R}^{L \times L}$——对同物理域实体用 MLP 映射连续空间距离偏置，对跨类实体对（车辆-订单、订单-节点、车辆-节点）用可学习嵌入表映射离散逻辑状态偏置，并注入多头注意力 logits；
  3. **【创新点 3】任务感知混合专家前馈层（Task-Aware MoE FFN）**：针对订单指派与车辆/无人机路由推理逻辑迥异导致的单一 FFN 参数干扰与负迁移，在解码器每层解耦出 **1 个共享专家 $E_s$**（维持跨阶段通用上下文连续性）与 **3 个阶段专有专家 $\{E_r, E_c, E_d\}$**（按当前解码阶段精准激活），通过 Sigmoid 门控系数 $\lambda_\tau$ 自适应融合通用知识与阶段专属策略；
  4. **【创新点 4】先验引导软掩码（PSM, Prior-Guided Soft Mask）与阶段奖励塑形**：不同于仅做 0/1 可行性裁剪的硬掩码，在派单阶段按骑手剩余容量比 $\text{spa}_k/\text{cap}_k$ 施加负载均衡软先验，在路由阶段按取送不对称比例降权盲目取件、升权送件闭环，配合一/二阶段中间奖励塑形（$\alpha_1=0.1, \alpha_2=0.5$）与全局状态价值基线 PPO（GAE）实现快速稳定收敛。

- **【原文 Contribution（逐字完整保留原文，未做任何缩写或改写）】**
  > Our main contributions are summarized as follows:
  > - To our knowledge, this is the first end-to-end reinforcement learning framework specifically designed to solve the Dynamic Multi-Echelon Pickup and Delivery Problem.
  > - We propose MoE-Pointer, a unified Seq2Seq framework that achieves end-to-end joint optimization by modeling the joint action probability via auto-regressive decoding.
  > - We design a Spatio-Semantic Relational Attention module and a Task-Aware MoE module to address stage-wise differentiation, explicitly encoding heterogeneous entity relations and learning stage-specific decision policies.
  > - Experiments demonstrate that MoE-Pointer consistently outperforms various baselines in solution quality, while achieving substantially lower decision time than operations research solvers.

---

### 1.3 论文方法流程图与本课题扩展闭环图（对应位置精准标注全部创新点）

为兼顾高清排版展示与代码模块级交互查阅，下面同时提供**高清分层方法架构图（图 2，蓝色标注原论文创新点 1–4，橙色标注本课题评测审计与专利扩展特征 SD-1–SD-4）**与**源码级 Mermaid 数据流图**：

![MoE-Pointer 原论文方法流程图与本课题查新扩展 SyncDual-MoE 架构图（标注全部创新点位置）](report_assets/method_architecture.png)

```mermaid
flowchart TB
    ENV["动态多级取送货环境 DM-PDP (envs/env.py & env_lade.py)<br/>实时观测 obs_t: 普通节点/起降站点、骑手车队、无人机机队、动态订单、全局时间帧"]

    subgraph ENC["第一层：异构实体编码器 Transformer Encoder (5 Blocks, d_h=128)"]
        direction TB
        PROJ["异构实体特征投影 Eq.(3)-(6)<br/>Nodes E^(n), Requests E^(r), Couriers E^(c), Drones E^(d), Global e^(g)<br/>拼接统一序列 E_t Eq.(7)"]
        REL["构建全局实体关系矩阵 B ∈ R^(L×L)<br/>• 同域空间距离偏置 MLP^(spa)(dist) Eq.(8)<br/>• 跨类离散语义偏置 VN / RN / VR Eq.(9)"]
        SSRA["★ 【原论文创新点 2】时空语义关系注意力 SSRA Eq.(10)<br/>softmax((X W_Q)(X W_K)^T / sqrt(d_k) + B)(X W_V)<br/>在表征层显式注入物流网络几何拓扑与订单归属状态"]
        UNPACK["编码输出上下文解包 H_t Eq.(11)<br/>拆分 {h^(g), H^(n), H^(r), H^(c), H^(d)} 并提取起降站子集 H^(n_sta)"]
        PROJ --> SSRA
        REL --> SSRA
        SSRA --> UNPACK
    end

    subgraph CRITIC["全局价值基线分支 Critic"]
        VAL["全局状态价值预测 V_phi(s_t) = MLP_phi(h^(g)) Eq.(27)-(28)<br/>降低动态订单到达下的策略梯度方差"]
    end

    subgraph DEC["第二层：★ 【原论文创新点 1】Seq2Seq 自回归指针解码器 (3 Blocks, KV-Cache)"]
        direction TB
        MOE["★ 【原论文创新点 3】任务感知混合专家 Task-Aware MoE FFN Eq.(20)-(21)<br/>共享专家 E_s + 阶段专有专家 {E_r, E_c, E_d} 按阶段路由激活<br/>门控融合: y_m = (1 - λ_τ)E_s(x_m) + λ_τ E_τ(x_m)<br/>◆ [课程扩展 SD-1]: 注入实时队列与电量风险 c_t 及对偶乘子 μ_t 升级为双条件门控"]

        S1["子阶段 1: 订单分配 Request Assignment Eq.(12)-(14)<br/>Query q^(r)_m → Pointer 点积候选骑手 H^(c) (激活 E_r)<br/>将选中骑手嵌入 h^(c)_{a_m} 反馈回解码流并实时扣减容量"]
        S2["子阶段 2: 骑手路径 Courier Routing Eq.(15)-(16)<br/>条件序列 S^(c) = S^(r) || 骑手动作历史 → Pointer 点积节点 H^(n) (激活 E_c)<br/>载有阶段 1 订单且选中站点时动态绑定起降站 sta^(o), sta^(d)"]
        S3["子阶段 3: 无人机路径 Drone Routing Eq.(17)-(18)<br/>条件序列 S^(d) = S^(c) || 无人机动作历史 → Pointer 仅点积站点 H^(n_sta) (激活 E_d)<br/>对数空间累加三段条件概率完成联合分布链式分解 log P(A_t) Eq.(19)"]

        PSM["★ 【原论文创新点 4】先验引导软掩码 PSM Eq.(23)-(26)<br/>• 派单容量负载均衡权重 spa_k / cap_k Eq.(23)-(24)<br/>• 车辆路由取/送件探索平衡与站点距离启发式 Eq.(25)-(26)<br/>◆ [课程扩展 SD-2]: 乘以 exp(-μ_cong·超容比 - μ_bat·航程缺口比) 原对偶软掩码"]

        MOE -.嵌入每层 DecodeBlock.-> S1
        MOE -.嵌入每层 DecodeBlock.-> S2
        MOE -.嵌入每层 DecodeBlock.-> S3
        S1 -->|"条件依赖 + KV-Cache"| S2 -->|"条件依赖 + KV-Cache"| S3
        S1 --> PSM
        S2 --> PSM
        S3 --> PSM
    end

    subgraph PPO["第三层：阶段奖励塑形与 PPO 联合优化 (replay_buffer.py & mat_trainer.py)"]
        direction LR
        REW["阶段奖励塑形 r_t Eq.(22) & 净收益目标 Obj. Eq.(2)<br/>1:5:10 三阶段激励扣除里程成本<br/>◆ [课程扩展 SD-3 & SD-4]: 阶段积压势能差分塑形 + 在线对偶乘子更新"]
        GAE["广义优势估计 GAE Eq.(29)<br/>结合 ValueNorm 计算优势 Â_t"]
        LOSS["PPO 裁剪替代损失 Eq.(30)-(33)<br/>L(θ,φ) = L_actor + α·L_critic - β·Entropy"]
        REW --> GAE --> LOSS
    end

    ENV --> PROJ
    ENV --> REL
    UNPACK --> VAL
    UNPACK --> S1
    PSM -->|"输出联合动作 A_t = π(X_t, θ) Eq.(1)"| ENV
    ENV -->|"环境步进转移"| REW
    VAL --> GAE
    LOSS -->|"梯度裁剪更新 θ, φ"| ENC
    LOSS -->|"梯度裁剪更新 θ, φ"| DEC

    style SSRA fill:#e0f2fe,stroke:#0284c7,stroke-width:2px
    style MOE fill:#fef3c7,stroke:#d97706,stroke-width:2px
    style PSM fill:#dcfce7,stroke:#16a34a,stroke-width:2px
    style DEC fill:#f8fafc,stroke:#4f46e5,stroke-width:2px
```

---

## 2. 论文公式与程序代码文件名及精确行数对照表（Eq. 1–33 + SD-1–SD-4）

下表完整覆盖原论文正文 **Eq. (1)–(27)**、附录 A **Eq. (28)–(33)** 全部 **33 个原始公式**，以及本课题在 [`experiments/sync_dual_moe.py`](experiments/sync_dual_moe.py) 中实现的 **4 个扩展公式（`SD-1` 至 `SD-4`）**，共计 **37 项公式—源码行号精确映射**。行号均对应当前仓库含中文公式注释的最新版本，点击链接可直接跳转到对应源码行：

| 公式编号 | 论文数学表达与物理含义 | 源码文件名及精确行号（可点击跳转） | 代码实现细节与论文对照注记 |
| :--- | :--- | :--- | :--- |
| **Eq. (1)** | 统一 Seq2Seq 策略映射 $A_t = \pi(X_t, \theta)$ | [`algorithms/moe_pointer_transformer.py#L85-L95`](algorithms/moe_pointer_transformer.py#L85-L95) | `MoePointerTransformer.forward` 接收嵌套观测字典 `obs`，端到端输出联合动作字典 `actions`、`log_prob`、`entropy` 与 `values` |
| **Eq. (2)** | 全局累计净收益目标 $\text{obj} = \sum_{m \in \mathcal{R}_F} \text{val}_m - \sum_{t=1}^{T}(\text{cost}_t^{(c)} + \text{cost}_t^{(d)})$ | [`envs/env.py#L580-L586`](envs/env.py#L580-L586) | 单步净收益增量存入 `infos["stage3_rewards"]`，在 [`runner/runner.py#L273`](runner/runner.py#L273) 沿完整回合累加即为评价指标 `obj_mean` (`Obj.`) |
| **Eq. (3)** | 节点/站点特征投影 $e_{i,t}^{(n)} = (x_i \| y_i \| \eta_{i,t}^o \| \eta_{i,t}^d) W^{(n)}$ | [`algorithms/moe_pointer_transformer.py#L104-L110`](algorithms/moe_pointer_transformer.py#L104-L110) | **源码差异注记**：代码实际输入 `(n_courier, n_drone, n_requests_from, n_requests_to)` 4 维动态负载经 `BatchNorm1d` 与 `node_proj_in` 投影至 $d_h=128$（真实集另可叠加可学习 `node_emb`） |
| **Eq. (4)** | 可见订单特征投影 $e_{m,t}^{(r)} = (\text{val}_m \| \text{vol}_m) W^{(r)}$ | [`algorithms/moe_pointer_transformer.py#L122-L126`](algorithms/moe_pointer_transformer.py#L122-L126) | 拼接订单价值 `value` 与体积 `volumn`，经 `request_bn` 和线性层 `request_proj_in` 映射至 128 维 |
| **Eq. (5)** | 骑手与无人机特征投影 $e_{k,t}^{(c)}, e_{u,t}^{(d)}$ | [`algorithms/moe_pointer_transformer.py#L112-L120`](algorithms/moe_pointer_transformer.py#L112-L120) | 骑手拼接 `(capacity, space, time_left)` 3 维特征；无人机因单载重固定为 1，代码仅投影 `time_left` 1 维特征 |
| **Eq. (6)** | 全局状态特征投影 $e_t^{(g)} = (t \| M_{\text{vis}}) W^{(g)}$ | [`algorithms/moe_pointer_transformer.py#L128-L132`](algorithms/moe_pointer_transformer.py#L128-L132) | 拼接当前时间步 `frame` 与可见订单数 `n_exist_requests`，经 `global_bn` 与 `global_proj_in` 投影 |
| **Eq. (7)** | 异构实体统一输入序列 $E_t = (e_t^{(g)}, E_t^{(n)}, E_t^{(r)}, E_t^{(c)}, E_t^{(d)})$ | [`algorithms/moe_pointer_transformer.py#L215-L222`](algorithms/moe_pointer_transformer.py#L215-L222) | 代码按 `[nodes, couriers, drones, requests, global]` 顺序在序列维拼接并加上位置嵌入 `pos_embd`，送入 5 层 `Encoder` |
| **Eq. (8)** | 同域空间距离关系偏置 $b_{m,n} = \text{MLP}^{(\text{spa})}(\text{dist}_{m,n})$ | [`algorithms/moe_pointer_transformer.py#L155-L158`](algorithms/moe_pointer_transformer.py#L155-L158) | 对节点距离矩阵 `_global["node_node"]` 经二维批归一化 `node_node_bn` 与线性层映射为 `rel_mat[:, :n_node, :n_node]`（多头关系维度 `rel_dim = 2 * n_head = 4`） |
| **Eq. (9)** | 跨类离散语义关系偏置 $b_{m,n} = E_{\tau_{m,n}}^{(\text{sem})} W_{\kappa_{m,n}}^{(\text{sem})}$ | [`algorithms/moe_pointer_transformer.py#L160-L214`](algorithms/moe_pointer_transformer.py#L160-L214) | 依次编码 `courier-node`、`drone-node`（`vehicle_node_embd`）、`request-node`（起点/终点/起飞站/降落站，`request_node_embd`）与 `vehicle-request`（在途/已达，`vehicle_request_embd`），对称写入 `rel_mat` |
| **Eq. (10)** | 时空语义关系注意力 $\text{SSRA}(X,B) = \text{softmax}\!\left(\frac{(XW_Q)(XW_K)^\top}{\sqrt{d_k}} + B\right)(XW_V)$ | [`algorithms/component/models.py#L87-L106`](algorithms/component/models.py#L87-L106) | `Attention.forward` 将 `qkfeat`（即 `rel_mat`）经 `qkfeat_proj` 投射到各注意力头，与 $QK^\top$ 相加后再乘 $1/\sqrt{d_k}$（注：线性投影与缩放系数吸收等价）并执行掩码 Softmax |
| **Eq. (11)** | 编码输出解包序列 $H_t = (h_t^{(g)}, H_t^{(n)}, H_t^{(r)}, H_t^{(c)}, H_t^{(d)})$ | [`algorithms/moe_pointer_transformer.py#L224-L230`](algorithms/moe_pointer_transformer.py#L224-L230) | `all_rep.split(lens, dim=1)` 按各实体数量切分上下文表征，并用 `station_mask` 抽取起降站表征 `stations_rep` |
| **Eq. (12)** | 订单分配解码查询向量 $q_m^{(r)} = \text{Tr}(S^{(r)})[-1]$ | [`algorithms/moe_pointer_transformer.py#L327-L335`](algorithms/moe_pointer_transformer.py#L327-L335) | `self.decoder.forward(..., use_kvcache=self.use_ar, token_type=TOKEN_REQ_ASSIGN)` 增量更新因果自注意力 KV-Cache 并输出当前步 `pointer_hidden` |
| **Eq. (13)** | 订单分配指针概率 $P_{\text{dec}}(A_m^{(r)} = c_1,\dots,c_K) = \text{softmax}(q_m^{(r)} H^{(c)\top})$ | [`algorithms/moe_pointer_transformer.py#L348-L355`](algorithms/moe_pointer_transformer.py#L348-L355) | `pointer_hidden` 与扩展了“暂不指派”零向量的 `couriers_rep_with_nopickup` 点积并 Softmax（加 `1e-5` 防止数值下溢） |
| **Eq. (14)** | 派单动作嵌入反馈 $S^{(r)} = (h_1^{(r)}, h_{a_1}^{(c)}, \dots)$ | [`algorithms/moe_pointer_transformer.py#L398-L407`](algorithms/moe_pointer_transformer.py#L398-L407) | 将被选中骑手的编码向量写入 `last_action_rep`，下一步与新订单表征拼接后经 `rep_action_proj_in` 输入解码器，同时实时扣减 `cur_spaces_courier` |
| **Eq. (15)** | 骑手路由条件解码序列 $S^{(c)} = S^{(r)} \| (h_1^{(c)}, h_{a_1}^{(n)}, \dots, h_k^{(c)})$ | [`algorithms/moe_pointer_transformer.py#L468-L492`](algorithms/moe_pointer_transformer.py#L468-L492) | 不断开 `S^(r)` 已建立的 KV-Cache，直接追加空闲骑手表征与上一骑手所选目标节点嵌入，令 `token_type=TOKEN_COURIER_NEXT` |
| **Eq. (16)** | 骑手路由指针概率 $P_{\text{dec}}(A_k^{(c)} = n_1,\dots,n_N) = \text{softmax}(q_k^{(c)} H^{(n)\top})$ | [`algorithms/moe_pointer_transformer.py#L493-L500`](algorithms/moe_pointer_transformer.py#L493-L500) | `pointer_hidden` 与全图节点表征 `nodes_rep` 点积并 Softmax |
| **Eq. (17)** | 无人机路由条件解码序列 $S^{(d)} = S^{(c)} \| (h_1^{(d)}, h_{a_1}^{(n)}, \dots, h_u^{(d)})$ | [`algorithms/moe_pointer_transformer.py#L640-L661`](algorithms/moe_pointer_transformer.py#L640-L661) | 继承完整派单与骑手路由 KV-Cache 历史，对空闲空载无人机依次输入解码器，令 `token_type=TOKEN_DRONE_NEXT` |
| **Eq. (18)** | 无人机路由指针概率 $P_{\text{dec}}(A_u^{(d)} = n_{s_1},\dots,n_{s_{N'}}) = \text{softmax}(q_u^{(d)} H^{(n_{\text{sta}})\top})$ | [`algorithms/moe_pointer_transformer.py#L662-L666`](algorithms/moe_pointer_transformer.py#L662-L666) | 仅与站点表征 `stations_rep`（维度 `[B, N', 128]`）做点积，从结构上保证无人机绝不飞往普通客户节点 |
| **Eq. (19)** | 联合动作概率链式分解 $P(A_t) = \prod P(A_m^{(r)}|\cdot)\prod P(A_k^{(c)}|\cdot)\prod P(A_u^{(d)}|\cdot)$ | [`algorithms/moe_pointer_transformer.py#L393-L396`](algorithms/moe_pointer_transformer.py#L393-L396)<br/>[`#L568-L571`](algorithms/moe_pointer_transformer.py#L568-L571)<br/>[`#L709-L713`](algorithms/moe_pointer_transformer.py#L709-L713) | 在对数空间分三段掩码累加有效决策个体的 `cate.log_prob(action)` 至 `log_prob`，供 PPO 计算联合策略似然比 |
| **Eq. (20)** | Task-Aware MoE 门控系数 $\lambda_\tau = \sigma(x_m^{(\tau)} W_o)$ | [`algorithms/component/models.py#L161-L176`](algorithms/component/models.py#L161-L176) | `MoEFFN.forward` 按 `token_type` 路由激活 `req_assign` / `courier_next` / `drone_next` 专有专家，`gate` 偏置初始化为 `-3.0`（初期以共享专家为主，平滑过渡至专有分化） |
| **Eq. (21)** | 共享专家与专有专家融合 $y_m^{(\tau)} = (1-\lambda_\tau) E_s(x_m) + \lambda_\tau E_\tau(x_m)$ | [`algorithms/component/models.py#L177-L179`](algorithms/component/models.py#L177-L179) | `y = (1.0 - g) * y_shared + g * y_spec`，嵌入全部 3 个 `DecodeBlock` |
| **Eq. (22)** | 阶段奖励塑形即时奖励 $r_t = \sum_{\mathcal{R}^{(3)}}\text{val}_m + \alpha_1\sum_{\mathcal{R}^{(1)}}\text{val}_m + \alpha_2\sum_{\mathcal{R}^{(2)}}\text{val}_m - (\text{cost}_t^{(c)}+\text{cost}_t^{(d)})$ | [`envs/env.py#L564-L567`](envs/env.py#L564-L567) | **源码差异注记**：代码写为 `val_s1 + 5*val_s2 + 10*val_s3 - cost_c - cost_d`（对收益项放大了 10 倍，三阶段相对比例 `1:5:10` 精确对应 $\alpha_1=0.1, \alpha_2=0.5$） |
| **Eq. (23)** | 派单负载均衡软掩码 $M(A_m^{(r)} = c_k) = \frac{\text{spa}_k}{\text{cap}_k}$ | [`algorithms/moe_pointer_transformer.py#L369-L372`](algorithms/moe_pointer_transformer.py#L369-L372) | `balance_probs = cur_spaces_courier / couriers["capacity"] * self.load_balance_weight` |
| **Eq. (24)** | 调制后的派单分布 $P(A_m^{(r)} = c_k) = M \cdot P_{\text{dec}}$ | [`algorithms/moe_pointer_transformer.py#L374-L380`](algorithms/moe_pointer_transformer.py#L374-L380) | 软掩码逐元素相乘并传入 `Categorical(probs=action_probs)` 自动归一化 |
| **Eq. (25)** | 车辆路由先验软掩码 $M(A_k^{(c)} = n_i) = \frac{\text{cap}_k}{N}$ | [`algorithms/moe_pointer_transformer.py#L538-L550`](algorithms/moe_pointer_transformer.py#L538-L550) | **工程细化注记**：代码在理论比例 $\text{cap}_k/N$ 思想下进一步细化为“取件点 `0.1`、候选起飞站按距离倒数启发式、已具备末端送达条件的终点升权为 `2.0`、Top-K 之外远距点置零” |
| **Eq. (26)** | 调制后的路由最终分布 $P(A_k^{(c)} = n_i) = M \cdot P_{\text{dec}}$ | [`algorithms/moe_pointer_transformer.py#L551-L558`](algorithms/moe_pointer_transformer.py#L551-L558) | 乘掩码后显式归一化，全零时回退至当前驻留目标节点避免 NaN |
| **Eq. (27)–(28)** | 全局状态价值基线 $V_\phi(s_t) = \text{MLP}_\phi(h_g)$ | [`algorithms/moe_pointer_transformer.py#L232-L235`](algorithms/moe_pointer_transformer.py#L232-L235) | 正文 Eq. (27) 与附录 A Eq. (28) 为同一公式，由全局 token 表征 `global_rep` 经两层 MLP `value_linear` 输出标量状态价值 |
| **Eq. (29)** | 广义优势估计（GAE）$\hat{A}_t = \sum_{l=0}^\infty (\gamma\lambda)^l \delta_{t+l}$ | [`utils/replay_buffer.py#L86-L105`](utils/replay_buffer.py#L86-L105) | `ReplayBuffer.compute_returns` 逆时间步递推 TD 误差与 GAE 优势，结合 `ValueNorm` 反归一化 |
| **Eq. (30)** | PPO 新旧策略重要性采样比 $\rho_t(\theta) = \frac{\pi_\theta(A_t|s_t)}{\pi_{\theta_{\text{old}}}(A_t|s_t)}$ | [`algorithms/mat_trainer.py#L86-L89`](algorithms/mat_trainer.py#L86-L89) | `imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)`（当关闭自回归时额外加 `clamp_max(1e5)` 抑制数值爆炸） |
| **Eq. (31)** | PPO 裁剪替代 Actor 损失 $L_{\text{actor}}(\theta)$ | [`algorithms/mat_trainer.py#L91-L97`](algorithms/mat_trainer.py#L91-L97) | 取 `-torch.min(surr1, surr2)` 对非无穷项求均值，梯度下降最小化负目标即最大化策略收益 |
| **Eq. (32)** | Critic 价值回归损失 $L_{\text{critic}}(\phi)$ | [`algorithms/mat_trainer.py#L34-L55`](algorithms/mat_trainer.py#L34-L55)<br/>[`#L99-L100`](algorithms/mat_trainer.py#L99-L100) | `MATTrainer.cal_value_loss` 计算预测价值与 GAE 回报 `return_batch` 的 MSE / Huber 损失 |
| **Eq. (33)** | Actor-Critic 联合总损失 $L(\theta,\phi) = L_{\text{actor}} + \alpha L_{\text{critic}}$ | [`algorithms/mat_trainer.py#L104-L115`](algorithms/mat_trainer.py#L104-L115) | 额外减去策略熵正则 `dist_entropy * entropy_coef` 维持探索，并执行梯度范数裁剪 `clip_grad_norm_` |
| **SD-1** *(扩展)* | 双条件约束对偶 MoE 门控 $\lambda_\tau = \sigma(W_o x_m + g_\tau(W_c c_t + W_\mu \mu_t))$ | [`experiments/sync_dual_moe.py#L103-L121`](experiments/sync_dual_moe.py#L103-L121) | `DualConditionedMoEFFN.forward` 非侵入包装原 `MoEFFN`，融合 4 维实时队列/电量风险摘要 $c_t$ 与 2 维对偶乘子 $\mu_t$ |
| **SD-2** *(扩展)* | 原对偶动态指数软掩码 $M_{\text{dual}} = M_{\text{base}} \exp(-\mu_{\text{cong}}\text{超容}-\mu_{\text{bat}}\text{缺口})$ | [`experiments/sync_dual_moe.py#L146-L158`](experiments/sync_dual_moe.py#L146-L158)<br/>[`#L424-L454`](experiments/sync_dual_moe.py#L424-L454) | 仅调制选站距离先验 `station_node_node`，严格保护编码器 SSRA `node_node_bn` 原始几何距离分布不受污染 |
| **SD-3** *(扩展)* | 阶段积压自适应势能塑形 $r_t^{\text{adapt}} = r_t^{\text{obj}} + \gamma\Phi(s_{t+1}) - \Phi(s_t)$ | [`experiments/sync_dual_moe.py#L180-L195`](experiments/sync_dual_moe.py#L180-L195) | `AdaptivePotentialShaper.shape` 按一、二阶段实时积压订单占比 Softmax 分配势能权重，满足策略不变性 |
| **SD-4** *(扩展)* | 在线拉格朗日对偶梯度上升 $\mu_i^{(k+1)} = \text{clip}(\mu_i^{(k)} + \eta_\mu(\hat{C}_i - \bar{C}_i), 0, \mu_{\max})$ | [`experiments/sync_dual_moe.py#L216-L232`](experiments/sync_dual_moe.py#L216-L232) | `OnlineDualUpdater.update` 根据单周期平均拥堵与紧急换电违约超出目标预算的幅度动态投影更新对偶价格 |

---

## 3. 复现实验、全量 20 天组件消融与源码审计发现的三项评测问题

### 3.1 复现过程中发现的三项上游评测与工程机制问题

在本地跑通 `Synthetic-Small` 与杭州真实数据集 `LaDe-hz`（由 [`data/LADE/lade_process.py`](data/LADE/lade_process.py) 从菜鸟原始揽派轨迹切分出前 60 天训练集、后 20 天测试集，每天 40 节点、6 座起降站、220 笔订单）时，我们发现**同一份保存下来的模型权重 `transformer_best.pt` 在训练日志最后一轮验证与单独执行 `--only_eval` 时给出的 `Obj.` 相差近 100 分**。逐行审查源码后定位出三项关键机制原因，并通过冻结同一权重的受控对照实验（[`results_data/seed_scope_audit.csv`](results_data/seed_scope_audit.csv)）予以定量证实：

1. **评测随机种子布尔偏移（[`runner/runner.py#L252`](runner/runner.py#L252)）**：源码写为 `self.eval_envs.seed(self.all_args.seed + self.all_args.only_eval + 1, ...)`。在 Python 中布尔值参与整数加法，训练内验证（`only_eval=False=0`）实际以 `seed=2` 随机初始化 20 名骑手与 10 架无人机的起始驻留节点，而命令行独立评测（`only_eval=True=1`）变成了 `seed=3`！
2. **测试集固定置换前缀截断（[`envs/env_lade.py#L146,L247-L249`](envs/env_lade.py#L247-L249)）**：测试环境每次 `reset()` 都硬编码 `rng_test.manual_seed(0)` 生成同一个 20 天随机排列并截取前 `batch_size = min(20, eval_episodes)` 天。当快速实验传入 `--eval_episodes 8` 时，永远只测了该排列的前 8 天（恰好包含多天低单价远距订单），低估了模型在全量测试集上的真实表现；将 `eval_episodes` 设为 `20` 覆盖**全部 20 个杭州测试日（共 4,400 笔真实订单）**后，同一冻结权重在 `seed=2` 与 `seed=3` 下的平均净收益分别升至 **`584.51`** 与 **`607.00`**！
3. **塑形奖励选模偏差与 `PSM` 收益倒挂机制（[`runner/runner.py#L184-L186`](runner/runner.py#L184-L186)）**：训练器按 `1:5:10` 塑形总回报 `eval_average_episode_rewards`（而非真实净收益 `Obj.`）保存 `transformer_best.pt`。这解释了为什么纯先验软掩码 `PSM` 在杭州 20 天测试集上的塑形回报高达 `24,219.4`（远高于 `Nearest` 的 `14,985.0`）、完成率达 `55.75%`，但真实净收益 `Obj.` 却只有 `317.46`（反而低于 `Nearest` 的 `383.42`）——**`PSM` 积极驱动车队把大量订单推过第一、二阶段赚取中间塑形分，但在 $T=80$ 终局前未能送完第三阶段，既拿不到终局营收又白付了双倍里程成本**。此外还排查出 `config.py` 默认 `--n_training_threads 1` 锁死单核 CPU（改为 `8` 核提速 **6 倍**）、短轮次 `warmup_epoch` 整除饥饿以及 [`train_dmpdp.py#L65`](train_dmpdp.py#L65) 将 `"cpsat"` 误拼为 `"cpast"` 等工程细节。

| 评测协议对照（冻结同一份 3 轮训练权重 `transformer_best.pt`） | 车队初始化种子 | 覆盖杭州测试天数（总订单数） | 塑形总回报 (Eq. 22) | 三阶段总完成率 `Comp.` ↑ | 总营收 `Profit` | 骑手+无人机总成本 | 真实净收益 `Obj.` (Eq. 2) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 训练内验证默认口径（固定置换前 8 天子集） | `seed = 2` | 8 天（1,760 单） | 27,230.38 | 65.85% | 1,641.75 | 1,081.86 | **559.89** |
| 独立 `--only_eval` 口径（固定置换前 8 天子集） | `seed = 3` | 8 天（1,760 单） | 26,580.60 | 62.16% | 1,551.75 | 1,087.90 | **463.85** |
| **杭州全量 20 天基准（完整测试集，无截断偏差）** | `seed = 2` | **20 天（4,400 单）** | 28,079.81 | **67.25%** | 1,681.20 | 1,096.69 | **584.51** |
| **杭州全量 20 天基准（完整测试集，跨初值复核）** | `seed = 3` | **20 天（4,400 单）** | 28,385.10 | **67.75%** | 1,694.35 | 1,087.35 | **607.00** |

---

### 3.2 全量 20 天杭州真实数据集核心组件消融与合成集实测结果

我们在本机独立 Python 3.11 环境中完成了：① `LaDe-hz` 真实轨迹预处理与节点/站点可视化；② `Synthetic-Small`（30 节点、150 单）基线与训练验证；③ **杭州 `LaDe-hz` 全量 20 天测试集（4,400 单）在严格对齐训练预算（12 episodes = 3 epochs × 4 rollout threads）下的四大核心组件消融实验**（数据保存在 [`results_data/lade_hz_20days_ablation.csv`](results_data/lade_hz_20days_ablation.csv)）：

| 测试数据集与规模 | 算法 / 消融变体 | 模型可训练参数量 | 单轮训练耗时 (CPU 8 线程) | 三阶段完成率 `Comp.` ↑ | 塑形回报 / 附注 | 平均净收益 `Obj.` ↑ | 相对完整模型变化 / 论文对照 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **LaDe-hz 全量 20 天** (4,400 单) | `Nearest`（最近距离贪心规则） | 0 | 无需训练 | 34.09% | 塑形回报 `14,985.0` | **383.42** | 与原论文 Table 2 (`382.1 / 34%`) 误差 **< 0.4%** |
| **LaDe-hz 全量 20 天** (4,400 单) | `PSM (prob_heuristic)`（纯先验软掩码） | 246,941（仅未训练投影） | 无需训练 | 55.75% | 塑形回报 `24,219.4`（空驶高） | **317.46** | 复现原论文 `PSM < Nearest` 收益倒挂现象 |
| **LaDe-hz 全量 20 天** (4,400 单) | `MoE-Pointer w/o AR` (`--not_use_ar`) | 2,484,622 | 187.9 s（无 KV-Cache，慢 3.5×） | 43.61% | 独立解码引发严重跨级脱节 | **103.60** | **-82.28%**（原论文 Table 4 亦暴跌 -64.4%） |
| **LaDe-hz 全量 20 天** (4,400 单) | `MoE-Pointer w/o MoE` (`--not_use_moe`) | 1,439,627（退化单 FFN） | 58.8 s | 53.52% | 三类异构决策共享 FFN 负迁移 | **249.07** | **-57.39%**（证实 Task-Aware MoE 必要性） |
| **LaDe-hz 全量 20 天** (4,400 单) | `MoE-Pointer w/o SSRA` (`--not_use_relation`) | 2,625,422 | 53.1 s | 66.32% | 退化为无拓扑偏置全连接注意力 | **560.19** | **-4.16%**（空间与跨类语义关系提供稳定增益） |
| **LaDe-hz 全量 20 天** (4,400 单) | **`MoE-Pointer (Full 完整模型)`** | **2,625,422** | **52.0 s** | **67.25%** (`67.75%` @s3) | **仅 3 轮更新即超越论文 `PARCO` (512.0)** | **584.51** (`607.00` @s3) | **基准最优**（原论文 128 轮全量 GPU 为 `698.1`） |
| **Synthetic-Small** (eval=8) | `Nearest` / `PSM` / `MoE-Pointer (4 轮含 warmup)` | 0 / 246K / 2.63M | 46.3 s | 45.42% / 59.33% / 42.33% | 4 轮触发 `warmup_epoch=1` 尚处探索初期 | 362.18 / 476.69 / 165.60 | 验证学习率 Warmup 对极短轮次的阈值效应 |

#### 图 3：杭州 `LaDe-hz` 真实数据集预处理生成的 40 个高活网格节点与 6 座无人机起降站空间分布图
> 由本机执行 `python ./data/LADE/lade_process.py --city hz --draw` 真实生成（红星为平衡空间覆盖与订单密度选出的 6 座起降站 `#38, #12, #10, #21, #33, #32`）。

![杭州 LaDe-hz 节点与起降站点分布图](report_assets/lade_hz_nodes_stations.png)

#### 图 4：`Synthetic-Small` 与 `LaDe-hz` 快速复现对比及训练评估收益爬升曲线

![快速复现对比与训练曲线](report_assets/experiment_comparison.png)

#### 图 5：杭州真实数据集 `LaDe-hz` 基线评估、`MoE-Pointer` 训练与权重加载实测终端日志截图

![LaDe-hz 实测运行终端截图](report_assets/lade_hz_run.png)

#### 图 6：`Synthetic-Small` 合成数据集训练与 `--only_eval` 权重加载推理验证截图

![Synthetic-Small 实测运行终端截图](report_assets/synthetic_small_run.png)

---

## 4. 反例证伪查新 Agent 如何改变研究问题（`H1 → H5` 演进与零幻觉护栏）

参考 **NTU《机器学习（2026 春）》HW2（AI Agent as an AI Engineer）**，我们在 [`agent开发/research_agent/`](agent开发/research_agent/) 中构建了兼具 **Context Engineering**（[`AGENTS.md`](agent开发/research_agent/AGENTS.md)）与 **Harness Engineering**（`TraceLogger`、`ContextManager`、`CitationGuardrail` 及单篇反例证伪引擎 [`novelty_engine.py`](agent开发/research_agent/novelty_engine.py)）的科研查新 Agent。完整生成的 324 行综述详见 **[`agent开发/agent产生的相关进展综述.md`](agent开发/agent产生的相关进展综述.md)**。

### 4.1 从推翻四个直觉设想到收窄出可验证组合（无需大模型密钥即可离线复现）

很多综述容易把前人早已公开的做法包装成“创新”。我们的 Agent 规定：**只要同一篇既有论文或同一项既有专利覆盖了待查主张的全部受控技术标签，就立即判定为直接反例并撤回该宽泛主张**：

1. **撤回 `H1`（用深度强化学习规划两级无人机协同配送）**：Agent 调用 `challenge` 立即命中授权/公开专利 [`CN113283827A`](https://patents.google.com/patent/CN113283827A/zh)（两阶段 DRL 无人机物流路径规划）与 [`CN119168528B`](https://patents.google.com/patent/CN119168528B/zh)（时变交通流下 DRL 车辆-无人机路径优化）。
2. **撤回 `H2`（在路径规划指针网络中加入 MoE 专家路由）与 `H3`（低电量自动切换中继站补能）**：`H2` 被 ICML 2024 的 `MVMoE`（[DOI: 10.48550/arxiv.2405.01029](https://doi.org/10.48550/arxiv.2405.01029)）和原论文 `MoE-Pointer` 直接覆盖；`H3` 被 2018 年授权专利 [`CN109032177B`](https://patents.google.com/patent/CN109032177B/zh)（剩余电量不足时检测切换中继基站补能）直接覆盖。
3. **撤回 `H4`（在单级指针网络中加拉格朗日乘子或可行性掩码）**：被 NeurIPS 2024 的 Bi 等（[DOI: 10.52202/079017-2964](https://doi.org/10.52202/079017-2964)）与 Tang 等（[DOI: 10.48550/arxiv.2207.09860](https://doi.org/10.48550/arxiv.2207.09860)）覆盖。
4. **收窄至 `H5`（`SyncDual-MoE`）**：回到原论文 Table 5（静态 `1:5:10` 塑形在重庆退化 `-116.0` 分）和 Table 6（站点并发上限 $\kappa=2$ 使净收益暴跌 `-19.0% ~ -38.9%`、30 km 续航限制退化 `-14.3%`）暴露的真实短板，收窄为**“在三阶段空地接力自回归指针解码中，将实时站点排队负荷与续航余量及在线拉格朗日对偶乘子同步注入双条件 MoE 门控（`SD-1`）与原对偶指数软掩码（`SD-2`），并耦合阶段积压自适应势能塑形（`SD-3`）”**。经 5 大脉络 37 篇文献、6 组 OpenAlex+arXiv 布尔查新（复合检索式 Q6 双库命中为 `0`）与 6 项核验中国发明专利比对，零单篇完全覆盖反例，且全部 **50 条引文（33 条 DOI + 11 条 arXiv + 6 项专利）100% 通过 `CitationGuardrail` 零幻觉白名单审计（`ungrounded = []`）**。

#### 图 7：离线核验套件、单篇反例证伪（`H1 → H5`）与 `CitationGuardrail` 零幻觉审计终端实测截图

![课程离线核验与查新 Agent 反例证伪终端截图](report_assets/research_agent_verify.png)

---

## 5. 受限空地接力扩展（`SyncDual-MoE`）、配对 Bootstrap 置信区间与适用边界

原论文虽然在 Table 6 报告了站点容量拥堵（$\kappa=2$）和无人机电池续航限制下的退化结果，但**官方开源仓库并未提供这两项物理约束的代码实现**。我们在不改动上游源码的前提下，于 [`experiments/sync_dual_moe.py`](experiments/sync_dual_moe.py) 中重建了 `ConstrainedRelayEnvLADE`（站点并发周转容量 $\kappa=2$、无人机满续航 $E_{\max}=28\text{ km}$、安全返站余量 $\delta_{\text{safe}}=4\text{ km}$、地面空闲机会式换电，以及与原论文 Table 6 退化幅度对齐的排队等待代价 $w_{\text{cong}}=0.5$ 和低电紧急换电代价 $w_{\text{bat}}=1.0$），并在**杭州全部 20 个测试日（4,400 单）**上对冻结预训练权重执行了零样本挂载消融评测（完整逐日数据见 [`results_data/lade_hz_20days_constrained.csv`](results_data/lade_hz_20days_constrained.csv)）：

| 策略名称（杭州 20 天 / 4,400 单受限测试均值） | 原始净收益 `RawObj` ↑ | 日均站点超容 `CongViol` ↓ | 日均低电换电 `BatViol` ↓ | 受限净收益 `NetObj (0.5, 1.0)` ↑ | 三阶段总完成率 `Comp.` ↑ | 机制行为表现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Nearest`（最近贪心规则） | 383.42 | 251.00 | **37.85** | 220.07 | 34.09% | 无人机大量闲置少飞故换电少，但骑手盲目扎堆近站且完成率极低 |
| `PSM (prob_heuristic)`（纯先验软掩码） | 317.46 | 173.30 | 90.05 | 140.76 | 55.75% | 高频盲目发车导致空驶与违约双重损耗，净收益垫底 |
| `MoE-Pointer + SD-2`（仅加原对偶软掩码） | 576.70 | 158.50 | 92.15 | 405.30 | 66.91% | 仅在输出端强行压制热点站引入绕行折损（`-7.81` RawObj） |
| `MoE-Pointer (Vanilla)`（原版模型） | 584.51 | **155.45** | 91.85 | **414.93** | 67.25% | 高吞吐基准，但在第 1 号日等高峰实例上出现峰值 13 辆集中排队 |
| **`SyncDual-MoE (SD-1 双条件门控 + SD-2 软掩码)`** | **585.21** | 160.00 | **91.05** *(高吞吐最低)* | **414.16** | **67.30%** | **双条件门控补偿了软掩码绕行损失（相比仅 `SD-2` 净增 `+8.85`，20 天中 11 天占优）** |

![杭州全量 20 天核心组件消融、紧约束渐进对比与违约代价敏感性曲线](report_assets/constrained_ablation_ci.png)

### 5.1 差值的不确定性与诚实边界（20,000 次配对 Bootstrap 检验）

我们在 20 个杭州测试日之间进行有放回配对重采样 **20,000 次**（固定随机种子 `42`，结果保存在 [`results_data/bootstrap_ci_summary.json`](results_data/bootstrap_ci_summary.json)）：
- **`SyncDual-MoE` 相对 `Nearest` 基线**：受限净收益平均提高 **`+194.09`**，95% 百分位置信区间为 **`[+107.47, +271.03]`**（20 天中 **18 胜 2 负**，统计显著占优）；
- **`SyncDual-MoE (SD-1 + SD-2)` 相对仅加软掩码 `SD-2`**：加入双条件专家门控（将订单分配、骑手路由、无人机跨站专有专家激活均值从静态 `0.047` 自适应抬升至 `0.071 / 0.155 / 0.235`）使净收益平均回升 **`+8.85`**（20 天中 **11 胜 9 负**），并使无人机紧急换电违约进一步下降 `-1.10` 次/天；
- **零样本挂载的局限与下一步**：相对原版 `MoE-Pointer`，在**未做受限环境 PPO 重训练**的零样本挂载条件下，`SyncDual-MoE` 虽然在原始净收益（`+0.70`）、订单完成率（`+0.05%`）和电池违约（`-0.80` 次/天，区间 `[-2.35, +0.70]`）上略优，并在第 1 号测试日单日净增 `+120.6` 分，但 20 天平均受限净收益差值为 `-0.78`，95% 配对置信区间 **`[-73.44, +71.54]` 跨过零**（10 胜 10 负）。这一结果给出了非常清晰的科学边界：**仅在推理期附加启发式对偶门控权重，无法在不经受限策略梯度训练的情况下根除高密度机队的站点拥堵；必须在训练期启用完整 `SD-1..SD-4` 原对偶 PPO 闭环更新（仓库已提供 `run_course_verify.py --retrain` 接口），并在未参与设计的上海（`LaDe-sh`）和重庆（`LaDe-cq`）测试集上做独立跨城检验**。

---

## 6. 安装说明、数据集准备、依赖矩阵、运行命令行与一键离线复核

### 6.1 环境与依赖说明（含 Windows + Python 3.11 实测避坑指南）

- **原仓库依赖冲突说明**：原作者 `environment.yml` 面向 Linux + Python 3.9，但 `requirements.txt` 同时锁死了 `numpy==2.4.2` 与 `pandas==3.0.1`（二者均要求 **Python ≥ 3.11**，直接执行 `pip install -r requirements.txt` 会在 Python 3.9/3.10 下报错）。
- **本机实测通过的依赖版本矩阵（Windows 11, Python 3.11.16, 16 核 CPU / RTX 3050 Laptop）**：

| 依赖库 | 本机实测版本 | 核心用途说明 |
| :--- | :--- | :--- |
| `python` | `3.11.16` | 运行时环境（同时兼容 `numpy>=2.4` 与 `pandas>=3.0`） |
| `torch` | `2.15.0+cpu`（GPU 推荐 `>=2.5+cu124`） | SSRA 编码器、Task-Aware MoE 指针解码器、PPO 训练与 `SyncDual-MoE` 扩展 |
| `numpy` / `pandas` | `2.4.6` / `3.1.0` | 数组重采样、配对 Bootstrap 统计与菜鸟 `LaDe` CSV 轨迹网格化预处理 |
| `matplotlib` / `PyYAML` | `3.11.2` / `6.0.3` | 城市节点/起降站空间分布图渲染与 `envs/config/*.yaml` 解析 |
| `gymnasium` / `dm-tree` | `1.2.x` / `0.1.9` | 向量化强化学习环境接口与嵌套观测字典张量批处理 |
| `tensorboardX` / `setproctitle` / `wandb` | `2.6.x` / `1.3.x` / `0.2x` | 训练标量记录（默认 `--use_wandb` 关闭，无需联网登录） |
| `ortools` / `requests` | `9.x` / `2.32.x` | Rolling-Horizon `cpsat` 求解器基线及查新 Agent 联机 API 请求 |

```powershell
# 1. 克隆本 Fork 仓库并进入根目录
git clone https://github.com/yexy1/MoE-Pointer.git
cd MoE-Pointer

# 2. 创建并激活 Python 3.11+ 虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. 安装 PyTorch（有 NVIDIA 显卡建议装 CUDA 版；无独立显卡直接装 CPU 版即可完整复核）
pip install torch --index-url https://download.pytorch.org/whl/cu124
# 或纯 CPU：pip install torch

# 4. 安装项目与查新 Agent 所需依赖
pip install numpy pandas matplotlib PyYAML dm-tree gymnasium tensorboardX setproctitle wandb ortools requests python-dotenv
```

---

### 6.2 菜鸟 `LaDe` 真实城市物流数据集准备与预处理

1. 从 HuggingFace 公开数据集 [Cainiao-AI/LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe/tree/main) 下载 `pickup/` 与 `delivery/` 目录下的城市订单文件（`pickup_hz.csv`, `delivery_hz.csv`，以及可选的 `sh`, `cq`，合计约 1.41 GB），放置到 `data/LADE/pickup/` 和 `data/LADE/delivery/`。
2. 运行预处理脚本离散化 $12\text{km}\times 12\text{km}$ 主城核心区网格、筛选 Top-40 活跃节点与 6 座起降站并生成训练/测试张量：

```powershell
.\.venv\Scripts\python.exe ./data/LADE/lade_process.py --city hz --draw
# 生成 data/LADE/processed/hz_{train,test}_node40_station6_totreq220_mindist10.pt 及分布图
```

---

### 6.3 完整命令行配置清单（离线秒级复核 / 查新交互 / 原论文全量训练 / CPU 多核复现）

#### A. 一键离线复核与单元测试（无需外网、无需 API Key、无需 GPU，约 1 秒完成）

```powershell
# 编译校验 16 个核心源码文件与 45 处公式标签、核对 SHA-256 数据清单、重算 20 天配对 Bootstrap CI 并运行全部 15 项单元测试
.\.venv\Scripts\python.exe -B -X utf8 run_course_verify.py

# 自定义拥堵与低电换电违约代价权重，离线重算杭州 20 天各策略净收益排序
.\.venv\Scripts\python.exe -B -X utf8 run_course_verify.py --penalty-cong 2.0 --penalty-bat 5.0
```

#### B. 查新 Agent 交互式反例证伪与综述生成命令

```powershell
# 1. 检验宽泛设想（立即触发 CN113283827A / MVMoE 等单篇反例） vs 检验 SyncDual-MoE 完整组合（0 单篇反例）
.\.venv\Scripts\python.exe -B -X utf8 -m agent开发.research_agent.agent challenge "两级配送 无人机 深度强化学习"
.\.venv\Scripts\python.exe -B -X utf8 -m agent开发.research_agent.agent challenge "双条件约束对偶门控 原对偶软掩码 阶段积压势能塑形 自回归跨站接力"

# 2. 按类别检索本地结构化证据卡与学术/专利快照
.\.venv\Scripts\python.exe -B -X utf8 -m agent开发.research_agent.agent search "站点拥堵 电池续航 混合专家" --kind patent

# 3. 从核验快照一键重建《agent产生的相关进展综述.md》并执行 CitationGuardrail 50 条引文零幻觉审计（加 --refresh 可重新联网检索）
cd agent开发
..\.venv\Scripts\python.exe -B -X utf8 -m research_agent.agent run
cd ..
```

#### C. 原论文全量 GPU 训练命令与本机 CPU 多核快速复现 / 消融命令

```powershell
# [原论文 GPU 全量配置] 合成集 Synthetic-Small / Synthetic-Large 与真实集 LaDe-hz
python train_dmpdp.py --env_config_path envs/config/synthetic_small.yaml --num_episodes 8192 --max_grad_norm 5 --n_rollout_threads 64 --mini_batch_size 256 --lr 3e-5 --eval_episodes 64
python train_dmpdp.py --env_config_path envs/config/synthetic_large.yaml --num_episodes 8192 --max_grad_norm 2 --n_rollout_threads 64 --mini_batch_size 64 --lr 3e-5 --eval_episodes 64 --clip_param 0.1
python train_dmpdp.py --env_config_path envs/config/lade.yaml --dataset hz --num_episodes 8192 --max_grad_norm 1 --n_rollout_threads 64 --mini_batch_size 64 --lr 2e-5 --eval_episodes 64

# [本机 CPU 8 线程快速训练与全量 20 天评估]（开启 --n_training_threads 8 提速 6 倍，--eval_episodes 20 消除子集截断）
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/lade.yaml --dataset hz --algorithm moe_pointer --num_episodes 12 --n_rollout_threads 4 --mini_batch_size 16 --n_training_threads 8 --lr 2e-5 --max_grad_norm 1 --eval_episodes 20 --eval_interval 1 --save_interval 1
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/lade.yaml --dataset hz --algorithm moe_pointer --model_path "results\dmpdp\lade-hz\moe_pointer\run0\models\transformer_best.pt" --only_eval --eval_episodes 20 --n_training_threads 8

# [核心组件消融开关] 在上述命令后附加：
#   --not_use_relation   关闭 SSRA 时空语义关系注意力 (w/o SSRA)
#   --not_use_moe        关闭 Task-Aware MoE 退化为单 FFN (w/o MoE)
#   --not_use_ar         关闭自回归链式解码与 KV-Cache (w/o AR)
```

---

## 7. 论文公式对应源码注释清单与零侵入 Git 审计核验

为确保对原作者模型的修改清晰可查，本项目遵循**“上游核心目录纯注释化、课程创新扩展模块化隔离”**原则：原作者目录下的 5 个核心源码文件**仅添加了与原论文 Eq. (1)–(33) 一一对应的 `# [Paper Eq. (X)]` 中文公式注释，未篡改任何一行原有计算逻辑**；本课题新增的受限环境、`SD-1..SD-4` 扩展模块与评测脚本全部独立存放在 [`experiments/`](experiments/)、[`agent开发/`](agent开发/) 与 [`run_course_verify.py`](run_course_verify.py) 中。

### 7.1 已添加公式注释的源码文件汇总

1. **[`envs/env.py`](envs/env.py#L564-L586)**：标注 **Eq. (22)** 三阶段 `1:5:10` 奖励塑形即时奖励计算与 **Eq. (2)** 全局净收益目标 `Obj.` 的单步增量 `infos["stage3_rewards"]`。
2. **[`algorithms/moe_pointer_transformer.py`](algorithms/moe_pointer_transformer.py#L85-L716)**：完整标注 **Eq. (1)、Eq. (3)–(9)、Eq. (11)–(19)、Eq. (23)–(28)** 共 24 处公式锚点，覆盖五类异构实体特征投影、空间距离与三类跨实体语义关系矩阵构建、Critic 全局价值预测头、三阶段自回归指针解码、PSM 先验软掩码及联合对数概率链式累加。
3. **[`algorithms/component/models.py`](algorithms/component/models.py#L87-L179)**：标注 **Eq. (10)** `SSRA` 多头关系偏置注意力注入，以及 **Eq. (20)–(21)** `MoEFFN` 门控系数与共享/阶段专有专家加权融合。
4. **[`utils/replay_buffer.py`](utils/replay_buffer.py#L86-L105)**：标注 **Eq. (29)** `GAE` 广义优势估计逆序递推与 `ValueNorm` 反归一化。
5. **[`algorithms/mat_trainer.py`](algorithms/mat_trainer.py#L34-L115)**：标注 **Eq. (30)–(33)** PPO 重要性采样似然比、裁剪替代 Actor 损失、Critic 价值回归损失及带熵正则的联合总损失。
6. **[`experiments/sync_dual_moe.py`](experiments/sync_dual_moe.py#L103-L232)**：标注本课题扩展公式 **`SD-1` 至 `SD-4`**（双条件约束对偶 MoE 门控、原对偶动态指数软掩码、阶段积压自适应势能塑形、在线投影对偶梯度上升）。

### 7.2 源码注释片段示例与 Git 复核命令

摘自 [`algorithms/component/models.py#L87-L97`](algorithms/component/models.py#L87-L97) 与 [`#L161-L179`](algorithms/component/models.py#L161-L179)：

```python
# [Paper Eq. (10)] 时空语义关系注意力 SSRA(X, B) = softmax((X W_Q)(X W_K)^T / sqrt(d_k) + B) (X W_V)
# 将多头关系偏置矩阵 B (qkfeat 经线性投影至 n_head 维) 注入注意力 logits 后再缩放并 Softmax
att = (q @ k.transpose(-2, -1)) # (B, nh, L_kv, L_q)
if qkfeat is not None:
    assert qkfeat.shape == torch.Size((B, L, k.shape[-2], self.qkfeat_dim))
    if self.qkfeat_proj is not None:
        qkfeat = self.qkfeat_proj(qkfeat)
    att = att + qkfeat.permute(0, 3, 1, 2) * 1.
att = att * (1.0 / math.sqrt(k.size(-1)))
```

在仓库根目录执行以下 Git 命令，可逐条复核自原作者基线提交 `3bcf875` 以来的全部分支历史，并验证对上游算法目录所做的修改 100% 仅为公式注释：

```powershell
git log --graph --oneline --decorate 3bcf875..HEAD
git diff 3bcf875..HEAD -- envs algorithms utils
git diff --check 3bcf875..HEAD
```
