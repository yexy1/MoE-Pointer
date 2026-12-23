# MoE-Pointer 课程综合报告（KDD 2026）

> **论文题目**：*MoE-Pointer: Seq2Seq Reinforcement Learning for Dynamic Multi-Echelon Pickup-and-Delivery with Courier–Drone Relay*
> **作者单位**：Rui Bai, Jingyuan Wang*（北京航空航天大学）, Lu Zhen（上海大学）
> **发表会议**：Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (**KDD '26**, August 9–13, 2026, Jeju Island, Republic of Korea)，pp. 12255–12266（**近 12 个月内 CCF A 类会议**）
> **论文 DOI**：[10.1145/3770855.3818924](https://doi.org/10.1145/3770855.3818924) · **PDF 直链**：[paper-db-3023dcdf30cc.pdf](https://bigscity.ai/downloads/papers/paper-db-3023dcdf30cc.pdf)
> **原始仓库（Upstream）**：[https://github.com/luiluizi/MoE-Pointer](https://github.com/luiluizi/MoE-Pointer)
> **个人考核 Fork 仓库（网址 3）**：[https://github.com/yexy1/MoE-Pointer](https://github.com/yexy1/MoE-Pointer)
> **Agent 相关进展综述与发明专利级创新方案**：[`agent开发/agent产生的相关进展综述.md`](agent开发/agent产生的相关进展综述.md)（Agent 源码位于 [`agent开发/research_agent/`](agent开发/research_agent/)）

---

## 目录

1. [论文总结与方法流程图（标注创新点位置）](#1-论文总结与方法流程图标注创新点位置)
2. [论文公式与程序代码文件名及行数对照表（Eq. 1–33）](#2-论文公式与程序代码文件名及行数对照表eq-133)
3. [安装说明、数据集准备、依赖说明与运行配置命令行](#3-安装说明数据集准备依赖说明与运行配置命令行)
4. [本机实测运行结果与截图](#4-本机实测运行结果与截图)
5. [论文公式对应源码注释说明与验证](#5-论文公式对应源码注释说明与验证)

---

## 1. 论文总结与方法流程图（标注创新点位置）

### 1.1 论文核心总结

- **【困难/问题】**
  在骑手—无人机接力协同配送场景中，每个动态到达的订单必须依次经过“第一英里骑手取件送至起飞站点 → 无人机跨站点空运接力 → 最后一英里骑手送达目的地”三个阶段，论文将其形式化定义为**动态多级取送货问题（DM-PDP）**。该问题面临两大核心困难：
  1. **跨阶段强耦合依赖（Cross-stage Dependency）**：上游调度结果直接决定下游阶段的可行性与时效性，孤立优化单个阶段难以保证全局收益最优；
  2. **阶段间显著异构分化（Stage-wise Differentiation）**：不仅涉及骑手、无人机、普通节点、起降站点与动态订单等多类异构实体的复杂交互，而且各阶段在载重容量、行驶速度与拓扑约束（无人机仅能在站点间飞行）上差异显著。
  与此同时，传统运筹学精确求解或元启发式方法在滚动时域（Rolling-Horizon）动态求解中存在订单缓冲延迟与计算复杂度过高的瓶颈；现有强化学习方法多面向单级取送货问题，强行套用到多级场景往往需要拆解为相互独立的子问题，既无法实现多阶段端到端联合优化，也未能显式建模阶段异构差异；此外，多实体联合动作空间呈指数级膨胀，严重阻碍强化学习探索与收敛。

- **【创新点】**
  论文提出统一端到端强化学习框架 **MoE-Pointer**，通过四项核心创新协同解决上述难题：
  1. **【创新点 1】Seq2Seq 统一自回归联合决策（Autoregressive Pointer Decoding）**：将 DM-PDP 建模为马尔可夫决策过程并重构为序列到序列（Seq2Seq）生成任务，基于 Transformer 编码器提取全局异构实体表征，再利用指针解码器按“订单分配 → 骑手路径 → 无人机路径”顺序自回归生成联合动作序列，并以动作嵌入反馈与概率链式分解实现端到端多阶段联合优化；
  2. **【创新点 2】时空语义关系注意力（SSRA, Spatio-Semantic Relational Attention）**：在表征层显式构建全局实体关系偏置矩阵 $B \in \mathbb{R}^{L \times L}$，对同域实体对注入连续空间距离偏置，对跨类实体对（车辆—订单、订单—节点、车辆—节点）注入可学习离散语义关系偏置，并将其叠加至多头注意力 logits，突破标准全连接自注意力忽略物流异构拓扑结构的局限；
  3. **【创新点 3】任务感知混合专家前馈网络（Task-Aware MoE FFN）**：在解码器决策层将传统单一 FFN 解耦为 1 个共享专家 $E_s$ 与 3 个阶段专有专家 $\{E_r, E_c, E_d\}$，依据当前解码阶段（订单分配 / 骑手路由 / 无人机路由）路由激活对应专有专家，并通过 Sigmoid 门控系数 $\lambda_\tau$ 自适应融合通用上下文与阶段专属策略，消除多任务参数干扰与负迁移；
  4. **【创新点 4】先验引导软掩码（PSM, Prior-Guided Soft Mask）与阶段奖励塑形**：针对指数级联合动作空间探索困难与取/送件候选节点数量失衡问题，在订单分配阶段按骑手剩余容量比引入负载均衡软掩码、在车辆路由阶段引入取/送件概率平衡软掩码调制解码分布，同时结合阶段完成中间奖励塑形与 PPO（GAE + 全局状态价值 Critic）实现稳定高效训练。

- **【原文 Contribution（逐字保留，未缩写或改写）】**
  > Our main contributions are summarized as follows:
  > - To our knowledge, this is the first end-to-end reinforcement learning framework specifically designed to solve the Dynamic Multi-Echelon Pickup and Delivery Problem.
  > - We propose MoE-Pointer, a unified Seq2Seq framework that achieves end-to-end joint optimization by modeling the joint action probability via auto-regressive decoding.
  > - We design a Spatio-Semantic Relational Attention module and a Task-Aware MoE module to address stage-wise differentiation, explicitly encoding heterogeneous entity relations and learning stage-specific decision policies.
  > - Experiments demonstrate that MoE-Pointer consistently outperforms various baselines in solution quality, while achieving substantially lower decision time than operations research solvers.

---

### 1.2 论文方法流程图（创新点标注在对应模块位置）

下图完整展示了 `MoE-Pointer` 从动态环境状态输入到三阶段自回归动作输出及 PPO 策略更新的端到端流程，并将**【创新点 1】至【创新点 4】**精准标注在对应架构模块位置：

```mermaid
flowchart TB
    ENV["动态多级取送货环境 DM-PDP (envs/env.py)<br/>实时状态 s_t: 节点/站点、骑手、无人机、动态订单、全局时间步"]

    subgraph ENC["阶段一：异构实体编码器 Transformer Encoder (5 Layers)"]
        direction TB
        PROJ["异构实体线性投影 Eq.(3)-(6)<br/>Nodes E^(n), Requests E^(r), Couriers E^(c), Drones E^(d), Global e^(g)<br/>拼接统一序列 E_t Eq.(7)"]
        REL["构建全局关系偏置矩阵 B ∈ R^(L×L)<br/>• 空间距离偏置 MLP^(spa)(dist) Eq.(8)<br/>• 跨类语义偏置 VN / RN / VR Eq.(9)"]
        SSRA["★ 【创新点 2】时空语义关系注意力 SSRA Eq.(10)<br/>softmax((Q K^T)/sqrt(d_k) + B) V<br/>显式编码异构实体空间与逻辑交互"]
        UNPACK["编码输出表征解包 H_t Eq.(11)<br/>{h^(g), H^(n), H^(r), H^(c), H^(d)}"]
        PROJ --> SSRA
        REL --> SSRA
        SSRA --> UNPACK
    end

    subgraph CRITIC["全局价值基线分支 Critic"]
        VAL["状态价值估计 V_phi(s_t) = MLP_phi(h^(g)) Eq.(27)-(28)<br/>基于全局表征降低策略梯度方差"]
    end

    subgraph DEC["阶段二：★ 【创新点 1】Seq2Seq 自回归指针解码器 (3 Layers, KV-Cache)"]
        direction TB
        MOE["★ 【创新点 3】任务感知混合专家 Task-Aware MoE FFN Eq.(20)-(21)<br/>共享专家 E_s + 专有专家 {E_r, E_c, E_d} 按阶段路由激活<br/>自适应门控融合: y_m = (1 - λ_τ)E_s(x_m) + λ_τ E_τ(x_m)"]

        S1["子阶段 1: 订单分配 Request Assignment Eq.(12)-(14)<br/>Query: q^(r)_m → Pointer 匹配候选骑手 H^(c)<br/>激活专家 E_r + 动作嵌入反馈 h^(c)_{a_m}"]
        S2["子阶段 2: 骑手路径 Courier Routing Eq.(15)-(16)<br/>条件序列 S^(c) = S^(r) || 骑手历史 → Pointer 匹配节点 H^(n)<br/>激活专家 E_c + 动作嵌入反馈 h^(n)_{a_k}"]
        S3["子阶段 3: 无人机路径 Drone Routing Eq.(17)-(18)<br/>条件序列 S^(d) = S^(c) || 无人机历史 → Pointer 匹配站点 H^(n_sta)<br/>激活专家 E_d + 完整链式概率分解 P(A_t) Eq.(19)"]

        PSM["★ 【创新点 4】先验引导软掩码 PSM Eq.(23)-(26)<br/>• 订单分配负载均衡权重 spa_k / cap_k Eq.(23)-(24)<br/>• 车辆路由取/送件探索平衡权重 Eq.(25)-(26)<br/>调制最终采样分布 P = M · P_dec"]

        MOE -.嵌入每一层 DecodeBlock.-> S1
        MOE -.嵌入每一层 DecodeBlock.-> S2
        MOE -.嵌入每一层 DecodeBlock.-> S3
        S1 -->|"条件依赖 + 动作反馈"| S2
        S2 -->|"条件依赖 + 动作反馈"| S3
        S1 --> PSM
        S2 --> PSM
        S3 --> PSM
    end

    subgraph PPO["阶段三：奖励塑形与 PPO 联合优化 (utils/replay_buffer.py & algorithms/mat_trainer.py)"]
        direction LR
        REW["阶段奖励塑形 r_t Eq.(22)<br/>α_1=0.1(一阶段), α_2=0.5(二阶段), 1.0(终阶段) - 成本<br/>评估目标 Obj. Eq.(2)"]
        GAE["广义优势估计 GAE Eq.(29)<br/>计算优势函数 Â_t 与回报目标"]
        LOSS["PPO 裁剪联合损失 Eq.(30)-(33)<br/>L(θ,φ) = L_actor(θ) + α·L_critic(φ) - β·H(π)"]
        REW --> GAE --> LOSS
    end

    ENV --> PROJ
    ENV --> REL
    UNPACK --> VAL
    UNPACK --> S1
    PSM -->|"输出联合动作序列 A_t = π(X_t, θ) Eq.(1)"| ENV
    ENV -->|"环境步进 (r_t, s_{t+1}, done)"| REW
    VAL --> GAE
    LOSS -->|"反向传播与梯度裁剪更新参数 θ, φ"| ENC
    LOSS -->|"反向传播与梯度裁剪更新参数 θ, φ"| DEC

    style SSRA fill:#e0f2fe,stroke:#0284c7,stroke-width:2px
    style MOE fill:#fef3c7,stroke:#d97706,stroke-width:2px
    style PSM fill:#dcfce7,stroke:#16a34a,stroke-width:2px
    style DEC fill:#f8fafc,stroke:#6366f1,stroke-width:2px
```

---

## 2. 论文公式与程序代码文件名及行数对照表（Eq. 1–33）

下表将论文正文 **Eq. (1)–(27)** 与附录 A **Eq. (28)–(33)** 全部 33 个公式逐一映射到本仓库源码文件的精确行号（行号为添加公式注释后的最新仓库行号，点击链接可直接在 GitHub 定位到对应代码段）：

| 论文公式编号 | 公式核心含义与数学表达 | 对应程序代码文件名及行号（可点击） | 代码实现要点说明 |
| :--- | :--- | :--- | :--- |
| **Eq. (1)** | 统一 Seq2Seq 联合策略模型 $A_t = \pi(X_t, \theta)$ | [`algorithms/moe_pointer_transformer.py#L85-L95`](algorithms/moe_pointer_transformer.py#L85-L95) | `MoEPointerTransformer.forward` 接收全局异构观测字典 `obs`，端到端输出联合动作序列 `actions`、`log_prob` 与 `values` |
| **Eq. (2)** | 全局累计净收益目标 $\text{obj} = \sum_{m \in \mathcal{R}_F} \text{val}_m - \sum_{t=1}^{T}(\text{cost}_t^{(c)} + \text{cost}_t^{(d)})$ | [`envs/env.py#L580-L586`](envs/env.py#L580-L586) | 单步增量记入 `infos["stage3_rewards"]`，在 `runner/runner.py` 评估阶段按时间步累加得到论文指标 `Obj.` |
| **Eq. (3)** | 节点/站点特征投影 $e_{i,t}^{(n)} = [x_i \| y_i \| \eta_{i,t}^o \| \eta_{i,t}^d] W^{(n)}$ | [`algorithms/moe_pointer_transformer.py#L104-L110`](algorithms/moe_pointer_transformer.py#L104-L110) | 将节点上的骑手数、无人机数、起点订单数、终点订单数经 `BatchNorm1d` 与线性层 `node_proj_in` 映射至 $d_h=128$ |
| **Eq. (4)** | 订单特征投影 $e_{m,t}^{(r)} = (\text{val}_m \| \text{vol}_m) W^{(r)}$ | [`algorithms/moe_pointer_transformer.py#L122-L126`](algorithms/moe_pointer_transformer.py#L122-L126) | 拼接可见订单收益 `value` 与体积 `volumn`，经 `request_bn` 和 `request_proj_in` 投影 |
| **Eq. (5)** | 骑手与无人机特征投影 $e_{k,t}^{(c)}, e_{u,t}^{(d)}$ | [`algorithms/moe_pointer_transformer.py#L112-L120`](algorithms/moe_pointer_transformer.py#L112-L120) | 骑手拼接 `(capacity, space, time_left)` 经 `courier_proj_in`；无人机取 `time_left` 经 `drone_proj_in`（载重固定为 1） |
| **Eq. (6)** | 全局状态特征投影 $e_t^{(g)} = (t \| M_{\text{vis}}) W^{(g)}$ | [`algorithms/moe_pointer_transformer.py#L128-L132`](algorithms/moe_pointer_transformer.py#L128-L132) | 拼接当前时间帧 `frame` 与可见订单数 `n_exist_requests`，经 `global_bn` 与 `global_proj_in` 投影 |
| **Eq. (7)** | 异构实体统一输入序列 $E_t = [e_t^{(g)}, E_t^{(n)}, E_t^{(r)}, E_t^{(c)}, E_t^{(d)}]$ | [`algorithms/moe_pointer_transformer.py#L215-L222`](algorithms/moe_pointer_transformer.py#L215-L222) | 按 `nodes, couriers, drones, requests, global` 拼接张量，加位置编码 `pos_embd` 后输入 `self.encoder` |
| **Eq. (8)** | 空间关系偏置 $b_{m,n} = \text{MLP}^{(\text{spa})}(\text{dist}_{m,n})$ | [`algorithms/moe_pointer_transformer.py#L155-L158`](algorithms/moe_pointer_transformer.py#L155-L158) | 对节点间距离矩阵 `_global["node_node"]` 经 `node_node_bn` 与 `node_node_proj_in` 映射填入关系矩阵 `rel_mat` |
| **Eq. (9)** | 语义关系偏置 $b_{m,n} = E_{\tau_{m,n}}^{(\text{sem})} W_{\kappa_{m,n}}^{(\text{sem})}$ | [`algorithms/moe_pointer_transformer.py#L160-L214`](algorithms/moe_pointer_transformer.py#L160-L214) | 依次构建 `Vehicle-Node (VN)`、`Request-Node (RN)`、`Vehicle-Request (VR)` 三类离散语义嵌入并对称写入 `rel_mat` |
| **Eq. (10)** | 时空语义关系注意力 $\text{SSRA}(X,B) = \text{softmax}\!\left(\frac{(XW_Q)(XW_K)^\top}{\sqrt{d_k}} + B\right)(XW_V)$ | [`algorithms/component/models.py#L87-L106`](algorithms/component/models.py#L87-L106) | `SelfAttention.forward` 将关系矩阵 `qkfeat` 经线性投影至多头维度，注入注意力分数 `att` 后执行缩放与 Softmax |
| **Eq. (11)** | 编码器上下文表征解包 $H_t = [h_t^{(g)}, H_t^{(n)}, H_t^{(r)}, H_t^{(c)}, H_t^{(d)}]$ | [`algorithms/moe_pointer_transformer.py#L224-L230`](algorithms/moe_pointer_transformer.py#L224-L230) | 通过 `all_rep.split(lens, dim=1)` 拆分五类实体上下文表征，并按 `station_mask` 提取起降站点表征 `stations_rep` |
| **Eq. (12)** | 订单分配解码器查询向量 $q_m^{(r)} = \text{Tr}(S^{(r)})[-1]$ | [`algorithms/moe_pointer_transformer.py#L327-L335`](algorithms/moe_pointer_transformer.py#L327-L335) | 调用 `self.decoder.forward(..., use_kvcache=self.use_ar, token_type=TOKEN_REQ_ASSIGN)` 增量获取查询向量 `pointer_hidden` |
| **Eq. (13)** | 订单分配指针分布 $P_{\text{dec}}(A_m^{(r)} = c_1,\dots,c_K) = \text{softmax}(q_m^{(r)} H^{(c)\top})$ | [`algorithms/moe_pointer_transformer.py#L348-L355`](algorithms/moe_pointer_transformer.py#L348-L355) | `pointer_hidden` 与含“不分配”占位符的骑手表征 `couriers_rep_with_nopickup` 做点积并 Softmax |
| **Eq. (14)** | 订单分配动作嵌入反馈 $S^{(r)} = (h_1^{(r)}, h_{a_1}^{(c)}, \dots)$ | [`algorithms/moe_pointer_transformer.py#L398-L407`](algorithms/moe_pointer_transformer.py#L398-L407) | 将已选骑手表征写入 `last_action_rep` 反馈给下一步解码，并实时扣减 `cur_spaces_courier` |
| **Eq. (15)** | 骑手路由条件解码序列 $S^{(c)} = S^{(r)} \| (h_1^{(c)}, h_{a_1}^{(n)}, \dots, h_k^{(c)})$ | [`algorithms/moe_pointer_transformer.py#L468-L492`](algorithms/moe_pointer_transformer.py#L468-L492) | 沿用 `S^(r)` 的 KV-Cache，拼接当前骑手表征与上一步动作嵌入，传入 `TOKEN_COURIER_NEXT` 路由解码 |
| **Eq. (16)** | 骑手路由指针分布 $P_{\text{dec}}(A_k^{(c)} = n_1,\dots,n_N) = \text{softmax}(q_k^{(c)} H^{(n)\top})$ | [`algorithms/moe_pointer_transformer.py#L493-L500`](algorithms/moe_pointer_transformer.py#L493-L500) | `pointer_hidden` 与全部节点表征 `nodes_rep` 点积并经 Softmax 输出候选节点原始概率 |
| **Eq. (17)** | 无人机路由条件解码序列 $S^{(d)} = S^{(c)} \| (h_1^{(d)}, h_{a_1}^{(n)}, \dots, h_u^{(d)})$ | [`algorithms/moe_pointer_transformer.py#L640-L661`](algorithms/moe_pointer_transformer.py#L640-L661) | 延续 `S^(c)` 的完整 KV-Cache 历史，输入无人机表征并指定 `token_type=TOKEN_DRONE_NEXT` |
| **Eq. (18)** | 无人机路由指针分布 $P_{\text{dec}}(A_u^{(d)} = n_{s_1},\dots,n_{s_{N'}}) = \text{softmax}(q_u^{(d)} H^{(n_{\text{sta}})\top})$ | [`algorithms/moe_pointer_transformer.py#L662-L666`](algorithms/moe_pointer_transformer.py#L662-L666) | 仅与起降站点表征 `stations_rep` 做指针点积，天然满足无人机只能在站点间飞行的拓扑约束 |
| **Eq. (19)** | 联合动作概率链式分解 $P(A_t) = \prod P(A_m^{(r)}|\cdot)\prod P(A_k^{(c)}|\cdot)\prod P(A_u^{(d)}|\cdot)$ | [`algorithms/moe_pointer_transformer.py#L393-L396`](algorithms/moe_pointer_transformer.py#L393-L396)<br/>[`#L568-L571`](algorithms/moe_pointer_transformer.py#L568-L571)<br/>[`#L709-L713`](algorithms/moe_pointer_transformer.py#L709-L713) | 在对数概率空间依次将订单分配、骑手路由、无人机路由三段有效动作的 `cate.log_prob(action)` 累加到 `log_prob` |
| **Eq. (20)** | Task-Aware MoE 自适应门控系数 $\lambda_\tau = \sigma(x_m^{(\tau)} W_o)$ | [`algorithms/component/models.py#L161-L176`](algorithms/component/models.py#L161-L176) | `TaskAwareMoEFFN.forward` 根据 `token_type` 选定专有专家并计算 Sigmoid 门控 `g = torch.sigmoid(self.gate(x))` |
| **Eq. (21)** | 共享与专有专家加权融合 $y_m^{(\tau)} = (1 - \lambda_\tau) E_s(x_m) + \lambda_\tau E_\tau(x_m)$ | [`algorithms/component/models.py#L177-L179`](algorithms/component/models.py#L177-L179) | `y = (1.0 - g) * y_shared + g * y_spec`，在保持跨阶段上下文连续性的同时输出阶段专属表征 |
| **Eq. (22)** | 阶段奖励塑形即时奖励 $r_t = \sum_{\mathcal{R}^{(3)}}\text{val}_m + \alpha_1\sum_{\mathcal{R}^{(1)}}\text{val}_m + \alpha_2\sum_{\mathcal{R}^{(2)}}\text{val}_m - (\text{cost}_t^{(c)}+\text{cost}_t^{(d)})$ | [`envs/env.py#L564-L567`](envs/env.py#L564-L567) | 代码中对三阶段收益采用 `1 : 5 : 10` 缩放（等价于 $\alpha_1=0.1, \alpha_2=0.5$ 整体放大 10 倍）并扣除单步骑手与无人机成本 |
| **Eq. (23)** | 订单分配先验引导软掩码 $M(A_m^{(r)} = c_k) = \frac{\text{spa}_k}{\text{cap}_k}$ | [`algorithms/moe_pointer_transformer.py#L369-L372`](algorithms/moe_pointer_transformer.py#L369-L372) | 按 `cur_spaces_courier / couriers["capacity"] * self.load_balance_weight` 赋予轻载骑手更高先验权重 |
| **Eq. (24)** | 调制后的订单分配最终分布 $P(A_m^{(r)} = c_k) = M(A_m^{(r)} = c_k) \cdot P_{\text{dec}}(A_m^{(r)} = c_k)$ | [`algorithms/moe_pointer_transformer.py#L374-L380`](algorithms/moe_pointer_transformer.py#L374-L380) | `action_probs = action_probs * prior_guided_mask` 并构造 `Categorical` 分布采样/求对数概率 |
| **Eq. (25)** | 车辆路由先验引导软掩码 $M(A_k^{(c)} = n_i) = \frac{\text{cap}_k}{N}$ | [`algorithms/moe_pointer_transformer.py#L538-L550`](algorithms/moe_pointer_transformer.py#L538-L550) | 对取件节点与潜在起飞站点降权（`0.1` + 站点距离启发式）、对送件节点升权（`2.0`），缓解取/送件候选数不均衡 |
| **Eq. (26)** | 调制后的骑手路由最终分布 $P(A_k^{(c)} = n_i) = M(A_k^{(c)} = n_i) \cdot P_{\text{dec}}(A_k^{(c)} = n_i)$ | [`algorithms/moe_pointer_transformer.py#L551-L558`](algorithms/moe_pointer_transformer.py#L551-L558) | 软掩码相乘后归一化 `action_probs / (sum + 1e-6)`，若全零则回退原地保持可行性 |
| **Eq. (27)–(28)** | Critic 状态价值基线 $V_\phi(s_t) = \text{MLP}_\phi(h_g)$ | [`algorithms/moe_pointer_transformer.py#L232-L235`](algorithms/moe_pointer_transformer.py#L232-L235) | 由编码器全局表征 `global_rep` 经 `self.value_linear` 输出标量状态价值 `values`（正文 Eq. 27 与附录 Eq. 28 同一定义） |
| **Eq. (29)** | 广义优势估计（GAE）$\hat{A}_t = \sum_{l=0}^\infty (\gamma\lambda)^l (r_{t+l} + \gamma V_\phi(s_{t+l+1}) - V_\phi(s_{t+l}))$ | [`utils/replay_buffer.py#L86-L105`](utils/replay_buffer.py#L86-L105) | `ReplayBuffer.compute_returns` 逆序迭代计算 TD 残差 `delta` 与折扣累计优势 `gae`，支持 `ValueNorm` 反归一化 |
| **Eq. (30)** | PPO 重要性采样似然比 $\rho_t(\theta) = \frac{\pi_\theta(A_t|s_t)}{\pi_{\theta_{\text{old}}}(A_t|s_t)}$ | [`algorithms/mat_trainer.py#L86-L89`](algorithms/mat_trainer.py#L86-L89) | 对数空间相减取指数 `imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)` |
| **Eq. (31)** | PPO 裁剪替代 Actor 目标 $L_{\text{actor}}(\theta) = \mathbb{E}_t[\min(\rho_t \hat{A}_t, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t)]$ | [`algorithms/mat_trainer.py#L91-L97`](algorithms/mat_trainer.py#L91-L97) | 计算 `surr1`、`surr2` 并取 `-torch.min(surr1, surr2)` 的有限值均值，最小化即实现策略梯度上升 |
| **Eq. (32)** | Critic 价值回归损失 $L_{\text{critic}}(\phi) = (V_\phi(s_t) - (r_{t+1} + \gamma V_\phi(s_{t+1})))^2$ | [`algorithms/mat_trainer.py#L34-L55`](algorithms/mat_trainer.py#L34-L55)<br/>[`#L99-L100`](algorithms/mat_trainer.py#L99-L100) | `MATTrainer.cal_value_loss` 结合 `ValueNorm` 与 GAE 回报 `return_batch` 计算 MSE / Huber 价值回归损失 |
| **Eq. (33)** | Actor-Critic 联合总损失 $L(\theta, \phi) = L_{\text{actor}}(\theta) + \alpha L_{\text{critic}}(\phi)$ | [`algorithms/mat_trainer.py#L104-L115`](algorithms/mat_trainer.py#L104-L115) | `loss = policy_loss - dist_entropy * entropy_coef + value_loss * value_loss_coef`，反向传播并执行梯度范数裁剪 |

---

## 3. 安装说明、数据集准备、依赖说明与运行配置命令行

### 3.1 环境与依赖说明（含 Windows 适配避坑指南）

- **原始仓库声明的环境**：
  - `environment.yml` 面向 Linux + Python 3.9（`torch==2.5.1`、`numpy==1.26.4`、`pandas==2.3.3`）；
  - `requirements.txt` 固定了 `numpy==2.4.2` 与 `pandas==3.0.1`，二者要求 **Python ≥ 3.11**，与 Python 3.9 存在版本冲突。
- **本机实测通过的 Windows 独立虚拟环境配置（Python 3.11.16）**：

| 依赖包 | 实测版本 | 作用说明 |
| :--- | :--- | :--- |
| `python` | `3.11.16` | 运行时环境（兼容 NumPy 2.x 与 Pandas 3.x） |
| `torch` | `2.15.0+cpu`（有 GPU 时建议安装 CUDA 版 `torch>=2.5`） | Transformer、SSRA、Task-Aware MoE 与 PPO 训练 |
| `numpy` / `pandas` | `2.4.6` / `3.1.0` | 矩阵计算与 `LaDe` CSV 物流轨迹预处理 |
| `matplotlib` | `3.11.2` | 节点/站点空间分布可视化（`--draw`） |
| `gymnasium` / `dm-tree` | `1.2.x` / `0.1.9` | 强化学习环境接口与嵌套观测结构批处理 |
| `PyYAML` / `tensorboardX` | `6.0.3` / `2.6.x` | YAML 场景配置解析与训练标量日志 |
| `setproctitle` / `wandb` | `1.3.x` / `0.2x` | 进程命名与可选实验追踪（默认 `--use_wandb` 关闭） |
| `ortools` | `9.x` | 运行 Rolling-Horizon `cpsat` 基线求解器所需 |

- **安装步骤（Windows PowerShell）**：

```powershell
# 1. 克隆个人 Fork 仓库
git clone https://github.com/yexy1/MoE-Pointer.git
cd MoE-Pointer

# 2. 创建独立 Python 3.11 虚拟环境（建议避开 requirements.txt 中的跨版本硬锁定冲突）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. 安装 PyTorch（若有 NVIDIA GPU 建议安装 CUDA 版；纯 CPU 环境直接安装默认版）
pip install torch --index-url https://download.pytorch.org/whl/cu124
# （或纯 CPU）pip install torch

# 4. 安装其余核心依赖
pip install numpy pandas matplotlib PyYAML dm-tree gymnasium tensorboardX setproctitle wandb ortools
```

> **代码细节勘误提示**：原仓库 [`train_dmpdp.py`](train_dmpdp.py#L65) 中有一处拼写笔误（`"cpast"` 误写，实际 `runner/runner.py` 识别的算法名为 `"cpsat"`），使用时如需启用 Rolling-Horizon CP-SAT 求解器需注意该参数名称。

---

### 3.2 真实数据集 `LaDe` 准备与预处理

1. **下载公开数据集**：从 HuggingFace [Cainiao-AI/LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe/tree/main) 下载 `pickup/` 与 `delivery/` 文件夹中的城市订单 CSV 文件（本机已完整下载杭州 `hz`、上海 `sh`、重庆 `cq` 共 6 个 CSV，总计约 1.41 GB）。
2. **放置路径**：将 `pickup` 与 `delivery` 放置（或建立目录联接）至 `data/LADE/pickup/` 与 `data/LADE/delivery/`。
3. **执行数据预处理并绘制城市节点/起降站点分布图**：

```powershell
# 预处理杭州 (hz) 真实物流数据，生成 60 个训练实例与 20 个测试实例（40 节点, 6 站点, 220 订单）
.\.venv\Scripts\python.exe ./data/LADE/lade_process.py --city hz --draw

# 可选：同理处理上海 (sh) 或重庆 (cq)
.\.venv\Scripts\python.exe ./data/LADE/lade_process.py --city sh --draw
.\.venv\Scripts\python.exe ./data/LADE/lade_process.py --city cq --draw
```

预处理完成后将在 `data/LADE/processed/` 下生成：
- `hz_train_node40_station6_totreq220_mindist10.pt`（60 天训练集）
- `hz_test_node40_station6_totreq220_mindist10.pt`（20 天测试集）
- `images/nodes_stations_hz_train_n_node40_n_station6.png`（空间分布图，见第 4 节）

---

### 3.3 运行配置与完整命令行清单

#### (1) 论文全量 GPU 训练配置（与论文 Section 6 / README 一致）

```powershell
# Synthetic-Small (30 节点, 5 站点, 12 骑手, 5 无人机, 150 订单)
python train_dmpdp.py --env_config_path envs/config/synthetic_small.yaml --num_episodes 8192 --max_grad_norm 5 --n_rollout_threads 64 --mini_batch_size 256 --lr 3e-5 --eval_episodes 64

# Synthetic-Large (40 节点, 8 站点, 20 骑手, 12 无人机, 330 订单)
python train_dmpdp.py --env_config_path envs/config/synthetic_large.yaml --num_episodes 8192 --max_grad_norm 2 --n_rollout_threads 64 --mini_batch_size 64 --lr 3e-5 --eval_episodes 64 --clip_param 0.1

# 真实数据集 LaDe-hz (杭州: 40 节点, 6 站点, 20 骑手, 10 无人机, 220 订单)
python train_dmpdp.py --env_config_path envs/config/lade.yaml --dataset hz --num_episodes 8192 --max_grad_norm 1 --n_rollout_threads 64 --mini_batch_size 64 --lr 2e-5 --eval_episodes 64
```

#### (2) 本机 CPU 快速复现与基线对比命令行（已实测跑通）

> **重要性能参数**：源码 `config.py` 默认 `--n_training_threads 1`，在 CPU 环境下会限制 PyTorch 仅用单核导致训练缓慢；开启 `--n_training_threads 8` 后本机 16 核 CPU 采样与训练速度提升约 **6 倍**。

```powershell
# A. Synthetic-Small 基线评估（Nearest 与 PSM 纯启发式）
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/synthetic_small.yaml --algorithm nearest --only_eval --eval_episodes 8 --n_training_threads 8
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/synthetic_small.yaml --algorithm prob_heuristic --only_eval --eval_episodes 8 --n_training_threads 8

# B. Synthetic-Small 训练 MoE-Pointer 并加载最佳权重测试
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/synthetic_small.yaml --algorithm moe_pointer --num_episodes 16 --n_rollout_threads 4 --mini_batch_size 32 --n_training_threads 8 --lr 3e-5 --max_grad_norm 5 --eval_episodes 8 --eval_interval 1 --save_interval 2
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/synthetic_small.yaml --algorithm moe_pointer --model_path "results\dmpdp\synthetic-small\moe_pointer\run1\models\transformer_best.pt" --only_eval --eval_episodes 8 --n_training_threads 8

# C. 真实数据集 LaDe-hz 基线评估 + MoE-Pointer 训练与权重测试
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/lade.yaml --dataset hz --algorithm nearest --only_eval --eval_episodes 8 --n_training_threads 8
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/lade.yaml --dataset hz --algorithm prob_heuristic --only_eval --eval_episodes 8 --n_training_threads 8
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/lade.yaml --dataset hz --algorithm moe_pointer --num_episodes 12 --n_rollout_threads 4 --mini_batch_size 16 --n_training_threads 8 --lr 2e-5 --max_grad_norm 1 --eval_episodes 8 --eval_interval 1 --save_interval 1
.\.venv\Scripts\python.exe train_dmpdp.py --env_config_path envs/config/lade.yaml --dataset hz --algorithm moe_pointer --model_path "results\dmpdp\lade-hz\moe_pointer\run0\models\transformer_best.pt" --only_eval --eval_episodes 8 --n_training_threads 8

# D. 关键消融实验开关（支持直接拼接在上述训练命令后）
#   --not_use_relation   关闭 SSRA 时空语义关系注意力（对应论文 w/o SSRA）
#   --not_use_moe        关闭 Task-Aware MoE（对应论文 w/o MoE）
#   --not_use_ar         关闭自回归解码（对应论文 w/o AR）
```

---

## 4. 本机实测运行结果与截图

### 4.1 实验指标实测汇总表（Windows CPU 实测，`eval_episodes=8`）

| 场景 | 算法 | 训练/配置说明 | 评估耗时 (s) | 一阶段完成率 | 二阶段完成率 | 三阶段总完成率 `Comp.` ↑ | 总营收 `Profit` | 骑手+无人机成本 | 净收益目标 `Obj.` ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LaDe-hz (杭州真实数据)** | `Nearest` | 规则基线（最近贪心） | `5.78` | 96.65% | 35.23% | 32.22% | 803.13 | 447.55 | 355.58 |
| **LaDe-hz (杭州真实数据)** | `PSM (prob_heuristic)` | 纯先验软掩码启发式 | `14.55` | 83.47% | 69.94% | 52.05% | 1307.13 | 1074.94 | 232.19 |
| **LaDe-hz (杭州真实数据)** | **`MoE-Pointer` (Epoch 3 评估)** | **仅 3 轮 PPO 更新（12 eps）** | `30.52` | 90.57% | 77.39% | **65.85%** | **1641.75** | 1081.86 | **559.89** |
| **LaDe-hz (杭州真实数据)** | **`MoE-Pointer` (`--only_eval`)** | **加载 `transformer_best.pt`** | `29.10` | 93.86% | 78.81% | **62.16%** | **1551.75** | 1087.90 | **463.85** |
| **Synthetic-Small** | `Nearest` | 规则基线（最近贪心） | `10.31` | 92.42% | 53.58% | 45.42% | 779.38 | 417.20 | 362.18 |
| **Synthetic-Small** | `PSM (prob_heuristic)` | 纯先验软掩码启发式 | `24.39` | 82.83% | 71.17% | 59.33% | 1030.00 | 553.31 | 476.69 |
| **Synthetic-Small** | `MoE-Pointer` (`--only_eval`) | 4 轮快速验证（16 eps，含 1 轮 warmup） | `15.26` | 81.25% | 72.75% | 42.33% | 723.88 | 558.27 | 165.60 |

**关键实测分析**：
1. **真实城市场景 `LaDe-hz` 上展现极强收敛速度与优势**：`MoE-Pointer`（总参数量 `2,625,422`）在杭州真实数据上仅训练 **3 个 Epoch（12 episodes，总耗时约 5 分钟）**，评估 `Obj.` 即从 Epoch 1 的 `114.48` 跃升至 Epoch 2 的 `359.15` 和 Epoch 3 的 **`559.89`**，三阶段订单完成率 `Comp.` 从 `48.41%` 提升至 **`65.85%`**；独立加载保存权重 `transformer_best.pt` 进行 `--only_eval` 复测获得 `Obj.=463.85`、`Comp.=62.16%`，相比 `Nearest` 基线净收益提升 **+30.45%**、订单完成率提升 **+29.94 个百分点**，相比纯 `PSM` 启发式净收益提升 **+99.77%**（说明仅靠启发式会产生过高空驶成本，而 `MoE-Pointer` 学会了协同抑耗增效）。
2. **学习率 Warmup 对短轮次训练的影响验证**：在 `Synthetic-Small` 快速验证中，`warmup_ratio=0.25` 配合 `16 episodes / 4 threads = 4 epochs` 触发了 `warmup_epoch = 1.0`（第 1 轮学习率接近 0，有效更新极少），而论文全量配置为 `8192 episodes`（128 epochs），因此短轮次下模型尚处于探索初期；而在 `LaDe-hz`（12 episodes / 4 threads = 3 epochs）中 `warmup_epoch = 0.0`，全额学习率直接生效，因此 3 轮内即快速超越所有规则与启发式基线。

---

### 4.2 实测结果可视化与运行截图

#### 图 1：真实数据集 `LaDe-hz`（杭州）预处理生成的 40 节点与 6 个无人机起降站点空间分布图
> 由命令 `python ./data/LADE/lade_process.py --city hz --draw` 真实生成。

![杭州 LaDe-hz 节点与起降站点分布图](report_assets/lade_hz_nodes_stations.png)

#### 图 2：`Synthetic-Small` 与 `LaDe-hz` 基线对比及 `MoE-Pointer` 训练曲线汇总图

![实验实测对比与训练曲线](report_assets/experiment_comparison.png)

#### 图 3：真实数据集 `LaDe-hz` 基线评估、`MoE-Pointer` 训练与 `transformer_best.pt` 推理实测日志截图

![LaDe-hz 实测运行终端截图](report_assets/lade_hz_run.png)

#### 图 4：`Synthetic-Small` 数据集 `MoE-Pointer` 训练及 `--only_eval` 权重加载验证截图

![Synthetic-Small 实测运行终端截图](report_assets/synthetic_small_run.png)

#### 图 5：Research & Patent-Novelty Agent 单元测试与 `CitationGuardrail` 零幻觉审计实测截图
> 对应 [`agent开发/research_agent/`](agent开发/research_agent/) 与 [`agent开发/agent产生的相关进展综述.md`](agent开发/agent产生的相关进展综述.md)，4 项单元测试全部通过，50 条引用（33 篇 DOI 文献 + 11 篇 arXiv + 6 项中国专利）100% 经工具实证溯源，未查实引用为 0。

![Research Agent 验证与引用审计截图](report_assets/research_agent_verify.png)

---

## 5. 论文公式对应源码注释说明与验证

已在以下 **5 个核心源码文件** 的对应算法位置添加了清晰的中文公式注释（统一采用 `# [Paper Eq. (X)] ...` 标记），并全部通过 Python 语法编译检查（`python -m py_compile` 零报错）及上述实机训练/推理验证：

1. [`envs/env.py`](envs/env.py#L564-L586)：标注 **Eq. (22)** 阶段奖励塑形即时奖励 $r_t$ 与 **Eq. (2)** 全局累计净收益目标单步增量 `stage3_rewards`。
2. [`algorithms/moe_pointer_transformer.py`](algorithms/moe_pointer_transformer.py#L85-L716)：标注 **Eq. (1)、(3)–(9)、(11)–(19)、(23)–(28)**，覆盖异构实体投影、空间/语义关系偏置矩阵构建、Critic 状态价值输出、三阶段自回归指针解码、PSM 先验软掩码与联合动作概率链式分解。
3. [`algorithms/component/models.py`](algorithms/component/models.py#L87-L179)：标注 **Eq. (10)** `SSRA` 时空语义关系注意力注入与 **Eq. (20)–(21)** `TaskAwareMoEFFN` 门控与共享/专有专家加权融合。
4. [`utils/replay_buffer.py`](utils/replay_buffer.py#L86-L105)：标注 **Eq. (29)** `GAE` 广义优势估计逆序递推。
5. [`algorithms/mat_trainer.py`](algorithms/mat_trainer.py#L34-L115)：标注 **Eq. (30)–(33)** PPO 重要性采样比、裁剪替代 Actor 损失、Critic 价值回归损失及联合总损失。

典型注释示例（摘自 [`algorithms/component/models.py#L161-L179`](algorithms/component/models.py#L161-L179)）：

```python
# [Paper Sec. 4.3 / Eq. (20)-(21)] 任务感知混合专家 (Task-Aware MoE):
# 共享专家 E_s (self.shared) 与阶段专有专家 Psi = {E_r, E_c, E_d} 按 token_type 路由激活
y_shared = self.shared(x)

if token_type == TOKEN_REQ_ASSIGN:
    y_spec = self.req_assign(x)
elif token_type == TOKEN_COURIER_NEXT:
    y_spec = self.courier_next(x)
elif token_type == TOKEN_DRONE_NEXT:
    y_spec = self.drone_next(x)
...
# [Paper Eq. (20)] 自适应门控系数: lambda_tau = sigma(x_m W_o)
g = torch.sigmoid(self.gate(x))   # [B, L, 1]
# [Paper Eq. (21)] 共享专家与阶段专有专家加权融合: y_m = (1 - lambda_tau) * E_s(x_m) + lambda_tau * E_tau(x_m)
y = (1.0 - g) * y_shared + g * y_spec
```
