# 答辩演示与现场复核指南 (`defense.md`)

[返回项目主页](../README.md) · [课程综合报告](../report.md) · [论文精读笔记](paper_notes.md) · [查新综述报告](../agent开发/agent产生的相关进展综述.md) · [查新检索记录](../agent开发/research_agent/queries.md) · [交互式接力调度沙盘](interactive_demo.html)

---

## 1. 建议 8 分钟答辩讲解节奏

| 时间分配 | 对应章节 / 材料 | 讲解核心与现场演示动作 |
| :---: | :--- | :--- |
| **0:00 – 1:15** | 报告开头与第 1 节 | 从**“杭州真实即时配送中，当武林商圈核心起降站同时涌入 4 架无人机而容量上限 $\kappa=2$ 时，只看距离的先验掩码会发生什么？”**切入，交代 KDD 2026 论文 `MoE-Pointer` 的三阶段空地接力（DM-PDP）背景、CCF A 类会议（2026 年 8 月）核验结果与四大原论文创新点。 |
| **1:15 – 2:45** | 报告第 2 节（公式对照表） | 展示 **Eq. (1)–(33) 原论文公式 + SD-1 至 SD-4 课程扩展公式（共 37 项）**与源码精确行号映射，现场运行 `git diff 3bcf875..HEAD -- envs algorithms utils` 证明对原作者代码的修改严格限定为非侵入式中文公式注释。 |
| **2:45 – 4:15** | 报告第 3 节（复现与三项工程发现） | 汇报复现时发现的**三项评测与工程机制问题**：① `runner.py#L252` 中 `seed + only_eval + 1` 导致训练内验证与 `--only_eval` 车队初始位置偏移；② `envs/env_lade.py` 中 `rng_test.manual_seed(0)` 配合 `--eval_episodes 8` 仅截断评测前 8 个固定置换日（463.85），扩展至**完整 20 天（4,400 单）后同一权重真实净收益达 `607.00`（完成率 `67.75%`）**；③ `1:5:10` 塑形奖励选模与真实净收益 `Obj.` 的偏差（解释为何纯启发式 `PSM` 完成率高但净收益反而低于 `Nearest`）。 |
| **4:15 – 5:30** | 切至浏览器打开 [`docs/interactive_demo.html`](interactive_demo.html) | 现场拖动“核心站队列 $q_2$”和“无人机剩余电量 $e_u$”滑块，直观展示原论文静态门控与距离 PSM 如何盲目扎堆超容站点，而 `SyncDual-MoE` 如何同步抬升专有专家门控 $\lambda_\tau$ 并通过原对偶指数软掩码平滑分流至畅通次近站。 |
| **5:30 – 6:45** | 报告第 4 节 & 终端实时演示 Agent | 现场执行三条无需联网、无需 API Key 的查新 Agent 命令，展示 Agent 如何用单篇完整要素匹配推翻 `H1–H4` 四个宽泛设想（如 `CN113283827A`、`MVMoE`、`CN109032177B`），一步步收窄到 `H5 (SyncDual-MoE)`，并通过 `CitationGuardrail` 实现 50 条引文零幻觉审计。 |
| **6:45 – 8:00** | 报告第 5 节（20 天约束消融与置信区间） | 展示杭州 20 天真实测试集在 $\kappa=2, E_{\max}=28\text{km}$ 紧约束下的消融表、20,000 次配对自助法（Bootstrap）95% 置信区间以及违约惩罚系数敏感性曲线；最后坦诚交代短轮次训练、摘要级专利检索范围与独立城市迁移的局限性。 |

---

## 2. 现场一键离线复核命令（无需联网、无需大模型 API Key、无需 GPU）

在仓库根目录打开 Windows PowerShell 依次执行：

```powershell
# 1. 一键运行语法编译核查、SHA-256 数据清单校验、20 天配对 Bootstrap 置信区间复算与全部单元测试
.\.venv\Scripts\python.exe -B -X utf8 run_course_verify.py

# 2. 现场演示查新 Agent：先抛出宽泛设想触发已有专利/顶会反例，再检验 SyncDual-MoE 完整组合
.\.venv\Scripts\python.exe -B -X utf8 -m agent开发.research_agent.agent challenge "两级配送 无人机 强化学习"
.\.venv\Scripts\python.exe -B -X utf8 -m agent开发.research_agent.agent challenge "双条件约束对偶门控 原对偶软掩码 阶段积压势能塑形 自回归跨站接力"

# 3. 现场改变拥堵与换电违约代价权重，实时观察 20 天杭州测试集上各方案排序与收益变化
.\.venv\Scripts\python.exe -B -X utf8 -m agent开发.research_agent.agent evaluate --penalty-cong 6.0 --penalty-bat 15.0

# 4. 复核 Git 提交历史及对上游源码的纯注释级修改
git log --graph --oneline --decorate 3bcf875..HEAD
git diff 3bcf875..HEAD -- envs algorithms utils
```

---

## 3. 答辩高频追问备答（Q&A）

1. **问：为什么原论文的 `PSM`（纯先验软掩码）在杭州测试集上完成率比 `Nearest` 高近 20 个百分点，净收益 `Obj.` 却更低？**
   - **答**：`Obj.` 只统计在 $T=80$ 步内走完**全部三个阶段**的订单收益并扣除每一步骑手与无人机行驶成本（Eq. 2）。`PSM` 对所有一、二阶段取货点赋予积极探索先验，促使车队高频满负荷跨区奔波，一、二阶段完成率大幅上升，但大量包裹在 $T=80$ 结束时仍滞留在降落站尚未完成第三阶段末端投递——这部分“半成品订单”不产生任何 `Profit`，却消耗了超过两倍的里程成本（`1074.94` vs `447.55`）。而经过 PPO 联合优化的 `MoE-Pointer` 学会了在临近终局时优先收敛第三阶段闭环。

2. **问：为什么训练日志里的评估 `Obj.`（559.89）和单独运行 `--only_eval`（463.85）以及全量 20 天评估（607.00）三个数字不一样？是不是代码有随机性没固定？**
   - **答**：网络推理本身是确定性的（`deterministic=True` 取 `argmax`），差异来自我们对上游源码定位出的两处评测机制细节：① `runner/runner.py#L252` 写了 `seed + only_eval + 1`，训练内验证（`only_eval=False`）用随机种子 `2` 初始化骑手和无人机起始节点，而 `--only_eval`（`only_eval=True`）变成了种子 `3`；② `envs/env_lade.py#L247` 在测试集上每次固定 `rng_test.manual_seed(0)` 置换 20 天测试集后截取前 `eval_episodes` 天，当 `eval_episodes=8` 时只测了前 8 个置换日（恰好包含多天低单价长距订单），而将 `eval_episodes` 设为 `20` 覆盖全部 20 天（4,400 单）后，同一份冻结权重在种子 2 和种子 3 下均稳定达到 `600+` 净收益。

3. **问：`SyncDual-MoE` 对原作者代码做了哪些侵入修改？会不会破坏原论文复现？**
   - **答**：**零侵入**。原作者目录下的 `envs/`、`algorithms/`、`utils/` 仅添加了 `# [Paper Eq. (1)-(33)]` 中文公式注释，未改动任何一行计算逻辑；`SyncDual-MoE` 的约束环境 `ConstrainedRelayEnvLADE`、双条件门控 `DualConditionedMoEFFN`（`SD-1`）、原对偶软掩码钩子（`SD-2`）、自适应势能塑形（`SD-3`）与在线对偶更新器（`SD-4`）全部模块化封装在新增的 [`experiments/sync_dual_moe.py`](../experiments/sync_dual_moe.py) 中，且当约束开关关闭时，单元测试 `test_sd1_dual_conditioned_moe_recovers_base_when_disabled` 严格验证输出与原模型误差小于 `1e-6`。

4. **问：什么实验结果会推翻“应当采用 `SyncDual-MoE` 双条件门控+原对偶软掩码”的结论？**
   - **答**：在站点容量充裕（如 $\kappa \ge 6$）且无人机满电短途（$E_{\max} \ge 60\text{ km}$）的宽松场景下，指数软掩码对次优站点的分流反而会引入额外绕行距离，导致无违约工况下原始收益略微折损；此外，若迁移至上海（`LaDe-sh`）或重庆（`LaDe-cq`）独立测试集且不重新校准目标违约预算 $(\bar{C}_{\text{cong}}, \bar{C}_{\text{bat}})$，对偶乘子可能过度保守或欠惩罚。因此本方案明确限定适用于**存在站点吞吐瓶颈与航程安全边界的受限空地接力场景**。
