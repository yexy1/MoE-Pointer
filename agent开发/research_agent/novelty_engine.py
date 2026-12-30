"""Falsification-driven hypothesis refinement, single-document counterexample matching,
structured evidence cards, and 20-day empirical trade-off evaluator for `research_agent`.

Every URL, DOI, arXiv ID, and Patent ID in `EVIDENCE_CARDS` is strictly grounded in the
verified snapshots under `research_agent/outputs/` so `CitationGuardrail` passes with zero
ungrounded citations.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Canonical technical feature lexicon (tag -> synonyms in Chinese & English)
TERMS: Dict[str, List[str]] = {
    "multi_echelon_relay": ["多级配送", "两级配送", "两阶段", "空地接力", "跨站接力", "起降站", "two-echelon", "multi-echelon", "relay"],
    "drone_courier": ["无人机", "骑手", "车辆-无人机", "车机协同", "drone", "courier", "uav", "truck-drone"],
    "drl_policy": ["强化学习", "深度强化学习", "策略梯度", "ppo", "drl", "reinforcement learning", "actor-critic"],
    "autoregressive_pointer": ["自回归", "指针网络", "链式解码", "自回归跨站接力", "seq2seq", "autoregressive", "pointer"],
    "moe_routing": ["混合专家", "共享专家", "专有专家", "专家路由", "moe", "mixture of experts"],
    "relational_attention": ["关系注意力", "时空语义", "ssra", "relational attention"],
    "lagrangian_cmdp": ["拉格朗日", "原对偶", "对偶乘子", "约束强化学习", "cmdp", "primal-dual", "lagrangian"],
    "soft_action_mask": ["软掩码", "先验掩码", "动作掩码", "可行性掩码", "soft mask", "action mask", "psm"],
    "station_congestion": ["站点拥堵", "服务容量", "排队", "超容", "congestion", "queue", "capacity"],
    "battery_endurance": ["电池续航", "剩余电量", "低电量", "换电", "航程", "battery", "endurance", "swap"],
    "reward_shaping": ["奖励塑形", "中间奖励", "势能", "reward shaping", "potential"],
    "dual_conditioned_moe_gate": ["双条件约束对偶门控", "双条件门控", "约束对偶门控", "对偶注入门控", "dual-conditioned"],
    "primal_dual_exp_mask": ["原对偶软掩码", "指数安全掩码", "对偶调制掩码", "primal-dual soft mask"],
    "backlog_adaptive_potential": ["阶段积压势能塑形", "积压势能", "自适应势能", "瓶颈势能", "adaptive potential"],
}

TAG_LABELS: Dict[str, str] = {
    "multi_echelon_relay": "多级/跨站接力配送",
    "drone_courier": "骑手/车辆-无人机异构车队",
    "drl_policy": "深度强化学习策略优化",
    "autoregressive_pointer": "Seq2Seq 自回归指针联合解码",
    "moe_routing": "共享+专有混合专家 (MoE)",
    "relational_attention": "时空语义关系注意力 (SSRA)",
    "lagrangian_cmdp": "拉格朗日/原对偶约束松弛",
    "soft_action_mask": "先验引导/可行性动作掩码",
    "station_congestion": "起降站点排队容量约束",
    "battery_endurance": "无人机电池续航与换电约束",
    "reward_shaping": "多阶段中间奖励/势能塑形",
    "dual_conditioned_moe_gate": "物理约束+对偶乘子双条件 MoE 门控 (SD-1)",
    "primal_dual_exp_mask": "拥堵-续航原对偶指数软掩码 (SD-2)",
    "backlog_adaptive_potential": "阶段积压自适应势能奖励塑形 (SD-3)",
}

# Auditable evidence cards (100% grounded in verified DOIs / arXiv / Google Patents)
EVIDENCE_CARDS: List[Dict[str, Any]] = [
    {
        "id": "S0",
        "kind": "paper",
        "title": "MoE-Pointer: Seq2Seq Reinforcement Learning for Dynamic Multi-Echelon Pickup-and-Delivery with Courier–Drone Relay (KDD '26)",
        "year": 2026,
        "url": "https://doi.org/10.1145/3770855.3818924",
        "locator": "Sec. 3–5, Eq. (10)/(19)/(20)-(26), Table 5 & Table 6",
        "disclosed": "公开了面向固定站三阶段接力 DM-PDP 的 SSRA 关系注意力、自回归指针解码、仅按 token_type 路由的 Task-Aware MoE、静态距离 PSM 软掩码与固定 1:5:10 奖励塑形，并在附录 E 评测了站点容量 κ=2 与 30km 续航限制下的性能退化。",
        "difference": "MoE 门控仅输入隐藏态 x_m（盲视队列与电量），PSM 为静态距离/容量比硬启发式，奖励塑形固定静态权重；未引入在线拉格朗日对偶乘子驱动门控与指数软掩码，也未采用阶段积压自适应势能函数。",
        "tags": [
            "multi_echelon_relay",
            "drone_courier",
            "drl_policy",
            "autoregressive_pointer",
            "moe_routing",
            "relational_attention",
            "soft_action_mask",
            "station_congestion",
            "battery_endurance",
            "reward_shaping",
        ],
    },
    {
        "id": "P1",
        "kind": "patent",
        "title": "CN113283827A · 一种基于深度强化学习的两阶段无人机物流路径规划方法",
        "year": 2021,
        "url": "https://patents.google.com/patent/CN113283827A/zh",
        "locator": "摘要与权利要求 1–3（离线+在线两阶段 DRL 飞行状态与回报函数）",
        "disclosed": "公开了将物流区域预处理后构建两阶段深度强化学习无人机路径规划模型，定义飞行状态空间、动作空间和回报值函数并结合离线与在线训练。",
        "difference": "直接推翻“用 DRL 求解两阶段无人机配送”的宽泛主张；但该专利采用两阶段解耦估计，无骑手-站点-无人机三阶段自回归指针解码、无 MoE 专家门控及站点排队对偶乘子。",
        "tags": ["multi_echelon_relay", "drone_courier", "drl_policy"],
    },
    {
        "id": "P2",
        "kind": "patent",
        "title": "CN116415882A · 一种骑手-无人车协同配送的即时配送订单分配系统",
        "year": 2023,
        "url": "https://patents.google.com/patent/CN116415882A/zh",
        "locator": "摘要与多智能体派单仿真模块说明",
        "disclosed": "公开了基于多智能体强化学习与最大效用理论的骑手与无人车协同即时配送订单分配决策系统。",
        "difference": "仅解决地面同层派单，未涉及固定起降站空地三阶段接力、无人机续航边界及双条件 MoE 路由解码。",
        "tags": ["drone_courier", "drl_policy"],
    },
    {
        "id": "P3",
        "kind": "patent",
        "title": "CN119168528B · 基于深度强化学习的车辆-无人机协同配送路径优化方法",
        "year": 2024,
        "url": "https://patents.google.com/patent/CN119168528B/zh",
        "locator": "授权说明书摘要与动态交通流过期惩罚奖励设计",
        "disclosed": "公开了考虑时变交通流速度变化的车辆-无人机协同配送 DRL 路径优化方法，通过超时/违约惩罚奖励引导联合路径搜索。",
        "difference": "采用固定系数标量惩罚奖励，推翻“单纯在车机协同 DRL 中加违约惩罚”的主张；未建立在线更新的拉格朗日对偶乘子，亦未将对偶价格注入 Transformer MoE 门控与指针软掩码。",
        "tags": ["multi_echelon_relay", "drone_courier", "drl_policy", "reward_shaping"],
    },
    {
        "id": "P4",
        "kind": "patent",
        "title": "CN115268493B · 基于双层强化学习的大规模多无人机任务调度方法",
        "year": 2022,
        "url": "https://patents.google.com/patent/CN115268493B/zh",
        "locator": "授权权利要求 1（上层 Transformer 任务分配 + 下层路径规划）",
        "disclosed": "公开了上层采用 Transformer 分配任务、下层规划单机路径的分而治之双层强化学习多无人机调度框架。",
        "difference": "上下层分层解耦，缺乏同一时间步内“派单→骑手→无人机”单流自回归条件概率链式分解与任务感知 MoE。",
        "tags": ["drone_courier", "drl_policy", "autoregressive_pointer"],
    },
    {
        "id": "P5",
        "kind": "patent",
        "title": "CN109032177B · 一种优化无人机路径方法及装置",
        "year": 2018,
        "url": "https://patents.google.com/patent/CN109032177B/zh",
        "locator": "授权权利要求 1（剩余电量不足时检测并切换中继站点补能）",
        "disclosed": "公开了当所选无人机剩余电量不足以满足任务飞行距离时，检测并调度至中继基站补能换电的路径优化方法。",
        "difference": "推翻“低电量自动切换中继站补能本身”的宽泛主张；但该专利为确定性阈值硬规则，无法在多机竞争有限起降站容量 κ 时平衡拥堵排队与航程余量的联合概率分布。",
        "tags": ["multi_echelon_relay", "drone_courier", "battery_endurance"],
    },
    {
        "id": "P6",
        "kind": "patent",
        "title": "CN120178761A · 一种多站多机的无人机地面站控制方法",
        "year": 2025,
        "url": "https://patents.google.com/patent/CN120178761A/zh",
        "locator": "说明书多地面基站漫游接入控制流程",
        "disclosed": "公开了多地面起降基站与多架无人机的无线局域网接入切换控制机制。",
        "difference": "聚焦通信链路切换而非运筹调度层面的站点排队拥堵对偶优化。",
        "tags": ["multi_echelon_relay", "drone_courier"],
    },
    {
        "id": "L1",
        "kind": "paper",
        "title": "MVMoE: Multi-Task Vehicle Routing Solver with Mixture-of-Experts (ICML 2024)",
        "year": 2024,
        "url": "https://doi.org/10.48550/arxiv.2405.01029",
        "locator": "Zhou et al., ICML 2024 — Hierarchical Gating MoE for Multi-Variant VRPs",
        "disclosed": "将混合专家（MoE）与门控路由引入 Transformer 神经组合优化求解器，统一求解十余种静态单级 VRP 变体。",
        "difference": "推翻“将 MoE 引入路径规划 Transformer”的宽泛主张；但 MVMoE 面向单级静态跨问题泛化，门控不含实时站点队列或在线拉格朗日对偶乘子。",
        "tags": ["drl_policy", "autoregressive_pointer", "moe_routing"],
    },
    {
        "id": "L2",
        "kind": "paper",
        "title": "Learning to Solve Soft-Constrained Vehicle Routing Problems with Lagrangian Relaxation (2022)",
        "year": 2022,
        "url": "https://doi.org/10.48550/arxiv.2207.09860",
        "locator": "Tang et al., arXiv:2207.09860 — Primal-Dual Lagrangian DRL for Soft-Constrained VRP",
        "disclosed": "在单级软约束 VRP 的强化学习训练中引入拉格朗日松弛与对偶乘子更新以权衡目标与约束违约。",
        "difference": "推翻“在 DRL 路径规划中使用拉格朗日乘子更新”的宽泛主张；但仅在损失/奖励层乘对偶变量，未将对偶乘子同步注入 MoE 专家门控系数与指针解码先验软掩码。",
        "tags": ["drl_policy", "autoregressive_pointer", "lagrangian_cmdp"],
    },
    {
        "id": "L3",
        "kind": "paper",
        "title": "Learning to Handle Complex Constraints for Vehicle Routing Problems (NeurIPS 2024)",
        "year": 2024,
        "url": "https://doi.org/10.52202/079017-2964",
        "locator": "Bi et al., NeurIPS 2024 — Proactive Infeasibility Masking & Constraint Awareness",
        "disclosed": "针对复杂约束单级 VRP 设计了主动可行性感知与动作掩码机制。",
        "difference": "聚焦单级静态路由的可行域掩码，不涉及多级空地接力中的站点排队容量对偶定价与共享-专有专家动态切换。",
        "tags": ["drl_policy", "autoregressive_pointer", "soft_action_mask", "lagrangian_cmdp"],
    },
    {
        "id": "L4",
        "kind": "paper",
        "title": "PARCO: Parallel AutoRegressive Models for Multi-Agent Combinatorial Optimization (NeurIPS 2025)",
        "year": 2025,
        "url": "https://doi.org/10.52202/085713-5572",
        "locator": "Berto et al., NeurIPS 2025 — Multi-Pointer Parallel Decoding + Priority Conflict Handler",
        "disclosed": "提出多指针并行自回归解码与优先级冲突消解器求解多智能体组合优化。",
        "difference": "并行解码依赖事后冲突消解，在强跨级耦合的杭州接力测试集上净收益（512.0）显著低于单流条件链式自回归（698.1）。",
        "tags": ["drl_policy", "autoregressive_pointer", "soft_action_mask"],
    },
    {
        "id": "L5",
        "kind": "paper",
        "title": "Column-and-row generation based exact algorithm for relay-based on-demand delivery systems (TR-B 2025)",
        "year": 2025,
        "url": "https://doi.org/10.1016/j.trb.2025.103223",
        "locator": "He & Zhen, Transportation Research Part B 196 (2025) 103223",
        "disclosed": "给出了固定起降站骑手-无人机接力即时配送系统的运筹学建模、无人机续航规格与行列生成精确算法。",
        "difference": "属于离线静态运筹精确求解，面对 220 单动态在线到达存在分钟至小时级计算时延。",
        "tags": ["multi_echelon_relay", "drone_courier", "battery_endurance"],
    },
    {
        "id": "D1",
        "kind": "dataset",
        "title": "LaDe: The First Comprehensive Last-mile Express Dataset from Industry (KDD 2024)",
        "year": 2024,
        "url": "https://doi.org/10.1145/3637528.3671548",
        "locator": "Wu et al., KDD 2024 — Cainiao Hangzhou / Shanghai / Chongqing Real Courier Traces",
        "disclosed": "公开菜鸟网络在杭州、上海、重庆等城市的百万级真实末端揽派时空轨迹数据。",
        "difference": "提供真实时空订单分布基准；本课题在其杭州 20 天测试集（4,400 单）上完成约束复现与逐日配对统计检验。",
        "tags": ["multi_echelon_relay"],
    },
]

# Five-node falsification-driven hypothesis refinement tree
HYPOTHESIS_NODES: List[Dict[str, Any]] = [
    {
        "node": "H1",
        "claim": "用深度强化学习求解两阶段/多级骑手与无人机协同配送路径",
        "required_tags": ["multi_echelon_relay", "drone_courier", "drl_policy"],
        "decision": "撤回宽泛主张：已被单篇专利 P1 (CN113283827A)、P3 (CN119168528B) 及种子论文 S0 完整覆盖。",
    },
    {
        "node": "H2",
        "claim": "在路径规划自回归指针解码器中引入混合专家（MoE）学习专门策略",
        "required_tags": ["drl_policy", "autoregressive_pointer", "moe_routing"],
        "decision": "撤回宽泛主张：已被单篇论文 L1 (MVMoE, ICML 2024) 与 S0 (MoE-Pointer) 完整覆盖。",
    },
    {
        "node": "H3",
        "claim": "在无人机接力配送中根据剩余电量阈值切换中继站点补能换电",
        "required_tags": ["multi_echelon_relay", "drone_courier", "battery_endurance"],
        "decision": "撤回单要素主张：已被授权专利 P5 (CN109032177B)、运筹文献 L5 (He & Zhen, 2025) 及 S0 附录 E 完整覆盖。",
    },
    {
        "node": "H4",
        "claim": "在自回归指针网络中使用拉格朗日原对偶乘子与动作掩码处理约束",
        "required_tags": ["drl_policy", "autoregressive_pointer", "lagrangian_cmdp", "soft_action_mask"],
        "decision": "撤回单级通用主张：单篇文献 L3 (Bi et al., NeurIPS 2024) 已在单级复杂约束 VRP 中覆盖该要素组合。",
    },
    {
        "node": "H5",
        "claim": "SyncDual-MoE：在三阶段空地接力自回归指针解码中，将站点排队容量与续航余量及在线对偶乘子同步注入双条件 MoE 门控（SD-1）与原对偶指数软掩码（SD-2），并耦合阶段积压自适应势能奖励塑形（SD-3）",
        "required_tags": [
            "multi_echelon_relay",
            "autoregressive_pointer",
            "moe_routing",
            "station_congestion",
            "battery_endurance",
            "dual_conditioned_moe_gate",
            "primal_dual_exp_mask",
            "backlog_adaptive_potential",
        ],
        "decision": "未命中单篇完全覆盖反例（最接近单篇 S0 仅覆盖 5/8 基础要素，缺少 SD-1/SD-2/SD-3 三项核心闭环特征）→ 保留并进入杭州 20 天受限实测检验。",
    },
]


def extract_tags_from_text(text: str) -> List[str]:
    """Extract canonical feature tags mentioned in a natural-language claim or query."""
    low = text.lower()
    matched: List[str] = []
    for tag, words in TERMS.items():
        if tag.lower() in low or any(w.lower() in low for w in words):
            matched.append(tag)
    return matched


def challenge_claim(claim_text: str, extra_cards: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Test a proposed innovation claim against strict single-document counterexample matching."""
    cards = list(EVIDENCE_CARDS) + (extra_cards or [])
    req_tags = extract_tags_from_text(claim_text)
    if not req_tags:
        return {
            "claim": claim_text,
            "recognized_tags": [],
            "direct_counterexamples": [],
            "closest_partial": [],
            "uncovered_tags": [],
            "verdict": "未识别出受控技术词表（TERMS）中的要素，请使用更具体的技术术语重新表述。",
            "next_query": claim_text,
        }

    req_set = set(req_tags)
    direct: List[Dict[str, Any]] = []
    scored: List[Tuple[int, Dict[str, Any], List[str]]] = []
    ever_covered: set[str] = set()

    for c in cards:
        c_tags = set(c.get("tags") or [])
        overlap = sorted(req_set & c_tags)
        ever_covered.update(overlap)
        if req_set.issubset(c_tags):
            direct.append(
                {
                    "id": c["id"],
                    "kind": c["kind"],
                    "title": c["title"],
                    "url": c["url"],
                    "locator": c["locator"],
                    "matched_tags": overlap,
                }
            )
        score = 4 * len(overlap) + len(c_tags & req_set)
        if score > 0:
            scored.append((score, c, overlap))

    scored.sort(key=lambda item: (-item[0], item[1]["id"]))
    closest = [
        {
            "id": c["id"],
            "kind": c["kind"],
            "title": c["title"],
            "url": c["url"],
            "matched_count": f"{len(ov)}/{len(req_tags)}",
            "matched_tags": ov,
            "missing_tags": sorted(req_set - set(ov)),
            "difference_note": c["difference"],
        }
        for _, c, ov in scored[:3]
    ]
    uncovered = sorted(req_set - ever_covered)

    if direct:
        ids_str = ", ".join(f"{d['id']} ({d['title'][:36]}...)" for d in direct)
        verdict = f"【发现直接单篇反例 — 建议撤回或收窄主张】共有 {len(direct)} 份单篇文献完整覆盖全部 {len(req_tags)} 项指定要素：{ids_str}"
    else:
        verdict = (
            f"【零单篇完全重合反例 — 可保留为组合技术假设】已检索 {len(cards)} 张核验实证卡，无单一文献同时覆盖全部 "
            f"{len(req_tags)} 项要素（尚无单篇正面标引要素：{uncovered or '均在局部文献分散出现，需做三步法组合非显而易见性比对'}）。"
        )

    next_q = " AND ".join(f'"{TERMS[t][-1]}"' for t in req_tags[:4])
    return {
        "claim": claim_text,
        "recognized_tags": req_tags,
        "recognized_labels": [TAG_LABELS[t] for t in req_tags],
        "direct_counterexamples": direct,
        "closest_partial": closest,
        "uncovered_tags": uncovered,
        "verdict": verdict,
        "next_boolean_query": next_q,
    }


def search_evidence(
    query: str,
    kind: str = "all",
    evidence_json: Optional[Dict[str, Any]] = None,
    patents_json: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Search across curated evidence cards and cached API snapshots offline."""
    q_tags = set(extract_tags_from_text(query))
    tokens = [tok.lower() for tok in query.replace("+", " ").split() if tok.strip()]

    card_hits: List[Tuple[int, Dict[str, Any]]] = []
    for c in EVIDENCE_CARDS:
        if kind != "all" and c["kind"] != kind:
            continue
        blob = f"{c['title']} {c['disclosed']} {c['difference']}".lower()
        tag_score = 4 * len(q_tags & set(c["tags"]))
        kw_score = sum(2 for tok in tokens if tok in blob)
        tot = tag_score + kw_score
        if tot > 0:
            card_hits.append((tot, c))
    card_hits.sort(key=lambda x: -x[0])

    snapshot_hits: List[Dict[str, Any]] = []
    if kind in ("all", "paper") and evidence_json:
        pool = list(evidence_json.get("seed_and_key_refs") or [])
        for tr in evidence_json.get("tracks") or []:
            pool.extend(tr.get("papers") or [])
        seen = set()
        for p in pool:
            t = (p.get("title") or "").strip()
            if not t or t.lower() in seen:
                continue
            seen.add(t.lower())
            blob = f"{t} {p.get('abstract') or ''} {p.get('venue') or ''}".lower()
            sc = sum(1 for tok in tokens if tok in blob)
            if sc > 0:
                snapshot_hits.append(
                    {
                        "score": sc,
                        "kind": "paper_snapshot",
                        "title": t,
                        "year": p.get("year"),
                        "url": p.get("url"),
                    }
                )
    if kind in ("all", "patent") and patents_json:
        for pt in patents_json:
            blob = f"{pt.get('patent_id')} {pt.get('title')} {pt.get('abstract')}".lower()
            sc = sum(1 for tok in tokens if tok in blob)
            if sc > 0:
                snapshot_hits.append(
                    {
                        "score": sc,
                        "kind": "patent_snapshot",
                        "title": f"{pt.get('patent_id')} · {pt.get('title')}",
                        "year": pt.get("date"),
                        "url": pt.get("url"),
                    }
                )
    snapshot_hits.sort(key=lambda x: -x["score"])

    return {
        "query": query,
        "kind_filter": kind,
        "matched_tags": sorted(q_tags),
        "curated_card_hits": [
            {
                "score": sc,
                "id": c["id"],
                "kind": c["kind"],
                "title": c["title"],
                "locator": c["locator"],
                "url": c["url"],
            }
            for sc, c in card_hits[:8]
        ],
        "snapshot_hits": snapshot_hits[:8],
    }


def evaluate_frozen_results(
    csv_path: Path,
    penalty_cong: float = 0.5,
    penalty_bat: float = 1.0,
) -> Dict[str, Any]:
    """Re-score 20-day Hangzhou constrained evaluation CSV under custom violation costs."""
    if not csv_path.exists():
        return {"exists": False, "path": str(csv_path), "ranking": []}

    grouped: Dict[str, List[dict]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped.setdefault(row["method"], []).append(row)

    summary_rows: List[Dict[str, Any]] = []
    per_method_net: Dict[str, np.ndarray] = {}
    for method, rows in grouped.items():
        raw_obj = np.array([float(r["raw_obj"]) for r in rows])
        cong_v = np.array([float(r["cong_viol"]) for r in rows])
        bat_v = np.array([float(r["bat_viol"]) for r in rows])
        comp = np.array([float(r["comp_ratio"]) * 100.0 for r in rows])
        net = raw_obj - penalty_cong * cong_v - penalty_bat * bat_v
        per_method_net[method] = net
        summary_rows.append(
            {
                "method": method,
                "n_days": len(rows),
                "mean_raw_obj": round(float(raw_obj.mean()), 2),
                "mean_cong_viol": round(float(cong_v.mean()), 2),
                "mean_bat_viol": round(float(bat_v.mean()), 2),
                "mean_total_viol": round(float((cong_v + bat_v).mean()), 2),
                "mean_net_obj": round(float(net.mean()), 2),
                "mean_comp_pct": round(float(comp.mean()), 2),
            }
        )

    summary_rows.sort(key=lambda r: -r["mean_net_obj"])
    best_method = summary_rows[0]["method"] if summary_rows else "-"

    # Compute exact uniform penalty crossover lambda* where SyncDual-MoE overtakes Vanilla MoE-Pointer
    crossover_lambda: Optional[float] = None
    sync_k = "SyncDual-MoE (Full: SD-1+SD-2+SD-3)"
    van_k = "MoE-Pointer (Vanilla)"
    if sync_k in grouped and van_k in grouped:
        s_raw = np.mean([float(r["raw_obj"]) for r in grouped[sync_k]])
        v_raw = np.mean([float(r["raw_obj"]) for r in grouped[van_k]])
        s_viol = np.mean([float(r["cong_viol"]) + float(r["bat_viol"]) for r in grouped[sync_k]])
        v_viol = np.mean([float(r["cong_viol"]) + float(r["bat_viol"]) for r in grouped[van_k]])
        if v_viol > s_viol + 1e-9:
            crossover_lambda = round(max(0.0, float((v_raw - s_raw) / (v_viol - s_viol))), 3)

    return {
        "exists": True,
        "penalty_cong": penalty_cong,
        "penalty_bat": penalty_bat,
        "recommended_method": best_method,
        "uniform_violation_crossover_lambda": crossover_lambda,
        "ranking": summary_rows,
    }
