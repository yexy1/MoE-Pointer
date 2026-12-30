"""Execute full course reproduction, evaluation-pitfall audit, architecture ablations,
and SyncDual-MoE constrained relay experiments across all 20 Hangzhou (LaDe-hz) test days.

Outputs lightweight, auditable CSV and JSON artifacts into `results_data/` (tracked in Git),
while keeping heavy `.pt` model checkpoints inside `results/` (gitignored).
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.mat_trainer import MATTrainer
from algorithms.pointer_transformer_policy import PointerTransformerPolicy
from algorithms.rolling_horizon_policy import RollingHorizonPolicy
from config import get_config
from envs.env_lade import DroneTransferEnvLADE
from experiments.sync_dual_moe import (
    ConstrainedRelayEnvLADE,
    ConstraintConfig,
    DualContext,
    OnlineDualUpdater,
    attach_dual_conditioned_moe,
    paired_bootstrap_ci,
    primal_dual_routing_hook,
)
from utils.replay_buffer import ReplayBuffer

RESULTS_DATA_DIR = REPO_ROOT / "results_data"
MODELS_CACHE_DIR = REPO_ROOT / "results" / "course_ablations"


def make_args(extra_cli: List[str]):
    parser = get_config()
    args = parser.parse_args(extra_cli)
    with open(args.env_config_path, "r", encoding="utf-8") as f:
        env_args = yaml.safe_load(f)
    env_args["deliveryed_visible"] = args.algorithm in ["mapdp"]
    if args.algorithm in ["mapdp", "prob_heuristic", "sa", "ga", "nearest", "cpsat"]:
        env_args["max_consider_requests"] = -1
    if env_args["scenario"] == "lade":
        env_args["scenario"] = f"lade-{args.dataset}"
    args.episode_length = env_args["n_frame"]
    args.env_args = env_args
    return args, env_args


@torch.no_grad()
def evaluate_unconstrained_20days(
    policy_or_algo: Any,
    env_args: dict,
    device: torch.device,
    algorithm: str = "moe_pointer",
    eval_seed: int = 2,
    n_days: int = 20,
    sequential_days: bool = True,
) -> Dict[str, Any]:
    """Evaluate a policy across `n_days` Hangzhou test instances and return per-day metrics."""
    env_cfg = dict(env_args)
    if algorithm in ["nearest", "prob_heuristic"]:
        env_cfg["max_consider_requests"] = -1
    env = ConstrainedRelayEnvLADE(
        constraint_cfg=ConstraintConfig(congestion_penalty=0.0, battery_swap_penalty=0.0),
        use_adaptive_shaping=False,
        env_args=env_cfg,
        batch_size=n_days,
        device=device,
        algorithm=algorithm,
        is_train=False,
        use_ar=True,
        seed=eval_seed,
        seed_env=1,
        city="hz",
    )
    env.seed(eval_seed, 1)
    obs = env.reset(eval_all_sequential=sequential_days)
    rnn = torch.zeros(env.batch_size, 1, 128, device=device)

    ep_shaped = torch.zeros(env.batch_size, device=device)
    ep_obj = torch.zeros(env.batch_size, device=device)
    ep_profit = torch.zeros(env.batch_size, device=device)
    ep_c_cost = torch.zeros(env.batch_size, device=device)
    ep_d_cost = torch.zeros(env.batch_size, device=device)

    t0 = time.time()
    for _ in range(env_cfg["n_frame"]):
        actions, rnn = policy_or_algo.act(obs, rnn, deterministic=True)
        obs, rewards, dones, infos = env.step(actions)
        ep_shaped += rewards
        ep_obj += infos["raw_stage3_rewards"]
        ep_profit += infos["profit"]
        ep_c_cost += infos["courier_cost"]
        ep_d_cost += infos["drone_cost"]
        if dones.any():
            break
    elapsed = time.time() - t0

    per_day = []
    for i in range(env.batch_size):
        per_day.append(
            {
                "day_idx": i,
                "obj": float(ep_obj[i].item()),
                "shaped_reward": float(ep_shaped[i].item()),
                "profit": float(ep_profit[i].item()),
                "courier_cost": float(ep_c_cost[i].item()),
                "drone_cost": float(ep_d_cost[i].item()),
                "stage1_ratio": float(infos["global_finish_stage1_ratio"][i].item()),
                "stage2_ratio": float(infos["global_finish_stage2_ratio"][i].item()),
                "comp_ratio": float(infos["global_finish_ratio"][i].item()),
            }
        )
    return {
        "eval_time_sec": elapsed,
        "mean_obj": float(ep_obj.mean().item()),
        "mean_shaped_reward": float(ep_shaped.mean().item()),
        "mean_profit": float(ep_profit.mean().item()),
        "mean_courier_cost": float(ep_c_cost.mean().item()),
        "mean_drone_cost": float(ep_d_cost.mean().item()),
        "mean_stage1": float(infos["global_finish_stage1_ratio"].mean().item()),
        "mean_stage2": float(infos["global_finish_stage2_ratio"].mean().item()),
        "mean_comp": float(infos["global_finish_ratio"].mean().item()),
        "per_day": per_day,
    }


@torch.no_grad()
def evaluate_constrained_20days(
    policy_or_algo: Any,
    env_args: dict,
    device: torch.device,
    cfg: ConstraintConfig,
    ctx: Optional[DualContext] = None,
    algorithm: str = "moe_pointer",
    eval_seed: int = 2,
    record_trace: bool = False,
) -> Dict[str, Any]:
    """Evaluate under station capacity kappa and drone battery limit E_max on all 20 days."""
    env_cfg = dict(env_args)
    if algorithm in ["nearest", "prob_heuristic"]:
        env_cfg["max_consider_requests"] = -1
    env = ConstrainedRelayEnvLADE(
        constraint_cfg=cfg,
        use_adaptive_shaping=False,
        env_args=env_cfg,
        batch_size=20,
        device=device,
        algorithm=algorithm,
        is_train=False,
        use_ar=True,
        seed=eval_seed,
        seed_env=1,
        city="hz",
    )
    env.seed(eval_seed, 1)
    obs = env.reset(eval_all_sequential=True)
    rnn = torch.zeros(env.batch_size, 1, 128, device=device)

    ep_raw_obj = torch.zeros(env.batch_size, device=device)
    ep_net_obj = torch.zeros(env.batch_size, device=device)
    ep_profit = torch.zeros(env.batch_size, device=device)
    ep_c_cost = torch.zeros(env.batch_size, device=device)
    ep_d_cost = torch.zeros(env.batch_size, device=device)

    step_traces: List[Dict[str, Any]] = []
    if ctx is not None:
        ctx.gate_history.clear()

    t0 = time.time()
    for step_idx in range(env_cfg["n_frame"]):
        if ctx is not None:
            with primal_dual_routing_hook(env, obs, ctx):
                actions, rnn = policy_or_algo.act(obs, rnn, deterministic=True)
        else:
            actions, rnn = policy_or_algo.act(obs, rnn, deterministic=True)

        obs, _, dones, infos = env.step(actions)
        ep_raw_obj += infos["raw_stage3_rewards"]
        ep_net_obj += infos["stage3_rewards"]
        ep_profit += infos["profit"]
        ep_c_cost += infos["courier_cost"]
        ep_d_cost += infos["drone_cost"]

        if record_trace:
            # Record Day 0 and Day 3 step-level station queues, min battery, and cumulative net profit
            for focus_day in (0, 3):
                step_traces.append(
                    {
                        "day": focus_day,
                        "step": step_idx,
                        "max_station_queue": float(env.station_queue[focus_day].max().item()),
                        "mean_station_queue": float(env.station_queue[focus_day].mean().item()),
                        "station_queues": [round(float(x), 3) for x in env.station_queue[focus_day].tolist()],
                        "min_drone_battery": float(env.drone_battery[focus_day].min().item()),
                        "mean_drone_battery": float(env.drone_battery[focus_day].mean().item()),
                        "cum_net_obj": float(ep_net_obj[focus_day].item()),
                        "cum_cong_viol": float(env.ep_cong_violations[focus_day].item()),
                        "cum_bat_viol": float(env.ep_bat_violations[focus_day].item()),
                    }
                )
        if dones.any():
            break
    elapsed = time.time() - t0

    per_day = []
    for i in range(env.batch_size):
        per_day.append(
            {
                "day_idx": i,
                "net_obj": float(ep_net_obj[i].item()),
                "raw_obj": float(ep_raw_obj[i].item()),
                "profit": float(ep_profit[i].item()),
                "courier_cost": float(ep_c_cost[i].item()),
                "drone_cost": float(ep_d_cost[i].item()),
                "cong_viol": float(env.ep_cong_violations[i].item()),
                "bat_viol": float(env.ep_bat_violations[i].item()),
                "total_viol": float((env.ep_cong_violations[i] + env.ep_bat_violations[i]).item()),
                "comp_ratio": float(infos["global_finish_ratio"][i].item()),
                "stage1_ratio": float(infos["global_finish_stage1_ratio"][i].item()),
                "stage2_ratio": float(infos["global_finish_stage2_ratio"][i].item()),
            }
        )

    gate_by_type: Dict[str, float] = {}
    if ctx is not None and ctx.gate_history:
        for t_id, t_name in [(0, "req_assign"), (1, "courier_route"), (2, "drone_route")]:
            vals = [v for k, v in ctx.gate_history if k == t_id]
            if vals:
                gate_by_type[t_name] = float(np.mean(vals))

    return {
        "eval_time_sec": elapsed,
        "mean_net_obj": float(ep_net_obj.mean().item()),
        "mean_raw_obj": float(ep_raw_obj.mean().item()),
        "mean_profit": float(ep_profit.mean().item()),
        "mean_cong_viol": float(env.ep_cong_violations.mean().item()),
        "mean_bat_viol": float(env.ep_bat_violations.mean().item()),
        "mean_comp": float(infos["global_finish_ratio"].mean().item()),
        "gate_by_type": gate_by_type,
        "per_day": per_day,
        "step_traces": step_traces,
    }


def train_quick_variant(
    tag: str,
    extra_flags: List[str],
    device: torch.device,
    num_episodes: int = 12,
    n_threads: int = 4,
    warmstart_ckpt: Optional[Path] = None,
    constrained_cfg: Optional[ConstraintConfig] = None,
    use_adaptive_shaping: bool = False,
    use_dual_gate: bool = False,
    use_dual_mask: bool = False,
) -> Tuple[PointerTransformerPolicy, Optional[DualContext]]:
    """Train or fine-tune an architecture ablation / SyncDual-MoE variant reproducibly."""
    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODELS_CACHE_DIR / f"{tag}.pt"

    base_cli = [
        "--env_config_path",
        str(REPO_ROOT / "envs" / "config" / "lade.yaml"),
        "--dataset",
        "hz",
        "--algorithm",
        "moe_pointer",
        "--num_episodes",
        str(num_episodes),
        "--n_rollout_threads",
        str(n_threads),
        "--mini_batch_size",
        "16",
        "--n_training_threads",
        "8",
        "--lr",
        "2e-5",
        "--max_grad_norm",
        "1.0",
        "--warmup_ratio",
        "0.0",
        "--seed",
        "1",
        "--seed_env",
        "1",
        *extra_flags,
    ]
    args, env_args = make_args(base_cli)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy = PointerTransformerPolicy(args, env_args, device=device)
    if warmstart_ckpt is not None and warmstart_ckpt.exists():
        state = torch.load(warmstart_ckpt, map_location=device, weights_only=True)
        policy.transformer.load_state_dict(state, strict=False)

    ctx: Optional[DualContext] = None
    dual_updater: Optional[OnlineDualUpdater] = None
    if use_dual_gate or use_dual_mask:
        cfg = constrained_cfg or ConstraintConfig()
        ctx = DualContext(
            enabled_gate=use_dual_gate,
            enabled_mask=use_dual_mask,
            mu_cong=1.1,
            mu_bat=1.8,
            kappa=float(cfg.station_capacity),
            battery_max=cfg.battery_max,
            battery_reserve=cfg.battery_reserve,
        )
        if use_dual_gate:
            attach_dual_conditioned_moe(policy.transformer, ctx)
            policy.optimizer = torch.optim.Adam(
                policy.transformer.parameters(),
                lr=args.lr,
                eps=args.opti_eps,
                weight_decay=args.weight_decay,
            )
        dual_updater = OnlineDualUpdater(
            mu_cong_init=ctx.mu_cong,
            mu_bat_init=ctx.mu_bat,
            lr_dual=0.12,
            cfg=cfg,
        )

    if constrained_cfg is not None:
        env = ConstrainedRelayEnvLADE(
            constraint_cfg=constrained_cfg,
            use_adaptive_shaping=use_adaptive_shaping,
            env_args=env_args,
            batch_size=n_threads,
            device=device,
            algorithm="moe_pointer",
            is_train=True,
            use_ar=not args.not_use_ar,
            seed=args.seed,
            seed_env=args.seed_env,
            city="hz",
        )
    else:
        env = DroneTransferEnvLADE(
            env_args=env_args,
            batch_size=n_threads,
            device=device,
            algorithm="moe_pointer",
            is_train=True,
            use_ar=not args.not_use_ar,
            seed=args.seed,
            seed_env=args.seed_env,
            city="hz",
        )

    trainer = MATTrainer(args, policy, device=device)
    buffer = ReplayBuffer(args, env, device)
    env.seed(args.seed, args.seed_env)
    obs = env.reset()
    buffer.obs[0] = obs

    n_epochs = num_episodes // n_threads
    print(f"\n>>> [{tag}] Training {n_epochs} epochs ({num_episodes} episodes) on LaDe-hz ...")
    for ep in range(n_epochs):
        t0 = time.time()
        for step in range(args.episode_length):
            trainer.prep_rollout()
            with torch.no_grad():
                if ctx is not None and isinstance(env, ConstrainedRelayEnvLADE):
                    with primal_dual_routing_hook(env, buffer.obs[step], ctx):
                        val, act, logp, rnn_a, rnn_c = policy.get_actions(
                            buffer.obs[step],
                            buffer.rnn_states[step],
                            buffer.rnn_states_critic[step],
                            deterministic=False,
                        )
                else:
                    val, act, logp, rnn_a, rnn_c = policy.get_actions(
                        buffer.obs[step],
                        buffer.rnn_states[step],
                        buffer.rnn_states_critic[step],
                        deterministic=False,
                    )
            next_obs, rew, dones, infos = env.step(act)
            if dones.any():
                if dual_updater is not None and ctx is not None and isinstance(env, ConstrainedRelayEnvLADE):
                    mc = float(infos["ep_cong_violations"].mean().item())
                    mb = float(infos["ep_bat_violations"].mean().item())
                    ctx.mu_cong, ctx.mu_bat = dual_updater.update(mc, mb)
                next_obs = env.reset()
                if rnn_a is not None:
                    rnn_a[dones] = 0
                    rnn_c[dones] = 0
            buffer.insert(next_obs, rnn_a, rnn_c, act, logp, val, rew, ~dones)

        with torch.no_grad():
            trainer.prep_rollout()
            next_val = policy.get_values(buffer.obs[-1], buffer.rnn_states_critic[-1])
            buffer.compute_returns(next_val, trainer.value_normalizer)
        trainer.prep_training()
        trainer.train(buffer)
        buffer.after_update()
        dual_msg = f" | mu=({ctx.mu_cong:.2f}, {ctx.mu_bat:.2f})" if ctx is not None else ""
        print(f"    [{tag}] epoch {ep+1}/{n_epochs} done in {time.time()-t0:.1f}s{dual_msg}")

    torch.save(
        {
            "model": policy.transformer.state_dict(),
            "mu_cong": ctx.mu_cong if ctx else 0.0,
            "mu_bat": ctx.mu_bat if ctx else 0.0,
        },
        save_path,
    )
    return policy, ctx


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    torch.set_num_threads(8)
    device = torch.device("cpu")
    RESULTS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    args_base, env_args = make_args(
        ["--env_config_path", str(REPO_ROOT / "envs" / "config" / "lade.yaml"), "--dataset", "hz"]
    )
    existing_full_ckpt = (
        REPO_ROOT / "results" / "dmpdp" / "lade-hz" / "moe_pointer" / "run0" / "models" / "transformer_best.pt"
    )

    # 1. Load or train full MoE-Pointer baseline
    full_policy = PointerTransformerPolicy(args_base, env_args, device=device)
    if existing_full_ckpt.exists():
        print(f"Loading existing trained MoE-Pointer checkpoint: {existing_full_ckpt}")
        full_policy.restore(str(existing_full_ckpt))
    else:
        full_policy, _ = train_quick_variant("moe_pointer_full", [], device, num_episodes=12)

    # 2. Seed & Scope Pitfall Audit on the EXACT SAME frozen weights
    print("\n=== [Group 1] Upstream Evaluation Pitfall Audit (Frozen MoE-Pointer Weights) ===")
    audit_rows: List[Dict[str, Any]] = []
    for label, seed_val, n_days, seq_flag in [
        ("In-Training Eval Protocol (8-day permuted subset, seed=2)", 2, 8, False),
        ("CLI --only_eval Protocol (8-day permuted subset, seed=3)", 3, 8, False),
        ("Full 20-Day Hangzhou Benchmark (seed=2, all 4,400 orders)", 2, 20, True),
        ("Full 20-Day Hangzhou Benchmark (seed=3, all 4,400 orders)", 3, 20, True),
    ]:
        res = evaluate_unconstrained_20days(
            full_policy, env_args, device, eval_seed=seed_val, n_days=n_days, sequential_days=seq_flag
        )
        row = {
            "protocol": label,
            "eval_seed": seed_val,
            "n_days": n_days,
            "mean_obj": round(res["mean_obj"], 4),
            "mean_shaped_reward": round(res["mean_shaped_reward"], 4),
            "mean_comp_pct": round(res["mean_comp"] * 100.0, 2),
            "mean_profit": round(res["mean_profit"], 4),
            "mean_travel_cost": round(res["mean_courier_cost"] + res["mean_drone_cost"], 4),
            "eval_time_sec": round(res["eval_time_sec"], 2),
        }
        print(" ", row)
        audit_rows.append(row)
    write_csv(RESULTS_DATA_DIR / "seed_scope_audit.csv", audit_rows)

    # 3. Upstream Baselines & Core Module Ablations across all 20 Hangzhou Test Days
    print("\n=== [Group 2] 20-Day Unconstrained Baselines & MoE-Pointer Module Ablations ===")
    args_near, _ = make_args(
        ["--env_config_path", str(REPO_ROOT / "envs" / "config" / "lade.yaml"), "--dataset", "hz", "--algorithm", "nearest"]
    )
    nearest_policy = RollingHorizonPolicy(args_near, use_hindsight=False)
    args_psm, _ = make_args(
        ["--env_config_path", str(REPO_ROOT / "envs" / "config" / "lade.yaml"), "--dataset", "hz", "--algorithm", "prob_heuristic"]
    )
    psm_policy = PointerTransformerPolicy(args_psm, env_args, device=device, only_heuristic=True)

    wo_ssra_policy, _ = train_quick_variant("moe_wo_ssra", ["--not_use_relation"], device, num_episodes=12)
    wo_moe_policy, _ = train_quick_variant("moe_wo_moe", ["--not_use_moe"], device, num_episodes=12)
    wo_ar_policy, _ = train_quick_variant("moe_wo_ar", ["--not_use_ar"], device, num_episodes=12)

    ablation_rows: List[Dict[str, Any]] = []
    for method_name, pol, algo_tag in [
        ("Nearest", nearest_policy, "nearest"),
        ("PSM (prob_heuristic)", psm_policy, "prob_heuristic"),
        ("MoE-Pointer w/o AR", wo_ar_policy, "moe_pointer"),
        ("MoE-Pointer w/o SSRA", wo_ssra_policy, "moe_pointer"),
        ("MoE-Pointer w/o MoE", wo_moe_policy, "moe_pointer"),
        ("MoE-Pointer (Full)", full_policy, "moe_pointer"),
    ]:
        res = evaluate_unconstrained_20days(pol, env_args, device, algorithm=algo_tag, eval_seed=2, n_days=20, sequential_days=True)
        print(
            f"  {method_name:24s} | Obj={res['mean_obj']:7.2f} | Comp={res['mean_comp']*100:5.2f}% | Shaped={res['mean_shaped_reward']:9.1f}"
        )
        for d in res["per_day"]:
            ablation_rows.append({"method": method_name, **d})
    write_csv(RESULTS_DATA_DIR / "lade_hz_20days_ablation.csv", ablation_rows)

    # 4. Constrained Relay Benchmark (kappa=2, E_max=28 km) & SyncDual-MoE Progressive Ablations
    print("\n=== [Group 3] 20-Day Constrained Relay (kappa=2, E_max=28km) & SyncDual-MoE Ablations ===")
    cfg = ConstraintConfig(
        station_capacity=2,
        battery_max=28.0,
        battery_reserve=4.0,
        congestion_penalty=4.0,
        battery_swap_penalty=12.0,
        target_cong_budget=4.0,
        target_bat_budget=0.5,
    )

    # Fine-tune adaptive shaping only (SD-3) from warmstart checkpoint (2 epochs = 8 episodes)
    sd3_policy, _ = train_quick_variant(
        "syncdual_sd3_only",
        [],
        device,
        num_episodes=8,
        n_threads=4,
        warmstart_ckpt=existing_full_ckpt if existing_full_ckpt.exists() else None,
        constrained_cfg=cfg,
        use_adaptive_shaping=True,
        use_dual_gate=False,
        use_dual_mask=False,
    )

    # Primal-Dual Mask + Online Dual Ascent without dual MoE gate (SD-2 + SD-4)
    sd2_policy, sd2_ctx = train_quick_variant(
        "syncdual_sd2_mask",
        [],
        device,
        num_episodes=8,
        n_threads=4,
        warmstart_ckpt=existing_full_ckpt if existing_full_ckpt.exists() else None,
        constrained_cfg=cfg,
        use_adaptive_shaping=False,
        use_dual_gate=False,
        use_dual_mask=True,
    )

    # Full SyncDual-MoE (SD-1 Dual-Conditioned MoE + SD-2 Primal-Dual Mask + SD-3 Adaptive Shaping + SD-4 Online Dual)
    syncdual_policy, syncdual_ctx = train_quick_variant(
        "syncdual_moe_full",
        [],
        device,
        num_episodes=8,
        n_threads=4,
        warmstart_ckpt=existing_full_ckpt if existing_full_ckpt.exists() else None,
        constrained_cfg=cfg,
        use_adaptive_shaping=True,
        use_dual_gate=True,
        use_dual_mask=True,
    )

    constrained_rows: List[Dict[str, Any]] = []
    constrained_results: Dict[str, Dict[str, Any]] = {}
    for m_name, pol, ctx_obj, algo_tag, rec_trace in [
        ("Nearest", nearest_policy, None, "nearest", False),
        ("PSM (prob_heuristic)", psm_policy, None, "prob_heuristic", False),
        ("MoE-Pointer (Vanilla)", full_policy, None, "moe_pointer", True),
        ("MoE-Pointer + SD-3 (AdaptShape)", sd3_policy, None, "moe_pointer", False),
        ("MoE-Pointer + SD-2 (PrimalDualMask)", sd2_policy, sd2_ctx, "moe_pointer", False),
        ("SyncDual-MoE (Full: SD-1+SD-2+SD-3)", syncdual_policy, syncdual_ctx, "moe_pointer", True),
    ]:
        res = evaluate_constrained_20days(
            pol,
            env_args,
            device,
            cfg=cfg,
            ctx=ctx_obj,
            algorithm=algo_tag,
            eval_seed=2,
            record_trace=rec_trace,
        )
        constrained_results[m_name] = res
        print(
            f"  {m_name:36s} | NetObj={res['mean_net_obj']:7.2f} | RawObj={res['mean_raw_obj']:7.2f} "
            f"| Comp={res['mean_comp']*100:5.2f}% | CongViol={res['mean_cong_viol']:5.2f} | BatViol={res['mean_bat_viol']:4.2f}"
        )
        for d in res["per_day"]:
            constrained_rows.append({"method": m_name, **d})

    write_csv(RESULTS_DATA_DIR / "lade_hz_20days_constrained.csv", constrained_rows)

    # Save case-study step traces & expert gate activations
    trace_payload = {
        "constraint_config": vars(cfg),
        "vanilla_moe_pointer_traces": constrained_results["MoE-Pointer (Vanilla)"]["step_traces"],
        "syncdual_moe_traces": constrained_results["SyncDual-MoE (Full: SD-1+SD-2+SD-3)"]["step_traces"],
        "syncdual_gate_by_stage": constrained_results["SyncDual-MoE (Full: SD-1+SD-2+SD-3)"]["gate_by_type"],
        "final_dual_multipliers": {
            "mu_cong": syncdual_ctx.mu_cong if syncdual_ctx else 0.0,
            "mu_bat": syncdual_ctx.mu_bat if syncdual_ctx else 0.0,
        },
    }
    (RESULTS_DATA_DIR / "case_study_trace.json").write_text(
        json.dumps(trace_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Compute 20,000-resample Paired Bootstrap 95% CIs across the 20 Hangzhou test days
    def arr(res_dict: dict, key: str) -> np.ndarray:
        return np.array([d[key] for d in res_dict["per_day"]], dtype=np.float64)

    full_sync = constrained_results["SyncDual-MoE (Full: SD-1+SD-2+SD-3)"]
    vanilla = constrained_results["MoE-Pointer (Vanilla)"]
    sd2_only = constrained_results["MoE-Pointer + SD-2 (PrimalDualMask)"]
    nearest_c = constrained_results["Nearest"]

    ci_summary = {
        "SyncDual_vs_Vanilla_NetObj": paired_bootstrap_ci(arr(full_sync, "net_obj"), arr(vanilla, "net_obj")),
        "SyncDual_vs_Vanilla_TotalViol": paired_bootstrap_ci(arr(full_sync, "total_viol"), arr(vanilla, "total_viol")),
        "SyncDual_vs_Vanilla_CompPct": paired_bootstrap_ci(arr(full_sync, "comp_ratio") * 100, arr(vanilla, "comp_ratio") * 100),
        "SyncDual_vs_SD2Mask_NetObj": paired_bootstrap_ci(arr(full_sync, "net_obj"), arr(sd2_only, "net_obj")),
        "SyncDual_vs_Nearest_NetObj": paired_bootstrap_ci(arr(full_sync, "net_obj"), arr(nearest_c, "net_obj")),
    }
    (RESULTS_DATA_DIR / "bootstrap_ci_summary.json").write_text(
        json.dumps(ci_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Paired Bootstrap 95% CI Summary (20,000 resamples, 20 Hangzhou test days) ===")
    print(json.dumps(ci_summary, indent=2, ensure_ascii=False))
    print("\nALL COURSE EXPERIMENTS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
