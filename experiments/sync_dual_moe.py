"""SyncDual-MoE: Constraint-Conditioned Mixture-of-Experts & Primal-Dual Soft Masking
for Dynamic Multi-Echelon Courier-Drone Relay Delivery (LaDe-hz / Synthetic).

This module implements the patent-grade extension proposed by our Research & Novelty-Check
Agent (`SyncDual-MoE`) non-invasively on top of the upstream `MoE-Pointer` codebase, keeping
upstream source files untouched except for their `[Paper Eq. (1)-(33)]` formula comments.

Equation Index (mapped in report.md Section 2):
- [SyncDual Eq. (SD-1)] Dual-Conditioned Task-Aware MoE Gate (`DualConditionedMoEFFN.forward`)
- [SyncDual Eq. (SD-2)] Primal-Dual Dynamic Prior-Guided Soft Mask (`compute_primal_dual_station_weights`)
- [SyncDual Eq. (SD-3)] Stage-Bottleneck Adaptive Potential Reward Shaping (`AdaptivePotentialShaper.shape`)
- [SyncDual Eq. (SD-4)] Projected Online Dual Multiplier Ascent (`OnlineDualUpdater.update`)
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithms.component.models import (
    TOKEN_COURIER_NEXT,
    TOKEN_DRONE_NEXT,
    TOKEN_REQ_ASSIGN,
    MoEFFN,
)
from envs.env import RELATION
from envs.env_lade import DroneTransferEnvLADE


@dataclass
class ConstraintConfig:
    """Operational physical constraints aligned with Paper Section 6.5 / Table 6."""

    station_capacity: int = 2          # Concurrent turnaround capacity kappa per station per step
    battery_max: float = 28.0          # Drone max flight range E_max (km / 1km grid units)
    battery_reserve: float = 4.0       # Minimum safe reserve margin delta_safe before swap
    congestion_penalty: float = 4.0    # Operational holding cost per overflow vehicle/parcel
    battery_swap_penalty: float = 12.0 # Operational emergency swap downtime penalty
    target_cong_budget: float = 4.0    # Allowed per-episode station overflow budget C_bar_cong
    target_bat_budget: float = 0.5     # Allowed per-episode emergency swap budget C_bar_bat


@dataclass
class DualContext:
    """Shared runtime context broadcasting physical constraint summaries & dual multipliers."""

    enabled_gate: bool = False
    enabled_mask: bool = False
    mu_cong: float = 1.2
    mu_bat: float = 2.0
    kappa: float = 2.0
    battery_max: float = 28.0
    battery_reserve: float = 4.0
    # Tensors updated at every environment step:
    station_queue: Optional[torch.Tensor] = None       # [B, S]
    drone_battery: Optional[torch.Tensor] = None       # [B, D]
    summary_vec: Optional[torch.Tensor] = None         # [B, 4] normalized constraint state c_t
    dual_vec: Optional[torch.Tensor] = None            # [B, 2] dual multiplier vector mu_t
    gate_history: List[Tuple[int, float]] = field(default_factory=list)


class DualConditionedMoEFFN(nn.Module):
    """Wraps upstream `MoEFFN` with constraint-state & dual-multiplier gating."""

    def __init__(self, base_moe: MoEFFN, n_embd: int, ctx: DualContext):
        super().__init__()
        self.shared = base_moe.shared
        self.req_assign = base_moe.req_assign
        self.courier_next = base_moe.courier_next
        self.drone_next = base_moe.drone_next
        self.gate = base_moe.gate
        self.ctx = ctx

        # Constraint state c_t in R^4: [mean_q/kappa, max_q/kappa, mean_bat/E_max, min_bat/E_max]
        self.constraint_proj = nn.Linear(4, 1, bias=False)
        # Dual multiplier vector mu_t in R^2: [mu_cong, mu_bat]
        self.dual_proj = nn.Linear(2, 1, bias=False)
        # Task-specific sensitivity bias for [ReqAssign, CourierRoute, DroneRoute]
        self.stage_dual_gain = nn.Parameter(torch.tensor([0.15, 0.45, 0.65], dtype=torch.float32))

        # Initialize smoothly so zero-constraint state recovers exact pretrained MoE-Pointer gate
        nn.init.constant_(self.constraint_proj.weight, 0.35)
        nn.init.constant_(self.dual_proj.weight, 0.25)

    def forward(self, x: torch.Tensor, token_type: int) -> Tuple[torch.Tensor, torch.Tensor]:
        y_shared = self.shared(x)
        if token_type == TOKEN_REQ_ASSIGN:
            y_spec = self.req_assign(x)
        elif token_type == TOKEN_COURIER_NEXT:
            y_spec = self.courier_next(x)
        elif token_type == TOKEN_DRONE_NEXT:
            y_spec = self.drone_next(x)
        else:
            y_spec = 0.0 * y_shared

        # [SyncDual Eq. (SD-1)] 约束状态与对偶乘子双条件门控混合专家 (Dual-Conditioned Task-Aware MoE):
        # lambda_tau(x_m, c_t, mu_t) = sigma(x_m W_o + gain_tau * (c_t W_c + mu_t W_mu))
        # y_m = (1 - lambda_tau) * E_s(x_m) + lambda_tau * E_tau(x_m)
        logits = self.gate(x)
        if (
            self.ctx.enabled_gate
            and self.ctx.summary_vec is not None
            and self.ctx.dual_vec is not None
            and self.ctx.summary_vec.shape[0] == x.shape[0]
        ):
            gain = self.stage_dual_gain[min(max(int(token_type), 0), 2)]
            c_shift = self.constraint_proj(self.ctx.summary_vec) + self.dual_proj(self.ctx.dual_vec)
            logits = logits + gain * c_shift.unsqueeze(1)

        g = torch.sigmoid(logits)
        y = (1.0 - g) * y_shared + g * y_spec
        if not self.training:
            self.ctx.gate_history.append((int(token_type), float(g.mean().item())))
        return y, g


def attach_dual_conditioned_moe(transformer: nn.Module, ctx: DualContext) -> DualContext:
    """Replace each `DecodeBlock.moe` inside `MoePointerTransformer.decoder` non-destructively."""
    for blk in transformer.decoder.blocks:
        if getattr(blk, "use_moe", False) and isinstance(blk.moe, MoEFFN):
            blk.moe = DualConditionedMoEFFN(blk.moe, transformer.n_embd, ctx).to(
                next(transformer.parameters()).device
            )
    return ctx


def compute_primal_dual_station_weights(
    base_station_probs: torch.Tensor,
    station_queue: torch.Tensor,
    mu_cong: float,
    kappa: float,
    flight_distances: Optional[torch.Tensor] = None,
    drone_battery_left: Optional[torch.Tensor] = None,
    mu_bat: float = 0.0,
    battery_max: float = 28.0,
    battery_reserve: float = 4.0,
) -> torch.Tensor:
    """Compute differentiable primal-dual soft mask weights over candidate stations [B, S]."""
    # [SyncDual Eq. (SD-2)] 原对偶动态先验引导软掩码 (Primal-Dual Dynamic Soft Mask):
    # M_dual(a = n_s | c_t, mu_t) = M_base(n_s) * exp(-mu_cong * max(0, q_s + 1 - kappa)/kappa
    #                                                - mu_bat * max(0, d_{u,s} + delta_safe - e_u)/E_max)
    overflow_ratio = F.relu(station_queue + 1.0 - kappa) / max(kappa, 1.0)
    penalty = mu_cong * overflow_ratio

    if flight_distances is not None and drone_battery_left is not None and mu_bat > 0.0:
        # Estimate required leg + minimum relay buffer
        shortfall = F.relu(flight_distances + battery_reserve - drone_battery_left.unsqueeze(-1))
        penalty = penalty + mu_bat * (shortfall / max(battery_max, 1.0))

    modulation = torch.exp(-penalty).clamp(min=1e-3, max=1.0)
    return base_station_probs * modulation


class AdaptivePotentialShaper:
    """Policy-invariant stage-bottleneck adaptive potential reward shaper."""

    def __init__(self, gamma: float = 0.99, potential_scale: float = 18.0):
        self.gamma = gamma
        self.potential_scale = potential_scale
        self.prev_potential: Optional[torch.Tensor] = None

    def reset(self, batch_size: int, device: torch.device) -> None:
        self.prev_potential = torch.zeros(batch_size, dtype=torch.float32, device=device)

    def shape(
        self,
        raw_obj_step: torch.Tensor,
        stage1_done_frac: torch.Tensor,
        stage2_done_frac: torch.Tensor,
        stage1_backlog: torch.Tensor,
        stage2_backlog: torch.Tensor,
    ) -> torch.Tensor:
        # [SyncDual Eq. (SD-3)] 阶段瓶颈感知自适应势能奖励塑形 (Adaptive Potential Shaping):
        # w_{k,t} = softmax(backlog_{k,t} / (mean_backlog_t + 1))
        # Phi(s_t) = eta * (w_{1,t} * F_{1,t} + 2 * w_{2,t} * F_{2,t})
        # r_t^{adapt} = r_t^{obj} + gamma * Phi(s_{t+1}) - Phi(s_t)
        backlogs = torch.stack([stage1_backlog.float(), stage2_backlog.float()], dim=-1)
        norm_denom = backlogs.mean(dim=-1, keepdim=True) + 1.0
        weights = F.softmax(backlogs / norm_denom, dim=-1)

        phi_next = self.potential_scale * (
            weights[:, 0] * stage1_done_frac + 2.0 * weights[:, 1] * stage2_done_frac
        )
        if self.prev_potential is None or self.prev_potential.shape != phi_next.shape:
            self.prev_potential = torch.zeros_like(phi_next)
        shaped = raw_obj_step + self.gamma * phi_next - self.prev_potential
        self.prev_potential = phi_next.detach()
        return shaped


class OnlineDualUpdater:
    """Projected Lagrangian dual ascent updater for station congestion & battery constraints."""

    def __init__(
        self,
        mu_cong_init: float = 0.8,
        mu_bat_init: float = 1.2,
        lr_dual: float = 0.15,
        mu_max: float = 6.0,
        cfg: Optional[ConstraintConfig] = None,
    ):
        self.cfg = cfg or ConstraintConfig()
        self.mu_cong = mu_cong_init
        self.mu_bat = mu_bat_init
        self.lr_dual = lr_dual
        self.mu_max = mu_max

    def update(self, mean_cong_viol: float, mean_bat_viol: float) -> Tuple[float, float]:
        # [SyncDual Eq. (SD-4)] 拉格朗日对偶乘子在线投影梯度上升更新:
        # mu_i^{(k+1)} = clip(mu_i^{(k)} + eta_mu * (C_hat_i^{(k)} - C_bar_i), 0, mu_max)
        self.mu_cong = float(
            np.clip(
                self.mu_cong + self.lr_dual * (mean_cong_viol - self.cfg.target_cong_budget),
                0.0,
                self.mu_max,
            )
        )
        self.mu_bat = float(
            np.clip(
                self.mu_bat + self.lr_dual * (mean_bat_viol - self.cfg.target_bat_budget),
                0.0,
                self.mu_max,
            )
        )
        return self.mu_cong, self.mu_bat


class ConstrainedRelayEnvLADE(DroneTransferEnvLADE):
    """Real-world LaDe relay environment augmented with station turnaround capacity kappa
    and drone flight battery endurance E_max (Paper Section 6.5 / Table 6)."""

    def __init__(
        self,
        constraint_cfg: Optional[ConstraintConfig] = None,
        use_adaptive_shaping: bool = False,
        **kwargs,
    ):
        self.cfg = constraint_cfg or ConstraintConfig()
        self.use_adaptive_shaping = use_adaptive_shaping
        self.shaper = AdaptivePotentialShaper(gamma=0.99, potential_scale=25.0)
        super().__init__(**kwargs)

    def reset(self, eval_all_sequential: bool = False, **kwargs):
        obs = super().reset(**kwargs)
        if eval_all_sequential and not self.is_train:
            # Evaluate all 20 Hangzhou test days in deterministic natural order 0..batch_size-1
            requests_from = self.cached["test_requests_from"]
            requests_to = self.cached["test_requests_to"]
            requests_value = self.cached["test_requests_value"]
            frame_accumulate = self.cached["test_frame_accumulate"]
            idx = torch.arange(self.batch_size, device=self.device)
            visible = torch.full([self.batch_size, self.n_tot_requests], False, device=self.device)
            initial_counts = frame_accumulate[idx, 0]
            visible[self.requests_arange[None, :] < initial_counts[:, None]] = True
            self.requests["from"] = requests_from[idx].clone()
            self.requests["to"] = requests_to[idx].clone()
            self.requests["value"] = requests_value[idx].clone()
            self.requests["visible"] = visible
            self.requests["appear"] = (
                (self.requests_arange[None, :, None] < frame_accumulate[idx, None, :])
                .to(torch.int64)
                .argmax(-1)
            )
            self._global["n_exist_requests"] = frame_accumulate[idx, 0].clone()
            self._global["courier_request"].fill_(RELATION.no_relation.value)
            self._global["courier_request"].masked_fill_(
                (self.requests_arange >= frame_accumulate[idx, -1:])[:, None, :],
                RELATION.padded.value,
            )
            self._global["drone_request"].fill_(RELATION.no_relation.value)
            self._global["drone_request"].masked_fill_(
                (self.requests_arange >= frame_accumulate[idx, -1:])[:, None, :],
                RELATION.padded.value,
            )
            self.frame_n_accumulate_requests = frame_accumulate[idx].clone()
            obs, self.pre_unobs = self.get_obs()
            self.pre_obs = obs

        self.drone_battery = torch.full(
            [self.batch_size, self.n_drone],
            float(self.cfg.battery_max),
            dtype=torch.float32,
            device=self.device,
        )
        self.station_queue = torch.zeros(
            [self.batch_size, self.n_station], dtype=torch.float32, device=self.device
        )
        self.ep_cong_violations = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        self.ep_bat_violations = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        self.shaper.reset(self.batch_size, self.device)
        self._update_constraint_state()
        return obs

    def _update_constraint_state(self) -> None:
        """Compute per-station active turnaround load [B, S] (vehicles actively landing/departing
        or queued Stage-2 parcels, excluding idle parked vehicles with time_left == 0)."""
        station_nodes = self._global["station_idx"][:, :-1]  # [B, S]
        # Vehicles actively arriving/servicing within 1-2 steps (1 <= time_left <= 2)
        c_arriving = ((self.couriers["time_left"] >= 1) & (self.couriers["time_left"] <= 2)).unsqueeze(-1) & (
            self.couriers["target"].unsqueeze(-1) == station_nodes.unsqueeze(1)
        )  # [B, C, S]
        d_arriving = ((self.drones["time_left"] >= 1) & (self.drones["time_left"] <= 2)).unsqueeze(-1) & (
            self.drones["target"].unsqueeze(-1) == station_nodes.unsqueeze(1)
        )  # [B, D, S]
        # Stage-2 waiting parcels buffered at each origin station
        s1_done = (self._global["courier_request"] == RELATION.deliveryed_stage1.value).any(dim=1)
        s2_unassigned = (self._global["drone_request"] == RELATION.no_relation.value).all(dim=1)
        waiting_stage2 = s1_done & s2_unassigned  # [B, R]
        req_at_station = waiting_stage2.unsqueeze(-1) & (
            self.requests["station1"].unsqueeze(-1) == station_nodes.unsqueeze(1)
        )  # [B, R, S]

        # Concurrent station service load (Paper Appendix E: vehicles served per step <= kappa)
        self.station_queue = (
            d_arriving.float().sum(dim=1)
            + c_arriving.float().sum(dim=1)
            + 0.25 * req_at_station.float().sum(dim=1)
        )

    def get_constraint_summary(self) -> torch.Tensor:
        """Return normalized 4-D constraint summary vector c_t in [B, 4]."""
        q_norm = self.station_queue / max(float(self.cfg.station_capacity), 1.0)
        b_norm = self.drone_battery / max(float(self.cfg.battery_max), 1.0)
        return torch.stack(
            [
                q_norm.mean(dim=-1),
                q_norm.max(dim=-1).values,
                b_norm.mean(dim=-1),
                1.0 - b_norm.min(dim=-1).values,  # battery depletion risk
            ],
            dim=-1,
        )

    def step(self, actions):
        prev_drone_float = self.drones["float_time_left"].clone()
        prev_drone_target = self.drones["target"].clone()
        d_was_idle = self.drones["time_left"] == 0

        obs, rewards, dones, infos = super().step(actions)

        # 1. Measure drone flight distance in this step & update battery
        new_target = actions["drone"]
        dispatched = d_was_idle & (new_target != prev_drone_target)
        leg_dist = self._global["node_node"][
            self.batch_arange[:, None], prev_drone_target, new_target
        ].float()
        step_fly_dist = torch.where(
            dispatched,
            leg_dist.clamp(max=float(self.drone_speed_ratio)),
            prev_drone_float.clamp(0.0, 1.0) * float(self.drone_speed_ratio),
        )
        self.drone_battery = self.drone_battery - step_fly_dist

        # Drones resting idle at a station swap/recharge cleanly
        idle_recharge = d_was_idle & (~dispatched)
        self.drone_battery = torch.where(
            idle_recharge,
            torch.full_like(self.drone_battery, float(self.cfg.battery_max)),
            self.drone_battery,
        )

        # Detect battery reserve violations (emergency forced battery swap)
        bat_viol_mask = self.drone_battery < float(self.cfg.battery_reserve)
        step_bat_viol = bat_viol_mask.float().sum(dim=-1)  # [B]
        # Refill after emergency swap penalty
        self.drone_battery = torch.where(
            bat_viol_mask,
            torch.full_like(self.drone_battery, float(self.cfg.battery_max)),
            self.drone_battery,
        )

        # 2. Measure station turnaround capacity kappa overflow
        self._update_constraint_state()
        overflow_per_station = F.relu(self.station_queue - float(self.cfg.station_capacity))
        step_cong_viol = (overflow_per_station > 0.5).float().sum(dim=-1)  # [B]

        self.ep_cong_violations += step_cong_viol
        self.ep_bat_violations += step_bat_viol

        # Constrained operational net profit increment
        penalty_cost = (
            self.cfg.congestion_penalty * step_cong_viol
            + self.cfg.battery_swap_penalty * step_bat_viol
        )
        raw_obj_step = infos["stage3_rewards"]
        constrained_obj_step = raw_obj_step - penalty_cost

        infos["raw_stage3_rewards"] = raw_obj_step.clone()
        infos[" constrained_obj_step"] = constrained_obj_step.clone()
        infos["stage3_rewards"] = constrained_obj_step
        infos["step_cong_viol"] = step_cong_viol
        infos["step_bat_viol"] = step_bat_viol
        infos["ep_cong_violations"] = self.ep_cong_violations.clone()
        infos["ep_bat_violations"] = self.ep_bat_violations.clone()

        if self.use_adaptive_shaping:
            s1_backlog = (
                self.requests["visible"]
                & (self._global["courier_request"] == RELATION.no_relation.value).all(dim=1)
            ).sum(dim=-1)
            s2_backlog = (
                (self._global["courier_request"] == RELATION.deliveryed_stage1.value).any(dim=1)
                & (self._global["drone_request"] == RELATION.no_relation.value).all(dim=1)
            ).sum(dim=-1)
            rewards = 10.0 * self.shaper.shape(
                constrained_obj_step,
                infos["global_finish_stage1_ratio"],
                infos["global_finish_stage2_ratio"],
                s1_backlog,
                s2_backlog,
            )
        else:
            rewards = rewards - 10.0 * penalty_cost

        return obs, rewards, dones, infos


@contextlib.contextmanager
def primal_dual_routing_hook(
    env: ConstrainedRelayEnvLADE,
    obs: dict,
    ctx: DualContext,
):
    """Context manager updating `ctx` (Eq. SD-1) and modulating `obs['global']` station
    distance priors perceived by PSM (Eq. SD-2), restoring true distances immediately after."""
    ctx.summary_vec = env.get_constraint_summary()
    ctx.station_queue = env.station_queue
    ctx.drone_battery = env.drone_battery
    ctx.dual_vec = torch.tensor(
        [[ctx.mu_cong, ctx.mu_bat]], dtype=torch.float32, device=env.device
    ).expand(env.batch_size, -1)

    if not ctx.enabled_mask:
        yield
        return

    g_obs = obs["global"]
    orig_sta_nn = g_obs["station_node_node"]

    # Keep g_obs["node_node"] untouched so Encoder SSRA BatchNorm1d (Eq. 8) receives exact
    # true spatial distances! Modulate ONLY `station_node_node` used by Drone Routing PSM (Eq. SD-2).
    overflow = F.relu(env.station_queue + 0.5 - ctx.kappa) / max(ctx.kappa, 1.0)  # [B, S]
    cong_scale = torch.exp(ctx.mu_cong * overflow).clamp(1.0, 6.0)  # [B, S]

    mean_bat = env.drone_battery.mean(dim=-1, keepdim=True)  # [B, 1]
    sta_dists = orig_sta_nn.float()  # [B, S, S]
    shortfall = F.relu(sta_dists + ctx.battery_reserve - mean_bat.unsqueeze(-1)) / max(
        ctx.battery_max, 1.0
    )
    bat_scale = torch.exp(ctx.mu_bat * shortfall).clamp(1.0, 8.0)  # [B, S, S]

    mod_sta_nn = (sta_dists * cong_scale.unsqueeze(1) * bat_scale).clamp_min(1.0).round().to(orig_sta_nn.dtype)
    g_obs["station_node_node"] = mod_sta_nn
    try:
        yield
    finally:
        g_obs["station_node_node"] = orig_sta_nn


def paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_boot: int = 20000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute paired mean difference (A - B) and 95% percentile bootstrap CI across instances."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"Expected 1-D equal-length arrays, got {a.shape} vs {b.shape}")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "n_instances": int(len(diff)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "win_count": int((diff > 1e-9).sum()),
        "loss_count": int((diff < -1e-9).sum()),
        "tie_count": int((np.abs(diff) <= 1e-9).sum()),
    }
