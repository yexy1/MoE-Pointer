"""Unit tests for SyncDual-MoE modules (SD-1..SD-4) and paired bootstrap statistics."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from algorithms.component.models import TOKEN_COURIER_NEXT, TOKEN_DRONE_NEXT, MoEFFN
from experiments.sync_dual_moe import (
    AdaptivePotentialShaper,
    ConstraintConfig,
    DualConditionedMoEFFN,
    DualContext,
    OnlineDualUpdater,
    compute_primal_dual_station_weights,
    paired_bootstrap_ci,
)


class SyncDualMoETests(unittest.TestCase):
    def test_sd1_dual_conditioned_moe_recovers_base_when_disabled(self) -> None:
        torch.manual_seed(0)
        base = MoEFFN(n_embd=32)
        ctx = DualContext(enabled_gate=False)
        wrapped = DualConditionedMoEFFN(base, n_embd=32, ctx=ctx)
        x = torch.randn(4, 3, 32)
        y_base, g_base = base(x, TOKEN_DRONE_NEXT)
        y_wrap, g_wrap = wrapped(x, TOKEN_DRONE_NEXT)
        self.assertTrue(torch.allclose(y_base, y_wrap, atol=1e-6))
        self.assertTrue(torch.allclose(g_base, g_wrap, atol=1e-6))

    def test_sd1_dual_conditioned_moe_shifts_gate_under_high_congestion(self) -> None:
        torch.manual_seed(1)
        base = MoEFFN(n_embd=32)
        ctx = DualContext(
            enabled_gate=True,
            summary_vec=torch.tensor([[2.5, 3.0, 0.3, 0.8], [0.1, 0.2, 0.9, 0.1]]),
            dual_vec=torch.tensor([[2.0, 2.5], [0.0, 0.0]]),
        )
        wrapped = DualConditionedMoEFFN(base, n_embd=32, ctx=ctx)
        wrapped.eval()
        x = torch.zeros(2, 1, 32)
        _, g = wrapped(x, TOKEN_DRONE_NEXT)
        # Batch 0 (congested + low battery + positive dual multipliers) activates specialized expert more strongly
        self.assertGreater(float(g[0].item()), float(g[1].item()))
        self.assertGreaterEqual(len(ctx.gate_history), 1)

    def test_sd2_primal_dual_soft_mask_suppresses_overloaded_and_unsafe_stations(self) -> None:
        base_probs = torch.ones(1, 3) / 3.0
        queues = torch.tensor([[0.5, 4.0, 1.0]])  # Station 1 heavily congested (q=4 > kappa=2)
        dists = torch.tensor([[6.0, 6.0, 26.0]])  # Station 2 exceeds drone battery (26 + 4 > 15)
        bat_left = torch.tensor([15.0])
        weights = compute_primal_dual_station_weights(
            base_probs,
            station_queue=queues,
            mu_cong=1.5,
            kappa=2.0,
            flight_distances=dists,
            drone_battery_left=bat_left,
            mu_bat=2.0,
            battery_max=28.0,
            battery_reserve=4.0,
        )
        # Station 0 (uncongested & within battery) must receive highest modulated probability
        self.assertGreater(float(weights[0, 0]), float(weights[0, 1]))
        self.assertGreater(float(weights[0, 0]), float(weights[0, 2]))

    def test_sd3_adaptive_potential_shaper_preserves_shape_and_prioritizes_bottleneck(self) -> None:
        shaper = AdaptivePotentialShaper(gamma=0.99, potential_scale=20.0)
        shaper.reset(2, torch.device("cpu"))
        r = shaper.shape(
            raw_obj_step=torch.tensor([10.0, 10.0]),
            stage1_done_frac=torch.tensor([0.5, 0.5]),
            stage2_done_frac=torch.tensor([0.4, 0.1]),
            stage1_backlog=torch.tensor([5, 5]),
            stage2_backlog=torch.tensor([20, 20]),
        )
        self.assertEqual(r.shape, torch.Size([2]))
        # Instance 0 advanced stage 2 (the heavy backlog stage) more than Instance 1
        self.assertGreater(float(r[0]), float(r[1]))

    def test_sd4_online_dual_updater_projects_non_negative_and_bounded(self) -> None:
        cfg = ConstraintConfig(target_cong_budget=3.0, target_bat_budget=1.0)
        upd = OnlineDualUpdater(mu_cong_init=0.5, mu_bat_init=0.5, lr_dual=0.5, mu_max=5.0, cfg=cfg)
        mc, mb = upd.update(mean_cong_viol=7.0, mean_bat_viol=0.0)
        self.assertAlmostEqual(mc, 2.5)
        self.assertAlmostEqual(mb, 0.0)  # Clipped at 0 when below budget

    def test_paired_bootstrap_ci_identifies_positive_gain(self) -> None:
        a = np.linspace(410.0, 600.0, 20)
        b = a - 35.0
        res = paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
        self.assertAlmostEqual(res["mean_diff"], 35.0, places=4)
        self.assertAlmostEqual(res["ci_low"], 35.0, places=4)
        self.assertEqual(res["win_count"], 20)


if __name__ == "__main__":
    unittest.main()
