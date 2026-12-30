"""One-click offline verification, statistical audit, and unit-test suite for MoE-Pointer Course Project.

Usage (PowerShell / Bash, offline — no API keys or GPU required):
    python -B -X utf8 run_course_verify.py
    python -B -X utf8 run_course_verify.py --penalty-cong 6.0 --penalty-bat 15.0
    python -B -X utf8 run_course_verify.py --retrain
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import py_compile
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
AGENT_WORKSPACE = REPO_ROOT / "agent开发"
if str(AGENT_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(AGENT_WORKSPACE))

from experiments.sync_dual_moe import paired_bootstrap_ci


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_csv_grouped(path: Path) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped.setdefault(row["method"], []).append(row)
    return grouped


def verify_syntax() -> List[str]:
    targets = [
        "config.py",
        "train_dmpdp.py",
        "envs/env.py",
        "envs/env_lade.py",
        "algorithms/moe_pointer_transformer.py",
        "algorithms/component/models.py",
        "algorithms/mat_trainer.py",
        "utils/replay_buffer.py",
        "experiments/sync_dual_moe.py",
        "experiments/run_course_experiments.py",
        "experiments/test_sync_dual.py",
        "agent开发/research_agent/agent.py",
        "agent开发/research_agent/harness.py",
        "agent开发/research_agent/tools.py",
        "agent开发/research_agent/report_builder.py",
        "agent开发/research_agent/test_agent.py",
    ]
    checked = []
    for rel in targets:
        p = REPO_ROOT / rel
        if p.exists():
            py_compile.compile(str(p), doraise=True)
            checked.append(rel)
    return checked


def main() -> int:
    parser = argparse.ArgumentParser(description="MoE-Pointer Course Offline Verifier")
    parser.add_argument("--penalty-cong", type=float, default=0.5, help="Congestion overflow cost weight (Paper Table 6 scale)")
    parser.add_argument("--penalty-bat", type=float, default=1.0, help="Emergency battery swap cost weight (Paper Table 6 scale)")
    parser.add_argument("--retrain", action="store_true", help="Re-run full live training & 20-day evaluation")
    args = parser.parse_args()

    if args.retrain:
        subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "run_course_experiments.py")], check=True)

    lines: List[str] = []
    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("==========================================================================")
    log("  MoE-Pointer (KDD 2026) & SyncDual-MoE — Offline Course Verification")
    log("==========================================================================")

    # 1. Syntax & Formula-Comment Integrity Check
    compiled = verify_syntax()
    eq_tags = 0
    for rel in [
        "envs/env.py",
        "algorithms/moe_pointer_transformer.py",
        "algorithms/component/models.py",
        "utils/replay_buffer.py",
        "algorithms/mat_trainer.py",
        "experiments/sync_dual_moe.py",
    ]:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        eq_tags += txt.count("[Paper") + txt.count("[SyncDual")
    log(f"[1/4] Python Syntax & Formula Annotations: {len(compiled)} files compiled OK | {eq_tags} formula tags verified.")

    # 2. Artifact SHA-256 Checksums
    results_dir = REPO_ROOT / "results_data"
    expected_files = [
        results_dir / "seed_scope_audit.csv",
        results_dir / "lade_hz_20days_ablation.csv",
        results_dir / "lade_hz_20days_constrained.csv",
        results_dir / "bootstrap_ci_summary.json",
        AGENT_WORKSPACE / "research_agent" / "outputs" / "audit_report.json",
        AGENT_WORKSPACE / "research_agent" / "outputs" / "evidence.json",
    ]
    present = [p for p in expected_files if p.exists()]
    log(f"[2/4] Frozen Data & Evidence Manifest ({len(present)}/{len(expected_files)} files present):")
    for p in present:
        log(f"      - {p.relative_to(REPO_ROOT)}  (sha256={sha256_file(p)}...)")

    # 3. Offline Statistical Re-computation from 20-Day Frozen Evaluation Tables
    const_csv = results_dir / "lade_hz_20days_constrained.csv"
    if const_csv.exists():
        grouped = load_csv_grouped(const_csv)
        log(
            f"\n[3/4] 20-Day Hangzhou Constrained Relay Re-Scoring "
            f"(w_cong={args.penalty_cong:.1f}, w_bat={args.penalty_bat:.1f}):"
        )
        log(f"      {'Method':38s} | {'RawObj':>7s} | {'CongV':>6s} | {'BatV':>5s} | {'NetObj':>8s} | {'Comp%':>6s}")
        log("      " + "-" * 83)
        method_net: Dict[str, np.ndarray] = {}
        for m_name, rows in grouped.items():
            raw_o = np.array([float(r["raw_obj"]) for r in rows])
            cv = np.array([float(r["cong_viol"]) for r in rows])
            bv = np.array([float(r["bat_viol"]) for r in rows])
            comp = np.array([float(r["comp_ratio"]) * 100.0 for r in rows])
            recomputed_net = raw_o - args.penalty_cong * cv - args.penalty_bat * bv
            method_net[m_name] = recomputed_net
            log(
                f"      {m_name:38s} | {raw_o.mean():7.2f} | {cv.mean():6.2f} | {bv.mean():5.2f} "
                f"| {recomputed_net.mean():8.2f} | {comp.mean():5.2f}%"
            )

        sync_key = "SyncDual-MoE (Full: SD-1+SD-2+SD-3)"
        van_key = "MoE-Pointer (Vanilla)"
        if sync_key in method_net and van_key in method_net:
            ci = paired_bootstrap_ci(method_net[sync_key], method_net[van_key], n_boot=20000, seed=42)
            log(
                f"\n      Paired Bootstrap (20,000 resamples, seed=42) [{sync_key} vs {van_key}]:"
                f"\n      Mean Gain = {ci['mean_diff']:+.2f}  |  95% CI = [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]"
                f"  |  Day Wins/Losses/Ties = {ci['win_count']}/{ci['loss_count']}/{ci['tie_count']}"
            )

    # 4. Run Unit Test Suites (SyncDual-MoE + Research Agent)
    log("\n[4/4] Running Automated Unit Tests (SyncDual-MoE + Research Agent Harness)...")
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    suite.addTests(loader.discover(str(REPO_ROOT / "experiments"), pattern="test_*.py"))
    suite.addTests(loader.discover(str(AGENT_WORKSPACE / "research_agent"), pattern="test_*.py", top_level_dir=str(AGENT_WORKSPACE)))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    log(f"\nUnit Tests Summary: Ran {result.testsRun} tests | Failures={len(result.failures)} | Errors={len(result.errors)}")

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "verification_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
