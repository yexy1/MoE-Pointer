"""Unit tests for the Research & Patent-Novelty Agent Harness, Tools, and Falsification Engine."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

AGENT_WORKSPACE = Path(__file__).resolve().parent.parent
if str(AGENT_WORKSPACE) not in sys.path:
    sys.path.insert(0, str(AGENT_WORKSPACE))

from research_agent.harness import CitationGuardrail, ContextManager, TraceLogger
from research_agent.novelty_engine import (
    challenge_claim,
    evaluate_frozen_results,
    search_evidence,
)
from research_agent.tools import read_local_file


class ResearchAgentTests(unittest.TestCase):
    def test_citation_guardrail_flags_ungrounded_and_passes_grounded(self) -> None:
        evidence = {
            "seed_and_key_refs": [
                {"doi": "10.1145/3637528.3671548", "arxiv_id": "2405.01029"}
            ],
            "tracks": [],
        }
        patents = [{"patent_id": "CN113283827A", "verified": True}]

        good_md = (
            "Seed [DOI](https://doi.org/10.1145/3770855.3818924), "
            "LaDe [DOI](https://doi.org/10.1145/3637528.3671548), "
            "MVMoE [arXiv](https://arxiv.org/abs/2405.01029), "
            "Patent [CN113283827A](https://patents.google.com/patent/CN113283827A/zh)."
        )
        audit_ok = CitationGuardrail.audit(good_md, evidence=evidence, patents=patents)
        self.assertTrue(audit_ok["passed"])
        self.assertEqual(audit_ok["ungrounded"], [])

        bad_md = good_md + " Hallucinated [Fake](https://doi.org/10.9999/fake.2099)."
        audit_bad = CitationGuardrail.audit(bad_md, evidence=evidence, patents=patents)
        self.assertFalse(audit_bad["passed"])
        self.assertEqual(len(audit_bad["ungrounded"]), 1)

    def test_context_manager_compacts_and_trims(self) -> None:
        ctx = ContextManager(max_chars=1200, max_tool_msg_chars=160)
        huge_payload = {"abstract": "A" * 500}
        compacted = ctx.compact_tool_output(huge_payload)
        self.assertLessEqual(len(compacted), 220)
        self.assertIn("truncated", compacted)

        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            *[{"role": "tool", "content": "T" * 900} for _ in range(5)],
        ]
        trimmed = ctx.trim_messages(msgs)
        self.assertEqual(len(trimmed), 7)
        self.assertIn("Compacted by ContextManager", trimmed[2]["content"])

    def test_trace_logger_writes_valid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trace.jsonl"
            logger = TraceLogger(p)
            logger.log(1, "init", {"ok": True})
            logger.log(2, "done", {"items": 3})
            rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["event"], "init")
            self.assertEqual(rows[1]["detail"]["items"], 3)

    def test_read_local_file_blocks_traversal(self) -> None:
        readme = read_local_file("README.md", max_chars=200)
        self.assertTrue(len(readme) > 20)
        with self.assertRaises(ValueError):
            read_local_file("../../Windows/win.ini")

    def test_challenge_rejects_broad_two_echelon_drl_claim_with_cn_patent(self) -> None:
        res = challenge_claim("两级配送 无人机 深度强化学习")
        self.assertGreaterEqual(len(res["direct_counterexamples"]), 2)
        ids = {d["id"] for d in res["direct_counterexamples"]}
        self.assertIn("P1", ids)  # CN113283827A
        self.assertIn("S0", ids)  # MoE-Pointer

    def test_challenge_rejects_plain_moe_routing_with_mvmoe(self) -> None:
        res = challenge_claim("强化学习 自回归 混合专家")
        ids = {d["id"] for d in res["direct_counterexamples"]}
        self.assertIn("L1", ids)  # MVMoE (ICML 2024)

    def test_challenge_preserves_full_syncdual_moe_combination(self) -> None:
        res = challenge_claim("多级配送 自回归 混合专家 站点拥堵 电池续航 双条件约束对偶门控 原对偶软掩码 阶段积压势能塑形")
        self.assertEqual(res["direct_counterexamples"], [])
        self.assertGreaterEqual(len(res["recognized_tags"]), 7)
        self.assertTrue(len(res["closest_partial"]) >= 1)
        self.assertEqual(res["closest_partial"][0]["id"], "S0")

    def test_search_evidence_filters_by_kind(self) -> None:
        pat_hits = search_evidence("无人机 强化学习", kind="patent")
        self.assertTrue(all(h["kind"] == "patent" for h in pat_hits["curated_card_hits"]))
        self.assertGreaterEqual(len(pat_hits["curated_card_hits"]), 2)

    def test_evaluate_frozen_results_computes_penalty_ranking_and_crossover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "eval.csv"
            with open(csv_p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["method", "day_idx", "raw_obj", "cong_viol", "bat_viol", "comp_ratio"],
                )
                w.writeheader()
                w.writerow({"method": "MoE-Pointer (Vanilla)", "day_idx": 0, "raw_obj": 600.0, "cong_viol": 10.0, "bat_viol": 2.0, "comp_ratio": 0.65})
                w.writerow({"method": "SyncDual-MoE (Full: SD-1+SD-2+SD-3)", "day_idx": 0, "raw_obj": 590.0, "cong_viol": 2.0, "bat_viol": 0.0, "comp_ratio": 0.67})

            # At zero penalty, Vanilla has higher raw_obj (600 > 590); at default (4, 12), SyncDual wins (582 > 536)
            zero_eval = evaluate_frozen_results(csv_p, penalty_cong=0.0, penalty_bat=0.0)
            self.assertEqual(zero_eval["recommended_method"], "MoE-Pointer (Vanilla)")

            std_eval = evaluate_frozen_results(csv_p, penalty_cong=4.0, penalty_bat=12.0)
            self.assertEqual(std_eval["recommended_method"], "SyncDual-MoE (Full: SD-1+SD-2+SD-3)")
            self.assertAlmostEqual(std_eval["uniform_violation_crossover_lambda"], 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
