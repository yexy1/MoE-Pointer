"""Unit and harness guardrail tests for `research_agent`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_agent.harness import CitationGuardrail, ContextManager, TraceLogger
from research_agent.report_builder import build_survey_markdown
from research_agent.tools import read_local_file


class ResearchAgentTests(unittest.TestCase):
    """Verify Harness Engineering primitives, safety boundaries, and grounded report building."""

    def test_citation_guardrail_flags_ungrounded_and_passes_grounded(self) -> None:
        evidence = {
            "seed_and_key_refs": [
                {
                    "title": "Grounded Paper",
                    "authors": ["A. Author"],
                    "year": 2025,
                    "venue": "KDD",
                    "doi": "10.1145/1234567.8901234",
                    "arxiv_id": "",
                    "url": "https://doi.org/10.1145/1234567.8901234",
                    "abstract": "Test abstract",
                }
            ],
            "tracks": [
                {
                    "track_id": "track1",
                    "title": "Track 1",
                    "query": "test",
                    "openalex_total": 1,
                    "arxiv_total": 1,
                    "papers": [
                        {
                            "title": "arXiv Paper",
                            "authors": ["B. Author"],
                            "year": 2024,
                            "venue": "arXiv",
                            "doi": "",
                            "arxiv_id": "2401.00001",
                            "url": "https://arxiv.org/abs/2401.00001",
                            "abstract": "arXiv abstract",
                        }
                    ],
                }
            ],
        }
        patents = [
            {
                "patent_id": "CN113283827A",
                "verified": True,
                "title": "一种基于深度强化学习的两阶段无人机物流路径规划方法",
                "date": "2021-04-16",
                "abstract": "Patent abstract",
                "url": "https://patents.google.com/patent/CN113283827A/zh",
                "error": "",
            }
        ]
        bad_md = (
            "Seed DOI 10.1145/3770855.3818924, fake DOI 10.9999/fake.doi, "
            "fake arXiv https://arxiv.org/abs/9999.99999, "
            "fake patent https://patents.google.com/patent/CN0000000A/zh."
        )
        bad_audit = CitationGuardrail.audit(bad_md, evidence=evidence, patents=patents)
        self.assertFalse(bad_audit["passed"])
        self.assertEqual(
            bad_audit["ungrounded"],
            ["DOI:10.9999/fake.doi", "arXiv:9999.99999", "Patent:CN0000000A"],
        )

        good_md = build_survey_markdown(
            run_meta={"mode": "test", "timestamp": "2026-12-18T16:10:00+08:00"},
            code_facts={"moe_pointer_lines": 705, "models_lines": 299},
            evidence=evidence,
            novelty_checks=[
                {
                    "label": "Test Check",
                    "openalex_query": "test",
                    "arxiv_query": 'all:"test"',
                    "openalex_total": 0,
                    "arxiv_total": 0,
                    "openalex_top_hits": [],
                    "arxiv_top_hits": [],
                }
            ],
            patents=patents,
        )
        good_audit = CitationGuardrail.audit(good_md, evidence=evidence, patents=patents)
        self.assertTrue(good_audit["passed"], msg=str(good_audit))
        self.assertEqual(good_audit["ungrounded"], [])

    def test_context_manager_compacts_and_trims(self) -> None:
        ctx = ContextManager(max_chars=1200, max_tool_msg_chars=300)
        compact = ctx.compact_tool_output("x" * 1000)
        self.assertLessEqual(len(compact), 300)
        self.assertIn("ContextManager truncated", compact)

        msgs = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "USR"},
            {"role": "tool", "content": "A" * 900},
            {"role": "assistant", "content": "MID"},
            {"role": "tool", "content": "B" * 900},
            {"role": "assistant", "content": "END"},
        ]
        trimmed = ctx.trim_messages(msgs)
        self.assertEqual(trimmed[0]["content"], "SYS")
        self.assertEqual(trimmed[1]["content"], "USR")
        self.assertIn("Compacted by ContextManager", trimmed[2]["content"])

    def test_trace_logger_writes_valid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / "trace.jsonl"
            logger = TraceLogger(trace_file)
            logger.log(1, "step_one", {"ok": True})
            lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(rec["step"], 1)
            self.assertEqual(rec["event"], "step_one")

    def test_read_local_file_blocks_traversal(self) -> None:
        with self.assertRaises(ValueError):
            read_local_file("../outside.txt")
        self.assertIn("Running Instructions", read_local_file("README.md", max_chars=500))


if __name__ == "__main__":
    unittest.main()
