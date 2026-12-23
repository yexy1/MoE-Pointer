"""Research & Patent-Novelty Audit Agent for MoE-Pointer.

Implements an NTU ML 2026 Spring HW2-style agent combining Context Engineering
(`AGENTS.md`) and Harness Engineering (`TraceLogger`, `ContextManager`,
`CitationGuardrail`), supporting both:
- `--mode pipeline`: deterministic, reproducible multi-stage tool execution
  against live OpenAlex, arXiv, Google Patents, and local repository files.
- `--mode llm`: full OpenAI-compatible ReAct tool-calling loop with a mandatory
  CitationGuardrail save gate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_agent.harness import CitationGuardrail, ContextManager, TraceLogger
from research_agent.report_builder import build_survey_markdown
from research_agent.tools import (
    OUTPUTS_DIR,
    TOOL_DISPATCH,
    TOOL_SCHEMAS,
    check_novelty_queries,
    fetch_patent_metadata,
    read_local_file,
    save_markdown,
    search_arxiv,
    search_openalex,
)

AGENT_DIR = Path(__file__).resolve().parent
AGENTS_MD_PATH = AGENT_DIR / "AGENTS.md"


def _now_iso() -> str:
    """Return local ISO-8601 timestamp with second precision."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, payload: Any) -> None:
    """Persist structured JSON evidence cleanly with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _inspect_local_code(trace: TraceLogger, step: int) -> tuple[dict[str, Any], int]:
    """Read key repository files via read_local_file and record line statistics."""
    targets = {
        "readme": "README.md",
        "config": "config.py",
        "train": "train_dmpdp.py",
        "moe_pointer": "algorithms/moe_pointer_transformer.py",
        "models": "algorithms/component/models.py",
        "trainer": "algorithms/mat_trainer.py",
        "env": "envs/env.py",
        "env_lade": "envs/env_lade.py",
    }
    facts: dict[str, Any] = {"files": {}}
    for key, rel in targets.items():
        text = read_local_file(rel, max_chars=60000)
        line_count = len(text.splitlines())
        facts["files"][rel] = line_count
        if key == "moe_pointer":
            facts["moe_pointer_lines"] = line_count
        elif key == "models":
            facts["models_lines"] = line_count
        trace.log(step, "tool:read_local_file", {"path": rel, "lines": line_count})
        step += 1
    return facts, step


def _collect_seed_baselines(trace: TraceLogger, step: int) -> tuple[list[dict[str, Any]], int]:
    """Retrieve verified metadata for key baselines & foundational works cited by MoE-Pointer."""
    baseline_queries = [
        ("LaDe: The First Comprehensive Last-mile Express Dataset from Industry", "数据集基础（LaDe 杭州/上海/重庆轨迹源）", 2023),
        ("MAPDP: Cooperative Multi-Agent Reinforcement Learning to Solve Pickup and Delivery Problems", "核心多智能体 RL 基线（Zong et al., AAAI 2022）", 2022),
        ("PARCO: Parallel Autoregressive Models for Multi-Agent Combinatorial Optimization", "核心并行动自回归 NCO 基线（Berto et al., NeurIPS 2025）", 2024),
        ("DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models", "共享+专有 MoE 专家架构思想基础（Dai et al., ACL 2024）", 2024),
        ("Attention, Learn to Solve Routing Problems!", "Transformer 注意力路径求解开创工作（Kool et al., ICLR 2019）", 2018),
        ("An exact algorithm for the two-echelon vehicle routing problem with drones", "两级车机协同精确求解基线（Zhou et al., TR-B 2023）", 2022),
        ("Column-and-row generation based exact algorithm for relay-based on-demand delivery systems", "接力式即时配送运筹学背景（He & Zhen, TR-B 2025）", 2024),
    ]
    refs: list[dict[str, Any]] = []
    for query, note, from_yr in baseline_queries:
        res = search_openalex(query, from_year=from_yr, per_page=2)
        trace.log(
            step,
            "tool:search_openalex_baseline",
            {"query": query, "total_count": res["total_count"], "returned": res["returned_count"]},
        )
        step += 1
        if res["results"]:
            top = dict(res["results"][0])
            top["relation_note"] = note
            refs.append(top)
    return refs, step


def _collect_five_tracks(trace: TraceLogger, step: int) -> tuple[list[dict[str, Any]], int]:
    """Query OpenAlex & arXiv across all 5 research tracks defined in AGENTS.md."""
    track_specs = [
        {
            "track_id": "track1",
            "title": "脉络 1：多级车辆路径与空地接力配送（2E-VRP / Courier–Drone Relay）",
            "oa_query": "two-echelon vehicle routing drone relay delivery",
            "ax_query": 'all:"two-echelon" AND (all:"drone" OR all:"relay")',
            "from_year": 2020,
        },
        {
            "track_id": "track2",
            "title": "脉络 2：深度强化学习与神经组合优化求解动态取送问题（DRL / NCO for Dynamic PDP & VRP）",
            "oa_query": "reinforcement learning dynamic pickup and delivery vehicle routing",
            "ax_query": '(all:"pickup and delivery" OR all:"vehicle routing") AND all:"reinforcement learning" AND all:"dynamic"',
            "from_year": 2020,
        },
        {
            "track_id": "track3",
            "title": "脉络 3：混合专家（MoE）与关系/图注意力 Transformer 路由模型",
            "oa_query": "mixture of experts transformer vehicle routing combinatorial optimization",
            "ax_query": '(all:"mixture of experts" OR all:"relational attention") AND (all:"vehicle routing" OR all:"combinatorial optimization")',
            "from_year": 2021,
        },
        {
            "track_id": "track4",
            "title": "脉络 4：约束强化学习、动作掩码与拥堵/能耗/时间窗感知配送（CMDP / Lagrangian / Masking）",
            "oa_query": "constrained reinforcement learning lagrangian action mask vehicle routing",
            "ax_query": '(all:"constrained reinforcement learning" OR all:"lagrangian" OR all:"action mask") AND (all:"vehicle routing" OR all:"drone")',
            "from_year": 2020,
        },
        {
            "track_id": "track5",
            "title": "脉络 5：车载无人机与移动中转协同路径规划（Truck–Drone / FSTSP / VRPD / Mobile Hub）",
            "oa_query": "flying sidekick traveling salesman truck drone collaborative routing",
            "ax_query": '(all:"flying sidekick" OR (all:"truck" AND all:"drone")) AND (all:"routing" OR all:"path planning")',
            "from_year": 2021,
        },
    ]

    tracks: list[dict[str, Any]] = []
    for spec in track_specs:
        oa_res = search_openalex(spec["oa_query"], from_year=spec["from_year"], per_page=5)
        ax_res = search_arxiv(spec["ax_query"], max_results=4)
        merged: list[dict[str, Any]] = []
        seen_titles: set[str] = set()
        for item in oa_res["results"][:4] + ax_res["results"][:3]:
            tkey = item["title"].lower()
            if tkey not in seen_titles:
                seen_titles.add(tkey)
                merged.append(item)

        tracks.append(
            {
                "track_id": spec["track_id"],
                "title": spec["title"],
                "query": spec["oa_query"],
                "arxiv_query": spec["ax_query"],
                "openalex_total": oa_res["total_count"],
                "arxiv_total": ax_res["total_count"],
                "papers": merged[:6],
            }
        )
        trace.log(
            step,
            "tool:search_track",
            {
                "track_id": spec["track_id"],
                "openalex_total": oa_res["total_count"],
                "arxiv_total": ax_res["total_count"],
                "kept_papers": len(merged[:6]),
            },
        )
        step += 1

    return tracks, step


def _run_novelty_and_patents(
    trace: TraceLogger, step: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Execute 6 paired novelty queries and verify 6 real patents."""
    queries = [
        {
            "label": "宽基线查新：两级配送+无人机+强化学习",
            "openalex_query": "two-echelon drone delivery reinforcement learning",
            "arxiv_query": 'all:"two-echelon" AND all:"drone" AND all:"reinforcement learning"',
        },
        {
            "label": "架构查新：混合专家(MoE)+车辆路径规划",
            "openalex_query": "mixture of experts vehicle routing",
            "arxiv_query": 'all:"mixture of experts" AND all:"vehicle routing"',
        },
        {
            "label": "约束方法查新：原对偶拉格朗日+指针网络+路径规划",
            "openalex_query": "primal-dual lagrangian pointer network routing",
            "arxiv_query": '(all:"primal-dual" OR all:"lagrangian") AND all:"pointer" AND all:"routing"',
        },
        {
            "label": "场景耦合查新：骑手无人机接力+站点拥堵+混合专家",
            "openalex_query": "courier-drone relay station congestion mixture of experts",
            "arxiv_query": '(all:"courier-drone" OR all:"drone relay") AND all:"congestion" AND all:"mixture of experts"',
        },
        {
            "label": "奖励塑形查新：自适应势能奖励塑形+多级无人机配送",
            "openalex_query": "potential-based reward shaping multi-echelon drone delivery",
            "arxiv_query": 'all:"reward shaping" AND all:"multi-echelon" AND all:"drone"',
        },
        {
            "label": "完整主推发明特征：双条件约束MoE+原对偶软掩码+接力调度",
            "openalex_query": "dual-conditioned mixture of experts primal-dual soft mask courier-drone",
            "arxiv_query": 'all:"dual-conditioned" AND all:"mixture of experts" AND all:"soft mask" AND all:"drone"',
        },
    ]
    novelty_checks = check_novelty_queries(queries)
    trace.log(step, "tool:check_novelty_queries", {"num_queries": len(novelty_checks)})
    step += 1

    patent_ids = [
        "CN113283827A",
        "CN116415882A",
        "CN119168528B",
        "CN115268493B",
        "CN109032177B",
        "CN120178761A",
    ]
    patents = fetch_patent_metadata(patent_ids)
    trace.log(
        step,
        "tool:fetch_patent_metadata",
        {
            "requested": patent_ids,
            "verified_count": sum(1 for p in patents if p.get("verified")),
        },
    )
    step += 1
    return novelty_checks, patents, step


def run_pipeline_mode(output_filename: str) -> dict[str, Any]:
    """Run deterministic end-to-end research & novelty audit pipeline using live tools."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    trace_path = OUTPUTS_DIR / "agent_trace.jsonl"
    trace = TraceLogger(trace_path)
    step = 1

    system_prompt = AGENTS_MD_PATH.read_text(encoding="utf-8")
    trace.log(step, "context:load_agents_md", {"chars": len(system_prompt)})
    step += 1

    code_facts, step = _inspect_local_code(trace, step)
    seed_refs, step = _collect_seed_baselines(trace, step)
    tracks, step = _collect_five_tracks(trace, step)
    evidence = {"seed_and_key_refs": seed_refs, "tracks": tracks}
    _write_json(OUTPUTS_DIR / "evidence.json", evidence)

    novelty_checks, patents, step = _run_novelty_and_patents(trace, step)
    _write_json(OUTPUTS_DIR / "novelty_checks.json", novelty_checks)
    _write_json(OUTPUTS_DIR / "patents.json", patents)

    run_meta = {
        "mode": "pipeline",
        "timestamp": _now_iso(),
        "trace_relpath": "research_agent/outputs/agent_trace.jsonl",
    }

    # First pass builds draft; second pass injects exact CitationGuardrail verification summary.
    draft = build_survey_markdown(run_meta, code_facts, evidence, novelty_checks, patents)
    pre_audit = CitationGuardrail.audit(
        draft, evidence=evidence, novelty_checks=novelty_checks, patents=patents
    )
    if not pre_audit["passed"]:
        trace.log(step, "guardrail:failed", pre_audit)
        raise RuntimeError(f"CitationGuardrail failed on draft: {pre_audit['ungrounded']}")

    audit_summary = (
        f"**PASSED**（共核验 {pre_audit['total_checked']} 条引文："
        f"DOI {pre_audit['checked_dois']} 条、arXiv {pre_audit['checked_arxiv']} 条、"
        f"Patent {pre_audit['checked_patents']} 条，`ungrounded = []`）"
    )
    final_md = build_survey_markdown(
        run_meta, code_facts, evidence, novelty_checks, patents, audit_placeholder=audit_summary
    )
    final_audit = CitationGuardrail.audit(
        final_md, evidence=evidence, novelty_checks=novelty_checks, patents=patents
    )
    trace.log(step, "guardrail:audit", final_audit)
    step += 1

    if not final_audit["passed"]:
        raise RuntimeError(f"CitationGuardrail failed on final output: {final_audit['ungrounded']}")

    _write_json(OUTPUTS_DIR / "audit_report.json", final_audit)
    saved_path = save_markdown(output_filename, final_md)
    trace.log(step, "tool:save_markdown", {"path": saved_path, "chars": len(final_md)})
    return {
        "mode": "pipeline",
        "saved_path": saved_path,
        "trace_path": str(trace_path),
        "audit": final_audit,
    }


def _ingest_llm_tool_result(
    tool_name: str,
    result: Any,
    collected_evidence: list[dict[str, Any]],
    collected_novelty: list[dict[str, Any]],
    collected_patents: list[dict[str, Any]],
) -> None:
    """Capture tool outputs into allowlist buckets for the CitationGuardrail save gate."""
    if tool_name in ("search_openalex", "search_arxiv") and isinstance(result, dict):
        collected_evidence.extend(result.get("results") or [])
    elif tool_name == "check_novelty_queries" and isinstance(result, list):
        collected_novelty.extend(result)
    elif tool_name == "fetch_patent_metadata" and isinstance(result, list):
        collected_patents.extend(result)


def run_llm_react_mode(output_filename: str, max_steps: int = 24) -> dict[str, Any]:
    """Run OpenAI-compatible ReAct tool-calling loop with ContextManager and CitationGuardrail."""
    load_dotenv(AGENT_DIR / ".env")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Copy research_agent/.env.example to research_agent/.env "
            "or run `--mode pipeline` without an LLM key."
        )

    from openai import OpenAI

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    client = OpenAI(api_key=api_key, base_url=base_url)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    trace_path = OUTPUTS_DIR / "agent_trace.jsonl"
    trace = TraceLogger(trace_path)
    ctx = ContextManager()

    system_prompt = AGENTS_MD_PATH.read_text(encoding="utf-8")
    user_prompt = (
        f"请围绕种子论文 MoE-Pointer（DOI: 10.1145/3770855.3818924）与本地源码仓库，"
        f"完成 5 大主题脉络的真实检索（search_openalex / search_arxiv）、6 组布尔查新"
        f"（check_novelty_queries）、对比专利核验（fetch_patent_metadata）及本地关键源码读取"
        f"（read_local_file），严格遵循 AGENTS.md 的 6 节强制结构并设计可专利级创新点，"
        f"最后调用 save_markdown 将最终综述保存为 `{output_filename}`。"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    collected_evidence: list[dict[str, Any]] = []
    collected_novelty: list[dict[str, Any]] = []
    collected_patents: list[dict[str, Any]] = []
    saved_path: str | None = None
    final_audit: dict[str, Any] | None = None

    for step in range(1, max_steps + 1):
        messages = ctx.trim_messages(messages)
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message
        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_entry)
        trace.log(step, "llm:assistant_turn", {"has_tool_calls": bool(msg.tool_calls)})

        if not msg.tool_calls:
            break

        for tc in msg.tool_calls:
            tname = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                tool_out: Any = {"error": f"Invalid JSON arguments: {exc}"}
            else:
                if tname == "save_markdown":
                    draft_md = str(args.get("content") or "")
                    ev_wrapper = {"seed_and_key_refs": collected_evidence, "tracks": []}
                    audit_res = CitationGuardrail.audit(
                        draft_md,
                        evidence=ev_wrapper,
                        novelty_checks=collected_novelty,
                        patents=collected_patents,
                    )
                    trace.log(step, "guardrail:llm_save_gate", audit_res)
                    if not audit_res["passed"]:
                        tool_out = {
                            "saved": False,
                            "error": "CitationGuardrail rejected ungrounded citations. Fix or retrieve them before saving.",
                            "audit": audit_res,
                        }
                    else:
                        final_audit = audit_res
                        saved_path = save_markdown(str(args.get("filename") or output_filename), draft_md)
                        _write_json(OUTPUTS_DIR / "audit_report.json", audit_res)
                        tool_out = {"saved": True, "path": saved_path, "audit": audit_res}
                elif tname in TOOL_DISPATCH:
                    try:
                        tool_out = TOOL_DISPATCH[tname](**args)
                        _ingest_llm_tool_result(
                            tname, tool_out, collected_evidence, collected_novelty, collected_patents
                        )
                    except Exception as exc:  # noqa: BLE001
                        tool_out = {"error": str(exc)}
                else:
                    tool_out = {"error": f"Unknown tool: {tname}"}

            trace.log(step, f"tool:{tname}", {"args_keys": list(args.keys()) if isinstance(args, dict) else []})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": ctx.compact_tool_output(tool_out),
                }
            )

        if saved_path:
            break

    if not saved_path:
        raise RuntimeError(
            "LLM ReAct loop finished without passing CitationGuardrail and saving markdown."
        )
    return {
        "mode": "llm",
        "saved_path": saved_path,
        "trace_path": str(trace_path),
        "audit": final_audit,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the research agent."""
    parser = argparse.ArgumentParser(description="MoE-Pointer Research & Patent-Novelty Audit Agent")
    parser.add_argument(
        "--mode",
        choices=["pipeline", "llm"],
        default="pipeline",
        help="`pipeline` runs live deterministic tool retrieval + grounded builder; `llm` runs OpenAI ReAct loop.",
    )
    parser.add_argument(
        "--output",
        default="agent产生的相关进展综述.md",
        help="Output markdown filename (saved at repo root when basename only).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=24,
        help="Maximum ReAct iterations when running in `--mode llm`.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    if args.mode == "llm":
        result = run_llm_react_mode(args.output, max_steps=args.max_steps)
    else:
        result = run_pipeline_mode(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
