"""Harness Engineering primitives: TraceLogger, ContextManager, and CitationGuardrail."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SEED_DOIS = {"10.1145/3770855.3818924"}


class TraceLogger:
    """Append-only JSONL logger recording every agent planning, tool, and audit step."""

    def __init__(self, trace_path: Path) -> None:
        self.trace_path = trace_path
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_path.write_text("", encoding="utf-8")

    def log(self, step: int, event: str, detail: dict[str, Any] | str) -> None:
        """Write one structured JSONL trace record."""
        record = {
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "step": step,
            "event": event,
            "detail": detail,
        }
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class ContextManager:
    """Token/character-budget manager for ReAct message histories."""

    def __init__(self, max_chars: int = 48000, max_tool_msg_chars: int = 6000) -> None:
        self.max_chars = max_chars
        self.max_tool_msg_chars = max_tool_msg_chars

    def compact_tool_output(self, payload: Any) -> str:
        """Serialize tool output and cap oversized payloads while keeping key fields."""
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        if len(text) <= self.max_tool_msg_chars:
            return text
        return (
            text[: self.max_tool_msg_chars - 120]
            + f"\n... [ContextManager truncated {len(text) - self.max_tool_msg_chars + 120} chars]"
        )

    def trim_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep system + initial user message intact and compact oldest middle tool outputs."""
        total = sum(len(str(m.get("content") or "")) for m in messages)
        if total <= self.max_chars or len(messages) <= 4:
            return messages

        trimmed = [dict(m) for m in messages]
        for idx in range(2, len(trimmed) - 2):
            if total <= self.max_chars:
                break
            msg = trimmed[idx]
            content = str(msg.get("content") or "")
            if msg.get("role") == "tool" and len(content) > 600:
                new_content = content[:500] + "\n... [Compacted by ContextManager]"
                total -= len(content) - len(new_content)
                msg["content"] = new_content
        return trimmed


class CitationGuardrail:
    """Verify that every DOI, arXiv ID, and patent ID in markdown is grounded in tool outputs."""

    _DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\)\]>\"'`*|，。；、）】》]+")
    _ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", re.IGNORECASE)
    _PATENT_RE = re.compile(r"patents\.google\.com/patent/([A-Z0-9]+)", re.IGNORECASE)

    @staticmethod
    def _clean_doi(raw: str) -> str:
        return raw.rstrip(".,;:!?\"'|`*)）】》]}>，。；、").lower()

    @classmethod
    def build_allowlist(
        cls,
        evidence: dict[str, Any] | None = None,
        novelty_checks: list[dict[str, Any]] | None = None,
        patents: list[dict[str, Any]] | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        """Collect all verified DOIs, arXiv IDs, and verified patent IDs."""
        allowed_dois: set[str] = {cls._clean_doi(d) for d in SEED_DOIS}
        allowed_arxiv: set[str] = set()
        allowed_patents: set[str] = set()

        def _ingest_item(item: dict[str, Any]) -> None:
            doi = (item.get("doi") or "").strip()
            if doi:
                allowed_dois.add(cls._clean_doi(doi))
            ax = (item.get("arxiv_id") or "").strip()
            if ax:
                allowed_arxiv.add(re.sub(r"v\d+$", "", ax))
            url = (item.get("url") or "").strip()
            for m in cls._ARXIV_RE.finditer(url):
                allowed_arxiv.add(m.group(1))
            for m in cls._DOI_RE.finditer(url):
                allowed_dois.add(cls._clean_doi(m.group(0)))

        if evidence:
            for item in evidence.get("seed_and_key_refs") or []:
                _ingest_item(item)
            for track in evidence.get("tracks") or []:
                for item in track.get("papers") or []:
                    _ingest_item(item)

        if novelty_checks:
            for rec in novelty_checks:
                for hit in rec.get("openalex_top_hits") or []:
                    _ingest_item(hit)
                for hit in rec.get("arxiv_top_hits") or []:
                    _ingest_item(hit)

        if patents:
            for pat in patents:
                if pat.get("verified") and pat.get("patent_id"):
                    allowed_patents.add(pat["patent_id"].upper())

        return allowed_dois, allowed_arxiv, allowed_patents

    @classmethod
    def audit(
        cls,
        markdown_text: str,
        evidence: dict[str, Any] | None = None,
        novelty_checks: list[dict[str, Any]] | None = None,
        patents: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Audit markdown citations against grounded allowlists."""
        allowed_dois, allowed_arxiv, allowed_patents = cls.build_allowlist(
            evidence=evidence,
            novelty_checks=novelty_checks,
            patents=patents,
        )

        found_dois = {cls._clean_doi(m.group(0)) for m in cls._DOI_RE.finditer(markdown_text)}
        found_arxiv = {m.group(1) for m in cls._ARXIV_RE.finditer(markdown_text)}
        found_patents = {m.group(1).upper() for m in cls._PATENT_RE.finditer(markdown_text)}

        ungrounded: list[str] = []
        for d in sorted(found_dois):
            if d not in allowed_dois:
                ungrounded.append(f"DOI:{d}")
        for a in sorted(found_arxiv):
            if a not in allowed_arxiv:
                ungrounded.append(f"arXiv:{a}")
        for p in sorted(found_patents):
            if p not in allowed_patents:
                ungrounded.append(f"Patent:{p}")

        total_checked = len(found_dois) + len(found_arxiv) + len(found_patents)
        return {
            "passed": len(ungrounded) == 0,
            "total_checked": total_checked,
            "checked_dois": len(found_dois),
            "checked_arxiv": len(found_arxiv),
            "checked_patents": len(found_patents),
            "ungrounded": ungrounded,
        }
