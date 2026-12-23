"""Real academic & patent retrieval tools for the Research & Novelty-Check Agent."""

from __future__ import annotations

import html
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import requests

def _find_repo_root(start: Path) -> Path:
    """Locate the MoE-Pointer repository root even when nested under `agent开发/`."""
    for candidate in [start, *start.parents]:
        if (candidate / "train_dmpdp.py").is_file() or (candidate / ".git").exists():
            return candidate
    return start.parent


AGENT_WORKSPACE = Path(__file__).resolve().parent.parent
REPO_ROOT = _find_repo_root(AGENT_WORKSPACE)
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"

_HEADERS = {
    "User-Agent": "MoE-Pointer-ResearchAgent/1.0 (mailto:research-agent@example.com)",
    "Accept": "application/json, application/xml, text/html;q=0.9, */*;q=0.8",
}

_LAST_ARXIV_CALL = 0.0


def _clean_text(text: str | None) -> str:
    """Decode HTML entities and collapse whitespace in extracted titles and abstracts."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _reconstruct_abstract(inv_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plain-text abstract from OpenAlex inverted index."""
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    max_idx = -1
    for positions in inv_index.values():
        if positions:
            max_idx = max(max_idx, max(positions))
    if max_idx < 0:
        return ""
    words = [""] * (max_idx + 1)
    for token, positions in inv_index.items():
        for pos in positions:
            if 0 <= pos <= max_idx:
                words[pos] = token
    return _clean_text(" ".join(w for w in words if w))


def _request_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 20,
    retries: int = 3,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    """Execute GET request with polite retry on transient 429/5xx/network errors."""
    last_err: Exception | None = None
    merged_headers = dict(_HEADERS)
    if headers:
        merged_headers.update(headers)
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, headers=merged_headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
                time.sleep(1.5 * attempt)
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Request failed after {retries} attempts for {url}: {last_err}")


def search_openalex(
    query: str,
    from_year: int = 2020,
    per_page: int = 10,
    sort: str = "relevance_score:desc",
) -> dict[str, Any]:
    """Query OpenAlex works API and return structured metadata + abstracts."""
    params: dict[str, Any] = {
        "search": query,
        "per-page": max(1, min(int(per_page), 25)),
        "sort": sort,
    }
    if from_year:
        params["filter"] = f"from_publication_date:{int(from_year)}-01-01"
    resp = _request_with_retry("https://api.openalex.org/works", params=params, timeout=25)
    payload = resp.json()
    meta = payload.get("meta") or {}
    total_count = int(meta.get("count", 0))

    results: list[dict[str, Any]] = []
    for work in payload.get("results") or []:
        title = _clean_text(work.get("title") or work.get("display_name"))
        if not title:
            continue
        authorships = work.get("authorships") or []
        authors = [
            _clean_text((a.get("author") or {}).get("display_name"))
            for a in authorships[:6]
            if (a.get("author") or {}).get("display_name")
        ]
        primary_loc = work.get("primary_location") or {}
        source_obj = primary_loc.get("source") or {}
        venue = _clean_text(source_obj.get("display_name")) or "Unknown Venue"
        raw_doi = (work.get("doi") or "").strip()
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw_doi, flags=re.IGNORECASE).strip()
        url = (
            f"https://doi.org/{doi}"
            if doi
            else (primary_loc.get("landing_page_url") or work.get("id") or "")
        )
        abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
        results.append(
            {
                "source_db": "OpenAlex",
                "id": work.get("id") or "",
                "title": title,
                "authors": authors,
                "year": work.get("publication_year"),
                "venue": venue,
                "doi": doi,
                "arxiv_id": "",
                "url": url,
                "cited_by_count": int(work.get("cited_by_count") or 0),
                "abstract": abstract[:1500],
            }
        )

    return {
        "query": query,
        "from_year": from_year,
        "total_count": total_count,
        "returned_count": len(results),
        "results": results,
    }


def search_arxiv(query: str, max_results: int = 10) -> dict[str, Any]:
    """Query arXiv Atom API with rate limiting and return structured preprints."""
    global _LAST_ARXIV_CALL  # noqa: PLW0603
    elapsed = time.time() - _LAST_ARXIV_CALL
    if elapsed < 1.2:
        time.sleep(1.2 - elapsed)

    params = {
        "search_query": query,
        "start": 0,
        "max_results": max(1, min(int(max_results), 25)),
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    resp = _request_with_retry("https://export.arxiv.org/api/query", params=params, timeout=25)
    _LAST_ARXIV_CALL = time.time()

    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    root = ET.fromstring(resp.text)
    total_el = root.find("opensearch:totalResults", ns)
    total_count = int(total_el.text.strip()) if (total_el is not None and total_el.text) else 0

    results: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns))
        if not title or title.lower() == "error":
            continue
        raw_id = _clean_text(entry.findtext("atom:id", default="", namespaces=ns))
        arxiv_id = ""
        m = re.search(r"arxiv\.org/abs/([^\s/]+)", raw_id)
        if m:
            arxiv_id = re.sub(r"v\d+$", "", m.group(1))
        published = _clean_text(entry.findtext("atom:published", default="", namespaces=ns))
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        authors = [
            _clean_text(a.findtext("atom:name", default="", namespaces=ns))
            for a in entry.findall("atom:author", ns)[:6]
        ]
        authors = [a for a in authors if a]
        cats = [
            c.attrib.get("term", "")
            for c in entry.findall("atom:category", ns)
            if c.attrib.get("term")
        ]
        abstract = _clean_text(entry.findtext("atom:summary", default="", namespaces=ns))
        doi_el = entry.find("arxiv:doi", ns)
        doi = _clean_text(doi_el.text) if doi_el is not None else ""
        url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw_id
        results.append(
            {
                "source_db": "arXiv",
                "id": raw_id,
                "title": title,
                "authors": authors,
                "year": year,
                "venue": f"arXiv ({', '.join(cats[:2])})" if cats else "arXiv",
                "doi": doi,
                "arxiv_id": arxiv_id,
                "url": url,
                "cited_by_count": None,
                "abstract": abstract[:1500],
            }
        )

    return {
        "query": query,
        "total_count": total_count,
        "returned_count": len(results),
        "results": results,
    }


def check_novelty_queries(queries: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Run paired OpenAlex + arXiv novelty queries and capture hit counts + top hits."""
    records: list[dict[str, Any]] = []
    for item in queries:
        label = item.get("label", "Unnamed Check")
        oa_q = item.get("openalex_query", "")
        ax_q = item.get("arxiv_query", "")
        rec: dict[str, Any] = {
            "label": label,
            "openalex_query": oa_q,
            "arxiv_query": ax_q,
            "openalex_total": 0,
            "openalex_top_hits": [],
            "arxiv_total": 0,
            "arxiv_top_hits": [],
            "errors": [],
        }
        if oa_q:
            try:
                oa_res = search_openalex(oa_q, from_year=2018, per_page=3)
                rec["openalex_total"] = oa_res["total_count"]
                rec["openalex_top_hits"] = [
                    {
                        "title": r["title"],
                        "year": r["year"],
                        "venue": r["venue"],
                        "doi": r["doi"],
                        "url": r["url"],
                    }
                    for r in oa_res["results"][:3]
                ]
            except Exception as exc:  # noqa: BLE001
                rec["errors"].append(f"OpenAlex error: {exc}")
        if ax_q:
            try:
                ax_res = search_arxiv(ax_q, max_results=3)
                rec["arxiv_total"] = ax_res["total_count"]
                rec["arxiv_top_hits"] = [
                    {
                        "title": r["title"],
                        "year": r["year"],
                        "arxiv_id": r["arxiv_id"],
                        "url": r["url"],
                    }
                    for r in ax_res["results"][:3]
                ]
            except Exception as exc:  # noqa: BLE001
                rec["errors"].append(f"arXiv error: {exc}")
        records.append(rec)
    return records


def _extract_meta(html: str, name: str) -> list[str]:
    """Extract meta tag content attributes by name (case-insensitive)."""
    pattern = (
        rf'<meta[^>]+name=["\']{re.escape(name)}["\'][^>]+content=["\']([^"\']*)["\']'
        rf'|<meta[^>]+content=["\']([^"\']*)["\'][^>]+name=["\']{re.escape(name)}["\']'
    )
    vals: list[str] = []
    for m in re.finditer(pattern, html, flags=re.IGNORECASE):
        val = _clean_text(m.group(1) or m.group(2))
        if val:
            vals.append(val)
    return vals


def _decode_utf8_response(resp: requests.Response) -> str:
    """Decode HTTP response bytes strictly as UTF-8 first to avoid ISO-8859-1 mojibake."""
    return resp.content.decode("utf-8", errors="replace")


def fetch_patent_metadata(patent_ids: list[str]) -> list[dict[str, Any]]:
    """Fetch and verify patent metadata from Google Patents public HTML pages."""
    records: list[dict[str, Any]] = []
    for raw_pid in patent_ids:
        pid = re.sub(r"[^A-Za-z0-9]", "", raw_pid).upper()
        if not pid:
            continue
        verified_rec: dict[str, Any] = {
            "patent_id": pid,
            "verified": False,
            "title": "",
            "applicants_or_inventors": [],
            "date": "",
            "abstract": "",
            "url": f"https://patents.google.com/patent/{pid}/zh",
            "error": "",
        }
        for lang in ("zh", "en"):
            url = f"https://patents.google.com/patent/{pid}/{lang}"
            try:
                resp = _request_with_retry(
                    url,
                    timeout=15,
                    retries=2,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                )
                html_text = _decode_utf8_response(resp)
                titles = _extract_meta(html_text, "DC.title")
                title = titles[0] if titles else ""
                if not title:
                    tm = re.search(r"<title>(.*?)</title>", html_text, flags=re.IGNORECASE | re.DOTALL)
                    if tm:
                        title = _clean_text(re.sub(r"\s*-\s*Google Patents.*$", "", tm.group(1)))
                if title and not title.lower().startswith("patent "):
                    contributors = _extract_meta(html_text, "DC.contributor")
                    dates = _extract_meta(html_text, "DC.date")
                    descs = _extract_meta(html_text, "description")
                    verified_rec.update(
                        {
                            "verified": True,
                            "title": title,
                            "applicants_or_inventors": contributors[:6],
                            "date": dates[0] if dates else "",
                            "abstract": (descs[0][:600] if descs else ""),
                            "url": url,
                            "error": "",
                        }
                    )
                    break
            except Exception as exc:  # noqa: BLE001
                verified_rec["error"] = str(exc)
        records.append(verified_rec)
    return records


def build_google_patents_search_url(query: str) -> str:
    """Return a clean Google Patents search URL for human verification."""
    return f"https://patents.google.com/?q={quote_plus(query)}"


def read_local_file(path: str, max_chars: int = 8000) -> str:
    """Safely read a UTF-8 text file inside the repository root."""
    candidate = (REPO_ROOT / path).resolve()
    if REPO_ROOT not in candidate.parents and candidate != REPO_ROOT:
        raise ValueError(f"Access denied outside repo root: {path}")
    if not candidate.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    text = candidate.read_text(encoding="utf-8", errors="replace")
    return text[:max_chars]


def save_markdown(filename: str, content: str) -> str:
    """Write UTF-8 markdown safely into outputs directory or agent workspace root."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    clean_name = filename.strip().lstrip("/\\")
    if ".." in Path(clean_name).parts:
        raise ValueError("Path traversal is not allowed in save_markdown.")
    target = (
        (AGENT_WORKSPACE / clean_name).resolve()
        if clean_name.endswith(".md") and "/" not in clean_name and "\\" not in clean_name
        else (OUTPUTS_DIR / clean_name).resolve()
    )
    if REPO_ROOT not in target.parents and target != REPO_ROOT:
        raise ValueError("Target path must stay within repository.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return str(target)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_openalex",
            "description": "Search scholarly papers on OpenAlex and return titles, authors, years, venues, DOIs, citation counts, and abstracts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query keywords"},
                    "from_year": {"type": "integer", "default": 2020},
                    "per_page": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_arxiv",
            "description": "Search preprints on arXiv Atom API and return arXiv IDs, titles, authors, years, categories, and abstracts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "arXiv query syntax (e.g., all:\"drone\" AND all:\"routing\")"},
                    "max_results": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_novelty_queries",
            "description": "Execute paired OpenAlex + arXiv Boolean novelty queries and return exact hit counts and top matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "openalex_query": {"type": "string"},
                                "arxiv_query": {"type": "string"},
                            },
                            "required": ["label", "openalex_query", "arxiv_query"],
                        },
                    }
                },
                "required": ["queries"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_patent_metadata",
            "description": "Fetch and verify real patent titles, applicants/inventors, dates, and abstracts from Google Patents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patent_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Patent publication numbers such as CN113283827A",
                    }
                },
                "required": ["patent_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_local_file",
            "description": "Read a local repository text/code file (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 8000},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_markdown",
            "description": "Save generated markdown survey report safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["filename", "content"],
            },
        },
    },
]

TOOL_DISPATCH = {
    "search_openalex": search_openalex,
    "search_arxiv": search_arxiv,
    "check_novelty_queries": check_novelty_queries,
    "fetch_patent_metadata": fetch_patent_metadata,
    "read_local_file": read_local_file,
    "save_markdown": save_markdown,
}
