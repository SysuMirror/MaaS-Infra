"""Standard MCP (Model Context Protocol) Streamable HTTP Server for SysuMirror Search Mid-Platform.

Spec: MCP Streamable HTTP (JSON-RPC 2.0, protocolVersion 2025-03-26 / 2024-11-05 compatible).
Endpoint: POST https://ai.ssemarket.cn/api/search/mcp
Every call is rate-limited and archived into SQLite `mcp_audit_log` (full audit trail / 留痕).
"""
from __future__ import annotations

import json
import secrets
import threading
import time
import urllib.parse
from typing import Any

from .academic import ACADEMIC_DOMAIN_PROVIDERS, enrich_paper_metadata
from .engine import get_search_engine

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_INFO = {
    "name": "sysumirror-search",
    "version": "1.0.0",
}

# Active MCP session registry: session_id -> {"client": str, "ts": float}
_SESS_LOCK = threading.Lock()
_SESSIONS: dict[str, dict[str, Any]] = {}

# Per-IP sliding window rate limiter for MCP endpoint (60 calls/min)
_MCP_RL_LOCK = threading.Lock()
_MCP_RL: dict[str, list[float]] = {}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "web_search",
        "description": (
            "Search the public web via SysuMirror Hybrid Search Mid-Platform. "
            "Supports natural-language Chinese/English queries, operators (site:, \"phrase\", -exclude, after:YYYY), "
            "and multi-page pagination. Returns verified public web results with titles, snippets, URLs, and 302 tracked redirect links."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (Chinese or English, supports site:, quotes, -exclude)."},
                "count": {"type": "integer", "minimum": 1, "maximum": 12, "default": 8, "description": "Number of results per page (1-12)."},
                "page": {"type": "integer", "minimum": 1, "maximum": 5, "default": 1, "description": "Result page number (1-5)."},
                "scope": {
                    "type": "string",
                    "enum": ["auto", "general", "code", "academic"],
                    "default": "auto",
                    "description": "Optional retrieval scope hint.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "web_fetch",
        "description": (
            "Fetch and extract clean, script-stripped plain text from a public http/https webpage "
            "(SSRF-protected, zero-JS execution, cached in the search store)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// webpage URL to read."},
                "max_chars": {"type": "integer", "minimum": 500, "maximum": 12000, "default": 6000, "description": "Max characters to return."},
            },
            "required": ["url"],
        },
    },
    {
        "name": "academic_search",
        "description": (
            "Search scholarly papers, open-source AI models, benchmark datasets, protein structures, chemical compounds, "
            "research artifacts, and scholar profiles across 20 official academic repositories "
            "(arXiv, OpenReview, HF-Mirror Papers/Models/Datasets, ModelScope, Crossref, OpenAlex, PubMed, Zenodo, DataCite, "
            "DOAJ, INSPIRE-HEP, HAL, OSF, RCSB PDB, PubChem, ORCID, Papers.cool). Returns structured metadata including DOI, "
            "arXiv ID, venue, year, citations, PDF/code links, and ready-to-paste BibTeX."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Scholarly search query, paper title, model/dataset name, DOI, or arXiv ID."},
                "domain": {
                    "type": "string",
                    "enum": ["all", "ai_cs", "models_data", "bio_med", "physics_chem", "open_repo", "scholars"],
                    "default": "all",
                    "description": "Research discipline/domain filter.",
                },
                "count": {"type": "integer", "minimum": 1, "maximum": 12, "default": 8, "description": "Number of results (1-12)."},
                "page": {"type": "integer", "minimum": 1, "maximum": 5, "default": 1, "description": "Page number (1-5)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "paper_enrich",
        "description": (
            "Enrich a paper by DOI, arXiv ID, or paper URL: resolves legal free Open Access PDF (Unpaywall), "
            "open citation counts & citing DOIs (OpenCitations), bibliographic venue/authors (Crossref), "
            "ar5iv clean HTML URL, and ready-to-paste BibTeX."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "doi": {"type": "string", "description": "Paper DOI (e.g. 10.1038/s41586-021-03819-2)."},
                "arxiv_id": {"type": "string", "description": "arXiv ID (e.g. 2309.06180)."},
                "url": {"type": "string", "description": "Paper URL containing a DOI or arXiv ID."},
            },
        },
    },
    {
        "name": "search_suggest",
        "description": "Get real-time search query autocomplete suggestions for a partial query prefix.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Partial query prefix."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 6},
            },
            "required": ["query"],
        },
    },
]


def _check_mcp_rl(ip: str, limit: int = 60) -> bool:
    now = time.monotonic()
    cutoff = now - 60.0
    with _MCP_RL_LOCK:
        hist = [t for t in _MCP_RL.get(ip, []) if t > cutoff]
        if len(hist) >= limit:
            _MCP_RL[ip] = hist
            return False
        hist.append(now)
        _MCP_RL[ip] = hist
        if len(_MCP_RL) > 512:
            for k in list(_MCP_RL.keys()):
                if not _MCP_RL[k] or _MCP_RL[k][-1] < cutoff:
                    _MCP_RL.pop(k, None)
        return True


def _register_session(client_name: str) -> str:
    sid = "mcp_" + secrets.token_hex(12)
    now = time.time()
    with _SESS_LOCK:
        if len(_SESSIONS) > 1000:
            cutoff = now - 3600.0
            for k in [k for k, v in _SESSIONS.items() if v.get("ts", 0) < cutoff]:
                _SESSIONS.pop(k, None)
        _SESSIONS[sid] = {"client": client_name[:120], "ts": now}
    return sid


def _lookup_session_client(session_id: str) -> str:
    if not session_id:
        return ""
    with _SESS_LOCK:
        row = _SESSIONS.get(session_id)
        if row:
            row["ts"] = time.time()
            return str(row.get("client") or "")
    return ""


def _rpc_ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _scope_to_providers(scope: str, domain: str = "all") -> list[str] | None:
    s = (scope or "auto").strip().lower()
    if s == "academic":
        d = (domain or "all").strip().lower()
        return list(ACADEMIC_DOMAIN_PROVIDERS.get(d) or ACADEMIC_DOMAIN_PROVIDERS["all"])
    if s == "code":
        return ["so360", "juejin", "github_repo", "github_issue", "bing_rss"]
    if s == "general":
        return ["so360", "baike", "bing_rss"]
    return None


def _format_search_markdown(query: str, results: list[dict[str, Any]], base_origin: str) -> str:
    if not results:
        return f"No public web results found for: {query}"
    lines = [f"Search results for `{query}` ({len(results)} hits):\n"]
    for idx, r in enumerate(results, start=1):
        title = r.get("title") or r.get("url")
        url = r.get("url") or ""
        host = r.get("host") or r.get("source") or ""
        snip = r.get("snippet") or ""
        go = f"{base_origin}{r['go_path']}" if r.get("go_path") else url
        lines.append(f"{idx}. [{title}]({url}) ({host})")
        if snip:
            lines.append(f"   {snip}")
        if go != url:
            lines.append(f"   Tracked link: {go}")
    return "\n".join(lines)


def handle_mcp_jsonrpc(
    payload: Any,
    *,
    caller_ip: str = "",
    user_agent: str = "",
    session_id: str = "",
    client_hint: str = "",
    base_origin: str = "https://ai.ssemarket.cn",
) -> tuple[int, dict[str, Any] | None, dict[str, str]]:
    """Process one MCP Streamable HTTP JSON-RPC 2.0 request and archive full audit trail."""
    extra_headers: dict[str, str] = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Accept, Mcp-Session-Id, X-MCP-Client, Authorization",
        "Access-Control-Expose-Headers": "Mcp-Session-Id",
    }

    eng = get_search_engine()
    if not _check_mcp_rl(caller_ip or "unknown", limit=60):
        eng.store.log_audit(
            channel="mcp",
            method="rate_limit",
            session_id=session_id,
            client_name=client_hint or _lookup_session_client(session_id),
            user_agent=user_agent,
            caller_ip=caller_ip,
            status="rate_limited",
            error_msg="MCP rate limit exceeded (60/min)",
        )
        return 429, _rpc_err(None, -32029, "Rate limit exceeded (60 requests/min)"), extra_headers

    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
        return 400, _rpc_err(payload.get("id") if isinstance(payload, dict) else None, -32600, "Invalid JSON-RPC 2.0 request"), extra_headers

    req_id = payload.get("id")
    method = str(payload.get("method") or "").strip()
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    t0 = time.monotonic()

    # Resolve client identity (session -> clientInfo -> X-MCP-Client -> User-Agent)
    sess_client = _lookup_session_client(session_id)
    client_name = client_hint or sess_client or (user_agent.split(" ")[0] if user_agent else "anonymous")

    # 1. MCP Initialize handshake
    if method == "initialize":
        ci = params.get("clientInfo") if isinstance(params.get("clientInfo"), dict) else {}
        c_label = str(ci.get("name") or client_hint or "mcp-client").strip()
        if ci.get("version"):
            c_label = f"{c_label}/{ci['version']}"
        new_sid = _register_session(c_label)
        extra_headers["Mcp-Session-Id"] = new_sid
        req_ver = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION)
        proto = req_ver if req_ver in ("2025-03-26", "2024-11-05") else MCP_PROTOCOL_VERSION
        eng.store.log_audit(
            channel="mcp",
            method="initialize",
            session_id=new_sid,
            client_name=c_label,
            user_agent=user_agent,
            caller_ip=caller_ip,
            args_obj={"protocolVersion": req_ver, "clientInfo": ci},
            status="ok",
            latency_ms=int((time.monotonic() - t0) * 1000),
        )
        return 200, _rpc_ok(req_id, {
            "protocolVersion": proto,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": MCP_SERVER_INFO,
            "instructions": (
                "SysuMirror Hybrid Search Mid-Platform MCP Server. "
                "Use `web_search` to search the public web, `web_fetch` to read clean webpage text, "
                "and `search_suggest` for autocomplete suggestions. All MCP calls are audited."
            ),
        }), extra_headers

    # 2. Notifications (no id -> 202 Accepted, no response body)
    if method.startswith("notifications/"):
        return 202, None, extra_headers

    # 3. Ping
    if method == "ping":
        return 200, _rpc_ok(req_id, {}), extra_headers

    # 4. List Tools
    if method == "tools/list":
        eng.store.log_audit(
            channel="mcp",
            method="tools/list",
            session_id=session_id,
            client_name=client_name,
            user_agent=user_agent,
            caller_ip=caller_ip,
            result_count=len(MCP_TOOLS),
            status="ok",
            latency_ms=int((time.monotonic() - t0) * 1000),
        )
        return 200, _rpc_ok(req_id, {"tools": MCP_TOOLS}), extra_headers

    # 5. Call Tool
    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        query_label = str(args.get("query") or args.get("url") or "")[:240]

        try:
            if tool_name == "web_search":
                q = str(args.get("query") or "").strip()
                cnt = min(12, max(1, int(args.get("count") or 8)))
                pg = min(5, max(1, int(args.get("page") or 1)))
                provs = _scope_to_providers(str(args.get("scope") or "auto"))
                data = eng.search(q, count=cnt, page=pg, mode="hybrid", providers=provs)
                raw_res = data.get("results") or []
                q_enc = urllib.parse.urlencode({"q": q[:120]})
                clean_items = []
                for it in raw_res:
                    did = it.get("doc_id") or ""
                    go_path = f"/api/search/go/{did}?{q_enc}" if did else ""
                    clean_items.append({
                        "title": it.get("title") or it.get("url"),
                        "url": it.get("url") or "",
                        "host": it.get("source") or "",
                        "snippet": it.get("snippet") or "",
                        "published": it.get("published") or "",
                        "go_path": go_path,
                        "go_url": (f"{base_origin}{go_path}" if go_path else it.get("url") or ""),
                    })
                summary_urls = " | ".join(f"{r['title'][:36]} ({r['host']})" for r in clean_items[:4])
                eng.store.log_audit(
                    channel="mcp",
                    method="tools/call",
                    tool_name="web_search",
                    session_id=session_id,
                    client_name=client_name,
                    user_agent=user_agent,
                    caller_ip=caller_ip,
                    query_text=q,
                    args_obj=args,
                    result_count=len(clean_items),
                    result_summary=summary_urls,
                    status="ok",
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
                md_text = _format_search_markdown(q, clean_items, base_origin)
                return 200, _rpc_ok(req_id, {
                    "content": [{"type": "text", "text": md_text}],
                    "structuredContent": {
                        "query": q,
                        "page": pg,
                        "has_more": bool(data.get("has_more")),
                        "count": len(clean_items),
                        "results": clean_items,
                    },
                    "isError": False,
                }), extra_headers

            if tool_name == "web_fetch":
                u = str(args.get("url") or "").strip()
                max_c = min(12000, max(500, int(args.get("max_chars") or 6000)))
                fetched = eng.fetch_url(u, max_chars=max_c)
                eng.store.log_audit(
                    channel="mcp",
                    method="tools/call",
                    tool_name="web_fetch",
                    session_id=session_id,
                    client_name=client_name,
                    user_agent=user_agent,
                    caller_ip=caller_ip,
                    query_text=u,
                    args_obj=args,
                    result_count=1,
                    result_summary=f"{fetched.get('title', '')[:80]} ({fetched.get('chars', 0)} chars)",
                    status="ok",
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
                txt = f"# {fetched.get('title') or u}\nURL: {fetched.get('final_url') or u}\n\n{fetched.get('text') or ''}"
                return 200, _rpc_ok(req_id, {
                    "content": [{"type": "text", "text": txt}],
                    "structuredContent": {
                        "url": fetched.get("final_url") or u,
                        "title": fetched.get("title") or "",
                        "chars": fetched.get("chars") or 0,
                        "truncated": bool(fetched.get("truncated")),
                        "text": fetched.get("text") or "",
                    },
                    "isError": False,
                }), extra_headers

            if tool_name == "academic_search":
                q = str(args.get("query") or "").strip()
                dom = str(args.get("domain") or "all").strip().lower()
                cnt = min(12, max(1, int(args.get("count") or 8)))
                pg = min(5, max(1, int(args.get("page") or 1)))
                provs = list(ACADEMIC_DOMAIN_PROVIDERS.get(dom) or ACADEMIC_DOMAIN_PROVIDERS["all"])
                data = eng.search(q, count=cnt, page=pg, mode="hybrid", providers=provs)
                raw_res = data.get("results") or []
                q_enc = urllib.parse.urlencode({"q": q[:120]})
                clean_items = []
                for it in raw_res:
                    did = it.get("doc_id") or ""
                    go_path = f"/api/search/go/{did}?{q_enc}" if did else ""
                    row = {
                        "title": it.get("title") or it.get("url"),
                        "url": it.get("url") or "",
                        "host": it.get("source") or "",
                        "snippet": it.get("snippet") or "",
                        "published": it.get("published") or "",
                        "go_path": go_path,
                        "go_url": (f"{base_origin}{go_path}" if go_path else it.get("url") or ""),
                    }
                    if isinstance(it.get("academic"), dict):
                        row["academic"] = it["academic"]
                    clean_items.append(row)
                summary_urls = " | ".join(f"{r['title'][:36]} ({r['host']})" for r in clean_items[:4])
                eng.store.log_audit(
                    channel="mcp",
                    method="tools/call",
                    tool_name="academic_search",
                    session_id=session_id,
                    client_name=client_name,
                    user_agent=user_agent,
                    caller_ip=caller_ip,
                    query_text=q,
                    args_obj=args,
                    result_count=len(clean_items),
                    result_summary=summary_urls,
                    status="ok",
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
                md_text = _format_search_markdown(q, clean_items, base_origin)
                return 200, _rpc_ok(req_id, {
                    "content": [{"type": "text", "text": md_text}],
                    "structuredContent": {
                        "query": q,
                        "domain": dom,
                        "page": pg,
                        "has_more": bool(data.get("has_more")),
                        "count": len(clean_items),
                        "results": clean_items,
                    },
                    "isError": False,
                }), extra_headers

            if tool_name == "paper_enrich":
                doi = str(args.get("doi") or "").strip()
                aid = str(args.get("arxiv_id") or "").strip()
                u = str(args.get("url") or "").strip()
                enriched = enrich_paper_metadata(doi=doi, arxiv_id=aid, url=u)
                eng.store.log_audit(
                    channel="mcp",
                    method="tools/call",
                    tool_name="paper_enrich",
                    session_id=session_id,
                    client_name=client_name,
                    user_agent=user_agent,
                    caller_ip=caller_ip,
                    query_text=doi or aid or u,
                    args_obj=args,
                    result_count=1,
                    result_summary=str(enriched.get("oa_pdf_url") or enriched.get("title") or "")[:100],
                    status="ok",
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
                lines = [f"# {enriched.get('title') or enriched.get('doi') or enriched.get('arxiv_id')}"]
                if enriched.get("venue") or enriched.get("year"):
                    lines.append(f"Venue: {enriched.get('venue', '')} ({enriched.get('year', '')})")
                if enriched.get("oa_pdf_url"):
                    lines.append(f"Free OA PDF: {enriched['oa_pdf_url']}")
                if enriched.get("ar5iv_url"):
                    lines.append(f"ar5iv HTML: {enriched['ar5iv_url']}")
                if enriched.get("opencitations_count") is not None:
                    lines.append(f"OpenCitations count: {enriched['opencitations_count']}")
                if enriched.get("bibtex"):
                    lines.append(f"\n```bibtex\n{enriched['bibtex']}\n```")
                return 200, _rpc_ok(req_id, {
                    "content": [{"type": "text", "text": "\n".join(lines)}],
                    "structuredContent": enriched,
                    "isError": False,
                }), extra_headers

            if tool_name == "search_suggest":
                q = str(args.get("query") or "").strip()
                lim = min(10, max(1, int(args.get("limit") or 6)))
                sugs = eng.suggest(q, limit=lim)
                words = [s["text"] for s in sugs]
                eng.store.log_audit(
                    channel="mcp",
                    method="tools/call",
                    tool_name="search_suggest",
                    session_id=session_id,
                    client_name=client_name,
                    user_agent=user_agent,
                    caller_ip=caller_ip,
                    query_text=q,
                    args_obj=args,
                    result_count=len(words),
                    result_summary=", ".join(words[:5]),
                    status="ok",
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
                return 200, _rpc_ok(req_id, {
                    "content": [{"type": "text", "text": "\n".join(words) if words else "(no suggestions)"}],
                    "structuredContent": {"query": q, "suggestions": words},
                    "isError": False,
                }), extra_headers

            eng.store.log_audit(
                channel="mcp",
                method="tools/call",
                tool_name=tool_name,
                session_id=session_id,
                client_name=client_name,
                user_agent=user_agent,
                caller_ip=caller_ip,
                query_text=query_label,
                args_obj=args,
                status="error",
                error_msg=f"Unknown tool: {tool_name}",
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            return 200, _rpc_err(req_id, -32602, f"Unknown tool: {tool_name}"), extra_headers

        except ValueError as ve:
            eng.store.log_audit(
                channel="mcp",
                method="tools/call",
                tool_name=tool_name,
                session_id=session_id,
                client_name=client_name,
                user_agent=user_agent,
                caller_ip=caller_ip,
                query_text=query_label,
                args_obj=args,
                status="blocked",
                error_msg=str(ve)[:200],
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            return 200, _rpc_ok(req_id, {
                "content": [{"type": "text", "text": f"Error: {ve}"}],
                "isError": True,
            }), extra_headers
        except Exception as e:
            eng.store.log_audit(
                channel="mcp",
                method="tools/call",
                tool_name=tool_name,
                session_id=session_id,
                client_name=client_name,
                user_agent=user_agent,
                caller_ip=caller_ip,
                query_text=query_label,
                args_obj=args,
                status="error",
                error_msg=str(e)[:200],
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
            return 200, _rpc_ok(req_id, {
                "content": [{"type": "text", "text": f"Upstream error: {e}"}],
                "isError": True,
            }), extra_headers

    return 200, _rpc_err(req_id, -32601, f"Method not found: {method}"), extra_headers
