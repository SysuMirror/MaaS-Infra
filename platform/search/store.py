"""Persistent 3-tier SQLite FTS5 + BM25 Search Store + Full MCP/API Audit Trail (Public-Pool Isolated)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from .safety import UNSAFE_HOST_RE, canonicalize_url, contains_sensitive_secret, is_public_web_url

DEFAULT_DB_PATH = Path(os.environ.get("SYSUMIRROR_SEARCH_DB", "/home/cloud/logs/search_index.db"))
DOC_ID_RE = re.compile(r"^[a-f0-9]{14}$")


def make_doc_id(canonical_url: str) -> str:
    """Deterministic 14-hex DB-bound opaque ID for a canonical URL."""
    return hashlib.sha256(("sysumirror-go:" + str(canonical_url)).encode("utf-8")).hexdigest()[:14]


_TOKEN_CHUNK_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{1,}|[\u4e00-\u9fff]+")
_FTS_STOP = frozenset({
    "怎么", "如何", "什么", "怎么办", "为什么", "为啥", "推荐", "一下", "请问", "帮我",
    "地方", "可以", "免费", "在线", "解决", "方法", "问题", "显示", "出现", "不能",
})


def tokenize_for_fts(text: str) -> str:
    """Convert mixed Chinese/English text into space-delimited ASCII tokens + CJK bigrams for FTS5 BM25."""
    if not text:
        return ""
    tokens: list[str] = []
    for m in _TOKEN_CHUNK_RE.finditer(text):
        chunk = m.group(0)
        if chunk[0] >= "\u4e00":
            n = len(chunk)
            if n == 1:
                tokens.append(chunk)
            else:
                for i in range(n - 1):
                    tokens.append(chunk[i : i + 2])
                if n <= 4:
                    tokens.append(chunk)
        else:
            tokens.append(chunk.lower())
    return " ".join(tokens)


def build_fts_query(raw_query: str) -> str:
    """Build a safe, non-throwing FTS5 match expression excluding high-frequency filler stop-words."""
    toks = [t for t in tokenize_for_fts(raw_query).split() if (len(t) >= 2 or t >= "\u4e00") and t not in _FTS_STOP]
    if not toks:
        toks = [t for t in tokenize_for_fts(raw_query).split() if len(t) >= 2 or t >= "\u4e00"]
    uniq: list[str] = []
    seen: set[str] = set()
    for t in toks:
        safe_t = re.sub(r'["*():^]', "", t)
        if not safe_t or safe_t in seen:
            continue
        seen.add(safe_t)
        uniq.append(f'"{safe_t}"')
        if len(uniq) >= 12:
            break
    if not uniq:
        return ""
    return " OR ".join(uniq)


class SearchStore:
    """Thread-safe SQLite FTS5 + BM25 storage backing L1 query cache, L2 page store, L3 index, and full audit log."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA busy_timeout=5000;

                CREATE TABLE IF NOT EXISTS query_cache (
                    cache_key TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    intent TEXT NOT NULL DEFAULT 'general',
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_qcache_exp ON query_cache(expires_at);

                CREATE TABLE IF NOT EXISTS pages (
                    url TEXT PRIMARY KEY,
                    doc_id TEXT UNIQUE,
                    host TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    snippet TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'web_search',
                    fetched_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0,
                    clicks INTEGER NOT NULL DEFAULT 0,
                    last_click_at REAL NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_pages_source ON pages(source);
                CREATE INDEX IF NOT EXISTS idx_pages_updated ON pages(updated_at DESC);

                CREATE TABLE IF NOT EXISTS search_clicks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_norm TEXT NOT NULL DEFAULT '',
                    doc_id TEXT NOT NULL,
                    clicked_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sclicks_q ON search_clicks(query_norm, doc_id);

                CREATE TABLE IF NOT EXISTS search_queries (
                    query_norm TEXT PRIMARY KEY,
                    display_query TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 1,
                    last_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_squeries_cnt ON search_queries(count DESC, last_at DESC);

                CREATE TABLE IF NOT EXISTS mcp_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    channel TEXT NOT NULL DEFAULT 'mcp',
                    method TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL DEFAULT '',
                    session_id TEXT NOT NULL DEFAULT '',
                    client_name TEXT NOT NULL DEFAULT '',
                    user_agent TEXT NOT NULL DEFAULT '',
                    caller_ip TEXT NOT NULL DEFAULT '',
                    query_text TEXT NOT NULL DEFAULT '',
                    args_json TEXT NOT NULL DEFAULT '{}',
                    result_count INTEGER NOT NULL DEFAULT 0,
                    result_summary TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'ok',
                    error_msg TEXT NOT NULL DEFAULT '',
                    latency_ms INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_audit_ts ON mcp_audit_log(ts DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_ch ON mcp_audit_log(channel, ts DESC);

                CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                    url UNINDEXED,
                    host UNINDEXED,
                    title_tok,
                    body_tok,
                    source UNINDEXED,
                    tokenize='unicode61'
                );
                """
            )
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(pages)").fetchall()}
            if "doc_id" not in cols:
                self._conn.execute("ALTER TABLE pages ADD COLUMN doc_id TEXT")
            if "clicks" not in cols:
                self._conn.execute("ALTER TABLE pages ADD COLUMN clicks INTEGER NOT NULL DEFAULT 0")
            if "last_click_at" not in cols:
                self._conn.execute("ALTER TABLE pages ADD COLUMN last_click_at REAL NOT NULL DEFAULT 0")
            missing = self._conn.execute("SELECT url FROM pages WHERE doc_id IS NULL OR doc_id = ''").fetchall()
            for row in missing:
                self._conn.execute("UPDATE pages SET doc_id = ? WHERE url = ?", (make_doc_id(row["url"]), row["url"]))
            self._conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_pages_doc_id ON pages(doc_id)")

            # Strict public-pool hygiene migration: purge any legacy internal doc:// or local_docs entries
            self._conn.execute("DELETE FROM pages WHERE url NOT LIKE 'http%' OR source = 'local_docs'")
            self._conn.execute("DELETE FROM docs_fts WHERE url NOT LIKE 'http%' OR source = 'local_docs'")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ---------------- Full Audit Trail (MCP / Web / Agent 留痕) ----------------

    def log_audit(
        self,
        *,
        channel: str = "mcp",
        method: str = "",
        tool_name: str = "",
        session_id: str = "",
        client_name: str = "",
        user_agent: str = "",
        caller_ip: str = "",
        query_text: str = "",
        args_obj: Any = None,
        result_count: int = 0,
        result_summary: str = "",
        status: str = "ok",
        error_msg: str = "",
        latency_ms: int = 0,
    ) -> int:
        """Archive every MCP / Search API invocation into SQLite for auditability and abuse detection."""
        now = time.time()
        try:
            args_str = json.dumps(args_obj if args_obj is not None else {}, ensure_ascii=False)[:1200]
        except Exception:
            args_str = "{}"
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO mcp_audit_log(
                    ts, channel, method, tool_name, session_id, client_name,
                    user_agent, caller_ip, query_text, args_json,
                    result_count, result_summary, status, error_msg, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    str(channel or "mcp")[:24],
                    str(method or "")[:48],
                    str(tool_name or "")[:48],
                    str(session_id or "")[:64],
                    str(client_name or "")[:120],
                    str(user_agent or "")[:200],
                    str(caller_ip or "")[:64],
                    str(query_text or "")[:300],
                    args_str,
                    int(result_count or 0),
                    str(result_summary or "")[:800],
                    str(status or "ok")[:24],
                    str(error_msg or "")[:240],
                    int(latency_ms or 0),
                ),
            )
            # Keep last 20,000 audit entries bounded
            if cur.lastrowid and (cur.lastrowid % 200 == 0):
                self._conn.execute(
                    "DELETE FROM mcp_audit_log WHERE id < ?",
                    (max(0, int(cur.lastrowid) - 20000),),
                )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def query_audit(self, *, channel: str = "", q: str = "", limit: int = 60) -> dict[str, Any]:
        """Admin-only audit query returning summary KPIs + chronological call records."""
        lim = max(1, min(200, int(limit or 60)))
        now = time.time()
        day_ago = now - 86400.0
        ch = (channel or "").strip().lower()
        q_filter = (q or "").strip().lower()

        where = ["1=1"]
        params: list[Any] = []
        if ch and ch != "all":
            where.append("channel = ?")
            params.append(ch)
        if q_filter:
            like = f"%{q_filter}%"
            where.append("(lower(query_text) LIKE ? OR lower(client_name) LIKE ? OR lower(caller_ip) LIKE ? OR lower(tool_name) LIKE ?)")
            params.extend([like, like, like, like])
        where_sql = " AND ".join(where)

        with self._lock:
            total_calls = int(self._conn.execute("SELECT COUNT(*) FROM mcp_audit_log").fetchone()[0])
            mcp_calls = int(self._conn.execute("SELECT COUNT(*) FROM mcp_audit_log WHERE channel = 'mcp'").fetchone()[0])
            mcp_24h = int(
                self._conn.execute("SELECT COUNT(*) FROM mcp_audit_log WHERE channel = 'mcp' AND ts >= ?", (day_ago,)).fetchone()[0]
            )
            uniq_clients = int(
                self._conn.execute(
                    "SELECT COUNT(DISTINCT client_name) FROM mcp_audit_log WHERE channel = 'mcp' AND client_name != ''"
                ).fetchone()[0]
            )
            uniq_ips = int(
                self._conn.execute("SELECT COUNT(DISTINCT caller_ip) FROM mcp_audit_log WHERE caller_ip != ''").fetchone()[0]
            )
            top_clients = [
                {"client": r["client_name"] or "anonymous", "calls": int(r["cnt"])}
                for r in self._conn.execute(
                    "SELECT client_name, COUNT(*) AS cnt FROM mcp_audit_log WHERE channel = 'mcp' GROUP BY client_name ORDER BY cnt DESC LIMIT 8"
                ).fetchall()
            ]
            rows = self._conn.execute(
                f"""
                SELECT id, ts, channel, method, tool_name, session_id, client_name,
                       user_agent, caller_ip, query_text, result_count, result_summary,
                       status, error_msg, latency_ms
                FROM mcp_audit_log
                WHERE {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                [*params, lim],
            ).fetchall()

        return {
            "summary": {
                "total_calls": total_calls,
                "mcp_calls": mcp_calls,
                "mcp_24h": mcp_24h,
                "unique_clients": uniq_clients,
                "unique_ips": uniq_ips,
                "top_clients": top_clients,
            },
            "items": [dict(r) for r in rows],
        }

    # ---------------- L1 Query Cache ----------------

    def get_cached_query(self, cache_key: str) -> dict[str, Any] | None:
        data, _stale = self.get_cached_query_with_swr(cache_key)
        return data

    def get_cached_query_with_swr(self, cache_key: str) -> tuple[dict[str, Any] | None, bool]:
        """Return (cached_payload, is_stale) supporting Stale-While-Revalidate (>50% TTL)."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, created_at, expires_at FROM query_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None, False
            created = float(row["created_at"])
            exp = float(row["expires_at"])
            if exp <= now:
                return None, False
            self._conn.execute(
                "UPDATE query_cache SET hits = hits + 1 WHERE cache_key = ?",
                (cache_key,),
            )
            self._conn.commit()
            try:
                data = json.loads(row["payload_json"])
                age = max(0.0, now - created)
                ttl = max(1.0, exp - created)
                data["cache_age_s"] = int(age)
                return data, (age >= ttl * 0.5)
            except Exception:
                return None, False

    def record_query(self, query: str) -> None:
        disp = re.sub(r"\s+", " ", (query or "").strip())[:120]
        norm = disp.lower()
        if len(norm) < 2 or contains_sensitive_secret(disp):
            return
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO search_queries(query_norm, display_query, count, last_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(query_norm) DO UPDATE SET
                    display_query=excluded.display_query,
                    count=search_queries.count + 1,
                    last_at=excluded.last_at
                """,
                (norm, disp, now),
            )
            self._conn.commit()

    def suggest(self, prefix: str, *, limit: int = 8) -> list[dict[str, Any]]:
        """Privacy-preserving public autocomplete: NEVER exposes other users' search history across browsers."""
        p = re.sub(r"\s+", " ", (prefix or "").strip())
        pl = p.lower()
        if len(pl) < 2:
            # Empty / 1-char prefix returns [] so each browser displays ONLY its own localStorage history!
            return []
        out: list[dict[str, Any]] = []
        seen: set[str] = set()

        def push(text: str, kind: str, score: int = 0) -> None:
            t = (text or "").strip()
            if not t or t.lower() in seen or contains_sensitive_secret(t):
                return
            seen.add(t.lower())
            out.append({"text": t[:96], "kind": kind, "score": score})

        with self._lock:
            like_pat = f"%{pl}%"
            for r in self._conn.execute(
                "SELECT title, clicks FROM pages WHERE url LIKE 'http%' AND lower(title) LIKE ? AND title != '' ORDER BY clicks DESC, updated_at DESC LIMIT ?",
                (like_pat, limit),
            ).fetchall():
                push(r["title"], "index", int(r["clicks"]))

        return out[:limit]

    def put_cached_query(self, cache_key: str, query: str, intent: str, payload: dict[str, Any], ttl_s: float) -> None:
        now = time.time()
        exp = now + max(30.0, float(ttl_s))
        raw = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO query_cache(cache_key, query, intent, payload_json, created_at, expires_at, hits)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    query=excluded.query,
                    intent=excluded.intent,
                    payload_json=excluded.payload_json,
                    created_at=excluded.created_at,
                    expires_at=excluded.expires_at
                """,
                (cache_key, query, intent, raw, now, exp),
            )
            self._conn.execute("DELETE FROM query_cache WHERE expires_at < ?", (now - 3600,))
            self._conn.commit()

    def clear_query_cache(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM query_cache")
            self._conn.commit()
            return cur.rowcount

    def has_host(self, host: str) -> bool:
        h = (host or "").strip().lower()
        if not h:
            return False
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM pages WHERE host = ? AND url LIKE 'http%' LIMIT 1", (h,)).fetchone()
            return row is not None

    # ---------------- L2 Page Store + L3 FTS5 Index (Strictly Public Web Pool Only) ----------------

    def upsert_page(
        self,
        url: str,
        *,
        title: str = "",
        snippet: str = "",
        body: str = "",
        source: str = "web_search",
        is_full_page: bool = False,
    ) -> str:
        # Strict public-pool security gate: reject doc://, private/internal hosts, and any secret/credential leaks!
        if not is_public_web_url(url):
            raise ValueError("公共搜索索引池仅允许收录公开的 http/https 网页")
        if contains_sensitive_secret(url) or contains_sensitive_secret(title) or contains_sensitive_secret(snippet) or contains_sensitive_secret(body[:4000]):
            raise ValueError("检测到疑似敏感凭据或内部路径，已拒绝收录入公共搜索池")

        canon = canonicalize_url(url)
        doc_id = make_doc_id(canon)
        host = (urllib.parse.urlsplit(canon).hostname or "").lower()
        now = time.time()
        clean_title = (title or "")[:240]
        clean_snip = (snippet or body[:320] or "")[:400]
        clean_body = (body or snippet or "")[:24000]
        content_hash = hashlib.sha256((clean_title + "\n" + clean_body).encode("utf-8", "ignore")).hexdigest()[:16]

        with self._lock:
            existing = self._conn.execute(
                "SELECT body, title, snippet, source FROM pages WHERE url = ?",
                (canon,),
            ).fetchone()
            if existing and not is_full_page and len(existing["body"] or "") > len(clean_body) + 120:
                merged_body = existing["body"]
                merged_title = existing["title"] or clean_title
                merged_snip = existing["snippet"] or clean_snip
                merged_src = existing["source"]
            else:
                merged_body = clean_body
                merged_title = clean_title or (existing["title"] if existing else "")
                merged_snip = clean_snip or (existing["snippet"] if existing else "")
                merged_src = source

            self._conn.execute(
                """
                INSERT INTO pages(url, doc_id, host, title, snippet, body, content_hash, source, fetched_at, updated_at, hits)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(url) DO UPDATE SET
                    doc_id=COALESCE(pages.doc_id, excluded.doc_id),
                    host=excluded.host,
                    title=excluded.title,
                    snippet=excluded.snippet,
                    body=excluded.body,
                    content_hash=excluded.content_hash,
                    source=excluded.source,
                    fetched_at=CASE WHEN ? THEN excluded.fetched_at ELSE pages.fetched_at END,
                    updated_at=excluded.updated_at
                """,
                (canon, doc_id, host, merged_title, merged_snip, merged_body, content_hash, merged_src, now, now, 1 if is_full_page else 0),
            )
            self._conn.execute("DELETE FROM docs_fts WHERE url = ?", (canon,))
            self._conn.execute(
                "INSERT INTO docs_fts(url, host, title_tok, body_tok, source) VALUES (?, ?, ?, ?, ?)",
                (
                    canon,
                    host,
                    tokenize_for_fts(merged_title),
                    tokenize_for_fts((merged_snip + "\n" + merged_body)[:12000]),
                    merged_src,
                ),
            )
            self._conn.commit()
        return canon

    def resolve_and_record_click(self, doc_id: str, query: str = "") -> dict[str, Any] | None:
        """Closed-whitelist redirect lookup: ONLY redirects public http(s) IDs registered in our pages DB."""
        did = str(doc_id or "").strip().lower()
        if not DOC_ID_RE.match(did):
            return None
        now = time.time()
        q_norm = re.sub(r"\s+", " ", (query or "").strip().lower())[:160]
        with self._lock:
            row = self._conn.execute(
                "SELECT url, host, title, source, clicks, length(body) AS blen FROM pages WHERE doc_id = ?",
                (did,),
            ).fetchone()
            if not row:
                return None
            url = str(row["url"] or "")
            host = str(row["host"] or "")
            if not is_public_web_url(url) or UNSAFE_HOST_RE.search(host):
                return None
            new_clicks = int(row["clicks"] or 0) + 1
            self._conn.execute(
                "UPDATE pages SET clicks = ?, last_click_at = ? WHERE doc_id = ?",
                (new_clicks, now, did),
            )
            self._conn.execute(
                "INSERT INTO search_clicks(query_norm, doc_id, clicked_at) VALUES (?, ?, ?)",
                (q_norm, did, now),
            )
            self._conn.commit()
            needs_enrich = row["source"] not in ("web_fetch", "manual_seed") or int(row["blen"] or 0) < 400
            return {
                "doc_id": did,
                "url": url,
                "host": host,
                "title": row["title"],
                "clicks": new_clicks,
                "needs_enrich": needs_enrich,
            }

    def get_click_signals(self, urls: list[str], query: str = "") -> dict[str, tuple[int, int]]:
        """Batch-fetch (total_clicks, query_specific_clicks) for click-boosted ranking."""
        if not urls:
            return {}
        q_norm = re.sub(r"\s+", " ", (query or "").strip().lower())[:160]
        placeholders = ",".join("?" for _ in urls)
        out: dict[str, tuple[int, int]] = {}
        with self._lock:
            rows = self._conn.execute(
                f"SELECT url, doc_id, clicks FROM pages WHERE url IN ({placeholders})",
                urls,
            ).fetchall()
            did_to_url = {r["doc_id"]: r["url"] for r in rows if r["doc_id"]}
            for r in rows:
                out[r["url"]] = (int(r["clicks"] or 0), 0)
            if q_norm and did_to_url:
                d_ph = ",".join("?" for _ in did_to_url)
                qrows = self._conn.execute(
                    f"SELECT doc_id, COUNT(*) AS cnt FROM search_clicks WHERE query_norm = ? AND doc_id IN ({d_ph}) GROUP BY doc_id",
                    [q_norm, *did_to_url.keys()],
                ).fetchall()
                for qr in qrows:
                    u = did_to_url.get(qr["doc_id"])
                    if u and u in out:
                        out[u] = (out[u][0], int(qr["cnt"] or 0))
        return out

    def get_page(self, url: str, *, max_age_s: float = 21600.0) -> dict[str, Any] | None:
        if not is_public_web_url(url):
            return None
        canon = canonicalize_url(url)
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT url, host, title, snippet, body, source, fetched_at, updated_at, hits FROM pages WHERE url = ?",
                (canon,),
            ).fetchone()
            if not row or not row["body"] or len(row["body"]) < 80:
                return None
            if row["source"] not in ("web_fetch", "manual_seed"):
                return None
            if max_age_s > 0 and (now - float(row["fetched_at"])) > max_age_s:
                return None
            self._conn.execute("UPDATE pages SET hits = hits + 1 WHERE url = ?", (canon,))
            self._conn.commit()
            return {
                "url": row["url"],
                "host": row["host"],
                "title": row["title"],
                "snippet": row["snippet"],
                "text": row["body"],
                "source": row["source"],
                "age_s": int(max(0, now - float(row["fetched_at"]))),
            }

    @staticmethod
    def _extract_relevant_excerpt(body: str, fallback_snip: str, q_terms: set[str], max_len: int = 340) -> str:
        """Pick the highest-density matching window inside a cached full page."""
        txt = re.sub(r"\s+", " ", (body or "")).strip()
        if len(txt) <= max_len or not q_terms:
            return (fallback_snip or txt)[:max_len]
        low = txt.lower()
        best_pos = -1
        best_hits = 0
        candidates: list[int] = []
        for t in sorted(q_terms, key=len, reverse=True)[:6]:
            pos = low.find(t.lower())
            if pos >= 0:
                candidates.append(max(0, pos - 70))
        for start in candidates:
            win = low[start : start + max_len]
            hits = sum(1 for t in q_terms if t.lower() in win)
            if hits > best_hits:
                best_hits = hits
                best_pos = start
        if best_pos < 0:
            return (fallback_snip or txt)[:max_len]
        excerpt = txt[best_pos : best_pos + max_len].strip()
        if best_pos > 0:
            excerpt = "…" + excerpt
        if best_pos + max_len < len(txt):
            excerpt = excerpt + "…"
        return excerpt

    def search_local_fts(self, query: str, *, limit: int = 6, offset: int = 0, max_age_s: float = 7 * 86400.0) -> list[dict[str, Any]]:
        """Query local public-web FTS5 inverted index using BM25 scoring with strict overlap & security gating."""
        fts_expr = build_fts_query(query)
        if not fts_expr:
            return []
        now = time.time()
        q_terms = {t.strip('"') for t in fts_expr.split(" OR ") if t.strip('"')}
        off = max(0, int(offset or 0))
        with self._lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT
                        f.url,
                        p.doc_id,
                        p.host,
                        p.title,
                        p.snippet,
                        p.body,
                        p.source,
                        p.updated_at,
                        bm25(docs_fts, 0.0, 0.0, 3.0, 1.0, 0.0) AS score
                    FROM docs_fts f
                    JOIN pages p ON p.url = f.url
                    WHERE docs_fts MATCH ? AND p.url LIKE 'http%' AND p.source != 'local_docs'
                    ORDER BY score ASC
                    LIMIT ? OFFSET ?
                    """,
                    (fts_expr, max(1, min(36, limit * 3)), off),
                ).fetchall()
            except sqlite3.OperationalError:
                return []

        results: list[dict[str, Any]] = []
        for r in rows:
            url = str(r["url"] or "")
            if not is_public_web_url(url):
                continue
            age_s = max(0.0, now - float(r["updated_at"]))
            if max_age_s > 0 and age_s > max_age_s:
                continue
            title = str(r["title"] or "")
            snippet = str(r["snippet"] or "")
            body = str(r["body"] or "")
            if contains_sensitive_secret(title) or contains_sensitive_secret(snippet):
                continue
            doc_toks = set(tokenize_for_fts(title + " " + snippet + " " + body[:2000]).split())
            overlap = len(q_terms & doc_toks) / max(1, len(q_terms))
            # Strict precision threshold: require meaningful overlap so vague queries never match random cached pages
            if len(q_terms) >= 2 and overlap < 0.40:
                continue
            snip = self._extract_relevant_excerpt(body, snippet, q_terms, max_len=340)
            did = r["doc_id"] or make_doc_id(url)
            results.append({
                "title": title or url,
                "url": url,
                "doc_id": did,
                "source": r["host"],
                "provider": "local_index",
                "origin_source": r["source"],
                "snippet": snip[:360],
                "local_overlap": round(overlap, 3),
                "bm25": round(float(r["score"]), 4),
                "age_s": int(age_s),
                "redirect_url": f"/api/infra/search/go/{did}",
            })
            if len(results) >= limit:
                break
        return results

    def stats(self) -> dict[str, Any]:
        now = time.time()
        day_ago = now - 86400.0
        with self._lock:
            total_pages = int(self._conn.execute("SELECT COUNT(*) FROM pages WHERE url LIKE 'http%'").fetchone()[0])
            full_pages = int(
                self._conn.execute("SELECT COUNT(*) FROM pages WHERE source IN ('web_fetch','manual_seed') AND url LIKE 'http%'").fetchone()[0]
            )
            page_hits = int(self._conn.execute("SELECT COALESCE(SUM(hits),0) FROM pages").fetchone()[0])
            total_clicks = int(self._conn.execute("SELECT COALESCE(SUM(clicks),0) FROM pages").fetchone()[0])
            active_qcache = int(
                self._conn.execute("SELECT COUNT(*) FROM query_cache WHERE expires_at > ?", (now,)).fetchone()[0]
            )
            qcache_hits = int(self._conn.execute("SELECT COALESCE(SUM(hits),0) FROM query_cache").fetchone()[0])
            mcp_calls_total = int(self._conn.execute("SELECT COUNT(*) FROM mcp_audit_log WHERE channel = 'mcp'").fetchone()[0])
            mcp_calls_24h = int(
                self._conn.execute("SELECT COUNT(*) FROM mcp_audit_log WHERE channel = 'mcp' AND ts >= ?", (day_ago,)).fetchone()[0]
            )
            audit_total = int(self._conn.execute("SELECT COUNT(*) FROM mcp_audit_log").fetchone()[0])
            recent_rows = self._conn.execute(
                "SELECT url, doc_id, host, title, source, updated_at, hits, clicks FROM pages WHERE url LIKE 'http%' ORDER BY updated_at DESC LIMIT 8"
            ).fetchall()
            top_click_rows = self._conn.execute(
                "SELECT url, doc_id, host, title, clicks, last_click_at FROM pages WHERE clicks > 0 AND url LIKE 'http%' ORDER BY clicks DESC, last_click_at DESC LIMIT 8"
            ).fetchall()
        db_size_kb = round(self.db_path.stat().st_size / 1024.0, 1) if self.db_path.exists() else 0.0
        return {
            "db_size_kb": db_size_kb,
            "total_indexed_docs": total_pages,
            "full_pages_cached": full_pages,
            "local_docs_indexed": 0,
            "page_cache_hits": page_hits,
            "total_outbound_clicks": total_clicks,
            "active_query_cache": active_qcache,
            "query_cache_hits": qcache_hits,
            "mcp_calls_total": mcp_calls_total,
            "mcp_calls_24h": mcp_calls_24h,
            "audit_total_records": audit_total,
            "top_clicked_docs": [
                {
                    "doc_id": r["doc_id"],
                    "redirect_url": f"/api/infra/search/go/{r['doc_id']}",
                    "host": r["host"],
                    "title": r["title"] or r["url"],
                    "clicks": r["clicks"],
                }
                for r in top_click_rows
            ],
            "recent_docs": [
                {
                    "url": r["url"],
                    "doc_id": r["doc_id"],
                    "host": r["host"],
                    "title": r["title"],
                    "source": r["source"],
                    "hits": r["hits"],
                    "clicks": r["clicks"],
                    "age_s": int(max(0, now - float(r["updated_at"]))),
                }
                for r in recent_rows
            ],
        }
