"""Persistent 3-tier SQLite FTS5 + BM25 Search Store (L1 query cache, L2 page store, L3 inverted index)."""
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

from .safety import UNSAFE_HOST_RE, canonicalize_url

DEFAULT_DB_PATH = Path(os.environ.get("SYSUMIRROR_SEARCH_DB", "/home/cloud/logs/search_index.db"))
DOC_ID_RE = re.compile(r"^[a-f0-9]{14}$")


def make_doc_id(canonical_url: str) -> str:
    """Deterministic 14-hex DB-bound opaque ID for a canonical URL."""
    return hashlib.sha256(("sysumirror-go:" + str(canonical_url)).encode("utf-8")).hexdigest()[:14]

# Tokenize text for SQLite FTS5 unicode61: preserves ASCII words/numbers AND emits CJK character bigrams
_TOKEN_CHUNK_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{1,}|[\u4e00-\u9fff]+")


def tokenize_for_fts(text: str) -> str:
    """Convert mixed Chinese/English text into space-delimited ASCII tokens + CJK bigrams for FTS5 BM25."""
    if not text:
        return ""
    tokens: list[str] = []
    for m in _TOKEN_CHUNK_RE.finditer(text):
        chunk = m.group(0)
        if chunk[0] >= "\u4e00":
            # Emit individual chars for 1-char terms and sliding 2-char bigrams for 2+ char CJK sequences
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
    """Build a safe, non-throwing FTS5 OR/AND match expression from a user query."""
    toks = [t for t in tokenize_for_fts(raw_query).split() if len(t) >= 2 or t >= "\u4e00"]
    # Deduplicate preserving order, cap at 12 terms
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
    """Thread-safe SQLite FTS5 + BM25 storage backing L1 query cache, L2 page store, and L3 local index."""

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
            # Safe idempotent migration for pre-existing search_index.db tables
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(pages)").fetchall()}
            if "doc_id" not in cols:
                self._conn.execute("ALTER TABLE pages ADD COLUMN doc_id TEXT")
            if "clicks" not in cols:
                self._conn.execute("ALTER TABLE pages ADD COLUMN clicks INTEGER NOT NULL DEFAULT 0")
            if "last_click_at" not in cols:
                self._conn.execute("ALTER TABLE pages ADD COLUMN last_click_at REAL NOT NULL DEFAULT 0")
            # Backfill doc_id for any pre-existing rows
            missing = self._conn.execute("SELECT url FROM pages WHERE doc_id IS NULL OR doc_id = ''").fetchall()
            for row in missing:
                self._conn.execute("UPDATE pages SET doc_id = ? WHERE url = ?", (make_doc_id(row["url"]), row["url"]))
            self._conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_pages_doc_id ON pages(doc_id)")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ---------------- L1 Query Cache ----------------

    def get_cached_query(self, cache_key: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, created_at, expires_at FROM query_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            if float(row["expires_at"]) <= now:
                return None
            self._conn.execute(
                "UPDATE query_cache SET hits = hits + 1 WHERE cache_key = ?",
                (cache_key,),
            )
            self._conn.commit()
            try:
                data = json.loads(row["payload_json"])
                data["cache_age_s"] = int(max(0, now - float(row["created_at"])))
                return data
            except Exception:
                return None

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
            # Keep L1 table bounded
            self._conn.execute("DELETE FROM query_cache WHERE expires_at < ?", (now - 3600,))
            self._conn.commit()

    def clear_query_cache(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM query_cache")
            self._conn.commit()
            return cur.rowcount

    # ---------------- L2 Page Store + L3 FTS5 Index ----------------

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
        canon = canonicalize_url(url) if url.startswith(("http://", "https://")) else url
        doc_id = make_doc_id(canon)
        host = urllib.parse.urlsplit(canon).hostname or ("local-docs" if canon.startswith("doc://") else "local")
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
            # Never downgrade a full fetched page to a short snippet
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
            # Refresh FTS5 inverted entry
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
        """Closed-whitelist redirect lookup: ONLY redirects IDs registered in our pages DB (prevents Open Redirect)."""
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
            # Strict double-lock: never redirect internal doc:// entries or non-http(s) or blocked hosts
            if not url.startswith(("http://", "https://")) or UNSAFE_HOST_RE.search(host):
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
            needs_enrich = row["source"] not in ("web_fetch", "manual_seed", "local_docs") or int(row["blen"] or 0) < 400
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
        canon = canonicalize_url(url) if url.startswith(("http://", "https://")) else url
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT url, host, title, snippet, body, source, fetched_at, updated_at, hits FROM pages WHERE url = ?",
                (canon,),
            ).fetchone()
            if not row or not row["body"] or len(row["body"]) < 80:
                return None
            if row["source"] not in ("web_fetch", "manual_seed", "local_docs"):
                return None
            if max_age_s > 0 and (now - float(row["fetched_at"])) > max_age_s and row["source"] != "local_docs":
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

    def search_local_fts(self, query: str, *, limit: int = 6, max_age_s: float = 7 * 86400.0) -> list[dict[str, Any]]:
        """Query local FTS5 inverted index using BM25 scoring (title weighted 3x over body)."""
        fts_expr = build_fts_query(query)
        if not fts_expr:
            return []
        now = time.time()
        q_terms = {t.strip('"') for t in fts_expr.split(" OR ") if t.strip('"')}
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
                    WHERE docs_fts MATCH ?
                    ORDER BY score ASC
                    LIMIT ?
                    """,
                    (fts_expr, max(1, min(20, limit * 2))),
                ).fetchall()
            except sqlite3.OperationalError:
                return []

        results: list[dict[str, Any]] = []
        for r in rows:
            age_s = max(0.0, now - float(r["updated_at"]))
            if r["source"] != "local_docs" and max_age_s > 0 and age_s > max_age_s:
                continue
            # Compute token coverage ratio to filter weak 1-char accidental hits
            doc_toks = set(tokenize_for_fts((r["title"] or "") + " " + (r["snippet"] or "") + " " + (r["body"] or "")[:2000]).split())
            overlap = len(q_terms & doc_toks) / max(1, len(q_terms))
            if overlap < 0.25 and len(q_terms) >= 2:
                continue
            snip = (r["snippet"] or r["body"][:280] or "").strip()
            did = r["doc_id"] or make_doc_id(r["url"])
            item_out = {
                "title": r["title"] or r["url"],
                "url": r["url"],
                "doc_id": did,
                "source": r["host"],
                "provider": "local_index",
                "origin_source": r["source"],
                "snippet": snip[:360],
                "local_overlap": round(overlap, 3),
                "bm25": round(float(r["score"]), 4),
                "age_s": int(age_s),
            }
            if str(r["url"]).startswith(("http://", "https://")):
                item_out["redirect_url"] = f"/api/infra/search/go/{did}"
            results.append(item_out)
            if len(results) >= limit:
                break
        return results

    def index_local_markdown_dir(self, docs_dir: Path | str, *, max_files: int = 80) -> dict[str, int]:
        """Index clean platform/project Markdown docs into the local FTS5 search engine."""
        root = Path(docs_dir)
        if not root.is_dir():
            return {"indexed": 0, "skipped": 0}
        forbidden = ("secret", "token", ".key", ".env", "password", "hy4-deploy-brief", "admin")
        indexed = 0
        skipped = 0
        for md in sorted(root.rglob("*.md")):
            if indexed >= max_files:
                break
            rel = str(md.relative_to(root))
            if any(bad in rel.lower() for bad in forbidden):
                skipped += 1
                continue
            try:
                raw = md.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                skipped += 1
                continue
            if len(raw.strip()) < 40:
                skipped += 1
                continue
            title = md.stem
            for line in raw.splitlines()[:10]:
                ls = line.strip()
                if ls.startswith("# "):
                    title = ls[2:].strip()[:160]
                    break
            snippet = re.sub(r"\s+", " ", raw[:500]).strip()[:320]
            self.upsert_page(
                f"doc://{rel}",
                title=title,
                snippet=snippet,
                body=raw[:20000],
                source="local_docs",
                is_full_page=True,
            )
            indexed += 1
        return {"indexed": indexed, "skipped": skipped}

    def stats(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            total_pages = int(self._conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0])
            full_pages = int(
                self._conn.execute("SELECT COUNT(*) FROM pages WHERE source IN ('web_fetch','manual_seed','local_docs')").fetchone()[0]
            )
            local_docs = int(self._conn.execute("SELECT COUNT(*) FROM pages WHERE source = 'local_docs'").fetchone()[0])
            page_hits = int(self._conn.execute("SELECT COALESCE(SUM(hits),0) FROM pages").fetchone()[0])
            total_clicks = int(self._conn.execute("SELECT COALESCE(SUM(clicks),0) FROM pages").fetchone()[0])
            active_qcache = int(
                self._conn.execute("SELECT COUNT(*) FROM query_cache WHERE expires_at > ?", (now,)).fetchone()[0]
            )
            qcache_hits = int(self._conn.execute("SELECT COALESCE(SUM(hits),0) FROM query_cache").fetchone()[0])
            recent_rows = self._conn.execute(
                "SELECT url, doc_id, host, title, source, updated_at, hits, clicks FROM pages ORDER BY updated_at DESC LIMIT 8"
            ).fetchall()
            top_click_rows = self._conn.execute(
                "SELECT url, doc_id, host, title, clicks, last_click_at FROM pages WHERE clicks > 0 AND url LIKE 'http%' ORDER BY clicks DESC, last_click_at DESC LIMIT 8"
            ).fetchall()
        db_size_kb = round(self.db_path.stat().st_size / 1024.0, 1) if self.db_path.exists() else 0.0
        return {
            "db_size_kb": db_size_kb,
            "total_indexed_docs": total_pages,
            "full_pages_cached": full_pages,
            "local_docs_indexed": local_docs,
            "page_cache_hits": page_hits,
            "total_outbound_clicks": total_clicks,
            "active_query_cache": active_qcache,
            "query_cache_hits": qcache_hits,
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
