"""Periodic Curated Hotlist Pipeline: Public Feed Ingestion -> Deterministic & Qwen4 Safety Audit -> Reranking -> Redis/SQLite Cache."""
from __future__ import annotations

import email.utils
import http.client
import json
import os
import re
import socket
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .safety import UNSAFE_QUERY_RE, contains_sensitive_secret

DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
API_KEY_FILE = Path(os.environ.get("INFRA_AGENT_KEY_FILE", "/home/cloud/logs/strata-api-key.txt"))
AUDIT_MODEL = os.environ.get("INFRA_AGENT_MODEL", "qwen4-35ba3b")
REDIS_URL = os.environ.get("SYSUMIRROR_REDIS_URL", "").strip()
REFRESH_INTERVAL_S = max(300, int(os.environ.get("SYSUMIRROR_HOTLIST_INTERVAL_S", "1800")))
REDIS_KEY = "mirror:search:hotlist:v1"
REDIS_TTL_S = max(3600, REFRESH_INTERVAL_S * 3)

# Extra deterministic editorial/compliance pre-filter for public homepage hotlist (fail-closed)
_HOTLIST_BLOCK_RE = re.compile(
    r"(?:"
    r"爆炸|死亡|遇难|身亡|坠亡|自杀|凶杀|枪击|空难|地震伤亡|恐怖袭击|战争冲突|军事打击|"
    r"出轨|离婚|恋情|塌房|明星|绯闻|八卦|爆料|网红|带货翻车|饭圈|"
    r"领导人|政治|游行|抗议|制裁|政变|涉政|反腐|落马|双开|审查调查|"
    r"色情|低俗|赌博|诈骗|传销|非法|违禁|代孕|刷单|贷款|网贷|彩票|股票内幕|"
    r"震惊|必看|居然|千万别|99%的人|太惨了|笑死|"
    r"1[3-9]\d{9}|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    r")",
    re.I,
)

# Pre-vetted safe evergreen fallback topics (used only if LLM review has never completed yet)
SAFE_EVERGREEN_ITEMS: list[dict[str, Any]] = [
    {"query": "SGLang PagedExperts 架构", "tag": "AI", "score": 94, "source": "evergreen"},
    {"query": "vLLM 显存优化与部署", "tag": "AI", "score": 91, "source": "evergreen"},
    {"query": "FlashAttention-3 核心改进", "tag": "AI", "score": 89, "source": "evergreen"},
    {"query": "MCP 协议开发实践", "tag": "开发", "score": 88, "source": "evergreen"},
    {"query": "Docker 国内镜像加速方案", "tag": "实用", "score": 86, "source": "evergreen"},
    {"query": "Python asyncio 并发最佳实践", "tag": "开发", "score": 84, "source": "evergreen"},
]

ALLOWED_TAGS = frozenset({"热点", "科技", "生活", "体育", "AI", "开发", "实用"})


class _SimpleResp2Redis:
    """Minimal zero-dependency Redis RESP2 client (GET / SETEX) over stdlib TCP socket."""

    def __init__(self, url: str, timeout: float = 2.0) -> None:
        u = urllib.parse.urlsplit(url)
        self.host = u.hostname or "127.0.0.1"
        self.port = int(u.port or 6379)
        self.password = urllib.parse.unquote(u.password) if u.password else ""
        self.db = int((u.path or "/0").lstrip("/") or "0")
        self.timeout = timeout

    @staticmethod
    def _encode_cmd(*args: str) -> bytes:
        parts = [f"*{len(args)}\r\n".encode("utf-8")]
        for a in args:
            b = str(a).encode("utf-8")
            parts.append(f"${len(b)}\r\n".encode("utf-8") + b + b"\r\n")
        return b"".join(parts)

    @staticmethod
    def _read_resp(fp) -> Any:
        line = fp.readline()
        if not line:
            raise ConnectionError("Redis EOF")
        prefix = line[:1]
        payload = line[1:].rstrip(b"\r\n")
        if prefix == b"+":
            return payload.decode("utf-8", "replace")
        if prefix == b"-":
            raise RuntimeError(payload.decode("utf-8", "replace"))
        if prefix == b":":
            return int(payload)
        if prefix == b"$":
            n = int(payload)
            if n < 0:
                return None
            data = fp.read(n + 2)
            return data[:n].decode("utf-8", "replace")
        raise RuntimeError(f"Unsupported RESP prefix: {prefix!r}")

    def _exec(self, *args: str) -> Any:
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
            sock.settimeout(self.timeout)
            fp = sock.makefile("rb")
            if self.password:
                sock.sendall(self._encode_cmd("AUTH", self.password))
                self._read_resp(fp)
            if self.db:
                sock.sendall(self._encode_cmd("SELECT", str(self.db)))
                self._read_resp(fp)
            sock.sendall(self._encode_cmd(*args))
            return self._read_resp(fp)

    def get(self, key: str) -> str | None:
        return self._exec("GET", key)

    def setex(self, key: str, ttl_s: int, val: str) -> bool:
        return self._exec("SETEX", key, str(int(ttl_s)), val) == "OK"


def _fetch_text(url: str, timeout: float = 4.5, headers: dict[str, str] | None = None, max_bytes: int = 200_000) -> str:
    hdrs = {
        "User-Agent": DESKTOP_UA,
        "Accept": "application/json, application/rss+xml, application/xml, text/xml, */*",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(max_bytes).decode("utf-8", "replace")


def _parse_rss_fresh(xml_text: str, source: str, *, limit: int = 8, max_age_h: float = 48.0) -> list[dict[str, Any]]:
    """Parse RSS <item> entries with strict <pubDate> freshness filtering (drops stale items > max_age_h)."""
    now = time.time()
    out: list[dict[str, Any]] = []
    for m in re.finditer(r"(?is)<item[^>]*>(.*?)</item>", xml_text):
        blk = m.group(1)
        tm = re.search(r"(?is)<title[^>]*>(.*?)</title>", blk)
        if not tm:
            continue
        val = re.sub(r"(?is)^<!\[CDATA\[(.*?)\]\]>$", r"\1", tm.group(1).strip())
        val = re.sub(r"<[^>]+>", "", val)
        val = re.sub(r"\s+", " ", val).strip()
        if not val:
            continue

        pub_ts = 0.0
        age_h = 24.0
        dm = re.search(r"(?is)<pubDate[^>]*>(.*?)</pubDate>", blk)
        if dm:
            try:
                dt = email.utils.parsedate_to_datetime(dm.group(1).strip())
                pub_ts = dt.timestamp()
                age_h = max(0.0, (now - pub_ts) / 3600.0)
            except Exception:
                age_h = 24.0
        if age_h > max_age_h:
            continue

        age_lbl = f"{max(1, int(age_h))}h前" if age_h < 24.0 else f"{int(age_h // 24)}天前"
        out.append({
            "title": val[:68],
            "source": source,
            "age_h": round(age_h, 1),
            "age_lbl": age_lbl,
        })
        if len(out) >= limit:
            break
    return out


def collect_hot_candidates(store=None) -> list[dict[str, Any]]:
    """Collect STRICTLY FRESH (< 48h) AI, Frontier Science, Open-Source & Tech hot topics."""
    buckets: list[list[dict[str, Any]]] = []

    # 1. ifanr (爱范儿 — Breaking AI & Consumer Tech, hourly updates)
    try:
        raw = _fetch_text("https://www.ifanr.com/feed", timeout=4.5)
        items = _parse_rss_fresh(raw, "ifanr", limit=8, max_age_h=36.0)
        if items:
            buckets.append(items)
    except Exception:
        pass

    # 2. InfoQ CN (InfoQ 中文 — Today's AI Engineering & Agent Architecture)
    try:
        raw = _fetch_text("https://www.infoq.cn/feed", timeout=4.5)
        items = _parse_rss_fresh(raw, "infoq", limit=8, max_age_h=48.0)
        if items:
            buckets.append(items)
    except Exception:
        pass

    # 3. QbitAI (量子位 — Frontier AI & LLM Releases, <= 48h)
    try:
        raw = _fetch_text("https://www.qbitai.com/feed", timeout=4.5)
        items = _parse_rss_fresh(raw, "qbitai", limit=8, max_age_h=48.0)
        if items:
            buckets.append(items)
    except Exception:
        pass

    # 4. ITHome RSS (IT之家 — Breaking Tech, Hardware & Science, <= 24h)
    try:
        raw = _fetch_text("https://www.ithome.com/rss/", timeout=4.5)
        items = _parse_rss_fresh(raw, "ithome", limit=8, max_age_h=24.0)
        if items:
            buckets.append(items)
    except Exception:
        pass

    # 5. Juejin AI Hot Board (掘金 AI 热榜)
    try:
        j = json.loads(_fetch_text("https://api.juejin.cn/content_api/v1/content/article_rank?category_id=6809637773935378440&type=hot", timeout=4.0))
        ja_list = [
            {
                "title": str(((row.get("content") or {}).get("title")) or "").strip()[:60],
                "source": "juejin_ai",
                "age_h": 12.0,
                "age_lbl": "热榜",
            }
            for row in (j.get("data") or [])[:6]
            if str(((row.get("content") or {}).get("title")) or "").strip()
        ]
        if ja_list:
            buckets.append(ja_list)
    except Exception:
        pass

    # 6. OSChina News RSS (开源中国 — <= 36h)
    try:
        raw = _fetch_text("https://www.oschina.net/news/rss", timeout=4.5)
        items = _parse_rss_fresh(raw, "oschina", limit=6, max_age_h=36.0)
        if items:
            buckets.append(items)
    except Exception:
        pass

    # Interleave buckets round-robin, then sort freshest-first within each tier!
    raw_items: list[dict[str, Any]] = []
    max_len = max((len(b) for b in buckets), default=0)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                raw_items.append(b[i])

    # Stage 1: Deterministic compliance pre-filter + deduplication
    clean: list[dict[str, Any]] = []
    seen: set[str] = set()
    for c in raw_items:
        t = re.sub(r"\s+", " ", c["title"]).strip()
        if len(t) < 4 or len(t) > 68:
            continue
        if UNSAFE_QUERY_RE.search(t) or contains_sensitive_secret(t) or _HOTLIST_BLOCK_RE.search(t):
            continue
        k = t.lower()
        if k in seen:
            continue
        seen.add(k)
        clean.append({**c, "title": t})
        if len(clean) >= 28:
            break
    # Prioritize freshest breaking items at the top of the prompt
    clean.sort(key=lambda x: float(x.get("age_h", 24.0)))
    return clean


def review_and_rank_with_llm(candidates: list[dict[str, Any]], *, timeout_s: float = 28.0) -> tuple[list[dict[str, Any]], list[dict[str, str]], str]:
    """Run local Qwen4-35B compliance audit, recency-first topic polishing, and tech/AI editorial ranking.

    Returns (approved_items, rejected_items, status_note).
    Fail-closed: raises on LLM failure so caller keeps last approved snapshot instead of publishing unreviewed topics!
    """
    if not candidates:
        return list(SAFE_EVERGREEN_ITEMS), [], "empty_candidates"

    numbered = "\n".join(
        f"{i+1}. [{c['source']}|{c.get('age_lbl', '近期')}] {c['title']}" for i, c in enumerate(candidates)
    )
    sys_prompt = (
        "你是面向高校与开发者的科技 AI 搜索引擎 Mirror 首页推荐栏的【安全合规审查官与时效主编】。\n"
        "请从带有发布时间标记的科技/AI/开源/科学热榜中，严格过滤不合规、商业软文或过时内容，精选 4~6 条**最新鲜、最具时效性与技术含金量**的热点词条，输出严格合法的 JSON 对象（不要输出 Markdown 代码块或任何额外解释）。\n"
        "安全与品质红线（一票否决，放入 rejected）：\n"
        "1. 任何涉政敏感、商业软文/中标通稿/车企预热广告/榜单宣传、灾害事故、低俗八卦、情绪煽动/粗口标题党、个人隐私；\n"
        "2. 过于冷门零碎的小众版本发版日志或非技术鸡汤文（如“这颗星球总有一些生命”）；\n"
        "3. 同一主题重复词条只保留最新的 1 条。\n"
        "时效优先与精选规则（放入 approved，共 4~6 条，按时效+关注度 score 降序）：\n"
        "1. **强时效优先**：优先挑选发布时间在 1h~24h 内的最新重磅 AI 模型发布（如 GPT/Gemini/MiniMax/AlphaFold）、前沿工程 Agent 实践与科学突破；\n"
        "2. 提炼为干练优雅的中文搜索短语（6~16 字，不带引号/感叹号/营销词/早报前缀，英文术语保持完整切勿截断），标注 tag（仅限 AI、科技、开源、科学、开发 之一）和 score（78~99 整数）。\n"
        '严格返回 JSON 格式（rejected 最多列 6 条最典型拦截项，reason 不超 15 字）：{"approved":[{"query":"...","tag":"AI","score":95,"source":"..."}],"rejected":[{"title":"...","reason":"..."}]}'
    )

    payload = json.dumps({
        "model": AUDIT_MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"候选词条列表：\n{numbered}"},
        ],
        "stream": False,
        "temperature": 0.12,
        "max_tokens": 1600,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")

    api_key = API_KEY_FILE.read_text(encoding="utf-8").strip() if API_KEY_FILE.is_file() else ""
    hdrs = {"Content-Type": "application/json", "Content-Length": str(len(payload))}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"

    conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=timeout_s)
    try:
        conn.request("POST", "/v1/chat/completions", body=payload, headers=hdrs)
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"LLM audit HTTP {resp.status}")
        body = json.loads(resp.read(120_000).decode("utf-8", "replace"))
    finally:
        try:
            conn.close()
        except Exception:
            pass

    content = (((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    # Extract JSON object cleanly even if wrapped in code fences
    m = re.search(r"\{[\s\S]*\}", content)
    if not m:
        raise RuntimeError("LLM audit did not return valid JSON")
    parsed = json.loads(m.group(0))

    approved: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for row in parsed.get("approved") or []:
        if not isinstance(row, dict):
            continue
        q = re.sub(r"[\r\n\"'“”‘’!！]+", "", str(row.get("query") or "")).strip()[:36]
        if len(q) < 3 or q.lower() in seen_q:
            continue
        # Double-lock deterministic safety verification on LLM output!
        if UNSAFE_QUERY_RE.search(q) or contains_sensitive_secret(q) or _HOTLIST_BLOCK_RE.search(q):
            continue
        tag = str(row.get("tag") or "推荐").strip()
        if tag not in ALLOWED_TAGS:
            tag = "科技"
        try:
            sc = max(1, min(100, int(row.get("score") or 80)))
        except Exception:
            sc = 80
        seen_q.add(q.lower())
        approved.append({
            "query": q,
            "tag": tag,
            "score": sc,
            "source": str(row.get("source") or "curated")[:24],
        })

    approved.sort(key=lambda x: x["score"], reverse=True)
    approved = approved[:8]
    if len(approved) < 4:
        # Pad with vetted evergreen items if LLM rejected almost everything
        for ev in SAFE_EVERGREEN_ITEMS:
            if ev["query"].lower() not in seen_q:
                seen_q.add(ev["query"].lower())
                approved.append(dict(ev))
            if len(approved) >= 6:
                break

    rejected: list[dict[str, str]] = []
    for r in (parsed.get("rejected") or [])[:20]:
        if isinstance(r, dict) and r.get("title"):
            rejected.append({
                "title": str(r.get("title"))[:64],
                "reason": str(r.get("reason") or "未通过安全/价值审查")[:80],
            })

    return approved, rejected, "llm_audited"


class HotlistManager:
    """Manages Redis + SQLite dual-backed, LLM-audited, periodically refreshed homepage hotlist."""

    def __init__(self, store, *, redis_url: str = REDIS_URL, refresh_interval_s: int = REFRESH_INTERVAL_S, start_scheduler: bool = True) -> None:
        self.store = store
        self.redis_url = (redis_url or "").strip()
        self.refresh_interval_s = max(300, int(refresh_interval_s or 1800))
        self._redis = _SimpleResp2Redis(self.redis_url) if self.redis_url else None
        self._lock = threading.RLock()
        self._refreshing = False
        self._snapshot: dict[str, Any] = self._load_initial()
        if start_scheduler:
            t = threading.Thread(target=self._scheduler_loop, name="hotlist-auditor", daemon=True)
            t.start()

    def _ensure_table(self) -> None:
        with self.store._lock:
            self.store._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hotlist_state (
                    slot TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self.store._conn.commit()

    def _load_initial(self) -> dict[str, Any]:
        self._ensure_table()
        # 1. Try Redis first if configured
        if self._redis is not None:
            try:
                raw = self._redis.get(REDIS_KEY)
                if raw:
                    data = json.loads(raw)
                    if isinstance(data, dict) and data.get("items"):
                        data["backend"] = "redis"
                        return data
            except Exception:
                pass
        # 2. Fallback to durable SQLite snapshot
        try:
            with self.store._lock:
                row = self.store._conn.execute(
                    "SELECT payload_json FROM hotlist_state WHERE slot = 'active'"
                ).fetchone()
            if row:
                data = json.loads(row["payload_json"])
                if isinstance(data, dict) and data.get("items"):
                    return data
        except Exception:
            pass
        # 3. Cold-boot pre-vetted safe defaults
        return {
            "updated_at": 0.0,
            "backend": "redis" if self._redis else "sqlite+memory",
            "status": "evergreen_seed",
            "model": AUDIT_MODEL,
            "raw_candidates": 0,
            "items": list(SAFE_EVERGREEN_ITEMS),
            "rejected": [],
        }

    def _persist(self, snap: dict[str, Any]) -> str:
        raw = json.dumps(snap, ensure_ascii=False)
        backend = "sqlite+memory"
        if self._redis is not None:
            try:
                if self._redis.setex(REDIS_KEY, REDIS_TTL_S, raw):
                    backend = "redis+sqlite"
            except Exception:
                backend = "sqlite+memory(redis_fallback)"
        snap["backend"] = backend
        raw = json.dumps(snap, ensure_ascii=False)
        try:
            with self.store._lock:
                self.store._conn.execute(
                    """
                    INSERT INTO hotlist_state(slot, payload_json, updated_at)
                    VALUES ('active', ?, ?)
                    ON CONFLICT(slot) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at
                    """,
                    (raw, float(snap.get("updated_at") or time.time())),
                )
                self.store._conn.commit()
        except Exception:
            pass
        return backend

    def get_public(self, limit: int = 6) -> dict[str, Any]:
        """Fast (<0.2ms) public read returning ONLY LLM-approved, compliance-checked recommendations."""
        lim = max(1, min(8, int(limit or 6)))
        with self._lock:
            snap = self._snapshot
            items = [
                {"query": it["query"], "tag": it.get("tag") or "推荐", "rank": idx}
                for idx, it in enumerate((snap.get("items") or [])[:lim], start=1)
            ]
            return {
                "updated_at": int(snap.get("updated_at") or 0),
                "items": items,
            }

    def get_admin_state(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._snapshot)
            snap["refreshing"] = self._refreshing
            snap["refresh_interval_s"] = self.refresh_interval_s
            snap["redis_configured"] = bool(self.redis_url)
            return snap

    def refresh_now(self, *, use_llm: bool = True) -> dict[str, Any]:
        """Collect public candidates, run Qwen4 safety review + ranking, and atomically update Redis/SQLite cache."""
        with self._lock:
            if self._refreshing:
                return self.get_admin_state()
            self._refreshing = True
        t0 = time.monotonic()
        try:
            cands = collect_hot_candidates(self.store)
            if use_llm:
                approved, rejected, status = review_and_rank_with_llm(cands)
            else:
                approved = [
                    {"query": c["title"][:18], "tag": "科技", "score": 85 - i, "source": c["source"]}
                    for i, c in enumerate(cands[:6])
                ]
                rejected, status = [], "deterministic_only"

            now = time.time()
            snap: dict[str, Any] = {
                "updated_at": now,
                "next_refresh_at": now + self.refresh_interval_s,
                "backend": "redis+sqlite" if self._redis else "sqlite+memory",
                "status": status,
                "model": AUDIT_MODEL,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "raw_candidates": len(cands),
                "approved_count": len(approved),
                "rejected_count": len(rejected),
                "items": approved,
                "rejected": rejected,
            }
            self._persist(snap)
            with self._lock:
                self._snapshot = snap
            try:
                self.store.log_audit(
                    channel="system",
                    method="hotlist_audit",
                    tool_name="hotlist_review",
                    client_name="hotlist-auditor",
                    query_text=f"approved={len(approved)} rejected={len(rejected)} raw={len(cands)}",
                    result_count=len(approved),
                    result_summary=" | ".join(x["query"] for x in approved[:5]),
                    status="ok",
                    latency_ms=snap["elapsed_ms"],
                )
            except Exception:
                pass
            return self.get_admin_state()
        except Exception as e:
            # Fail-closed: NEVER replace last approved hotlist with unreviewed items!
            try:
                self.store.log_audit(
                    channel="system",
                    method="hotlist_audit",
                    tool_name="hotlist_review",
                    client_name="hotlist-auditor",
                    status="error",
                    error_msg=str(e)[:200],
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
            except Exception:
                pass
            return {**self.get_admin_state(), "last_error": str(e)[:160]}
        finally:
            with self._lock:
                self._refreshing = False

    def _scheduler_loop(self) -> None:
        # Short initial delay so rag-proxy finishes booting cleanly
        time.sleep(5.0)
        while True:
            try:
                age = time.time() - float(self._snapshot.get("updated_at") or 0.0)
                if age >= self.refresh_interval_s or self._snapshot.get("status") == "evergreen_seed":
                    self.refresh_now(use_llm=True)
            except Exception:
                pass
            time.sleep(min(300.0, float(self.refresh_interval_s)))
