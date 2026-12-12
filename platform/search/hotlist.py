"""Periodic Curated Hotlist Pipeline: Public Feed Ingestion -> Deterministic & Qwen4 Safety Audit -> Reranking -> Redis/SQLite Cache."""
from __future__ import annotations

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


def _fetch_json(url: str, timeout: float = 4.5, headers: dict[str, str] | None = None, max_bytes: int = 260_000) -> Any:
    hdrs = {
        "User-Agent": DESKTOP_UA,
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read(max_bytes).decode("utf-8", "replace"))


def collect_hot_candidates(store=None) -> list[dict[str, str]]:
    """Collect balanced mainstream hot search topics across Weibo, Baidu, Toutiao, Bilibili, 360, and Juejin."""
    buckets: list[list[dict[str, str]]] = []

    # 1. Baidu Realtime Hot Search
    try:
        j = _fetch_json("https://top.baidu.com/api/board?platform=wise&tab=realtime", timeout=4.0)
        b_list: list[dict[str, str]] = []
        for card in ((j.get("data") or {}).get("cards") or [])[:1]:
            for grp in card.get("content") or []:
                for item in (grp.get("content") or [])[:12]:
                    word = str(item.get("word") or item.get("query") or "").strip()
                    if word:
                        b_list.append({"title": word[:50], "source": "baidu_hot"})
        if b_list:
            buckets.append(b_list)
    except Exception:
        pass

    # 2. Weibo Hot Search
    try:
        j = _fetch_json("https://weibo.com/ajax/side/hotSearch", timeout=4.0, headers={"Referer": "https://weibo.com/"})
        w_list: list[dict[str, str]] = []
        for item in ((j.get("data") or {}).get("realtime") or [])[:12]:
            word = str(item.get("word") or item.get("note") or "").strip()
            if word and not item.get("is_ad"):
                w_list.append({"title": word[:50], "source": "weibo_hot"})
        if w_list:
            buckets.append(w_list)
    except Exception:
        pass

    # 3. Toutiao Hot Board
    try:
        j = _fetch_json("https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc", timeout=4.0)
        t_list: list[dict[str, str]] = []
        for item in (j.get("data") or [])[:12]:
            t = str(item.get("Title") or "").strip()
            if t:
                t_list.append({"title": t[:50], "source": "toutiao_hot"})
        if t_list:
            buckets.append(t_list)
    except Exception:
        pass

    # 4. Bilibili Hot Search Keywords
    try:
        j = _fetch_json("https://s.search.bilibili.com/main/hotword", timeout=4.0)
        bl_list: list[dict[str, str]] = []
        for item in (j.get("list") or [])[:10]:
            t = str(item.get("show_name") or item.get("keyword") or "").strip()
            if t:
                bl_list.append({"title": t[:50], "source": "bili_hot"})
        if bl_list:
            buckets.append(bl_list)
    except Exception:
        pass

    # 5. 360 Hot News
    try:
        j = _fetch_json("https://ranks.hao.360.com/mbsug-api/hotnewsquery?type=news&realhot_limit=12", timeout=4.0)
        if isinstance(j, list):
            s_list = [
                {"title": str(it.get("title") or it.get("long_title") or "").strip()[:50], "source": "so360_hot"}
                for it in j[:8]
                if str(it.get("title") or it.get("long_title") or "").strip()
            ]
            if s_list:
                buckets.append(s_list)
    except Exception:
        pass

    # 6. Juejin Tech/AI Hot (capped to 4 items so developer posts never monopolize the general hotlist!)
    try:
        j = _fetch_json("https://api.juejin.cn/content_api/v1/content/article_rank?category_id=1&type=hot", timeout=4.0)
        j_list = [
            {"title": str(((row.get("content") or {}).get("title")) or "").strip()[:55], "source": "juejin_hot"}
            for row in (j.get("data") or [])[:4]
            if str(((row.get("content") or {}).get("title")) or "").strip()
        ]
        if j_list:
            buckets.append(j_list)
    except Exception:
        pass

    # 7. Anonymized multi-user frequent queries (count >= 3 only — NEVER leaks single-user private history)
    if store is not None:
        try:
            with store._lock:
                rows = store._conn.execute(
                    "SELECT display_query, count FROM search_queries WHERE count >= 3 ORDER BY count DESC, last_at DESC LIMIT 6"
                ).fetchall()
            f_list = [{"title": str(r["display_query"] or "").strip()[:50], "source": "freq_trend"} for r in rows if r["display_query"]]
            if f_list:
                buckets.append(f_list)
        except Exception:
            pass

    # Interleave buckets round-robin so every mainstream platform is evenly represented!
    raw: list[dict[str, str]] = []
    max_len = max((len(b) for b in buckets), default=0)
    for i in range(max_len):
        for b in buckets:
            if i < len(b):
                raw.append(b[i])

    # Stage 1: Deterministic compliance pre-filter + deduplication
    clean: list[dict[str, str]] = []
    seen: set[str] = set()
    for c in raw:
        t = re.sub(r"\s+", " ", c["title"]).strip()
        if len(t) < 3 or len(t) > 64:
            continue
        if UNSAFE_QUERY_RE.search(t) or contains_sensitive_secret(t) or _HOTLIST_BLOCK_RE.search(t):
            continue
        k = t.lower()
        if k in seen:
            continue
        seen.add(k)
        clean.append({"title": t, "source": c["source"]})
        if len(clean) >= 32:
            break
    return clean


def review_and_rank_with_llm(candidates: list[dict[str, str]], *, timeout_s: float = 18.0) -> tuple[list[dict[str, Any]], list[dict[str, str]], str]:
    """Run local Qwen4-35B compliance audit, topic polishing, and balanced mainstream ranking.

    Returns (approved_items, rejected_items, status_note).
    Fail-closed: raises on LLM failure so caller keeps last approved snapshot instead of publishing unreviewed topics!
    """
    if not candidates:
        return list(SAFE_EVERGREEN_ITEMS), [], "empty_candidates"

    numbered = "\n".join(f"{i+1}. [{c['source']}] {c['title']}" for i, c in enumerate(candidates))
    sys_prompt = (
        "你是大众通用搜索引擎 Mirror 首页热搜榜的【安全合规审查官与热榜主编】。\n"
        "请从来自百度、微博、头条、B站、360、掘金的真实热搜候选中，严格过滤敏感不合规内容，选出 6~8 条当下最值得普通用户搜索的热点词条，输出严格合法的 JSON 对象（不要输出 Markdown 代码块或任何额外解释）。\n"
        "安全审查红线（一票否决，放入 rejected）：\n"
        "1. 任何涉政敏感、官员落马/反腐、军事冲突、灾害爆炸/人员伤亡、恶性案件、低俗色情、赌博诈骗；\n"
        "2. 明星隐私八卦/饭圈撕逼、低俗情绪煽动/带粗口的标题党、个人隐私信息；\n"
        "3. 同一事件重复词条只保留最具代表性的 1 条，其余淘汰。\n"
        "热榜精选与均衡排序规则（放入 approved，共 6~8 条，按热度与大众关注度 score 降序）：\n"
        "1. 面向大众通用用户，必须保持领域均衡：涵盖民生消费/出行新规/经济趋势（2~3 条）、数码科技/AI/新能源（1~2 条）、体育赛事/校园考试/文旅生活（2~3 条）；不要全部选程序员技术文章；\n"
        "2. 将词条润色为自然简洁、一看就想点开搜的热搜短语（5~15 字，不带引号/感叹号/前缀），标注 tag（仅限 热点、科技、生活、体育、AI 之一，仅后台记录用）和 score（70~99 整数）。\n"
        '严格返回 JSON 格式：{"approved":[{"query":"...","tag":"热点","score":95,"source":"..."}],"rejected":[{"title":"...","reason":"..."}]}'
    )

    payload = json.dumps({
        "model": AUDIT_MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"候选词条列表：\n{numbered}"},
        ],
        "stream": False,
        "temperature": 0.12,
        "max_tokens": 1200,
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
        q = re.sub(r"[\r\n\"'“”‘’!！]+", "", str(row.get("query") or "")).strip()[:24]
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
