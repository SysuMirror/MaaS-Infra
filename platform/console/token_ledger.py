"""All-time token ledger and per-model-era breakdown from logs/infer.db.

Single source of truth for the /infra Token 统计 page:
- counts come from engine-reported usage stored by infer_store.py (prompt/cached/completion tokens)
- backend model periods are aligned to actual deployments (known switch timestamps + lane_label)
- supports filtering by period / date range / requested model alias
"""
from __future__ import annotations

import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

HOME = Path("/home/cloud")
INFER_DB = HOME / "logs" / "infer.db"
BJ = timezone(timedelta(hours=8))

# Facts about the pod / ledger coverage (Beijing time).
POD_CREATED_AT = "2026-10-04 00:09:00"
COVERAGE_NOTE = (
    "Pod 创建于 2026-10-04 00:09（北京时间，/home/cloud 首次创建）；"
    "推理记录（infer.db）自 2026-10-16 19:22 上线，因此 token 账本覆盖 10-16 19:22 至今；"
    "此前约 12 天没有结构化 token 留档，未计入统计。"
)

DEFINITIONS = {
    "prompt_tokens": "输入 token 数（引擎 usage 实测，含缓存命中）",
    "cached_tokens": "输入中命中前缀/会话缓存的部分（prompt_tokens 的严格子集，超额按输入封顶）",
    "completion_tokens": "模型实际生成（输出）的 token 数",
    "total_tokens": "prompt_tokens + completion_tokens（总处理量）",
    "scope": "仅统计经由网关 :8080 的推理请求（infer.db，/v1/chat/completions 与 /v1/messages）；"
             "直连引擎、TTS/embedding/vision 等独立服务不计入。",
}


def _parse_local(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJ).timestamp()


# Backend model switch boundaries (Beijing time), derived from deploy logs / notes / infer.db:
#   B1 2026-12-05 11:11:09  first request labeled 'Qwen4 池' (bridge switched to Qwen4 pool)
#   B2 2026-12-12 20:58:00  first successful Uncensored (AD-IQ4_XS) request after switch
#   B3 2026-12-25 21:37:00  first successful Q8_0 request after final Q8 restart
B1 = _parse_local("2026-12-05 11:11:09")
B2 = _parse_local("2026-12-12 20:58:00")
B3 = _parse_local("2026-12-25 21:37:00")
# Hy4-Flash brief 1M trial on the fast lane (8091), 11-24 13:56 ~ 14:50 Beijing.
HY4_START = _parse_local("2026-11-24 13:56:00")
HY4_END = _parse_local("2026-11-24 14:50:00")

PERIODS: list[dict[str, Any]] = [
    {
        "id": "qwen38",
        "kind": "primary",
        "label": "Qwen3.8-Flash-Next IQ3_XXS",
        "model": "Qwen3.8-Flash-Next",
        "quant": "IQ3_XXS",
        "hardware": "GPU0+GPU1 双 lane（快道 / 普道）",
        "start": "2026-10-16 19:22:21",
        "end": "2026-12-05 11:11:09",
        "note": "推理记录上线起；引擎 0.1.38 → 0.1.59.1 并发改造（unified-slots / 并发多步 MTP）",
        "color": "#1a7cf8",
    },
    {
        "id": "qwen4_iq3",
        "kind": "primary",
        "label": "Qwen4-35B-A3B IQ3_XXS",
        "model": "Qwen4-35B-A3B",
        "quant": "IQ3_XXS",
        "hardware": "Qwen4 池 · 双卡 layer-split",
        "start": "2026-12-05 11:11:09",
        "end": "2026-12-12 20:58:00",
        "note": "12-05 11:11 网关切 Qwen4 弹性池；12-06 11:02 起对外 model=qwen4-35ba3b；contiguous KV + SharedKV",
        "color": "#0e9f6e",
    },
    {
        "id": "qwen4_unc_q4",
        "kind": "primary",
        "label": "Qwen4-35B-A3B Uncensored AD-IQ4_XS",
        "model": "Qwen4-35B-A3B Uncensored",
        "quant": "AD-IQ4_XS / IQ4_NL 重打",
        "hardware": "2 卡 → 3 卡（12-25 19:33 起）",
        "start": "2026-12-12 20:58:00",
        "end": "2026-12-25 21:37:00",
        "note": "12-12 20:58 切 Uncensored；21:16 补 pack-iq4nl；12-25 19:33 起 3-GPU Q4 split 14,28",
        "color": "#7c3aed",
    },
    {
        "id": "qwen4_unc_q8",
        "kind": "primary",
        "label": "Qwen4-35B-A3B Uncensored Q8_0",
        "model": "Qwen4-35B-A3B Uncensored",
        "quant": "Q8_0",
        "hardware": "3 卡 · split 15,29 / batch9 / groups3",
        "start": "2026-12-25 21:37:00",
        "end": None,
        "note": "40/40 层 Q8 fused、专家 100% 驻留（3 卡 10240/10240）",
        "color": "#d97706",
    },
    {
        "id": "xiaoqiu",
        "kind": "special",
        "label": "小秋 Qwen3.5-2B LoRA（并行小模型）",
        "model": "Qwen3.5-2B LoRA",
        "quant": "BF16 LoRA",
        "hardware": "独立并行通道（不替代主模型）",
        "start": "2026-11-05 15:06:29",
        "end": "2026-11-06 11:12:47",
        "note": "11-05~11-06 与 Qwen3.8 主服务并行的小模型实验通道（lane_label=xiaoqiu）",
        "color": "#0891b2",
    },
    {
        "id": "hy4",
        "kind": "special",
        "label": "Hy4-Flash SQ-96（1M 单引擎试验）",
        "model": "Hy4-Flash SQ-96",
        "quant": "Q8 KV",
        "hardware": "单引擎 8091 快道（短暂试验）",
        "start": "2026-11-24 13:56:00",
        "end": "2026-11-24 14:50:00",
        "note": "11-24 Hy4 1M+并发上机验证；当日 15:00 回滚 Qwen 双道（单序列并发=1、1M prefill≈13min）",
        "color": "#dc2626",
    },
    {
        "id": "other",
        "kind": "special",
        "label": "内部验证 / 测试 / 未归类",
        "model": "内部通道",
        "quant": "-",
        "hardware": "独立验证 lane / 异常探测",
        "start": None,
        "end": None,
        "note": "独立验证 lane 8097、错误/探测请求（无 model / 无效路由等）；不构成对外模型时期",
        "color": "#64748b",
    },
]
PERIOD_BY_ID = {p["id"]: p for p in PERIODS}
PERIOD_IDS = set(PERIOD_BY_ID)
PERIOD_ORDER = [p["id"] for p in PERIODS]


def _period_case_sql() -> str:
    return (
        "CASE "
        "WHEN COALESCE(lane_label,'') = 'xiaoqiu' THEN 'xiaoqiu' "
        "WHEN lane_label IS NULL OR lane_label IN ('strata','8092','t-dead') THEN 'other' "
        f"WHEN lane_label = '快道' AND ts >= {HY4_START!r} AND ts < {HY4_END!r} THEN 'hy4' "
        f"WHEN ts < {B1!r} THEN 'qwen38' "
        f"WHEN ts < {B2!r} THEN 'qwen4_iq3' "
        f"WHEN ts < {B3!r} THEN 'qwen4_unc_q4' "
        "ELSE 'qwen4_unc_q8' END"
    )


_CASE_SQL = _period_case_sql()


def _local_str(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(float(ts), tz=BJ).strftime("%Y-%m-%d %H:%M:%S")


def _int(v: Any) -> int:
    return int(v or 0)


def _round(v: Any, nd: int = 1) -> float | None:
    if v is None:
        return None
    return round(float(v), nd)


def _pack_stats(row: tuple[Any, ...]) -> dict[str, Any]:
    (n, completed, errors, disconnected, p, c, o, missing, avg_ttft, avg_dec, t0, t1) = row
    requests = _int(n)
    completed_i = _int(completed)
    prompt = _int(p)
    cached = _int(c)
    completion = _int(o)
    total = prompt + completion
    return {
        "requests": requests,
        "completed": completed_i,
        "errors": _int(errors),
        "disconnected": _int(disconnected),
        "success_rate_pct": round(completed_i * 100.0 / requests, 2) if requests else 0.0,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "prefix_hit_pct": round(min(100.0, cached * 100.0 / prompt), 2) if prompt else 0.0,
        "completion_tokens": completion,
        "total_tokens": total,
        "missing_token_rows": _int(missing),
        "avg_ttft_ms": _round(avg_ttft, 1),
        "avg_decode_tps": _round(avg_dec, 1),
        "first_ts": float(t0) if t0 is not None else None,
        "last_ts": float(t1) if t1 is not None else None,
        "first_at": _local_str(t0),
        "last_at": _local_str(t1),
    }


_SUMMARY_COLS = """
  COUNT(*),
  SUM(CASE WHEN state='completed' THEN 1 ELSE 0 END),
  SUM(CASE WHEN state='error' OR (http_status IS NOT NULL AND http_status >= 400) THEN 1 ELSE 0 END),
  SUM(CASE WHEN state='disconnected' THEN 1 ELSE 0 END),
  COALESCE(SUM(prompt_tokens), 0),
  COALESCE(SUM(MIN(COALESCE(cached_tokens, 0), COALESCE(prompt_tokens, 0))), 0),
  COALESCE(SUM(completion_tokens), 0),
  SUM(CASE WHEN prompt_tokens IS NULL AND completion_tokens IS NULL THEN 1 ELSE 0 END),
  AVG(CASE WHEN ttft_ms > 0 AND ttft_ms < 600000 THEN ttft_ms END),
  AVG(CASE WHEN decode_tok_s > 0 AND decode_tok_s < 2000 THEN decode_tok_s END),
  MIN(ts), MAX(ts)
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)


def _parse_day(s: str, *, end: bool = False) -> float:
    try:
        d = date.fromisoformat(str(s).strip())
    except Exception:
        raise ValueError(f"无效日期（应为 YYYY-MM-DD）：{s}")
    dt = datetime(d.year, d.month, d.day, tzinfo=BJ)
    if end:
        dt = dt + timedelta(days=1)
    return dt.timestamp()


def _build_where(period: str, date_from: str, date_to: str, model: str) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    period = (period or "").strip()
    if period and period != "all":
        if period not in PERIOD_IDS:
            raise ValueError(f"未知模型时期：{period}")
        clauses.append(f"({_CASE_SQL}) = ?")
        params.append(period)
    if date_from:
        clauses.append("ts >= ?")
        params.append(_parse_day(date_from))
    if date_to:
        clauses.append("ts < ?")
        params.append(_parse_day(date_to, end=True))
    model = (model or "").strip()
    if model and model != "all":
        clauses.append("model = ?")
        params.append(model)
    wsql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return wsql, params


def _summary(con: sqlite3.Connection, wsql: str, params: list[Any]) -> dict[str, Any]:
    row = con.execute(f"SELECT {_SUMMARY_COLS} FROM infer{wsql}", params).fetchone()
    return _pack_stats(row) if row else _pack_stats((0,) * 12)


def _period_stats(con: sqlite3.Connection, wsql: str, params: list[Any]) -> dict[str, dict[str, Any]]:
    # Need CASE expression referencing columns; wrap filtered rows in a subquery.
    where = wsql.replace(" WHERE ", " WHERE ", 1)
    sql = (
        f"SELECT period_id, COUNT(*), "
        "SUM(CASE WHEN state='completed' THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN state='error' OR (http_status IS NOT NULL AND http_status >= 400) THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN state='disconnected' THEN 1 ELSE 0 END), "
        "COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(MIN(COALESCE(cached_tokens,0), COALESCE(prompt_tokens,0))),0), COALESCE(SUM(completion_tokens),0), "
        "SUM(CASE WHEN prompt_tokens IS NULL AND completion_tokens IS NULL THEN 1 ELSE 0 END), "
        "AVG(CASE WHEN ttft_ms > 0 AND ttft_ms < 600000 THEN ttft_ms END), "
        "AVG(CASE WHEN decode_tok_s > 0 AND decode_tok_s < 2000 THEN decode_tok_s END), "
        "MIN(ts), MAX(ts) "
        f"FROM (SELECT *, ({_CASE_SQL}) AS period_id FROM infer{where}) GROUP BY period_id"
    )
    out = {pid: _pack_stats((0,) * 12) for pid in PERIOD_ORDER}
    for r in con.execute(sql, params):
        pid = r[0] if r[0] in PERIOD_BY_ID else "other"
        out[pid] = _pack_stats(tuple(r[1:]))
    return out


def _by_model(con: sqlite3.Connection, wsql: str, params: list[Any], total_tokens: int) -> list[dict[str, Any]]:
    sql = (
        "SELECT COALESCE(model, '(unknown)') AS m, COUNT(*), "
        "SUM(CASE WHEN state='completed' THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN state='error' OR (http_status IS NOT NULL AND http_status >= 400) THEN 1 ELSE 0 END), "
        "COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(MIN(COALESCE(cached_tokens,0), COALESCE(prompt_tokens,0))),0), COALESCE(SUM(completion_tokens),0) "
        f"FROM infer{wsql} GROUP BY m ORDER BY COALESCE(SUM(completion_tokens),0) DESC, COUNT(*) DESC"
    )
    rows = con.execute(sql, params).fetchall()
    out = []
    for m, n, completed, errors, p, c, o in rows:
        tot = _int(p) + _int(o)
        out.append({
            "model": m,
            "requests": _int(n),
            "completed": _int(completed),
            "errors": _int(errors),
            "prompt_tokens": _int(p),
            "cached_tokens": _int(c),
            "completion_tokens": _int(o),
            "total_tokens": tot,
            "share_of_total_pct": round(tot * 100.0 / total_tokens, 2) if total_tokens else 0.0,
        })
    return out


def _daily(con: sqlite3.Connection, wsql: str, params: list[Any], date_from: str, date_to: str) -> list[dict[str, Any]]:
    sql = (
        "SELECT strftime('%Y-%m-%d', datetime(ts+28800, 'unixepoch')) AS d, COUNT(*), "
        "SUM(CASE WHEN state='completed' THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN state='error' OR (http_status IS NOT NULL AND http_status >= 400) THEN 1 ELSE 0 END), "
        "COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(MIN(COALESCE(cached_tokens,0), COALESCE(prompt_tokens,0))),0), COALESCE(SUM(completion_tokens),0) "
        f"FROM infer{wsql} GROUP BY d ORDER BY d"
    )
    rows = con.execute(sql, params).fetchall()
    if not rows:
        return []
    data = {r[0]: r for r in rows}
    try:
        start_d = date.fromisoformat(date_from) if date_from else date.fromisoformat(min(data))
        end_d = date.fromisoformat(date_to) if date_to else date.fromisoformat(max(data))
    except ValueError:
        start_d, end_d = date.fromisoformat(min(data)), date.fromisoformat(max(data))
    if end_d < start_d:
        start_d, end_d = end_d, start_d
    out = []
    cur = start_d
    # cap at 400 days to keep payload safe
    guard = 0
    while cur <= end_d and guard < 400:
        key = cur.isoformat()
        r = data.get(key)
        p = _int(r[4]) if r else 0
        o = _int(r[6]) if r else 0
        out.append({
            "date": key,
            "requests": _int(r[1]) if r else 0,
            "completed": _int(r[2]) if r else 0,
            "errors": _int(r[3]) if r else 0,
            "prompt_tokens": p,
            "cached_tokens": _int(r[5]) if r else 0,
            "completion_tokens": o,
            "total_tokens": p + o,
        })
        cur += timedelta(days=1)
        guard += 1
    return out


_cache_lock = threading.Lock()
_cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_CACHE_TTL = 30.0
_MODELS_CACHE: dict[str, tuple[float, list[str]]] = {}
_OUTLIER_CACHE: dict[str, tuple[float, dict[str, Any] | None]] = {}
_GRAND_CACHE: dict[tuple[str, ...], tuple[float, dict[str, Any]]] = {}


def _grand_cached(con: sqlite3.Connection, key: str, now: float) -> dict[str, Any]:
    hit = _GRAND_CACHE.get((key,))
    if hit and now - hit[0] < _CACHE_TTL:
        return hit[1]
    row = con.execute(f"SELECT {_SUMMARY_COLS} FROM infer").fetchone()
    grand = _pack_stats(row) if row else _pack_stats((0,) * 12)
    _GRAND_CACHE[(key,)] = (now, grand)
    return grand


def _cached(key: tuple[Any, ...], fn) -> dict[str, Any]:
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < _CACHE_TTL:
            return hit[1]
    value = fn()
    with _cache_lock:
        _cache[key] = (now, value)
        # bound cache size
        if len(_cache) > 64:
            for k in sorted(_cache, key=lambda k: _cache[k][0])[:32]:
                _cache.pop(k, None)
    return value


def _models_list(con: sqlite3.Connection, db_key: str) -> list[str]:
    now = time.time()
    hit = _MODELS_CACHE.get(db_key)
    if hit and now - hit[0] < 120.0 and hit[1]:
        return hit[1]
    rows = con.execute(
        "SELECT DISTINCT model FROM infer WHERE model IS NOT NULL AND model != '' ORDER BY model"
    ).fetchall()
    out = [r[0] for r in rows]
    _MODELS_CACHE[db_key] = (now, out)
    return out


def _outlier(con: sqlite3.Connection, db_key: str) -> dict[str, Any] | None:
    now = time.time()
    hit = _OUTLIER_CACHE.get(db_key)
    if hit and now - hit[0] < 120.0:
        return hit[1]
    row = con.execute(
        "SELECT id, ts, model, state, prompt_tokens, completion_tokens, total_ms "
        "FROM infer WHERE completion_tokens IS NOT NULL ORDER BY completion_tokens DESC LIMIT 1"
    ).fetchone()
    out = None
    if row:
        out = {
            "id": row[0],
            "ts": float(row[1]) if row[1] is not None else None,
            "at": _local_str(row[1]),
            "model": row[2],
            "state": row[3],
            "prompt_tokens": _int(row[4]),
            "completion_tokens": _int(row[5]),
            "total_ms": _round(row[6], 1),
        }
    _OUTLIER_CACHE[db_key] = (now, out)
    return out


def get_token_ledger(
    period: str = "",
    date_from: str = "",
    date_to: str = "",
    model: str = "",
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Return unified token ledger (all-time grand total + filtered query result)."""
    db = Path(db_path) if db_path else INFER_DB
    now_ts = time.time()
    key = ("ledger", str(db), period or "", date_from or "", date_to or "", model or "")

    def _compute() -> dict[str, Any]:
        if not db.exists():
            return {"available": False, "error": "infer.db not found"}
        try:
            con = _connect(db)
        except Exception as e:
            return {"available": False, "error": str(e)}
        try:
            # Grand total (unfiltered) is always shown as "pod 至今" headline.
            grand = _grand_cached(con, key[1], now_ts)
            wsql, params = _build_where(period, date_from, date_to, model)
            filtered = bool(wsql)
            if filtered:
                summary = _summary(con, wsql, params)
                ps = _period_stats(con, wsql, params)
                for st in ps.values():
                    st["share_of_total_pct"] = round(st["total_tokens"] * 100.0 / summary["total_tokens"], 2) if summary["total_tokens"] else 0.0
                    st["share_of_completion_pct"] = round(st["completion_tokens"] * 100.0 / summary["completion_tokens"], 2) if summary["completion_tokens"] else 0.0
            else:
                summary = grand
                ps = _period_stats(con, "", [])
                for st in ps.values():
                    st["share_of_total_pct"] = round(st["total_tokens"] * 100.0 / grand["total_tokens"], 2) if grand["total_tokens"] else 0.0
                    st["share_of_completion_pct"] = round(st["completion_tokens"] * 100.0 / grand["completion_tokens"], 2) if grand["completion_tokens"] else 0.0
            periods = []
            for p in PERIODS:
                pid = p["id"]
                st = ps.get(pid) or _pack_stats((0,) * 12)
                periods.append({
                    **p,
                    "stats": st,
                })
            by_model = _by_model(con, wsql, params, summary["total_tokens"])
            daily = _daily(con, wsql, params, date_from, date_to)
            models = _models_list(con, key[1])
            outl = _outlier(con, key[1])
            notes = [
                COVERAGE_NOTE,
                "本页为全站累计消耗（历史请求求和），不是当前对话的上下文占用。",
                DEFINITIONS["scope"],
                "口径：输入=prompt_tokens（含缓存命中），缓存=cached_tokens（输入的严格子集，单条超过输入时按输入封顶），输出=completion_tokens，总计=输入+输出；token 数为引擎 usage 实测。",
                "断开/错误请求没拿到 usage 的行按 0 计入，并在 missing_token_rows 单独计数（不估算、不补数）。",
            ]
            if outl and outl.get("completion_tokens", 0) > 40000:
                notes.append(
                    f"数据提示：最大单请求输出 {outl['completion_tokens']:,} tokens（{outl.get('at')}，{outl.get('model')}，"
                    f"耗时 {round((outl.get('total_ms') or 0)/1000)}s），已如实计入总量。"
                )
            return {
                "available": True,
                "generated_at": datetime.fromtimestamp(now_ts, tz=BJ).strftime("%Y-%m-%d %H:%M:%S"),
                "coverage": {
                    "pod_created_at": POD_CREATED_AT,
                    "ledger_start": grand.get("first_at"),
                    "ledger_end": grand.get("last_at"),
                    "ledger_first_ts": grand.get("first_ts"),
                    "ledger_last_ts": grand.get("last_ts"),
                    "note": COVERAGE_NOTE,
                },
                "definitions": DEFINITIONS,
                "grand_total": grand,
                "summary": summary,
                "filters": {
                    "period": period or "",
                    "from": date_from or "",
                    "to": date_to or "",
                    "model": model or "",
                    "active": filtered,
                    "models": models,
                },
                "periods": periods,
                "by_model": by_model,
                "daily": daily,
                "outlier": outl,
                "notes": notes,
            }
        finally:
            try:
                con.close()
            except Exception:
                pass

    return _cached(key, _compute)
