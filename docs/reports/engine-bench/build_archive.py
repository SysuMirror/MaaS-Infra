#!/usr/bin/env python3
"""Rebuild the machine-readable engine benchmark archive from raw/*.

Outputs:
  releases.csv
  metrics_long.csv
  compare_20261215_dec_vs_opt.csv / .md
  compare_20261215_p7_vs_dec.csv / .md
  manifest.json

The raw/* JSON files are copied verbatim from the benchmark artifacts; keep
this script's schema stable so time-series charts can be generated across
future releases.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"

RELEASES = [
    {
        "release_id": "qwen4-opt-p7",
        "release": "qwen4-opt-p7",
        "kind": "production",
        "date_cst": "2026-12-15",
        "engine_version": "legacy-0.1.61-sha.091df444",
        "strata_sha256": "091df4445706ea496a0883f6b7c4f5d52955fa1f5aa42bbf580111706be5d754",
        "git_sha": "c9db8e20e",
        "branch": "feat/layer-split-concurrent-admit",
        "profile_batch": 6,
        "profile_batch_groups": 3,
        "profile_cache_mib": 16384,
        "profile_cache_slots": 32,
        "profile_cache_min_tokens": 512,
        "notes": "基线 p7；清零流量 clean_old（2026-12-15 21:15-21:21 CST）。",
    },
    {
        "release_id": "qwen4-dec-d0f75a3f6",
        "release": "qwen4-dec-d0f75a3f6",
        "kind": "production",
        "date_cst": "2026-12-15",
        "engine_version": "strata-qwen4-0.1.61-sha.d268a3b1",
        "strata_sha256": "d268a3b11b502541e07e46369fee05a3728e634762fe9734399166baf54672e6",
        "git_sha": "5fc95f5ea",
        "branch": "feat/decouple-serve-engine",
        "profile_batch": 6,
        "profile_batch_groups": 3,
        "profile_cache_mib": 16384,
        "profile_cache_slots": 32,
        "profile_cache_min_tokens": 512,
        "notes": "解耦基线；清零流量 clean_new（21:26-21:32 CST），之后保持该引擎二进制+新 profile 做 A/B。git_sha 为 Sakjijdidji55 身份重写后的提交；旧提交 d0f75a3f6 保留在 tag orig-engine-decouple-opt-20261215 历史中（树相同）。",
    },
    {
        "release_id": "ab_qwen4-dec-d0f75a3f6_newprofile",
        "release": "qwen4-dec-d0f75a3f6+newprofile",
        "kind": "ab_variant",
        "date_cst": "2026-12-15",
        "engine_version": "strata-qwen4-0.1.61-sha.d268a3b1",
        "strata_sha256": "d268a3b11b502541e07e46369fee05a3728e634762fe9734399166baf54672e6",
        "git_sha": "5fc95f5ea",
        "branch": "feat/decouple-serve-engine",
        "profile_batch": 8,
        "profile_batch_groups": 4,
        "profile_cache_mib": 32768,
        "profile_cache_slots": 64,
        "profile_cache_min_tokens": 1024,
        "notes": "非独立生产 release：旧引擎二进制（身份重写前 d0f75a3f6，现 5fc95f5ea）+ 优化后 profile（22:44-22:46 CST），用于隔离引擎改动与配置改动。",
    },
    {
        "release_id": "qwen4-opt-kvpreempt-20261215",
        "release": "qwen4-opt-kvpreempt-20261215",
        "kind": "production",
        "date_cst": "2026-12-15",
        "engine_version": "strata-qwen4-0.1.61-sha.9c867f2b",
        "strata_sha256": "9c867f2b240b037c3bad6ab205c21cb7cd9cbaa24736a4db091665b2cb0ad577",
        "git_sha": "40279723d",
        "branch": "feat/decouple-serve-engine",
        "profile_batch": 8,
        "profile_batch_groups": 4,
        "profile_cache_mib": 32768,
        "profile_cache_slots": 64,
        "profile_cache_min_tokens": 1024,
        "notes": "BYIELD 抢占 + KV checkpoint merge 修复 + 8 槽/4 组 + cache 32GiB/64 槽/min1024；22:49 CST 切换生产。git_sha 为 Sakjijdidji55 身份重写后的提交；旧提交 6f5cbfe5a 保留 tag orig-engine-decouple-opt-20261215（树相同）。",
    },
]
META = {r["release_id"]: r for r in RELEASES}

METRIC_FIELDS = [
    "release_id", "release", "kind", "date_cst", "engine_version", "strata_sha256",
    "git_sha", "benchmark", "series", "metric", "aggregation", "x_name", "x_value",
    "x_value_num", "value", "unit", "source_file", "notes",
]
rows: list[dict] = []


def _clean_value(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return round(v, 6)
    return v


def add(rid: str, benchmark: str, series: str, metric: str, value, unit: str,
        source: str, aggregation: str = "value", x_name: str = "", x_value="",
        notes: str = "") -> None:
    value = _clean_value(value)
    if value is None:
        return
    m = META[rid]
    x_num = ""
    if x_value != "" and x_value is not None:
        try:
            x_num = float(x_value)
            if x_num.is_integer():
                x_num = int(x_num)
        except (TypeError, ValueError):
            pass
    rows.append({
        "release_id": rid,
        "release": m["release"],
        "kind": m["kind"],
        "date_cst": m["date_cst"],
        "engine_version": m["engine_version"],
        "strata_sha256": m["strata_sha256"],
        "git_sha": m["git_sha"],
        "benchmark": benchmark,
        "series": series,
        "metric": metric,
        "aggregation": aggregation,
        "x_name": x_name,
        "x_value": x_value,
        "x_value_num": x_num,
        "value": value,
        "unit": unit,
        "source_file": source,
        "notes": notes,
    })


def load(rid: str, fname: str):
    p = RAW / rid / fname
    if not p.exists():
        return None
    with p.open() as f:
        return json.load(f)


def median(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


def extract_suite(rid: str) -> None:
    """Extract the common prod_bench JSON files (when present)."""
    src = lambda f: f"raw/{rid}/{f}"

    d = load(rid, "solo.json")
    if d:
        s = d["summary"]
        for stat in ("min", "median", "max"):
            add(rid, "solo", "solo_320tok", "ttft_s", s["ttft_s"].get(stat), "s", src("solo.json"), stat)
            add(rid, "solo", "solo_320tok", "decode_tok_s_engine", s["decode_tok_s_engine"].get(stat), "tok/s", src("solo.json"), stat)
        add(rid, "solo", "solo_320tok", "decode_tok_s_client", s["decode_tok_s_client"].get("median"), "tok/s", src("solo.json"), "median")
        for r in d.get("rows", []):
            rep = r.get("repeat")
            add(rid, "solo", "solo_320tok", "ttft_s", r.get("ttft_s"), "s", src("solo.json"), "sample", "repeat", rep)
            add(rid, "solo", "solo_320tok", "decode_tok_s_engine", r.get("engine_predicted_tok_s"), "tok/s", src("solo.json"), "sample", "repeat", rep)
            if r.get("draft_n"):
                add(rid, "solo", "solo_320tok", "draft_accept_ratio", r["draft_accepted"] / r["draft_n"], "ratio", src("solo.json"), "sample", "repeat", rep)

    d = load(rid, "quality.json")
    if d:
        add(rid, "quality", "golden_6", "rules_passed", d.get("rules_passed"), "count", src("quality.json"), "count")
        add(rid, "quality", "golden_6", "exact_matches", d.get("exact_matches"), "count", src("quality.json"), "count")
        add(rid, "quality", "golden_6", "total", d.get("total"), "count", src("quality.json"), "count")
        for r in d.get("rows", []):
            pid = r.get("id")
            add(rid, "quality", "golden_6", "rule_ok", r.get("rule_ok"), "bool", src("quality.json"), "sample", "prompt", pid)
            add(rid, "quality", "golden_6", "exact_match", r.get("exact_match"), "bool", src("quality.json"), "sample", "prompt", pid)
            add(rid, "quality", "golden_6", "ttft_s", r.get("ttft_s"), "s", src("quality.json"), "sample", "prompt", pid)

    d = load(rid, "concurrency.json")
    if d:
        for st in d.get("stages", []):
            n = st.get("concurrency")
            for metric, key, unit in (
                ("agg_tok_s", "agg_completion_tok_s", "tok/s"),
                ("per_req_tok_s_avg", "per_req_decode_tok_s_avg", "tok/s"),
                ("per_req_tok_s_min", "per_req_decode_tok_s_min", "tok/s"),
                ("ttft_p50_s", "ttft_p50_s", "s"),
                ("ttft_p95_s", "ttft_p95_s", "s"),
                ("wall_s", "wall_s", "s"),
                ("errors", "errors", "count"),
                ("ok", "ok", "count"),
            ):
                add(rid, "concurrency_160tok", "160tok_concurrency", metric, st.get(key), unit,
                    src("concurrency.json"), "value", "concurrency", n)

    d = load(rid, "long.json")
    if d:
        for t in d.get("tiers", []):
            k = t.get("tier_k")
            for metric, key, unit in (
                ("long_ttft_s", "ttft_s", "s"),
                ("long_wall_s", "wall_s", "s"),
                ("needle_pass", "needle_pass", "bool"),
                ("prompt_tokens", "prompt_tokens", "tokens"),
                ("cached_tokens", "cached_tokens", "tokens"),
                ("prefill_tok_s_client", "prefill_tok_s_client", "tok/s"),
                ("decode_tok_s_client", "decode_tok_s_client", "tok/s"),
                ("tier_wall_s", "tier_wall_s", "s"),
            ):
                add(rid, "long_context", "long_context", metric, t.get(key), unit,
                    src("long.json"), "value", "tier_k", k)
            for i, s in enumerate(t.get("concurrent_short", [])):
                add(rid, "long_context", "long_short_requests", f"short{i}_ttft_s", s.get("ttft_s"), "s",
                    src("long.json"), "sample", "tier_k", k, f"short_idx={i}")
                add(rid, "long_context", "long_short_requests", f"short{i}_ok", s.get("ok"), "bool",
                    src("long.json"), "sample", "tier_k", k, f"short_idx={i}")
            pr = t.get("prefix_cache_repeat")
            if isinstance(pr, dict):
                add(rid, "long_context", "prefix_cache_repeat", "ttft_s", pr.get("ttft_s"), "s",
                    src("long.json"), "value", "tier_k", k)
                add(rid, "long_context", "prefix_cache_repeat", "cached_tokens", pr.get("cached_tokens"), "tokens",
                    src("long.json"), "value", "tier_k", k)
                add(rid, "long_context", "prefix_cache_repeat", "needle_pass", pr.get("needle_pass"), "bool",
                    src("long.json"), "value", "tier_k", k)
            probe = t.get("decode_probe_during_long")
            if isinstance(probe, dict):
                add(rid, "long_context", "long_decode_probe", "ttft_s", probe.get("ttft_s"), "s",
                    src("long.json"), "value", "tier_k", k)
                add(rid, "long_context", "long_decode_probe", "decode_tok_s_engine", probe.get("engine_predicted_tok_s"), "tok/s",
                    src("long.json"), "value", "tier_k", k)
                add(rid, "long_context", "long_decode_probe", "decode_tok_s_client", probe.get("client_decode_tok_s"), "tok/s",
                    src("long.json"), "value", "tier_k", k)
            mem = t.get("mem_avail_gib")
            if isinstance(mem, dict):
                for stat in ("before", "min", "after", "settled"):
                    add(rid, "long_context", "long_memory", "mem_avail_gib", mem.get(stat), "GiB",
                        src("long.json"), stat, "tier_k", k)
            vram = t.get("vram_free_mib")
            if isinstance(vram, dict):
                for phase in ("before", "after"):
                    for gi, free in enumerate(vram.get(phase, []) or []):
                        add(rid, "long_context", "long_memory", "vram_free_mib", free, "MiB",
                            src("long.json"), phase, "tier_k", k, f"gpu_index_local={gi}")

    d = load(rid, "long_decode.json")
    if d:
        for t in d.get("tiers", []):
            k = t.get("tier_k")
            for metric, key, unit in (
                ("ttft_s", "ttft_s", "s"),
                ("decode_tok_s_engine", "engine_decode_tok_s", "tok/s"),
                ("decode_tok_s_client", "client_decode_tok_s", "tok/s"),
                ("prefill_tok_s_engine", "engine_prefill_tok_s", "tok/s"),
                ("wall_s", "wall_s", "s"),
            ):
                add(rid, "long_decode", "long_decode_180tok", metric, t.get(key), unit,
                    src("long_decode.json"), "value", "tier_k", k)

    d = load(rid, "concurrent_long.json")
    if d:
        add(rid, "concurrent_long", "2x32k_concurrent_needle", "wall_s", d.get("wall_s"), "s", src("concurrent_long.json"))
        for rk in ("req1", "req2"):
            req = d.get(rk) or {}
            add(rid, "concurrent_long", "2x32k_concurrent_needle", f"{rk}_ttft_s", req.get("ttft_s"), "s", src("concurrent_long.json"))
            add(rid, "concurrent_long", "2x32k_concurrent_needle", f"{rk}_needle_pass", req.get("needle_pass"), "bool", src("concurrent_long.json"))
        mem = d.get("mem_avail_gib") or {}
        for k in ("before", "after"):
            add(rid, "concurrent_long", "2x32k_concurrent_needle", f"mem_avail_{k}_gib", mem.get(k), "GiB", src("concurrent_long.json"))

    d = load(rid, "mixed.json")
    if d:
        add(rid, "mixed", "mixed_4k_2short", "wall_s", d.get("wall_s"), "s", src("mixed.json"))
        add(rid, "mixed", "mixed_4k_2short", "long_ttft_s", (d.get("long") or {}).get("ttft_s"), "s", src("mixed.json"))
        add(rid, "mixed", "mixed_4k_2short", "short1_ttft_s", (d.get("short1") or {}).get("ttft_s"), "s", src("mixed.json"))
        add(rid, "mixed", "mixed_4k_2short", "short2_ttft_s", (d.get("short2") or {}).get("ttft_s"), "s", src("mixed.json"))


def extract_decode(rid: str, fname: str = "decode_512tok.json") -> None:
    d = load(rid, fname)
    if not d:
        return
    src = f"raw/{rid}/{fname}"
    for l in d.get("levels", []):
        n = l.get("concurrency")
        for metric, key, unit in (
            ("agg_tok_s", "agg_completion_tok_s", "tok/s"),
            ("per_req_tok_s_avg", "per_req_decode_tok_s_avg", "tok/s"),
            ("per_req_tok_s_min", "per_req_decode_tok_s_min", "tok/s"),
            ("ttft_p50_s", "ttft_p50_s", "s"),
            ("ttft_p95_s", "ttft_p95_s", "s"),
            ("wall_s", "wall_s", "s"),
            ("errors", "errors", "count"),
            ("ok", "ok", "count"),
        ):
            add(rid, "decode_steady", "512tok", metric, l.get(key), unit, src, "value", "concurrency", n)


def extract_preempt(rid: str, fname: str = "preempt.json") -> None:
    d = load(rid, fname)
    if not d:
        return
    src = f"raw/{rid}/{fname}"
    for c in d.get("cases", []):
        case = f"{c.get('name')}_{c.get('tier_k')}K"
        lng = c.get("long") or {}
        add(rid, "preempt", "preempt_long", "long_ttft_s", lng.get("ttft_s"), "s", src, "value", "case", case)
        add(rid, "preempt", "preempt_long", "long_wall_s", lng.get("wall_s"), "s", src, "value", "case", case)
        add(rid, "preempt", "preempt_long", "needle_pass", lng.get("needle_pass"), "bool", src, "value", "case", case)
        add(rid, "preempt", "preempt_long", "prompt_tokens", lng.get("prompt_tokens"), "tokens", src, "value", "case", case)
        for i, s in enumerate(c.get("shorts", [])):
            add(rid, "preempt", "preempt_shorts", "short_ttft_s", s.get("ttft_s"), "s", src, "sample", "case", f"{case}:short{i}", f"short_idx={i}")
            add(rid, "preempt", "preempt_shorts", "launched_after_long_s", s.get("launched_after_long_s"), "s", src, "sample", "case", f"{case}:short{i}", f"short_idx={i}")
            add(rid, "preempt", "preempt_shorts", "correct", s.get("correct"), "bool", src, "sample", "case", f"{case}:short{i}", f"short_idx={i}")


def extract_cache(rid: str, fname: str = "cache_full.json") -> None:
    d = load(rid, fname)
    if not d:
        return
    src = f"raw/{rid}/{fname}"
    turns = d.get("turns") or []
    if turns:
        for t in turns:
            idx = t.get("idx")
            add(rid, "cache", "cache_turns", "ttft_s", t.get("ttft_s"), "s", src, "sample", "turn_idx", idx)
            add(rid, "cache", "cache_turns", "cached_tokens", t.get("cached_tokens"), "tokens", src, "sample", "turn_idx", idx)
            add(rid, "cache", "cache_turns", "prompt_tokens", t.get("prompt_tokens"), "tokens", src, "sample", "turn_idx", idx)
            add(rid, "cache", "cache_turns", "ok", t.get("ok"), "bool", src, "sample", "turn_idx", idx)
        tts = [t["ttft_s"] for t in turns if isinstance(t.get("ttft_s"), (int, float))]
        add(rid, "cache", "cache_turns_summary", "turns_ok", sum(1 for t in turns if t.get("ok")), "count", src, "count")
        add(rid, "cache", "cache_turns_summary", "turns_total", len(turns), "count", src, "count")
        for stat, v in (("min", min(tts) if tts else None), ("median", median(tts)), ("max", max(tts) if tts else None)):
            add(rid, "cache", "cache_turns_summary", "ttft_s", v, "s", src, stat)
        add(rid, "cache", "cache_turns_summary", "cached_tokens_max", max((t.get("cached_tokens") or 0) for t in turns), "tokens", src, "max")

    revisits = d.get("revisits") or []
    if revisits:
        for r in revisits:
            idx = r.get("idx")
            add(rid, "cache", "cache_revisits", "ttft_s", r.get("ttft_s"), "s", src, "sample", "revisit_idx", idx)
            add(rid, "cache", "cache_revisits", "cached_tokens", r.get("cached_tokens"), "tokens", src, "sample", "revisit_idx", idx)
            add(rid, "cache", "cache_revisits", "prompt_tokens", r.get("prompt_tokens"), "tokens", src, "sample", "revisit_idx", idx)
        rtt = [r["ttft_s"] for r in revisits if isinstance(r.get("ttft_s"), (int, float))]
        for stat, v in (("min", min(rtt) if rtt else None), ("median", median(rtt)), ("max", max(rtt) if rtt else None)):
            add(rid, "cache", "cache_revisits_summary", "ttft_s", v, "s", src, stat)
        rc = [r.get("cached_tokens") or 0 for r in revisits]
        add(rid, "cache", "cache_revisits_summary", "cached_tokens_min", min(rc) if rc else None, "tokens", src, "min")
        add(rid, "cache", "cache_revisits_summary", "cached_tokens_max", max(rc) if rc else None, "tokens", src, "max")

    for s in d.get("siblings") or []:
        idx = s.get("idx")
        add(rid, "cache", "cache_siblings_9401tok", "ttft_s", s.get("ttft_s"), "s", src, "sample", "sibling_idx", idx)
        add(rid, "cache", "cache_siblings_9401tok", "cached_tokens", s.get("cached_tokens"), "tokens", src, "sample", "sibling_idx", idx)
        add(rid, "cache", "cache_siblings_9401tok", "prompt_tokens", s.get("prompt_tokens"), "tokens", src, "sample", "sibling_idx", idx)
        add(rid, "cache", "cache_siblings_9401tok", "correct", s.get("correct"), "bool", src, "sample", "sibling_idx", idx)
    sib = d.get("siblings") or []
    stt = [s["ttft_s"] for s in sib if isinstance(s.get("ttft_s"), (int, float))]
    sc = [s.get("cached_tokens") or 0 for s in sib]
    if stt:
        add(rid, "cache", "cache_siblings_summary", "ttft_s", median(stt), "s", src, "median")
        add(rid, "cache", "cache_siblings_summary", "cached_tokens_min", min(sc), "tokens", src, "min")
        add(rid, "cache", "cache_siblings_summary", "cached_tokens_max", max(sc), "tokens", src, "max")

    log = d.get("cache_log") or {}
    for k in ("parked", "restored", "borrowed", "skip", "evictions_max", "parked_bytes_max"):
        unit = "bytes" if k == "parked_bytes_max" else "count"
        add(rid, "cache", "cache_log", k, log.get(k), unit, src)
    add(rid, "cache", "cache_memory", "mem_avail_gib", d.get("mem_avail_gib"), "GiB", src)
    for gi, free in enumerate(d.get("vram_free_mib") or []):
        add(rid, "cache", "cache_memory", "vram_free_mib", free, "MiB", src, "after", "gpu_index_local", gi)


def extract_siblings(rid: str, fname: str = "cache_siblings.json") -> None:
    d = load(rid, fname)
    if not d:
        return
    src = f"raw/{rid}/{fname}"
    sib = d.get("siblings") or []
    for s in sib:
        idx = s.get("idx")
        add(rid, "cache", "cache_siblings_9401tok", "ttft_s", s.get("ttft_s"), "s", src, "sample", "sibling_idx", idx)
        add(rid, "cache", "cache_siblings_9401tok", "cached_tokens", s.get("cached_tokens"), "tokens", src, "sample", "sibling_idx", idx)
        add(rid, "cache", "cache_siblings_9401tok", "prompt_tokens", s.get("prompt_tokens"), "tokens", src, "sample", "sibling_idx", idx)
        add(rid, "cache", "cache_siblings_9401tok", "correct", s.get("correct"), "bool", src, "sample", "sibling_idx", idx)
    stt = [s["ttft_s"] for s in sib if isinstance(s.get("ttft_s"), (int, float))]
    sc = [s.get("cached_tokens") or 0 for s in sib]
    if stt:
        add(rid, "cache", "cache_siblings_summary", "ttft_s", median(stt), "s", src, "median")
        add(rid, "cache", "cache_siblings_summary", "ttft_s_min", min(stt), "s", src, "min")
        add(rid, "cache", "cache_siblings_summary", "ttft_s_max", max(stt), "s", src, "max")
        add(rid, "cache", "cache_siblings_summary", "cached_tokens_min", min(sc), "tokens", src, "min")
        add(rid, "cache", "cache_siblings_summary", "cached_tokens_max", max(sc), "tokens", src, "max")
    log = d.get("cache_log") or {}
    for k in ("parked", "restored", "borrowed", "skip", "evictions_max", "parked_bytes_max"):
        unit = "bytes" if k == "parked_bytes_max" else "count"
        add(rid, "cache", "cache_log_siblings", k, log.get(k), unit, src)
    add(rid, "cache", "cache_memory_siblings", "mem_avail_gib", d.get("mem_avail_gib"), "GiB", src)
    for gi, free in enumerate(d.get("vram_free_mib") or []):
        add(rid, "cache", "cache_memory_siblings", "vram_free_mib", free, "MiB", src, "after", "gpu_index_local", gi)


def extract_contract(rid: str, fname: str = "verify_contract.log") -> None:
    p = RAW / rid / fname
    if not p.exists():
        return
    text = p.read_text(errors="replace")
    m = re.search(r"SUMMARY:\s*(\d+)\s+passed,\s*(\d+)\s+failed", text)
    if m:
        add(rid, "contract", "verify_contract", "passed", int(m.group(1)), "count", f"raw/{rid}/{fname}")
        add(rid, "contract", "verify_contract", "failed", int(m.group(2)), "count", f"raw/{rid}/{fname}")


def build_metrics() -> None:
    for rid in ("qwen4-opt-p7", "qwen4-dec-d0f75a3f6"):
        extract_suite(rid)
        extract_contract(rid)
    extract_suite("qwen4-opt-kvpreempt-20261215")
    extract_decode("qwen4-opt-kvpreempt-20261215")
    extract_preempt("qwen4-opt-kvpreempt-20261215")
    extract_siblings("qwen4-opt-kvpreempt-20261215")
    extract_contract("qwen4-opt-kvpreempt-20261215")
    extract_decode("ab_qwen4-dec-d0f75a3f6_newprofile")
    extract_preempt("ab_qwen4-dec-d0f75a3f6_newprofile")
    extract_cache("ab_qwen4-dec-d0f75a3f6_newprofile")


def write_csv(path: Path, fields: list[str], data: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in data:
            w.writerow({k: row.get(k, "") for k in fields})


def find(rid, benchmark, series, metric, aggregation="value", x_name="", x_value=None):
    for r in rows:
        if (r["release_id"], r["benchmark"], r["series"], r["metric"], r["aggregation"]) != (rid, benchmark, series, metric, aggregation):
            continue
        if x_name and r["x_name"] != x_name:
            continue
        if x_value is not None and str(r["x_value"]) != str(x_value):
            continue
        return r["value"]
    return None


def pct_delta(old, new):
    if old is None or new is None or old == 0:
        return None
    return round((new - old) / old * 100.0, 2)


def write_compare(path_csv: Path, path_md: Path, title: str, specs: list[dict]) -> None:
    fields = [
        "metric_id", "metric_label", "unit",
        "left_release_id", "left_release", "left_engine_version", "left_value",
        "right_release_id", "right_release", "right_engine_version", "right_value",
        "delta_abs", "delta_pct", "notes",
    ]
    out = []
    for sp in specs:
        lrid = sp.get("left_release_id")
        rrid = sp.get("right_release_id")
        lval = sp.get("left_value")
        rval = sp.get("right_value")
        if "left_lookup" in sp and lrid:
            lval = find(lrid, *sp["left_lookup"])
        if "right_lookup" in sp and rrid:
            rval = find(rrid, *sp["right_lookup"])
        delta_abs = None
        if isinstance(lval, (int, float)) and isinstance(rval, (int, float)):
            delta_abs = round(rval - lval, 6)
        out.append({
            "metric_id": sp["metric_id"],
            "metric_label": sp["metric_label"],
            "unit": sp.get("unit", ""),
            "left_release_id": lrid or "",
            "left_release": (META.get(lrid) or {}).get("release", lrid or ""),
            "left_engine_version": (META.get(lrid) or {}).get("engine_version", ""),
            "left_value": "" if lval is None else lval,
            "right_release_id": rrid or "",
            "right_release": (META.get(rrid) or {}).get("release", rrid or ""),
            "right_engine_version": (META.get(rrid) or {}).get("engine_version", ""),
            "right_value": "" if rval is None else rval,
            "delta_abs": "" if delta_abs is None else delta_abs,
            "delta_pct": "" if pct_delta(lval, rval) is None else pct_delta(lval, rval),
            "notes": sp.get("notes", ""),
        })
    write_csv(path_csv, fields, out)

    def fmt(v):
        if v == "" or v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.4g}" if abs(v) < 1000 else f"{v:,.2f}"
        return str(v)

    left_ids = []
    right_ids = []
    for r in out:
        if r["left_release_id"] and r["left_release_id"] not in left_ids:
            left_ids.append(r["left_release_id"])
        if r["right_release_id"] and r["right_release_id"] not in right_ids:
            right_ids.append(r["right_release_id"])
    lines = [f"# {title}", "",
             "自动生成自 `metrics_long.csv` / `raw/`；完整数据、逐条样本与原始 JSON 见同目录 CSV 和 `raw/`。",
             f"左侧版本：{', '.join('`' + x + '`' for x in left_ids) or '—'}；右侧版本：{', '.join('`' + x + '`' for x in right_ids) or '—'}。"
             "逐行精确 release 见 CSV 的 `left_release_id` / `right_release_id` 列。", "",
             "| 指标 | 左侧值 | 右侧值 | 变化 | 说明 |", "|---|---:|---:|---:|---|"]
    for r in out:
        if r["left_value"] == "":
            lv = "—"
        else:
            lv = fmt(r["left_value"])
        rv = fmt(r["right_value"])
        if r["delta_pct"] != "":
            d = f"{r['delta_pct']:+.2f}%"
            if r["unit"] == "bool":
                d = f"{r['delta_abs']:+g}"
            elif r["delta_pct"] == 0:
                d = "0"
        else:
            d = "—"
        note = r["notes"]
        lines.append(f"| {r['metric_label']} (`{r['unit']}`) | {lv} | {rv} | {d} | {note} |")
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    build_metrics()
    # stable ordering: release order, benchmark, series, metric, x
    order = {r["release_id"]: i for i, r in enumerate(RELEASES)}
    rows.sort(key=lambda r: (
        order.get(r["release_id"], 99), r["benchmark"], r["series"], r["metric"],
        r["aggregation"], r["x_name"],
        (0, r["x_value_num"], "") if r["x_value_num"] != "" else (1, 0, str(r["x_value"])),
    ))

    write_csv(ROOT / "releases.csv", list(RELEASES[0].keys()), RELEASES)
    write_csv(ROOT / "metrics_long.csv", METRIC_FIELDS, rows)

    L = "qwen4-dec-d0f75a3f6"
    R = "qwen4-opt-kvpreempt-20261215"
    AB = "ab_qwen4-dec-d0f75a3f6_newprofile"
    specs = [
        dict(metric_id="solo_ttft_median_s", metric_label="Solo TTFT 中位", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("solo", "solo_320tok", "ttft_s", "median"),
             right_lookup=("solo", "solo_320tok", "ttft_s", "median"), notes="320-token 输出，3 次中位；清零流量"),
        dict(metric_id="solo_decode_engine_median_tok_s", metric_label="Solo decode 引擎吞吐中位", unit="tok/s",
             left_release_id=L, right_release_id=R,
             left_lookup=("solo", "solo_320tok", "decode_tok_s_engine", "median"),
             right_lookup=("solo", "solo_320tok", "decode_tok_s_engine", "median"), notes="实测 320 输出 token，3 次中位"),
        dict(metric_id="steady_decode_512tok_n8_agg_tok_s", metric_label="稳态并发 decode n=8 聚合吞吐（512 tok/req）", unit="tok/s",
             left_release_id=AB, right_release_id=R,
             left_lookup=("decode_steady", "512tok", "agg_tok_s", "value", "concurrency", 8),
             right_lookup=("decode_steady", "512tok", "agg_tok_s", "value", "concurrency", 8),
             notes="左侧为旧引擎二进制+新 profile（同配置 A/B）；旧生产为 6 槽。同配置 A/B 无回退；n=6→n=8 聚合 415.4→513.5 (+23.6%)"),
        dict(metric_id="long_64k_prompt_ttft_s", metric_label="长上下文 64K 自身 TTFT", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "long_context", "long_ttft_s", "value", "tier_k", 64),
             right_lookup=("long_context", "long_context", "long_ttft_s", "value", "tier_k", 64),
             notes="BYIELD 抢占续读使长请求变慢约 +0.3–1.5s"),
        dict(metric_id="long_128k_prompt_ttft_s", metric_label="长上下文 128K 自身 TTFT", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "long_context", "long_ttft_s", "value", "tier_k", 128),
             right_lookup=("long_context", "long_context", "long_ttft_s", "value", "tier_k", 128),
             notes="BYIELD 抢占续读代价"),
        dict(metric_id="long_64k_short0_ttft_s", metric_label="64K 长 prefill 期间短请求 #0 TTFT", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "long_short_requests", "short0_ttft_s", "sample", "tier_k", 64),
             right_lookup=("long_context", "long_short_requests", "short0_ttft_s", "sample", "tier_k", 64),
             notes="同 long 套件，2 个并发短请求；短答对、needle PASS"),
        dict(metric_id="long_64k_short1_ttft_s", metric_label="64K 长 prefill 期间短请求 #1 TTFT", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "long_short_requests", "short1_ttft_s", "sample", "tier_k", 64),
             right_lookup=("long_context", "long_short_requests", "short1_ttft_s", "sample", "tier_k", 64),
             notes="同 long 套件，2 个并发短请求"),
        dict(metric_id="long_128k_short0_ttft_s", metric_label="128K 长 prefill 期间短请求 #0 TTFT", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "long_short_requests", "short0_ttft_s", "sample", "tier_k", 128),
             right_lookup=("long_context", "long_short_requests", "short0_ttft_s", "sample", "tier_k", 128),
             notes="同 long 套件；短答对、needle PASS"),
        dict(metric_id="long_128k_short1_ttft_s", metric_label="128K 长 prefill 期间短请求 #1 TTFT", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "long_short_requests", "short1_ttft_s", "sample", "tier_k", 128),
             right_lookup=("long_context", "long_short_requests", "short1_ttft_s", "sample", "tier_k", 128),
             notes="同 long 套件；短答对、needle PASS"),
        dict(metric_id="needle_64k_pass", metric_label="Needle 64K PASS", unit="bool",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "long_context", "needle_pass", "value", "tier_k", 64),
             right_lookup=("long_context", "long_context", "needle_pass", "value", "tier_k", 64), notes="1=PASS"),
        dict(metric_id="needle_128k_pass", metric_label="Needle 128K PASS", unit="bool",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "long_context", "needle_pass", "value", "tier_k", 128),
             right_lookup=("long_context", "long_context", "needle_pass", "value", "tier_k", 128), notes="1=PASS"),
        dict(metric_id="preempt_solo_32k_short_ttft_s", metric_label="BYIELD 探针 solo 32K 短请求 TTFT", unit="s",
             left_release_id=None, right_release_id=R,
             right_lookup=("preempt", "preempt_shorts", "short_ttft_s", "sample", "case", "solo_32K:short0"),
             notes="短请求在长请求启动后 0.3s 到达；旧生产无此能力"),
        dict(metric_id="preempt_solo_64k_short_ttft_s", metric_label="BYIELD 探针 solo 64K 短请求 TTFT", unit="s",
             left_release_id=None, right_release_id=R,
             right_lookup=("preempt", "preempt_shorts", "short_ttft_s", "sample", "case", "solo_64K:short0"),
             notes="短请求在长请求启动后 0.3s 到达"),
        dict(metric_id="preempt_admit_32k_short_ttft_s", metric_label="BYIELD 探针 admit 32K 短请求 TTFT", unit="s",
             left_release_id=None, right_release_id=R,
             right_lookup=("preempt", "preempt_shorts", "short_ttft_s", "sample", "case", "admit_32K:short0"),
             notes="后台 900-token decode 占槽；短请求 0.3s 到达"),
        dict(metric_id="preempt_admit_64k_short_ttft_s", metric_label="BYIELD 探针 admit 64K 短请求 TTFT", unit="s",
             left_release_id=None, right_release_id=R,
             right_lookup=("preempt", "preempt_shorts", "short_ttft_s", "sample", "case", "admit_64K:short0"),
             notes="后台 900-token decode 占槽；短请求 0.3s 到达"),
        dict(metric_id="preempt_burst_64k_short0_ttft_s", metric_label="BYIELD 探针 burst 64K 短请求 #0 TTFT", unit="s",
             left_release_id=None, right_release_id=R,
             right_lookup=("preempt", "preempt_shorts", "short_ttft_s", "sample", "case", "burst_64K:short0"),
             notes="3 个短请求并发；其余见 metrics_long.csv"),
        dict(metric_id="cache_siblings_9401tok_ttft_median_s", metric_label="9401-token 共享前缀兄弟会话 TTFT 中位", unit="s",
             left_release_id=AB, right_release_id=R,
             left_lookup=("cache", "cache_siblings_summary", "ttft_s", "median"),
             right_lookup=("cache", "cache_siblings_summary", "ttft_s", "median"),
             notes="左侧旧引擎+同样新 profile（cache_full.json）；修复后热命中 9396 tokens"),
        dict(metric_id="cache_siblings_9401tok_cached_tokens", metric_label="9401-token 兄弟会话命中 cached_tokens", unit="tokens",
             left_release_id=AB, right_release_id=R,
             left_lookup=("cache", "cache_siblings_9401tok", "cached_tokens", "sample", "sibling_idx", 1),
             right_lookup=("cache", "cache_siblings_9401tok", "cached_tokens", "sample", "sibling_idx", 1),
             notes="左：第 1 个兄弟（修复前）0；右：修复后热命中 9396（首次也命中 9371）"),
        dict(metric_id="prefix_repeat_64k_ttft_s", metric_label="64K 重复请求 TTFT（long 套件内）", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "prefix_cache_repeat", "ttft_s", "value", "tier_k", 64),
             right_lookup=("long_context", "prefix_cache_repeat", "ttft_s", "value", "tier_k", 64),
             notes="紧接长请求；新配置被前一会话同步 park（1.11s）计入 prompt_ms；独立重复探针 0.062s"),
        dict(metric_id="prefix_repeat_128k_ttft_s", metric_label="128K 重复请求 TTFT（long 套件内）", unit="s",
             left_release_id=L, right_release_id=R,
             left_lookup=("long_context", "prefix_cache_repeat", "ttft_s", "value", "tier_k", 128),
             right_lookup=("long_context", "prefix_cache_repeat", "ttft_s", "value", "tier_k", 128),
             notes="紧接长请求；切换会话同步 park 计入 prompt_ms"),
        dict(metric_id="golden_rules_passed", metric_label="Golden 6 条规则通过", unit="count",
             left_release_id=L, right_release_id=R,
             left_lookup=("quality", "golden_6", "rules_passed", "count"),
             right_lookup=("quality", "golden_6", "rules_passed", "count"), notes="总 6 条，thinking off，greedy"),
        dict(metric_id="golden_exact_matches", metric_label="Golden 6 条逐字一致", unit="count",
             left_release_id=L, right_release_id=R,
             left_lookup=("quality", "golden_6", "exact_matches", "count"),
             right_lookup=("quality", "golden_6", "exact_matches", "count"), notes="数学 128-token 截断，与 golden 原规则一致"),
        dict(metric_id="contract_passed", metric_label="verify_contract 通过项", unit="count",
             left_release_id=L, right_release_id=R,
             left_lookup=("contract", "verify_contract", "passed", "value"),
             right_lookup=("contract", "verify_contract", "passed", "value"),
             notes="两版均 20 passed / 0 failed"),
        dict(metric_id="newprofile_cache_retention_44turns_ok", metric_label="新 profile 验证：44 个 ~3.25K 会话保留成功数（0 evictions）", unit="count",
             left_release_id=L, right_release_id=AB,
             right_lookup=("cache", "cache_turns_summary", "turns_ok", "count"),
             notes="仅新 profile（32GiB/64 槽）下测（旧二进制+新 profile cache_full.json）；旧 profile 未做同规模复测，故左侧留空"),
    ]
    write_compare(ROOT / "compare_20261215_dec_vs_opt.csv", ROOT / "compare_20261215_dec_vs_opt.md",
                  "引擎对比存档 2026-12-15：qwen4-dec-d0f75a3f6 → qwen4-opt-kvpreempt-20261215", specs)

    P = "qwen4-opt-p7"
    specs2 = [
        dict(metric_id="solo_ttft_median_s", metric_label="Solo TTFT 中位", unit="s",
             left_release_id=P, right_release_id=L,
             left_lookup=("solo", "solo_320tok", "ttft_s", "median"),
             right_lookup=("solo", "solo_320tok", "ttft_s", "median"), notes="320-token 输出，3 次中位；清零流量"),
        dict(metric_id="solo_decode_engine_median_tok_s", metric_label="Solo decode 引擎吞吐中位", unit="tok/s",
             left_release_id=P, right_release_id=L,
             left_lookup=("solo", "solo_320tok", "decode_tok_s_engine", "median"),
             right_lookup=("solo", "solo_320tok", "decode_tok_s_engine", "median"), notes="解耦改动无性能回退"),
        dict(metric_id="golden_rules_passed", metric_label="Golden 6 条规则通过", unit="count",
             left_release_id=P, right_release_id=L,
             left_lookup=("quality", "golden_6", "rules_passed", "count"),
             right_lookup=("quality", "golden_6", "rules_passed", "count"), notes="总 6 条，thinking off，greedy"),
        dict(metric_id="golden_exact_matches", metric_label="Golden 6 条逐字一致", unit="count",
             left_release_id=P, right_release_id=L,
             left_lookup=("quality", "golden_6", "exact_matches", "count"),
             right_lookup=("quality", "golden_6", "exact_matches", "count"), notes="两版输出逐条 sample 一致"),
        dict(metric_id="needle_64k_pass", metric_label="Needle 64K PASS", unit="bool",
             left_release_id=P, right_release_id=L,
             left_lookup=("long_context", "long_context", "needle_pass", "value", "tier_k", 64),
             right_lookup=("long_context", "long_context", "needle_pass", "value", "tier_k", 64), notes="1=PASS"),
        dict(metric_id="needle_128k_pass", metric_label="Needle 128K PASS", unit="bool",
             left_release_id=P, right_release_id=L,
             left_lookup=("long_context", "long_context", "needle_pass", "value", "tier_k", 128),
             right_lookup=("long_context", "long_context", "needle_pass", "value", "tier_k", 128), notes="1=PASS"),
        dict(metric_id="long_64k_prompt_ttft_s", metric_label="长上下文 64K 自身 TTFT", unit="s",
             left_release_id=P, right_release_id=L,
             left_lookup=("long_context", "long_context", "long_ttft_s", "value", "tier_k", 64),
             right_lookup=("long_context", "long_context", "long_ttft_s", "value", "tier_k", 64), notes="同配置解耦验证"),
        dict(metric_id="long_128k_prompt_ttft_s", metric_label="长上下文 128K 自身 TTFT", unit="s",
             left_release_id=P, right_release_id=L,
             left_lookup=("long_context", "long_context", "long_ttft_s", "value", "tier_k", 128),
             right_lookup=("long_context", "long_context", "long_ttft_s", "value", "tier_k", 128), notes="同配置解耦验证"),
        dict(metric_id="prefix_repeat_64k_ttft_s", metric_label="64K 重复请求 TTFT", unit="s",
             left_release_id=P, right_release_id=L,
             left_lookup=("long_context", "prefix_cache_repeat", "ttft_s", "value", "tier_k", 64),
             right_lookup=("long_context", "prefix_cache_repeat", "ttft_s", "value", "tier_k", 64), notes="基线均 ~0.15-0.18s"),
        dict(metric_id="prefix_repeat_128k_ttft_s", metric_label="128K 重复请求 TTFT", unit="s",
             left_release_id=P, right_release_id=L,
             left_lookup=("long_context", "prefix_cache_repeat", "ttft_s", "value", "tier_k", 128),
             right_lookup=("long_context", "prefix_cache_repeat", "ttft_s", "value", "tier_k", 128), notes="基线均 ~0.15-0.16s"),
    ]
    # concurrency all levels p7 vs dec
    for n in (1, 2, 4, 6, 8, 12):
        specs2.append(dict(
            metric_id=f"concurrency_160tok_n{n}_agg_tok_s",
            metric_label=f"160-token 并发 n={n} 聚合吞吐", unit="tok/s",
            left_release_id=P, right_release_id=L,
            left_lookup=("concurrency_160tok", "160tok_concurrency", "agg_tok_s", "value", "concurrency", n),
            right_lookup=("concurrency_160tok", "160tok_concurrency", "agg_tok_s", "value", "concurrency", n),
            notes="短并发阶梯波动 ±10–15%",
        ))
    write_compare(ROOT / "compare_20261215_p7_vs_dec.csv", ROOT / "compare_20261215_p7_vs_dec.md",
                  "引擎对比存档 2026-12-15：qwen4-opt-p7 → qwen4-dec-d0f75a3f6（解耦基线验证）", specs2)

    # manifest: source raw checksums + generated outputs
    manifest = {
        "generated_by": "build_archive.py",
        "generated_utc": "2026-12-15",
        "releases": [r["release_id"] for r in RELEASES],
        "raw_files": {},
        "outputs": {},
    }
    for p in sorted(RAW.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(ROOT))
            manifest["raw_files"][rel] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    for name in ("releases.csv", "metrics_long.csv", "compare_20261215_dec_vs_opt.csv",
                 "compare_20261215_dec_vs_opt.md", "compare_20261215_p7_vs_dec.csv",
                 "compare_20261215_p7_vs_dec.md"):
        p = ROOT / name
        if p.exists():
            manifest["outputs"][name] = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    # include generated outputs in manifest before hashing manifest itself
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"releases={len(RELEASES)} metric_rows={len(rows)} raw_files={len(manifest['raw_files'])}")


if __name__ == "__main__":
    main()
