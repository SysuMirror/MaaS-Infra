"""MaaS-LLM upstream router, sticky least-load balancer, dual-lane scheduler, failover & reasoning splitter.

Extracted from rag-proxy/rag_proxy.py.
"""
from __future__ import annotations
import sys as _sys
if "/home/cloud/platform" not in _sys.path: _sys.path.insert(0, "/home/cloud/platform")

import copy
import hashlib
import json
import socket
import threading
import time
import urllib.parse
from typing import Callable

from rag.window_guard import http_json
from maas.llm.backends.registry import BackendRegistry


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()


def split_reasoning_content(obj):
    """把 xiaoqiu 输出里的 <think>思考...</think> 拆到 reasoning_content。"""
    if not isinstance(obj, dict):
        return obj
    end_tag = "</" + "think>"
    start_tag = "<" + "think>"
    for ch in obj.get("choices") or []:
        m = ch.get("message") if isinstance(ch, dict) else None
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str) and end_tag in c:
            reason, ans = c.split(end_tag, 1)
            reason = reason.replace(start_tag, "").strip()
            m["reasoning_content"] = reason
            m["content"] = ans.strip()
    return obj


def stream_xiaoqiu_reasoning(handler, r, rec=None, capture_fn: Callable | None = None):
    """把 xiaoqiu 的 SSE 流按 </think> 拆成 reasoning_content / content 两种 delta。"""
    end_tag = "</" + "think>"
    handler.send_response(r.status)
    for k, v in r.headers.items():
        if k.lower() in ("transfer-encoding", "connection", "content-length"):
            continue
        handler.send_header(k, v)
    handler.send_header("Connection", "close")
    handler.end_headers()

    def emit(obj):
        handler.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
        handler.wfile.flush()

    buf = b""
    in_think = True
    while True:
        chunk = r.read1(4096)
        if not chunk:
            break
        if rec and capture_fn is not None:
            try:
                capture_fn(rec, chunk)
            except Exception:
                pass
        buf += chunk
        while b"\n\n" in buf:
            block, buf = buf.split(b"\n\n", 1)
            lines = block.split(b"\n")
            data = b"\n".join(l[5:].strip() for l in lines if l.startswith(b"data:"))
            if not data:
                handler.wfile.write(block + b"\n\n")
                handler.wfile.flush()
                continue
            if data.strip() == b"[DONE]":
                handler.wfile.write(b"data: [DONE]\n\n")
                handler.wfile.flush()
                continue
            try:
                obj = json.loads(data)
            except Exception:
                handler.wfile.write(block + b"\n\n")
                handler.wfile.flush()
                continue
            choices = obj.get("choices") or []
            extra = None
            for ch in choices:
                d = ch.get("delta") or {}
                c = d.get("content")
                if not (isinstance(c, str) and c and in_think):
                    continue
                if end_tag in c:
                    before, after = c.split(end_tag, 1)
                    d.pop("content", None)
                    if before:
                        d["reasoning_content"] = before
                    if after:
                        obj2 = copy.deepcopy(obj)
                        d2 = obj2["choices"][0]["delta"]
                        d2.pop("reasoning_content", None)
                        d2["content"] = after
                        extra = obj2
                    in_think = False
                else:
                    d["reasoning_content"] = c
                    d.pop("content", None)
            emit(obj)
            if extra is not None:
                emit(extra)
    if buf:
        handler.wfile.write(buf)
        handler.wfile.flush()


class LLMRouter:
    """Sticky least-load router, dual-lane scheduler, readiness/liveness probe, and lane poller."""

    def __init__(
        self,
        get_cfg: Callable[[], dict],
        get_api_key: Callable[[], str] = lambda: "",
        get_backend_registry: Callable[[], BackendRegistry] | None = None,
        lane_label_fn: Callable[[str], str] | None = None,
        log_fn: Callable = lambda *a: None,
        http_json_fn: Callable = http_json,
        reap_stale_fn: Callable | None = None,
        upstreams_fn: Callable[[], list[str]] | None = None,
        upstream_alive_fn: Callable[..., bool] | None = None,
        now_gmtime_fn: Callable = time.gmtime,
    ):
        self._get_cfg = get_cfg
        self._get_api_key = get_api_key
        self._get_backend_registry = get_backend_registry
        self._lane_label = lane_label_fn or (lambda u: u.rsplit(":", 1)[-1])
        self._log = log_fn
        self._http_json = http_json_fn
        self._reap_stale = reap_stale_fn
        self._upstreams_hook = upstreams_fn
        self._upstream_alive_hook = upstream_alive_fn
        self._gmtime = now_gmtime_fn

        self.sticky: dict[str, tuple[str, float]] = {}
        self.sticky_lock = threading.Lock()
        self.sticky_max = 4096

        self.lane_cache: dict[str, dict] = {}
        self.lane_lock = threading.Lock()
        self.up_ok_cache: dict[str, tuple[float, bool]] = {}

    def default_upstreams(self) -> list[str]:
        cfg = self._get_cfg()
        us = cfg.get("upstreams") or [cfg["upstream"]]
        return [str(u).rstrip("/") for u in us]

    def upstreams(self) -> list[str]:
        if self._upstreams_hook is not None:
            return self._upstreams_hook()
        return self.default_upstreams()

    def _registry(self) -> BackendRegistry:
        if self._get_backend_registry is not None:
            return self._get_backend_registry()
        return BackendRegistry.from_gateway_config(self._get_cfg())

    def default_upstream_alive(self, u: str, ttl: float = 2.0, timeout: float = 0.4) -> bool:
        """上游端口能不能连上（2 秒内复用结果，避免每个请求都探测一次）。"""
        now = time.monotonic()
        hit = self.up_ok_cache.get(u)
        if hit is not None and now - hit[0] < ttl:
            return hit[1]
        ok = False
        try:
            sp = urllib.parse.urlsplit(u)
            with socket.create_connection((sp.hostname, sp.port or 80), timeout=timeout):
                ok = True
        except OSError:
            ok = False
        self.up_ok_cache[u] = (now, ok)
        return ok

    def upstream_alive(self, u: str, ttl: float = 2.0, timeout: float = 0.4) -> bool:
        if self._upstream_alive_hook is not None:
            return self._upstream_alive_hook(u, ttl=ttl, timeout=timeout)
        return self.default_upstream_alive(u, ttl=ttl, timeout=timeout)

    def lane_ready(self, u: str) -> bool:
        """引擎就绪门：读 lane_cache 里 /v1/status.loaded。"""
        cfg = self._get_cfg()
        if not cfg.get("lane_ready_gate", True):
            return True
        with self.lane_lock:
            c = self.lane_cache.get(u)
        if not c or (time.time() - c.get("ts", 0)) > 15:
            return True
        st = c.get("status")
        if not isinstance(st, dict):
            return True
        if st.get("auto_load"):
            return True
        return bool(st.get("loaded", True))

    def upstream_ok(self, u: str) -> bool:
        return self.upstream_alive(u) and self.lane_ready(u)

    def lane_load(self, u: str) -> float:
        """道上的负载估计（lane_cache 的 live）：queued + 正在生成 1；数据过期/缺失 → 保守值 99。"""
        with self.lane_lock:
            c = self.lane_cache.get(u)
        if not c or (time.time() - c.get("ts", 0)) > 15:
            return 99.0
        st = c.get("status") or {}
        live = st.get("live") or {}
        if live.get("state") in ("generating", "reading", "busy"):
            return float(live.get("queued") or 0) + 1.0
        return float(live.get("queued") or 0)

    def pick_upstream(self, key: str) -> str:
        """会话键粘性选实例：首次见到的会话在活着的路里挑 live 负载最小的道，结果记进粘性表。"""
        cfg = self._get_cfg()
        us = self.upstreams()
        if len(us) == 1:
            return us[0]
        if not cfg.get("least_load_routing", True):
            return us[int(_sha1(key), 16) % len(us)]
        now = time.time()
        ttl = float(cfg.get("sticky_ttl_s") or 1800)
        with self.sticky_lock:
            hit = self.sticky.get(key)
            if hit and (now - hit[1]) < ttl and hit[0] in us and self.upstream_ok(hit[0]):
                self.sticky[key] = (hit[0], now)
                return hit[0]
            chosen = min(
                [u for u in us if self.upstream_ok(u)] or us,
                key=lambda u: (self.lane_load(u), int(_sha1(u), 16)),
            )
            chosen = chosen if self.upstream_ok(chosen) else next((u for u in us if self.upstream_ok(u)), chosen)
            if len(self.sticky) >= self.sticky_max:
                for k in [k for k, (_, ts) in self.sticky.items() if now - ts > ttl]:
                    self.sticky.pop(k, None)
                if len(self.sticky) >= self.sticky_max:
                    for k, _ in sorted(self.sticky.items(), key=lambda kv: kv[1][1])[self.sticky_max // 2:]:
                        self.sticky.pop(k, None)
            self.sticky[key] = (chosen, now)
            return chosen

    def lane_slots(self, u: str):
        """(in_flight/serving, requested) —— 引擎自报的批槽占用；拿不到返回 None。"""
        with self.lane_lock:
            c = self.lane_cache.get(u)
        st = (c or {}).get("status") or {}
        cc = st.get("concurrency") or {}
        act = st.get("activity") or {}
        serving, requested = cc.get("serving"), cc.get("requested")
        live = act.get("in_flight")
        if isinstance(serving, int) and isinstance(requested, int) and requested > 0:
            return (live if isinstance(live, int) else serving), requested
        return None

    def lane_has_room(self, u: str) -> bool:
        """这条道还有没有空批槽。拿不到数就当有。"""
        s = self.lane_slots(u)
        return True if not s else s[0] < s[1]

    def sched_cfg(self) -> dict:
        c = self._get_cfg().get("lane_scheduler")
        return c if isinstance(c, dict) else {}

    def sched_lanes(self) -> tuple[str, str]:
        """(快道 URL, 普道 URL)；没配就按端口 8091/8092 认。"""
        sc = self.sched_cfg()
        us = self.upstreams()
        fast = str(sc.get("fast_lane") or "").rstrip("/") or next((u for u in us if u.endswith(":8091")), "")
        slow = str(sc.get("slow_lane") or "").rstrip("/") or next((u for u in us if u.endswith(":8092")), "")
        return fast, slow

    def lane_state(self, u: str) -> tuple[int, int]:
        """(实时在途请求数, 批槽容量)。取不到就 (0, 1)。"""
        s = self.lane_slots(u)
        if not s:
            return 0, 1
        load, cap = s
        try:
            load = max(0, int(load))
        except (TypeError, ValueError):
            load = 0
        try:
            cap = max(1, int(cap))
        except (TypeError, ValueError):
            cap = 1
        return load, cap

    def reserve_slots_now(self) -> int:
        """当前时段快道预留的槽数（北京时间小时）。"""
        sc = self.sched_cfg()
        hour = (self._gmtime().tm_hour + 8) % 24
        by_hour = sc.get("reserve_by_hour")
        if isinstance(by_hour, dict):
            for k, v in by_hour.items():
                try:
                    if int(k) % 24 == hour:
                        return max(0, int(v))
                except (TypeError, ValueError):
                    continue
            return 0
        try:
            n = max(0, int(sc.get("reserve_slots") or 0))
        except (TypeError, ValueError):
            n = 0
        if n <= 0:
            return 0
        hours = sc.get("reserve_hours")
        if isinstance(hours, list) and hours:
            if hour not in [int(h) for h in hours]:
                return 0
        return n

    def is_fast_model(self, model: str | None) -> bool:
        """这个模型 ID 是不是快道请求。"""
        m = (model or "").strip()
        if not m:
            return False
        sc = self.sched_cfg()
        fm = sc.get("fast_models")
        if isinstance(fm, list):
            return m in {str(x) for x in fm}
        routes = self._get_cfg().get("model_routes") or {}
        fast, _ = self.sched_lanes()
        return bool(fast) and str(routes.get(m, "")).rstrip("/") == fast

    def schedule_lane(self, model: str | None, key: str) -> str | None:
        """按调度策略选一条 strata 道；返回 None 表示不接管。"""
        sc = self.sched_cfg()
        if not sc.get("enabled"):
            return None
        fast, slow = self.sched_lanes()
        us = self.upstreams()
        if not fast or not slow or fast == slow or fast not in us or slow not in us:
            return None
        alive = [u for u in (fast, slow) if self.upstream_alive(u)]
        if len(alive) == 1:
            return alive[0]
        if not alive:
            return None
        la, ca = self.lane_state(fast)
        lb, cb = self.lane_state(slow)
        reserve = self.reserve_slots_now()
        if self.is_fast_model(model):
            picked = fast if la <= lb else slow
            self._log(
                f"schedule: fast model={model} fast_load={la}/{ca} slow_load={lb}/{cb} -> {self._lane_label(picked)}"
            )
            return picked
        if sc.get("spread_when_idle", True) and la == 0 and lb >= 1 and la < max(0, ca - reserve):
            self._log(f"schedule: normal spread fast_load=0 slow_load={lb}/{cb} -> {self._lane_label(fast)}")
            return fast
        if lb < cb:
            return slow
        if la < max(0, ca - reserve):
            self._log(
                f"schedule: normal spill fast_load={la}/{ca} slow {lb}>={cb} reserve={reserve} -> {self._lane_label(fast)}"
            )
            return fast
        return slow

    def preferred_upstream(self, key: str) -> str:
        """未指定模型时的默认落点：先慢道（8092），慢了才用快道（8091）。"""
        picked = self.schedule_lane(None, key)
        if picked:
            return picked
        us = self.upstreams()
        if len(us) <= 1:
            return us[0]
        slow = next((u for u in us if u.rstrip("/").endswith(":8092")), None)
        fast = next((u for u in us if u.rstrip("/").endswith(":8091")), None)
        for u in (slow, fast):
            if u and self.upstream_alive(u) and self.lane_has_room(u):
                return u
        return self.pick_upstream(key)

    def route_upstream(self, model: str | None, key: str) -> str:
        """多后端统一路由（基于 maas.llm.backends.BackendRegistry）。"""
        reg = self._registry()
        m = (model or "").strip()
        spec = reg.resolve_model(m) if m else None
        if spec is not None:
            u = spec.base_url
            us = self.upstreams()
            if not spec.supports_strata_status or u not in us:
                return u
            pinned = {str(x) for x in (self.sched_cfg().get("pinned_models") or [])}
            if u in self.sched_lanes() and m not in pinned:
                picked = self.schedule_lane(m, key)
                if picked:
                    return picked
            if not self.upstream_alive(u):
                alt = next((x for x in us if x != u and self.upstream_alive(x)), None)
                if alt:
                    self._log(f"route: {m} 钉的道 {u} 不可达，改投 {alt}")
                    return alt
            return u
        return self.preferred_upstream(key)

    def failover_upstream(self, dead: str) -> str | None:
        """给一个不可达的上游找一台活着的兄弟实例；没有就返回 None。"""
        dead = dead.rstrip("/")
        cands = [u for u in self.upstreams() if u != dead and self.upstream_alive(u)]
        ready = [u for u in cands if self.lane_ready(u)]
        return (ready or cands or [None])[0]

    def poll_once(self) -> None:
        """轮询一次所有上游通道的 /v1/status、/metrics、/health 并更新 lane_cache。"""
        api_key = self._get_api_key()
        for u in self.upstreams():
            st = mt = None
            err = None
            hc = {}
            try:
                st = self._http_json(f"{u}/v1/status", None, 3, {"x-api-key": api_key})
                mt = self._http_json(f"{u}/metrics", None, 5, {"x-api-key": api_key})
                try:
                    hc = self._http_json(f"{u}/health", None, 3)
                except Exception:
                    hc = {}
            except Exception as e:
                err = repr(e)
            with self.lane_lock:
                prev = self.lane_cache.get(u) or {}
                self.lane_cache[u] = {
                    "ts": time.time(),
                    "status": st,
                    "metrics": mt,
                    "health": hc,
                    "error": err,
                    "last_ok": time.time() if st else prev.get("last_ok"),
                }
        if self._reap_stale is not None:
            self._reap_stale()

    def lane_poller(self) -> None:
        """后台循环轮询各通道引擎状态。"""
        while True:
            self.poll_once()
            time.sleep(max(0.5, float(self._get_cfg().get("lane_poll_s") or 2)))
