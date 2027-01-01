"""Strata engine subprocess manager & IPC transport (supports single BT/T and batched TB/TT token frames)."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterator, Protocol

from serve.winjob import contain

IM_END = "<|im_end|>"
from maas.llm.adapters.strata_serve.env_helpers import (
    ENGINE_SILENCE_S,
    EOS_IDS,
    _echoing,
    PP_CHUNK_MAX,
    PP_FLOOR_TOK_S,
    PP_SLACK,
    btrace,
    echo_requests,
    narrate_start,
    parse_slot_info,
    sched,
    start_failure_hint,
    start_log_tail,
)

def _ids_csv(ids) -> str:
    """Format token IDs as comma-separated ASCII, reusing cached _csv when available."""
    cached = getattr(ids, "_csv", None)
    if cached is not None:
        return cached
    return ",".join(map(str, ids))


# [SSE 2026-12-27] Slot packing policy (OPT-3 follow-up from the bottleneck audit).
# A group window reads dense weights + the 540 MB output head once regardless of how many slots are
# active, but a 3-stage layer split also needs all 3 groups in flight to keep every stage fed (2 groups
# cap stage occupancy at 2/3; measured p4 stage-busy 50-63%, starved ticks on s1/s2).  Packing two
# groups to 3 rows first raised rows/window but left the 3rd stage idle for n=3..6, so arrivals are
# now balanced over min(groups, n) groups: target shapes for 3 groups of 3:
#   n=1 [1,0,0], n=2 [1,1,0], n=3 [1,1,1], n=4 [2,1,1], n=5 [2,2,1], n=6 [2,2,2],
#   n=7 [3,2,2], n=8 [3,3,2], n=9 [3,3,3].
# Long-context isolation is kept: among eligible groups we prefer the lightest by active tokens and
# avoid adding to a group whose context is >4x the lightest / >8K tokens when another group can take it.
def _packing_slot_order(groups: int, gs: int) -> list[int]:
    """Slot order for balanced group packing: one row in every group before any group takes a second.

    With 3 groups of 3: 0,3,6,1,4,7,2,5,8.  Filling two groups to 3 rows first (0,3,1,4,2,5,6,7,8) packed
    denser windows but left the 3rd pipeline stage idle for n=3..6; a 3-stage layer split needs all groups
    in flight to keep its stages fed (2 groups cap stage occupancy at 2/3).
    """
    if groups <= 0 or gs <= 0:
        return []
    out: list[int] = []
    for t in range(gs):
        for g in range(groups):
            out.append(g * gs + t)
    return out


def _packing_group_targets(n: int, groups: int, gs: int) -> list[int]:
    """Balanced row targets over min(groups, n) groups (every active group feeds a pipeline stage)."""
    targets = [0] * groups
    if n <= 0 or groups <= 0 or gs <= 0:
        return targets
    k = min(groups, n)
    base, rem = divmod(n, k)
    for g in range(k):
        targets[g] = min(gs, base + (1 if g < rem else 0))
    return targets


class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineStarting(RuntimeError):
    """The engine is (re)starting and has not said READY yet (#344): no context size to plan a request with - a 503,
    not a 400 about the prompt."""


class ModelBusy(RuntimeError):
    """Explicit model controls must not interrupt active or queued requests."""


class EngineSilent(EngineDied):
    """#481: the engine said nothing for too long during a request (or never acknowledged a STOP): the two sides lost
    step - the engine waiting for its next command, the server for this request's end - and the server ended it.  An
    EngineDied, so the request ends with an error and the next one starts the engine again."""


class EngineStuck(RuntimeError):
    """The engine process did not end after QUIT, terminate and kill: the server keeps it (and says so) rather than
    reporting its GPU and RAM as given back."""


class GpuBusy(RuntimeError):
    """The model is unloaded and the GPU has less free VRAM than min_free_vram_mib: something else (a game, another
    model server) is using it, so the engine is not started into the little that is left."""




class _CtlPriorityLock:
    """[SSE 2026-12-10] SJF + anti-starvation aging lock for Strata's control line (prefill/admit).

    Eliminates two pathologies observed during 1M-context concurrent stress testing:
      1. Raw threading.Lock wakes waiters in arbitrary OS-futex order, allowing 48-token requests
         to starve for 300s+ behind back-to-back 1M prefills.
      2. acquire(timeout=10.0) caused up to 10s polling jitter; Condition-based handoff wakes the
         highest-priority waiter in <0.1ms while still honoring timeout for 10s SSE heartbeats.

    Priority score = prompt_tokens - waited_s * aging_tok_s (lower wins; ties break FIFO by seq).
    """

    def __init__(self, aging_tok_s: float | None = None):
        if aging_tok_s is None:
            try:
                aging_tok_s = float(os.environ.get("STRATA_CTL_AGING_TOK_S") or 16384.0)
            except ValueError:
                aging_tok_s = 16384.0
        self.aging_tok_s = max(1.0, float(aging_tok_s))
        self._cv = threading.Condition()
        self._held = False
        self._seq = 0
        # list of [seq, prompt_tokens, arrived_mono]
        self._waiters: list[list] = []

    def _is_best_locked(self, my_seq: int, now: float) -> bool:
        best_seq = None
        best_key = None
        for seq, ptok, arrived, prio in self._waiters:
            score = float(ptok) - (now - arrived) * self.aging_tok_s
            key = (int(prio), score, seq)
            if best_key is None or key < best_key:
                best_key = key
                best_seq = seq
        return best_seq == my_seq

    def acquire(self, blocking: bool = True, timeout: float = -1.0, *, prompt_tokens: int = 0,
                priority: int = 1) -> bool:
        with self._cv:
            if not self._held and not self._waiters:
                self._held = True
                return True
            if not blocking:
                return False
            self._seq += 1
            my_seq = self._seq
            now = time.monotonic()
            entry = [my_seq, max(0, int(prompt_tokens)), now, max(0, int(priority))]
            self._waiters.append(entry)
            deadline = None if timeout is None or timeout < 0 else (now + float(timeout))
            try:
                while True:
                    cur = time.monotonic()
                    if not self._held and self._is_best_locked(my_seq, cur):
                        self._held = True
                        return True
                    if deadline is not None:
                        rem = deadline - cur
                        if rem <= 0:
                            return False
                        self._cv.wait(timeout=rem)
                    else:
                        self._cv.wait()
            finally:
                try:
                    self._waiters.remove(entry)
                except ValueError:
                    pass
                # If we left due to timeout/exception while lock is free, wake whoever is now best
                if not self._held and self._waiters:
                    self._cv.notify_all()

    def release(self) -> None:
        with self._cv:
            if not self._held:
                raise RuntimeError("release unlocked _CtlPriorityLock")
            self._held = False
            self._cv.notify_all()

    def shortest_waiter_tokens(self) -> int | None:
        """Smallest prompt length among requests waiting for the control line (None: nobody waits).

        A long prefill holding the line uses this to offer the engine a cooperative BYIELD: the engine
        stops at the next prompt-chunk boundary, parks the part read in its slot and lets the shorter
        request prefill first; the long request resumes from the same slot later."""
        with self._cv:
            if not self._waiters:
                return None
            return min(int(e[1]) for e in self._waiters)


def _prefill_chunk_from_args(args: list[str], env: dict | None = None) -> int:
    """The engine's prompt chunk size from --prefill / --chunk (its auto ceiling when --prefill auto).

    Cooperative BYIELD can only be taken at a prompt-chunk boundary when more than one chunk (and more than
    a short read) remains; deriving the minimum remaining tokens from this avoids sending BYIELD (and locking
    a slot) for a read that ends in the next chunk."""
    raw = None
    for flag in ("--prefill", "--chunk"):
        try:
            raw = str(args[list(args).index(flag) + 1]).strip()
            break
        except (ValueError, IndexError):
            continue
    if raw is None:
        return 0
    if raw.isdigit():
        return max(0, int(raw))
    if raw == "auto" or raw.startswith("auto:"):
        if raw.startswith("auto:"):
            tail = raw[5:].strip()
            if tail.isdigit():
                return max(0, int(tail))
        value = (env or {}).get("STRATA_PREFILL_AUTO_MAX") or os.environ.get("STRATA_PREFILL_AUTO_MAX")
        try:
            n = int(str(value).strip()) if value is not None else 8192
        except (TypeError, ValueError):
            n = 8192
        return 32768 if n >= 32768 else 16384 if n >= 16384 else 8192
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _ctl_preempt_cfg() -> tuple[bool, int, int, int]:
    """Cooperative prefill preemption knobs (STRATA_CTL_PREEMPT*, read once per admit attempt).

    Only a long prompt (>= STRATA_CTL_PREEMPT_MIN_PROMPT tokens) gives way, and only to a clearly
    shorter waiting request (<= STRATA_CTL_PREEMPT_MAX_WAITER and at most half the long prompt).
    A request yields at most STRATA_CTL_PREEMPT_MAX_YIELDS times so repeated short arrivals cannot
    starve it.  Set STRATA_CTL_PREEMPT=0 to restore non-preemptive FIFO/SJF behavior.
    """
    env = os.environ
    on = str(env.get("STRATA_CTL_PREEMPT", "1")).strip().lower() not in ("0", "false", "off", "no", "")
    def _int(name: str, default: int) -> int:
        try:
            return max(0, int(env.get(name, default)))
        except (TypeError, ValueError):
            return default
    return (on, _int("STRATA_CTL_PREEMPT_MIN_PROMPT", 4096),
            _int("STRATA_CTL_PREEMPT_MAX_WAITER", 4096),
            _int("STRATA_CTL_PREEMPT_MAX_YIELDS", 4))


class StrataEngine:
    supports_priority = True   # _CtlPriorityLock understands priority (voice 0 > normal 1 > low 2)
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """
    silence_s = ENGINE_SILENCE_S         # #481: main() sets the config's engine_silence_s (survives restart())
    silent_note = None                   # #481: why the server ended a silent engine (death_note says it)

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False):
        self.spawn = (exe, list(args), cwd, log, env)   # to start it again after it died (issue #27)
        self.prefill_chunk = _prefill_chunk_from_args(args, env)
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.proc, self.pump, self.log = None, None, None
        self.ended, self.unloaded = True, True
        self.max_context = int(args[args.index("--max-context") + 1]) if "--max-context" in args else 4096
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.last = {}
        self._tls = threading.local()
        self.eos_ids = set(EOS_IDS)      # [SSE merge 2026-10-26] per-engine stop ids (DeepSeek: {1}, set from the config's tokenizer.json)
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        self.silent_note = None
        try:                            # the engine's BUILD.json (next to the binary) identifies this exact build
            meta = json.loads((Path(exe).parent / "BUILD.json").read_text())
        except (OSError, ValueError):
            meta = {}
        self.info["version"] = meta.get("version")
        self.info["build"] = meta.get("build")            # auto-incremented by the build wrapper
        self.info["build_at"] = meta.get("built_at")
        self.info["build_sha"] = meta.get("sha256")
        self.info["engine_name"] = meta.get("engine") or (
            "ssebed" if "SSEStraBed" in str(exe) else "legacy")
        if not self.info.get("build_sha"):                 # legacy builds may not have a BUILD.json yet
            try:
                self.info["build_sha"] = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
            except OSError:
                self.info["build_sha"] = None
        if not self.info.get("build_at"):
            try:
                self.info["build_at"] = time.strftime("%Y-%m-%d %H:%M:%S",
                                                      time.localtime(Path(exe).stat().st_mtime))
            except OSError:
                self.info["build_at"] = None
        if lazy:
            return
        self.unloaded = False            # `ended` stays True until READY (below): not alive while starting (#344)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0  # where this start's lines begin (start_failure_hint)
        if log:
            threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), args, loading),
                             daemon=True).start()
            # once per log: the follower keeps reading the same (appended) log across restarts and reloads
            if os.environ.get("STRATA_REQUEST_LINES") and os.path.abspath(log) not in _echoing:
                _echoing.add(os.path.abspath(log))
                threading.Thread(target=echo_requests, args=(log, os.path.getsize(log)), daemon=True).start()
        self.proc = subprocess.Popen([exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=env)
        contain(self.proc)                               # ends with the server, however it ends (Windows)
        self.max_context = 0
        for line in self.proc.stdout:
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                break
        loading.set()
        if self.max_context <= 0:
            try:                                        # its pipes and our handle on its log (the log stays)
                self.proc.wait(timeout=5)
                self.proc.stdin.close()
                self.proc.stdout.close()
                if log:
                    self.log.close()
            except (OSError, subprocess.TimeoutExpired):
                pass
            raise RuntimeError("the engine exited before it was ready" + (f" (see {log})" if log else "") +
                               start_failure_hint(log, log_start) + start_log_tail(log, log_start))
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.ended = False                              # READY: alive from here (restart() set it True, #344)
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        # --batch: prefer engine-reported INFO batch_slots/batch_groups so --batch-groups auto spreads across GPUs!
        cli_batch = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
        info_batch = self.info.get("batch_slots")
        self.batch = int(info_batch) if isinstance(info_batch, int) and info_batch > 0 else cli_batch
        cli_groups = 1
        if "--batch-groups" in args:
            raw_g = str(args[args.index("--batch-groups") + 1]).strip()
            if raw_g.isdigit():
                cli_groups = int(raw_g)
        info_groups = self.info.get("batch_groups")
        groups = int(info_groups) if isinstance(info_groups, int) and info_groups > 0 else cli_groups
        groups = groups if self.batch and groups > 0 and self.batch % groups == 0 else 1
        self.batch_groups = groups
        self.group_size = self.batch // groups if self.batch else 0
        gs = self.group_size
        # [SSE 2026-12-27] expected selection order for 3 groups of 3: 0,3,6,1,4,7,2,5,8 (balanced across
        # all groups so the 3-stage pipeline stays fed for n>=3) - see _packing_slot_order/_pick_slot_locked.
        self.slot_order = _packing_slot_order(groups, gs)
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        self.kv_queued = 0
        self.kv_budget_tokens = self._compute_kv_budget_tokens(env or {})
        _cow_env = (env or {}).get('STRATA_KV_PAGED_COW') or os.environ.get('STRATA_KV_PAGED_COW') or '1'
        self.kv_cow_enabled = str(_cow_env) != '0'
        self._kv_reserved: dict[int, int] = {}
        self._kv_ticket_seq = 0
        # [SSE 2026-12-06] slot -> monotonic deadline before which a new BGEN should skip it: the engine refused
        # it ("no such free slot") because its KV is still a SharedKV donor / not torn down. A short cooldown so
        # the next request does not hammer the same locked slot; cleared naturally as the deadlines pass.
        self.slot_retry_after: dict[int, float] = {}
        self.slot_cv = threading.Condition()
        # [SSE 2026-11-30] 逐槽可观测性（goal.md 主线②的前置工作）：引擎的状态模型是单路的，
        # 这里由 serve 层记录每个批槽正在服务哪个请求、prompt 多少、生成到哪、阶段与最后活动时间，
        # 通过 GET /slots 与 /v1/status 的 concurrency.slots 暴露。事故复盘时“哪个槽卡住”就是盲区。
        self.slot_info: list[dict | None] = [None] * self.batch
        self.slot_mtp: list[dict | None] = [None] * self.batch   # [SSE 2026-12-02] engine's INFO slots (per-slot MTP)
        self.ctl_holder: dict | None = None             # 当前持有控制行（prefill/准入）的请求
        self._req_seq = int(getattr(self, "_req_seq", 0))
        self.waiting = 0                                # requests waiting for the control lines (ctl)
        self.ctl = _CtlPriorityLock()                   # [SSE 2026-12-10] SJF + aging control-line lock
        self.wlock = threading.Lock()                   # stdin writes from several request threads
        # Local hardening (PR #559 review): restart() replaces every queue/lock above; a request still in flight
        # when that happens must fail with EngineDied instead of reading the new engine's lines or freeing its slots.
        self.epoch = getattr(self, "epoch", 0) + 1
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _pump(self):
        proc, lines = self.proc, self.lines             # this process's: a restart replaces both (#344)
        slot_q = self.slot_q
        for line in proc.stdout:
            if line.startswith("INFO slots "):                  # [SSE 2026-12-02] per-slot MTP from the engine
                parsed = parse_slot_info(line)
                if parsed is not None:
                    b, kv = parsed
                    if 0 <= b < len(self.slot_mtp):
                        self.slot_mtp[b] = kv
                continue
            if line.startswith(("BT ", "TB ", "BDONE ")) and slot_q:   # --batch: single or batched slot lines
                try:
                    slot_q[int(line.split()[1])].put(line)
                    continue
                except (IndexError, ValueError):
                    pass
            lines.put(line)
        if self.proc is proc:                           # a killed engine's pump must not mark its successor dead
            self.ended = True                           # its output closed: it is gone, even before the OS says so
        lines.put(None)
        for q in slot_q:
            q.put(None)

    def _next_req(self) -> int:
        with self.slot_cv:
            self._req_seq += 1
            return self._req_seq

    @staticmethod
    def _compute_kv_budget_tokens(env: dict) -> int:
        """[SSE 2026-12-10] Derive safe in-flight KV token budget from STRATA_KV_POOL_BLOCKS for admission backpressure."""
        explicit = env.get("STRATA_MAX_INFLIGHT_KV_TOKENS") or os.environ.get("STRATA_MAX_INFLIGHT_KV_TOKENS")
        if explicit:
            try:
                return max(0, int(explicit))
            except ValueError:
                pass
        paged = env.get("STRATA_KV_PAGED_HOST") or os.environ.get("STRATA_KV_PAGED_HOST") or ""
        if str(paged) != "1":
            return 0
        try:
            blocks = int(env.get("STRATA_KV_POOL_BLOCKS") or os.environ.get("STRATA_KV_POOL_BLOCKS") or 2000000)
            bpt = float(env.get("STRATA_KV_BLOCKS_PER_TOKEN") or os.environ.get("STRATA_KV_BLOCKS_PER_TOKEN") or 2.5)
        except ValueError:
            return 0
        return max(0, int((blocks / max(bpt, 0.1)) * 0.90))

    def _kv_inflight_tokens_locked(self, include_reserved: bool = True) -> int:
        used = 0
        for b, busy in enumerate(self.slot_busy):
            if not busy:
                continue
            info = self.slot_info[b] or {}
            used += int(info.get("prompt_tokens") or 0) + int(info.get("generated") or 0)
        if include_reserved:
            reserved = getattr(self, "_kv_reserved", None) or {}
            used += sum(int(v) for v in reserved.values())
        return used

    def _pick_slot_locked(self, skip: set[int], now: float) -> int | None:
        """Pick a free slot, balancing rows across all groups needed to keep the layer-split pipeline fed.

        With batch9/groups3 a 3-stage layer split only keeps every stage busy when all 3 groups have a
        request in flight (2 groups cap stage occupancy at 2/3), so arrivals n>=3 are spread across all
        groups and rows are balanced within them (n=3: 1/1/1, n=6: 2/2/2, n=8: 3/3/2).  The lightest
        group by active tokens is preferred (long-context isolation); heavy/over-target groups are only
        fallbacks when no light group has a free slot.
        """
        cands = [b for b in self.slot_order if not self.slot_busy[b] and b not in skip
                 and self.slot_retry_after.get(b, 0.0) <= now]
        if not cands:
            return None
        groups = getattr(self, "batch_groups", 1)
        gs = getattr(self, "group_size", 0)
        if groups <= 1 or gs <= 0:
            return cands[0]
        g_busy = [0] * groups
        g_toks = [0] * groups
        for b, busy in enumerate(self.slot_busy):
            if not busy:
                continue
            g = b // gs
            if g < groups:
                g_busy[g] += 1
                inf = self.slot_info[b] if b < len(self.slot_info) else None
                if isinstance(inf, dict):
                    g_toks[g] += int(inf.get("prompt_tokens") or 0) + int(inf.get("generated") or 0)
        active = sum(g_busy)
        targets = _packing_group_targets(active + 1, groups, gs)
        order_idx = {b: idx for idx, b in enumerate(self.slot_order)}
        by_group: dict[int, list[int]] = {}
        for b in cands:
            g = b // gs
            if 0 <= g < groups:
                by_group.setdefault(g, []).append(b)
        for lst in by_group.values():
            lst.sort(key=lambda b: order_idx.get(b, b))
        avail = sorted(by_group.keys())
        if not avail:
            return cands[0]
        min_tok = min(g_toks[g] for g in avail)
        heavy_thresh = max(8192, 4 * min_tok)

        def choose(gs_list: list[int]) -> int | None:
            allowed = [g for g in gs_list if g in by_group]
            if not allowed:
                return None
            g = min(allowed, key=lambda gg: (g_toks[gg], -max(0, targets[gg] - g_busy[gg]), gg))
            return by_group[g][0]

        below = [g for g in avail if g_busy[g] < targets[g] and g_busy[g] < gs]
        nonheavy = [g for g in avail if g_toks[g] <= heavy_thresh]
        picked = choose([g for g in below if g in nonheavy])
        if picked is None:
            picked = choose([g for g in nonheavy])
        if picked is None:
            picked = choose(below)
        if picked is None:
            picked = choose(avail)
        return picked if picked is not None else cands[0]

    def _kv_budget_allows_locked(self, incoming_tokens: int, *, exclude_ticket: int | None = None) -> bool:
        budget = int(getattr(self, "kv_budget_tokens", 0) or 0)
        if budget <= 0:
            return True
        used = self._kv_inflight_tokens_locked(include_reserved=True)
        if exclude_ticket is not None:
            reserved = getattr(self, "_kv_reserved", None) or {}
            used -= int(reserved.get(exclude_ticket, 0))
        if used <= 0:
            return True   # Never deadlock a single huge (e.g. 1M) request when the engine is completely idle
        # [SSE PagedCoW 2026-12-10] With CoW refcounted block-table sharing enabled, copy_to_slot shares
        # all full prompt blocks (zero extra blocks; only 1 partial tail block + decode headroom -> 1.05x).
        # With STRATA_KV_PAGED_COW=0 (fallback deep copy), keep conservative 2.0x transient peak guard.
        mult = 1.05 if getattr(self, "kv_cow_enabled", False) else 2.0
        return (used + int(mult * int(incoming_tokens))) <= budget

    def slots_status(self) -> dict:
        """[SSE 2026-11-30] 逐槽快照（serve 视角）：GET /slots 与 /v1/status 的 concurrency 用。

        “哪个槽在跑、跑了多久、prompt 多大、生成到哪、最后一行什么时候来、谁占着控制行、
        几个请求在排队”从这里都能看到——11-30 事故时这些恰好全是盲区。逐槽 MTP（draft/kept/checked）
        由引擎的 INFO slots 行合并进来（2026-12-02）。"""
        cv = getattr(self, "slot_cv", None)
        batch = int(getattr(self, "batch", 0) or 0)
        if cv is None or batch <= 0:                      # non-batch engines / test doubles keep working
            return {"epoch": getattr(self, "epoch", 0), "batch": batch, "waiting": 0,
                    "slot_order": [], "slots": [], "ctl_holder": None}
        with cv:
            slots = []
            now = time.time()
            for i, busy in enumerate(self.slot_busy):
                info = dict(self.slot_info[i] or {})
                started = info.get("started")
                info.update({
                    "id": i, "busy": bool(busy), "is_processing": bool(busy),
                    "n_ctx": self.max_context,
                    "elapsed_s": round(now - started, 1) if started else None,
                    "idle_s": round(now - info["last_at"], 1) if info.get("last_at") else None,
                })
                if busy:                                  # [SSE 2026-12-02] merge the engine's per-slot MTP
                    mtp_all = getattr(self, "slot_mtp", [])
                    mtp = mtp_all[i] if i < len(mtp_all) else None
                    if mtp:
                        checked = mtp.get("checked") or 0
                        info.update({"mtp_draft": mtp.get("draft"), "mtp_kept": mtp.get("kept"),
                                     "mtp_checked": checked,
                                     "mtp_rate": round(mtp["kept"] / checked, 3)
                                     if checked and mtp.get("kept") is not None else None})
                slots.append(info)
            holder = dict(self.ctl_holder) if self.ctl_holder else None
            if holder and holder.get("started"):
                holder["elapsed_s"] = round(now - holder["started"], 1)
            return {"epoch": self.epoch, "batch": self.batch, "waiting": self.waiting,
                    "kv_budget_tokens": int(getattr(self, "kv_budget_tokens", 0) or 0),
                    "kv_inflight_tokens": StrataEngine._kv_inflight_tokens_locked(self),
                    "kv_queued": int(getattr(self, "kv_queued", 0) or 0),
                    "slot_order": list(self.slot_order), "slots": slots, "ctl_holder": holder}

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM."""
        if getattr(self, "silent_note", None):          # #481: the server ended it, not the OS or the engine itself
            return self.silent_note
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/Niko1221/Strata/issues.")
        rc = self.proc.poll() if self.proc is not None else None   # [SSE 2026-10-31] restart 竞态里 proc 可能已被置
                                                                    # None：原先在此抛 AttributeError，把"引擎死后
                                                                    # 报告死因"这条路径整个打死（宽窗实验期间实测）
        last = next((x.strip() for x in reversed(tail.splitlines()) if x.strip().startswith(("strata", "ERR"))), "")
        if rc is not None and rc >= 0 and last:          # it ended by itself: its own last words say why (#215)
            return (f"The engine exited (code {rc}). Its last log line: {last} - if that does not explain it, please "
                    "report it at github.com/Niko1221/Strata/issues with the log.")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        return self.proc is not None and not getattr(self, "ended", False) and self.proc.poll() is None

    def exit_code(self):
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        self.close()
        self.unloaded = True

    def restart(self):
        """Start the engine again (the same command) after it died; the new process has its own line queue."""
        self.close()
        info = dict(self.info)
        # #344: not alive until READY - __init__ sets max_context to 0 and blocks until the engine says READY, and a
        # request that saw alive() in that window skipped load() and failed with "context (0)".  __init__ clears
        # `ended` itself once READY (before its pump thread can set it again).
        self.ended = True
        self.__init__(*self.spawn)
        self.info = {**info, **self.info}

    def last_for_current_thread(self) -> dict | None:
        """Return this request thread's own parsed DONE stats (isolated across concurrent --batch slots)."""
        tls = getattr(self, "_tls", None)
        return getattr(tls, "last", None) if tls is not None else None

    def clear_thread_last(self) -> None:
        tls = getattr(self, "_tls", None)
        if tls is not None:
            tls.last = None

    def _parse_done(self, line):
        f = line.split()
        parsed = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                  "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            parsed.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            parsed.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 14:                                  # the expert tiers (engine 0.1.31+): RAM / file blobs, file MB
            parsed.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
        if len(f) >= 15:                                  # #471 (engine 0.1.36+): the prompt tokens actually read
            parsed.update(prompt_read=int(f[14]))
        self.last = parsed
        tls = getattr(self, "_tls", None)
        if tls is not None:
            tls.last = parsed

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        # generic token constraints (model-agnostic): ban_ids force logits to -inf, allow_ids restrict to a set
        for name in ("ban_ids", "allow_ids"):
            ids = sampling.get(name)
            if isinstance(ids, (list, tuple)) and ids:
                csv = ",".join(str(int(x)) for x in ids)
                keys += f" {name}={csv}"
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune = sampling.get("strata_tune")
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    keys += f" {k}={float(v)!r}"
        return keys + StrataEngine.projection_key(sampling)

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _send(self, text: str, epoch: int | None = None):
        if epoch is not None and self.epoch != epoch:    # local hardening: never command a restarted engine
            raise EngineDied("the engine was restarted while this request was in flight")
        btrace("send>", text[:60])
        try:
            with self.wlock:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None

    def _control(self, cancel, on_token, stop_when=None, epoch=None, prompt_tokens=0, on_line=None,
                 yield_state=None):
        """Reads the control lines of the request on them (GEN / BGEN), yielding None heartbeats.  Calls on_token(id)
        for each `T`; returns ("done", None) at DONE, or ("badm", continues) at BADM (after DONE).  `stop_when()`
        true sends STOP once (the request is then read to its DONE).

        2026-11-30 incident: like `generate()` (#481), a request whose engine prints nothing is ended (the engine
        killed, restarted by the next request) instead of holding this FIFO and the `ctl` lock forever.  The batch
        path had no silence limit: one stuck prefill parked every later request behind `ctl.acquire()` and the
        gateway's fds ran out (11.5 h outage).  The allowance is generate()'s: silence_s plus the prompt chunk at
        PP_FLOOR_TOK_S, widened per PP line by the measured chunk rate.

        `yield_state` (batch admission only): a mutable dict enabling cooperative BYIELD preemption.  When a
        clearly shorter request is waiting for the control line, a long prompt sends `BYIELD <slot>`; the engine
        stops at its next prompt-chunk boundary and reports `YIELDED <slot> <tokens>` before BADM 0.  The caller
        then releases the control line, lets the shorter request run, and resumes from the parked slot."""
        lines = self.lines          # local hardening: captured, so a restart ends this request at its None
        stopped = False
        silence = float(self.silence_s or 0)
        allow = silence + min(int(prompt_tokens or 0), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        ctl_lock = self.ctl
        last_ping = time.monotonic()

        def _release_reserved(ys):
            """A solo BYIELD that lost the race to an already emitted token must give its reserved slot back."""
            if ys is None or not ys.get("reserved") or ys.get("released") or ys.get("yielded") is not None:
                return
            ys["released"] = True
            rel = ys.get("release_reserved")
            if rel is not None:
                rel()

        def maybe_byield():
            if yield_state is None or yield_state.get("sent") or yield_state.get("got_token"):
                return
            if not yield_state.get("allowed"):
                return
            shortest = getattr(ctl_lock, "shortest_waiter_tokens", None)
            if shortest is None:
                return
            w = shortest()
            if w is None:
                return
            total = int(yield_state.get("total") or 0)
            max_w = int(yield_state.get("max_waiter_tokens") or 0)
            if w > max_w or (total > 0 and w * 2 > total):
                return
            # The engine takes BYIELD only when more than one prompt chunk (and the short read) remains after
            # the boundary: min_remaining is derived from --prefill (2 chunks), not a fixed 2048-token guess.
            remaining = total - read_to
            if total > 0 and remaining <= int(yield_state.get("min_remaining") or 0):
                return
            slot = yield_state.get("slot")
            if slot is None:
                reserve = yield_state.get("reserve")
                if reserve is None:
                    return
                slot = reserve()
                if slot is None:
                    return
                yield_state["slot"] = slot
                yield_state["reserved"] = True
            self._send(f"BYIELD {slot}", epoch=epoch)
            yield_state["sent"] = True
            yield_state["sent_at"] = time.monotonic()
            sched(f"preempt request: BYIELD slot {yield_state['slot']} (prompt {total} tok, waiter {w} tok, "
                  f"read {read_to if read_to > 0 else '?'})")

        while True:
            maybe_byield()
            poll_yield = (yield_state is not None and not yield_state.get("sent")
                          and not yield_state.get("got_token") and bool(yield_state.get("allowed")))
            wait = 10.0
            if allow > 0:                                # wake on the silence deadline, not on the next 10 s tick
                wait = min(wait, max(0.05, allow - (time.monotonic() - heard)))
            if poll_yield:                               # notice a newly waiting shorter request promptly
                wait = min(wait, 0.1)
            try:
                line = lines.get(timeout=wait)
            except queue.Empty:
                if allow > 0 and time.monotonic() - heard > allow:
                    raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                       "the request")
                if cancel.is_set() and not stopped:
                    self._send("STOP", epoch=epoch)
                    stopped = True
                maybe_byield()
                now = time.monotonic()
                if not poll_yield or now - last_ping >= 10.0:
                    last_ping = now
                    yield None
                continue
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            heard = time.monotonic()                      # any line is output: T, PP, RESUME, INFO ...
            if on_line is not None:                       # [SSE 2026-11-30] /slots' last activity
                try:
                    on_line(line)
                except Exception:                         # noqa: BLE001 - observability must not break a request
                    pass
            if not line.startswith(("PP ", "INFO")):
                btrace("ctl<", self._ctl_mode, line.strip()[:60])
            if line.startswith("TT "):
                if yield_state is not None:
                    yield_state["got_token"] = True
                    _release_reserved(yield_state)
                for tok_s in line[3:].strip().split(","):
                    if tok_s:
                        on_token(int(tok_s))
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    self._send("STOP", epoch=epoch)
                    stopped = True
                yield False
            elif line.startswith("T "):
                if yield_state is not None:
                    yield_state["got_token"] = True
                    _release_reserved(yield_state)
                on_token(int(line[2:]))
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    self._send("STOP", epoch=epoch)
                    stopped = True
                yield False                              # a token is pending (not a heartbeat)
            elif line.startswith("PP "):
                f = line.split()
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    self.progress = (int(f[1]), int(f[2]))
                    self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                    rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                    read_to = int(f[1])
                    if silence > 0 and rate > 0 and chunk > 0:   # #481: the next chunk, as long as this one
                        allow = max(silence, PP_SLACK * chunk / rate)
                maybe_byield()
                yield None
            elif line.startswith("YIELDED "):
                if yield_state is not None:
                    f = line.split()
                    if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                        yield_state["yielded"] = (int(f[1]), int(f[2]))
            elif line.startswith("DONE"):
                self._parse_done(line)
                self._last_done = line
            elif line.startswith("BADM "):
                f = line.split()
                self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1")
                return
            elif line.startswith("ERR"):
                # [SSE 2026-12-06] ERR *is* the engine's answer (the command was refused): no BADM/DONE follows.
                # Record it so the finally below does not drain 300 s for a line that will never come.
                self._ctl_result = ("err", line)
                raise ValueError(line[4:].strip())
            if line.startswith("DONE") and self._ctl_mode == "solo":
                self._ctl_result = ("done", None)
                return

    def _drain_control(self, until: str, timeout: float = 300.0):
        """After a consumer left early: read the control lines up to the next `until` line (DONE or BADM) so the next
        request does not read this one's leftovers.  Returns that line (None: the engine ended or never answered)."""
        lines = self.lines          # local hardening: captured, so a restart ends this drain at its None
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                line = lines.get(timeout=max(0.1, end - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                return None
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _release_slot_when_done(self, slot: int, epoch: int):
        """A slot whose consumer left: BSTOP it and free it once the engine says BDONE (in the background).
        Local hardening: `epoch` pins this to the engine generation that owned the slot - after a restart the slot
        belongs to the new engine's arrays, and freeing it here would release a slot another request may hold."""
        try:
            self._send(f"BSTOP {slot}", epoch=epoch)
        except EngineDied:
            pass
        sq = self.slot_q[slot]      # captured: a restart replaces self.slot_q with the new engine's queues
        def wait():
            end = time.monotonic() + 600.0
            while time.monotonic() < end:
                try:
                    line = sq.get(timeout=5.0)
                except queue.Empty:
                    continue
                if line is None or line.startswith("BDONE "):
                    break
            if self.epoch != epoch:
                return
            with self.slot_cv:
                self.slot_busy[slot] = False
                self.slot_info[slot] = None              # [SSE 2026-11-30] /slots: the slot is free again
                self.slot_mtp[slot] = None               # [SSE 2026-12-02] drop the engine's last MTP line too
                self.slot_cv.notify_all()
        threading.Thread(target=wait, daemon=True).start()

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, hidden_out=None, priority=1):
        """--batch.  Alone (no slot busy, nobody waiting): the solo path (GEN, with drafts: the fastest stream)
        - and when another request arrives meanwhile, this one is STOPped and continues in a batch slot (BGEN with
        its prompt + what it generated: the engine reuses that prefix).  Otherwise: BGEN into a free slot, then the
        slot's own BT lines until BDONE.  Several requests run at once; the control lines (prompt reading, admission)
        are taken one request at a time.  A consumer that stops early leaves the engine in step: the solo request is
        STOPped and read to its DONE, an admission to its BADM, a slot is BSTOPped and freed at its BDONE."""
        epoch0 = self.epoch         # local hardening: the engine generation this request belongs to
        self.progress = None
        keys = self.sampling_keys(sampling or {})
        out: list[int] = []
        pending: list[int] = []
        my_ctl = self.ctl           # captured: a restart replaces self.ctl, and we must release the lock we took
        # [SSE 2026-12-10] Atomic KV pool token-budget reservation BEFORE acquiring ctl:
        # oversized requests queue here without head-of-line blocking smaller concurrent requests
        # and without racing simultaneous arrivals before ctl_holder/slot_busy is populated.
        kv_ticket: int | None = None
        if int(getattr(self, "kv_budget_tokens", 0) or 0) > 0:
            with self.slot_cv:
                if not self._kv_budget_allows_locked(len(ids)):
                    self.kv_queued += 1
                    sched(f"kv-budget queue: prompt {len(ids)} tok waiting (inflight={self._kv_inflight_tokens_locked()}, budget={self.kv_budget_tokens})")
                    try:
                        last_ping = time.monotonic()
                        while not self._kv_budget_allows_locked(len(ids)):
                            if cancel.is_set():
                                return
                            if self.epoch != epoch0:
                                raise EngineDied("the engine was restarted while this request waited for KV budget")
                            self.slot_cv.wait(timeout=2.0)
                            if time.monotonic() - last_ping >= 10.0:
                                last_ping = time.monotonic()
                                yield None
                    finally:
                        if self.epoch == epoch0:
                            self.kv_queued = max(0, self.kv_queued - 1)
                self._kv_ticket_seq += 1
                kv_ticket = self._kv_ticket_seq
                self._kv_reserved[kv_ticket] = len(ids)

        def _release_kv_ticket():
            nonlocal kv_ticket
            if kv_ticket is not None:
                t = kv_ticket
                kv_ticket = None
                if self.epoch == epoch0:
                    with self.slot_cv:
                        if self._kv_reserved.pop(t, None) is not None:
                            self.slot_cv.notify_all()

        with self.slot_cv:
            self.waiting += 1
        t_wait0 = time.time()
        ctl_acquired = False
        try:
            _ctl_kw = {"prompt_tokens": len(ids), "priority": priority} if isinstance(my_ctl, _CtlPriorityLock) else {}
            while not my_ctl.acquire(timeout=10.0, **_ctl_kw):
                if cancel.is_set():
                    return
                if self.epoch != epoch0:
                    raise EngineDied("the engine was restarted while this request was waiting")
                yield None
            ctl_acquired = True
        finally:
            if self.epoch == epoch0:                     # after a restart this counter belongs to the new engine
                with self.slot_cv:
                    self.waiting -= 1
            if not ctl_acquired:
                _release_kv_ticket()
        if self.epoch != epoch0:                         # took the (old) lock just as the engine was replaced
            my_ctl.release()
            _release_kv_ticket()
            raise EngineDied("the engine was restarted while this request was waiting")
        holding = True
        waited = time.time() - t_wait0
        if waited >= 1.0:
            sched(f"waited {waited:.1f}s for control line (prompt {len(ids)} tok) - prefill/admit serialization")
        btrace("ctl acquired")
        rid = self._next_req()                          # [SSE 2026-11-30] the id /slots shows for this request
        self.ctl_holder = {"request": rid, "started": time.time(), "prompt_tokens": len(ids),
                           "phase": "ctl", "last_at": time.time()}
        slot = None
        prompt, left = ids, int(max_new)
        preempt_on, preempt_min_prompt, preempt_max_waiter, preempt_max_yields = _ctl_preempt_cfg()
        yield_count = 0

        def touch(line: str):
            """[SSE 2026-11-30] any control line is activity: /slots' idle_s must not lie during prefill."""
            t = time.time()
            h = self.ctl_holder
            if h is not None:
                h["last_at"] = t
                if line.startswith("PP "):
                    h["phase"] = "prefill"
            if slot is not None:
                info = self.slot_info[slot]
                if info is not None:
                    info["last_at"] = t
                    if line.startswith("PP "):
                        info["phase"] = "prefill"

        def _reserve_solo_slot() -> int | None:
            nonlocal slot, kv_ticket
            with self.slot_cv:
                # A solo BYIELD parks the read in a slot, so the slot must fit the same KV budget as an
                # admission.  This request's own ticket is excluded while its slot takes over the charge.
                if not self._kv_budget_allows_locked(len(prompt), exclude_ticket=kv_ticket):
                    return None
                b = self._pick_slot_locked(set(), time.monotonic())
                if b is None:
                    return None
                self.slot_busy[b] = True
                self.slot_info[b] = {"request": rid, "started": time.time(),
                                     "prompt_tokens": len(prompt), "generated": 0,
                                     "first_token": None, "phase": "yield-reserve",
                                     "last_at": time.time()}
                if kv_ticket is not None:
                    self._kv_reserved.pop(kv_ticket, None)
                    kv_ticket = None
                    self.slot_cv.notify_all()
                slot = b
                return b

        def _release_solo_slot_reservation():
            """Drop a slot reserved for a solo BYIELD that was never taken (a token arrived first)."""
            nonlocal slot
            with self.slot_cv:
                b = slot
                slot = None
                if b is not None and 0 <= int(b) < len(self.slot_busy):
                    self.slot_busy[int(b)] = False
                    self.slot_info[int(b)] = None
                    self.slot_mtp[int(b)] = None
                self.slot_cv.notify_all()

        def _make_yield_state(slot_value, total):
            if (hidden_out or int(max_new) <= 1 or not (preempt_on and not embeddings and preempt_max_yields > 0
                    and yield_count < preempt_max_yields and total >= preempt_min_prompt)):
                return None
            chunk = int(getattr(self, "prefill_chunk", 0) or 0)
            if chunk <= 0:
                chunk = 1024
            st = {"slot": slot_value, "total": total, "allowed": True,
                  "max_waiter_tokens": preempt_max_waiter, "min_remaining": 2 * chunk,
                  "sent": False, "yielded": None, "got_token": False, "reserved": False, "released": False}
            if slot_value is None:
                st["reserve"] = _reserve_solo_slot
                st["release_reserved"] = _release_solo_slot_reservation
            return st

        def _wait_control_again(yq, total):
            """Generator: wait for the control line after a BYIELD and restore ctl_holder.
            Returns True once acquired; False if the request was cancelled while waiting."""
            nonlocal holding
            with self.slot_cv:
                self.waiting += 1
            t0 = time.time()
            try:
                _kw = ({"prompt_tokens": max(1, total - int(yq)), "priority": priority}
                       if isinstance(my_ctl, _CtlPriorityLock) else {})
                while not my_ctl.acquire(timeout=10.0, **_kw):
                    if cancel.is_set():
                        return False
                    if self.epoch != epoch0:
                        raise EngineDied("the engine was restarted while this request waited to resume")
                    yield None
            finally:
                if self.epoch == epoch0:
                    with self.slot_cv:
                        self.waiting -= 1
            if self.epoch != epoch0:
                my_ctl.release()
                raise EngineDied("the engine was restarted while this request waited to resume")
            holding = True
            waited_r = time.time() - t0
            if waited_r >= 1.0:
                sched(f"waited {waited_r:.1f}s for control line to resume prefill "
                      f"(prompt {total} tok, {yq} read)")
            self.ctl_holder = {"request": rid, "started": time.time(),
                               "prompt_tokens": max(1, total - int(yq)),
                               "phase": "admit", "last_at": time.time()}
            btrace("ctl reacquired for yield resume", slot, yq)
            return True

        phase = "none"            # solo -> (admit -> slot) ; "done" once the engine has finished with this request
        stop_sent = False
        extra = f" hidden_out={hidden_out}" if hidden_out else ""
        try:
            with self.slot_cv:
                alone = not any(self.slot_busy) and self.waiting == 0
            if alone and left >= 1:
                head = (f"GENI {left}{keys}{extra} {embeddings}" if embeddings
                        else f"GEN {left}{keys}{extra}")
                self._send(f"{head} {_ids_csv(prompt)}", epoch=epoch0)
                phase = "solo"
                self._ctl_mode, self._ctl_result = "solo", None
                if self.ctl_holder is not None:          # [SSE 2026-11-30] /slots: the solo request is on the control lines
                    self.ctl_holder["phase"] = "solo"
                def others():
                    if self.epoch != epoch0:
                        return True                          # the engine was replaced: stop instead of reading on
                    with self.slot_cv:
                        return self.waiting > 0
                ystate_solo = _make_yield_state(None, len(prompt))
                for x in self._control(cancel, pending.append, stop_when=others, epoch=epoch0,
                                       prompt_tokens=len(prompt), on_line=touch, yield_state=ystate_solo):
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if x is None:                       # a heartbeat (False: a token, flushed above)
                        yield None
                phase = "none"                          # its DONE is read
                while pending:
                    t = pending.pop(0)
                    out.append(t)
                    yield t
                yielded_solo = ystate_solo.get("yielded") if ystate_solo else None
                if yielded_solo and not ystate_solo.get("got_token"):
                    yslot, yq = yielded_solo
                    yield_count += 1
                    if slot is None and 0 <= int(yslot) < len(self.slot_busy):
                        slot = int(yslot)
                        with self.slot_cv:
                            self.slot_busy[slot] = True
                            self.slot_info[slot] = {"request": rid, "started": time.time(),
                                                    "prompt_tokens": len(prompt), "generated": 0,
                                                    "first_token": None, "phase": "yielded",
                                                    "last_at": time.time()}
                    with self.slot_cv:
                        info = self.slot_info[slot] if slot is not None and slot < len(self.slot_info) else None
                        if isinstance(info, dict):
                            info.update({"phase": "yielded", "last_at": time.time(),
                                         "partial_tokens": int(yq)})
                    if self.epoch == epoch0:
                        held = time.time() - (self.ctl_holder or {}).get("started", time.time())
                        sched(f"yielded solo prefill at {yq}/{len(prompt)} tok after {held:.1f}s for a waiting "
                              f"request (slot {slot}, yield {yield_count}/{preempt_max_yields})")
                    self.ctl_holder = None
                    my_ctl.release()
                    holding = False
                    if self.epoch == epoch0:
                        with self.slot_cv:
                            self.slot_cv.notify_all()
                    if not (yield from _wait_control_again(yq, len(prompt))):
                        return
                    left = int(max_new) - len(out)
                    prompt = list(ids) + out
                else:
                    # No cooperative yield (the solo read finished or a token won the race): an unused
                    # BYIELD reservation must not leak slot_busy or bypass the admission KV-budget check.
                    if slot is not None:
                        _release_solo_slot_reservation()
                    finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                    left = int(max_new) - len(out)
                    if cancel.is_set() or left <= 0 or finish in ("stop", "length") or (out and out[-1] in self.eos_ids):
                        return
                    prompt = list(ids) + out                # promoted: it continues in a batch slot from here
            # a free slot (they free themselves at BDONE, which needs no control lines)
            # [SSE 2026-12-06] the engine may refuse a slot serve believes is free ("no such free slot"): its KV
            # is still a SharedKV donor, or it has not torn down. That ERR is final (no BADM follows), so retry
            # another slot instead of failing the request - this is what keeps the thinking-budget wrap-up alive.
            skip: set[int] = set()
            refusals = 0
            cont = False
            while True:
                if slot is None:
                    with self.slot_cv:
                        while True:
                            now = time.monotonic()
                            slot = self._pick_slot_locked(skip, now)
                            if slot is not None and self._kv_budget_allows_locked(len(prompt), exclude_ticket=kv_ticket):
                                self.slot_busy[slot] = True
                                self.slot_info[slot] = {"request": rid, "started": time.time(),
                                                        "prompt_tokens": len(prompt), "generated": 0,
                                                        "first_token": None, "phase": "admit",
                                                        "last_at": time.time()}
                                if kv_ticket is not None:
                                    self._kv_reserved.pop(kv_ticket, None)
                                    kv_ticket = None
                                break
                            if cancel.is_set():
                                return
                            if self.epoch != epoch0:
                                raise EngineDied("the engine was restarted while this request waited for a slot")
                            if skip and all(self.slot_retry_after.get(b, 0.0) <= now for b in skip):
                                skip.clear()                 # refused slots' cooldowns expired: give them another chance
                            self.slot_cv.wait(timeout=2.0)
                if slot is not None and kv_ticket is not None:   # reserved slot (solo yield/promotion): drop the ticket
                    with self.slot_cv:
                        self._kv_reserved.pop(kv_ticket, None)
                    kv_ticket = None
                sq = self.slot_q[slot]                   # captured: after a restart its None (old pump) ends us
                while not sq.empty():
                    sq.get_nowait()
                head = (f"BGENI {slot} {left}{keys}{extra} {embeddings}" if embeddings
                        else f"BGEN {slot} {left}{keys}{extra}")
                self._send(f"{head} {_ids_csv(prompt)}", epoch=epoch0)
                phase = "admit"
                self._ctl_mode, self._ctl_result = "batch", None
                if self.ctl_holder is not None:          # [SSE 2026-11-30] /slots: admission on the control lines
                    self.ctl_holder["phase"] = "admit"
                with self.slot_cv:
                    info = self.slot_info[slot] if slot < len(self.slot_info) else None
                    if isinstance(info, dict):
                        info.update({"request": rid, "prompt_tokens": len(prompt), "phase": "admit",
                                     "last_at": time.time()})
                        info.pop("partial_tokens", None)
                ystate = _make_yield_state(slot, len(prompt))
                try:
                    for x in self._control(cancel, pending.append, epoch=epoch0, prompt_tokens=len(prompt),
                                           on_line=touch, yield_state=ystate):
                        while pending:
                            yield pending.pop(0)
                        if x is None:
                            yield None
                except ValueError as e:
                    if "no such free slot" not in str(e) or refusals >= 2 * len(self.slot_order):
                        raise
                    refusals += 1
                    skip.add(slot)
                    self.slot_retry_after[slot] = time.monotonic() + 1.0
                    with self.slot_cv:                   # the engine never admitted it: free it locally again
                        self.slot_busy[slot] = False
                        self.slot_info[slot] = None
                        self.slot_mtp[slot] = None
                        self.slot_cv.notify_all()
                    phase = "none"
                    btrace("admit refused, retrying another slot", slot, refusals)
                    slot = None
                    continue
                if ystate is not None and ystate.get("yielded") and not ystate.get("got_token"):
                    yslot, yq = ystate["yielded"]
                    yield_count += 1
                    # The engine stopped the prompt read at yq tokens, parked that prefix in the slot and
                    # answered BADM 0.  Keep the slot reserved for this request; release the control line so
                    # the waiting (shorter) request can prefill, then reacquire and resume from the slot.
                    with self.slot_cv:
                        info = self.slot_info[slot] if slot < len(self.slot_info) else None
                        if isinstance(info, dict):
                            info.update({"phase": "yielded", "last_at": time.time(),
                                         "partial_tokens": int(yq)})
                    if self.epoch == epoch0:
                        held = time.time() - (self.ctl_holder or {}).get("started", time.time())
                        sched(f"yielded prefill at {yq}/{len(prompt)} tok after {held:.1f}s for a waiting request "
                              f"(slot {slot}, yield {yield_count}/{preempt_max_yields})")
                    self.ctl_holder = None
                    my_ctl.release()
                    holding = False
                    if self.epoch == epoch0:
                        with self.slot_cv:
                            self.slot_cv.notify_all()
                    phase = "none"
                    if not (yield from _wait_control_again(yq, len(prompt))):
                        return
                    continue
                cont = bool(self._ctl_result and self._ctl_result[1])
                break
            phase = "slot" if cont else "none"
            if cont:
                info = self.slot_info[slot]
                if info is not None:                     # [SSE 2026-11-30] the slot is admitted, its prompt still reading
                    info["phase"] = "prefill"
                    info["last_at"] = time.time()
            while pending:
                yield pending.pop(0)
            if self.epoch == epoch0:
                # [SSE 2026-12-06] clear the holder BEFORE releasing ctl (while it is still ours): afterwards the
                # next request may acquire ctl and set its own holder, and clearing then would wipe that record.
                # A stale "admit" holder left during a long slot decode could trip the watchdog's holder-idle check.
                held = time.time() - (self.ctl_holder or {}).get("started", time.time())
                if held >= 2.0:
                    sched(f"held control line {held:.1f}s (prompt {len(ids)} tok prefill+admit) - blocks other requests' TTFT")
                self.ctl_holder = None
            my_ctl.release()
            holding = False
            if self.epoch == epoch0:
                with self.slot_cv:
                    self.slot_cv.notify_all()
            if not cont:
                return
            while True:
                try:
                    line = sq.get(timeout=10.0)
                except queue.Empty:
                    if cancel.is_set() and not stop_sent:
                        self._send(f"BSTOP {slot}", epoch=epoch0)
                        stop_sent = True
                    if self.epoch != epoch0:
                        raise EngineDied("the engine was restarted while this request was decoding in a slot")
                    yield None
                    continue
                if line is None:
                    phase = "none"
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                if line.startswith("TB "):
                    if cancel.is_set():
                        if not stop_sent:
                            self._send(f"BSTOP {slot}", epoch=epoch0)
                            stop_sent = True
                        continue
                    toks = [int(x) for x in line.split()[2].split(",") if x]
                    info = self.slot_info[slot]
                    if info is not None and toks:
                        t = time.time()
                        info["generated"] = int(info.get("generated") or 0) + len(toks)
                        info["last_at"] = t
                        info["phase"] = "decoding"
                        if info.get("first_token") is None:
                            info["first_token"] = t
                    for tok_id in toks:
                        yield tok_id
                elif line.startswith("BT "):
                    if cancel.is_set():
                        if not stop_sent:
                            self._send(f"BSTOP {slot}", epoch=epoch0)
                            stop_sent = True
                        continue
                    info = self.slot_info[slot]
                    if info is not None:                 # [SSE 2026-11-30] /slots: per-slot progress
                        t = time.time()
                        info["generated"] = int(info.get("generated") or 0) + 1
                        info["last_at"] = t
                        info["phase"] = "decoding"
                        if info.get("first_token") is None:
                            info["first_token"] = t
                    yield int(line.split()[2])
                elif line.startswith("BDONE "):
                    phase = "none"
                    f = line.split()
                    if len(f) >= 5 and isinstance(self.last, dict):
                        self.last = {**self.last, "finish": f[3], "decode_ms": float(f[4])}
                    return
        finally:
            # a consumer that left early (or an error): keep the engine and this server in step
            btrace("finally phase", phase, "slot", slot, "holding", holding)
            try:
                # [SSE 2026-12-06] an ERR is the engine's final answer: nothing more follows for this command.
                # Draining for DONE/BADM then waited the full 300 s holding ctl, parking every other request
                # while the engine sat idle (the "GPU asleep, TTFT forever" stall). Only drain when unanswered.
                answered_err = bool(self._ctl_result and self._ctl_result[0] == "err")
                if phase == "solo":
                    if not answered_err:
                        self._send("STOP", epoch=epoch0)
                        self._drain_control("DONE")
                elif phase == "admit" and not answered_err:
                    line = self._drain_control("BADM")
                    if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
                        phase = "slot"
            except EngineDied:
                pass
            if holding:
                my_ctl.release()
                if self.epoch == epoch0:                     # after a restart this belongs to the new engine
                    self.ctl_holder = None                   # [SSE 2026-11-30] /slots: the control lines are free
            _release_kv_ticket()
            if slot is not None and self.epoch == epoch0:    # local hardening: never touch a restarted engine's slots
                if phase == "slot":
                    self._release_slot_when_done(slot, epoch0)    # freed at its BDONE
                else:
                    with self.slot_cv:
                        self.slot_busy[slot] = False
                        self.slot_info[slot] = None          # [SSE 2026-11-30] /slots: the slot is free again
                        self.slot_mtp[slot] = None           # [SSE 2026-12-02] drop the engine's last MTP line too
                        self.slot_cv.notify_all()

    def _session_admin_cmd(self, cmd: str, expect: str, timeout: float = 300.0) -> str:
        """Send a control-line session command (SNAP/REST) while holding the ctl lock and read its answer."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        epoch0 = self.epoch
        got = self.ctl.acquire(timeout=30.0)
        if not got:
            raise TimeoutError("control line busy")
        try:
            self._send(cmd, epoch=epoch0)
            deadline = time.monotonic() + float(timeout)
            while time.monotonic() < deadline:
                try:
                    line = self.lines.get(timeout=1.0)
                except queue.Empty:
                    if not self.alive():
                        raise EngineDied("the engine stopped during a session checkpoint command")
                    continue
                if line is None:
                    raise EngineDied("the engine stopped during a session checkpoint command")
                if line.startswith(expect):
                    return line.strip()
                if line.startswith("ERR "):
                    raise ValueError(line.strip()[4:])
            raise TimeoutError("session checkpoint command timed out")
        finally:
            try:
                self.ctl.release()
            except Exception:
                pass

    def session_checkpoint_save(self, slot: int, path: str, timeout: float = 300.0) -> str:
        if "\n" in str(path) or "\r" in str(path):
            raise ValueError("checkpoint path must be a single line")
        return self._session_admin_cmd(f"SNAP {int(slot)} {path}", "SAVED ", timeout=timeout)

    def session_checkpoint_load(self, path: str, slot: int, timeout: float = 300.0) -> str:
        if "\n" in str(path) or "\r" in str(path):
            raise ValueError("checkpoint path must be a single line")
        return self._session_admin_cmd(f"REST {int(slot)} {path}", "LOADED ", timeout=timeout)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, hidden_out=None, priority=1):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new.
        ``hidden_out`` asks the qwen35 single-request path to write every fed prompt/generated token's hidden state
        to a HID1 stream (model plugins such as MiniCPM-o TTS consume it)."""
        if getattr(self, "batch", 0):
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings, hidden_out=hidden_out,
                                             priority=priority)
            return
        self.progress = None
        self.prefill_tok_s_mean = None
        extra = f" hidden_out={hidden_out}" if hidden_out else ""
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})}{extra} {embeddings}" if embeddings else \
            f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}{extra}"
        try:
            self.proc.stdin.write(f"{head} {_ids_csv(ids)}\n")
            self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        # #481: how long the engine may stay silent from here.  Until the first line: the request's first prompt
        # chunk at the slowest prompt reading on top of silence_s; a PP line resets it to its own chunk's time.
        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        try:
            while True:
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True                       # no STOP and no drain: nothing is listening
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    line = self.lines.get(timeout=wait)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if wait >= 10.0:
                        yield None                        # the 10 s heartbeat (the deadline's short waits are not)
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()                  # any line is output: T, PP, RESUME, INFO ...
                if line.startswith("TT "):
                    allow = silence
                    if cancel.is_set():
                        return
                    for tok_s in line[3:].strip().split(","):
                        if tok_s:
                            yield int(tok_s)
                elif line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    yield int(line[2:])
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))             # prompt progress, one per chunk: also a heartbeat (the
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:   # #481: the next chunk, as long as this one
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("RESUME "):          # the reused tokens: the first chunk starts after them
                    try:
                        read_to = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    raise ValueError(line[4:].strip())
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                if self.can_stop:
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                # #481: never an untimed wait here - it holds the request FIFO, and an engine that lost step never
                # answers.  An engine that honours STOP gets the current allowance in all (a STOP during a prompt
                # chunk is seen after it); an older one runs on to max_new, so each line only has to come in time.
                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if left is not None and left <= 0:
                            raise queue.Empty
                        line = self.lines.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()

    def _silent(self, what: str) -> EngineSilent:
        """#481: end an engine that lost step with the server (its main thread waits for a command the server never
        sends), so the next request starts it again: killed now, its GPU and RAM go back with the process."""
        self.silent_note = ("The engine and the server lost step (issue #481; a very slow PC can raise "
                            "\"engine_silence_s\" in the config, 0 = wait forever). If it happens again, please add "
                            "the end of the engine log to github.com/Niko1221/Strata/issues/481.")
        self.ended = True                               # not alive from now: the next request restarts it
        proc = self.proc
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart() -> close() handles one that is still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def close(self):
        """End the engine process: QUIT first (the engine frees its memory itself - unpinning tens of GB can take
        a while), then terminate, then kill, each given 20 s.  Raises EngineStuck when it still runs after all three."""
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()  # Windows' detached stdin reader must see EOF before shutdown
                    self.proc.wait(timeout=20)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self.proc.terminate()
                    self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                raise EngineStuck("Strata is still releasing GPU/RAM; retry unloading after it exits") from None
        except OSError:
            pass
        finally:
            if self.proc.poll() is not None:
                if self.pump is not None:
                    self.pump.join(timeout=2)
                self.proc.stdin.close()
                self.proc.stdout.close()
                if self.log not in (None, subprocess.DEVNULL):
                    self.log.close()
                self.proc = None
                self.ended = True
                self.progress, self.last = None, {}
