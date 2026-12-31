"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine strata --config strata.json --port 8080   (the real engine, resident)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `strata-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.
Requests whose prompt plus max tokens exceed the engine's context are REJECTED with 400, never truncated.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import argparse
import contextlib
import collections
import base64
from collections import OrderedDict
import faulthandler
import hashlib
import hmac
import codecs
import ctypes
import json
import os
import queue
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
for _cand in (ROOT.parent, Path("/home/cloud")):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
from serve.frontend import (ChatTemplate, Event, OutputParser, SPECIAL_MARKER,  # noqa: E402
                            anthropic_to_messages, control_token_literals, images_of,
                            openai_to_messages, sanitize_prompt_inputs)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve.winjob import contain  # noqa: E402
from serve.structured import StructuredOutputError, prepare_format, validated_json  # noqa: E402
from serve.priority_lock import PriorityRLock, priority_of  # noqa: E402

IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
# #123: what closes the thinking when it reaches reasoning_budget_tokens (the model's own end-of-thinking tag after it)
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")
CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
# #481: a running request whose engine prints nothing (no T, PP or any other line) for this long has lost step with the
# server (the engine's main thread waits, untimed, for its next command): the engine is ended and the request fails;
# the next request starts it again.  The config's "engine_silence_s" sets it (0: wait forever, as before).
ENGINE_SILENCE_S = 300.0
# ... except while a prompt is read: a PP line comes once per chunk (up to 32768 tokens with --prefill auto, issue
# #282), and the slowest PCs read ~100 tok/s, so a first chunk can take minutes before the first line.  Until the first
# PP the wait adds the chunk's tokens at PP_FLOOR_TOK_S; after one, a chunk may take PP_SLACK x the last one's time.
PP_CHUNK_MAX = 32768
PP_FLOOR_TOK_S = 50.0
PP_SLACK = 3.0


# ------------------------------------------------------------------------------------------------ engines

# [SSE Stage 3 2026-12-10] Modular adapter re-exports from maas/llm/adapters/strata_serve/
from maas.llm.adapters.strata_serve import (  # noqa: E402,F401
    ByteTokenizer,
    DRAFT_HEAD_FAIL,
    DRAFT_HEAD_HINT,
    Detokenizer,
    ENGINE_REQUEST,
    EOS_IDS,
    Engine,
    EngineDied,
    EngineSilent,
    EngineStarting,
    EngineStuck,
    GpuBusy,
    MockEngine,
    ModelBusy,
    StrataEngine,
    Vision,
    _echoing,
    _is_ip,
    _is_json,
    _name_in,
    allowed_hosts_of,
    anthropic_collect,
    anthropic_events,
    btrace,
    child_env,
    clean_shared_defaults,
    desktop_vram_note,
    echo_requests,
    engine_args,
    engine_silence_s,
    experts_loading_words,
    gpu_list,
    hip_visible,
    host_allowed,
    host_name,
    host_names_for,
    lan_addresses,
    learned_profile_args,
    linux_desktop,
    narrate_start,
    openai_chunks,
    openai_collect,
    origin_allowed,
    origins_of,
    parse_slot_info,
    profile_shape,
    sampling_defaults_from_config,
    sched,
    start_failure_hint,
    start_log_tail,
    structured_chunks,
    vision_env,
    warn_tight_ram,
)

class _TokenIds(list):
    """list[int] carrying an optional pre-joined IPC CSV string (100% compatible with plain list)."""
    __slots__ = ("_csv",)

    def __init__(self, iterable=(), csv: str | None = None):
        super().__init__(iterable)
        self._csv = csv


class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        # [SSE opt 2026-12-14] Exact special-token boundary LRU cache for multi-turn prompts (100% bit-exact):
        # <|im_start|> is an atomic special token under parse_special=True, so splitting before <|im_start|>
        # produces bit-identical BPE output while cutting 100K multi-turn tokenize+IPC join from ~86ms to ~2ms.
        self._tok_cache: OrderedDict[tuple[int, bytes], tuple[str, list[int], str]] = OrderedDict()
        self._tok_cache_lock = threading.Lock()
        self._tok_split_marker = ""
        try:
            if len(tokenizer.encode("<|im_start|>", parse_special=True)) == 1:
                self._tok_split_marker = "<|im_start|>"
        except Exception:
            self._tok_split_marker = ""
        # Control-token literals in user content are escaped before tokenizing (see frontend.py): a model
        # that quotes "<|im_end|>" must not be able to emit the real EOS id and end the turn mid-thinking.
        self.prompt_specials = control_token_literals(tokenizer)
        self.escape_special = os.environ.get("STRATA_ESCAPE_SPECIAL", "1").strip().lower() not in (
            "0", "false", "off", "no")
        self.escaped = {"calls": 0, "literals": 0}    # requests / literals escaped since start
        self.stops_while_reasoning = 0                # finishes in the reasoning state with no answer (#...)
        self.aliases: list[str] = []                  # #297: other names of the model (the config's `aliases`)
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        # [SSE merge 2026-10-26] the model family ("deepseek41" or None): set_family() switches the output parser
        # and the reasoning_effort words; the Qwen lanes' behavior is unchanged when it is None
        self.family = None
        self.parser_cls = None
        # Priority-aware re-entrant lock: voice/full-duplex (priority 0) > normal (1) > FC non-spoken/think/tool (2).
        # See serve/priority_lock.py; keeps RLock's context-manager / acquire / release API.
        self.fifo = PriorityRLock()
        # --batch: ordinary OpenAI/Anthropic requests leave one engine slot free for voice/plugin traffic
        _batch = int(getattr(engine, "batch", 0) or 0)
        self.normal_gate = threading.Semaphore(max(1, _batch - 1)) if _batch > 0 else None
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        # #321: browser pages of these origins may call /v1/* (CORS; "*" = any page - only with an api_key that
        # matters); empty = no CORS headers at all, as before
        self.cors_origins: list[str] = []
        # #321: origins that count as Strata's own page for /settings and MCP tools, e.g. the web app reached through a
        # reverse proxy or tunnel whose Host differs ("https://strata.example.com"); never a wildcard
        self.trusted_origins: list[str] = []
        # DNS rebinding: extra Host names this server answers to (the config's allowed_hosts, $STRATA_ALLOWED_HOSTS;
        # "*" = any), and every name it answers to, which serve() works out from the address it listens on
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        # [SSE 2026-11-03] running / owner：并发时单靠 busy 会互相清掉（谁先结束谁清掉别人的 busy），
        # /v1/status 的 activity.in_flight 就会在明明有请求时读成 0 —— 监控页「在途 5 / 生成中 1 / 速度 0」
        # 的错乱就是它。running 是「本进程里已经开始跑的请求数」，只由各请求自己加减。
        self.status = {"busy": False, "queued": 0, "running": 0}   # what the model is doing right now
        # MaaS plugin layer: model plugin owns model-specific prompt/modality/speech details; protocol
        # plugins add wire protocols (omni HTTP/SSE, realtime WS full-duplex) over this Service.
        self.model_plugin = None
        self.protocol_plugins = []
        self.plugin_config = {}
        self.plugin_env = None
        self.rate = collections.deque(maxlen=32)        # (time, generated) samples for the live tok/s window
        # #332: the API request monitor (/api-monitor) keeps the last 100 requests' prompts and answers in memory,
        # so it is off unless the config's "api_monitor" (or --api-monitor) turns it on
        self.api_monitor = False
        self.api_requests = collections.deque(maxlen=100)  # bounded I/O in memory; no headers or API keys
        self.request_trace = threading.local()
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "drafts_offered": 0, "drafts_accepted": 0}   # #457: the MTP drafts, summed where reported
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        # sharing the GPU with other programs (all off by default): unload the engine after this many idle seconds,
        # only start it again when this much VRAM is free, and run this command first (e.g. to unload another
        # server's model); the next request after an unload starts the engine again
        self.idle_unload_s = 0
        self.min_free_vram_mib = 0
        self.before_load = None
        self.reasoning_budget_tokens = 0                 # #123: the config's default thinking budget (0: none)
        self.anthropic_think_unasked = True               # #278: "anthropic_thinking": "on_request" -> False
        self.stop_ids = set(tokenizer.encode(IM_END, parse_special=True) +
                            tokenizer.encode("<|endoftext|>", parse_special=True))

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    def set_family(self, family) -> None:
        """[SSE merge 2026-10-26] the model family (mirrors upstream serve/server.py 3926-3949): "deepseek41"
        routes the streamed text through the DSML tool-call parser (serve/dsml.py), stops on DeepSeek's own end
        token, and turns the DS effort words into the numbers its template expects. None = today's behavior."""
        self.family = family if family in (None, "deepseek41") else None
        if self.family == "deepseek41":
            from serve import dsml
            self.parser_cls = dsml.DsmlOutputParser
            ds_end = self.tok.encode("<｜end▁of▁sentence｜>", parse_special=True) if hasattr(self.tok, "encode") else []
            if len(ds_end) == 1:                       # DeepSeek's end token is one id; a literal would be text
                self.stop_ids = {ds_end[0]}
        else:
            self.parser_cls = None

    def ds_kwargs(self, kwargs: dict) -> dict:
        """[SSE merge 2026-10-26; 1214 update 2026-12-15] DeepSeek's chat template takes reasoning_effort as 1..100;
        the request may use the model card's words (low/minimal 50, medium/high/xhigh 75, max 100, default high);
        "none" = no thinking (1214's template: low 50 / high 75 / max 100, OpenAI aliases minimal/medium/xhigh 50/75/75)."""
        if self.family != "deepseek41":
            return kwargs
        kw = dict(kwargs)
        eff = kw.get("reasoning_effort")
        # "xhigh" is OUR frontend's normalization of "high" (Qwen dialect, frontend.py ~217): the DeepSeek
        # template rejects it, so it maps back to the DS card's high (75). 2026-10-26 speed test found this.
        # 1214's official chat template maps medium -> 75 (1017 used 62) and accepts minimal -> 50.
        words = {"minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
        if isinstance(eff, str) and eff.strip().lower() == "none":
            kw.pop("reasoning_effort", None)
            kw["enable_thinking"] = False
        elif isinstance(eff, str) and eff.strip().lower() in words:
            kw["reasoning_effort"] = words[eff.strip().lower()]
        elif isinstance(eff, str) and eff.strip().isdigit():
            kw["reasoning_effort"] = int(eff.strip())
        return kw

    def set_aliases(self, aliases) -> None:
        """#297: the config's `aliases` - a list of names (or one comma-separated string), like llama-server's --alias.
        ValueError for anything else."""
        if aliases is None:
            aliases = []
        if isinstance(aliases, str):
            aliases = aliases.split(",")
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError(f"aliases={aliases!r}: expected a list of model names")
        names = []
        for x in (x.strip() for x in aliases):
            if x and x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        return [self.model, *self.aliases]

    def engine_identity(self) -> dict:
        """The exact engine build behind this server: profile name, semantic version, auto build number,
        build time and binary hash.  This is what tells a developer whether a rebuild/switch actually
        took effect (the semantic version 0.1.38 is the same for legacy and ssebed)."""
        info = getattr(self.engine, "info", {}) or {}
        return {
            "name": info.get("engine_name"),
            "version": info.get("version"),
            "build": info.get("build"),
            "built_at": info.get("build_at"),
            "sha256": info.get("build_sha"),
        }

    def engine_version(self) -> str:
        """One human-readable string, e.g. `ssebed-0.1.38-b17` (legacy without a manifest: `legacy-0.1.38-sha.xxxx`)."""
        ident = self.engine_identity()
        name = str(ident.get("name") or "engine")
        version = str(ident.get("version") or "unknown")
        build = ident.get("build")
        if build is not None:
            return f"{name}-{version}-b{build}"
        sha = ident.get("sha256")
        return f"{name}-{version}-sha.{str(sha)[:8]}" if sha else f"{name}-{version}"

    def model_for(self, req) -> str:
        """The name to answer with: the request's own when it is the model's name or an alias (#297), else the model's.
        Other names are still served, as before."""
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model

    def reasoning_budget(self, req) -> int | None:
        """#123: the most tokens this request may think, or None: the request's `reasoning_budget_tokens`, else the
        config's.  0 (or less) means no budget, so a request can turn a configured one off.  ValueError (a 400) for
        anything that is not a whole number."""
        value = (req or {}).get("reasoning_budget_tokens") if isinstance(req, dict) else None
        if value is None:
            value = self.reasoning_budget_tokens
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
        return value if value > 0 else None

    def _vision_down(self) -> bool:
        return self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()

    def free_vram_mib(self) -> int | None:
        """Free VRAM on the engine's (first) GPU, from NVML (AMD backend: amdgpu's sysfs files, #301); None when it can't
        be read (then nothing is refused)."""
        try:
            if getattr(self, "backend", None) == "hip":
                from serve.telemetry import free_vram_mib
                return free_vram_mib(int(getattr(self, "gpu_index", 0) or 0), amd=True)
            from serve.telemetry import _Nvml
            nv = _Nvml(int(getattr(self, "gpu_index", 0) or 0))
            if not nv.ok():
                return None
            m = nv.Mem()
            if nv.lib.nvmlDeviceGetMemoryInfo(nv.dev, ctypes.byref(m)) != 0:
                return None
            return int(m.free >> 20)
        except Exception:
            return None

    def ensure_loaded(self):
        """Start the engine if it is not running (unloaded, or it died - issue #27), after the before_load hook and
        the free-VRAM check.  The caller holds self.fifo."""
        if self.loaded() and not self._vision_down():
            return
        if self.before_load:
            cmd = self.before_load
            print(f"[strata] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            try:
                subprocess.run(cmd, shell=isinstance(cmd, str), timeout=120, stdin=subprocess.DEVNULL)
            except (OSError, subprocess.SubprocessError) as e:
                print(f"[strata] the before_load command failed ({e}); loading anyway", flush=True)
        if self.min_free_vram_mib:
            free = self.free_vram_mib()
            deadline = time.time() + 15                 # memory another process just gave back can take a moment
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free")
        if self._vision_down():                         # first, as at a start: a GPU encoder takes its VRAM before
            print("[strata] starting the vision encoder again ...", flush=True)   # the engine sizes its cache
            self.vision.restart()
        if self.loaded():
            return
        if getattr(self.engine, "unloaded", False):
            print("[strata] loading the model again (it was unloaded) ...", flush=True)
        else:
            code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
            print(f"[strata] the engine had stopped (exit code {code}); starting it again "
                  "(a minute or two) ...", flush=True)
        self.engine.restart()
        print("[strata] the engine is running again", flush=True)

    def _say_died(self, e: Exception) -> None:
        """The server window's line for an engine that died (or was ended, #481) in the middle of a request."""
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        print(f"[strata] {e}. {note} The next request starts the engine again."
              f"{' Its log: ' + log if log else ''}", flush=True)

    def load(self):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
        # a request is on its way: the idle thread must not unload between this and the request's own start
        self.last_request_at = time.time()
        if self.loaded() and not self._vision_down():
            return
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        with self.fifo:
            loading = time.perf_counter()
            if trace is not None:
                with self.status_lock:
                    trace["queue_s"] += round(loading - waiting, 3)
                    trace["state"] = "loading"
            try:
                self.ensure_loaded()
            finally:
                if trace is not None:
                    with self.status_lock:
                        trace["load_s"] += round(time.perf_counter() - loading, 3)
                        trace["state"] = "queued"

    def unload(self, idle_for: float | None = None) -> str:
        """Stop the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, or
        with idle_for: one ran more recently than that) or "unsupported"."""
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            engine = self.engine
            # Local hardening (PR #559 review): in --batch mode requests do not take the fifo, so the status flags
            # alone can miss one that is waiting for the control lines, reading a prompt, or decoding in a slot.
            if getattr(engine, "batch", 0) and (
                    engine.waiting > 0 or engine.ctl.locked() or any(engine.slot_busy)):
                return "busy"
            if not self.engine.alive():
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()
            print(f"[strata] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
                  "the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def start_idle_unload(self):
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[strata] the model unloads after {self.idle_unload_s} s without requests", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, self.idle_unload_s / 4)))
                try:
                    self.unload(idle_for=self.idle_unload_s)
                except EngineStuck as e:                # tried again at the next turn; the thread keeps running
                    print(f"[strata] idle unload: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[strata] could not save the shared settings: {e}", flush=True)
        return self.shared

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        if not s:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        effort = s.get("reasoning_effort")
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if not req.get("reasoning_effort") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip")

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating."""
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            s = dict(self.status)
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        return s["generated"] / max(1e-6, time.time() - s["first_token"])

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def begin_request(self, path, req):
        """#332: a monitor record for this request, or None when the monitor is off (nothing is kept then)."""
        if not self.api_monitor:
            return None
        raw = json.dumps(req, ensure_ascii=False, indent=2)
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") or self.model,
                  "started_at": time.time(), "state": "queued", "stream": bool(req.get("stream")),
                  "response_format": (req.get("response_format") or {}).get("type")
                  if isinstance(req.get("response_format"), dict) else None,
                  "input": raw[:262144], "input_truncated": len(raw) > 262144,
                  "output": "", "reasoning": "", "output_truncated": False, "reasoning_truncated": False,
                  "queue_s": 0.0, "load_s": 0.0, "first_token_s": None,
                  "_clock": time.perf_counter()}
        with self.status_lock:
            self.api_requests.append(record)
        self.request_trace.record = record
        return record

    def request_records(self, request_id=None):
        with self.status_lock:
            records = list(self.api_requests)
            if request_id:
                record = next((r for r in records if r["id"] == request_id), None)
                if record is None:
                    return None
                return {k: v for k, v in record.items() if not k.startswith("_")}
            return [{k: v for k, v in r.items()
                     if k not in ("input", "output", "reasoning", "response") and not k.startswith("_")}
                    | {"wallclock_s": r.get("wallclock_s", round(time.perf_counter() - r["_clock"], 3))}
                    for r in reversed(records)]

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            hist = list(self.history)
            totals = dict(self.totals)
            escaped = dict(self.escaped)
            stops_while_reasoning = self.stops_while_reasoning
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        engine = {"model": self.model, "max_context": self.engine.max_context, "images": self.vision is not None,
                  **dict(getattr(self.engine, "info", {}) or {})}
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        return {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
                "requests_kept": len(hist), "totals": totals, "prompt_escapes": escaped,
                "stops_while_reasoning": stops_while_reasoning,
                "hardware": tel["now"], "hardware_static":
                tel["static"], "history": tel["history"], "time": now}

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            escaped = dict(self.escaped)
            stops_while_reasoning = self.stops_while_reasoning
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        def card(x):
            """One telemetry card reading in the status spelling (MiB / % / °C / W), its number and model kept."""
            return {"index": x.get("index"), "name": x.get("name"),
                    "used_mib": scaled(x.get("mem_used"), 2 ** 20), "total_mib": scaled(x.get("mem_total"), 2 ** 20),
                    "util_pct": x.get("util"), "temp_c": x.get("temp"), "power_w": x.get("power"),
                    "power_limit_w": x.get("power_limit"), "pcie_gen": x.get("pcie_gen"),
                    "pcie_gen_max": x.get("pcie_gen_max"), "pcie_width": x.get("pcie_width"),
                    "pcie_rx_mb": x.get("pcie_rx_mb"), "pcie_tx_mb": x.get("pcie_tx_mb")}

        busy, ctx = bool(s.get("busy")), self.engine.max_context
        images = self.vision is not None
        # [SSE 2026-11-30] 逐槽快照（serve 视角）：批槽状态以前只有单路，事故时看不到“哪个槽卡住”。
        slot_view = getattr(self.engine, "slots_status", None)
        slot_view = slot_view() if callable(slot_view) else {}
        return {
            "service": "strata", "model": self.model,
            "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
            "engine_version": self.engine_version(), "engine_build": self.engine_identity(),
            "prompt_escapes": escaped, "stops_while_reasoning": stops_while_reasoning,
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": False, "stream_buffered": True},
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            # local fix (PR #559 left this at 1): the real slot count, so clients can size their rate limits
            "concurrency": {"serving": max(1, getattr(self.engine, "batch", 0)),
                            "requested": max(1, getattr(self.engine, "batch", 0)),
                            "waiting": slot_view.get("waiting"),
                            "kv_budget_tokens": slot_view.get("kv_budget_tokens"),
                            "kv_inflight_tokens": slot_view.get("kv_inflight_tokens"),
                            "kv_queued": slot_view.get("kv_queued"),
                            "slots": slot_view.get("slots") or [],
                            "ctl_holder": slot_view.get("ctl_holder"),
                            "scheduler": self.fifo.stats() if hasattr(self.fifo, "stats") else None},
            "dialects": ["/v1/chat/completions", "/v1/messages"],
            "vision": {"enabled": images, "available": images, "error": None},
            "activity": {"requests": totals["requests"] + int(busy),
                         # [SSE 2026-11-03] 在途 = 已开始跑的 + 排队的；原先只看 busy，并发时会被别的请求清成 0
                         "in_flight": int(s.get("running") or 0) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power"),
                        "power_limit_w": hw.get("gpu_power_limit")} if static.get("gpu_name") else None,
                # every card this process sits on, each with its own number: "gpu" above is their total/mean (a
                # layer split, issue #112) or just that one card.  A Monitor with two lanes on two identical cards
                # cannot tell them apart from the numbers alone - serve/telemetry.py's sample() says why.
                "gpus": [card(x) for x in hw.get("gpus") or []],
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def sanitize_prompt_inputs(self, messages, tools, count=True):
        """Escape control-token literals in user content before the chat template is rendered.

        Without this a tool result quoting "<|im_end|>" becomes the real CONTROL token in the prompt;
        the model repeating that line can emit the EOS id and the engine ends the turn mid-thinking
        ("only thinking, no answer") or truncates a tool call.  `count=False` is for the token-count
        endpoint, whose result must match the prompt but should not inflate the per-request metric.
        """
        if not self.escape_special or not self.prompt_specials:
            return messages, tools
        messages, tools, n = sanitize_prompt_inputs(messages, tools, self.prompt_specials)
        if n and count:
            with self.status_lock:
                self.escaped["calls"] += 1
                self.escaped["literals"] += n
            if os.environ.get("STRATA_DEBUG"):
                print(f"[strata] escaped {n} special-token literal(s) in the prompt", flush=True)
        return messages, tools

    def encode_prompt(self, prompt: str) -> list[int]:
        """Bit-exact prompt tokenization with per-message <|im_start|> LRU caching + IPC CSV caching."""
        marker = self._tok_split_marker
        if not marker or len(prompt) < 512 or marker not in prompt:
            ids = self.tok.encode(prompt, parse_special=True)
            return _TokenIds(ids)
        parts = prompt.split(marker)
        if len(parts) <= 1:
            return _TokenIds(self.tok.encode(prompt, parse_special=True))
        out_ids: list[int] = []
        out_csv: list[str] = []
        cache = self._tok_cache
        lock = self._tok_cache_lock
        for i, part in enumerate(parts):
            seg = part if i == 0 else (marker + part)
            if not seg:
                continue
            seg_len = len(seg)
            if 32 <= seg_len <= 524288:
                key = (seg_len, hashlib.blake2b(seg.encode("utf-8"), digest_size=16).digest())
                with lock:
                    hit = cache.get(key)
                    if hit is not None and hit[0] == seg:
                        cache.move_to_end(key)
                        s_ids, s_csv = hit[1], hit[2]
                    else:
                        s_ids = s_csv = None
                if s_ids is None:
                    s_ids = self.tok.encode(seg, parse_special=True)
                    s_csv = ",".join(map(str, s_ids))
                    with lock:
                        cache[key] = (seg, s_ids, s_csv)
                        cache.move_to_end(key)
                        if len(cache) > 2048:
                            cache.popitem(last=False)
            else:
                s_ids = self.tok.encode(seg, parse_special=True)
                s_csv = ",".join(map(str, s_ids))
            out_ids.extend(s_ids)
            if s_csv:
                out_csv.append(s_csv)
        return _TokenIds(out_ids, csv=",".join(out_csv))

    def prepare(self, messages, tools, kwargs, max_new=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context."""
        kwargs = self.ds_kwargs(kwargs)   # [SSE merge 2026-10-26] DS effort words -> numbers / "none" -> no thinking
        if self.model_plugin is not None:
            return self.model_plugin.prepare(self, messages, tools, kwargs, max_new)
        # Compute the image sources from the original messages: sanitizing must not touch a data URL or
        # base64 blob.  Then escape control-token literals so the model cannot emit a real EOS by quoting.
        images = images_of(messages)
        if self.model_plugin is None:
            # legacy behaviour for text/image models: audio parts are ignored by the template (a model
            # plugin, e.g. MiniCPM-o, receives the original messages and handles audio/video itself)
            from serve.frontend import strip_audio_parts
            for _m in messages:
                _c = _m.get("content")
                if isinstance(_c, list) and any(isinstance(_p, dict) and _p.get("type") in
                                               ("video", "video_url", "input_video") for _p in _c):
                    raise ValueError("video input requires a model plugin that expands video frames (e.g. minicpmo)")
            messages = strip_audio_parts(messages)
        messages, tools = self.sanitize_prompt_inputs(messages, tools)
        prompt = self.template.render(messages, tools=tools, **kwargs)
        ids = self.encode_prompt(prompt)
        self.embeddings.path = None
        if images:
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images")
            pad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]
            start = self.tok.encode(VISION_START, parse_special=True)[0]
            # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
            # run on the GPU at the same time - an encode during a running request left that request stuck at
            # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
            # same FIFO as the requests.
            with self.fifo:
                encoded = [self.vision.encode(src) for src in images]
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
            literal = self.tok.encode(IMAGE_PAD, parse_special=False)
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == pad and j > 0 and ids[j - 1] == start and k < len(encoded):
                    out += [pad] * encoded[k][1]
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                raise ValueError("the prompt and its images do not match")
            ids = out
            combined = self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.sve"
            with open(combined, "wb") as f:
                for path, _ in encoded:
                    f.write(path.read_bytes())
            self.embeddings.path = combined
        if self.engine.max_context <= 0:                # #344: (re)starting, not a prompt that is too long
            raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = self.engine.max_context - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise ValueError(f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                 f"({self.engine.max_context}); requests are never truncated")
            max_new = room
        elif max_new > room:
            if not self.fit_max_tokens:
                raise ValueError(f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                 f"({self.engine.max_context}); requests are never truncated. Send a smaller "
                                 f"max_tokens (at most {max(0, room)} here), or add \"fit_max_tokens\": true to the "
                                 "model's strata-<model>.json to shorten it to the room left (#545)")
            max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
        return ids, kwargs.get("enable_thinking", True) is not False, max_new

    def fit_thinking_near_limit(self, req, kw, messages, tools, ids, thinking, max_new, max_req):
        """#6460: Claude Code's auto-compaction summary omits `thinking` and runs near the context limit.
        Unasked thinking can burn the little remaining output room and produce an empty summary
        ("summarization produced empty response").  Near the ceiling, turn unasked thinking off (re-rendering the
        prompt without it), and cap an explicit budget so the wrap-up and a real answer still fit."""
        ctx = int(getattr(self.engine, "max_context", 0) or 0)
        if not thinking or ctx < 32768 or len(ids) < int(ctx * 0.85):
            return req, kw, ids, thinking, max_new
        effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
        asked = (req.get("thinking") is not None or bool(effort) or bool(req.get("reasoning_effort"))
                 or bool(reasoning.get("effort")) or bool(ctk.get("reasoning_effort"))
                 or ctk.get("enable_thinking") is True)
        budget = self.reasoning_budget(req) if asked else None
        if asked and not budget:
            return req, kw, ids, thinking, max_new
        if asked and budget:
            reserve = min(4096, max(1, max_new // 3))
            wrap = len(self.tok.encode(REASONING_WRAP_UP, parse_special=True))
            allowed = max_new - reserve - wrap
            if allowed >= 1:
                if budget > allowed:
                    req = dict(req)
                    req["reasoning_budget_tokens"] = allowed
                return req, kw, ids, thinking, max_new
        kw_no = {**kw, "enable_thinking": False}
        try:
            ids2, thinking2, max_new2 = self.prepare(messages, tools, kw_no, max_req)
        except ValueError:
            return req, kw, ids, thinking, max_new
        if thinking2:
            return req, kw, ids, thinking, max_new
        req2 = dict(req)
        req2.pop("reasoning_budget_tokens", None)
        return req2, kw_no, ids2, thinking2, max_new2

    def _note(self, n, evs):
        with self.status_lock:
            s = self.status
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            self.rate.append((time.time(), n))          # the live rate's window over the last RATE_WINDOW_S
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
            print(f"[strata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(1e-6, now - s["first_token"])
            print(f"[strata] {s['phase']}: {s['generated']} of max {s.get('max_tokens')} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    def generate_raw(self, ids, max_new, sampling=None, embeddings=None, hidden_out=None, cancel=None,
                     stop_ids=None, stop_box=None, on_token=None, priority="normal"):
        """Run one generation for protocol plugins -> (generated ids without stop tokens, finish).
        Serialized through the priority-aware FIFO; respects EOS/stop ids.
        ``stop_ids`` overrides the default stop set; when ``stop_box`` is a list the matched stop id is appended.
        ``on_token(token, index)`` is called for every accepted (non-stop) token as it arrives (streaming protocols).
        ``priority``: "voice"/0 for full-duplex/FC spoken slots, "normal"/1 default, "low"/2 for think/tool work."""
        cancel = cancel or threading.Event()
        stops = self.stop_ids if stop_ids is None else set(stop_ids)
        self.ensure_loaded()
        tokens: list[int] = []
        finish = "length"
        with self.fifo.at(priority, cancel=cancel) as got:
            if not got:
                return [], "cancel"
            kw = {}
            if embeddings:
                kw["embeddings"] = embeddings
            if hidden_out:
                kw["hidden_out"] = hidden_out
            if getattr(self.engine, "supports_priority", False):
                kw["priority"] = priority_of(priority)
            gen = self.engine.generate(list(ids), int(max_new), sampling or {}, cancel, **kw)
            try:
                for t in gen:
                    if t is None:
                        continue
                    if t in stops:
                        finish = "stop"
                        if stop_box is not None:
                            stop_box.append(t)
                        break
                    tokens.append(t)
                    if on_token is not None:
                        try:
                            on_token(t, len(tokens) - 1)
                        except Exception:
                            pass
                    if len(tokens) >= int(max_new):
                        finish = "length"
                        break
                if cancel.is_set():
                    finish = "cancel"
            finally:
                try:
                    gen.close()
                except Exception:
                    pass
        return tokens, finish

    def run(self, ids, thinking, tools, max_new, sampling, cancel, hidden_out=None) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..})."""
        budget = self.reasoning_budget(sampling) if thinking else None   # #123: opt-in, off by default
        defaults = {**self.sampling_defaults, **self.shared}   # the config's, then the Chat settings shared with apps
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        parser = (self.parser_cls or OutputParser)(thinking=thinking, tools=tools, stream_tools=True)  # [SSE] DS lane -> DsmlOutputParser
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (STRATA_DEBUG: dump raw model text)
        emb = getattr(self.embeddings, "path", None)
        # Identity token: only a DONE line replaces engine.last, so a request that died, errored or was
        # disconnected must not have the PREVIOUS request's decode figures recorded as its own.
        engine_last0 = getattr(self.engine, "last", None)
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        me, entered = threading.get_ident(), False     # [SSE 2026-11-03] 这条请求自己的身份与「已计入 running」
        with self.status_lock:
            self.status["queued"] += 1
        try:
            # --batch: the engine runs several requests at once (StrataEngine.generate_batched orders them).
            # normal_gate keeps one slot free for voice/plugin traffic; plugin calls bypass this gate.
            with (self.normal_gate if (getattr(self.engine, "batch", 0) and self.normal_gate is not None) else
                  contextlib.nullcontext() if getattr(self.engine, "batch", 0) else self.fifo):
                try:
                    with self.status_lock:
                        if trace is not None:
                            trace["queue_s"] += round(time.perf_counter() - waiting, 3)
                            trace["state"] = "generating"
                        self.status["queued"] -= 1
                        self.status["running"] = int(self.status.get("running") or 0) + 1   # [SSE 2026-11-03]
                        entered = True
                    # issue #27: it died in an earlier request (or was unloaded) - start it again instead of failing
                    self.ensure_loaded()
                    with self.status_lock:
                        self.status.update(busy=True, owner=me, phase="reading the prompt", prompt_tokens=len(ids),
                                           generated=0, started=time.time(), first_token=None, tool=None, tail="",
                                           max_tokens=max_new)
                        self.last_request_at = time.time()
                        self.rate.clear()               # the previous request's samples must not leak into this one
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    prompt, thought = ids, 0            # thought: the reasoning tokens so far (the budget's count)
                    while True:
                        _gkw = {"embeddings": emb} if emb else {}
                        if hidden_out:
                            _gkw["hidden_out"] = hidden_out
                        if getattr(self.engine, "supports_priority", False):
                            _gkw["priority"] = 1
                        gen = self.engine.generate(prompt, max_new - n, sampling, cancel, **_gkw)
                        seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed
                        try:
                            for t in gen:
                                if t is None:               # heartbeat while the engine is quiet
                                    last_print = self._progress(last_print)
                                    yield "ping", None
                                    continue
                                n += 1
                                if trace is not None and trace["first_token_s"] is None:
                                    with self.status_lock:
                                        trace["first_token_s"] = round(time.perf_counter() - trace["_clock"], 3)
                                if t in self.stop_ids:
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                evs = parser.feed(detok.push(t))
                                self._note(n, evs)
                                last_print = self._progress(last_print)
                                for ev in evs:
                                    yield "event", ev
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    # at a clean point: no tag held back, no character split across tokens
                                    if thought >= budget and not parser.buf and not detok.pending():
                                        wrap = True
                                        break
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:             # the engine's ERR line (it may have ended after it)
                            finish = "error"
                            print(f"[strata] the engine reported an error: {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away: an engine that never acknowledges
                            leaving = True                  # the STOP below is ended, but no error replaces this
                            raise
                        finally:
                            try:
                                gen.close()             # STOP+drain to THIS request's DONE while still holding the
                                #                         fifo, so a stop-token break can't leave the shared engine
                                #                         queue mid-drain for the next request to read as its own DONE
                            except EngineSilent as e:   # #481: the STOP was never acknowledged: the engine is ended
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                        if not wrap or cancel.is_set():
                            break
                        # #123: the thinking reached reasoning_budget_tokens.  Close it the way the model would (a
                        # short wrap-up and </think>) and let it answer: the next pass's prompt is this one plus what
                        # was generated plus the wrap-up, so the engine continues from the prefix it already holds.
                        budget = None
                        extra = self.tok.encode(REASONING_WRAP_UP, parse_special=True)
                        if max_new - n - len(extra) < 1:
                            break                       # no room left to answer: "length", as without a budget
                        print(f"[strata] thinking budget reached ({thought} tokens): wrapping up the thinking",
                              flush=True)
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            evs = parser.feed(detok.push(t))
                            self._note(n, evs)
                            for ev in evs:
                                yield "event", ev
                        prompt = prompt + seg + extra
                    if cancel.is_set():
                        finish = "cancel"
                except GeneratorExit:                   # the client disconnected mid-stream
                    finish = "disconnect"
                    raise
                finally:
                    # #266: settle this request's status, history and totals while still holding the fifo: once
                    # it is released the next request sets its own status, which this must not record or clear
                    with self.status_lock:
                        if entered:                          # [SSE 2026-11-03] 自己加的 running 自己减
                            self.status["running"] = max(0, int(self.status.get("running") or 0) - 1)
                            entered = False
                        # 只认自己写进去的那份状态：并发时别的请求刚结束，busy 早就不是我的了
                        mine = self.status.get("owner") == me
                        if self.status.get("busy") and mine:
                            # only this request's DONE counts: same object means no DONE arrived (death, error,
                            # disconnect)
                            _tls_fn = getattr(self.engine, "last_for_current_thread", None)
                            _tls_last = _tls_fn() if callable(_tls_fn) else None
                            if isinstance(_tls_last, dict):
                                last = dict(_tls_last)
                            else:
                                last = dict(getattr(self.engine, "last", {}) or {}) \
                                    if getattr(self.engine, "last", None) is not engine_last0 else {}
                            started = self.status.get("started", time.time())
                            cvec = (getattr(self.engine, "info", {}) or {}).get("cvec", 0)
                            loaded = str(cvec) not in ("0", "", "None")
                            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                            seen = prompt_tokens_seen(len(ids), last)   # #471: < len(ids) when cancelled mid-read
                            self.history.append({
                                "projection": (sampling or {}).get("experimental_speed_projection") is not False
                                if loaded else None,
                                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                                "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                                # the request's whole prompt, and the tokens read of it (None: an older engine)
                                "prompt_total": len(ids), "prompt_read": last.get("prompt_read"),
                                "engine_generated": last.get("generated"),
                                "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                                if n and last.get("generated") and last.get("decode_ms") else None,
                                "hit_rate": hit_rate, "ram_blobs": last.get("ram_blobs"),
                                "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),
                                # #457: the speculative drafts from the DONE line (None: the engine did not say)
                                "drafts_offered": last.get("drafts_offered"),
                                "drafts_accepted": last.get("drafts_accepted")})
                            t = self.totals
                            t["requests"] += 1
                            t["prompt_tokens"] += seen
                            t["reused"] += last.get("reused") or 0
                            t["output_tokens"] += n
                            t["prompt_ms"] += last.get("prompt_ms") or 0.0
                            t["decode_ms"] += last.get("decode_ms") or 0.0
                            t["drafts_offered"] += last.get("drafts_offered") or 0
                            t["drafts_accepted"] += last.get("drafts_accepted") or 0
                            fresh = getattr(self.engine, "last", None)
                            if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                                timings = request_timings(seen, n, last)
                                self.last_timings = dict(timings, at=int(time.time())) if timings else None
                            self.last_request_at = time.time()
                            now = time.time()
                            el = now - self.status.get("started", now)
                            ft = self.status.get("first_token")
                            rate = n / max(1e-6, now - ft) if ft else 0.0
                            hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                            print(f"[strata] done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                                  f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                            if finish == "length" and parser.state == "reasoning":   # #530
                                print("[strata] the reply reached max tokens while still thinking, so it has no "
                                      "answer: a thinking budget (reasoning_budget_tokens, in the request or in "
                                      "strata-<model>.json for every request) leaves room to answer", flush=True)
                            if finish == "stop" and parser.state == "reasoning":
                                # The model ended the turn while still thinking: no answer reached the client.
                                # The escaped control-token literals should make this rare; keep it observable.
                                self.stops_while_reasoning += 1
                            if os.environ.get("STRATA_DEBUG") and raw_ids:
                                print(f"[strata] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                        if mine:                                 # [SSE 2026-11-03] 别把别人的 busy 清掉
                            self.status["busy"] = False
                            self.status.pop("owner", None)
                            self.status.pop("tail", None)        # #212: the answer's end is not kept once it is done
                            self.status.pop("tool", None)
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
        for ev in parser.finish():
            yield "event", ev
        yield "done", {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                       "timings": timings}


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """#471: the prompt tokens a request got through - all of them, unless the engine's DONE line says a cancel stopped
    its prompt read part-way (then the reused ones plus those read).  /metrics' history and totals count these, so a
    cancelled read is neither recorded as the whole prompt nor given a rate from tokens it never read.  An engine
    before 0.1.36 does not say (no `prompt_read`): the whole prompt, as before."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set STRATA_DEBUG=1 to enable."""
    if not os.environ.get("STRATA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[strata] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def resolve_audio_voice(svc, voice, default_seed: int | None = None):
    """Resolve audio.voice -> (reference_audio_source|None, seed, display_name, kind).

    Named presets come from config `voices` / `plugins.minicpmo.voices` (name -> path/URL/data URL or
    {"reference_audio": ..., "seed": ...}); a direct audio path/URL/data URL is treated as a reference voice;
    numeric or unknown names keep the deterministic seed behaviour.
    """
    import zlib
    cfg = getattr(svc, "plugin_config", None) or {}
    nested = (cfg.get("plugins") or {}).get("minicpmo") if isinstance(cfg.get("plugins"), dict) else None
    merged = {**cfg, **(nested or {})}
    voices = merged.get("voices") if isinstance(merged.get("voices"), dict) else {}
    if default_seed is None:
        try:
            default_seed = int(merged.get("tts_seed", 42))
        except (TypeError, ValueError):
            default_seed = 42

    def _seed(name):
        s = str(name).lstrip("-")
        if s.isdigit():
            return int(s)
        return int(zlib.crc32(str(name).encode("utf-8")) & 0x7FFFFFFF)

    if isinstance(voice, dict):
        ref = (voice.get("reference_audio") or voice.get("ref_audio") or voice.get("audio") or
               voice.get("data") or voice.get("path") or voice.get("url"))
        name = voice.get("name") or voice.get("id") or (str(ref)[:32] if ref else str(default_seed))
        sd = voice.get("seed")
        seed = int(sd) if isinstance(sd, (int, float)) or (isinstance(sd, str) and sd.isdigit()) else _seed(name)
        return (str(ref) if ref else None), seed, str(name), ("reference" if ref else "seed")
    if voice is None:
        return None, int(default_seed), str(default_seed), "seed"
    vstr = str(voice)
    if vstr in voices:
        val = voices[vstr]
        if isinstance(val, dict):
            ref = (val.get("reference_audio") or val.get("ref_audio") or val.get("audio") or
                   val.get("data") or val.get("path") or val.get("url"))
            sd = val.get("seed")
            seed = int(sd) if isinstance(sd, (int, float)) or (isinstance(sd, str) and sd.isdigit()) else _seed(vstr)
            return (str(ref) if ref else None), seed, vstr, ("reference" if ref else "seed")
        if isinstance(val, str) and val:
            return val, _seed(vstr), vstr, "reference"
    if vstr.startswith(("data:audio/", "http://", "https://")) or os.path.isfile(vstr):
        return vstr, _seed(vstr), vstr, "reference"
    return None, _seed(vstr), vstr, "seed"


def _messages_with_voice_ref(messages: list[dict], ref_source: str) -> list[dict]:
    """Prepend a voice-clone system turn carrying the reference audio (llama-omni turn-based prompt style)."""
    sys_parts = [
        {"type": "text", "text": "Clone the voice in the provided audio prompt."},
        {"type": "audio", "source": ref_source},
        {"type": "text", "text": "Please assist users while maintaining this voice style. Please answer the user's "
                                 "questions seriously and in a high quality. Please chat with the user in a highly "
                                 "human-like and oral style."},
    ]
    msgs = list(messages)
    if msgs and msgs[0].get("role") == "system":
        existing = msgs[0].get("content")
        if isinstance(existing, str) and existing.strip():
            sys_parts.append({"type": "text", "text": existing})
        elif isinstance(existing, list):
            sys_parts.extend(existing)
        msgs = msgs[1:]
    return [{"role": "system", "content": sys_parts}] + msgs


def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names, audio_state=None):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        round_hid = None
        if audio_state is not None:
            old_hid = audio_state.get("hid")
            if old_hid:
                try:
                    Path(old_hid).unlink(missing_ok=True)
                except OSError:
                    pass
            round_hid = f"{audio_state['prefix']}.r{rounds}.hid"
            audio_state["hid"] = round_hid
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel, hidden_out=round_hid):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        if audio_state is not None:
            audio_state.update({"text": "".join(text), "reasoning": "".join(reasoning),
                                "finish": done["finish"], "own_calls": own_calls,
                                "mcp_calls": len(calls), "round_text": "".join(text),
                                "completion_tokens": total, "final_round": rounds,
                                "prompt_tokens": len(ids)})
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[strata] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req)
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}



# ------------------------------------------------------------------------------------------------ HTTP
def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection

        record = None                                       # #332: this request's monitor record, if kept
        watch_done = None                                   # #430 #431: stops this request's disconnect watcher

        def log_message(self, fmt, *args):
            pass

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print(f"[strata] refused a request for Host {host!r} from {self.client_address[0]}: not a name this server "
                  f"answers to (add it to \"allowed_hosts\" in the config or STRATA_ALLOWED_HOSTS, or set an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching Strata under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (strata-<model>.json) or to "
                             f"the STRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which "
                             f"turns this check off"}})
            return False

        def _foreign_page(self) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON.  No Origin (curl, the SDKs, other servers): any content type, as before."""
            origin = self.headers.get("Origin")
            if svc.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[strata] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                                 f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") "
                                 f"in the config"}})
                return True
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.5 s: the socket readable with nothing to read (EOF) means the client closed it.  A
            request is HTTP/1.0 and fully read here, so no later bytes are expected - data is not a hang-up."""
            done = self.watch_done = threading.Event()
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # the socket was closed here: the request has ended
                        return
                    if gone:
                        self._note(outcome="disconnected")
                        cancel.set()
                        return

            threading.Thread(target=watch, daemon=True, name="strata-client-watch").start()

        def _note(self, **values):
            """#332: what the monitor shows about this request (nothing when the monitor is off)."""
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _cors(self):
            """#321: CORS headers for an API path (/v1/*) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj):
            if self.record is not None:
                with svc.status_lock:
                    self.record["http_status"] = code
                    raw = json.dumps(obj, ensure_ascii=False, indent=2)
                    self.record.update(response=raw[:262144], response_truncated=len(raw) > 262144)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            # charset 必带：不少客户端（Python requests 等）对缺 charset 的响应按 ISO-8859-1 解码，
            # 中文会整段变乱码（实测外部面板出现过）
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if hmac.compare_digest(given.encode(), svc.api_key.encode()):   # #213: constant-time
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if self.headers.get("Upgrade", "").lower() == "websocket":
                for p in getattr(svc, "protocol_plugins", []):
                    if p.handles_ws(svc, path):
                        p.handle_ws(self, svc, path)
                        return
            for p in getattr(svc, "protocol_plugins", []):
                if p.handles_http(svc, "GET", path) and p.handle_http(self, svc, "GET", path):
                    return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics":
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    request_id = parse_qs(urlsplit(self.path).query).get("id", [None])[0]
                    records = svc.request_records(request_id)
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "retention": 100, "persistent": False,
                                                          "loaded": svc.loaded(), "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "" or (path == "/api-monitor" and svc.api_monitor):
                body = (ROOT / "serve" / "web" / ("monitor.html" if path else "index.html")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                self._json(200, {"status": "ok", "max_context": svc.engine.max_context, "model": svc.model,
                                 "images": svc.vision is not None, "api_key": bool(svc.api_key),
                                 "loaded": svc.loaded(), "service": "strata",
                                 "engine_version": svc.engine_version(), "engine_build": svc.engine_identity()})
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    loaded = svc.loaded()
                    model = {"id": svc.model, "object": "model", "status": {"value": "loaded"},
                             "meta": {"n_ctx": svc.engine.max_context},
                             "architecture": {"input_modalities": ["text", "image"] if svc.vision is not None else ["text"],
                                              "output_modalities": ["text"]}}
                    if not loaded and (svc.idle_unload_s or getattr(svc.engine, "unloaded", False)):
                        model["status"] = {"value": "unloaded"}   # like llama-server's router: listed, loads on use
                        loaded = True
                    if svc.aliases:                       # #297: the aliases, and each one listed under its own id
                        model["aliases"] = list(svc.aliases)
                    data = [model, *({**model, "id": x, "alias_of": svc.model} for x in svc.aliases)]
                    self._json(200, {"object": "list", "data": data if loaded else []})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    if getattr(svc.engine, "batch", 0) > 0:   # [SSE 2026-11-30] real per-slot view
                        self._json(200, svc.engine.slots_status()["slots"] if loaded else [])
                    else:
                        with svc.status_lock:
                            busy = bool(svc.status.get("busy"))
                        slot = {"id": 0, "n_ctx": svc.engine.max_context, "is_processing": busy}
                        self._json(200, [slot] if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            if path.startswith("/v1/") and self._foreign_page():
                return
            if path == "/settings":
                self._settings()
                return
            # JSON from Strata's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load") and not self._own_page("the model can be loaded or unloaded"):
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    r = svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load()
                    self._json(200, {"status": "loaded"})
                except GpuBusy as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                for p in getattr(svc, "protocol_plugins", []):
                    if p.handles_http(svc, "POST", path) and p.handle_http(self, svc, "POST", path, req):
                        return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    if req.get("model") not in (None, svc.model):
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    if path == "/v1/unload":
                        result = svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            svc.ensure_loaded()
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path in ("/v1/sessions/save", "/v1/sessions/load"):
                    if not self._own_page("session checkpoints can be written"):
                        return
                    eng = getattr(svc, "engine", None)
                    save = path.endswith("/save")
                    fn = getattr(eng, "session_checkpoint_save" if save else "session_checkpoint_load", None)
                    if not callable(fn):
                        raise ValueError("this engine does not support session checkpoints")
                    ckpt_path = req.get("path")
                    if not isinstance(ckpt_path, str) or not ckpt_path:
                        raise ValueError("session checkpoint needs a path")
                    try:
                        slot = int(req.get("slot", -1 if save else 0))
                    except (TypeError, ValueError):
                        raise ValueError("session checkpoint slot must be an integer") from None
                    if slot < -1:
                        raise ValueError("session checkpoint slot must be >= -1 (-1: current session)")
                    svc.ensure_loaded()
                    line = fn(slot, ckpt_path) if save else fn(ckpt_path, slot)
                    self._json(200, {"status": "saved" if save else "loaded", "slot": slot,
                                     "path": ckpt_path, "engine": line})
                    return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/chat/completions/batch"):
                    self.record = svc.begin_request(path, req)
                if path == "/v1/chat/completions/batch":
                    self._batch(req)          # [SSE 2026-10-27] N 条一次喂进引擎批槽的批量端点
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path in ("/v1/messages/count_tokens", "/v1/chat/completions/count_tokens"):
                    self._count_tokens(req, "openai" if path.startswith("/v1/chat") else "anthropic")
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except StructuredOutputError as e:
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                          "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}})
            except EngineStuck as e:                         # an unload or restart that could not end the engine
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except OSError:
                self._note(outcome="disconnected")
                raise                                        # as before #332: the server's own handling
            finally:
                if self.watch_done is not None:
                    self.watch_done.set()
                record = self.record
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    svc.request_trace.record = None

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": max(1, getattr(svc.engine, "batch", 0)),
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Strata " + str(version)
            self._json(200, props)

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            # The Origin must be this server's own address (host and port), or an origin the config trusts
            # (trusted_origins: the web app behind a reverse proxy or tunnel).  Headers a proxy adds (X-Forwarded-*,
            # CF-Ray, CF-Connecting-IP) prove nothing about the page that sent the request, so they open nothing.
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                    origin not in svc.trusted_origins:
                self._json(403, {"error": {"message": f"{what} only from Strata's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                shared = svc.set_shared(req.get("defaults") if isinstance(req, dict) else None)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[strata] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[strata] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            self._note(http_status=200)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            self._cors()
            self.end_headers()

        def _capture(self, items, api):
            """Retain bounded input/output for the monitor without changing the API response (the items as they
            are when the monitor is off)."""
            if self.record is None:
                return items
            return self._captured(items, api)

        def _captured(self, items, api):
            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            delta = item["choices"][0]["delta"]
                            content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                            usage, timings = item.get("usage"), item.get("timings")
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None
                        with svc.status_lock:
                            for name, value in (("output", content), ("reasoning", reasoning)):
                                if value:
                                    combined = self.record[name] + value
                                    self.record[name] = combined[:262144]
                                    self.record[name + "_truncated"] |= len(combined) > 262144
                            if usage:
                                self.record["usage"] = usage
                            if timings:
                                self.record["timings"] = timings
                    yield item
            finally:
                items.close()

        def _batch(self, req):
            """[SSE 2026-10-27] POST /v1/chat/completions/batch - 批量推理：
            {"model"?, "requests": [<chat body> × 1..16]}。N 条一起 fan-out 到本机的单请求端点：
            引擎的批槽把它们并进同一执行窗口（(batch, seq, dim) 的那一维就是窗口行数），
            结果按请求顺序返回。不支持逐条 stream（离线/评测语义）。逐条独立计费/计量。"""
            items = req.get("requests")
            if not isinstance(items, list) or not (1 <= len(items) <= 16):
                raise ValueError('requests: expected a list of 1..16 chat completion bodies')
            model = req.get("model")
            port = self.server.server_address[1]
            auth = {}
            for h in ("Authorization", "x-api-key"):
                v = self.headers.get(h)
                if v:
                    auth[h] = v
            out = [None] * len(items)

            def one(i, item):
                if not isinstance(item, dict):
                    out[i] = {"index": i, "status": 400, "body": {"error": {"message": "each request must be an object"}}}
                    return
                body = dict(item)
                if model and not body.get("model"):
                    body["model"] = model
                body["stream"] = False      # batch never streams: aggregate at the end
                r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                           data=json.dumps(body).encode(), method="POST",
                                           headers={**auth, "Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(r, timeout=900) as resp:
                        out[i] = {"index": i, "status": resp.status, "body": json.loads(resp.read())}
                except urllib.error.HTTPError as e:
                    try:
                        b = json.loads(e.read())
                    except Exception:
                        b = {"error": {"message": f"HTTP {e.code}"}}
                    out[i] = {"index": i, "status": e.code, "body": b}
                except Exception as e:
                    out[i] = {"index": i, "status": 504, "body": {"error": {"message": f"batch item failed: {e!r}"}}}

            ths = [threading.Thread(target=one, args=(i, it), daemon=True) for i, it in enumerate(items)]
            [t.start() for t in ths]
            [t.join() for t in ths]
            usage = {}
            for o in out:
                u = o["body"].get("usage") if isinstance(o.get("body"), dict) else None
                if isinstance(u, dict):
                    for k, v in u.items():
                        if isinstance(v, int) and not isinstance(v, bool):
                            usage[k] = usage.get(k, 0) + v
            self._json(200, {"object": "list", "model": model or (items[0].get("model") if isinstance(items[0], dict) else None),
                             "data": out, "usage": usage})

        def _openai_audio(self, req, ids, max_new, cancel, audio_req, tools=None, validator=None,
                          thinking=False, mcp_ctx=None, embeddings=None):
            """OpenAI chat/completions with audio output (modalities=["text","audio"] / audio={format}).

            Supports non-stream and SSE stream, wav/pcm16/mp3, speed 0.5-2.0, deterministic voice seeds or
            reference-audio voice cloning, tools/structured output and MCP tool rounds.  The incremental
            StreamingTTS path serves plain pcm16/wav streams; combinations that need final text validation or
            conversion stream text/tool events and deliver audio at the end of the SSE stream."""
            import array as _array
            import base64 as _b64
            import io as _io
            import socket as _socket
            import wave as _wave
            from maas.llm.plugins.protocols.common import decode_text as _decode_text
            from maas.llm.adapters.strata_serve.detok import Detokenizer as _Detokenizer
            from maas.llm.plugins.minicpmo.tts_stream import StreamingTTS

            plugin = svc.model_plugin
            if plugin is None or not hasattr(plugin, "ensure_workers") or not hasattr(plugin, "synthesize_speech"):
                raise ValueError("this model does not support audio output")
            workers = plugin.ensure_workers(svc)
            fmt = str((audio_req or {}).get("format") or "wav").lower()
            if fmt not in ("wav", "pcm", "pcm16", "mp3"):
                raise ValueError("audio.format must be wav, pcm, pcm16 or mp3")
            try:
                speed = float((audio_req or {}).get("speed") or req.get("speed") or 1.0)
            except (TypeError, ValueError):
                speed = 1.0
            if not (0.5 <= speed <= 2.0):
                raise ValueError("audio.speed must be between 0.5 and 2.0")
            voice = (audio_req or {}).get("voice")
            if voice is None:
                voice = req.get("voice")
            vref, tts_seed, voice_display, voice_kind = resolve_audio_voice(svc, voice, int(workers.seed))
            hid = str(workers.dir / f"openai-audio-{uuid.uuid4().hex[:12]}.hid")
            defaults = {**svc.sampling_defaults, **getattr(svc, "shared", {})}
            keys = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                    "frequency_penalty", "presence_penalty", "seed", "penalty_last_n")
            for k in keys:
                if req.get(k) is not None:
                    defaults[k] = req[k]
            sampling = defaults
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            model = svc.model_for(req)
            audio_id = "audio_" + uuid.uuid4().hex[:16]
            ev, eb = svc.engine_version(), svc.engine_identity()
            stream = bool(req.get("stream"))

            def f32_to_pcm16(raw: bytes) -> bytes:
                vals = _array.array("f")
                vals.frombytes(raw[: len(raw) // 4 * 4])
                out = _array.array("h", (max(-32767, min(32767, int(round(x * 32767.0)))) for x in vals))
                return out.tobytes()

            def pcm16_to_wav(pcm: bytes) -> bytes:
                import io as _io2
                buf = _io2.BytesIO()
                with _wave.open(buf, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(24000)
                    w.writeframes(pcm)
                return buf.getvalue()

            def convert_audio(wav_bytes: bytes, want_fmt: str, rate: float) -> tuple[bytes, str]:
                """Return (bytes, format) for wav/pcm16/mp3 with optional speech speed (ffmpeg atempo)."""
                if want_fmt in ("wav", "pcm", "pcm16") and abs(rate - 1.0) < 1e-4:
                    if want_fmt == "wav":
                        return wav_bytes, "wav"
                    with _wave.open(_io.BytesIO(wav_bytes), "rb") as w:
                        return w.readframes(w.getnframes()), "pcm16"
                import shutil as _shutil
                import subprocess as _subprocess
                exe = "/shared/opt/ffmpeg/7/bin/ffmpeg"
                if not os.path.exists(exe):
                    exe = _shutil.which("ffmpeg") or "ffmpeg"
                src = workers.dir / f"openai-audio-{uuid.uuid4().hex[:12]}.wav"
                src.write_bytes(wav_bytes)
                atempo = f",atempo={rate:.4f}" if abs(rate - 1.0) >= 1e-4 else ""
                try:
                    if want_fmt == "mp3":
                        out = src.with_suffix(".mp3")
                        cmd = [exe, "-y", "-v", "error", "-i", str(src), "-filter:a", "atempo=1.0" + atempo,
                               "-c:a", "libmp3lame", "-b:a", "64k", str(out)]
                        _subprocess.run(cmd, check=True, timeout=120)
                        return out.read_bytes(), "mp3"
                    out = src.with_suffix(".out.wav")
                    cmd = [exe, "-y", "-v", "error", "-i", str(src), "-filter:a", "atempo=1.0" + atempo,
                           "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(out)]
                    _subprocess.run(cmd, check=True, timeout=120)
                    raw_wav = out.read_bytes()
                    if want_fmt == "wav":
                        out.unlink(missing_ok=True)
                        return raw_wav, "wav"
                    with _wave.open(_io.BytesIO(raw_wav), "rb") as w:
                        pcm = w.readframes(w.getnframes())
                    out.unlink(missing_ok=True)
                    return pcm, "pcm16"
                finally:
                    src.unlink(missing_ok=True)

            def audio_meta(afmt, text: str) -> dict:
                return {"id": audio_id, "format": afmt, "sample_rate": 24000, "transcript": text,
                        "speed": speed, "voice": voice_display, "voice_type": voice_kind}

            def synthesize_full(hid_path: str, text: str) -> tuple[bytes, str]:
                wav = workers.dir / f"openai-audio-{uuid.uuid4().hex[:12]}.wav"
                try:
                    plugin.synthesize_speech(svc, hid_path, wav, seed=tts_seed)
                    raw = wav.read_bytes()
                finally:
                    wav.unlink(missing_ok=True)
                    try:
                        Path(hid_path).unlink(missing_ok=True)
                    except OSError:
                        pass
                return convert_audio(raw, fmt, speed)

            def cleanup_hid(*paths):
                for hp in paths:
                    if hp:
                        try:
                            Path(hp).unlink(missing_ok=True)
                        except OSError:
                            pass

            _gate = getattr(svc, "normal_gate", None) if getattr(getattr(svc, "engine", None), "batch", 0) else None
            gate_ctx = _gate if _gate is not None else contextlib.nullcontext()

            # ---------------- MCP audio path (non-stream and stream) ----------------
            if mcp_ctx is not None:
                mcp_names = mcp_ctx["mcp_names"]
                audio_state = {"prefix": str(workers.dir / f"openai-mcp-{uuid.uuid4().hex[:12]}")}
                if not stream:
                    own_calls = []
                    mcp_events = []
                    with gate_ctx:
                        for kind, x in run_with_mcp(svc, mcp_ctx["hub"], mcp_ctx["messages"], mcp_ctx["tools"],
                                                    mcp_ctx["kw"], ids, thinking, max_new, mcp_ctx["max_req"],
                                                    sampling, cancel, mcp_names, audio_state=audio_state):
                            if kind == "mcp":
                                mcp_events.append(x)
                            elif kind == "event" and getattr(x, "kind", "") == "tool_call" and x.call is not None:
                                own_calls.append({"id": x.call.id, "type": "function",
                                                  "function": {"name": x.call.name,
                                                               "arguments": json.dumps(x.call.arguments, ensure_ascii=False)}})
                    text = audio_state.get("text", "")
                    finish = audio_state.get("finish", "stop")
                    total_completion = int(audio_state.get("completion_tokens") or 0)
                    prompt_tok = int(audio_state.get("prompt_tokens") or len(ids))
                    if own_calls:
                        finish = "tool_calls"
                        cleanup_hid(audio_state.get("hid"))
                        msg = {"role": "assistant", "content": text or None, "tool_calls": own_calls}
                        if mcp_events:
                            msg["strata_mcp"] = mcp_events
                        out = {"id": cid, "object": "chat.completion", "created": created, "model": model,
                               "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                               "usage": {"prompt_tokens": prompt_tok, "completion_tokens": total_completion,
                                         "total_tokens": prompt_tok + total_completion},
                               "engine_version": ev, "engine_build": eb}
                        return self._json(200, out)
                    data, afmt = synthesize_full(audio_state.get("hid") or hid, text)
                    msg = {"role": "assistant", "content": text, "audio": audio_meta(afmt, text)}
                    msg["audio"]["data"] = _b64.b64encode(data).decode("ascii")
                    if mcp_events:
                        msg["strata_mcp"] = mcp_events
                    out = {"id": cid, "object": "chat.completion", "created": created, "model": model,
                           "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                           "usage": {"prompt_tokens": prompt_tok, "completion_tokens": total_completion,
                                     "total_tokens": prompt_tok + total_completion},
                           "engine_version": ev, "engine_build": eb}
                    return self._json(200, out)
                # streaming MCP: stream text / mcp activity, audio at the end from final round hidden
                self._sse()
                def chunk(delta, finish=None):
                    return {"id": cid, "object": "chat.completion.chunk", "created": created,
                            "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                def write_chunk(c):
                    self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                first = chunk({"role": "assistant", "content": ""})
                first["engine_version"], first["engine_build"] = ev, eb
                write_chunk(first)
                own_calls = []
                calls_n = 0
                tool_fin = set()
                idx_by_id = {}
                try:
                    with gate_ctx:
                        for kind, x in run_with_mcp(svc, mcp_ctx["hub"], mcp_ctx["messages"], mcp_ctx["tools"],
                                                    mcp_ctx["kw"], ids, thinking, max_new, mcp_ctx["max_req"],
                                                    sampling, cancel, mcp_names, audio_state=audio_state):
                            if kind == "ping":
                                self.wfile.write(b": keep-alive\n\n")
                                self.wfile.flush()
                            elif kind == "mcp":
                                c = chunk({})
                                c["strata_mcp"] = x
                                write_chunk(c)
                            elif kind == "event":
                                e = x
                                if e.kind == "content" and e.text:
                                    write_chunk(chunk({"content": e.text}))
                                elif e.kind == "reasoning" and e.text:
                                    write_chunk(chunk({"reasoning_content": e.text}))
                                elif e.kind == "tool_start" and e.call is not None:
                                    idx_by_id[e.call.id] = calls_n
                                    own_calls.append({"id": e.call.id, "type": "function",
                                                      "function": {"name": e.call.name, "arguments": ""}})
                                    write_chunk(chunk({"tool_calls": [{"index": calls_n, "id": e.call.id,
                                                                       "type": "function",
                                                                       "function": {"name": e.call.name,
                                                                                    "arguments": ""}}]}))
                                    calls_n += 1
                                elif e.kind == "tool_args" and e.call is not None:
                                    write_chunk(chunk({"tool_calls": [{"index": idx_by_id.get(e.call.id, 0),
                                                                       "function": {"arguments": e.text}}]}))
                                elif e.kind == "tool_call" and e.call is not None:
                                    if e.call.id in idx_by_id:
                                        tool_fin.add(e.call.id)
                                    else:
                                        own_calls.append({"id": e.call.id, "type": "function",
                                                          "function": {"name": e.call.name,
                                                                       "arguments": json.dumps(e.call.arguments,
                                                                                               ensure_ascii=False)}})
                                        write_chunk(chunk({"tool_calls": [{"index": calls_n, "id": e.call.id,
                                                                           "type": "function",
                                                                           "function": {"name": e.call.name,
                                                                                        "arguments": json.dumps(e.call.arguments, ensure_ascii=False)}}]}))
                                        tool_fin.add(e.call.id)
                                        calls_n += 1
                    text = audio_state.get("text", "")
                    finish = audio_state.get("finish", "stop")
                    total_completion = int(audio_state.get("completion_tokens") or 0)
                    prompt_tok = int(audio_state.get("prompt_tokens") or len(ids))
                    if calls_n:
                        finish = "tool_calls" if (finish == "stop" and len(tool_fin) >= calls_n) else finish
                        cleanup_hid(audio_state.get("hid"))
                        last = chunk({}, finish)
                        last["usage"] = {"prompt_tokens": prompt_tok, "completion_tokens": total_completion,
                                         "total_tokens": prompt_tok + total_completion}
                        write_chunk(last)
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    data, afmt = synthesize_full(audio_state.get("hid") or hid, text)
                    write_chunk(chunk({"audio": {**audio_meta(afmt, text),
                                                 "data": _b64.b64encode(data).decode("ascii")}}))
                    last = chunk({}, finish)
                    last["usage"] = {"prompt_tokens": prompt_tok, "completion_tokens": total_completion,
                                     "total_tokens": prompt_tok + total_completion}
                    last["audio"] = audio_meta(afmt, text)
                    write_chunk(last)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (OSError, _socket.error):
                    cancel.set()
                    cleanup_hid(audio_state.get("hid"))
                except Exception as e:
                    cancel.set()
                    cleanup_hid(audio_state.get("hid"))
                    try:
                        err = {"error": {"type": "server_error", "message": str(e)}}
                        self.wfile.write(b"data: " + json.dumps(err, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                return

            # ---------------- plain non-stream path (no MCP) ----------------
            if not stream:
                with gate_ctx:
                    tokens, finish = svc.generate_raw(ids, max_new, sampling=sampling, hidden_out=hid, embeddings=embeddings,
                                                      cancel=cancel, on_token=None)
                _detok = _Detokenizer(svc.tok)
                text = "".join(_detok.push(t) for t in tokens)
                tool_calls = []
                if tools:
                    from serve.frontend import OutputParser as _OutputParser
                    parser = _OutputParser(thinking=bool(thinking), tools=tools, stream_tools=False)
                    evs = parser.feed(text) + parser.finish()
                    content = "".join(pev.text for pev in evs if pev.kind == "content")
                    for pev in evs:
                        if pev.kind == "tool_call":
                            tool_calls.append({"id": pev.call.id, "type": "function",
                                               "function": {"name": pev.call.name,
                                                            "arguments": json.dumps(pev.call.arguments, ensure_ascii=False)}})
                    if content != text:
                        text = content
                    if tool_calls:
                        finish = "tool_calls"
                if validator is not None:
                    from serve.structured import validated_json as _validated_json
                    text = _validated_json(text, validator, finish)
                if tool_calls:
                    cleanup_hid(hid)
                    msg = {"role": "assistant", "content": text or None, "tool_calls": tool_calls}
                    out = {"id": cid, "object": "chat.completion", "created": created, "model": model,
                           "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                           "usage": {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                                     "total_tokens": len(ids) + len(tokens)},
                           "engine_version": ev, "engine_build": eb}
                    return self._json(200, out)
                data, afmt = synthesize_full(hid, text)
                msg = {"role": "assistant", "content": text, "audio": audio_meta(afmt, text)}
                msg["audio"]["data"] = _b64.b64encode(data).decode("ascii")
                out = {"id": cid, "object": "chat.completion", "created": created, "model": model,
                       "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                       "usage": {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                                 "total_tokens": len(ids) + len(tokens)},
                       "engine_version": ev, "engine_build": eb}
                return self._json(200, out)

            # ---------------- streaming: plain incremental pcm16/wav (existing fast path) ----------------
            incremental = (tools is None and validator is None and mcp_ctx is None
                           and fmt in ("pcm", "pcm16", "wav") and abs(speed - 1.0) < 1e-4)
            if incremental:
                tts = StreamingTTS(svc, "simplex", tts_seed)
                try:
                    tts.begin(hid)
                except Exception:
                    cleanup_hid(hid)
                    raise
                self._sse()
                def chunk(delta, finish=None):
                    return {"id": cid, "object": "chat.completion.chunk", "created": created,
                            "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                def write_chunk(c):
                    self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                first = chunk({"role": "assistant", "content": ""})
                first["engine_version"], first["engine_build"] = ev, eb
                write_chunk(first)
                stream_tokens: list[int] = []
                emitted = {"text": ""}
                closed = {"v": False}
                try:
                    def on_pcm(data: bytes):
                        if closed["v"] or not data:
                            return
                        pcm16 = f32_to_pcm16(data)
                        write_chunk(chunk({"audio": {"id": audio_id, "data": _b64.b64encode(pcm16).decode("ascii"),
                                                     "format": "pcm16", "sample_rate": 24000,
                                                     "voice": voice_display, "voice_type": voice_kind}}))
                    def on_token(tok, idx):
                        if closed["v"]:
                            return
                        stream_tokens.append(tok)
                        full = _decode_text(svc, stream_tokens)
                        prev = emitted["text"]
                        if full != prev:
                            piece = full[len(prev):] if full.startswith(prev) else full
                            emitted["text"] = full
                            if piece:
                                write_chunk(chunk({"content": piece}))
                        if tts.open:
                            try:
                                tts.drain(wait_s=0.0)
                                tts.maybe_flush(on_pcm=on_pcm)
                            except Exception:
                                pass
                    with gate_ctx:
                        tokens, finish = svc.generate_raw(ids, max_new, sampling=sampling, hidden_out=hid, embeddings=embeddings,
                                                          cancel=cancel, on_token=on_token)
                    text = _decode_text(svc, tokens)
                    prev = emitted["text"]
                    if text != prev:
                        piece = text[len(prev):] if text.startswith(prev) else text
                        if piece:
                            write_chunk(chunk({"content": piece}))
                    try:
                        tts.finish(on_pcm=on_pcm)
                    except Exception:
                        pass
                    last = chunk({}, finish)
                    last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                                     "total_tokens": len(ids) + len(tokens)}
                    last["audio"] = {"id": audio_id, "transcript": text, "format": "pcm16", "sample_rate": 24000,
                                     "voice": voice_display, "voice_type": voice_kind}
                    write_chunk(last)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (OSError, _socket.error):
                    closed["v"] = True
                    cancel.set()
                    try:
                        tts.abort()
                    except Exception:
                        pass
                except Exception as e:
                    closed["v"] = True
                    cancel.set()
                    try:
                        tts.abort()
                    except Exception:
                        pass
                    try:
                        err = {"error": {"type": "server_error", "message": str(e)}}
                        self.wfile.write(b"data: " + json.dumps(err, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                finally:
                    if tts.open:
                        try:
                            tts.abort()
                        except Exception:
                            pass
                    cleanup_hid(hid)
                return

            # ---------------- streaming: tools / structured / mp3 / speed (delayed audio at end) ----------------
            self._sse()
            def chunk(delta, finish=None):
                return {"id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            def write_chunk(c):
                self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
            first = chunk({"role": "assistant", "content": ""})
            first["engine_version"], first["engine_build"] = ev, eb
            write_chunk(first)
            tool_calls_seen: dict[str, int] = {}
            tool_calls_done: set[str] = set()
            calls_n = 0
            sse_text: list[str] = []
            try:
                if validator is not None:
                    with gate_ctx:
                        tokens, finish = svc.generate_raw(ids, max_new, sampling=sampling, hidden_out=hid,
                                                          embeddings=embeddings, cancel=cancel, on_token=None)
                    _detok = _Detokenizer(svc.tok)
                    raw_text = "".join(_detok.push(t) for t in tokens)
                    from serve.structured import validated_json as _validated_json, StructuredOutputError as _SOE
                    try:
                        canonical = _validated_json(raw_text, validator, finish)
                    except _SOE as se:
                        cleanup_hid(hid)
                        err = {"error": {"type": "structured_output_failed",
                                         "code": "structured_output_failed", "message": str(se)}}
                        self.wfile.write(b"data: " + json.dumps(err, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    write_chunk(chunk({"content": canonical}))
                    data, afmt = synthesize_full(hid, canonical)
                    write_chunk(chunk({"audio": {**audio_meta(afmt, canonical),
                                                 "data": _b64.b64encode(data).decode("ascii")}}))
                    last = chunk({}, finish)
                    last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                                     "total_tokens": len(ids) + len(tokens)}
                    last["audio"] = audio_meta(afmt, canonical)
                    write_chunk(last)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                detok = _Detokenizer(svc.tok)
                parser = None
                if tools:
                    from serve.frontend import OutputParser as _OutputParser
                    parser = _OutputParser(thinking=bool(thinking), tools=tools, stream_tools=True)

                def handle_ev(e):
                    nonlocal calls_n
                    if parser is None:
                        if e.kind == "content" and e.text:
                            sse_text.append(e.text)
                            write_chunk(chunk({"content": e.text}))
                        elif e.kind == "reasoning" and e.text:
                            write_chunk(chunk({"reasoning_content": e.text}))
                        return
                    if e.kind == "content" and e.text:
                        sse_text.append(e.text)
                        write_chunk(chunk({"content": e.text}))
                    elif e.kind == "reasoning" and e.text:
                        write_chunk(chunk({"reasoning_content": e.text}))
                    elif e.kind == "tool_start" and e.call is not None:
                        tool_calls_seen[e.call.id] = calls_n
                        write_chunk(chunk({"tool_calls": [{"index": calls_n, "id": e.call.id, "type": "function",
                                                           "function": {"name": e.call.name, "arguments": ""}}]}))
                        calls_n += 1
                    elif e.kind == "tool_args" and e.call is not None:
                        write_chunk(chunk({"tool_calls": [{"index": tool_calls_seen.get(e.call.id, 0),
                                                           "function": {"arguments": e.text}}]}))
                    elif e.kind == "tool_call" and e.call is not None:
                        if e.call.id in tool_calls_seen:
                            tool_calls_done.add(e.call.id)
                        else:
                            tool_calls_seen[e.call.id] = calls_n
                            tool_calls_done.add(e.call.id)
                            write_chunk(chunk({"tool_calls": [{"index": calls_n, "id": e.call.id, "type": "function",
                                                               "function": {"name": e.call.name,
                                                                            "arguments": json.dumps(e.call.arguments, ensure_ascii=False)}}]}))
                            calls_n += 1

                def on_token(tok, idx):
                    txt = detok.push(tok)
                    if parser is not None:
                        for e in parser.feed(txt):
                            handle_ev(e)
                    else:
                        if txt:
                            sse_text.append(txt)
                            write_chunk(chunk({"content": txt}))

                with gate_ctx:
                    tokens, finish = svc.generate_raw(ids, max_new, sampling=sampling, hidden_out=hid, embeddings=embeddings,
                                                      cancel=cancel, on_token=on_token)
                if parser is not None:
                    for e in parser.finish():
                        handle_ev(e)
                if calls_n:
                    finish = "tool_calls" if (finish == "stop" and len(tool_calls_done) >= calls_n) else finish
                    cleanup_hid(hid)
                    last = chunk({}, finish)
                    last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                                     "total_tokens": len(ids) + len(tokens)}
                    write_chunk(last)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                text = "".join(sse_text)
                data, afmt = synthesize_full(hid, text)
                write_chunk(chunk({"audio": {**audio_meta(afmt, text),
                                             "data": _b64.b64encode(data).decode("ascii")}}))
                last = chunk({}, finish)
                last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": len(tokens),
                                 "total_tokens": len(ids) + len(tokens)}
                last["audio"] = audio_meta(afmt, text)
                write_chunk(last)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (OSError, _socket.error):
                cancel.set()
                cleanup_hid(hid)
            except Exception as e:
                cancel.set()
                cleanup_hid(hid)
                try:
                    err = {"error": {"type": "server_error", "message": str(e)}}
                    self.wfile.write(b"data: " + json.dumps(err, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
            return

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            messages, tools, kw = openai_to_messages(req)
            messages, validator = prepare_format(req.get("response_format"), messages)
            if validator is not None and (tools or req.get("strata_mcp")):
                raise ValueError("structured response_format with tools/MCP is not supported")
            svc.load()
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or []}
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            _vo = dict(req.get("video_options") or {}) if isinstance(req.get("video_options"), dict) else {}
            for _k in ("fps", "max_frames", "max_side", "extract_audio"):
                if req.get("video_" + _k) is not None:
                    _vo[_k] = req.get("video_" + _k)
            if _vo:
                kw = {**kw, "video_options": _vo}
            audio_req = req.get("audio") if isinstance(req.get("audio"), dict) else None
            modalities = req.get("modalities")
            want_audio = (isinstance(modalities, list) and "audio" in modalities) or audio_req is not None
            if want_audio:
                voice_arg = (audio_req or {}).get("voice")
                if voice_arg is None:
                    voice_arg = req.get("voice")
                vref, _vs, _vd, _vk = resolve_audio_voice(svc, voice_arg)
                plugin = getattr(svc, "model_plugin", None)
                if vref and plugin is not None and hasattr(plugin, "synthesize_speech"):
                    messages = _messages_with_voice_ref(messages, vref)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new)
            emb = getattr(svc.embeddings, "path", None)
            if want_audio:
                mcp_ctx = None
                if use_mcp:
                    mcp_ctx = {"hub": svc.mcp, "messages": messages, "tools": tools, "kw": kw,
                               "max_req": max_req, "mcp_names": {t["name"] for t in extra}}
                cancel = threading.Event()
                self._watch_client(cancel)
                return self._openai_audio(req, ids, max_new, cancel, audio_req, tools=tools, validator=validator,
                                          thinking=thinking, mcp_ctx=mcp_ctx, embeddings=emb)
            req, kw, ids, thinking, max_new = svc.fit_thinking_near_limit(
                req, kw, messages, tools, ids, thinking, max_new, max_req)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
            if validator is not None:
                chunks = structured_chunks(chunks, validator)
            chunks = self._capture(chunks, "openai")
            if not req.get("stream"):
                out = openai_collect(chunks)
                out["engine_version"], out["engine_build"] = svc.engine_version(), svc.engine_identity()
                return self._json(200, out)
            self._sse()
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
                self._note(error=err["error"])
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except StructuredOutputError as e:
                err = {"error": {"type": "structured_output_failed", "code": "structured_output_failed", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
                self._note(error=err["error"])
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _count_tokens(self, req, dialect="anthropic"):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run. `dialect="openai"` counts a
            /v1/chat/completions body the way _openai would render it - the relay converts Claude Code traffic to
            OpenAI before the gateway, and an anthropic-only count left that gateway's window precheck blind
            (2026-10-19 billing/count investigation)."""
            req = svc.with_shared(req, dialect)
            if dialect == "openai":
                messages, tools, kw = openai_to_messages(req)
            else:
                messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            messages, tools = svc.sanitize_prompt_inputs(messages, tools, count=False)
            prompt = svc.template.render(messages, tools=tools, **svc.ds_kwargs(kw))  # [SSE] same effort mapping as prepare()
            self._json(200, {"input_tokens": len(svc.encode_prompt(prompt))})

        def _anthropic(self, req):
            svc.load()
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            max_req = max_new = int(req.get("max_tokens") or 0)        # 0/-1: the rest of the context
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new)
            req, kw, ids, thinking, max_new = svc.fit_thinking_near_limit(
                req, kw, messages, tools, ids, thinking, max_new, max_req)
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel)
            events = self._capture(events, "anthropic")
            if not req.get("stream"):
                msg = anthropic_collect(events)
                msg["engine_version"], msg["engine_build"] = svc.engine_version(), svc.engine_identity()
                return self._json(200, msg)
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": f"{e}; the next request restarts it"}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # [SSE] HTTPServer defaults request_queue_size to 5 -> a burst of connections (agent parallel tool calls, many
    # users) overflows the accept queue and the client gets ECONNREFUSED ("Connection refused" -> proxy 502 -> the
    # hung agent step).  A public gateway needs a real backlog.
    request_queue_size = 512

    def process_request(self, request, client_address):
        try:
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        super().process_request(request, client_address)

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)




def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    # [SSE] a public gateway with a 256 accept backlog + concurrent SSE streams needs more than the 1024 soft fd
    # limit (backlog + per-request sockets); raise to the hard cap.
    try:
        import resource
        _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, _hard), _hard))
    except Exception:
        pass
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "strata"], default="mock")
    ap.add_argument("--config", help="strata engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $STRATA_API_KEY")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true", help="start the text-only API unloaded; load on first request")
    ap.add_argument("--api-monitor", action="store_true",
                    help="the API request monitor at /api-monitor: keeps the last 100 requests' prompts and answers in "
                         "memory (also \"api_monitor\": true in the config; off by default)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}   # Notepad adds a BOM
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError:
        ap.error(f"port {a.port} is already in use - is Strata (or another server) already running? "
                 f"Close it, or start this one with a different --port")
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tpath = Path(a.tokenizer)
    tcfg = {}
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if (tpath / "vocab.json").exists():
        import strata_tokenizer as ST
        vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
        types = json.loads((tpath / "token_type.json").read_text())
        # [SSE merge 2026-10-26] the pack's pre-tokenizer name and special ids (DeepSeek's differ from Qwen's);
        # a Qwen pack has no tokenizer.json and keeps the old defaults
        try:
            tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
    plugin_env = None
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    if a.engine == "strata":
        if not cfg:
            ap.error("--engine strata needs --config")
        vision = None
        env = child_env(cfg)
        plugin_env = env
        # [SSE merge 2026-10-26] DeepSeek-V4.1 lane (config "arch": "deepseek41"): the engine keeps parked
        # conversations in ds4-slots next to the run log (upstream serve/server.py 3489-3513); "ds4_slots": false
        # in the config turns the persistence off.  Nothing here touches the Qwen lanes' environment.
        if cfg.get("arch") == "deepseek41" and cfg.get("ds4_slots", True) and cfg.get("log"):
            env.setdefault("STRATA_DS4_SLOT_DIR", str(Path(cfg["log"]).parent / "ds4-slots"))
        sampling_defaults = sampling_defaults_from_config(cfg)
        if cfg.get("arch") == "deepseek41" and not sampling_defaults:
            sampling_defaults = {"temperature": 1.0, "top_p": 1.0}   # the DeepSeek model card's own defaults
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[strata] sampling defaults from the config: {pretty}", flush=True)
        lazy = a.lazy or cfg.get("lazy_load") is True
        if lazy and cfg.get("vision"):
            ap.error("lazy loading is text-only; disable vision in the config")
        if cfg.get("vision"):
            print("loading the vision encoder ...", flush=True)
            # relative paths are the config's cwd's, as for the engine below
            vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                        if k in ("exe", "mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                    for k, v in cfg["vision"].items()}
            vision = Vision(vcfg, log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None,
                            env=vision_env(cfg, env))
        print("model unloaded; the first request loads it ..." if lazy else
              "loading the model (the first start takes a minute or two) ...", flush=True)
        if len(gpu_list(cfg)) > 1:
            print(f"[strata] layer split across GPUs {gpu_list(cfg)} ({cfg.get('layer_split') or 'auto'})", flush=True)
        # a relative "exe" is the config's cwd's: Windows' CreateProcess resolves "engine/strata.exe" against nothing
        # it is told about (WinError 2), so it is made absolute here
        exe = cfg["exe"] if os.path.isabs(cfg["exe"]) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
        try:
            silence = engine_silence_s(cfg)             # #481: checked before the (minutes-long) start
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        e_args = engine_args(cfg)
        try:
            from maas.llm.plugins import registry as _plugin_registry
            _mp_probe = _plugin_registry.create_model_plugin(cfg, tok)
            if _mp_probe is not None and getattr(_mp_probe, "requires_single_request", False):
                _filtered, _skip = [], False
                for _x in e_args:
                    if _skip:
                        _skip = False
                        continue
                    if _x in ("--batch", "--slots"):
                        _skip = True
                        continue
                    _filtered.append(_x)
                if len(_filtered) != len(e_args):
                    print("[strata] model plugin needs hidden_out: single-request lane (batch disabled)", flush=True)
                    e_args = _filtered
        except Exception:
            pass
        engine = StrataEngine(exe, e_args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=env, lazy=lazy)
        engine.silence_s = silence                      # an attribute of its own: restart() keeps it
        warn_tight_ram(engine.info.get("arena_mib"))
        note = desktop_vram_note(cfg.get("backend"), engine.info.get("vram_free_mib"), engine.spawn[1],
                                 linux_desktop())
        if note:                                        # #560 #516: before --open starts a browser on that card
            print(note, flush=True)
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."]), None, {}
    # the model's own chat template (exported with its tokenizer), else the original model's
    tpl = tpath / "chat_template.jinja"
    if cfg.get("arch") == "deepseek41":
        # [SSE merge 2026-10-26] the DSML-spelling guard (serve/dsml.py): an old V4-Flash template in the pack would
        # make the model see one call spelling and write another; pick_template swaps in the V4.1 fixture then
        from serve import dsml
        tpl, swapped = dsml.pick_template(tpl if tpl.exists() else None)
        if swapped:
            print("[strata] the pack's chat template spells the DSML call block in the old form; using serve/fixtures/deepseek41/chat_template.jinja", flush=True)
    svc = Service(engine, tok, ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja"),
                  model_name=cfg.get("model_name", "qwen3.8-flash-next"), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True)
    try:
        from maas.llm.plugins import registry as plugin_registry
        mp = plugin_registry.create_model_plugin(cfg, tok)
        if mp is not None:
            svc.model_plugin = mp
            svc.plugin_config = cfg
            svc.plugin_env = plugin_env
            mp.on_attach(svc)
            names = cfg.get("protocols")
            if names is None:
                names = mp.default_protocols()
            svc.protocol_plugins = plugin_registry.create_protocol_plugins(list(names))
            print(f"[strata] model plugin {mp.name} (protocols: {', '.join(p.name for p in svc.protocol_plugins) or 'none'})",
                  flush=True)
    except Exception as e:
        raise SystemExit(f"[strata] plugin load failed: {e}") from e
    try:
        svc.set_aliases(cfg.get("aliases"))             # #297: other names the model answers to
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.aliases:
        print(f"[strata] model aliases: {', '.join(svc.aliases)}", flush=True)
    if cfg.get("arch") == "deepseek41":                 # [SSE merge 2026-10-26] the DeepSeek lane, config-gated
        svc.set_family("deepseek41")
        eos = (tcfg.get("special_ids") or {}).get("eos")
        if eos is not None and hasattr(engine, "eos_ids"):
            engine.eos_ids = {int(eos)}                 # DeepSeek's end token (1), not Qwen's {248044, 248046}
        print('[strata] family deepseek41: DSML 工具调用解析、effort 词映射、model-card 采样默认 (1.0/1.0)、ds4-slots 对话槽', flush=True)
    if ("STRATA_API_KEY" in os.environ and not os.environ["STRATA_API_KEY"].strip()) or             any(x == "--api-key" and i + 1 < len(sys.argv) and not sys.argv[i + 1].strip() or x.strip() == "--api-key="
                for i, x in enumerate(sys.argv)):
        # #213: an empty key would switch authentication off without a word
        print("[strata] an API key was given but it is empty: set a key, or leave --api-key / STRATA_API_KEY out",
              file=sys.stderr)
        return 2
    svc.api_key = a.api_key or cfg.get("api_key", "")
    svc.cors_origins = origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), os.environ.get("STRATA_ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.allowed_hosts:
        print("[strata] Host check off: any name reaches this server (allowed_hosts \"*\")" if "*" in svc.allowed_hosts
              else f"[strata] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)", flush=True)
    svc.api_monitor = a.api_monitor or cfg.get("api_monitor") is True
    if svc.api_monitor:
        print("[strata] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept in "
              "memory" + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.cors_origins:
        print(f"[strata] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    svc.idle_unload_s = a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0)
    svc.min_free_vram_mib = a.min_free_vram_mib if a.min_free_vram_mib is not None else \
        int(cfg.get("min_free_vram_mib") or 0)
    svc.before_load = a.before_load or cfg.get("before_load") or None
    mode = str(cfg.get("anthropic_thinking") or "model")   # #278: "on_request" = only when the request asks
    if mode not in ("model", "on_request"):
        raise SystemExit(f"[strata] config anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    svc.anthropic_think_unasked = mode == "model"
    if cfg.get("reasoning_budget_tokens") is not None:  # #123: a default thinking budget for every request
        try:
            svc.reasoning_budget_tokens = cfg["reasoning_budget_tokens"]
            budget = svc.reasoning_budget({})
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if budget:
            print(f"[strata] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
                  flush=True)
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    svc.backend = cfg.get("backend")                    # "hip": the AMD cards' readings come from sysfs (#301)
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")))
            if svc.shared:
                print("[strata] other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
    if hub is not None:
        import atexit
        svc.mcp = hub
        print(f"[strata] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    httpd = serve(svc, host=a.host, port=a.port)
    svc.start_idle_unload()
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       open http://{here}:{a.port}/ in a browser to chat; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/", flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key; the web page asks for it)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Strata " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}/")
    # #96: docker stop sends SIGTERM, which Python ignores by default, so the container's PID 1 would be killed after
    # the grace period with the engine still running. SIGTERM takes Ctrl+C's path below (QUIT to the engine).
    # SIGINT keeps Python's own handler, so Ctrl+C and a second Ctrl+C work as before.
    def on_sigterm(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
    except (ValueError, OSError, AttributeError):         # not the main thread
        pass
    # [SSE 2026-12-27] health-watchdog captures thread stacks on a stall: sending SIGUSR1 dumps every thread
    # of this process to stderr (deploy/logs/strata-a.err.log) without ptrace (py-spy is blocked by yama).
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except (ValueError, OSError, AttributeError, RuntimeError):
        pass
    try:
        while True:
            time.sleep(1)                               # Windows never delivers Ctrl+C to an untimed Event.wait()
    except KeyboardInterrupt:
        print("\n[strata] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
        closers = [httpd.shutdown, getattr(engine, "close", None), vision.close if vision else None,
                   hub.close if hub is not None else None]
        for close in filter(None, closers):
            try:
                close()
            except KeyboardInterrupt:                   # a second Ctrl+C: don't wait for the engine to free its memory
                if getattr(engine, "proc", None):
                    engine.proc.kill()
        print("[strata] stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
