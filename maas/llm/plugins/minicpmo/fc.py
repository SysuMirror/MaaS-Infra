"""MiniCPM-o 5.5 function-calling (FC) duplex session over the Strata engine.

Implements the O5 FC slot protocol on top of the model plugin's workers and the trunk
``Service.generate_raw``: system prompt + tools block, per-unit media prefill, constrained greedy
decoding of ``<ai_spoken_slot>`` and ``<ai_non_spoken_slot>`` (think / tool_call / no_action),
tool-call parsing, and tool_result / standalone_event input events for the next unit.

Constrained decoding reuses the engine's generic ``ban_ids`` / ``allow_ids`` sampling options
(one token per step with max_new=1, so the KV prefix extends incrementally across steps).
"""
from __future__ import annotations

import base64
import copy
import json
import time
import uuid
from pathlib import Path

from maas.llm.plugins.minicpmo import hidden as hidden_mod
from maas.llm.plugins.minicpmo.workers import video_sources as _video_sources
from maas.llm.plugins.minicpmo.workers import video_options as _video_options
from maas.llm.plugins.minicpmo import prompt as prompt_mod
from maas.llm.plugins.minicpmo.duplex import (
    DEFAULT_REF_AUDIO, K_AI_NON_SPOKEN_END, K_AI_NON_SPOKEN_START, K_AI_SPOKEN_END,
    K_AI_SPOKEN_START, K_AUDIO_END, K_AUDIO_START, K_IM_END, K_IM_START, K_INPUT_EVENT_END,
    K_INPUT_EVENT_START, K_MEDIA_DUPLEX_UNIT, K_STANDALONE_END, K_STANDALONE_START,
    K_TOOL_CALL_ID_END, K_TOOL_CALL_ID_START, K_TOOL_RESPONSE_END, K_TOOL_RESPONSE_EVENT_END,
    K_TOOL_RESPONSE_EVENT_START, K_TOOL_RESPONSE_START, K_TOOL_STARTED, K_UNIT, K_UNIT_END,
    K_UNK, K_USER_AUDIO_END, K_USER_AUDIO_START, K_USER_VIDEO_END, K_USER_VIDEO_START,
)
from maas.llm.plugins.mme1 import MediaRecord, MediaStream, concatenate
from maas.llm.plugins.protocols.common import decode_text, normalize_ws_content
from maas.llm.plugins.protocols.duplex import TurnResult
from maas.llm.plugins.protocols import fc_protocol as FC
from maas.llm.plugins.protocols.fc_protocol import Sym, FcFsm, StepOptions, model_constraints


class _ToolCallManager:
    def __init__(self, id_start: int = 1):
        self.states: dict[str, dict] = {}
        self.pending_started: list[str] = []
        self.pending_errors: list[dict] = []
        self.pending_client: list[dict] = []
        self.next_id = max(1, int(id_start))

    def next_call_id(self) -> str:
        cid = f"tc_{self.next_id:06d}"
        self.next_id += 1
        return cid

    def register_call(self, call: FC.ToolCall) -> tuple[str, bool]:
        cid = self.next_call_id()
        ok = call.ok
        self.states[cid] = {"parse_ok": ok, "started_sent": False, "response_received": False}
        self.pending_started.append(cid)
        if not ok:
            self.pending_errors.append({
                "type": "tool_response", "call_id": cid,
                "content": FC.PARSE_ERROR_PREFIX + call.error,
            })
        return cid, ok

    def queue_tool_response(self, call_id: str, content: str) -> tuple[bool, str]:
        st = self.states.get(call_id)
        if st is None:
            return False, f"unknown tool_call_id: {call_id}"
        if st["response_received"]:
            return False, f"duplicate tool_response for tool_call_id: {call_id}"
        st["response_received"] = True
        self.pending_client.append({"type": "tool_response", "call_id": call_id, "content": str(content)})
        return True, ""

    def queue_standalone(self, content: str, event_id: str = "") -> None:
        self.pending_client.append({"type": "standalone_event", "content": str(content),
                                    "event_id": str(event_id or "")})

    def take_events_for_unit(self):
        events, processed, standalone_ids = [], [], []
        for cid in self.pending_started:
            if cid in self.states:
                self.states[cid]["started_sent"] = True
            events.append({"type": "tool_started", "call_id": cid})
            processed.append({"type": "tool_started", "tool_call_id": cid})
        self.pending_started.clear()
        for ev in self.pending_errors:
            events.append(ev)
            processed.append({"type": "tool_response", "tool_call_id": ev["call_id"]})
        self.pending_errors.clear()
        for ev in self.pending_client:
            events.append(ev)
            if ev["type"] == "standalone_event":
                standalone_ids.append(ev.get("event_id", ""))
            else:
                processed.append({"type": "tool_response", "tool_call_id": ev["call_id"]})
        self.pending_client.clear()
        return events, processed, standalone_ids


def _budget_value(schedule, default: int, unit_index: int) -> int:
    if not schedule:
        return default
    vals = [int(x) for x in schedule]
    if not vals:
        return default
    return vals[0] if unit_index <= 0 else vals[min(unit_index, len(vals) - 1)]


class MiniCPMFCState:
    def __init__(self, svc, plugin, payload: dict, session_id: str = ""):
        self.svc = svc
        self.plugin = plugin
        self.payload = payload or {}
        self.session_id = session_id
        self.workers = plugin.ensure_workers(svc)
        self.tok = svc.tok
        self.types = getattr(svc.tok, "token_types", None) or []

        # FC protocol token table (resolved from the model tokenizer)
        self.table, missing = FC.resolve_token_ids(
            lambda s: svc.tok.encode(s, parse_special=True))
        if missing:
            raise ValueError("FC tokenizer is missing protocol tokens: "
                             + ", ".join(FC.NAME.get(s, str(s)) for s in missing))
        self.reverse = FC.build_reverse(self.table)
        self.non_ordinary = [i for i, t in enumerate(self.types) if t != 1]

        # session config
        cfg = self.payload.get("system", {})
        self.tools = cfg.get("tools") if isinstance(cfg, dict) else None
        self.tools_json = json.dumps(self.tools, ensure_ascii=False) if self.tools else ""
        self.schemas = FC.parse_tool_schemas(self.tools_json)
        self.fc_greedy = bool(self.payload.get("fc_greedy", True))
        gen = self.payload.get("config") if isinstance(self.payload.get("config"), dict) else {}
        self.max_spoken = int(gen.get("max_spoken_tokens") or self.payload.get("max_spoken_tokens") or 20)
        self.generate_audio = bool(self.payload.get("generate_audio", False))
        self.use_tts = bool(self.payload.get("use_tts", False))
        self.input_mode = str(self.payload.get("input_mode") or "audio")
        self.max_slice_nums = self.payload.get("max_slice_nums")
        listen_b = gen.get("non_spoken_budgets_while_listening") or self.payload.get(
            "non_spoken_budgets_while_listening") or [45]
        speak_b = gen.get("non_spoken_budgets_while_speaking") or self.payload.get(
            "non_spoken_budgets_while_speaking") or [25]
        self.listen_budgets, self.speak_budgets = listen_b, speak_b
        # OmniAgent-Flow style time slicing: non-spoken (think/tool) decode yields the engine lane to
        # waiting voice units after this many tokens / milliseconds; the same unit resumes afterwards.
        self.non_spoken_slice_tokens = max(1, int(gen.get("non_spoken_slice_tokens")
                                               or self.payload.get("non_spoken_slice_tokens") or 8))
        self.non_spoken_slice_ms = max(1.0, float(gen.get("non_spoken_slice_ms")
                                                   or self.payload.get("non_spoken_slice_ms") or 40.0))
        self.tts_seed = int(gen.get("tts_seed") or 42)
        self.hidden_n_embd = 2048

        # prompt + streams
        self.fsm = FcFsm(tolerate_listen_during_open_turn=False)
        self.system_done = False
        self.prefix_ids: list[int] = []
        self.streams: list[MediaStream] = []
        self.system_ids: list[int] = []
        self.system_streams: list[MediaStream] = []
        self.units: list[dict] = []
        self.trim_count = 0
        self.unit_emb_path: str | None = None
        self._build_system()

        # tool call manager + queued upstream events
        self.calls = _ToolCallManager()
        self.tool_deltas: dict[str, str] = {}

        # TTS streaming turn state across units
        self.tts_turn_open = False
        self.unit_index = 0
        self._cur_tts_pairs: list[tuple[int, list[float]]] = []
        self._committed: dict | None = None
        self._snapshot_committed()

    def _snapshot_committed(self) -> None:
        # committed state for a forked preempt session: only complete units (never the in-progress unit)
        self._committed = {
            "prefix_ids": list(self.prefix_ids),
            "streams": list(self.streams),
            "units": [{"tokens": list(u["tokens"]), "streams": list(u["streams"])} for u in self.units],
            "system_ids": list(self.system_ids),
            "system_streams": list(self.system_streams),
            "unit_index": self.unit_index,
            "system_done": self.system_done,
            "fsm": copy.deepcopy(self.fsm),
            "tts_turn_open": self.tts_turn_open,
            "trim_count": self.trim_count,
        }

    def fork_committed(self, session_id: str = "") -> "MiniCPMFCState":
        """Clone this FC session's committed history (system, tools, prior units, FSM) for a preempt sub-session.

        The fork keeps FC protocol + tools + history context and uses a disjoint tool_call_id range so calls
        made by the two branches never collide.
        """
        snap = self._committed or {}
        sid = session_id or self.session_id
        child = MiniCPMFCState(self.svc, self.plugin, self.payload, session_id=sid)
        if snap:
            child.prefix_ids = list(snap["prefix_ids"])
            child.streams = list(snap["streams"])
            child.units = [{"tokens": list(u["tokens"]), "streams": list(u["streams"])} for u in snap["units"]]
            child.unit_index = int(snap["unit_index"])
            child.system_done = bool(snap["system_done"])
            child.fsm = copy.deepcopy(snap["fsm"])
            child.tts_turn_open = bool(snap["tts_turn_open"])
            child.trim_count = int(snap.get("trim_count") or 0)
        import time as _time
        import zlib as _zlib
        base = 1_000_000 + (int(_time.time() * 1000) % 100000 + (_zlib.crc32(sid.encode("utf-8")) % 1000)) * 1000
        child.calls = _ToolCallManager(id_start=base)
        child._forked = True
        child._snapshot_committed()
        return child

    def owns_call(self, call_id: str) -> bool:
        return call_id in self.calls.states or call_id in self.tool_deltas

    # ------------------------------------------------------------------ prompt
    def _encode_ordinary(self, text: str) -> list[int]:
        if not text:
            return []
        return self.tok.encode(text, parse_special=False)

    def _build_system(self) -> None:
        ids = [K_IM_START] + self._encode_ordinary("system\n")
        sys_block = self.payload.get("system") if isinstance(self.payload.get("system"), dict) else {}
        segments = sys_block.get("segments")
        if not segments:
            text = sys_block.get("text") or self.payload.get("system_prompt")
            if not text:
                vcp = self.payload.get("voice_clone_prompt")
                text = vcp or "You are a helpful assistant."
            segments = [{"kind": "text", "text": str(text)}]
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            kind = str(seg.get("kind") or "text")
            if kind == "text":
                ids += self._encode_ordinary(str(seg.get("text") or ""))
            elif kind == "audio":
                src = seg.get("audio")
                if isinstance(src, dict):
                    src = src.get("data") or src.get("url") or ""
                if isinstance(src, str) and not src.startswith("data:") and len(src) > 64:
                    src = "data:audio/wav;base64," + src
                if src:
                    em = self.workers.encode_audio(src)
                    rec = em.stream.records[0]
                    ids += [K_AUDIO_START] + [K_UNK] * rec.n_tokens + [K_AUDIO_END]
                    self.streams.append(em.stream)
        if self.tools:
            ids += self._encode_ordinary(FC.render_tool_system_block(self.tools))
        ids.append(K_IM_END)
        self.prefix_ids = ids
        self.system_ids = list(ids)
        self.system_streams = list(self.streams)
        self.units = []

    # ------------------------------------------------------------------ engine helpers
    def _is_ordinary(self, token: int) -> bool:
        return 0 <= token < len(self.types) and self.types[token] == 1

    def _symbol(self, token: int) -> Sym:
        return FC.symbol_of(self.table, self.reverse, token, self._is_ordinary)

    def _constraints(self, opts: StepOptions) -> tuple[list[int], list[int], int | None]:
        if not opts.model:
            raise ValueError("FC FSM allows no model token at " + self.fsm.state_label())
        if len(opts.model) == 1 and opts.model[0] != Sym.Ordinary:
            return [], [int(self.table[opts.model[0]])], int(self.table[opts.model[0]])
        ban, allow = model_constraints(opts, self.table, self.non_ordinary, set())
        return ban, allow, None

    def _trim_for_unit(self, svc, unit_tokens: list[int]) -> None:
        """Sliding window over complete FC units (system prompt/tools/audio always kept)."""
        ctx = int(getattr(getattr(svc, "engine", None), "max_context", 0) or 0)
        if ctx <= 0:
            return
        budgets = [int(x) for x in (self.speak_budgets + self.listen_budgets) if isinstance(x, (int, float)) and x > 0]
        max_budget = max(budgets) if budgets else 256
        reserve = max(self.max_spoken * 2 + max_budget + 128, 512)
        reserve = min(reserve, max(256, ctx // 2))
        budget = max(64, ctx - 8 - reserve)
        sys_len = len(self.system_ids)
        if sys_len + len(unit_tokens) > budget:
            raise ValueError(f"FC unit ({sys_len + len(unit_tokens)} tokens incl. system) exceeds the "
                             f"context budget ({budget} of {ctx})")
        units = self.units

        def total() -> int:
            return sys_len + len(unit_tokens) + sum(len(u["tokens"]) for u in units)

        if total() <= budget:
            return
        target = max(sys_len + len(unit_tokens), min(int(budget * 0.6), 512))
        dropped = 0
        while units:
            used = total()
            if used > budget or (used > target and len(units) > 1):
                units.pop(0)
                dropped += 1
            else:
                break
        self.prefix_ids = list(self.system_ids) + [t for u in units for t in u["tokens"]]
        self.streams = list(self.system_streams) + [st for u in units for st in u["streams"]]
        if dropped:
            self.trim_count += dropped
            print(f"[minicpmo] FC context trim: dropped={dropped} kept_units={len(units)} "
                  f"tokens={len(self.prefix_ids)} budget={budget} ctx={ctx}", flush=True)

    def _step_token(self, svc, opts: StepOptions, *, want_hidden: bool = False, priority="normal"):
        ctx = int(getattr(getattr(svc, "engine", None), "max_context", 0) or 0)
        if ctx > 0 and len(self.prefix_ids) + 1 + 8 > ctx:
            raise ValueError(f"FC context window exceeded ({len(self.prefix_ids)} prompt tokens, ctx={ctx})")
        ban, allow, forced = self._constraints(opts)
        sampling = {"temperature": 0.0 if self.fc_greedy else 0.7}
        if forced is not None:
            sampling["allow_ids"] = [forced]
        else:
            if allow:
                sampling["allow_ids"] = allow
            if ban:
                sampling["ban_ids"] = ban
        hid = None
        if want_hidden:
            hid = str(self.workers.dir / f"fc-{uuid.uuid4().hex[:12]}.hid")
        tokens, _finish = svc.generate_raw(self.prefix_ids, 1, sampling=sampling,
                                           embeddings=self.unit_emb_path, hidden_out=hid,
                                           stop_ids=set(), priority=priority)
        tok = int(tokens[0]) if tokens else -1
        if hid:
            try:
                if Path(hid).exists():
                    ne, recs = hidden_mod.read_hid1(hid)
                    self.hidden_n_embd = ne
                    for t, h in recs:
                        if hidden_mod.is_tts_token(self.types, t, duplex=True):
                            self._cur_tts_pairs.append((t, h))
            except Exception:
                pass
            finally:
                Path(hid).unlink(missing_ok=True)
        return tok

    def _append_framework(self, token: int, sym: Sym, actor: str = "any") -> None:
        if not self.fsm.advance(sym, actor):
            raise ValueError(f"FC FSM rejected {FC.NAME.get(sym, sym)} at {self.fsm.state_label()}")
        self.prefix_ids.append(int(token))

    # ------------------------------------------------------------------ upstream events
    def queue_upstream(self, kind: str, payload: dict) -> tuple[bool, str]:
        payload = payload or {}
        if kind == "standalone_event":
            self.calls.queue_standalone(str(payload.get("content") or ""), str(payload.get("event_id") or ""))
            return True, ""
        if kind == "tool_result":
            return self.calls.queue_tool_response(str(payload.get("tool_call_id") or ""),
                                                  str(payload.get("content") or ""))
        if kind == "tool_result.delta":
            cid = str(payload.get("tool_call_id") or "")
            if not cid or "delta" not in payload:
                return False, "tool_result.delta needs tool_call_id and delta"
            self.tool_deltas[cid] = self.tool_deltas.get(cid, "") + str(payload.get("delta") or "")
            return True, ""
        if kind == "tool_result.done":
            cid = str(payload.get("tool_call_id") or "")
            if cid not in self.tool_deltas:
                return False, f"tool_result.done without delta for '{cid}'"
            content = self.tool_deltas.pop(cid)
            return self.calls.queue_tool_response(cid, content)
        return False, f"unknown upstream event: {kind}"

    def _encode_events(self, events: list[dict]) -> list[int]:
        if not events:
            return []
        out = [K_INPUT_EVENT_START]
        for ev in events:
            etype = ev["type"]
            if etype == "standalone_event":
                out += [K_STANDALONE_START] + self._encode_ordinary(ev.get("content", "")) + [K_STANDALONE_END]
            elif etype == "tool_started":
                out += [K_TOOL_RESPONSE_EVENT_START, K_TOOL_CALL_ID_START]
                out += self._encode_ordinary(ev["call_id"])
                out += [K_TOOL_CALL_ID_END, K_TOOL_STARTED, K_TOOL_RESPONSE_EVENT_END]
            else:  # tool_response
                out += [K_TOOL_RESPONSE_EVENT_START, K_TOOL_CALL_ID_START]
                out += self._encode_ordinary(ev["call_id"])
                out += [K_TOOL_CALL_ID_END, K_TOOL_RESPONSE_START]
                out += self._encode_ordinary(ev.get("content", ""))
                out += [K_TOOL_RESPONSE_END, K_TOOL_RESPONSE_EVENT_END]
        out.append(K_INPUT_EVENT_END)
        return out

    # ------------------------------------------------------------------ unit step
    def step(self, svc, inp: dict, emit=None) -> TurnResult:
        input_id = str(inp.get("input_id") or f"unit_{self.unit_index}")

        def send(ev: dict) -> None:
            if emit is not None:
                ev = dict(ev)
                ev.setdefault("session_id", self.session_id)
                ev.setdefault("input_id", input_id)
                emit(ev)
        if not self.system_done:
            if not self.fsm.advance(Sym.SystemPrefill, "any"):
                raise ValueError("FC FSM rejected SystemPrefill")
            self.system_done = True

        # input events queued since the previous unit
        events, processed, standalone_ids = self.calls.take_events_for_unit()

        # ---- unit media + prompt tokens
        unit_streams: list[MediaStream] = []
        tokens: list[int] = [K_UNIT]
        frames = inp.get("video_frames") or []
        video_tasks = []
        top_vopts = _video_options(inp)
        for key in ("video", "video_url", "input_video"):
            if inp.get(key):
                for src in _video_sources(inp.get(key)):
                    video_tasks.append((src, top_vopts))
        if not frames and inp.get("messages"):
            # tolerate turn-shaped payloads on an FC session: only media parts are meaningful
            for m in inp.get("messages") or []:
                for it in (m.get("content") if isinstance(m.get("content"), list) else []):
                    if isinstance(it, dict):
                        if it.get("type") == "image":
                            frames.append(it.get("data") or it.get("source") or "")
                        elif it.get("type") in ("video", "video_url", "input_video"):
                            for src in _video_sources(it):
                                video_tasks.append((src, _video_options(inp, it)))
                        elif it.get("type") == "audio":
                            inp = dict(inp)
                            inp["audio_base64"] = it.get("data") or inp.get("audio_base64")
        audio = inp.get("audio_base64")
        if video_tasks:
            for src, vopts in video_tasks:
                for raw in self.workers.video_frames(src, max_frames=vopts["max_frames"], fps=vopts["fps"],
                                                     max_side=vopts["max_side"]):
                    frames.append(base64.b64encode(raw).decode("ascii"))
            if not audio:
                for src, vopts in video_tasks:
                    if not vopts.get("extract_audio", True):
                        continue
                    try:
                        wav = self.workers.video_audio(src)
                    except Exception:
                        wav = None
                    if wav:
                        audio = wav
                        break
        if frames:
            ms = self.max_slice_nums if isinstance(self.max_slice_nums, int) and self.max_slice_nums > 0 else None
            # only 1 frame is supported in omni mode; extra frames concatenate as additional image groups
            img_tokens: list[int] = []
            for fr in frames:
                em = self.workers.encode_image(str(fr), ms)
                unit_streams.append(em.stream)
                img_tokens += prompt_mod._image_tokens(em.stream, self.tok)
            tokens += [K_USER_VIDEO_START] + img_tokens + [K_USER_VIDEO_END]
        if audio:
            em = self.workers.encode_audio(audio if isinstance(audio, (bytes, bytearray)) else str(audio))
            rec = em.stream.records[0]
            flagged = MediaStream([MediaRecord(rec.kind, rec.n_tokens, rec.n_embd, rec.group,
                                               rec.grid_h, rec.grid_w, rec.canvas_h, rec.canvas_w,
                                               rec.h_off, rec.w_off, rec.flags | K_MEDIA_DUPLEX_UNIT,
                                               rec.data)])
            unit_streams.append(flagged)
            tokens += [K_USER_AUDIO_START] + [K_UNK] * rec.n_tokens + [K_USER_AUDIO_END]
        tokens += self._encode_events(events)
        tokens.append(K_AI_SPOKEN_START)

        # In --batch mode the engine has separate session slots: do NOT hold the engine lane for the whole
        # unit (that would block voice priority).  Each _step_token acquires the lane at its own priority.
        lock = getattr(svc, "fifo", None)
        use_outer_lock = lock is not None and not int(getattr(getattr(svc, "engine", None), "batch", 0) or 0)
        if use_outer_lock:
            lock.acquire()
        try:
            self._trim_for_unit(svc, tokens)
            self.streams.extend(unit_streams)
            if self.streams:
                path = self.workers.dir / f"fc-unit-{uuid.uuid4().hex[:12]}.mme"
                concatenate(self.streams, path)
                self.unit_emb_path = str(path)
            else:
                self.unit_emb_path = None

            # ---- FSM bookkeeping for the unit prefill (feeder semantics: skip media/event tokens)
            if not self.fsm.advance(Sym.UnitStart, "any"):
                raise ValueError("FC FSM rejected <unit>")
            self.unit_index = self.fsm.unit_index
            if not self.fsm.advance(Sym.UnitPrefill, "any"):
                raise ValueError("FC FSM rejected UnitPrefill")
            if not self.fsm.advance(Sym.AiSpokenSlotStart, "any"):
                raise ValueError("FC FSM rejected <ai_spoken_slot>")
            unit_start = len(self.prefix_ids)
            self.prefix_ids.extend(tokens)

            send({"type": "response.unit.started", "input_id": input_id, "unit_index": self.unit_index,
                  "tool_events": processed, "standalone_events": [{"event_id": e} if e else {} for e in standalone_ids]})

            want_audio = bool(self.use_tts and self.generate_audio)
            spk = self._decode_spoken(svc, want_audio, send)

            # ---- framework: close spoken slot, open non-spoken slot
            self._append_framework(K_AI_SPOKEN_END, Sym.AiSpokenSlotEnd)
            self._append_framework(K_AI_NON_SPOKEN_START, Sym.AiNonSpokenSlotStart)

            # ---- spoken events + streaming TTS
            reason = "listen" if spk["listen"] else ("turn_eos" if spk["turn_eos"] else
                                                     ("tts_pad" if spk["pad"] else "slot_eos"))
            spoken_end = {"type": "response.spoken.end", "unit_index": self.unit_index, "reason": reason}
            if reason == "turn_eos":
                spoken_end["full_text"] = spk["text"]
            send(spoken_end)
            if want_audio:
                if spk["listen"]:
                    if self.tts_turn_open:
                        self._tts_flush(send)
                elif spk["text"] or spk["turn_eos"] or self._cur_tts_pairs:
                    self._tts_chunk(send, self._cur_tts_pairs, bool(spk["turn_eos"]))

            # ---- non-spoken slot (think / tool calls / no action)
            ns = self._decode_non_spoken(svc, spk, send)
            self._append_framework(K_AI_NON_SPOKEN_END, Sym.AiNonSpokenSlotEnd)
            self._append_framework(K_UNIT_END, Sym.UnitEnd)

            send({"type": "response.non_spoken.end", "unit_index": self.unit_index, "reason": ns["reason"]})
            send({"type": "response.unit.committed", "unit_index": self.unit_index,
                  "resume": {"status": "unavailable", "reason": "unsupported"}})
            self.units.append({"tokens": list(self.prefix_ids[unit_start:]), "streams": list(unit_streams)})
            if self.unit_emb_path:
                Path(self.unit_emb_path).unlink(missing_ok=True)
                self.unit_emb_path = None
            self._snapshot_committed()
            return TurnResult(input_id=input_id, text=spk["text"] if not spk["listen"] else "",
                              finish="stop", unit_index=self.unit_index, listen=bool(spk["listen"]),
                              native_events=True)
        finally:
            if use_outer_lock:
                lock.release()


    # ------------------------------------------------------------------ spoken slot
    def _decode_spoken(self, svc, want_audio: bool, send) -> dict:
        self._cur_tts_pairs = []
        max_new = max(2, self.max_spoken)
        is_listen = is_speaking = turn_eos = pad = terminated = False
        text_ids: list[int] = []
        emitted_text = ""
        self.emitted_tts_text = ""
        for j in range(max_new):
            opts = self.fsm.options()
            tok = self._step_token(svc, opts, want_hidden=want_audio, priority="voice")
            if tok < 0:
                raise ValueError("FC engine produced no token in spoken slot")
            sym = self._symbol(tok)
            if sym == Sym.UnknownControl:
                raise ValueError(f"FC protocol violation: non-protocol control token {tok}")
            if not self.fsm.advance(sym, "model"):
                raise ValueError(f"FC protocol violation: {FC.NAME.get(sym, sym)} at {self.fsm.state_label()}")
            self.prefix_ids.append(tok)
            is_listen |= sym == Sym.Listen
            is_speaking |= sym == Sym.Speak
            turn_eos |= sym == Sym.SpokenTurnEos
            pad |= sym == Sym.TtsPad
            if sym == Sym.Ordinary:
                text_ids.append(tok)
                full = decode_text(svc, text_ids)
                if full != emitted_text:
                    piece = full[len(emitted_text):] if full.startswith(emitted_text) else full
                    emitted_text = full
                    if piece:
                        send({"type": "response.spoken.delta", "unit_index": self.unit_index,
                              "steps": [{"kind": "text", "text": piece}]})
            if sym in (Sym.Listen, Sym.SpokenSlotEos, Sym.SpokenTurnEos):
                terminated = True
                break

        # close the spoken slot tail exactly like llama-omni fc_close_spoken_tail
        if not terminated or turn_eos:
            flags = {"turn_eos": turn_eos, "pad": pad}
            self._close_spoken_tail(svc, want_audio, flags)
            turn_eos = flags["turn_eos"]
            pad = flags["pad"]

        # final full text (deltas already streamed)
        text = "" if is_listen else decode_text(svc, text_ids)
        return {"listen": is_listen, "speaking": is_speaking, "turn_eos": turn_eos, "pad": pad,
                "text": text}

    def _close_spoken_tail(self, svc, want_audio: bool, flags: dict) -> None:
        opts = self.fsm.options()
        if not opts.model_has(Sym.SpokenSlotEos):
            if not opts.model_has(Sym.SpokenTurnEos):
                raise ValueError("FC cannot close spoken slot at " + self.fsm.state_label())
            self._force_model_token(svc, Sym.SpokenTurnEos, want_audio)
            flags["turn_eos"] = True
            opts = self.fsm.options()
        if not opts.model_has(Sym.SpokenSlotEos):
            raise ValueError("FC cannot close spoken slot at " + self.fsm.state_label())
        self._force_model_token(svc, Sym.SpokenSlotEos, want_audio)

    def _force_model_token(self, svc, sym: Sym, want_audio: bool) -> None:
        tid = int(self.table[sym])
        opts = StepOptions(track="spoken")
        opts.add_model(sym)
        tok = self._step_token(svc, opts, want_hidden=want_audio, priority="voice")
        if tok != tid:
            raise ValueError(f"FC constrained decode returned {tok}, expected {FC.NAME.get(sym, sym)}={tid}")
        if not self.fsm.advance(sym, "model"):
            raise ValueError(f"FC FSM rejected forced {FC.NAME.get(sym, sym)} at {self.fsm.state_label()}")
        self.prefix_ids.append(tok)

    # ------------------------------------------------------------------ streaming TTS
    def _tts_chunk(self, send, pairs: list[tuple[int, list[float]]], end_of_turn: bool) -> None:
        if not self.tts_turn_open:
            self.workers.tts_stream_begin(True, self.tts_seed)
            self.tts_turn_open = True

        def on_pcm(data: bytes):
            if data:
                send({"type": "response.spoken.delta", "unit_index": self.unit_index,
                      "audio": base64.b64encode(data).decode("ascii"), "sample_rate": 24000})

        ne = len(pairs[0][1]) if pairs else self.hidden_n_embd
        try:
            self.workers.tts_stream_chunk(pairs, ne, end_of_turn, on_pcm=on_pcm)
        finally:
            if end_of_turn:
                self.tts_turn_open = False

    def _tts_flush(self, send) -> None:
        self._tts_chunk(send, [], True)

    # ------------------------------------------------------------------ non-spoken slot
    def _decode_non_spoken(self, svc, spk: dict, send) -> dict:
        speaking = bool(spk["speaking"] or spk["pad"])
        budget = _budget_value(self.speak_budgets if speaking else self.listen_budgets,
                               25 if speaking else 45, self.unit_index)
        used = 0
        close_reason = "eos"
        block = None
        think_ids: list[int] = []
        think_text = ""
        tool_ids: list[int] = []
        tool_wire = ""
        tool_call_id = ""
        slice_tokens = 0
        slice_t0 = time.monotonic()
        while True:
            if slice_tokens >= self.non_spoken_slice_tokens or (time.monotonic() - slice_t0) * 1000.0 >= self.non_spoken_slice_ms:
                # End of a time slice: if a voice/full-duplex unit is waiting, let it take the engine lane.
                # The lock itself is released between _step_token calls, so this only parks the low-priority
                # loop while the voice unit runs (bounded, and the same unit continues right afterwards).
                gate = getattr(svc, "fifo", None)
                if gate is not None and hasattr(gate, "yield_turn"):
                    gate.yield_turn(2, timeout=min(0.5, self.non_spoken_slice_ms / 1000.0 * 4))
                slice_tokens = 0
                slice_t0 = time.monotonic()
            if used >= 4096 or (budget >= 0 and used >= budget):
                self._append_framework(int(self.table[Sym.NonSpokenBudgetReached]),
                                       Sym.NonSpokenBudgetReached, "any")
                close_reason = "budget_reached"
                break
            opts = self.fsm.options()
            tok = self._step_token(svc, opts, want_hidden=False, priority="low")
            slice_tokens += 1
            if tok < 0:
                raise ValueError("FC engine produced no token in non-spoken slot")
            sym = self._symbol(tok)
            if sym == Sym.UnknownControl:
                raise ValueError(f"FC protocol violation: non-protocol control token {tok} at "
                                 + self.fsm.state_label())
            if not self.fsm.advance(sym, "model"):
                raise ValueError(f"FC protocol violation: {FC.NAME.get(sym, sym)} at {self.fsm.state_label()}")
            self.prefix_ids.append(tok)
            used += 1
            if sym == Sym.ThinkStart:
                block = "think"
                think_ids = []
                think_text = ""
                send({"type": "response.think.begin", "unit_index": self.unit_index})
            elif sym == Sym.ThinkEnd:
                send({"type": "response.think.end", "unit_index": self.unit_index, "full_text": think_text})
                block = None
            elif sym == Sym.ToolCallStart:
                block = "tool_call"
                tool_ids = []
                tool_wire = ""
                tool_call_id = self.calls.next_call_id()
                self.calls.next_id -= 1  # register_call will allocate the same id
                send({"type": "response.tool_call.begin", "unit_index": self.unit_index,
                      "tool_call_id": tool_call_id})
            elif sym == Sym.ToolCallEnd:
                call = FC.parse_tool_call(tool_wire, self.schemas)
                if call.error:
                    call.name = call.name or ""
                # the manager allocates the same id we announced at ToolCallStart
                cid, ok = self.calls.register_call(call)
                # register_call allocated the next id: patch it back to the announced one
                if cid != tool_call_id:
                    self._rekey_call(cid, tool_call_id)
                    cid = tool_call_id
                ev = {"type": "response.tool_call.done", "unit_index": self.unit_index,
                      "tool_call_id": cid, "full_text": tool_wire}
                if call.ok:
                    ev["call"] = {"name": call.name, "arguments": call.arguments}
                else:
                    ev["error"] = call.error
                send(ev)
                block = None
            elif sym == Sym.Ordinary:
                if block == "think":
                    think_ids.append(tok)
                    full = decode_text(svc, think_ids)
                    if len(full) > len(think_text):
                        piece = full[len(think_text):]
                        think_text = full
                        send({"type": "response.think.delta", "unit_index": self.unit_index,
                              "steps": [{"kind": "text", "text": piece}]})
                elif block == "tool_call":
                    tool_ids.append(tok)
                    full = decode_text(svc, tool_ids)
                    if len(full) > len(tool_wire):
                        piece = full[len(tool_wire):]
                        tool_wire = full
                        send({"type": "response.tool_call.delta", "unit_index": self.unit_index,
                              "tool_call_id": tool_call_id,
                              "steps": [{"kind": "text", "text": piece}]})
            elif sym == Sym.NoAction:
                close_reason = "no_action"
                break
            elif sym == Sym.NonSpokenEos:
                close_reason = "eos"
                break
        return {"reason": close_reason, "steps": used}

    def _rekey_call(self, new_id: str, announced_id: str) -> None:
        """Make the call registered under ``new_id`` visible under the id already sent to the client."""
        if announced_id == new_id:
            return
        st = self.calls.states.pop(new_id, None)
        if st is not None:
            self.calls.states[announced_id] = st
        for lst in (self.calls.pending_started,):
            for i, cid in enumerate(lst):
                if cid == new_id:
                    lst[i] = announced_id
        for ev in self.calls.pending_errors:
            if ev.get("call_id") == new_id:
                ev["call_id"] = announced_id
