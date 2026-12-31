"""Native MiniCPM-o 5.5 streaming-duplex unit state machine.

Builds the O5 duplex prompt (system + reference audio + slot protocol) and sends each unit as a
growing prompt to the Strata engine, which reuses the matching KV prefix across requests.  The
model decides <|listen|> / <|speak|> and emits text inside <ai_spoken_slot>.</unit>; text hidden
states feed the TTS worker for optional unit speech.
"""
from __future__ import annotations

import base64
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from maas.llm.plugins.minicpmo import hidden as hidden_mod
from maas.llm.plugins.minicpmo.workers import video_sources as _video_sources
from maas.llm.plugins.minicpmo.workers import video_options as _video_options
from maas.llm.plugins.minicpmo import prompt as prompt_mod
from maas.llm.plugins.mme1 import MediaRecord, MediaStream, concatenate
from maas.llm.plugins.protocols.common import decode_text, wav_to_f32_b64
from maas.llm.plugins.protocols.duplex import TurnResult

K_IMAGE_START = 248078
K_IMAGE_END = 248079
K_SLICE_START = 248088
K_SLICE_END = 248089
K_AUDIO_START = 248070
K_AUDIO_END = 248071
K_UNK = 248077
K_UNIT = 248094
K_UNIT_END = 248095
K_LISTEN = 248102
K_SPEAK = 248103
K_TURN_EOS = 248143
K_CHUNK_EOS = 248114
K_CHUNK_TTS_EOS = 248116
K_IM_START = 248045
K_IM_END = 248046
K_EOS = 248044
K_TTS_PAD = 248117
K_USER_VIDEO_START = 248144
K_USER_VIDEO_END = 248145
K_USER_AUDIO_START = 248146
K_USER_AUDIO_END = 248147
K_INPUT_EVENT_START = 248148
K_INPUT_EVENT_END = 248149
K_TOOL_RESPONSE_EVENT_START = 248150
K_TOOL_RESPONSE_EVENT_END = 248151
K_TOOL_CALL_ID_START = 248152
K_TOOL_CALL_ID_END = 248153
K_TOOL_STARTED = 248154
K_TOOL_RESPONSE_START = 248066
K_TOOL_RESPONSE_END = 248067
K_STANDALONE_START = 248157
K_STANDALONE_END = 248158
K_AI_SPOKEN_START = 248159
K_AI_SPOKEN_END = 248160
K_AI_NON_SPOKEN_START = 248161
K_AI_NON_SPOKEN_END = 248162
K_NO_ACTION = 248163
K_NON_SPOKEN_EOS = 248164
K_NON_SPOKEN_BUDGET = 248165
K_MEDIA_DUPLEX_UNIT = 1 << 3
# O5 duplex sampling masks (llama-omni duplex_sample_o5): slot/event protocol tokens + <|tts_pad|> never sampled
DUPLEX_BAN_IDS = [K_USER_VIDEO_START, K_USER_VIDEO_END, K_USER_AUDIO_START, K_USER_AUDIO_END,
                  K_AI_SPOKEN_START, K_AI_SPOKEN_END, K_INPUT_EVENT_START, K_INPUT_EVENT_END,
                  K_STANDALONE_START, K_STANDALONE_END, K_TTS_PAD]
# unit terminates on <|listen|> / <|chunk_eos|> / <|chunk_tts_eos|> (llama-omni O5 duplex_decode_unit_o5)
DUPLEX_STOPS = {K_LISTEN, K_CHUNK_EOS, K_CHUNK_TTS_EOS}
DUPLEX_SYSTEM_PREFIX = "Streaming Duplex Conversation! "

DEFAULT_REF_AUDIO = "/home/cloud/maas/llm/engines/llama-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav"
DEFAULT_DUPLEX_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 100,
                           "repetition_penalty": 1.05, "penalty_last_n": 512,
                           "ban_ids": list(DUPLEX_BAN_IDS)}


@dataclass
class MiniCPMDuplexState:
    prefix_ids: list[int] = field(default_factory=list)
    streams: list[MediaStream] = field(default_factory=list)
    opened: bool = False
    # sliding-window bookkeeping: the system turn is never trimmed; each closed unit keeps its own
    # token slice + media streams so the oldest units can be dropped when the context fills up.
    system_ids: list[int] = field(default_factory=list)
    system_streams: list[MediaStream] = field(default_factory=list)
    units: list[dict] = field(default_factory=list)


class MiniCPMDuplexSession:
    def __init__(self, svc, plugin, system_text: str, session_id: str = ""):
        self.plugin = plugin
        self.system_text = system_text
        self.session_id = session_id
        self.workers = plugin.ensure_workers(svc)
        self.state = MiniCPMDuplexState()
        self.tts_turn_open = False
        self.hidden_n_embd = 2048
        self.trim_count = 0
        self._open(svc)

    def _open(self, svc):
        tok = svc.tok
        ref_path = None
        cfg = dict(getattr(svc, "plugin_config", None) or {})
        nested = (cfg.get("plugins") or {}).get("minicpmo") if isinstance(cfg.get("plugins"), dict) else None
        merged = dict(cfg)
        if isinstance(nested, dict):
            merged.update(nested)
        ref_path = merged.get("ref_audio_wav") or DEFAULT_REF_AUDIO
        ref_stream = None
        if ref_path and Path(ref_path).exists():
            em = self.workers.encode_audio(str(ref_path))
            ref_stream = em.stream
        # O5 duplex system turn: <|im_start|>system\nStreaming Duplex Conversation! <system>\n<|audio_start|>
        # [ref audio embeddings] <|audio_end|><|im_end|>\n  (llama-omni stream_prefill O5 duplex branch)
        prefix_text = f"<|im_start|>system\n{DUPLEX_SYSTEM_PREFIX}{self.system_text}\n"
        tokens = tok.encode(prefix_text, parse_special=True) + [K_AUDIO_START]
        if ref_stream and ref_stream.records:
            n_ref = ref_stream.records[0].n_tokens
            tokens += [K_UNK] * n_ref
            self.state.streams.append(ref_stream)
        tokens += tok.encode("<|audio_end|><|im_end|>\n", parse_special=True)
        self.state.prefix_ids = tokens
        self.state.system_ids = list(tokens)
        self.state.system_streams = list(self.state.streams)
        self.state.units = []
        self.state.opened = True

    @staticmethod
    def _sampling(svc):
        cfg = dict(getattr(svc, "plugin_config", None) or {})
        if isinstance(cfg.get("duplex_sampling"), dict):
            return dict(cfg["duplex_sampling"])
        nested = (cfg.get("plugins") or {}).get("minicpmo") if isinstance(cfg.get("plugins"), dict) else None
        if isinstance(nested, dict) and isinstance(nested.get("duplex_sampling"), dict):
            return dict(nested["duplex_sampling"])
        defaults = dict(getattr(svc, "sampling_defaults", {}) or {})
        if defaults and defaults.get("temperature", 0) > 0:
            defaults.setdefault("ban_ids", list(DUPLEX_BAN_IDS))
            return defaults
        return dict(DEFAULT_DUPLEX_SAMPLING)

    def _unit_tokens(self, svc, workers, inp: dict) -> tuple[list[int], list[MediaStream]]:
        tok = svc.tok
        tokens = [K_UNIT]
        streams: list[MediaStream] = []
        frames = inp.get("video_frames") or []
        audio = inp.get("audio_base64")
        video_tasks = []
        top_vopts = _video_options(inp)
        for key in ("video", "video_url", "input_video"):
            if inp.get(key):
                for src in _video_sources(inp.get(key)):
                    video_tasks.append((src, top_vopts))
        if not frames and not audio and inp.get("messages"):
            # tolerate text-only / turn-shaped payloads on a full-duplex session
            for m in inp["messages"]:
                c = m.get("content")
                if isinstance(c, str):
                    tokens += tok.encode(c, parse_special=True)
                elif isinstance(c, list):
                    for it in c:
                        if isinstance(it, dict) and it.get("type") == "text":
                            tokens += tok.encode(str(it.get("text", "")), parse_special=True)
                        elif isinstance(it, dict) and it.get("type") == "image":
                            src = it.get("data") or it.get("source") or ""
                            frames.append(src)
                        elif isinstance(it, dict) and it.get("type") in ("video", "video_url", "input_video"):
                            for src in _video_sources(it):
                                video_tasks.append((src, _video_options(inp, it)))
                        elif isinstance(it, dict) and it.get("type") == "audio":
                            audio = it.get("data") or audio
        if video_tasks:
            for src, vopts in video_tasks:
                for raw in workers.video_frames(src, max_frames=vopts["max_frames"], fps=vopts["fps"],
                                                max_side=vopts["max_side"]):
                    frames.append(base64.b64encode(raw).decode("ascii"))
            if not audio:
                for src, vopts in video_tasks:
                    if not vopts.get("extract_audio", True):
                        continue
                    try:
                        wav = workers.video_audio(src)
                    except Exception:
                        wav = None
                    if wav:
                        audio = wav
                        break
        if frames:
            tokens.append(K_USER_VIDEO_START)
            for fr in frames:
                em = workers.encode_image(str(fr))
                streams.append(em.stream)
                tokens += prompt_mod._image_tokens(em.stream, tok)
            tokens.append(K_USER_VIDEO_END)
        if audio:
            em = workers.encode_audio(audio if isinstance(audio, (bytes, bytearray)) else str(audio))
            rec = em.stream.records[0]
            flagged = MediaStream([MediaRecord(rec.kind, rec.n_tokens, rec.n_embd, rec.group,
                                               rec.grid_h, rec.grid_w, rec.canvas_h, rec.canvas_w,
                                               rec.h_off, rec.w_off, rec.flags | K_MEDIA_DUPLEX_UNIT,
                                               rec.data)])
            streams.append(flagged)
            tokens += [K_USER_AUDIO_START] + [K_UNK] * rec.n_tokens + [K_USER_AUDIO_END]
        tokens.append(K_AI_SPOKEN_START)
        return tokens, streams

    def _trim_for_unit(self, svc, unit_tokens: list[int], max_new: int) -> None:
        """Sliding window over complete units when the cumulative duplex prefix would overflow the context.

        The system turn (text + reference audio) is preserved.  When the new prompt diverges after the
        system prefix, the engine's session match returns 0 and q36 safely resets/re-prefills the trimmed
        prefix; subsequent units reuse that new prefix again.
        """
        ctx = int(getattr(getattr(svc, "engine", None), "max_context", 0) or 0)
        if ctx <= 0:
            return
        reserve = max(int(max_new) + 64, 128)
        budget = max(64, ctx - 8 - reserve)
        sys_len = len(self.state.system_ids)
        if sys_len + len(unit_tokens) > budget:
            raise ValueError(f"duplex unit ({sys_len + len(unit_tokens)} tokens incl. system) exceeds the "
                             f"context budget ({budget} of {ctx})")
        units = self.state.units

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
        self.state.prefix_ids = list(self.state.system_ids) + [t for u in units for t in u["tokens"]]
        self.state.streams = list(self.state.system_streams) + [st for u in units for st in u["streams"]]
        if dropped:
            self.trim_count += dropped
            print(f"[minicpmo] duplex context trim: dropped={dropped} kept_units={len(units)} "
                  f"tokens={len(self.state.prefix_ids)} budget={budget} ctx={ctx}", flush=True)

    def _emit_audio(self, emit, pcm: bytes, input_id: str) -> None:
        if emit is None or not pcm:
            return
        emit({"type": "response.output.delta", "input_id": input_id, "kind": "audio",
              "audio": base64.b64encode(pcm).decode("ascii"), "sample_rate": 24000})

    def step(self, svc, inp: dict, want_audio: bool, emit=None, cancel=None) -> TurnResult:
        input_id = str(inp.get("input_id") or "unit")
        if emit is not None:
            emit({"type": "response.unit.started", "input_id": input_id})
        unit_tokens, unit_streams = self._unit_tokens(svc, self.workers, inp)
        gen = inp.get("generation") or {}
        max_new = int(gen.get("max_new_tokens") or 20)
        self._trim_for_unit(svc, unit_tokens, max_new)
        prefix = list(self.state.prefix_ids) + unit_tokens
        all_streams = self.state.streams + unit_streams
        emb = None
        if all_streams:
            emb = str(self.workers.dir / f"duplex-{uuid.uuid4().hex[:12]}.mme")
            concatenate(all_streams, emb)
        hid = str(self.workers.dir / f"tts-{uuid.uuid4().hex[:12]}.hid") if (want_audio and svc.model_plugin) else None
        stop_box: list[int] = []
        streamed_text = {"s": ""}

        def on_token(tok, idx):
            if emit is None:
                return
            full = decode_text(svc, streamed_text.setdefault("tokens", []) + [tok])
            streamed_text["tokens"].append(tok)
            prev = streamed_text["s"]
            if full != prev:
                piece = full[len(prev):] if full.startswith(prev) else full
                streamed_text["s"] = full
                if piece:
                    emit({"type": "response.output.delta", "input_id": input_id, "kind": "text",
                          "text": piece})

        tokens, finish = svc.generate_raw(prefix, max_new, sampling=self._sampling(svc), embeddings=emb,
                                          hidden_out=hid, stop_ids=set(DUPLEX_STOPS), stop_box=stop_box,
                                          on_token=on_token if emit is not None else None, priority="voice",
                                          cancel=cancel)
        if cancel is not None and cancel.is_set():
            # barge-in: a new speech/input arrived while this unit was generating; drop the partial unit
            if emb:
                Path(emb).unlink(missing_ok=True)
            if hid:
                Path(hid).unlink(missing_ok=True)
            return TurnResult(input_id=input_id, text=streamed_text.get("s", ""), finish="interrupted",
                              unit_index=0, native_events=(emit is not None), interrupted=True)
        # llama-omni feeds the stop token (listen / chunk_eos / chunk_tts_eos; chunk_eos at max_new), then the
        # closing slot/unit markers; the next unit's prefix extends this exact sequence (KV prefix reuse).
        stop_tok = stop_box[0] if stop_box else K_CHUNK_EOS
        unit_slice = unit_tokens + tokens + [stop_tok] + [K_AI_SPOKEN_END, K_UNIT_END]
        self.state.prefix_ids = prefix + tokens + [stop_tok] + [K_AI_SPOKEN_END, K_UNIT_END]
        self.state.streams = all_streams
        self.state.units.append({"tokens": unit_slice, "streams": list(unit_streams)})
        listen = (stop_tok == K_LISTEN) or (K_LISTEN in tokens)
        text = "" if listen else decode_text(svc, tokens)
        if emit is not None and not listen and text and streamed_text["s"] != text:
            prev = streamed_text["s"]
            piece = text[len(prev):] if text.startswith(prev) else text
            if piece:
                emit({"type": "response.output.delta", "input_id": input_id, "kind": "text", "text": piece})
        if emit is not None and listen:
            emit({"type": "response.output.delta", "input_id": input_id, "kind": "listen", "text": ""})
        audio_b64 = ""
        if want_audio and emit is None and not listen and text and hid and Path(hid).exists():
            try:
                wav = self.workers.dir / f"speech-{uuid.uuid4().hex[:12]}.wav"
                self.plugin.synthesize_speech(svc, hid, wav)
                audio_b64, _raw, _n = wav_to_f32_b64(wav)
                Path(wav).unlink(missing_ok=True)
            except Exception:
                audio_b64 = ""
        interrupted_tts = False
        if want_audio and emit is not None:
            if cancel is not None and cancel.is_set():
                interrupted_tts = True
            elif listen:
                if self.tts_turn_open:
                    try:
                        self.workers.tts_stream_chunk([], self.hidden_n_embd, True,
                                                      on_pcm=lambda d: self._emit_audio(emit, d, input_id))
                    except Exception:
                        pass
                    self.tts_turn_open = False
            elif hid and Path(hid).exists():
                try:
                    ne, recs = hidden_mod.read_hid1(hid)
                    self.hidden_n_embd = ne
                    types = getattr(svc.tok, "token_types", None) or []
                    pairs = [(t, h) for i, (t, h) in enumerate(recs)
                             if i > 0 and hidden_mod.is_tts_token(types, t, duplex=True)]
                    if pairs:
                        eot = K_TURN_EOS in tokens
                        if not self.tts_turn_open:
                            self.workers.tts_stream_begin(True, self.workers.seed)
                            self.tts_turn_open = True
                        self.workers.tts_stream_chunk(pairs, ne, eot,
                                                      on_pcm=lambda d: (not (cancel is not None and cancel.is_set())) and self._emit_audio(emit, d, input_id))
                        if eot:
                            self.tts_turn_open = False
                except Exception:
                    self.tts_turn_open = False
        # request-scoped embeddings/hidden files are no longer needed after this unit
        if emb:
            Path(emb).unlink(missing_ok=True)
        if hid:
            Path(hid).unlink(missing_ok=True)
        if cancel is not None and cancel.is_set():
            interrupted_tts = True
        return TurnResult(input_id=input_id, text=text, audio_b64=audio_b64,
                          finish=("interrupted" if interrupted_tts else finish),
                          unit_index=0, listen=listen, native_events=(emit is not None), interrupted=interrupted_tts)
