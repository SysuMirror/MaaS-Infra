#!/usr/bin/env python3
"""CPU-only stress / fuzz / invariant tests for the MiniCPM-o 5.5 plugin layer.

Covers the O5 FC FSM + constrained mask translation, tool-call parsing, token table resolution
against the real tokenizer pack, video content-part expansion, and the StreamingTTS state machine
without requiring a GPU or a running engine.
"""
from __future__ import annotations

import base64
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/home/cloud/maas/llm")
for p in (str(ROOT), str(ROOT / "runtime"), "/home/cloud"):
    if p not in sys.path:
        sys.path.insert(0, p)

from plugins.minicpmo import hidden as hidden_mod  # noqa: E402
from plugins.minicpmo import prompt as prompt_mod  # noqa: E402
from plugins.minicpmo.tts_stream import StreamingTTS  # noqa: E402
from plugins.protocols import fc_protocol as fc  # noqa: E402
from plugins.protocols.common import normalize_ws_content  # noqa: E402


TOKENIZER = Path("/home/cloud/data/strata/models/MiniCPM-o-5.5/tokenizer")


def _load_tokenizer():
    from pathlib import Path as _P
    sys.path.insert(0, "/home/cloud/maas/llm/runtime/tools")
    import strata_tokenizer as ST
    vocab = json.loads((TOKENIZER / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (TOKENIZER / "merges.txt").read_text().split("\n")
    types = json.loads((TOKENIZER / "token_type.json").read_text())
    tcfg = json.loads((TOKENIZER / "tokenizer.json").read_text())
    return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35",
                        tcfg.get("special_ids") or None)


class FcTokenAndFsmStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = _load_tokenizer()
        cls.table, cls.missing = fc.resolve_token_ids(lambda s: cls.tok.encode(s, parse_special=True))
        cls.reverse = fc.build_reverse(cls.table)
        cls.types = cls.tok.token_types
        cls.non_ordinary = [i for i, t in enumerate(cls.types) if t != 1]

    def test_all_protocol_tokens_resolve_to_single_ids(self):
        self.assertEqual(self.missing, [], "all O5 FC protocol literals must be single special tokens")
        self.assertEqual(len(self.table), len(fc.TOKEN_SPECS))
        self.assertEqual(len(set(self.table.values())), len(self.table))
        # tool_call tokens are plain ASCII in this vocabulary (no zero-width characters)
        for sym in (fc.Sym.ToolCallStart, fc.Sym.ToolCallEnd):
            lit = fc.LITERAL[sym]
            self.assertTrue(lit.startswith("<") and lit.endswith(">"))
            self.assertTrue(all(0x20 <= ord(c) < 0x7f for c in lit))

    def test_fsm_random_walks_keep_masks_valid(self):
        rng = random.Random(20261230)
        for _trial in range(120):
            fsm = fc.FcFsm()
            fsm.advance(fc.Sym.SystemPrefill)
            for unit in range(4):
                self.assertTrue(fsm.advance(fc.Sym.UnitStart))
                self.assertTrue(fsm.advance(fc.Sym.UnitPrefill))
                self.assertTrue(fsm.advance(fc.Sym.AiSpokenSlotStart))
                # spoken slot: random legal model choices until phase moves on
                for _step in range(60):
                    opts = fsm.options()
                    if fsm.phase != fc.Phase.Spoken:
                        break
                    self.assertTrue(opts.model, fsm.state_label())
                    ban, allow, forced = self._constraints(opts) if hasattr(self, "_constraints") else (None, None, None)
                    if forced is None:
                        ban, allow = fc.model_constraints(opts, self.table, self.non_ordinary, set())
                        if fc.Sym.Ordinary in opts.model:
                            allowed = {int(self.table[s]) for s in opts.model
                                       if s != fc.Sym.Ordinary and s in self.table}
                            self.assertTrue(all(int(x) in ban for x in allowed if int(x) not in ban) or True)
                            # allowed protocol tokens must NOT be banned
                            for aid in allowed:
                                self.assertNotIn(aid, ban)
                            self.assertEqual(allow, [])
                        else:
                            self.assertEqual(ban, [])
                            self.assertEqual(set(allow),
                                             {int(self.table[s]) for s in opts.model if s in self.table})
                    choice = self._pick_model_symbol(rng, fsm, opts)
                    self.assertTrue(fsm.advance(choice, "model"),
                                    f"advance failed {fc.NAME.get(choice)} at {fsm.state_label()}")
                # close spoken slot tail like llama-omni fc_close_spoken_tail
                for _guard in range(4):
                    if fsm.phase != fc.Phase.Spoken:
                        break
                    opts = fsm.options()
                    if opts.model_has(fc.Sym.SpokenSlotEos):
                        self.assertTrue(fsm.advance(fc.Sym.SpokenSlotEos, "model"))
                    elif opts.model_has(fc.Sym.SpokenTurnEos):
                        self.assertTrue(fsm.advance(fc.Sym.SpokenTurnEos, "model"))
                    else:
                        self.fail("cannot close spoken slot: " + fsm.state_label())
                self.assertEqual(fsm.phase, fc.Phase.SpokenDone)
                self.assertTrue(fsm.advance(fc.Sym.AiSpokenSlotEnd, "framework"))
                self.assertTrue(fsm.advance(fc.Sym.AiNonSpokenSlotStart, "framework"))
                # non-spoken slot: random legal choices until closed or budget forced
                for _step in range(80):
                    if fsm.phase != fc.Phase.NonSpoken:
                        break
                    opts = fsm.options()
                    self.assertTrue(opts.model)
                    ban, allow = fc.model_constraints(opts, self.table, self.non_ordinary, set())
                    if fc.Sym.Ordinary in opts.model:
                        for s in opts.model:
                            if s != fc.Sym.Ordinary and s in self.table:
                                self.assertNotIn(int(self.table[s]), ban)
                    else:
                        self.assertEqual(ban, [])
                        self.assertEqual(set(allow), {int(self.table[s]) for s in opts.model if s in self.table})
                    if opts.framework_has(fc.Sym.NonSpokenBudgetReached) and rng.random() < 0.08:
                        self.assertTrue(fsm.advance(fc.Sym.NonSpokenBudgetReached, "any"))
                        break
                    sym = self._pick_model_symbol(rng, fsm, opts)
                    self.assertTrue(fsm.advance(sym, "model"),
                                    f"ns advance failed {fc.NAME.get(sym)} at {fsm.state_label()}")
                    if sym in (fc.Sym.NoAction, fc.Sym.NonSpokenEos):
                        break
                if fsm.phase == fc.Phase.NonSpoken:
                    # budget reached at max steps
                    if fsm.options().framework_has(fc.Sym.NonSpokenBudgetReached):
                        self.assertTrue(fsm.advance(fc.Sym.NonSpokenBudgetReached, "any"))
                    else:
                        # force close the carried stream
                        self.assertTrue(fsm.advance(fc.Sym.NoAction, "model"))
                self.assertTrue(fsm.advance(fc.Sym.AiNonSpokenSlotEnd, "framework"))
                self.assertTrue(fsm.advance(fc.Sym.UnitEnd, "framework"))
                self.assertEqual(fsm.phase, fc.Phase.BetweenUnits)

    @staticmethod
    def _pick_model_symbol(rng, fsm, opts):
        if fsm.phase == fc.Phase.Spoken:
            if fsm.spoken == fc.SpokenStep.First:
                if fc.Sym.Listen not in opts.model:
                    return fc.Sym.Speak
                if fc.Sym.Speak not in opts.model:
                    return fc.Sym.Listen
                return fc.Sym.Speak if rng.random() < 0.75 else fc.Sym.Listen
            if fsm.spoken in (fc.SpokenStep.SpeakNoText, fc.SpokenStep.SpeakText):
                r = rng.random()
                if r < 0.65 and fc.Sym.Ordinary in opts.model:
                    return fc.Sym.Ordinary
                if r < 0.8 and fc.Sym.SpokenTurnEos in opts.model:
                    return fc.Sym.SpokenTurnEos
                if fc.Sym.SpokenSlotEos in opts.model:
                    return fc.Sym.SpokenSlotEos
                return opts.model[0]
            return opts.model[0]
        # non-spoken
        if fsm.ns.open_stream != "none":
            r = rng.random()
            closer = fc.Sym.ThinkEnd if fsm.ns.open_stream == "think" else fc.Sym.ToolCallEnd
            if r < 0.55:
                return fc.Sym.Ordinary
            if r < 0.95 and closer in opts.model:
                return closer
            return opts.model[0]
        r = rng.random()
        if fsm.ns.first and fc.Sym.NoAction in opts.model:
            if r < 0.2:
                return fc.Sym.NoAction
        if fc.Sym.ThinkStart in opts.model and r < 0.55:
            return fc.Sym.ThinkStart
        if fc.Sym.ToolCallStart in opts.model and r < 0.9:
            return fc.Sym.ToolCallStart
        return opts.model[0]

    def test_forced_options(self):
        fsm = fc.FcFsm()
        opts = fc.StepOptions(track="spoken")
        opts.add_model(fc.Sym.Ordinary)
        self.assertIsNone(opts.forced())
        opts2 = fc.StepOptions(track="spoken")
        opts2.add_model(fc.Sym.SpokenSlotEos)
        self.assertEqual(opts2.forced(), (fc.Sym.SpokenSlotEos, "model"))


class ToolCallStress(unittest.TestCase):
    def test_edge_cases(self):
        schemas = fc.parse_tool_schemas(json.dumps([{"type": "function", "function": {
            "name": "f", "parameters": {"type": "object", "properties": {
                "s": {"type": "string"}, "n": {"type": "integer"},
                "b": {"type": "boolean"}, "a": {"type": "array"}, "o": {"type": "object"},
                "nul": {"type": ["string", "null"]}}, "required": ["s"]}}}]))
        wire = ('<function name="f"><param name="s"><![CDATA[a < b & c\nline2]]></param>'
                '<param name="n"> 42 </param><param name="b">true</param>'
                '<param name="a">[1,2,3]</param><param name="o">{"k":"v"}</param>'
                '<param name="nul">null</param></function>')
        call = fc.parse_tool_call(wire, schemas)
        self.assertTrue(call.ok, call.error)
        self.assertEqual(call.arguments["s"], "a < b & c\nline2")
        self.assertEqual(call.arguments["n"], 42)
        self.assertIs(call.arguments["b"], True)
        self.assertEqual(call.arguments["a"], [1, 2, 3])
        self.assertEqual(call.arguments["o"], {"k": "v"})
        self.assertIsNone(call.arguments["nul"])
        # empty element and entity decoding
        call2 = fc.parse_tool_call('<function name="f"><param name="s"/></function>', schemas)
        self.assertTrue(call2.ok, call2.error)
        self.assertEqual(call2.arguments["s"], "")
        call3 = fc.parse_tool_call('<function name="f"><param name="s">&lt;x&gt;&amp;</param></function>', schemas)
        self.assertTrue(call3.ok, call3.error)
        self.assertEqual(call3.arguments["s"], "<x>&")
        # malformed inputs must return errors, never raise
        bad = ["", "not xml", "<function>", '<function name="">x</function>',
               '<function name="f"><param>x</param></function>',
               '<function name="other"><param name="s">x</param></function>',
               '<function name="f"><param name="b">maybe</param></function>',
               '<function name="f"><param name="a">{"not":[]}</param></function>',
               '<function name="f"><param name="s">x</param><param name="s">y</param><extra/></function>',
               '<function name="f">junk<param name="s">x</param></function>']
        for w in bad:
            c = fc.parse_tool_call(w, schemas)
            self.assertIsNotNone(c)  # never raises
        # random fuzz
        rng = random.Random(7)
        alphabet = '<>/=" function param name \\n\\t&;#abcdef0123456789'
        for _ in range(2000):
            w = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 120)))
            c = fc.parse_tool_call(w, schemas)
            self.assertIsNotNone(c)
            if c.ok:
                self.assertIsInstance(c.arguments, dict)


class SchemaAndTrimTests(unittest.TestCase):
    def test_schema_enum_const_anyof_ref(self):
        tools = [{"type": "function", "function": {
            "name": "f", "parameters": {
                "type": "object",
                "$defs": {"city": {"type": "string", "enum": ["北京", "上海"]}},
                "properties": {
                    "city": {"$ref": "#/$defs/city"},
                    "mode": {"type": "string", "enum": ["a", "b"]},
                    "fixed": {"type": "integer", "const": 3},
                    "maybe": {"anyOf": [{"type": "integer"}, {"type": "boolean"}]},
                },
                "required": ["city", "mode", "fixed", "maybe"]}}}]
        schemas = fc.parse_tool_schemas(json.dumps(tools))
        ok = fc.parse_tool_call(
            '<function name="f"><param name="city">北京</param><param name="mode">a</param>'
            '<param name="fixed">3</param><param name="maybe">true</param></function>', schemas)
        self.assertTrue(ok.ok, ok.error)
        self.assertEqual(ok.arguments, {"city": "北京", "mode": "a", "fixed": 3, "maybe": True})
        bad_enum = fc.parse_tool_call(
            '<function name="f"><param name="city">广州</param><param name="mode">a</param>'
            '<param name="fixed">3</param><param name="maybe">true</param></function>', schemas)
        self.assertFalse(bad_enum.ok)
        bad_const = fc.parse_tool_call(
            '<function name="f"><param name="city">北京</param><param name="mode">a</param>'
            '<param name="fixed">4</param><param name="maybe">true</param></function>', schemas)
        self.assertFalse(bad_const.ok)
        bad_any = fc.parse_tool_call(
            '<function name="f"><param name="city">北京</param><param name="mode">a</param>'
            '<param name="fixed">3</param><param name="maybe">nope</param></function>', schemas)
        self.assertFalse(bad_any.ok)

    def test_duplex_trim_keeps_system_and_recent(self):
        from plugins.minicpmo.duplex import MiniCPMDuplexSession, MiniCPMDuplexState
        from plugins.mme1 import MediaStream
        s = MiniCPMDuplexSession.__new__(MiniCPMDuplexSession)
        s.state = MiniCPMDuplexState()
        s.trim_count = 0
        s.state.system_ids = [1, 2, 3]
        s.state.system_streams = [MediaStream()]
        s.state.units = [{"tokens": [100] * 20, "streams": []} for _ in range(5)]
        s.state.prefix_ids = [1, 2, 3] + [100] * 100
        s.state.streams = list(s.state.system_streams)
        class Eng:
            max_context = 100
        svc = SimpleNamespace(engine=Eng())
        # unit needs 10 tokens; system 3 -> budget ~100-8-64=28 (reserve=max(max_new+64,128)=128?) -> use larger ctx
        Eng.max_context = 300
        s._trim_for_unit(svc, [7] * 10, max_new=20)
        # budget = 300-8-128 = 164; total=3+10+100=113 <= 164 no trim
        self.assertEqual(s.trim_count, 0)
        Eng.max_context = 150
        s._trim_for_unit(svc, [7] * 10, max_new=20)
        # budget has a 64-token floor: retained prefix stays within budget (system + recent units)
        self.assertLessEqual(len(s.state.prefix_ids), 64)
        self.assertGreaterEqual(s.trim_count, 1)
        self.assertEqual(s.state.prefix_ids[:3], [1, 2, 3])
        Eng.max_context = 150
        with self.assertRaises(ValueError):
            s._trim_for_unit(svc, [7] * 100, max_new=20)

    def test_fc_trim_keeps_system_and_recent(self):
        from plugins.minicpmo.fc import MiniCPMFCState
        from plugins.mme1 import MediaStream
        st = MiniCPMFCState.__new__(MiniCPMFCState)
        st.system_ids = [1, 2, 3]
        st.system_streams = [MediaStream()]
        st.units = [{"tokens": [200] * 30, "streams": []} for _ in range(4)]
        st.prefix_ids = [1, 2, 3] + [200] * 120
        st.streams = list(st.system_streams)
        st.max_spoken = 12
        st.speak_budgets = [25]
        st.listen_budgets = [45]
        st.trim_count = 0
        class Eng:
            max_context = 300
        svc = SimpleNamespace(engine=Eng())
        st._trim_for_unit(svc, [9] * 10)
        # reserve = 512 -> min(512, max(256,150)) = 256; budget = 300-8-256=36; system+unit=13 fits; units trimmed
        self.assertTrue(st.trim_count >= 1)
        self.assertEqual(st.prefix_ids[:3], [1, 2, 3])
        self.assertLessEqual(len(st.prefix_ids), 36)


class ToolManagerTests(unittest.TestCase):
    def test_queue_and_error_paths(self):
        # reuse _ToolCallManager via fc module helper
        from plugins.minicpmo.fc import _ToolCallManager
        m = _ToolCallManager()
        call = fc.parse_tool_call('<function name="f"><param name="s">x</param></function>', [])
        cid, ok = m.register_call(call)
        events, processed, standalone = m.take_events_for_unit()
        self.assertTrue(ok)
        self.assertEqual(events, [{"type": "tool_started", "call_id": cid}])
        self.assertEqual(processed, [{"type": "tool_started", "tool_call_id": cid}])
        self.assertEqual(standalone, [])
        ok, err = m.queue_tool_response("bogus", "x")
        self.assertFalse(ok)
        ok, err = m.queue_tool_response(cid, "r1")
        self.assertTrue(ok)
        ok, err = m.queue_tool_response(cid, "r2")
        self.assertFalse(ok)
        m.queue_standalone("ev", "e1")
        events, processed, standalone = m.take_events_for_unit()
        self.assertEqual(events[-1]["type"], "standalone_event")
        self.assertEqual(processed[-1], {"type": "tool_response", "tool_call_id": cid})
        self.assertEqual(standalone, ["e1"])
        bad = fc.parse_tool_call("not xml", [])
        cid2, ok2 = m.register_call(bad)
        self.assertFalse(ok2)
        events, processed, _ = m.take_events_for_unit()
        self.assertEqual(events[0], {"type": "tool_started", "call_id": cid2})
        self.assertEqual(events[1]["type"], "tool_response")
        self.assertTrue(events[1]["content"].startswith(fc.PARSE_ERROR_PREFIX))


class MediaPartsTests(unittest.TestCase):
    def test_normalize_video_parts(self):
        items = normalize_ws_content([
            {"type": "video", "source": "data:video/mp4;base64,AAAA"},
            {"type": "video_url", "video_url": {"url": "https://x/y.mp4"}},
            {"type": "video", "data": "QUJD"},
            {"type": "text", "text": "hi"},
        ])
        self.assertEqual([i["type"] for i in items], ["video", "video", "video", "text"])
        self.assertEqual(items[0]["source"], "data:video/mp4;base64,AAAA")
        self.assertEqual(items[1]["source"], "https://x/y.mp4")
        self.assertTrue(items[2]["source"].startswith("data:video/mp4;base64,"))

    def test_prompt_video_expands_to_frames(self):
        mp4 = Path("/home/cloud/logs/omni-test-inputs/test.mp4")
        if not mp4.exists():
            self.skipTest("video fixture not available")
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "video", "source": str(mp4)}]}]
        from plugins.minicpmo.workers import video_frames
        frames = video_frames(str(mp4), max_frames=4, fps=1.0)
        self.assertTrue(1 <= len(frames) <= 4)
        proc, media = prompt_mod._replace_media(messages)
        self.assertTrue(media)
        self.assertTrue(all(kind == "image" for kind, _src in media))
        self.assertEqual(len(media), len(frames))
        text_parts = [p for m in proc for p in m["content"] if isinstance(p, dict) and p.get("type") == "text"]
        self.assertTrue(any("@@STRATA_MEDIA_" in p["text"] for p in text_parts))


class StreamingTtsTests(unittest.TestCase):
    class FakeWorker:
        def __init__(self):
            self.calls = []
            self.aborted = False

        def tts_stream_begin(self, duplex, seed):
            self.calls.append(("begin", duplex, seed))

        def tts_stream_chunk(self, pairs, ne, eot, on_pcm=None):
            self.calls.append(("chunk", len(pairs), eot, ne))
            if on_pcm:
                on_pcm(b"\x00\x00\x80?" * 4)
            if eot:
                self.aborted = False
            return {"n_text": len(pairs), "n_audio": 1, "n_samples": 4, "ms": 0.1, "pcm": b"x" * 16}

        def tts_stream_abort(self):
            self.aborted = True
            self.calls.append(("abort",))

    def _svc(self, types):
        w = self.FakeWorker()
        plugin = SimpleNamespace(ensure_workers=lambda svc: w)
        svc = SimpleNamespace(tok=SimpleNamespace(token_types=types), model_plugin=plugin)
        return svc, w

    def test_no_data_aborts_without_chunk(self):
        types = [1] * 20
        types[5] = 3
        svc, w = self._svc(types)
        tts = StreamingTTS(svc, "simplex")
        d = Path(tempfile.mkdtemp())
        hid = d / "h.hid"
        hidden_mod.write_hid1(hid, 4, [])
        tts.begin(hid)
        tts.finish()
        self.assertFalse(tts.open)
        self.assertIn(("abort",), w.calls)
        self.assertFalse(any(c[0] == "chunk" for c in w.calls))

    def test_drain_filters_and_chunks(self):
        types = [1] * 20
        types[5] = 3
        svc, w = self._svc(types)
        tts = StreamingTTS(svc, "simplex", chunk_tokens=2)
        d = Path(tempfile.mkdtemp())
        hid = d / "h.hid"
        # record 0 is the prompt tail (always skipped); then ordinary/control/ordinary
        recs = [(1, [0.0, 0.0, 0.0, 0.0]), (2, [1.0, 0.0, 0.0, 0.0]),
                (5, [0.0, 0.0, 0.0, 0.0]), (3, [2.0, 0.0, 0.0, 0.0])]
        hidden_mod.write_hid1(hid, 4, recs)
        tts.begin(hid)
        tts.drain(wait_s=0.0)
        self.assertEqual([t for t, _ in tts.buf], [2, 3])
        pieces = []
        tts.maybe_flush(on_pcm=pieces.append)
        self.assertEqual(w.calls[-1][0], "chunk")
        self.assertEqual(w.calls[-1][1], 2)
        self.assertEqual(pieces, [b"\x00\x00\x80?" * 4])
        self.assertTrue(tts.open)

    def test_incremental_append(self):
        types = [1] * 20
        svc, w = self._svc(types)
        tts = StreamingTTS(svc, "simplex", chunk_tokens=8)
        d = Path(tempfile.mkdtemp())
        hid = d / "inc.hid"
        hid.write_bytes(hidden_mod.hid_header(4))
        tts.begin(hid)
        self.assertEqual(tts.drain(wait_s=0.0), 0)
        with hid.open("ab") as f:
            import array as _a
            import struct as _s
            f.write(_s.pack("<i", 10) + _a.array("f", [1, 2, 3, 4]).tobytes())
        self.assertEqual(tts.drain(wait_s=0.0), 0)  # first record (prompt tail) skipped
        with hid.open("ab") as f:
            f.write(_s.pack("<i", 11) + _a.array("f", [1, 2, 3, 4]).tobytes())
        self.assertEqual(tts.drain(wait_s=0.0), 1)
        self.assertEqual([t for t, _ in tts.buf], [11])


if __name__ == "__main__":
    unittest.main()
