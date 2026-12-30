"""CPU-only unit tests for the MaaS plugin layer (MME1, HID1, MiniCPM prompt planning, registry)."""
from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/home/cloud")
sys.path.insert(0, "/home/cloud/maas/llm/runtime/tools")
sys.path.insert(0, "/home/cloud/maas/llm/runtime")

from maas.llm.plugins import registry
from maas.llm.plugins.minicpmo import hidden as hidden_mod
from maas.llm.plugins.minicpmo import prompt as prompt_mod
from maas.llm.plugins.mme1 import (FLAG_HAS_SLICES, FLAG_SLICE, FLAG_THUMBNAIL, MME1_MAGIC,
                                    MediaRecord, MediaStream, concatenate, read_mme1)
from maas.llm.plugins.protocols.duplex import ConversationSession, TurnResult


class MME1Tests(unittest.TestCase):
    def test_roundtrip_and_concatenate_groups(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            def img(group, n):
                return MediaStream([MediaRecord(1, n, 4, group, 2, 2, 2, 2, 0, 0, FLAG_THUMBNAIL,
                                                struct.pack("<%df" % (n * 4), *([1.0] * (n * 4))))])
            a = img(0, 4)
            b = img(0, 3)
            c = img(5, 2)
            out = concatenate([a, b], d / "x.mme")
            recs = read_mme1(out).records
            self.assertEqual([r.group for r in recs], [0, 1])
            self.assertEqual(recs[1].group, 1)
            out2 = concatenate([a, c], d / "y.mme")
            self.assertEqual(len(read_mme1(out2).records), 2)
            self.assertEqual(read_mme1(out2).records[1].group, 1)
            raw = (d / "x.mme").read_bytes()
            self.assertEqual(struct.unpack_from("<i", raw, 0)[0], MME1_MAGIC)


class HiddenStreamTests(unittest.TestCase):
    def test_hid1_filter(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "h.hid"
            recs = [(10, [1.0, 2.0]), (109266, [3.0, 4.0]), (248101, [5.0, 6.0]), (3709, [7.0, 8.0])]
            hidden_mod.write_hid1(p, 2, recs)
            ne, got = hidden_mod.read_hid1(p)
            self.assertEqual(ne, 2)
            self.assertEqual([t for t, _ in got], [10, 109266, 248101, 3709])
            svc = SimpleNamespace(tok=SimpleNamespace(token_types=[1] * 248200))
            svc.tok.token_types[248101] = 3
            pairs = hidden_mod.text_hidden_pairs(svc, p)
            # first record (prompt last) is skipped; control tokens dropped
            self.assertEqual([t for t, _ in pairs], [109266, 3709])


class PromptTests(unittest.TestCase):
    def test_markers_and_mme1(self):
        try:
            import strata_tokenizer as ST
            from serve.frontend import ChatTemplate
        except Exception as e:
            self.skipTest(f"tokenizer deps unavailable: {e}")
        gguf = "/shared/weights/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf"
        pack = "/home/cloud/data/strata/models/MiniCPM-o-5.5/tokenizer"
        if not (os.path.exists(gguf) and os.path.exists(pack + "/chat_template.jinja")):
            self.skipTest("MiniCPM tokenizer pack not present")
        tok = ST.Tokenizer.from_gguf(gguf)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            img = MediaStream([
                MediaRecord(1, 4, 8, 0, 2, 2, 2, 4, 0, 0, FLAG_THUMBNAIL | FLAG_HAS_SLICES, b"\0" * (4 * 8 * 4)),
                MediaRecord(1, 3, 8, 0, 1, 3, 2, 4, 0, 0, FLAG_SLICE, b"\0" * (3 * 8 * 4)),
                MediaRecord(1, 3, 8, 0, 1, 3, 2, 4, 1, 0, FLAG_SLICE, b"\0" * (3 * 8 * 4)),
            ])
            aud = MediaStream([MediaRecord(2, 5, 8, 0, 0, 0, 0, 0, 0, 0, 0, b"\0" * (5 * 8 * 4))])

            class FakeWorkers:
                dir = d
                def encode_image(self, src, max_slices=None):
                    from maas.llm.plugins.minicpmo.workers import EncodedMedia
                    return EncodedMedia(d / "img.mme", img)
                def encode_audio(self, src):
                    from maas.llm.plugins.minicpmo.workers import EncodedMedia
                    return EncodedMedia(d / "aud.mme", aud)

            class FakePlugin:
                def ensure_workers(self, svc):
                    return FakeWorkers()

            svc = SimpleNamespace(
                tok=tok, template=ChatTemplate(pack + "/chat_template.jinja"),
                engine=SimpleNamespace(max_context=4096), fit_max_tokens=True,
                embeddings=SimpleNamespace(path=None),
                sanitize_prompt_inputs=lambda m, t: (m, t),
            )
            messages = [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image", "source": "x.png"},
                {"type": "audio", "source": "a.wav"},
            ]}]
            ids, thinking, max_new = prompt_mod.build_prompt(svc, FakePlugin(), messages, None, {}, 64)
            self.assertFalse(thinking)
            self.assertEqual(max_new, 64)
            self.assertIn(prompt_mod.K_IMAGE_START, ids)
            self.assertIn(prompt_mod.K_SLICE_START, ids)
            self.assertIn(prompt_mod.K_AUDIO_START, ids)
            self.assertEqual(sum(1 for t in ids if t == prompt_mod.K_UNK), 4 + 3 + 3 + 5)
            self.assertIsNotNone(svc.embeddings.path)
            recs = read_mme1(svc.embeddings.path).records
            self.assertEqual(len(recs), 4)
            self.assertEqual([r.kind for r in recs], [1, 1, 1, 2])


class RegistryAndProtocolTests(unittest.TestCase):
    def test_builtin_plugins(self):
        registry.load_builtin_plugins()
        mp = registry.create_model_plugin({"model_plugin": "minicpmo"})
        self.assertIsNotNone(mp)
        self.assertEqual(mp.default_protocols(), ["omni_http", "realtime"])
        protos = registry.create_protocol_plugins(["omni_http", "realtime"])
        self.assertEqual([p.name for p in protos], ["omni_http", "realtime"])

    def test_conversation_events(self):
        s = ConversationSession("sid", "full_duplex", False, False, True, "sys")
        r = TurnResult("u1", "hello", "", "stop", 0)
        evs = s.unit_events(r)
        self.assertEqual(evs[-1]["type"], "response.unit.committed")
        self.assertIn("response.unit.started", [e["type"] for e in evs])
        s2 = ConversationSession("sid2", "turn_based", False, False, False, "sys")
        evs2 = s2.turn_events(TurnResult("u2", "hi", "QQ==", "stop", 0))
        self.assertEqual(evs2[-1]["type"], "response.done")
        self.assertEqual(evs2[-1]["audio"], "QQ==")


class FcProtocolTests(unittest.TestCase):
    def test_fsm_and_constraints(self):
        from maas.llm.plugins.protocols import fc_protocol as fc
        fsm = fc.FcFsm()
        self.assertTrue(fsm.advance(fc.Sym.SystemPrefill))
        self.assertTrue(fsm.advance(fc.Sym.UnitStart))
        self.assertTrue(fsm.advance(fc.Sym.UnitPrefill))
        self.assertTrue(fsm.advance(fc.Sym.AiSpokenSlotStart))
        opts = fsm.options()
        self.assertEqual(set(opts.model), {fc.Sym.Listen, fc.Sym.Speak})
        self.assertTrue(fsm.advance(fc.Sym.Speak))
        opts = fsm.options()
        self.assertIn(fc.Sym.Ordinary, opts.model)
        self.assertIn(fc.Sym.SpokenTurnEos, opts.model)
        self.assertTrue(fsm.advance(fc.Sym.Ordinary))
        self.assertTrue(fsm.advance(fc.Sym.SpokenTurnEos))
        self.assertEqual(fsm.options().model, [fc.Sym.SpokenSlotEos])
        self.assertTrue(fsm.advance(fc.Sym.SpokenSlotEos))
        self.assertFalse(fsm.advance(fc.Sym.Ordinary))  # phase SpokenDone only allows framework
        self.assertTrue(fsm.advance(fc.Sym.AiSpokenSlotEnd))
        self.assertTrue(fsm.advance(fc.Sym.AiNonSpokenSlotStart))
        self.assertTrue(fsm.advance(fc.Sym.NoAction))
        self.assertTrue(fsm.advance(fc.Sym.AiNonSpokenSlotEnd))
        self.assertTrue(fsm.advance(fc.Sym.UnitEnd))
        # constraints: ordinary keeps text, bans other protocol tokens
        table = {sym: 1000 + int(sym) for sym in fc.Sym if int(sym) >= 0}
        opts = fc.StepOptions(track="spoken")
        opts.add_model(fc.Sym.Ordinary)
        opts.add_model(fc.Sym.SpokenTurnEos)
        ban, allow = fc.model_constraints(opts, table, [2000, 2001], set())
        self.assertEqual(allow, [])
        self.assertIn(2000, ban)
        self.assertNotIn(int(table[fc.Sym.SpokenTurnEos]), ban)
        opts2 = fc.StepOptions(track="spoken")
        opts2.add_model(fc.Sym.Listen)
        opts2.add_model(fc.Sym.Speak)
        ban2, allow2 = fc.model_constraints(opts2, table, [2000], set())
        self.assertEqual(ban2, [])
        self.assertEqual(set(allow2), {int(table[fc.Sym.Listen]), int(table[fc.Sym.Speak])})

    def test_tool_call_parse(self):
        from maas.llm.plugins.protocols.fc_protocol import parse_tool_call, parse_tool_schemas
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "w",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                              "days": {"type": "integer"}},
                           "required": ["city"]}}}]
        schemas = parse_tool_schemas(__import__("json").dumps(tools))
        wire = '<function name="get_weather"><param name="city">北京</param><param name="days">3</param></function>'
        call = parse_tool_call(wire, schemas)
        self.assertTrue(call.ok, call.error)
        self.assertEqual(call.name, "get_weather")
        self.assertEqual(call.arguments, {"city": "北京", "days": 3})
        bad = parse_tool_call('<function name="get_weather"><param name="days">x</param></function>', schemas)
        self.assertFalse(bad.ok)
        missing = parse_tool_call('<function name="get_weather"></function>', schemas)
        self.assertFalse(missing.ok)

    def test_workers_idle_unload(self):
        from maas.llm.plugins.minicpmo import workers as wmod
        class FakeW:
            def __init__(self): self.closed = False
            def close(self): self.closed = True
        w = wmod.MiniCPMWorkers({"idle_unload_s": 0.01}, env={})
        fw = FakeW()
        w._vision = fw
        w.last_used = 0
        self.assertTrue(w.maybe_idle_unload())
        self.assertTrue(fw.closed)
        self.assertIsNone(w._vision)


if __name__ == "__main__":
    unittest.main()
