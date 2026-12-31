"""MiniCPM-o 5.5 model plugin: prompt layout + modality workers + TTS capability."""
from __future__ import annotations

import os
import time
import uuid

from maas.llm.plugins.minicpmo import hidden as hidden_mod
from maas.llm.plugins.minicpmo import prompt as prompt_mod
from maas.llm.plugins.minicpmo.workers import MiniCPMWorkers
from maas.llm.plugins.registry import ModelPlugin, register_model


class MiniCPMModelPlugin(ModelPlugin):
    name = "minicpmo"
    requires_single_request = False

    def matches_config(self, cfg: dict, tokenizer=None) -> bool:
        tag = str(cfg.get("model_plugin") or cfg.get("plugin") or cfg.get("arch") or "").strip().lower()
        if tag in ("minicpmo", "minicpmo-o55", "minicpmo5", "minicpm-o", "minicpm-o55"):
            return True
        return "minicpm" in str(cfg.get("model_name") or "").lower()

    def default_protocols(self) -> list[str]:
        return ["omni_http", "realtime"]

    def on_attach(self, svc) -> None:
        # <|tts_eos|>, <|turn_eos|>, <|chunk_eos|>, <|chunk_tts_eos|> end a spoken/chunked turn too
        if hasattr(svc, "stop_ids"):
            svc.stop_ids.update({248101, 248114, 248116, 248143})

    def ensure_workers(self, svc) -> MiniCPMWorkers:
        w = getattr(svc, "_minicpmo_workers", None)
        if w is None:
            cfg = dict(getattr(svc, "plugin_config", None) or {})
            nested = (cfg.get("plugins") or {}).get("minicpmo") if isinstance(cfg.get("plugins"), dict) else None
            merged = dict(cfg)
            if isinstance(nested, dict):
                merged.update(nested)
            env = dict(getattr(svc, "plugin_env", None) or os.environ)
            # optional worker placement: run modality workers on a different card (or CPU) than the engine
            wg = merged.get("worker_gpu", merged.get("gpu_workers"))
            if wg is not None:
                if str(wg).lower() in ("cpu", "none", "false", ""):
                    merged["gpu"] = False
                else:
                    if isinstance(wg, (list, tuple)):
                        wg = ",".join(str(x) for x in wg)
                    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                    env["CUDA_VISIBLE_DEVICES"] = str(wg)
            log = str(cfg["log"]) + ".omni-plugin.log" if cfg.get("log") else None
            w = MiniCPMWorkers(merged, env=env, log=log)
            svc._minicpmo_workers = w
            if w.idle_unload_s > 0:
                import threading

                def _watch(workers=w):
                    while True:
                        time.sleep(15)
                        try:
                            workers.maybe_idle_unload()
                        except Exception:
                            pass

                threading.Thread(target=_watch, name="minicpmo-worker-idle", daemon=True).start()
        return w

    def prepare(self, svc, messages, tools, kwargs, max_new):
        return prompt_mod.build_prompt(svc, self, messages, tools, kwargs or {}, max_new)

    def duplex_open(self, svc, system_text: str, session_id: str = ""):
        from maas.llm.plugins.minicpmo.duplex import MiniCPMDuplexSession
        return MiniCPMDuplexSession(svc, self, system_text, session_id=session_id)

    def duplex_step(self, svc, state, inp: dict, want_audio: bool, emit=None, cancel=None):
        return state.step(svc, inp, want_audio, emit=emit, cancel=cancel)

    def fc_open(self, svc, payload: dict, session_id: str = ""):
        from maas.llm.plugins.minicpmo.fc import MiniCPMFCState
        return MiniCPMFCState(svc, self, payload, session_id=session_id)

    def fc_step(self, svc, state, inp: dict, emit=None):
        return state.step(svc, inp, emit=emit)

    def synthesize_speech(self, svc, raw_hidden_path, out_wav, seed: int = 42, **kw):
        w = self.ensure_workers(svc)
        pairs = hidden_mod.text_hidden_pairs(svc, raw_hidden_path)
        if not pairs:
            raise ValueError("no ordinary text tokens with hidden states for TTS")
        n_embd, _ = hidden_mod.read_hid1(raw_hidden_path)
        cond = w.dir / f"tts-{uuid.uuid4().hex[:12]}.hid"
        hidden_mod.write_hid1(cond, n_embd, pairs)
        res = w.synthesize(cond, out_wav, seed=seed)
        res["text_tokens"] = [t for t, _ in pairs]
        return res

    def close(self, svc):
        w = getattr(svc, "_minicpmo_workers", None)
        if w is not None:
            w.close()
            svc._minicpmo_workers = None


register_model("minicpmo", MiniCPMModelPlugin)
