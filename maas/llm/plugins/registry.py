"""Plugin registry for MaaS model and protocol extensions.

The trunk only knows these two interfaces.  A model plugin owns everything specific to a model
(prompt layout, modality encoders, speech synthesis, capability list); a protocol plugin owns a
wire protocol (HTTP/SSE, WebSocket full-duplex, ...) and runs over the trunk ``Service``.
"""
from __future__ import annotations

import importlib
from typing import Any, Callable


class ModelPlugin:
    name: str = ""
    requires_single_request: bool = False   # hidden-state/TTS lanes need the single-request serve path

    def matches_config(self, cfg: dict, tokenizer=None) -> bool:
        return False

    def default_protocols(self) -> list[str]:
        return []

    def on_attach(self, svc) -> None:
        """Called once after the model plugin is attached to a Service (e.g. add model-specific stop ids)."""
        return None

    def prepare(self, svc, messages, tools, kwargs, max_new):
        """-> (ids, thinking: bool, max_new: int). Sets svc.embeddings.path when media is present."""
        raise NotImplementedError

    # optional capabilities used by protocol plugins
    def synthesize_speech(self, svc, text_ids, hidden_path, out_wav, seed=42, **kw):
        raise NotImplementedError

    def filter_text_tokens(self, svc, token_ids):
        return list(token_ids)


class ProtocolPlugin:
    name: str = ""

    def handles_http(self, svc, method: str, path: str) -> bool:
        return False

    def handle_http(self, handler, svc, method: str, path: str, body_obj=None) -> bool:
        """Return True when the request was handled (response written)."""
        return False

    def handles_ws(self, svc, path: str) -> bool:
        return False

    def handle_ws(self, handler, svc, path: str) -> None:
        pass


_MODEL_FACTORIES: dict[str, Callable[[], ModelPlugin]] = {}
_PROTOCOL_FACTORIES: dict[str, Callable[[], ProtocolPlugin]] = {}
_BUILTINS_LOADED = False


def register_model(name: str, factory: Callable[[], ModelPlugin]) -> None:
    _MODEL_FACTORIES[name] = factory


def register_protocol(name: str, factory: Callable[[], ProtocolPlugin]) -> None:
    _PROTOCOL_FACTORIES[name] = factory


def load_builtin_plugins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    # Importing the modules registers their factories.
    importlib.import_module("maas.llm.plugins.minicpmo.model")
    importlib.import_module("maas.llm.plugins.protocols.omni_http")
    importlib.import_module("maas.llm.plugins.protocols.realtime")
    _BUILTINS_LOADED = True


def create_model_plugin(cfg: dict, tokenizer=None) -> ModelPlugin | None:
    load_builtin_plugins()
    requested = str(cfg.get("model_plugin") or cfg.get("plugin") or "").strip()
    if requested:
        factory = _MODEL_FACTORIES.get(requested)
        if factory is None:
            raise ValueError(f"unknown model plugin {requested!r}")
        plugin = factory()
        if not plugin.matches_config(cfg, tokenizer):
            return None
        return plugin
    for factory in _MODEL_FACTORIES.values():
        plugin = factory()
        if plugin.matches_config(cfg, tokenizer):
            return plugin
    return None


def create_protocol_plugins(names: list[str] | None) -> list[ProtocolPlugin]:
    load_builtin_plugins()
    out: list[ProtocolPlugin] = []
    for name in names or []:
        factory = _PROTOCOL_FACTORIES.get(name)
        if factory is None:
            raise ValueError(f"unknown protocol plugin {name!r}")
        out.append(factory())
    return out


def create_plugin_by_name(name: str, kind: str = "protocol"):
    load_builtin_plugins()
    factories = _PROTOCOL_FACTORIES if kind == "protocol" else _MODEL_FACTORIES
    factory = factories.get(name)
    if factory is None:
        raise ValueError(f"unknown {kind} plugin {name!r}")
    return factory()
