"""Extensible Local Plugin System for SysuMirror Hybrid Search Engine (`platform/search/plugins.py`).

Local private plugins live in `platform/search/plugins_local/*.py` (gitignored & excluded from public GitHub sync)
or in the directory specified by `SYSUMIRROR_SEARCH_PLUGINS_DIR`.

A plugin module may expose `register(api: PluginAPI)` and/or declarative attributes:
- `PLUGIN_NAME: str` (optional, defaults to filename)
- `PLUGIN_VERSION: str` (optional)
- `register(api)`:
    * `api.register_provider(provider_instance)` — add/override a SearchProvider
    * `api.register_transport(fn)` — custom HTTP opener resolver `(provider_name, url, requires_global_net) -> OpenerDirector | None`
      (ideal for private local outbound proxy acceleration without ever committing proxy URLs to Git!)
    * `api.register_query_rewriter(fn)` — `(plan) -> plan`
    * `api.register_reranker(fn)` — `(plan, results) -> results`
"""
from __future__ import annotations

import importlib.util
import os
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_LOCAL_PLUGINS_DIR = Path(__file__).resolve().parent / "plugins_local"

TransportResolver = Callable[[str, str, bool], urllib.request.OpenerDirector | None]
QueryRewriter = Callable[[Any], Any]
ResultReranker = Callable[[Any, list[dict[str, Any]]], list[dict[str, Any]]]


@dataclass
class PluginRecord:
    name: str
    version: str
    ok: bool
    hooks: list[str] = field(default_factory=list)
    error: str = ""


class PluginRegistry:
    """Holds loaded search plugins and exposes safe hook dispatch & non-sensitive telemetry."""

    def __init__(self) -> None:
        self.records: list[PluginRecord] = []
        self.providers: dict[str, Any] = {}
        self.transport_resolvers: list[TransportResolver] = []
        self.query_rewriters: list[QueryRewriter] = []
        self.rerankers: list[ResultReranker] = []

    def resolve_opener(self, provider_name: str, url: str, requires_global_net: bool) -> urllib.request.OpenerDirector | None:
        for fn in self.transport_resolvers:
            try:
                opener = fn(provider_name, url, requires_global_net)
                if opener is not None:
                    return opener
            except Exception:
                continue
        return None

    def rewrite_plan(self, plan: Any) -> Any:
        cur = plan
        for fn in self.query_rewriters:
            try:
                nxt = fn(cur)
                if nxt is not None:
                    cur = nxt
            except Exception:
                continue
        return cur

    def rerank_results(self, plan: Any, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cur = results
        for fn in self.rerankers:
            try:
                nxt = fn(plan, cur)
                if isinstance(nxt, list):
                    cur = nxt
            except Exception:
                continue
        return cur

    def load_directory(self, directory: Path | str | None = None) -> int:
        target = Path(directory) if directory else Path(os.environ.get("SYSUMIRROR_SEARCH_PLUGINS_DIR", str(DEFAULT_LOCAL_PLUGINS_DIR)))
        if not target.is_dir():
            return 0
        loaded = 0
        for fp in sorted(target.glob("*.py")):
            if fp.name.startswith("_") or fp.name.endswith(".example.py"):
                continue
            self._load_file(fp)
            loaded += 1
        return loaded

    def _load_file(self, fp: Path) -> None:
        mod_name = f"sysumirror_search_plugin_{fp.stem}"
        hooks: list[str] = []

        class _API:
            def register_provider(_self, prov: Any) -> None:
                if getattr(prov, "name", None):
                    self.providers[prov.name] = prov
                    hooks.append(f"provider:{prov.name}")

            def register_transport(_self, fn: TransportResolver) -> None:
                self.transport_resolvers.append(fn)
                hooks.append("transport")

            def register_query_rewriter(_self, fn: QueryRewriter) -> None:
                self.query_rewriters.append(fn)
                hooks.append("query_rewriter")

            def register_reranker(_self, fn: ResultReranker) -> None:
                self.rerankers.append(fn)
                hooks.append("reranker")

        try:
            spec = importlib.util.spec_from_file_location(mod_name, str(fp))
            if spec is None or spec.loader is None:
                raise RuntimeError("Failed to create module spec")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            pname = str(getattr(mod, "PLUGIN_NAME", fp.stem))
            pver = str(getattr(mod, "PLUGIN_VERSION", "1.0"))
            reg_fn = getattr(mod, "register", None)
            if callable(reg_fn):
                reg_fn(_API())
            self.records.append(PluginRecord(name=pname, version=pver, ok=True, hooks=hooks))
        except Exception as e:
            self.records.append(PluginRecord(name=fp.stem, version="-", ok=False, error=str(e)[:140]))

    def stats(self) -> list[dict[str, Any]]:
        """Public-safe plugin metadata (never exposes proxy URLs, tokens, or filesystem paths)."""
        return [
            {
                "name": r.name,
                "version": r.version,
                "ok": r.ok,
                "hooks": r.hooks,
                "error": r.error,
            }
            for r in self.records
        ]
