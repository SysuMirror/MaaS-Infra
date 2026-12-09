"""MaaS-LLM 多引擎后端注册表（统一 Strata / vLLM / SGLang / 外部集群后端）。

设计目标：
  - Day-1 新模型快速接入：标准模型可直接声明 `kind="openai_compat"`（如 vLLM/SGLang/远端网关）注册进路由；
  - Day-N 深度加速接入：超大 MoE / 1M 长上下文模型声明 `kind="strata"`，通过不可变 releases/ 发布；
  - 对外模型名与别名（model_routes）和底层引擎解耦，切换后端对客户端完全透明。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BackendSpec:
    name: str
    kind: str                 # "strata" | "vllm" | "sglang" | "openai_compat"
    base_url: str
    models: tuple[str, ...] = ()
    capabilities: dict[str, Any] = field(default_factory=dict)
    health_path: str = "/health"
    status_path: str | None = "/v1/status"

    @property
    def supports_strata_status(self) -> bool:
        return self.kind == "strata" and bool(self.status_path)


class BackendRegistry:
    def __init__(self) -> None:
        self._backends: dict[str, BackendSpec] = {}
        self._model_map: dict[str, str] = {}

    def register(self, spec: BackendSpec) -> None:
        self._backends[spec.name] = spec
        for m in spec.models:
            self._model_map[m] = spec.name

    def resolve_model(self, model: str, default: str | None = None) -> BackendSpec | None:
        bname = self._model_map.get(model) or default
        return self._backends.get(bname) if bname else None

    def all_backends(self) -> list[BackendSpec]:
        return list(self._backends.values())

    @classmethod
    def from_gateway_config(cls, cfg: dict[str, Any]) -> "BackendRegistry":
        """从现产 rag-proxy/config.json 无缝构造注册表（100% 向后兼容）。"""
        reg = cls()
        routes = cfg.get("model_routes") or {}
        by_url: dict[str, list[str]] = {}
        for m, url in routes.items():
            u = str(url).rstrip("/")
            by_url.setdefault(u, []).append(m)
        for u in cfg.get("upstreams") or []:
            by_url.setdefault(str(u).rstrip("/"), [])
        labels = cfg.get("lane_labels") or {}
        for idx, (u, models) in enumerate(by_url.items()):
            name = labels.get(u) or f"llm-backend-{idx}"
            # Optional explicit backend kinds in config["backend_kinds"]
            kind = (cfg.get("backend_kinds") or {}).get(u, "strata")
            reg.register(BackendSpec(
                name=name,
                kind=kind,
                base_url=u,
                models=tuple(sorted(models)),
                status_path="/v1/status" if kind == "strata" else None,
            ))
        return reg
