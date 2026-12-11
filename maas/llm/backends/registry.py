"""MaaS-LLM 多引擎后端注册表（统一 Strata / vLLM / SGLang / 外部 OpenAI-compat 后端）。

设计目标：
  - Day-1 新模型快速接入：标准模型可直接声明 `kind="vllm"|"sglang"|"openai_compat"` 注册进路由，
    无需改动网关核心代码；支持 `upstream_model` 做对外别名到上游模型名的透明映射；
  - Day-N 深度加速接入：超大 MoE / 1M 长上下文模型声明 `kind="strata"`，通过不可变 releases/ 发布；
  - 100% 兼容既有 rag-proxy/config.json（model_routes / upstreams / lane_labels / backend_kinds），
    同时支持声明式 `backends: [...]` 扩展列表。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


STRATA_KIND = "strata"
VALID_KINDS = ("strata", "vllm", "sglang", "openai_compat")


@dataclass(frozen=True)
class BackendSpec:
    name: str
    kind: str                          # "strata" | "vllm" | "sglang" | "openai_compat"
    base_url: str
    models: tuple[str, ...] = ()
    capabilities: dict[str, Any] = field(default_factory=dict)
    health_path: str = "/health"
    status_path: str | None = "/v1/status"
    upstream_model: str | None = None  # 若配置，向非 Strata 上游转发时重写 req["model"]
    api_key: str | None = None         # 可选后端独立 API key（不落日志）

    @property
    def supports_strata_status(self) -> bool:
        return self.kind == STRATA_KIND and bool(self.status_path)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "base_url": self.base_url,
            "models": list(self.models),
            "health_path": self.health_path,
            "supports_strata_status": self.supports_strata_status,
            "upstream_model": self.upstream_model,
            "capabilities": dict(self.capabilities),
        }


class BackendRegistry:
    def __init__(self) -> None:
        self._backends: dict[str, BackendSpec] = {}
        self._model_map: dict[str, str] = {}
        self._url_map: dict[str, str] = {}

    def register(self, spec: BackendSpec) -> None:
        u = spec.base_url.rstrip("/")
        norm = BackendSpec(
            name=spec.name,
            kind=spec.kind,
            base_url=u,
            models=tuple(spec.models),
            capabilities=dict(spec.capabilities),
            health_path=spec.health_path,
            status_path=spec.status_path,
            upstream_model=spec.upstream_model,
            api_key=spec.api_key,
        )
        self._backends[norm.name] = norm
        self._url_map.setdefault(u, norm.name)
        for m in norm.models:
            self._model_map[str(m).strip()] = norm.name

    def resolve_model(self, model: str, default: str | None = None) -> BackendSpec | None:
        key = (model or "").strip()
        bname = self._model_map.get(key) or default
        return self._backends.get(bname) if bname else None

    def by_url(self, base_url: str) -> BackendSpec | None:
        u = (base_url or "").rstrip("/")
        bname = self._url_map.get(u)
        return self._backends.get(bname) if bname else None

    def kind_for_url(self, base_url: str) -> str:
        spec = self.by_url(base_url)
        return spec.kind if spec else STRATA_KIND

    def is_strata(self, base_url: str) -> bool:
        spec = self.by_url(base_url)
        return True if spec is None else spec.kind == STRATA_KIND

    def all_backends(self) -> list[BackendSpec]:
        return list(self._backends.values())

    def all_model_routes(self) -> dict[str, str]:
        return {m: self._backends[bname].base_url for m, bname in self._model_map.items()}

    def list_models(self, now: int) -> list[dict[str, Any]]:
        """生成 OpenAI 兼容 /v1/models 列表（保持原有字段完全向后兼容）。"""
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for m, bname in self._model_map.items():
            if m in seen:
                continue
            seen.add(m)
            spec = self._backends[bname]
            out.append({
                "id": m,
                "object": "model",
                "created": now,
                "owned_by": spec.kind,
                "backend": spec.name,
                "lane": "fast" if spec.base_url.endswith(":8091") else "normal",
            })
        return out

    def summary(self) -> list[dict[str, Any]]:
        return [b.to_public_dict() for b in self._backends.values()]

    @classmethod
    def from_gateway_config(cls, cfg: dict[str, Any]) -> "BackendRegistry":
        """从现产 rag-proxy/config.json 无缝构造注册表（100% 向后兼容 + 支持声明式 backends）。"""
        reg = cls()
        routes = cfg.get("model_routes") or {}
        by_url: dict[str, list[str]] = {}
        for m, url in routes.items():
            u = str(url).rstrip("/")
            by_url.setdefault(u, []).append(str(m))
        for u in cfg.get("upstreams") or []:
            by_url.setdefault(str(u).rstrip("/"), [])
        if not by_url and cfg.get("upstream"):
            by_url[str(cfg["upstream"]).rstrip("/")] = []

        labels = cfg.get("lane_labels") or {}
        kinds = cfg.get("backend_kinds") or {}
        for idx, (u, models) in enumerate(by_url.items()):
            name = str(labels.get(u) or f"llm-backend-{idx}")
            kind = str(kinds.get(u, STRATA_KIND))
            reg.register(BackendSpec(
                name=name,
                kind=kind,
                base_url=u,
                models=tuple(models),
                health_path="/health",
                status_path="/v1/status" if kind == STRATA_KIND else None,
            ))

        # 声明式扩展 backends（用于无侵入挂载 vLLM / SGLang / OpenAI-compat 新模型后端）
        for idx, b in enumerate(cfg.get("backends") or []):
            if not isinstance(b, dict) or not b.get("base_url"):
                continue
            kind = str(b.get("kind") or "openai_compat")
            name = str(b.get("name") or f"ext-backend-{idx}")
            models = tuple(str(x).strip() for x in (b.get("models") or []) if str(x).strip())
            reg.register(BackendSpec(
                name=name,
                kind=kind,
                base_url=str(b["base_url"]).rstrip("/"),
                models=models,
                capabilities=dict(b.get("capabilities") or {}),
                health_path=str(b.get("health_path") or "/health"),
                status_path=b.get("status_path") if kind == STRATA_KIND else None,
                upstream_model=b.get("upstream_model") or None,
                api_key=b.get("api_key") or None,
            ))
        return reg
