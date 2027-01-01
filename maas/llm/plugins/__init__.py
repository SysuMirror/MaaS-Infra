"""MaaS plugin layer.

Two kinds of plugins live beside the trunk server:

* model plugins (``maas.llm.plugins.minicpmo``) add model-specific prompt layouts, modality
  encoders/decoders and capabilities without touching the core request loop;
* protocol plugins (``maas.llm.plugins.protocols``) add wire protocols (e.g. omni HTTP/SSE and
  the realtime full-duplex WebSocket) over the same trunk inference path.

The trunk (``maas.llm.runtime.serve.server`` / ``StrataEngine``) stays model- and
protocol-agnostic: it asks the registry for a matching model plugin and passes protocol
requests to the loaded protocol plugins.
"""
from . import registry  # noqa: F401
