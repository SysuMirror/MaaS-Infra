"""Example Local Search Plugin (copy into `platform/search/plugins_local/outbound_proxy.py`).

`platform/search/plugins_local/` is gitignored and excluded from GitHub publishing, so local proxy
routes, private enterprise search providers, or API keys stay strictly on your server.
"""
from __future__ import annotations

import os
import urllib.request

PLUGIN_NAME = "local-outbound-proxy-example"
PLUGIN_VERSION = "1.0"


def register(api) -> None:
    # Example: route only global providers (Wikipedia, StackOverflow, HackerNews, HuggingFace, arXiv, GitHub)
    # through a local HTTP/HTTPS proxy while keeping CN-fast providers (Bing CN, 360, npmmirror) direct!
    proxy_url = os.environ.get("SYSUMIRROR_SEARCH_GLOBAL_PROXY", "").strip()
    if not proxy_url:
        return

    proxied_opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
    )

    def resolve_transport(provider_name: str, url: str, requires_global_net: bool):
        if requires_global_net:
            return proxied_opener
        return None  # Direct connection for CN-fast providers

    api.register_transport(resolve_transport)
