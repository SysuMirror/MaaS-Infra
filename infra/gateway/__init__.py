"""Modular HTTP gateway route handlers and resilient HTTP server."""
from infra.gateway.agent_routes import (
    handle_agent_run_post,
    handle_agent_stop_post,
    handle_agent_stream_get,
)
from infra.gateway.auth_routes import handle_auth_callback, handle_auth_get
from infra.gateway.http_server import RagHTTPServer
from infra.gateway.hub_routes import handle_hub_route, handle_infer_get, handle_tool_get
from infra.gateway.tts_routes import handle_passthrough, handle_tts_route

__all__ = [
    "RagHTTPServer",
    "handle_agent_run_post",
    "handle_agent_stop_post",
    "handle_agent_stream_get",
    "handle_auth_callback",
    "handle_auth_get",
    "handle_hub_route",
    "handle_infer_get",
    "handle_passthrough",
    "handle_tool_get",
    "handle_tts_route",
]
