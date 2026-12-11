"""OAuth authentication routes (/auth/* and /oauth/callback).

Extracted from rag-proxy/rag_proxy.py.
"""
from __future__ import annotations

from http.cookies import SimpleCookie


def _safe_next(val: str | None) -> str:
    if not val or not isinstance(val, str):
        return "/"
    v = val.strip()
    if v.startswith("/") and not v.startswith("//") and "\r" not in v and "\n" not in v:
        return v
    return "/"


def handle_auth_get(handler, path: str, query: dict, oauth, log_fn) -> None:
    if oauth is None:
        handler._send_json(503, {"error": {"message": "登录未配置"}})
        return
    if path == "/auth/config":
        if not oauth.cfg.configured():
            handler._send_json(200, {"configured": False, "missing": oauth.cfg.missing()})
            return
        info, err = oauth.check_app()
        handler._send_json(
            200,
            {
                "configured": True,
                "app_name": info.get("app_name") or "软工集市",
                "app_icon": info.get("app_icon") or "",
                "error": err or None,
            },
        )
        return
    if path == "/auth/me":
        claims = handler._session()
        if claims is None:
            handler._send_json(401, {"error": {"code": "NOT_LOGGED_IN", "message": "未登录"}})
            return
        handler._send_json(
            200,
            {
                "user": {
                    "id": claims.get("sub"),
                    "name": claims.get("name"),
                    "email": claims.get("email"),
                    "avatar": claims.get("avatar"),
                }
            },
        )
        return
    if path == "/auth/login":
        if not oauth.cfg.configured():
            handler._send_html(
                503,
                "登录未配置",
                "服务端还没登记 OAuth 应用（缺 " + "、".join(oauth.cfg.missing()) + "）。"
                "在管理员把应用登记进 oauth2_apps 之前，可以先在「关于 → 设置」里填 API token。",
            )
            return
        nxt = _safe_next(query.get("next"))
        cookies = [f"ssecho_next={nxt}; Path=/; Max-Age=600; HttpOnly; SameSite=Lax"] if nxt != "/" else None
        handler._send_redirect(oauth.authorize_url(oauth.create_state()), cookies=cookies)
        return
    if path in ("/auth/callback", handler.OAUTH_CALLBACK):
        handle_auth_callback(handler, query, oauth, log_fn)
        return
    if path == "/auth/logout":
        handler._send_redirect("/", cookies=[oauth.clear_cookie()])
        return
    handler._send_json(404, {"error": {"message": "not found"}})


def handle_auth_callback(handler, query: dict, oauth, log_fn) -> None:
    """IdP 跳回来：校验 state → code 换 token → 拉用户信息 → 签发会话 Cookie → 回首页。"""
    def fail(code, title, detail):
        log_fn(f"oauth callback failed: {title} {detail}")
        handler._send_html(code, title, detail)

    if query.get("error"):
        return fail(400, "授权被拒绝", str(query.get("error_description") or query["error"]))
    code, state = query.get("code"), query.get("state")
    if not code or not state:
        return fail(400, "回调参数不完整", "没拿到 code 或 state，请重新发起登录。")
    if not oauth.consume_state(state):
        return fail(400, "登录状态无效", "state 校验失败或已过期，请重新登录。")
    token, err = oauth.exchange_code(code)
    if err:
        return fail(401, "换取登录凭证失败", err)
    profile, err = oauth.userinfo(token)
    if err:
        return fail(401, "获取用户信息失败", err)
    claims = oauth.claims_of(profile)
    jwt = oauth.session.issue(claims)
    log_fn(f"oauth login ok: {claims.get('name')} (id={claims.get('sub')})")
    dest = "/"
    raw_ck = handler.headers.get("Cookie") or ""
    if raw_ck:
        c = SimpleCookie()
        try:
            c.load(raw_ck)
            if "ssecho_next" in c:
                dest = _safe_next(c["ssecho_next"].value)
        except Exception:
            pass
    cookies = [oauth.cookie(jwt)]
    if dest != "/":
        cookies.append("ssecho_next=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax")
    handler._send_redirect(dest, cookies=cookies)
