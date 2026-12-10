"""Admin token & HMAC-signed HttpOnly session cookie auth for /infra console."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from http.cookies import SimpleCookie
from pathlib import Path

DEFAULT_TOKEN_FILE = Path("/home/cloud/deploy/infra-admin-token.txt")
COOKIE_NAME = "infra_admin_sid"
SESSION_TTL_S = 12 * 3600
MAX_FAILS_PER_MIN = 8


class ConsoleAuth:
    def __init__(self, token_file: Path | str = DEFAULT_TOKEN_FILE, env_token: str | None = None):
        self.token_file = Path(token_file)
        self._env_token = env_token if env_token is not None else os.environ.get("INFRA_ADMIN_TOKEN", "").strip()
        self._token = self._load_or_create_token()
        self._signing_key = hashlib.sha256(("sse-infra-console:" + self._token).encode("utf-8")).digest()
        self._fail_lock = threading.Lock()
        self._fails: dict[str, list[float]] = {}

    def _load_or_create_token(self) -> str:
        if self._env_token:
            return self._env_token
        if self.token_file.exists():
            tok = self.token_file.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        self.token_file.parent.mkdir(parents=True, exist_ok=True)
        tok = "sse_infra_" + secrets.token_urlsafe(24)
        self.token_file.write_text(tok + "\n", encoding="utf-8")
        try:
            os.chmod(self.token_file, 0o600)
        except OSError:
            pass
        return tok

    def verify_token(self, candidate: str | None) -> bool:
        if not candidate or not isinstance(candidate, str):
            return False
        return hmac.compare_digest(candidate.strip(), self._token)

    def issue_cookie_value(self, now: float | None = None) -> str:
        ts = int(now if now is not None else time.time())
        nonce = secrets.token_hex(8)
        payload = f"{ts}.{nonce}"
        sig = hmac.new(self._signing_key, payload.encode("ascii"), hashlib.sha256).hexdigest()[:32]
        return f"{payload}.{sig}"

    def verify_cookie_value(self, value: str | None, now: float | None = None) -> bool:
        if not value or not isinstance(value, str):
            return False
        parts = value.split(".")
        if len(parts) != 3:
            return False
        ts_s, nonce, sig = parts
        try:
            ts = int(ts_s)
        except ValueError:
            return False
        cur = now if now is not None else time.time()
        if ts > cur + 60 or (cur - ts) > SESSION_TTL_S:
            return False
        expected = hmac.new(self._signing_key, f"{ts_s}.{nonce}".encode("ascii"), hashlib.sha256).hexdigest()[:32]
        return hmac.compare_digest(sig, expected)

    def check_request(self, headers) -> tuple[bool, str]:
        """Return (is_authenticated, actor_label)."""
        auth = headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            if self.verify_token(auth[7:]):
                return True, "bearer-token"
        x_tok = headers.get("X-Infra-Token") or ""
        if x_tok and self.verify_token(x_tok):
            return True, "header-token"
        raw_cookie = headers.get("Cookie") or ""
        if raw_cookie:
            c = SimpleCookie()
            try:
                c.load(raw_cookie)
                m = c.get(COOKIE_NAME)
                if m and self.verify_cookie_value(m.value):
                    return True, "admin-session"
            except Exception:
                pass
        return False, ""

    def check_rate_limit(self, client_ip: str) -> bool:
        now = time.time()
        with self._fail_lock:
            arr = [t for t in self._fails.get(client_ip, []) if now - t < 60.0]
            self._fails[client_ip] = arr
            return len(arr) < MAX_FAILS_PER_MIN

    def record_fail(self, client_ip: str) -> None:
        now = time.time()
        with self._fail_lock:
            arr = [t for t in self._fails.get(client_ip, []) if now - t < 60.0]
            arr.append(now)
            self._fails[client_ip] = arr

    def clear_fails(self, client_ip: str) -> None:
        with self._fail_lock:
            self._fails.pop(client_ip, None)

    def make_set_cookie_header(self, secure: bool = False) -> str:
        val = self.issue_cookie_value()
        parts = [f"{COOKIE_NAME}={val}", "Path=/", f"Max-Age={SESSION_TTL_S}", "HttpOnly", "SameSite=Lax"]
        if secure:
            parts.append("Secure")
        return "; ".join(parts)

    def make_clear_cookie_header(self) -> str:
        return f"{COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"
