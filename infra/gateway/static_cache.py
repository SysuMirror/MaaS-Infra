"""In-memory static asset server for the gateway (/, /web/*, /fonts/*).

Eliminates per-request HTTP proxy hops from rag-proxy (:8080) to strata-a (:8093)
for static Web UI assets while preserving exact Content-Type / Cache-Control / 404
parity with maas/llm/runtime/serve/server.py.
"""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_WEB_ROOT = Path("/home/cloud/maas/llm/runtime/serve/web")

_WEB_TYPES: dict[str, str] = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}

_NOT_FOUND_BODY = b'{"error":{"message":"not found"}}'


@dataclass
class _Entry:
    body: bytes
    content_type: str
    cache_control: Optional[str]
    etag: str
    mtime_ns: int
    size: int
    checked_at: float


class StaticAssetCache:
    """Thread-safe bounded in-memory static file cache with throttled mtime checks."""

    def __init__(
        self,
        web_root: Path | str | None = None,
        max_bytes: int = 32 * 1024 * 1024,
        stat_interval_s: float = 2.0,
    ):
        root_str = os.environ.get("STRATA_WEB_ROOT") if web_root is None else str(web_root)
        self.web_root = Path(root_str) if root_str else DEFAULT_WEB_ROOT
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self.stat_interval_s = max(0.0, float(stat_interval_s))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, _Entry] = OrderedDict()
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0
        self._not_modified = 0
        self._enabled = self.web_root.is_dir() and (self.web_root / "index.html").is_file()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @staticmethod
    def handles(path: str) -> bool:
        p = path.split("?", 1)[0]
        if p in ("/", "/index.html"):
            return True
        if p.startswith("/web/") or p.startswith("/fonts/"):
            return True
        return False

    def _resolve(self, path: str) -> tuple[Optional[Path], str, Optional[str]]:
        """Map URL path -> (disk_path, content_type, cache_control). Returns (None, '', None) on invalid/404."""
        p = path.split("?", 1)[0].rstrip("/")
        if p in ("", "/index.html"):
            return self.web_root / "index.html", "text/html; charset=utf-8", None
        if p.startswith("/fonts/"):
            name = p[len("/fonts/"):]
            if not name or "/" in name or "\\" in name or ".." in name or not name.endswith(".woff2"):
                return None, "", None
            return self.web_root / "fonts" / name, "font/woff2", "max-age=86400"
        if p.startswith("/web/"):
            name = p[len("/web/"):]
            ext = os.path.splitext(name)[1]
            if not name or "/" in name or "\\" in name or ".." in name or ext not in _WEB_TYPES:
                return None, "", None
            return self.web_root / name, _WEB_TYPES[ext], "no-cache"
        return None, "", None

    def _evict_if_needed_locked(self) -> None:
        while self._total_bytes > self.max_bytes and len(self._cache) > 1:
            _, evicted = self._cache.popitem(last=False)
            self._total_bytes -= len(evicted.body)

    def _load_or_get(self, key: str, fpath: Path, ctype: str, cache_ctrl: Optional[str]) -> Optional[_Entry]:
        now = time.monotonic()
        with self._lock:
            ent = self._cache.get(key)
            if ent is not None and (now - ent.checked_at) < self.stat_interval_s:
                self._cache.move_to_end(key)
                self._hits += 1
                return ent
        # Outside lock: stat (and read if changed or absent)
        try:
            st = fpath.stat()
        except OSError:
            with self._lock:
                old = self._cache.pop(key, None)
                if old is not None:
                    self._total_bytes -= len(old.body)
            return None
        if not os.path.isfile(fpath):
            return None
        with self._lock:
            ent = self._cache.get(key)
            if ent is not None and ent.mtime_ns == st.st_mtime_ns and ent.size == st.st_size:
                ent.checked_at = now
                self._cache.move_to_end(key)
                self._hits += 1
                return ent
        try:
            body = fpath.read_bytes()
        except OSError:
            return None
        etag = f'"{st.st_size:x}-{st.st_mtime_ns:x}"'
        new_ent = _Entry(
            body=body,
            content_type=ctype,
            cache_control=cache_ctrl,
            etag=etag,
            mtime_ns=st.st_mtime_ns,
            size=st.st_size,
            checked_at=now,
        )
        with self._lock:
            old = self._cache.pop(key, None)
            if old is not None:
                self._total_bytes -= len(old.body)
            self._cache[key] = new_ent
            self._total_bytes += len(body)
            self._misses += 1
            self._evict_if_needed_locked()
        return new_ent

    def get(self, path: str, if_none_match: Optional[str] = None) -> tuple[int, dict[str, str], bytes]:
        """Return (status_code, headers_dict, body_bytes)."""
        fpath, ctype, cache_ctrl = self._resolve(path)
        if fpath is None:
            return 404, {"Content-Type": "application/json; charset=utf-8"}, _NOT_FOUND_BODY
        key = path.split("?", 1)[0].rstrip("/") or "/"
        ent = self._load_or_get(key, fpath, ctype, cache_ctrl)
        if ent is None:
            return 404, {"Content-Type": "application/json; charset=utf-8"}, _NOT_FOUND_BODY
        headers: dict[str, str] = {
            "Content-Type": ent.content_type,
            "ETag": ent.etag,
        }
        if ent.cache_control:
            headers["Cache-Control"] = ent.cache_control
        if if_none_match and if_none_match.strip() == ent.etag:
            with self._lock:
                self._not_modified += 1
            return 304, headers, b""
        return 200, headers, ent.body

    def prewarm(self) -> int:
        """Preload hot UI entry assets (index.html, css, svg, main app js)."""
        if not self._enabled:
            return 0
        loaded = 0
        candidates = ["/"]
        try:
            for p in self.web_root.iterdir():
                if not p.is_file():
                    continue
                if p.suffix in (".css", ".svg") or (p.suffix == ".js" and p.name.startswith("app-")):
                    candidates.append(f"/web/{p.name}")
            fonts_dir = self.web_root / "fonts"
            if fonts_dir.is_dir():
                for p in fonts_dir.iterdir():
                    if p.is_file() and p.suffix == ".woff2":
                        candidates.append(f"/fonts/{p.name}")
        except OSError:
            pass
        for url in candidates:
            code, _, _ = self.get(url)
            if code == 200:
                loaded += 1
        return loaded

    def stats(self) -> dict:
        with self._lock:
            return {
                "enabled": self._enabled,
                "entries": len(self._cache),
                "bytes": self._total_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "not_modified": self._not_modified,
            }
