"""Per-user cloud chat synchronization store (MinIO primary with local disk fallback).

Extracted from rag-proxy/rag_proxy.py.
"""
from __future__ import annotations

import json
import os
import re
from io import BytesIO
from typing import Callable


CHAT_STORE_DIR = os.environ.get("CHAT_STORE_DIR") or os.path.join(
    os.path.expanduser("~"), "logs", "chats"
)
CHAT_MAX_BYTES = 4 * 1024 * 1024


def chat_key(uid: str) -> str:
    return "chats/%s.json" % re.sub(r"[^A-Za-z0-9_.-]", "_", str(uid))


class ChatStore:
    """Loads/saves per-user chat history to MinIO when configured, else atomic local JSON files."""

    def __init__(
        self,
        minio_client_fn: Callable[[], tuple],
        store_dir: str | None = None,
        max_bytes: int = CHAT_MAX_BYTES,
        log_fn: Callable = lambda *a: None,
    ):
        self._minio_client_fn = minio_client_fn
        self.store_dir = store_dir or CHAT_STORE_DIR
        self.max_bytes = max_bytes
        self._log = log_fn

    def minio_client(self):
        """有 MinIO 凭证就返回客户端，否则 (None, None)。"""
        cli, bucket = self._minio_client_fn()
        if cli is None:
            return None, None
        try:
            if not cli.bucket_exists(bucket):
                cli.make_bucket(bucket)
        except Exception as e:
            self._log("minio 桶不可用，对话同步退回本机盘:", repr(e))
            return None, None
        return cli, bucket

    def _local_path(self, uid: str) -> str:
        return os.path.join(self.store_dir, "%s.json" % chat_key(uid).replace("chats/", ""))

    def load(self, uid: str) -> dict:
        """读这个账号的对话；没有就返回 {"chats": [], "activeId": None}。"""
        cli, bucket = self.minio_client()
        if cli is not None:
            try:
                r = cli.get_object(bucket, chat_key(uid))
                try:
                    return json.loads(r.read().decode("utf-8"))
                finally:
                    r.close()
                    r.release_conn()
            except Exception:
                return {"chats": [], "activeId": None, "store": "minio"}
        path = self._local_path(uid)
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"chats": [], "activeId": None, "store": "local"}

    def save(self, uid: str, data) -> str:
        """写回；返回实际用的存储（minio / local）。"""
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        if len(raw) > self.max_bytes:
            raise ValueError("对话数据过大（上限 %d MB）" % (self.max_bytes // 1024 // 1024))
        cli, bucket = self.minio_client()
        if cli is not None:
            cli.put_object(
                bucket,
                chat_key(uid),
                BytesIO(raw),
                len(raw),
                content_type="application/json",
            )
            return "minio"
        os.makedirs(self.store_dir, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(uid))
        tmp = os.path.join(self.store_dir, "%s.json.tmp" % safe)
        path = self._local_path(uid)
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, path)
        return "local"
