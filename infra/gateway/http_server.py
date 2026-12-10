"""FD-exhaustion-resilient and connection-bounded ThreadingHTTPServer for the RAG gateway.

Extracted from rag-proxy/rag_proxy.py; hardened (2026-12-10) with bounded active-connection
concurrency so sudden connection storms cannot spawn unbounded OS threads.
"""
from __future__ import annotations

import errno
import os
import threading
import time
from http.server import ThreadingHTTPServer
from typing import Callable


_OVERLOAD_503 = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json\r\n"
    b"Retry-After: 2\r\n"
    b"Connection: close\r\n"
    b"Content-Length: 88\r\n\r\n"
    b'{"error":{"type":"server_busy","message":"gateway connection limit reached; retry soon"}}'
)


class RagHTTPServer(ThreadingHTTPServer):
    """accept() 遇到 fd 耗尽时退避重试，并限制最大并发连接线程数以防突发洪峰打爆网关。"""

    daemon_threads = True
    request_queue_size = 256
    _FD_ERRS = frozenset(
        getattr(errno, n) for n in ("EMFILE", "ENFILE", "ENOBUFS", "ENOMEM") if hasattr(errno, n)
    )

    def __init__(self, *args, log_fn: Callable | None = None, max_connections: int = 256, **kwargs):
        super().__init__(*args, **kwargs)
        self._fd_hits = 0
        self._fd_backoff = 0.0
        self._log_fn = log_fn or (lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True))
        self.max_connections = max(0, int(max_connections or 0))
        self._conn_sem = threading.BoundedSemaphore(self.max_connections) if self.max_connections > 0 else None
        self._conn_lock = threading.Lock()
        self._active_conns = 0
        self._rejected_conns = 0

    def stats(self) -> dict:
        with self._conn_lock:
            return {
                "active": self._active_conns,
                "max": self.max_connections,
                "rejected": self._rejected_conns,
                "fd_hits": self._fd_hits,
            }

    @staticmethod
    def _open_fds():
        try:
            return len(os.listdir("/proc/self/fd"))
        except OSError:
            return -1

    def process_request(self, request, client_address):
        sem = self._conn_sem
        if sem is not None and not sem.acquire(blocking=False):
            with self._conn_lock:
                self._rejected_conns += 1
                rej = self._rejected_conns
            if rej in (1, 5, 20) or rej % 100 == 0:
                self._log_fn(f"connection cap reached ({self.max_connections}): fast-503 rejected #{rej}")
            try:
                request.settimeout(1.0)
                request.sendall(_OVERLOAD_503)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        with self._conn_lock:
            self._active_conns += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            with self._conn_lock:
                self._active_conns = max(0, self._active_conns - 1)
            if sem is not None:
                try:
                    sem.release()
                except ValueError:
                    pass
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._conn_lock:
                self._active_conns = max(0, self._active_conns - 1)
            if self._conn_sem is not None:
                try:
                    self._conn_sem.release()
                except ValueError:
                    pass

    def _handle_request_noblock(self):
        try:
            request, client_address = self.get_request()
        except OSError as e:
            if e.errno in self._FD_ERRS:
                self._fd_hits += 1
                self._fd_backoff = min(2.0, max(0.05, self._fd_backoff * 2))
                if self._fd_hits in (1, 2, 10) or self._fd_hits % 300 == 0:
                    self._log_fn(
                        f"accept() 资源耗尽 {errno.errorcode.get(e.errno, e.errno)}: "
                        f"第 {self._fd_hits} 次, fds={self._open_fds()}, 退避 {self._fd_backoff:.2f}s"
                    )
                time.sleep(self._fd_backoff)
            return
        if self._fd_hits:
            self._log_fn(f"accept() 恢复: 此前连续失败 {self._fd_hits} 次, fds={self._open_fds()}")
            self._fd_hits = 0
            self._fd_backoff = 0.0
        if self.verify_request(request, client_address):
            try:
                self.process_request(request, client_address)
            except Exception:
                self.handle_error(request, client_address)
                self.shutdown_request(request)
            except BaseException:
                self.shutdown_request(request)
                raise
        else:
            self.shutdown_request(request)
