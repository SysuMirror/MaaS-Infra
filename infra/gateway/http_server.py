"""FD-exhaustion-resilient ThreadingHTTPServer for the RAG gateway.

Extracted from rag-proxy/rag_proxy.py.
"""
from __future__ import annotations

import errno
import os
import time
from http.server import ThreadingHTTPServer
from typing import Callable


class RagHTTPServer(ThreadingHTTPServer):
    """accept() 遇到 fd 耗尽时退避重试，而不是忙等。"""

    daemon_threads = True
    request_queue_size = 128
    _FD_ERRS = frozenset(
        getattr(errno, n) for n in ("EMFILE", "ENFILE", "ENOBUFS", "ENOMEM") if hasattr(errno, n)
    )

    def __init__(self, *args, log_fn: Callable | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._fd_hits = 0
        self._fd_backoff = 0.0
        self._log_fn = log_fn or (lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True))

    @staticmethod
    def _open_fds():
        try:
            return len(os.listdir("/proc/self/fd"))
        except OSError:
            return -1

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
