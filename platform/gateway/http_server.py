"""FD-exhaustion-resilient, connection-bounded, thread-pooled HTTPServer for the RAG gateway.

Hardened (2026-12-10) with:
- Bounded active-connection semaphore + fast-503 shedding before worker dispatch
- Pre-warmed ThreadPoolExecutor eliminating per-connection OS thread creation/teardown overhead
- FD exhaustion backoff in accept()
"""
from __future__ import annotations

import concurrent.futures
import errno
import os
import socket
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
    """accept() 遇到 fd 耗尽时退避重试，使用预热线程池 + 最大并发连接硬上限防突发洪峰打爆网关。"""

    daemon_threads = True
    request_queue_size = 2048
    _FD_ERRS = frozenset(
        getattr(errno, n) for n in ("EMFILE", "ENFILE", "ENOBUFS", "ENOMEM") if hasattr(errno, n)
    )

    def __init__(
        self,
        *args,
        log_fn: Callable | None = None,
        max_connections: int = 256,
        pool_workers: int | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._fd_hits = 0
        self._fd_backoff = 0.0
        self._log_fn = log_fn or (lambda *a: print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True))
        self.max_connections = max(0, int(max_connections or 0))
        self._conn_sem = threading.BoundedSemaphore(self.max_connections) if self.max_connections > 0 else None
        self._conn_lock = threading.Lock()
        self._active_conns = 0
        self._rejected_conns = 0
        workers = int(pool_workers) if pool_workers else max(32, self.max_connections or 256)
        self._pool_workers = workers
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="gw-worker",
        )
        # Pre-warm a small core of worker threads so first burst pays zero pthread_create latency
        warm = min(16, workers)
        bar = threading.Barrier(warm)
        def _warm_fn():
            try:
                bar.wait(timeout=1.0)
            except Exception:
                pass
        futs = [self._pool.submit(_warm_fn) for _ in range(warm)]
        for f in futs:
            try:
                f.result(timeout=1.5)
            except Exception:
                pass

    def stats(self) -> dict:
        with self._conn_lock:
            return {
                "active": self._active_conns,
                "max": self.max_connections,
                "rejected": self._rejected_conns,
                "fd_hits": self._fd_hits,
                "pool_workers": self._pool_workers,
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
                request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                request.settimeout(0.05)
                request.sendall(_OVERLOAD_503)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        with self._conn_lock:
            self._active_conns += 1
        try:
            self._pool.submit(self.process_request_thread, request, client_address)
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

    def server_close(self):
        try:
            self._pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        super().server_close()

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
