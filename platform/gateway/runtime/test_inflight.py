#!/usr/bin/env python3
"""在途请求上限（2026-11-30 事故 P0-2）的离线测试。

不联网、不碰真代理：直接调用 Handler 的两个小方法，断言
  T1 有空位时放行、占位可释放；
  T2 占满时立即返回 503（带 Retry-After），不阻塞；
  T3 0/未初始化（INFLIGHT=None）时保持旧行为：全部放行。
用法：/home/cloud/maas/llm/runtime/.venv/bin/python test_inflight.py
"""
import sys
import threading

import rag_proxy


class Fake:
    """Handler 的最小替身：只提供这两个方法用到的属性。"""

    def __init__(self):
        self._inflight_held = False
        self.sent = []

    def _send_json(self, code, obj, headers=None):
        self.sent.append((code, obj, headers or {}))


def main() -> int:
    n = 0

    # T1: 有 1 个名额 -> 第一次放行，第二次 503
    rag_proxy.INFLIGHT = threading.BoundedSemaphore(1)
    h = Fake()
    assert rag_proxy.Handler._enter_inflight(h) is True, "first request must pass"
    h2 = Fake()
    assert rag_proxy.Handler._enter_inflight(h2) is False, "second request must be rejected"
    assert h2.sent and h2.sent[0][0] == 503, f"expected 503, got {h2.sent}"
    assert h2.sent[0][2].get("Retry-After") == "5", h2.sent
    n += 1
    print("PASS  名额用完立即 503（带 Retry-After）")

    # T2: 释放后可再次放行
    rag_proxy.Handler._leave_inflight(h)
    h3 = Fake()
    assert rag_proxy.Handler._enter_inflight(h3) is True, "slot must be reusable after release"
    rag_proxy.Handler._leave_inflight(h3)
    n += 1
    print("PASS  释放后名额可复用")

    # T3: 重复释放不炸
    rag_proxy.Handler._leave_inflight(h3)
    n += 1
    print("PASS  重复释放安全")

    # T4: 0 = 关闭（INFLIGHT=None）时全部放行
    rag_proxy.INFLIGHT = None
    h4 = Fake()
    for _ in range(1000):
        assert rag_proxy.Handler._enter_inflight(h4) is True
        rag_proxy.Handler._leave_inflight(h4)
    assert not h4.sent, "disabled gate must not send anything"
    n += 1
    print("PASS  max_inflight=0 时全部放行（回滚旋钮）")

    # T5: per_client_429 fairness limiter + body 400/413 guards
    rag_proxy.INFLIGHT = threading.BoundedSemaphore(4)
    rag_proxy.MAX_INFLIGHT_PER_CLIENT = 1
    rag_proxy._CLIENT_INFLIGHT.clear()
    c1a = Fake(); c1a.headers = {"x-api-key": "client-A"}
    c1b = Fake(); c1b.headers = {"x-api-key": "client-A"}
    c2  = Fake(); c2.headers  = {"x-api-key": "client-B"}
    assert rag_proxy.Handler._enter_inflight(c1a) is True
    assert rag_proxy.Handler._enter_inflight(c1b) is False and c1b.sent[0][0] == 429
    assert rag_proxy.Handler._enter_inflight(c2) is True, "other client must NOT be starved by client-A"
    rag_proxy.Handler._leave_inflight(c1a)
    rag_proxy.Handler._leave_inflight(c2)
    rag_proxy.MAX_INFLIGHT_PER_CLIENT = 0
    n += 1
    print("PASS  单客户端 429 公平限流（不饿死其他用户）")

    # T6: _read_body 400 (bad Content-Length) & 413 (oversized)
    import io
    b1 = Fake(); b1.headers = {"Content-Length": "notanumber"}; b1.rfile = io.BytesIO(b"")
    try:
        rag_proxy.Handler._read_body(b1)
        assert False, "expected _BadContentLength"
    except rag_proxy._BadContentLength:
        pass
    b2 = Fake(); b2.headers = {"Content-Length": str(40 * 1024 * 1024)}; b2.rfile = io.BytesIO(b"")
    try:
        rag_proxy.Handler._read_body(b2, max_bytes=32 * 1024 * 1024)
        assert False, "expected _BodyTooLarge"
    except rag_proxy._BodyTooLarge:
        pass
    n += 1
    print("PASS  Content-Length 校验与 413 超大包拦截")

    print(f"\nALL PASS ({n} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())