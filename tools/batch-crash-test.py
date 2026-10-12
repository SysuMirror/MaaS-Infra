#!/usr/bin/env python3
"""崩溃注入测试（验证加固补丁）：
A = 慢速 SSE 请求（读 2 行后暂停——生成器挂起，模拟慢客户端）
B/C = 两个正常并发请求（进入批槽）
→ kill -9 引擎 → B/C 必须快速干净失败；A 恢复后必须干净失败（不得挂死/串流）
→ D 触发自动重启（等待就绪）→ E 正常。"""
import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
URL = "http://127.0.0.1:8080/v1/chat/completions"
H = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}


def normal(i, n=300, timeout=1800):
    body = {"model": "strata", "max_tokens": n, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"编号{i}：介绍一座中国名山，约{n}字。"}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=H)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        return (i, "OK", (d["choices"][0]["message"].get("content") or "")[:40].replace("\n", " "))
    except urllib.error.HTTPError as e:
        return (i, f"HTTP {e.code}", e.read().decode("utf-8", "replace")[:160])
    except Exception as e:
        return (i, type(e).__name__, str(e)[:160])


print("== 阶段0: 预热 ==", flush=True)
print(normal(90, 30), flush=True)

print("== 阶段1: 开慢速 SSE 请求 A，读 2 行后暂停 ==", flush=True)
body = {"model": "strata", "max_tokens": 600, "stream": True, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "编号1：请写一篇600字的文章介绍黄河。"}]}
A = urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(), headers=H), timeout=1800)
a_status = {}


def consume_a():
    try:
        for _ in range(2):
            A.readline()
        a_status["paused"] = True
        time.sleep(20)                      # 挂起生成器：kill 与重启都发生在暂停期间
        while True:
            line = A.readline()
            if not line:
                a_status["end"] = "closed"
                break
            if b'"error"' in line or b"error" in line[:200]:
                a_status["error_line"] = line[:120].decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        a_status["http"] = f"HTTP {e.code}: {e.read()[:120]}"
    except Exception as e:
        a_status["exc"] = f"{type(e).__name__}: {str(e)[:120]}"
    finally:
        try:
            A.close()
        except Exception:
            pass


ta = threading.Thread(target=consume_a, daemon=True)
ta.start()
time.sleep(4)

print("== 阶段2: 开 B、C 两个并发请求（进入批槽）==", flush=True)
res = {}
tbs = []
for i in (2, 3):
    t = threading.Thread(target=lambda i=i: res.__setitem__(i, normal(i, 400)))
    t.start()
    tbs.append(t)
time.sleep(6)

print("== 阶段3: kill -9 引擎 ==", flush=True)
pid = int(subprocess.check_output(["pgrep", "-f", "engine/strata --serve"]).split()[0])
os.kill(pid, signal.SIGKILL)
print(f"已杀 engine pid={pid}", flush=True)

for t in tbs:
    t.join(timeout=240)
print("B:", res.get(2), flush=True)
print("C:", res.get(3), flush=True)

print("== 阶段4: A 恢复读取（须干净失败）==", flush=True)
ta.join(timeout=240)
print("A:", a_status, flush=True)

print("== 阶段5: D 触发引擎自动重启（等待就绪）==", flush=True)
t0 = time.time()
print("D:", normal(4, 120), f"({time.time() - t0:.0f}s)", flush=True)

print("== 阶段6: E 正常请求 ==", flush=True)
print("E:", normal(5, 120), flush=True)
print("== 崩溃注入测试完成 ==", flush=True)
