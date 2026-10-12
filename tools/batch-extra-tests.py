#!/usr/bin/env python3
"""--batch 附加测试：
1) 超槽测试：5 路并发（4 槽）——第 5 个应在槽位释放后被接纳，且每个回答必须对得上自己的题目（防串流）。
2) 断连测试：流式中途断开 → 下一个请求必须干净（不夹带前一个请求的内容）。"""
import concurrent.futures
import json
import re
import threading
import time
import urllib.request

KEY = open("/home/cloud/logs/strata-api-key.txt").read().strip()
URL = "http://127.0.0.1:8080/v1/chat/completions"
CITIES = ["杭州", "西安", "成都", "青岛", "厦门", "长沙"]


def post(body, stream=False, timeout=900):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    return urllib.request.urlopen(req, timeout=timeout)


def ask_city(i, n=220):
    body = {"model": "strata", "max_tokens": n, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"请介绍城市「{CITIES[i]}」，并在回答的第一句就写出城市名。"}]}
    t0 = time.time()
    d = json.load(post(body))
    txt = d["choices"][0]["message"].get("content") or ""
    dt = time.time() - t0
    hit = CITIES[i] in txt
    return i, CITIES[i], hit, dt, (txt[:40].replace("\n", " "))


def test_over_slots():
    print("== 测试 1：5 路并发 vs 4 槽 ==", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        res = list(ex.map(ask_city, range(5)))
    ok = all(r[2] for r in res)
    for i, city, hit, dt, head in sorted(res):
        print(f"  #{i} {city}: {'✓' if hit else '✗ 题目不符!'} 用时 {dt:.0f}s | {head}", flush=True)
    print(f"  → {'全部对题 ✓' if ok else '存在串流 ✗✗✗'}", flush=True)
    return ok


def test_early_close():
    print("== 测试 2：断连后不串流 ==", flush=True)
    # 先占住一个槽，制造并发环境
    bg = threading.Thread(target=lambda: ask_city(5, 200), daemon=True)
    bg.start()
    time.sleep(3)
    body = {"model": "strata", "max_tokens": 400, "stream": True, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "请写一篇关于「敦煌莫高窟」的长文。"}]}
    r = post(body, stream=True)
    for _ in range(4):
        r.readline()          # 读几行就断开
    r.close()
    time.sleep(2)
    # 紧随其后的请求必须是干净的
    body2 = {"model": "strata", "max_tokens": 64, "reasoning_effort": "none",
             "messages": [{"role": "user", "content": "只回答一个词：晴天的天空是什么颜色？"}]}
    d = json.load(post(body2))
    txt = (d["choices"][0]["message"].get("content") or "")
    good = ("蓝" in txt or "blue" in txt.lower()) and "敦煌" not in txt
    print(f"  紧随请求的回答: {txt[:60]!r} → {'干净 ✓' if good else '被污染 ✗✗✗'}", flush=True)
    bg.join()
    return good


if __name__ == "__main__":
    ok1 = test_over_slots()
    ok2 = test_early_close()
    print(f"== 结果: 超槽 {'通过' if ok1 else '失败'} | 断连 {'通过' if ok2 else '失败'}", flush=True)
