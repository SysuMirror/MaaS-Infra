#!/usr/bin/env python3
"""上传 Qwen3.8-Flash-Next 权重 + MTP 到 MinIO 对象存储（桶 qwen-3.8-flash）。

用法：MINIO_AK=... MINIO_SK=... python3 minio-upload.py
特性：
  * 已存在且大小一致的对象自动跳过（可反复重跑）
  * 每文件失败自动重试 8 次（30s 起指数退避）——覆盖 RequestTimeTooSkewed 等瞬时故障
  * 启动前做时钟预检（本 pod 曾遇节点时钟跳变导致 S3 签名被拒）
"""
import datetime
import email.utils
import os
import sys
import time
import urllib.request

from minio import Minio

AK = os.environ["MINIO_AK"]
SK = os.environ["MINIO_SK"]
ENDPOINT = os.environ.get("MINIO_ENDPOINT", "minio.platform-infra.svc.cluster.local:9000")
BUCKET = os.environ.get("MINIO_BUCKET", "qwen-3.8-flash")

c = Minio(ENDPOINT, access_key=AK, secret_key=SK, secure=False)

BASE_SHARED = "/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS"
BASE_MTP = "/home/cloud/data/strata/mtp"
PREFIX = "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS"

JOBS = []
for f in ("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
          "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
          "mmproj-Qwen3.8-Flash-Next-BF16.gguf"):
    JOBS.append((os.path.join(BASE_SHARED, f), f"{PREFIX}/{f}"))
for root, _dirs, files in os.walk(BASE_MTP):
    for f in sorted(files):
        p = os.path.join(root, f)
        rel = os.path.relpath(p, BASE_MTP)
        JOBS.append((p, f"{PREFIX}/mtp/{rel}"))


def clock_skew() -> float | None:
    """本机时钟与 MinIO 服务器时钟的差（秒；正 = 本机快）。取不到返回 None。"""
    try:
        urllib.request.urlopen(f"http://{ENDPOINT}/", timeout=10)
        return None
    except urllib.error.HTTPError as e:              # 403 也带 Date 头
        d = e.headers.get("Date")
    except Exception:
        return None
    if not d:
        return None
    server = email.utils.parsedate_to_datetime(d).timestamp()
    return time.time() - server


skew = clock_skew()
if skew is None:
    print("== 时钟预检: 无法取得服务器时间（跳过）", flush=True)
elif abs(skew) > 900:
    print(f"!! 时钟差 {skew:.0f}s > 900s，S3 签名会被拒；先同步时间再跑", flush=True)
    sys.exit(1)
else:
    print(f"== 时钟预检: 本机与服务器差 {skew:+.1f}s（正常）", flush=True)

print(f"== 共 {len(JOBS)} 个文件 → {ENDPOINT}/{BUCKET}", flush=True)
total_bytes = 0
t_start = time.time()
for path, key in JOBS:
    size = os.path.getsize(path)
    try:
        st = c.stat_object(BUCKET, key)
        if st.size == size:
            print(f"SKIP  {key}  ({size/1e6:.1f} MB, 已存在)", flush=True)
            continue
    except Exception:
        pass
    print(f"UP    {key}  ({size/1e9:.3f} GB)", flush=True)
    t0 = time.time()
    for attempt in range(8):
        try:
            c.fput_object(BUCKET, key, path, part_size=64 * 1024 * 1024)
            break
        except Exception as e:
            wait = min(30 * (attempt + 1), 300)
            print(f"RETRY {key}: {type(e).__name__}: {e}  (第 {attempt+1}/8 次失败，{wait}s 后重试)", flush=True)
            if attempt == 7:
                raise
            time.sleep(wait)
    dt = time.time() - t0
    total_bytes += size
    print(f"DONE  {key}  {dt:.0f}s  {size/1e6/max(dt, 1e-3):.1f} MB/s", flush=True)

print(f"== 全部完成：上传 {total_bytes/1e9:.2f} GB，用时 {(time.time()-t_start)/60:.1f} 分钟", flush=True)
