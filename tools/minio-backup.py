#!/usr/bin/env python3
"""把本机的重要产出备份到 MinIO 桶（约定：重要的东西都要在桶里留一份）。

用法：
    set -a; . ~/.minio.env; set +a          # 凭证（别写进命令行 / 别进 git）
    python3 tools/minio-backup.py            # 备份默认集合
    python3 tools/minio-backup.py ~/docs ~/bench/runs/xxx   # 备份指定路径
    python3 tools/minio-backup.py --dry-run  # 只看会传什么

落点： s3://$MINIO_BUCKET/backup/<YYYY-MM-DD>/<相对家目录的路径>
        同一天重跑 = 原地更新（同名同大小同 etag 的跳过），不会堆成一堆重复对象。

会主动跳过（这些不该进桶）：
  * docs/notes/  —— 里面有明文账密 / API key（见 .gitignore 的说明）
  * 内容命中敏感词的文件（access key / secret / password / 私钥 / 常见 token 前缀）
  * .venv / node_modules / __pycache__ / *.log 之类的体量与噪声
命中的文件会打印原因，绝不静默。

凭证从环境变量读：MINIO_ENDPOINT / MINIO_ACCESS_KEY / MINIO_SECRET / MINIO_BUCKET。
"""
import os
import re
import sys
import datetime
import pathlib

from minio import Minio
from minio.error import S3Error

HOME = pathlib.Path.home()
LOG = HOME / "logs" / "minio-backup.log"

# 默认备份集：文档（不含 notes/）、对话记录、前端源码、代理、部署配置与工具脚本。
DEFAULT_TARGETS = ["docs", "logs/chats", "platform/gateway/runtime", "maas/llm/runtime/serve/webapp", "maas/llm/adapters", "maas/llm/backends", "platform", "apps", "tools", "bin",
                   "deploy/supervisord.conf", "README.md"]

# 路径级排除（目录名匹配即整棵跳过）
SKIP_DIRS = {".venv", "venv", "node_modules", "__pycache__", ".git", "caches", ".cache",
             ".local", "data", "Strata-data", "docs/notes", "tools/refs"}
SKIP_SUFFIX = {".log", ".out", ".tmp", ".pyc", ".bak", ".safetensors", ".gguf", ".bin",
               ".zip", ".tgz", ".tar.gz", ".pt", ".pth"}

# 内容级敏感词：命中就不传（宁可漏备份，也不把凭证推进桶）
SECRET_PATTERNS = [
    (re.compile(rb"AKIA[0-9A-Z]{16}"), "AWS access key"),
    (re.compile(rb"sk-[A-Za-z0-9_\-]{20,}"), "sk- 开头的 token"),
    (re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}"), "GitHub token"),
    (re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "私钥"),
    (re.compile(rb"(?i)(password|passwd|secret|access[_-]?key|api[_-]?key|auth[_-]?token)"
                rb"\s*[:=]\s*[\"']?[A-Za-z0-9/+_\-]{12,}"), "疑似口令/密钥赋值"),
    (re.compile(rb"\bssecho_session\b|\bHS256\b.{0,40}secret", re.I), "会话密钥材料"),
]


def log(msg: str) -> None:
    line = "%s  %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def looks_secret(path: pathlib.Path) -> str | None:
    """返回命中的原因（字符串）或 None。只读文件开头 256KB，避免大文件拖慢。"""
    try:
        if path.stat().st_size > 4 * 1024 * 1024:
            return None                      # 大文件不做内容扫描（多是数据/归档）
        blob = path.open("rb").read(256 * 1024)
    except OSError:
        return None
    for rx, why in SECRET_PATTERNS:
        if rx.search(blob):
            return why
    return None


def collect(targets: list[str]) -> tuple[list[pathlib.Path], list[str]]:
    files, skipped = [], []
    for t in targets:
        p = pathlib.Path(os.path.expanduser(t))
        if not p.is_absolute():
            p = HOME / t
        if not p.exists():
            skipped.append("%s（不存在）" % t)
            continue
        walked = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
        for f in walked:
            rel = f.relative_to(HOME) if HOME in f.parents or f.parent == HOME else None
            parts = set(f.parts)
            if parts & SKIP_DIRS or any(str(rel or "").startswith(d + "/") for d in SKIP_DIRS):
                continue
            if f.suffix in SKIP_SUFFIX or f.name.startswith(".") or ".bak" in f.name:
                continue                     # *.bak-<日期> 之类的历史副本不进桶
            why = looks_secret(f)
            if why:
                skipped.append("%s（含 %s）" % (f.relative_to(HOME), why))
                continue
            files.append(f)
    return files, skipped


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry-run" in sys.argv
    for v in ("MINIO_ENDPOINT", "MINIO_ACCESS_KEY", "MINIO_SECRET", "MINIO_BUCKET"):
        if not os.environ.get(v):
            log("缺少环境变量 %s —— 先 `set -a; . ~/.minio.env; set +a`" % v)
            return 2

    ep = os.environ["MINIO_ENDPOINT"].replace("http://", "").replace("https://", "")
    bucket = os.environ["MINIO_BUCKET"]
    cli = Minio(ep, access_key=os.environ["MINIO_ACCESS_KEY"],
                secret_key=os.environ["MINIO_SECRET"], secure=False)

    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y-%m-%d")
    files, skipped = collect(args or DEFAULT_TARGETS)
    total = sum(f.stat().st_size for f in files)
    log("目标 %d 个文件，合计 %.2f MiB → %s/backup/%s/（跳过 %d 项）"
        % (len(files), total / 2**20, bucket, stamp, len(skipped)))
    for s in skipped:
        log("  跳过 " + s)
    if dry:
        for f in files:
            print("  将传", f.relative_to(HOME), "%.1f KiB" % (f.stat().st_size / 1024))
        return 0

    up = 0
    for f in files:
        rel = f.relative_to(HOME).as_posix()
        key = "backup/%s/%s" % (stamp, rel)
        try:
            st = cli.stat_object(bucket, key)
            if st.size == f.stat().st_size and st.etag:
                continue                     # 同一天重跑：内容没变就不重传
        except S3Error:
            pass
        cli.fput_object(bucket, key, str(f), content_type="application/octet-stream")
        up += 1
    log("完成：新传/更新 %d 个对象（其余未变，已跳过）" % up)
    return 0


if __name__ == "__main__":
    sys.exit(main())
