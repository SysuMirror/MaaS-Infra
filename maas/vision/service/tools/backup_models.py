#!/usr/bin/env python3
"""Upload the face model weights to the pod's MinIO bucket.

Credentials come from the environment (``~/.minio.env``); never hard-code them.

Usage::

    set -a; . ~/.minio.env; set +a
    python3 tools/backup_models.py [--prefix face-service/models]

Objects already present with the same size are skipped, so re-running is safe.
A ``MANIFEST.json`` (sizes + SHA-256) is written next to the weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from minio import Minio

ROOT = Path("/home/cloud/maas/vision/service/models-root/models")
FILES = [
    "buffalo_l/det_10g.onnx",
    "buffalo_l/w600k_r50.onnx",
    "minifasnet/minifasnet_v2.onnx",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="face-service/models")
    args = ap.parse_args()

    endpoint = os.environ["MINIO_ENDPOINT"].replace("http://", "").replace("https://", "")
    client = Minio(endpoint, access_key=os.environ["MINIO_ACCESS_KEY"],
                   secret_key=os.environ["MINIO_SECRET"], secure=False)
    bucket = os.environ["MINIO_BUCKET"]
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)

    manifest = {"generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
                "files": []}
    for rel in FILES:
        path = ROOT / rel
        if not path.exists():
            raise SystemExit(f"missing model file: {path}")
        digest = sha256(path)
        key = f"{args.prefix.strip('/')}/{rel}"
        stat = client.stat_object(bucket, key) if _exists(client, bucket, key) else None
        if stat and stat.size == path.stat().st_size:
            print(f"skip  {key} (already {stat.size} bytes)")
        else:
            client.fput_object(bucket, key, str(path))
            print(f"put   {key} ({path.stat().st_size} bytes)")
        manifest["files"].append({"key": key, "size": path.stat().st_size, "sha256": digest})
        print(f"      sha256={digest}")
    body = json.dumps(manifest, indent=2).encode()
    key = f"{args.prefix.strip('/')}/MANIFEST.json"
    from io import BytesIO
    client.put_object(bucket, key, BytesIO(body), length=len(body),
                      content_type="application/json")
    print(f"put   {key}")
    return 0


def _exists(client: Minio, bucket: str, key: str) -> bool:
    from minio.error import S3Error
    try:
        client.stat_object(bucket, key)
        return True
    except S3Error as exc:
        if exc.code in ("NoSuchKey", "NoSuchObject", "NoSuchBucket"):
            return False
        raise


if __name__ == "__main__":
    raise SystemExit(main())