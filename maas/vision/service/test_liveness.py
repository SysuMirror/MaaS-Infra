#!/usr/bin/env python3
"""Focused checks for no-photo storage, passive PAD and the dynamic liveness flow.

Examples::

    # against a dev instance (creates + revokes its own key)
    .venv/bin/python test_liveness.py --url http://127.0.0.1:8096/face \
        --admin-key-file secrets/admin.key

    # against an existing key (no key application; avoids the per-IP apply limit)
    .venv/bin/python test_liveness.py --url https://ai.ssemarket.cn/face \
        --api-key "$FACE_API_KEY"

Exit code 0 = all checks passed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (f" :: {detail}" if detail else ""))


def call(url: str, method: str = "GET", body: dict | None = None,
         headers: dict | None = None, timeout: float = 60.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except Exception:
            return exc.code, {}


def post_multipart(url: str, fields: dict, files: list[tuple[str, str, bytes, str]],
                   headers: dict | None = None, timeout: float = 60.0):
    boundary = "----faceboundary" + str(int(time.time() * 1000))
    chunks = []
    for key, value in fields.items():
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n"
                      f"{value}\r\n".encode())
    for name, filename, data, ctype in files:
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
                      f"filename=\"{filename}\"\r\nContent-Type: {ctype}\r\n\r\n".encode())
        chunks.append(data + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(url, data=b"".join(chunks), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                                          **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except Exception:
            return exc.code, {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095/face")
    ap.add_argument("--api-key", default=None, help="use an existing key; skips apply/approve")
    ap.add_argument("--admin-key-file", default=str(BASE_DIR / "secrets" / "admin.key"))
    ap.add_argument("--image", default=str(BASE_DIR / "testdata" / "crop0.jpg"))
    ap.add_argument("--keep", action="store_true", help="keep the created person")
    args = ap.parse_args()
    base = args.url.rstrip("/")
    image = Path(args.image).read_bytes()

    status, doc = call(base + "/health")
    model = (doc.get("data") or {}).get("model") or {}
    check("service healthy", status == 200 and model.get("ready") is True, str(status))
    check("passive liveness model loaded",
          (model.get("passive_liveness") or {}).get("ready") is True,
          json.dumps(model.get("passive_liveness")))

    key = args.api_key
    if not key:
        admin = Path(args.admin_key_file).read_text().strip()
        tag = f"livetest-{int(time.time())}"
        status, doc = call(base + "/v1/keys/apply", "POST", {
            "app_name": tag, "contact": "selftest@example.com",
            "purpose": "liveness conformance test", "requested_scopes": ["read", "write"]})
        data = doc.get("data") or {}
        check("apply key", status in (200, 202), f"{status} {json.dumps(doc)[:160]}")
        if status not in (200, 202):
            print("hint: per-IP apply limit is 3/hour; pass --api-key instead")
            return 1
        rid = data["request_id"]
        status, doc = call(f"{base}/v1/admin/requests/{rid}/approve", "POST", {
            "scopes": ["read", "write"], "max_persons": 100,
            "rate_limit_rps": 20, "expires_days": 1},
            {"X-Admin-Key": admin})
        data = doc.get("data") or {}
        check("approve key", status == 200 and bool(data.get("api_key")), str(status))
        key = data.get("api_key")
        if not key:
            return 1
    headers = {"X-API-Key": key}

    status, doc = post_multipart(base + "/v1/persons",
                                 {"name": "Liveness Test", "external_id": f"live-{int(time.time())}"},
                                 [("image", "face.jpg", image, "image/jpeg")], headers=headers)
    person = doc.get("data") or {}
    pid = person.get("person_id")
    faces = person.get("faces") or []
    check("enroll person", status == 201 and bool(pid), str(status))
    check("enrollment returns no image payload",
          all("image" not in face and "jpeg" not in face for face in faces))
    if pid and faces:
        status, doc = call(f"{base}/v1/persons/{pid}/faces/{faces[0]['face_id']}/image",
                           headers=headers)
        check("raw image is not stored", status == 404
              and (doc.get("error") or {}).get("code") == "image_not_stored",
              f"{status} {(doc.get('error') or {}).get('code')}")

    status, doc = post_multipart(base + "/v1/recognize", {"require_single": "true"},
                                 [("image", "face.jpg", image, "image/jpeg")], headers=headers)
    out_faces = (doc.get("data") or {}).get("faces") or []
    pad = out_faces[0].get("pad_score") if out_faces else None
    check("recognize returns pad_score", status == 200 and pad is not None, f"pad={pad}")

    status, doc = post_multipart(base + "/v1/recognize",
                                 {"require_single": "true", "require_live": "true"},
                                 [("image", "face.jpg", image, "image/jpeg")], headers=headers)
    code = (doc.get("error") or {}).get("code")
    check("require_live rejects a still photo",
          status == 400 and code in ("spoof_suspected", "liveness_unavailable"),
          f"{status} {code}")

    status, doc = call(base + "/v1/liveness/session", "POST", {"purpose": "login"},
                       headers=headers)
    session = doc.get("data") or {}
    sid = session.get("session_id")
    check("create liveness session", status == 200 and bool(sid),
          f"{status} challenge={session.get('challenge')}")

    frames = [("frames", f"f{i}.jpg", image, "image/jpeg") for i in range(3)]
    status, doc = post_multipart(base + "/v1/recognize/live", {"session_id": sid or ""}, frames, headers=headers)
    code = (doc.get("error") or {}).get("code")
    check("static frames fail the challenge",
          status == 400 and code in ("challenge_not_completed", "spoof_suspected"),
          f"{status} {code}")

    status, doc = post_multipart(base + "/v1/recognize/live", {"session_id": sid or ""}, frames, headers=headers)
    check("liveness session is single-use", status == 409, str(status))

    if pid and not args.keep:
        status, _ = call(f"{base}/v1/persons/{pid}", "DELETE", headers=headers)
        check("cleanup person", status == 200, str(status))

    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())