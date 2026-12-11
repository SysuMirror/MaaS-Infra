#!/usr/bin/env python3
"""Checks for the unbind / template-delete endpoints.

Covers:
  * DELETE /v1/persons/{person_id}/faces/{face_id}  (keep the person)
  * deleting the last template auto-deletes the empty person
  * DELETE /v1/persons?external_id=...              (idempotent unbind)
  * ignore_missing=false returns 404
  * recognition still works on the remaining template and stops matching after
    every template is gone

Example::

    .venv/bin/python test_unbind.py --url http://127.0.0.1:8095/face \
        --admin-key-file secrets/admin.key

Exit code 0 = all checks passed. Creates and revokes its own API key, and
cleans up the persons it enrolls.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTDATA = HERE / "testdata"


def http(base: str, method: str, path: str, body=None, key=None, admin=None):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if key:
        headers["X-API-Key"] = key
    if admin:
        headers["X-Admin-Key"] = admin
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            code, payload = resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        code, payload = exc.code, json.loads(exc.read() or b"{}")
    return code, payload.get("data", payload)


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095/face")
    ap.add_argument("--admin-key-file", default=str(HERE / "secrets" / "admin.key"))
    ap.add_argument("--external-id", default="smoke_unbind")
    ap.add_argument("--api-key", default=None,
                    help="reuse an existing key (skips apply/approve/revoke; avoids the per-IP apply limit)")
    args = ap.parse_args()
    base = args.url.rstrip("/")
    admin = Path(args.admin_key_file).read_text().strip()
    failures = 0

    def check(name: str, cond: bool, detail="") -> None:
        nonlocal failures
        print(("PASS " if cond else "FAIL ") + name + (f" :: {detail}" if detail else ""))
        if not cond:
            failures += 1

    def need(method: str, path: str, want: int, **kw):
        code, data = http(base, method, path, **kw)
        check(f"{method} {path} -> {want}", code == want, f"{code} {json.dumps(data, ensure_ascii=False)[:200]}")
        time.sleep(0.3)
        return data

    code, info = http(base, "GET", "/health")
    check("service healthy", code == 200, info.get("status"))

    key_id = None
    if args.api_key:
        key = args.api_key
    else:
        code, applied = http(base, "POST", "/v1/keys/apply", {
            "app_name": "unbind-test", "contact": "test@example.com",
            "purpose": "verify unbind and template delete endpoints"})
        if code != 202:
            print(f"FAIL apply key :: {code} {json.dumps(applied, ensure_ascii=False)[:300]}")
            return 1
        rid, secret = applied["request_id"], applied["request_secret"]
        http(base, "POST", f"/v1/admin/requests/{rid}/approve", {}, admin=admin)
        _, delivered = http(base, "POST", f"/v1/keys/apply/{rid}/retrieve", {"request_secret": secret})
        key, key_id = delivered["api_key"], delivered["key_id"]

    img1 = b64(TESTDATA / "crop0.jpg")
    img2 = b64(TESTDATA / "crop0_flip.jpg")
    ext = args.external_id
    try:
        # clean any leftover from a previous run (idempotent endpoint)
        http(base, "DELETE", f"/v1/persons?external_id={ext}", key=key)
        time.sleep(0.3)

        person = need("POST", "/v1/persons", 201, key=key,
                      body={"external_id": ext, "images_b64": [img1, img2]})
        pid = person["person_id"]
        full = need("GET", f"/v1/persons/{pid}", 200, key=key)
        faces = full.get("faces") or []
        check("two templates enrolled", len(faces) == 2, f"n={len(faces)}")

        # delete one template -> person survives
        one = need("DELETE", f"/v1/persons/{pid}/faces/{faces[0]['face_id']}", 200, key=key)
        check("single template deleted", one.get("deleted") is True
              and one.get("person_deleted") is False and one.get("face_count") == 1, one)
        left = need("GET", f"/v1/persons/{pid}", 200, key=key)
        check("remaining template kept",
              [f["face_id"] for f in left.get("faces") or []] == [faces[1]["face_id"]])
        need("DELETE", f"/v1/persons/{pid}/faces/{faces[0]['face_id']}", 404, key=key)

        # recognition still matches through the remaining template
        reco = need("POST", "/v1/recognize", 200, key=key, body={"image_b64": img1})
        match = (reco.get("faces") or [{}])[0].get("match")
        check("recognition matches the remaining template", bool(match), (match or {}).get("score"))

        # delete the last template -> person auto-deleted
        last = need("DELETE", f"/v1/persons/{pid}/faces/{faces[1]['face_id']}", 200, key=key)
        check("last template deletes the person", last.get("person_deleted") is True
              and last.get("face_count") == 0, last)
        need("GET", f"/v1/persons/{pid}", 404, key=key)
        reco2 = need("POST", "/v1/recognize", 200, key=key, body={"image_b64": img1})
        check("no match after all templates deleted",
              not (reco2.get("faces") or [{}])[0].get("match"))

        # idempotent unbind by external_id
        need("POST", "/v1/persons", 201, key=key, body={"external_id": ext, "images_b64": [img1]})
        gone = need("DELETE", f"/v1/persons?external_id={ext}", 200, key=key)
        check("unbind by external_id", gone.get("deleted") is True and gone.get("external_id") == ext, gone)
        again = need("DELETE", f"/v1/persons?external_id={ext}", 200, key=key)
        check("unbind is idempotent", again.get("deleted") is False
              and again.get("reason") == "not_found", again)
        need("DELETE", f"/v1/persons?external_id={ext}&ignore_missing=false", 404, key=key)
        need("DELETE", "/v1/persons", 400, key=key)
    finally:
        if key_id:
            http(base, "POST", f"/v1/admin/keys/{key_id}/revoke", {}, admin=admin)

    print(f"\n{13 - failures}/13 passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())