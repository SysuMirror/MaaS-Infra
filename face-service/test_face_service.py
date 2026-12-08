#!/usr/bin/env python3
"""End-to-end smoke / conformance test for the face service.

Covers the full lifecycle: health -> key application -> admin approval -> key retrieval ->
enrollment -> 1:N recognition -> 1:1 verification -> per-key isolation -> idempotency ->
deletion.  It creates temporary ``selftest-*`` keys and persons and cleans the persons up
afterwards (keys are revoked, since the API has no key deletion by design).

Usage::

    python3 test_face_service.py \
        --url http://127.0.0.1:8095/face \
        --admin-key-file secrets/admin.key

    # against the public gateway
    FACE_ADMIN_KEY=... python3 test_face_service.py --url https://ai.ssemarket.cn/face

Exit code 0 = all checks passed.  Images default to ``testdata/`` (public sample crops).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import string
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent
PASS = 0
FAIL = 0
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"  FAIL  {name}  {detail}")


def rand(n: int = 6) -> str:
    return "".join(random.choice(string.ascii_lowercase + string.digits) for _ in range(n))


class Client:
    def __init__(self, base: str, key: str | None = None, admin: str | None = None):
        self.base = base.rstrip("/")
        self.key = key
        self.admin = admin

    def call(self, method: str, path: str, body: dict | None = None,
             key: str | None = None, admin: bool = False, headers: dict | None = None):
        url = self.base + path
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "application/json")
        use_key = key if key is not None else self.key
        if use_key:
            req.add_header("X-API-Key", use_key)
        if admin:
            req.add_header("X-Admin-Key", self.admin or "")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                return exc.code, json.loads(raw)
            except json.JSONDecodeError:
                return exc.code, {"ok": False, "raw": raw}
        except urllib.error.URLError as exc:
            sys.exit(f"cannot reach {url}: {exc}")


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def request_key(c: Client, app: str) -> tuple[str, str, str]:
    """Apply for a key, approve it as admin, and return (request_id, secret, api_key)."""
    status, doc = c.call("POST", "/v1/keys/apply", {
        "app_name": app, "contact": "selftest@example.com",
        "purpose": "automated conformance test", "requested_scopes": ["read", "write"],
    })
    if status == 429:
        print("  FAIL  apply rejected by the per-IP application limit "
              f"({doc.get('error')})")
        print("        Wait an hour, run against a staging instance, or raise "
              "api_keys.requests_per_ip_per_hour.")
        sys.exit(2)
    check(f"apply {app} accepted", status in (200, 201, 202), f"status={status} {doc}")
    data = doc.get("data") or {}
    request_id, secret = data.get("request_id"), data.get("request_secret")
    check(f"apply {app} returns request_id + secret", bool(request_id and secret))

    status, doc = c.call("POST", f"/v1/admin/requests/{request_id}/approve",
                         {"scopes": ["read", "write"], "rate_limit_rps": 10,
                          "max_persons": 100, "expires_days": 1}, admin=True)
    check(f"admin approves {request_id}", status == 200, f"status={status} {doc}")
    admin_key = ((doc.get("data") or {}).get("api_key"))
    check(f"approve returns one-time api_key for {app}", bool(admin_key))

    status, doc = c.call("POST", f"/v1/keys/apply/{request_id}/retrieve",
                         {"request_secret": secret})
    api_key = ((doc.get("data") or {}).get("api_key"))
    check(f"applicant retrieves the same key once ({app})",
          status == 200 and bool(api_key) and api_key == admin_key,
          f"status={status}")

    status, doc = c.call("POST", f"/v1/keys/apply/{request_id}/retrieve",
                         {"request_secret": secret})
    check(f"one-shot retrieve refuses a second delivery ({app})",
          status == 410 and ((doc.get("error") or {}).get("code") == "already_delivered"),
          f"status={status} {doc}")
    return request_id, secret or "", api_key or ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=os.environ.get("FACE_URL", "http://127.0.0.1:8095/face"))
    p.add_argument("--admin-key-file", default=str(BASE / "secrets" / "admin.key"))
    p.add_argument("--image", default=str(BASE / "testdata" / "crop0.jpg"))
    p.add_argument("--same-image", default=str(BASE / "testdata" / "crop0_flip.jpg"),
                   help="second photo of the same person")
    p.add_argument("--other-image", default=str(BASE / "testdata" / "crop2.jpg"),
                   help="photo of a different person (negative probe)")
    p.add_argument("--with-rate-limit", action="store_true",
                   help="also exercise a 1 rps key until it returns 429")
    args = p.parse_args()

    admin = os.environ.get("FACE_ADMIN_KEY", "").strip()
    if not admin:
        try:
            admin = Path(args.admin_key_file).read_text(encoding="utf-8").strip()
        except OSError:
            sys.exit(f"admin key not found: {args.admin_key_file} (or set FACE_ADMIN_KEY)")
    img = Path(args.image)
    same = Path(args.same_image)
    other = Path(args.other_image)
    for f in (img, same, other):
        if not f.exists():
            sys.exit(f"test image not found: {f}")

    c = Client(args.url, admin=admin)
    tag = f"selftest-{rand()}"
    created_persons: list[str] = []

    print(f"\n== health / meta  ({args.url})")
    status, doc = c.call("GET", "/health")
    check("health 200", status == 200, f"status={status}")
    check("model ready", bool((doc.get("data") or {}).get("model_ready")), str(doc)[:300])
    status, doc = c.call("GET", "/v1/meta")
    check("meta 200 + 512-d embeddings",
          status == 200 and (doc.get("data") or {}).get("embedding_dim") == 512,
          str(doc)[:300])

    print("\n== key onboarding")
    req1, secret1, key1 = request_key(c, tag + "-a")
    req2, secret2, key2 = request_key(c, tag + "-b")
    check("two keys are distinct", key1 != key2)

    c1 = Client(args.url, key=key1, admin=admin)
    c2 = Client(args.url, key=key2, admin=admin)

    print("\n== auth errors")
    status, doc = c.call("GET", "/v1/persons", key="face_sk_definitely_wrong")
    check("bad key -> 401", status == 401, f"status={status} {doc}")
    status, doc = c.call("GET", "/v1/persons", key="")
    check("missing key -> 401", status == 401, f"status={status} {doc}")

    print("\n== enrollment + recognition")
    status, doc = c1.call("POST", "/v1/persons", {
        "external_id": tag + "-u1", "name": "Selftest Person",
        "metadata": {"suite": "conformance"}, "image_b64": b64(img),
        "images_b64": [b64(same)],
    })
    check("enroll person 201", status == 201, f"status={status} {doc}")
    person = doc.get("data") or {}      # create_person returns the person object directly
    person_id = person.get("person_id")
    if person_id:
        created_persons.append(person_id)
    check("person has 2 faces enrolled", len(person.get("faces") or []) == 2, str(person)[:300])

    status, doc = c1.call("POST", "/v1/recognize",
                          {"image_b64": b64(img), "min_score": 0.5, "top_k": 1})
    match = (((doc.get("data") or {}).get("faces") or [{}])[0]).get("match") or {}
    check("same image recognized as the enrolled person",
          status == 200 and (match.get("person") or {}).get("external_id") == tag + "-u1",
          f"status={status} match={match}")

    status, doc = c1.call("POST", "/v1/recognize",
                          {"image_b64": b64(same), "min_score": 0.5, "top_k": 1})
    match = (((doc.get("data") or {}).get("faces") or [{}])[0]).get("match") or {}
    check("second photo of the same person matches (score >= 0.5)",
          bool(match) and float(match.get("score") or 0) >= 0.5, f"match={match}")

    status, doc = c1.call("POST", "/v1/recognize",
                          {"image_b64": b64(other), "min_score": 0.5, "top_k": 1})
    faces = (doc.get("data") or {}).get("faces") or []
    no_match = all(f.get("match") is None for f in faces)
    check("different person does not match", status == 200 and no_match, f"faces={faces}")

    status, doc = c1.call("POST", "/v1/verify", {
        "image_b64": b64(img), "external_id": tag + "-u1", "min_score": 0.5,
    })
    check("1:1 verify against enrolled person",
          status == 200 and (doc.get("data") or {}).get("match") is True, str(doc)[:300])

    print("\n== idempotency")
    idem = {"Idempotency-Key": "selftest-" + rand(12)}
    payload = {"external_id": tag + "-idem", "name": "Idem", "image_b64": b64(img)}
    s1, d1 = c1.call("POST", "/v1/persons", payload, headers=idem)
    s2, d2 = c1.call("POST", "/v1/persons", payload, headers=idem)
    p1 = (d1.get("data") or {}).get("person_id")
    p2 = (d2.get("data") or {}).get("person_id")
    if p1:
        created_persons.append(p1)
    check("idempotent retry returns the same person",
          s1 == 201 and s2 == 201 and bool(p1) and p1 == p2, f"{s1}/{s2} {p1}/{p2}")

    print("\n== per-key isolation")
    status, doc = c2.call("GET", f"/v1/persons/{person_id}")
    check("other key cannot read the person (404)", status == 404, f"status={status} {doc}")
    status, doc = c2.call("POST", "/v1/recognize",
                          {"image_b64": b64(img), "min_score": 0.3, "top_k": 5})
    faces = (doc.get("data") or {}).get("faces") or []
    check("other key's recognition is empty (no cross-tenant match)",
          status == 200 and all(f.get("match") is None for f in faces), f"faces={faces}")

    print("\n== listing / deletion")
    status, doc = c1.call("GET", "/v1/persons?q=" + tag)
    check("list finds test persons", status == 200 and (doc.get("data") or {}).get("total", 0) >= 2,
          str(doc)[:300])
    for pid in created_persons:
        status, doc = c1.call("DELETE", f"/v1/persons/{pid}")
        check(f"delete {pid} 200", status == 200, f"status={status} {doc}")
    if person_id:
        status, doc = c1.call("GET", f"/v1/persons/{person_id}")
        check("deleted person is gone (404)", status == 404, f"status={status}")

    if args.with_rate_limit:
        print("\n== rate limit")
        status, doc = c.call("POST", "/v1/keys/apply", {
            "app_name": tag + "-rl", "contact": "selftest@example.com",
            "purpose": "rate limit test",
        })
        rid = ((doc.get("data") or {}).get("request_id"))
        status, doc = c.call("POST", f"/v1/admin/requests/{rid}/approve",
                             {"scopes": ["read"], "rate_limit_rps": 1}, admin=True)
        rl_key = ((doc.get("data") or {}).get("api_key"))
        crl = Client(args.url, rl_key, admin)
        codes = []
        for _ in range(6):
            s, _d = crl.call("GET", "/v1/persons")
            codes.append(s)
        check("1 rps key eventually returns 429", 429 in codes, f"codes={codes}")
        c.call("POST", f"/v1/admin/keys/{((doc.get('data') or {}).get('key_id'))}/revoke",
               {"reason": "selftest cleanup"}, admin=True)

    print("\n== cleanup keys")
    for key in (key1, key2):
        status, _doc = c.call("GET", "/v1/me", key=key)
        key_id = ((_doc.get("data") or {}).get("key") or {}).get("key_id")
        if key_id:
            status, doc = c.call("POST", f"/v1/admin/keys/{key_id}/revoke",
                                 {"reason": "selftest cleanup"}, admin=True)
            check(f"revoke {key_id}", status == 200, f"status={status}")

    print(f"\n{'=' * 60}\npassed {PASS}, failed {FAIL}")
    if FAILURES:
        print("failed checks:")
        for name in FAILURES:
            print("  -", name)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())