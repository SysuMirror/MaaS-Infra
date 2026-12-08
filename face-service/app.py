#!/usr/bin/env python3
"""Face enrollment / recognition API.

Public surface (only reachable through the pod gateway on :8080 under ``/face``)::

    GET  /face/health
    GET  /face/v1/meta
    POST /face/v1/keys/apply
    GET  /face/v1/keys/apply/{request_id}
    POST /face/v1/keys/apply/{request_id}/retrieve
    GET  /face/v1/me
    POST /face/v1/persons
    GET  /face/v1/persons
    GET  /face/v1/persons/{person_id}
    POST /face/v1/persons/{person_id}/faces
    DELETE /face/v1/persons/{person_id}
    GET  /face/v1/persons/{person_id}/faces/{face_id}/image
    POST /face/v1/recognize
    POST /face/v1/verify
    GET  /face/v1/admin/...            (X-Admin-Key)

Authentication is ``X-API-Key: face_sk_...`` (or ``Authorization: Bearer face_sk_...``).
Every person/face row is namespaced by ``key_id``; recognition never crosses keys.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse

from face_engine import FaceEngine, FaceError, decode_b64_image
from face_store import FaceStore, QuotaExceeded, RateLimited, StoreError, iso

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = BASE_DIR / "config.json"
MAX_REQUEST_ID = re.compile(r"^[A-Za-z0-9_.:-]{8,64}$")

# --------------------------------------------------------------------------- config


def load_config(path: str | Path | None = None) -> dict:
    cfg = {
        "listen_host": "127.0.0.1",
        "listen_port": 8095,
        "data_dir": str(BASE_DIR / "data"),
        "model": {"root": str(BASE_DIR / "models-root"), "name": "buffalo_l",
                  "det_size": 640, "providers": ["CPUExecutionProvider"],
                  "workers": 4, "queue_timeout_s": 15, "ort_threads": 4},
        "recognition": {"threshold": 0.50, "max_faces_per_image": 20,
                        "min_det_score": 0.50, "min_face_px": 32},
        "storage": {"store_face_images": False},
        "liveness": {"enabled": True, "session_ttl_s": 120, "min_frames": 3,
                     "max_frames": 8, "min_identity_score": 0.45,
                     "yaw_delta": 0.10, "pitch_delta": 0.04,
                     "challenges": ["turn_left", "turn_right", "look_up", "look_down"],
                     "pad": {"enabled": True,
                             "model_path": str(BASE_DIR / "models-root" / "models"
                                               / "minifasnet" / "minifasnet_v2.onnx"),
                             "threshold": 0.3, "crop_scale": 2.7,
                             "input_size": 80, "ort_threads": 1}},
        "limits": {"max_image_mb": 10, "max_body_mb": 64, "max_images_per_request": 5,
                   "max_faces_per_person": 10, "max_batch_images": 8},
        "api_keys": {"default_rate_limit_rps": 10, "default_max_persons": 1000,
                     "default_expires_days": 365, "auto_approve": False,
                     "requests_per_ip_per_hour": 3},
        "minio": {"enabled": True, "prefix": "face", "restore_on_start": True},
        "backup": {"db_snapshot_s": 300, "queue_max": 10000},
        "auth": {"admin_key_file": str(BASE_DIR / "secrets" / "admin.key")},
        "logging": {"dir": str(BASE_DIR / "logs")},
    }
    p = Path(path or os.environ.get("FACE_CONFIG") or DEFAULT_CONFIG)
    if p.exists():
        user = json.loads(p.read_text(encoding="utf-8"))
        _deep_update(cfg, user)
    return cfg


def _deep_update(dst: dict, src: dict):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v


# --------------------------------------------------------------------------- logging

LOG = logging.getLogger("face-api")


def setup_logging(cfg: dict):
    LOG.setLevel(logging.INFO)
    if LOG.handlers:
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    LOG.addHandler(h)
    try:
        d = Path(cfg.get("logging", {}).get("dir", BASE_DIR / "logs"))
        d.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(d / "face-service.log", encoding="utf-8")
        fh.setFormatter(fmt)
        LOG.addHandler(fh)
    except OSError:
        pass


def log(*a):
    LOG.info(" ".join(str(x) for x in a))


# --------------------------------------------------------------------------- app factory

CFG = load_config()
STORE: FaceStore | None = None
ENGINE: FaceEngine | None = None
EXECUTOR: ThreadPoolExecutor | None = None
SEM: asyncio.Semaphore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global CFG, STORE, ENGINE, EXECUTOR, SEM
    CFG = load_config()
    setup_logging(CFG)
    log(f"[face-api] starting pid={os.getpid()} config={os.environ.get('FACE_CONFIG') or DEFAULT_CONFIG}")
    STORE = FaceStore(CFG, log=log)
    ENGINE = FaceEngine(CFG, log=log)
    try:
        await asyncio.to_thread(ENGINE.load)
    except Exception as exc:  # noqa: BLE001 - keep key/admin endpoints alive
        log(f"[face-api] MODEL LOAD FAILED: {exc!r}")
    workers = int(CFG["model"].get("workers", 4))
    EXECUTOR = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="face-infer")
    # Bound the wait queue: callers get a fast 503 instead of an ever-growing latency.
    SEM = asyncio.Semaphore(workers * int(CFG["model"].get("queue_factor", 4)))
    log(f"[face-api] ready on {CFG['listen_host']}:{CFG['listen_port']} "
        f"(model_ready={ENGINE.ready}, workers={workers})")
    try:
        yield
    finally:
        EXECUTOR.shutdown(wait=False, cancel_futures=True)
        if STORE:
            STORE.close()
        log("[face-api] stopped")


app = FastAPI(title="Face API", version="1.0.0", lifespan=lifespan,
              docs_url="/face/docs", redoc_url="/face/redoc",
              openapi_url="/face/openapi.json",
              description="Multi-tenant face enrollment and 1:N/1:1 recognition. "
                          "All data is isolated per API key and backed up to S3-compatible storage.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization", "Idempotency-Key", "X-Request-Id"],
    expose_headers=["X-Request-Id", "Retry-After"],
)


# --------------------------------------------------------------------------- request context


def rid(request: Request) -> str:
    return getattr(request.state, "request_id", "-")


def client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def context_middleware(request: Request, call_next):
    incoming = request.headers.get("x-request-id", "")
    request.state.request_id = incoming if MAX_REQUEST_ID.match(incoming) else "req_" + uuid.uuid4().hex[:20]
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001 - managed by the exception handlers below
        raise
    elapsed = (time.perf_counter() - start) * 1000.0
    response.headers["X-Request-Id"] = request.state.request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    # Never log query strings (request secrets are always in the body, but be conservative).
    LOG.info(json.dumps({
        "event": "access", "request_id": request.state.request_id,
        "method": request.method, "path": request.url.path,
        "status": response.status_code, "ms": round(elapsed, 2),
        "ip": client_ip(request),
    }, ensure_ascii=False))
    return response


def envelope(request: Request, data=None, status: int = 200, headers: dict | None = None) -> JSONResponse:
    body = {"ok": status < 400, "request_id": rid(request), "data": data}
    return JSONResponse(status_code=status, content=body, headers=headers)


def error_body(request: Request, code: str, message: str, details=None) -> dict:
    return {"ok": False, "request_id": rid(request),
            "error": {"code": code, "message": message, "details": details}}


@app.exception_handler(StoreError)
async def store_error_handler(request: Request, exc: StoreError):
    if exc.status == 429:
        wait = (exc.details or {}).get("retry_after_s", 1)
        return JSONResponse(status_code=429, content=error_body(request, exc.code, exc.message, exc.details),
                            headers={"Retry-After": str(max(1, int(float(wait) + 0.999)))})
    return JSONResponse(status_code=exc.status, content=error_body(request, exc.code, exc.message, exc.details))


@app.exception_handler(FaceError)
async def face_error_handler(request: Request, exc: FaceError):
    return JSONResponse(status_code=exc.status, content=error_body(request, exc.code, exc.message, exc.details))


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    LOG.exception("unhandled error request_id=%s: %r", rid(request), exc)
    return JSONResponse(status_code=500, content=error_body(
        request, "internal_error", "internal server error", {"hint": "quote request_id to the operator"}))


# --------------------------------------------------------------------------- helpers


def read_json_body(raw: bytes) -> dict:
    try:
        doc = json.loads(raw.decode("utf-8") or "{}")
    except Exception as exc:  # noqa: BLE001
        raise StoreError("invalid_json", "request body must be valid JSON") from exc
    if not isinstance(doc, dict):
        raise StoreError("invalid_json", "request body must be a JSON object")
    return doc


async def read_limited(request: Request, max_bytes: int) -> bytes:
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > max_bytes:
        raise StoreError("payload_too_large", f"body exceeds {max_bytes} bytes", 413)
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise StoreError("payload_too_large", f"body exceeds {max_bytes} bytes", 413)
        chunks.append(chunk)
    return b"".join(chunks)


async def read_payload(request: Request, max_images: int | None = None) -> dict:
    """Normalise JSON / multipart / raw-image input into ``{images:[bytes], fields:{}}``."""
    limits = CFG["limits"]
    max_image = int(limits.get("max_image_mb", 10)) * 1024 * 1024
    if max_images is None:
        max_images = int(limits.get("max_images_per_request", 5))
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()

    images: list[bytes] = []
    fields: dict = {}

    # Admin actions may legitimately have no body.
    if ctype == "" and request.headers.get("content-length", "0") in ("", "0"):
        return {"images": [], "fields": {}}

    if ctype == "multipart/form-data":
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > int(limits.get("max_body_mb", 64)) * 1024 * 1024:
            raise StoreError("payload_too_large", "multipart body is too large", 413)
        form = await request.form()
        for key, value in form.multi_items():
            if hasattr(value, "read") and hasattr(value, "filename"):
                data = await value.read()
                if len(data) > max_image:
                    raise StoreError("payload_too_large", f"image exceeds {max_image} bytes", 413)
                images.append(data)
            else:
                fields[key] = str(value)
    elif ctype == "application/json":
        raw = await read_limited(request, int(limits.get("max_body_mb", 64)) * 1024 * 1024)
        doc = read_json_body(raw)
        if doc.get("image_url") or doc.get("url"):
            raise StoreError("image_url_disabled",
                             "remote URLs are not fetched (SSRF protection); send image_b64 or multipart")
        if isinstance(doc.get("image_b64"), str):
            images.append(decode_b64_image(doc["image_b64"]))
        for item in doc.get("images_b64") or []:
            if not isinstance(item, str):
                raise StoreError("invalid_image", "images_b64 must be a list of strings")
            images.append(decode_b64_image(item))
        fields = {k: v for k, v in doc.items() if k not in ("image_b64", "images_b64", "image_url", "url")}
    elif ctype.startswith("image/"):
        images.append(await read_limited(request, max_image))
    else:
        raise StoreError("unsupported_content_type",
                         "use application/json with image_b64, multipart/form-data, or raw image/*")

    if len(images) > max_images:
        raise StoreError("too_many_images", f"at most {max_images} images per request", 413)
    for data in images:
        if len(data) > max_image:
            raise StoreError("payload_too_large", f"image exceeds {max_image} bytes", 413)
    return {"images": images, "fields": fields}


def parse_metadata(value, limit: int = 16384) -> dict:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception as exc:  # noqa: BLE001
            raise StoreError("invalid_metadata", "metadata must be a JSON object") from exc
    if not isinstance(value, dict):
        raise StoreError("invalid_metadata", "metadata must be a JSON object")
    if len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > limit:
        raise StoreError("invalid_metadata", f"metadata exceeds {limit} bytes")
    return value


def clean_text(value, name: str, min_len: int = 0, max_len: int = 256) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if len(text) < min_len:
        raise StoreError("invalid_field", f"{name} must be at least {min_len} characters")
    if len(text) > max_len:
        raise StoreError("invalid_field", f"{name} must be at most {max_len} characters")
    return text or None


def get_key(request: Request, scope: str | None = None) -> dict:
    raw = request.headers.get("x-api-key", "")
    if not raw:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            raw = auth[7:].strip()
    if not raw:
        raise StoreError("missing_api_key", "provide X-API-Key: face_sk_...", 401)
    if STORE is None:
        raise StoreError("not_ready", "service is starting", 503)
    key = STORE.authenticate(raw, scope=scope)
    request.state.key_id = key["key_id"]
    return key


def require_admin(request: Request) -> None:
    supplied = request.headers.get("x-admin-key", "")
    if STORE is None or not STORE.verify_admin(supplied):
        raise StoreError("admin_auth_required", "valid X-Admin-Key required", 401)
    request.state.key_id = "admin"


def clamp_float(value, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return default


def clamp_int(value, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


async def analyze_images(images: list[bytes], require_single: bool = False,
                         choose_largest: bool = False,
                         max_faces: int | None = None) -> list[dict]:
    if ENGINE is None or not ENGINE.ready:
        raise FaceError("model_not_ready", "face model is not ready; retry shortly", 503)
    if EXECUTOR is None or SEM is None:
        raise FaceError("not_ready", "service is starting", 503)
    timeout = float(CFG["model"].get("queue_timeout_s", 15))
    loop = asyncio.get_running_loop()

    async def one(data: bytes) -> dict:
        try:
            await asyncio.wait_for(SEM.acquire(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise FaceError("overloaded", "inference queue is full; retry with backoff", 503) from exc
        try:
            return await loop.run_in_executor(
                EXECUTOR, ENGINE.analyze, data, max_faces, require_single, choose_largest)
        finally:
            SEM.release()

    return list(await asyncio.gather(*(one(x) for x in images)))


def faces_for_store(analysis: dict) -> list[dict]:
    store_images = bool(STORE and STORE.store_images)
    return [{"embedding": f["embedding"], "det_score": f["det_score"],
             "quality": f["quality"], "bbox": f["bbox"],
             **({"image": analysis["jpeg"]} if store_images else {})}
            for f in analysis["faces"]]


# --------------------------------------------------------------------------- liveness


# Challenge -> (pose axis, expected sign).  Signs are in image coordinates for a
# camera image that has not been mirrored: the subject's own left turn moves the
# nose towards the right edge of the frame.
CHALLENGE_AXES = {
    "turn_left": ("yaw", -1.0),
    "turn_right": ("yaw", 1.0),
    "look_up": ("pitch", -1.0),
    "look_down": ("pitch", 1.0),
}


def pose_signal(face: dict) -> dict | None:
    """Scale-invariant head pose from the 5-point landmarks (eyes, nose, mouth)."""
    kps = face.get("kps")
    if not kps or len(kps) < 5:
        return None
    (lx, ly), (rx, ry), (nx, ny) = kps[0], kps[1], kps[2]
    iod = math.hypot(rx - lx, ry - ly)
    if iod < 1e-6:
        return None
    emx, emy = (lx + rx) / 2.0, (ly + ry) / 2.0
    return {"yaw": (nx - emx) / iod, "pitch": (ny - emy) / iod}


def frame_margin(face: dict, analysis: dict) -> float:
    """Distance from the face box to the nearest image edge, relative to the short side."""
    w = float(analysis.get("width") or 0)
    h = float(analysis.get("height") or 0)
    if w <= 0 or h <= 0:
        return 0.0
    x1, y1, x2, y2 = (list(face.get("bbox") or [0, 0, 0, 0]) + [0, 0, 0, 0])[:4]
    margin = min(float(x1), float(y1), w - float(x2), h - float(y2)) / max(1.0, min(w, h))
    return max(0.0, margin)


def select_enrollment_frames(frames: list[dict], limit: int = 3) -> list[dict]:
    """Choose templates for enrollment: frontal, fully inside the frame, high detection.

    Sharpness alone is a bad selector: a motion-blurred or edge-clipped profile frame can
    have high Laplacian variance yet produce a template that will not match later captures.
    """
    if not frames:
        return []
    limit = max(1, limit)
    pitches = [sig["pitch"] for sig in (pose_signal(item["face"]) for item in frames) if sig]
    med_pitch = float(np.median(pitches)) if pitches else 0.5
    scored = []
    for item in frames:
        face = item["face"]
        sig = pose_signal(face)
        det = float(face.get("det_score") or 0.0)
        quality = float(face.get("quality") or 0.0)
        border = min(1.0, frame_margin(face, item["analysis"]) / 0.03)
        yaw = abs(sig["yaw"]) if sig else 0.5
        pitch = sig["pitch"] if sig else med_pitch
        pose = 1.0 / (1.0 + 4.0 * yaw + 2.0 * abs(pitch - med_pitch))
        score = det * (0.5 + 0.5 * border) * (0.5 + 0.5 * pose) * (
            0.7 + 0.3 * min(quality / 300.0, 1.0))
        scored.append((score, item))
    scored.sort(key=lambda pair: -pair[0])
    chosen: list[tuple[float, dict]] = []
    for score, item in scored:
        sig = pose_signal(item["face"])
        duplicate = False
        for _, other in chosen:
            osig = pose_signal(other["face"])
            if (sig and osig and abs(sig["yaw"] - osig["yaw"]) < 0.06
                    and abs(sig["pitch"] - osig["pitch"]) < 0.04):
                duplicate = True
                break
        if not duplicate:
            chosen.append((score, item))
        if len(chosen) >= limit:
            break
    return [item for _, item in chosen] or [scored[0][1]]


def evaluate_liveness(frames: list[dict], challenge: str) -> dict:
    """Check motion range, identity consistency and passive PAD across frames.

    ``frames`` is a list of per-frame ``{"face": {...}}`` items produced by the engine.
    The returned ``frames_detail`` contains metrics only (no images) so false
    rejections can be diagnosed from the service log.
    """
    lc = CFG.get("liveness") or {}
    min_identity = float(lc.get("min_identity_score", 0.45))
    embeds = []
    signals = []
    pads = []
    detail = []
    for index, item in enumerate(frames):
        face = item["face"]
        emb = np.asarray(face["embedding"], dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm <= 0:
            raise StoreError("invalid_embedding", "the model returned an empty embedding", 500)
        embeds.append(emb / norm)
        signal = pose_signal(face)
        if signal:
            signals.append(signal)
        pad = face.get("pad_score")
        if pad is not None:
            pads.append(float(pad))
        detail.append({
            "i": item.get("frame_index", index),
            "yaw": None if not signal else round(signal["yaw"], 4),
            "pitch": None if not signal else round(signal["pitch"], 4),
            "pad": None if pad is None else round(float(pad), 4),
            "det": round(float(face.get("det_score") or 0), 4),
            "quality": round(float(face.get("quality") or 0), 2),
        })

    matrix = np.stack(embeds)
    # Compare every frame to the medoid (the frame most similar to all others).
    # A plain mean can be dragged towards an odd frame; the medoid is stable.
    pairwise = matrix @ matrix.T
    medoid = int(np.argmax(pairwise.sum(axis=1)))
    sims = pairwise[medoid]
    identity_min = float(sims.min())
    # The pass criterion uses the median so that one extreme-pose or motion-blurred
    # frame cannot reject an otherwise consistent capture.
    identity_median = float(np.median(sims))

    axis, sign = CHALLENGE_AXES.get(challenge, ("yaw", 0.0))
    needed = float(lc.get("yaw_delta" if axis == "yaw" else "pitch_delta", 0.10))
    values = [s[axis] for s in signals]
    pose_range = float(max(values) - min(values)) if values else 0.0
    direction = float((values[-1] - values[0]) * sign) if len(values) >= 2 else 0.0
    require_direction = bool(lc.get("require_direction", False))
    motion_ok = len(values) >= 2 and pose_range >= needed and (
        direction > 0 or not require_direction)

    pad_cfg = lc.get("pad") or {}
    pad_threshold = float(pad_cfg.get("threshold", 0.3))
    pad_enforce = bool(pad_cfg.get("enforce", False))
    # Median is robust to one blurry/over-exposed frame; min is available for
    # stricter deployments via liveness.pad.aggregate.
    pad_aggregate = str(pad_cfg.get("aggregate", "median")).lower()
    if not pads:
        pad_value = None
    elif pad_aggregate == "min":
        pad_value = min(pads)
    elif pad_aggregate == "max":
        pad_value = max(pads)
    else:
        pad_value = float(np.median(pads))
    pad_ok = True if (pad_value is None or not pad_enforce) else pad_value >= pad_threshold

    # Identity consistency is advisory by default: ArcFace similarity drops a lot
    # when a real user turns/tilts the head for the challenge, and one bad crop must
    # not reject a legitimate capture.  Set liveness.identity_enforce=true to make
    # it a hard gate (only after calibrating with real devices).
    identity_enforced = bool(lc.get("identity_enforce", False))
    identity_outliers = int((sims < min_identity).sum())
    identity_ok = (identity_median >= min_identity and identity_outliers <= 1)
    identity_pass = identity_ok or not identity_enforced
    result = {
        "passed": bool(motion_ok and pad_ok and identity_pass),
        "challenge": challenge,
        "motion_ok": motion_ok,
        "motion_axis": axis,
        "motion_range": round(pose_range, 4),
        "motion_required": needed,
        "direction": round(direction, 4),
        "identity_min": round(identity_min, 4),
        "identity_median": round(identity_median, 4),
        "identity_outliers": identity_outliers,
        "identity_required": min_identity if identity_enforced else None,
        "identity_enforced": identity_enforced,
        "pad": None if pad_value is None else round(float(pad_value), 4),
        "pad_required": pad_threshold if pad_enforce else None,
        "pad_enforced": pad_enforce,
        "pad_aggregate": pad_aggregate,
        "frames_detail": detail,
    }
    if identity_enforced and not identity_ok:
        result["failure"] = "identity_mismatch"
    elif not motion_ok:
        result["failure"] = "challenge_not_completed"
    elif not pad_ok:
        result["failure"] = "spoof_suspected"
    return result


def public_face(face: dict) -> dict:
    return {k: face.get(k) for k in ("face_id", "det_score", "quality", "bbox", "created_at")}


# --------------------------------------------------------------------------- public endpoints


@app.get("/face")
async def root(request: Request):
    return envelope(request, {
        "service": "face-api", "version": app.version,
        "docs": "/face/docs", "openapi": "/face/openapi.json",
        "tenant_isolation": "per API key", "auth": "X-API-Key: face_sk_...",
        "key_application": "POST /face/v1/keys/apply",
    })


@app.get("/face/health")
async def health(request: Request):
    model_ready = bool(ENGINE and ENGINE.ready)
    backup = {}
    try:
        if STORE:
            backup = STORE.stats().get("backup", {})
    except Exception:  # noqa: BLE001
        backup = {"error": "stats unavailable"}
    return envelope(request, {
        "status": "ok" if model_ready else "degraded",
        "model_ready": model_ready,
        "model": ENGINE.info if ENGINE else None,
        "backup": backup,
        "uptime_s": int(time.time() - START_TS),
    })


@app.get("/face/v1/meta")
async def meta(request: Request):
    return envelope(request, {
        "default_threshold": float(CFG["recognition"].get("threshold", 0.5)),
        "login_threshold": float(CFG["recognition"].get("login_threshold", 0.6)),
        "bind_threshold": float(CFG["recognition"].get("bind_threshold", 0.5)),
        "embedding_dim": 512,
        "photos_stored": bool(STORE and STORE.store_images),
        "liveness": {
            "enabled": bool((CFG.get("liveness") or {}).get("enabled", True)),
            "mode": "challenge_frames+passive_pad",
            "min_frames": (CFG.get("liveness") or {}).get("min_frames", 3),
            "max_frames": (CFG.get("liveness") or {}).get("max_frames", 8),
            "session_ttl_s": (CFG.get("liveness") or {}).get("session_ttl_s", 120),
            "challenges": (CFG.get("liveness") or {}).get("challenges"),
            "passive_model_ready": bool(ENGINE and ENGINE.liveness_ready),
        },
        "max_image_mb": CFG["limits"].get("max_image_mb"),
        "max_images_per_request": CFG["limits"].get("max_images_per_request"),
        "max_faces_per_person": CFG["limits"].get("max_faces_per_person"),
        "models": engine_info(),
        "auth": {"header": "X-API-Key", "prefix": "face_sk_", "scopes": ["read", "write"]},
        "isolation": "recognition and person records are strictly scoped to the calling API key",
    })


def engine_info() -> dict:
    return ENGINE.info if ENGINE else {"ready": False}


# --------------------------------------------------------------------------- key onboarding


@app.post("/face/v1/keys/apply")
async def apply_key(request: Request):
    ip = client_ip(request)
    per_hour = int(CFG["api_keys"].get("requests_per_ip_per_hour", 3))
    if STORE is None:
        raise StoreError("not_ready", "service is starting", 503)
    STORE.rate_limit_ip(ip, rps=per_hour / 3600.0, burst=float(per_hour))
    payload = await read_payload(request)
    f = payload["fields"]
    app_name = clean_text(f.get("app_name"), "app_name", 2, 64)
    contact = clean_text(f.get("contact"), "contact", 3, 200)
    purpose = clean_text(f.get("purpose"), "purpose", 5, 1000)
    if not (app_name and contact and purpose):
        raise StoreError("invalid_field", "app_name, contact and purpose are required")
    scopes = f.get("requested_scopes") or f.get("scopes") or ["read", "write"]
    if isinstance(scopes, str):
        scopes = [s.strip() for s in scopes.split(",") if s.strip()]
    scopes = [s for s in scopes if s in ("read", "write")] or ["read", "write"]
    result = STORE.create_key_request(app_name, contact, purpose, scopes, ip)
    STORE.audit(None, "key.apply", 202, ip=ip, request_id=rid(request),
                detail={"request_id": result["request_id"], "app_name": app_name})
    status = 201 if result.get("auto_approved") else 202
    return envelope(request, result, status=status)


@app.get("/face/v1/keys/apply/{request_id}")
async def key_request_status(request: Request, request_id: str):
    if STORE is None:
        raise StoreError("not_ready", "service is starting", 503)
    if not request_id.startswith("req_") or len(request_id) > 64:
        raise StoreError("invalid_request_id", "invalid request_id", 400)
    row = STORE.get_key_request(request_id)
    if not row:
        raise StoreError("not_found", "application not found", 404)
    return envelope(request, {k: row.get(k) for k in
                              ("request_id", "status", "created_at", "decided_at", "note")})


@app.post("/face/v1/keys/apply/{request_id}/retrieve")
async def retrieve_key(request: Request, request_id: str):
    if STORE is None:
        raise StoreError("not_ready", "service is starting", 503)
    payload = await read_payload(request)
    secret = payload["fields"].get("request_secret") or request.headers.get("x-request-secret")
    if not secret:
        raise StoreError("missing_request_secret", "request_secret is required")
    result = STORE.retrieve_key(request_id, str(secret))
    status = 202 if result.get("status") == "pending" else 200
    return envelope(request, result, status=status)


@app.get("/face/v1/me")
async def me(request: Request):
    key = get_key(request)
    usage = STORE.key_usage(key["key_id"]) if STORE else {}
    return envelope(request, {"key": key, "usage": usage})


# --------------------------------------------------------------------------- persons


@app.post("/face/v1/persons")
async def create_person(request: Request):
    key = get_key(request, "write")
    payload = await read_payload(request)
    f = payload["fields"]
    images = payload["images"]
    if not images:
        raise StoreError("missing_image", "provide at least one image (multipart or image_b64)")
    external_id = clean_text(f.get("external_id"), "external_id", 0, 128)
    name = clean_text(f.get("name"), "name", 0, 200)
    metadata = parse_metadata(f.get("metadata"))

    idem = request.headers.get("idempotency-key", "").strip()
    body_hash = hashlib.sha256()
    body_hash.update(json.dumps({"external_id": external_id, "name": name, "metadata": metadata},
                                sort_keys=True).encode())
    for data in images:
        body_hash.update(hashlib.sha256(data).digest())
    req_hash = body_hash.hexdigest()
    if STORE:
        cached = STORE.idem_get(key["key_id"], idem, req_hash)
        if cached:
            status, body = cached
            return JSONResponse(status_code=status, content=body)

    analyses = await analyze_images(images, require_single=True,
                                    choose_largest=parse_bool(f.get("choose_largest")))
    faces = []
    for analysis in analyses:
        faces.extend(faces_for_store(analysis))
    person = STORE.add_person(key, external_id, name, metadata, faces)
    body = envelope(request, person, status=201).body
    if STORE:
        STORE.idem_put(key["key_id"], idem, req_hash, 201, json.loads(body))
    return JSONResponse(status_code=201, content=json.loads(body))


@app.get("/face/v1/persons")
async def list_persons(request: Request):
    key = get_key(request, "read")
    q = request.query_params.get("q")
    limit = clamp_int(request.query_params.get("limit"), 50, 1, 200)
    offset = clamp_int(request.query_params.get("offset"), 0, 0, 10_000_000)
    return envelope(request, STORE.list_persons(key, q=q, limit=limit, offset=offset))


@app.get("/face/v1/persons/{person_id}")
async def get_person(request: Request, person_id: str):
    key = get_key(request, "read")
    return envelope(request, STORE.get_person(key, person_id))


@app.post("/face/v1/persons/{person_id}/faces")
async def add_faces(request: Request, person_id: str):
    key = get_key(request, "write")
    payload = await read_payload(request)
    if not payload["images"]:
        raise StoreError("missing_image", "provide at least one image")
    analyses = await analyze_images(payload["images"], require_single=True,
                                    choose_largest=parse_bool(payload["fields"].get("choose_largest")))
    faces = []
    for analysis in analyses:
        faces.extend(faces_for_store(analysis))
    return envelope(request, STORE.add_faces(key, person_id, faces), status=201)


@app.delete("/face/v1/persons/{person_id}")
async def delete_person(request: Request, person_id: str):
    key = get_key(request, "write")
    return envelope(request, STORE.delete_person(key, person_id))


@app.delete("/face/v1/persons/{person_id}/faces/{face_id}")
async def delete_face(request: Request, person_id: str, face_id: str):
    key = get_key(request, "write")
    return envelope(request, STORE.delete_face(key, person_id, face_id))


@app.delete("/face/v1/persons")
async def delete_person_by_external_id(request: Request):
    """Idempotent unbind by the caller's own account id (external_id).

    Default ignore_missing=true: unbinding an account that was never enrolled
    (or already unbound) returns 200 with deleted=false instead of 404.
    """
    key = get_key(request, "write")
    external_id = clean_text(request.query_params.get("external_id"),
                            "external_id", 1, 128)
    raw_ignore = request.query_params.get("ignore_missing")
    ignore_missing = True if raw_ignore is None else parse_bool(raw_ignore)
    try:
        person = STORE.find_person(key, external_id=external_id)
    except StoreError as exc:
        if exc.code == "not_found" and ignore_missing:
            return envelope(request, {"external_id": external_id, "deleted": False,
                                      "reason": "not_found"})
        raise
    result = STORE.delete_person(key, person["person_id"])
    result.update({"external_id": external_id, "deleted": True})
    return envelope(request, result)


@app.get("/face/v1/persons/{person_id}/faces/{face_id}/image")
async def face_image(request: Request, person_id: str, face_id: str):
    key = get_key(request, "read")
    path = STORE.get_face_image_path(key, person_id, face_id)
    return FileResponse(path, media_type="image/jpeg")


# --------------------------------------------------------------------------- recognition


@app.post("/face/v1/recognize")
async def recognize(request: Request):
    key = get_key(request, "read")
    payload = await read_payload(request)
    images = payload["images"]
    if not images:
        raise StoreError("missing_image", "provide an image (multipart or image_b64)")
    max_batch = int(CFG["limits"].get("max_batch_images", 8))
    if len(images) > max_batch:
        raise StoreError("too_many_images", f"at most {max_batch} images per recognition call", 413)
    f = payload["fields"]
    threshold = clamp_float(f.get("min_score", f.get("threshold")),
                            float(CFG["recognition"].get("threshold", 0.5)), 0.0, 1.0)
    top_k = clamp_int(f.get("top_k"), 1, 1, 10)
    max_faces = clamp_int(f.get("max_faces"), int(CFG["recognition"].get("max_faces_per_image", 20)), 1, 50)
    # Login flows must not silently pick the largest face in a group photo.  With
    # require_single=true any image containing 0 or >1 usable face is rejected instead.
    require_single = parse_bool(f.get("require_single", f.get("single_face")))
    t0 = time.perf_counter()
    analyses = await analyze_images(images, require_single=require_single,
                                    choose_largest=False, max_faces=max_faces)
    if STORE is None:
        raise StoreError("not_ready", "service is starting", 503)
    results = []
    for idx, analysis in enumerate(analyses):
        ranked = STORE.search(key, [face["embedding"] for face in analysis["faces"][:max_faces]],
                              threshold, top_k)
        out_faces = []
        for face, candidates in zip(analysis["faces"][:max_faces], ranked):
            out_faces.append({
                "bbox": face["bbox"], "det_score": face["det_score"], "quality": face["quality"],
                "pad_score": face.get("pad_score"), "pad_probs": face.get("pad_probs"),
                "match": candidates[0] if candidates else None,
                "candidates": candidates,
            })
            results.append({"index": idx, "width": analysis["width"],
                            "height": analysis["height"], "faces": out_faces})
    if parse_bool(f.get("require_live")):
        pad_cfg = (CFG.get("liveness") or {}).get("pad") or {}
        threshold_pad = float(pad_cfg.get("threshold", 0.3))
        for face in (face for analysis in analyses for face in analysis["faces"][:max_faces]):
            if face.get("pad_score") is None:
                raise StoreError("liveness_unavailable",
                                 "passive liveness model is not ready", 503)
            if float(face["pad_score"]) < threshold_pad:
                raise StoreError("spoof_suspected",
                                 "the image does not look like a live face", 400,
                                 {"pad_score": face["pad_score"], "threshold": threshold_pad,
                                  "hint": "use POST /face/v1/recognize/live with a challenge session"})
    body = {
        "threshold": threshold,
        "top_k": top_k,
        "require_single": require_single,
        "images": results,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if len(results) == 1:
        body.update(results[0])          # flat convenience shape for the common single-image call
        body.pop("index", None)
    return envelope(request, body)


@app.post("/face/v1/verify")
async def verify(request: Request):
    key = get_key(request, "read")
    payload = await read_payload(request)
    images = payload["images"]
    f = payload["fields"]
    threshold = clamp_float(f.get("min_score", f.get("threshold")),
                            float(CFG["recognition"].get("threshold", 0.5)), 0.0, 1.0)
    person_id = f.get("person_id")
    external_id = f.get("external_id")
    if not images:
        raise StoreError("missing_image", "provide an image")

    if person_id or external_id is not None:
        if len(images) > 1:
            raise StoreError("too_many_images", "1:1 verification against an enrolled person takes one image")
        analysis = await analyze_images(images[:1], require_single=True, choose_largest=False)
        query = analysis[0]["faces"][0]["embedding"]
        person = STORE.find_person(key, person_id=person_id, external_id=external_id)
        result = STORE.verify(key, person["person_id"], query, threshold)
        return envelope(request, {"mode": "enrolled", "person": person, **result,
                                  "det_score": analysis[0]["faces"][0]["det_score"]})

    # Stateless 1:1: first image = probe, second = reference.
    if len(images) < 2:
        raise StoreError("missing_reference",
                         "provide person_id/external_id, or two images (probe + reference)")
    analyses = await analyze_images(images[:2], require_single=True, choose_largest=False)
    a = np.asarray(analyses[0]["faces"][0]["embedding"], dtype=np.float32)
    b = np.asarray(analyses[1]["faces"][0]["embedding"], dtype=np.float32)
    a = a / (np.linalg.norm(a) or 1.0)
    b = b / (np.linalg.norm(b) or 1.0)
    score = float(np.dot(a, b))
    return envelope(request, {"mode": "stateless", "match": score >= threshold,
                              "score": round(score, 6), "threshold": threshold,
                              "det_scores": [analyses[0]["faces"][0]["det_score"],
                                             analyses[1]["faces"][0]["det_score"]]})


# --------------------------------------------------------------------------- liveness endpoints


async def run_liveness(key: dict, request: Request, purpose: str):
    """Create-session -> validate frames -> passive PAD -> challenge motion check."""
    if STORE is None:
        raise StoreError("not_ready", "service is starting", 503)
    lc = CFG.get("liveness") or {}
    max_frames = int(lc.get("max_frames", 8))
    min_frames = int(lc.get("min_frames", 3))
    min_usable = int(lc.get("min_usable_frames", 2))
    payload = await read_payload(request, max_images=max_frames)
    fields = payload["fields"]
    session_id = clean_text(fields.get("session_id"), "session_id", 8, 64)
    if not session_id:
        raise StoreError("missing_session",
                         "create a session with POST /face/v1/liveness/session first")
    session = STORE.consume_liveness_session(key, session_id, purpose)
    images = payload["images"]
    if len(images) < min_frames:
        raise StoreError("too_few_frames",
                         f"liveness needs at least {min_frames} frames", 400,
                         {"received": len(images), "min_frames": min_frames})
    # Frames are evaluated independently: a single blurred / over-exposed /
    # occluded frame (or a bystander face in one frame) must not reject the whole
    # attempt.  Unusable frames are skipped and reported back to the caller.
    outcomes = await asyncio.gather(
        *(analyze_images([img], require_single=True, choose_largest=False) for img in images),
        return_exceptions=True)
    frames = []
    skipped = []
    for index, outcome in enumerate(outcomes):
        if isinstance(outcome, BaseException):
            code = getattr(outcome, "code", None) or type(outcome).__name__
            skipped.append({"frame": index, "code": code})
            continue
        analysis = outcome[0]
        frames.append({"frame_index": index, "face": analysis["faces"][0],
                       "analysis": analysis})
    if len(frames) < min_usable:
        LOG.warning(json.dumps({
            "event": "liveness.rejected", "reason": "too_few_usable_frames",
            "key_id": key.get("key_id"), "session_id": session_id,
            "challenge": session["challenge"], "received": len(images),
            "usable": len(frames), "min_usable_frames": min_usable, "skipped": skipped,
        }, ensure_ascii=False))
        raise StoreError(
            "too_few_usable_frames",
            "not enough frames contain exactly one clear face; look at the camera and retry",
            400,
            {"usable": len(frames), "min_usable_frames": min_usable,
             "received": len(images), "min_frames": min_frames,
             "skipped_frames": skipped})
    verdict = evaluate_liveness(frames, session["challenge"])
    verdict["skipped_frames"] = skipped
    log_fields = {
        "event": "liveness." + ("passed" if verdict["passed"] else "rejected"),
        "key_id": key.get("key_id"), "session_id": session_id,
        "challenge": session["challenge"], "failure": verdict.get("failure"),
        "motion_ok": verdict["motion_ok"], "motion_range": verdict["motion_range"],
        "motion_required": verdict["motion_required"], "direction": verdict["direction"],
        "identity_min": verdict["identity_min"],
        "identity_median": verdict["identity_median"],
        "identity_outliers": verdict["identity_outliers"],
        "identity_enforced": verdict["identity_enforced"], "pad": verdict["pad"],
        "pad_enforced": verdict["pad_enforced"], "received": len(images),
        "used": len(frames), "skipped": skipped, "frames": verdict["frames_detail"],
    }
    (LOG.info if verdict["passed"] else LOG.warning)(json.dumps(log_fields, ensure_ascii=False))
    if not verdict["passed"]:
        failure = verdict.get("failure", "liveness_failed")
        messages = {
            "challenge_not_completed":
                "the requested head movement was not detected; follow the on-screen "
                "prompt and turn further while staying in the frame",
            "spoof_suspected":
                "the capture looks like a photo or a replay; use a live camera",
            "identity_mismatch":
                "the face changed between frames; keep one person in the frame",
            "liveness_failed": "liveness check failed; start a new session and retry",
        }
        hints = {
            "challenge_not_completed":
                "record 3-8 frames spread over the whole movement, not only at the start",
            "spoof_suspected": "reflection or a screen replay can trigger this",
            "identity_mismatch": "do not switch people and avoid partial occlusion",
        }
        details = dict(verdict)
        if failure in hints:
            details["hint"] = hints[failure]
        raise StoreError(failure, messages.get(failure, messages["liveness_failed"]),
                         400, details)
    best = max(range(len(frames)),
               key=lambda i: (frames[i]["face"]["quality"], frames[i]["face"]["det_score"]))
    return payload, session, frames, verdict, best


@app.post("/face/v1/liveness/session")
async def liveness_session(request: Request):
    key = get_key(request, "read")
    payload = await read_payload(request)
    purpose = clean_text(payload["fields"].get("purpose"), "purpose", 0, 32)
    if purpose not in (None, "", "login", "enroll", "bind"):
        raise StoreError("invalid_purpose", "purpose must be login, enroll or bind")
    return envelope(request, STORE.create_liveness_session(key, purpose or None))


@app.post("/face/v1/recognize/live")
async def recognize_live(request: Request):
    """Dynamic login: challenge frames + passive PAD, then 1:N search on the best frame."""
    key = get_key(request, "read")
    payload, session, frames, verdict, best = await run_liveness(key, request, "login")
    fields = payload["fields"]
    default_threshold = float((CFG.get("recognition") or {}).get(
        "login_threshold", CFG["recognition"].get("threshold", 0.5)))
    threshold = clamp_float(fields.get("min_score", fields.get("threshold")),
                            default_threshold, 0.0, 1.0)
    top_k = clamp_int(fields.get("top_k"), 1, 1, 10)
    face = frames[best]["face"]
    # Search every usable frame and keep the highest-scoring hit.  A real user's
    # pose changes during the challenge, so the sharpest frame is not always the
    # best probe; taking the best hit across frames avoids a near-miss.
    # The search runs with threshold 0 so the raw top score can be logged (and
    # returned as match_score) even when it is below the match threshold.
    ranked = STORE.search(key, [item["face"]["embedding"] for item in frames],
                          0.0, top_k)
    raw_score = None
    raw_pos = None
    raw_hits: list[dict] = []
    for pos, hits in enumerate(ranked):
        if hits and (raw_score is None or hits[0]["score"] > raw_score):
            raw_score = hits[0]["score"]
            raw_pos = pos
            raw_hits = hits
    candidates = [hit for hit in raw_hits if hit["score"] >= threshold]
    matched = bool(candidates)
    match_frame = frames[raw_pos]["frame_index"] if (matched and raw_pos is not None) else None
    LOG.info(json.dumps({
        "event": "recognize.live", "key_id": key.get("key_id"),
        "session_id": session["session_id"], "challenge": session["challenge"],
        "match_score": None if raw_score is None else round(float(raw_score), 4),
        "threshold": threshold, "matched": matched,
        "match_frame": match_frame,
        "person_id": candidates[0]["person"]["person_id"] if matched else None,
    }, ensure_ascii=False))
    return envelope(request, {
        "liveness": verdict,
        "session_id": session["session_id"],
        # Index into the caller's uploaded frame order (skipped frames still count).
        "best_frame": frames[best]["frame_index"],
        "match_frame": match_frame,
        "match_score": None if raw_score is None else round(float(raw_score), 4),
        "frames_used": len(frames),
        "frames_skipped": len(verdict.get("skipped_frames") or []),
        "threshold": threshold,
        "top_k": top_k,
        "match": candidates[0] if candidates else None,
        "candidates": candidates,
        "det_score": face["det_score"],
        "quality": face["quality"],
    })


@app.post("/face/v1/persons/live")
async def create_person_live(request: Request):
    """Dynamic enrollment: challenge frames + passive PAD, store 1..N template frames.

    Templates are picked for frontalness and frame margin, not raw sharpness; storing a
    few diverse good frames makes later 1:N logins much less likely to miss.
    """
    key = get_key(request, "write")
    payload, session, frames, verdict, best = await run_liveness(key, request, "enroll")
    fields = payload["fields"]
    external_id = clean_text(fields.get("external_id"), "external_id", 0, 128)
    name = clean_text(fields.get("name"), "name", 0, 200)
    metadata = parse_metadata(fields.get("metadata"))
    lc = CFG.get("liveness") or {}
    limit = int(lc.get("enrollment_templates", 3))
    limit = max(1, min(limit, int(CFG.get("limits", {}).get("max_faces_per_person", 10))))
    chosen = select_enrollment_frames(frames, limit)
    items = []
    for item in chosen:
        face = item["face"]
        items.append({**face, **({"image": item["analysis"]["jpeg"]}
                                 if STORE.store_images else {})})
    person = STORE.add_person(key, external_id, name, metadata, items)
    template_info = [
        {"frame": item["frame_index"], "det": item["face"]["det_score"],
         "quality": item["face"]["quality"], "margin": round(frame_margin(item["face"], item["analysis"]), 4)}
        for item in chosen
    ]
    LOG.info(json.dumps({"event": "enroll.templates", "key_id": key.get("key_id"),
                         "person_id": person["person_id"], "chosen": template_info,
                         "usable_frames": len(frames)}, ensure_ascii=False))
    body = {"person": person, "liveness": verdict,
            "session_id": session["session_id"],
            "best_frame": chosen[0]["frame_index"] if chosen else frames[best]["frame_index"],
            "template_frames": [item["frame_index"] for item in chosen],
            "faces_stored": len(items),
            "frames_used": len(frames),
            "frames_skipped": len(verdict.get("skipped_frames") or [])}
    return envelope(request, body, status=201)


# --------------------------------------------------------------------------- admin


@app.get("/face/v1/admin/requests")
async def admin_requests(request: Request):
    require_admin(request)
    status = request.query_params.get("status")
    limit = clamp_int(request.query_params.get("limit"), 100, 1, 500)
    return envelope(request, {"requests": STORE.list_key_requests(status=status, limit=limit)})


@app.post("/face/v1/admin/requests/{request_id}/approve")
async def admin_approve(request: Request, request_id: str):
    require_admin(request)
    payload = await read_payload(request)
    f = payload["fields"]
    scopes = f.get("scopes")
    if isinstance(scopes, str):
        scopes = [s.strip() for s in scopes.split(",") if s.strip()]
    if scopes is not None and not isinstance(scopes, list):
        raise StoreError("invalid_field", "scopes must be a list or comma-separated string")
    result = STORE.approve_request(
        request_id, scopes=scopes,
        rate_limit_rps=clamp_float(f.get("rate_limit_rps"), None, 0.1, 1000) if f.get("rate_limit_rps") else None,
        max_persons=clamp_int(f.get("max_persons"), None, 1, 10_000_000) if f.get("max_persons") else None,
        expires_days=clamp_int(f.get("expires_days"), None, 0, 3650) if f.get("expires_days") is not None else None,
        note=f.get("note"), decided_by="admin")
    STORE.audit(None, "admin.approve", 200, ip=client_ip(request), request_id=rid(request),
                detail={"request_id": request_id, "key_id": result["key_id"]})
    return envelope(request, result)


@app.post("/face/v1/admin/requests/{request_id}/reject")
async def admin_reject(request: Request, request_id: str):
    require_admin(request)
    payload = await read_payload(request)
    result = STORE.reject_request(request_id, note=payload["fields"].get("note"), decided_by="admin")
    STORE.audit(None, "admin.reject", 200, ip=client_ip(request), request_id=rid(request),
                detail={"request_id": request_id})
    return envelope(request, result)


@app.get("/face/v1/admin/keys")
async def admin_keys(request: Request):
    require_admin(request)
    include = request.query_params.get("include_revoked") in ("1", "true", "yes")
    return envelope(request, {"keys": STORE.list_keys(include_revoked=include)})


@app.post("/face/v1/admin/keys/{key_id}/revoke")
async def admin_revoke(request: Request, key_id: str):
    require_admin(request)
    payload = await read_payload(request)
    result = STORE.revoke_key(key_id, payload["fields"].get("reason"))
    STORE.audit(None, "admin.revoke", 200, ip=client_ip(request), request_id=rid(request), detail=result)
    return envelope(request, result)


@app.patch("/face/v1/admin/keys/{key_id}")
async def admin_update_key(request: Request, key_id: str):
    """Change scopes / rate limit / person quota / expiry without rotating the secret."""
    require_admin(request)
    payload = await read_payload(request)
    f = payload["fields"]
    scopes = f.get("scopes")
    if isinstance(scopes, str):
        scopes = [s.strip() for s in scopes.split(",") if s.strip()]
    result = STORE.update_key(
        key_id, scopes=scopes,
        rate_limit_rps=clamp_float(f.get("rate_limit_rps"), None, 0.1, 1000)
        if f.get("rate_limit_rps") is not None else None,
        max_persons=clamp_int(f.get("max_persons"), None, 1, 10_000_000)
        if f.get("max_persons") is not None else None,
        expires_days=clamp_int(f.get("expires_days"), None, 0, 3650)
        if f.get("expires_days") is not None else None,
        note=f.get("note"),
    )
    STORE.audit(None, "admin.key_update", 200, ip=client_ip(request), request_id=rid(request),
                detail={"key_id": key_id})
    return envelope(request, result)


@app.get("/face/v1/admin/stats")
async def admin_stats(request: Request):
    require_admin(request)
    return envelope(request, STORE.stats())


@app.get("/face/v1/admin/audit")
async def admin_audit(request: Request):
    require_admin(request)
    key_id = request.query_params.get("key_id")
    limit = clamp_int(request.query_params.get("limit"), 100, 1, 1000)
    return envelope(request, {"rows": STORE.audit_rows(key_id=key_id, limit=limit)})


@app.post("/face/v1/admin/backup")
async def admin_backup(request: Request):
    require_admin(request)
    try:
        STORE.backup_db()
    except Exception as exc:  # noqa: BLE001
        raise StoreError("backup_failed", f"snapshot failed: {exc}", 500) from exc
    return envelope(request, STORE.stats().get("backup"))


@app.get("/face/metrics", response_class=PlainTextResponse)
async def metrics(request: Request):
    stats = STORE.stats() if STORE else {}
    lines = [
        "# HELP face_model_ready 1 when the model is loaded",
        "# TYPE face_model_ready gauge",
        f"face_model_ready {1 if ENGINE and ENGINE.ready else 0}",
        "# HELP face_active_keys number of active API keys",
        "# TYPE face_active_keys gauge",
        f"face_active_keys {stats.get('active_keys', 0)}",
        "# HELP face_persons number of enrolled persons",
        "# TYPE face_persons gauge",
        f"face_persons {stats.get('persons', 0)}",
        "# HELP face_faces number of stored face embeddings",
        "# TYPE face_faces gauge",
        f"face_faces {stats.get('faces', 0)}",
    ]
    backup = stats.get("backup", {})
    for field in ("pending_uploads", "queue_size", "uploads_ok", "uploads_fail"):
        lines += [f"# TYPE face_backup_{field} gauge", f"face_backup_{field} {backup.get(field, 0)}"]
    return PlainTextResponse("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- bootstrap

START_TS = time.time()


def main():
    import uvicorn
    cfg = load_config()
    uvicorn.run(app, host=str(cfg["listen_host"]), port=int(cfg["listen_port"]),
                workers=1, log_level="info", access_log=False, timeout_keep_alive=30)


if __name__ == "__main__":
    main()