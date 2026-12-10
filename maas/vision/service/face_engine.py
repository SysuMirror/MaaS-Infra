#!/usr/bin/env python3
"""InsightFace wrapper used by the face service.

Open-source stack
-----------------
* **SCRFD-10GF** (`det_10g.onnx`) for face detection.
* **ArcFace ResNet-50 / WebFace600K** (`w600k_r50.onnx`) for 512-d embeddings.
* **ONNX Runtime CPU** execution provider.

Both models come from the open-source InsightFace *buffalo_l* pack (MIT-licensed code;
model weights are published by InsightFace for non-commercial research — check the licence
before commercial deployment).  There is no OpenAI face-recognition library; this is the
industrial open-source equivalent the request refers to.

The class is intentionally stateless per request; ONNX Runtime sessions are thread-safe, so
several worker threads can call :meth:`analyze` concurrently.  ``max_num`` is applied by the
detector, which keeps large group photos bounded.
"""
from __future__ import annotations

import base64
import binascii
import io
import os
import threading
import time

import numpy as np


class FaceError(Exception):
    def __init__(self, code: str, message: str, status: int = 400, details=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = details


def _strip_data_uri(value: str) -> str:
    value = value.strip()
    if value.startswith("data:") and "," in value:
        return value.split(",", 1)[1]
    return value


def decode_b64_image(value: str) -> bytes:
    raw = _strip_data_uri(value)
    try:
        return base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise FaceError("invalid_image", "image_b64 is not valid base64") from exc


class FaceEngine:
    def __init__(self, cfg: dict, log=print):
        self.cfg = cfg
        self.log = log
        self.model_cfg = cfg.get("model", {})
        self.rec_cfg = cfg.get("recognition", {})
        self._app = None
        self._lock = threading.Lock()
        self._loaded_at = None
        self._pad = None
        self._pad_cfg = (cfg.get("liveness") or {}).get("pad") or {}
        self._pad_error = None

    # ------------------------------------------------------------------ lifecycle

    def load(self):
        with self._lock:
            if self._app is not None:
                return
            root = str(self.model_cfg.get("root") or "/home/cloud/maas/vision/service/models-root")
            name = str(self.model_cfg.get("name") or "buffalo_l")
            providers = list(self.model_cfg.get("providers") or ["CPUExecutionProvider"])
            raw_options = self.model_cfg.get("provider_options")
            if isinstance(raw_options, dict):
                provider_options = [dict(raw_options.get(name) or {}) for name in providers]
            elif isinstance(raw_options, list):
                provider_options = [dict(item or {}) for item in raw_options]
                provider_options.extend({} for _ in range(len(providers) - len(provider_options)))
            else:
                provider_options = None
            # Keep ONNX Runtime from oversubscribing the 76-core host when several requests run.
            threads = int(self.model_cfg.get("ort_threads") or 4)
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(var, str(threads))
            t0 = time.time()
            from insightface.app import FaceAnalysis  # heavy import stays out of module import
            import onnxruntime as ort
            opts = ort.SessionOptions()
            # Explicit per-session threads: ORT otherwise uses every core *per session*,
            # and several concurrent inference workers then fight each other (measured:
            # single request ~0.6 s, p95 under 12 concurrent ~5.4 s).
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            app = FaceAnalysis(name=name, root=root,
                               allowed_modules=["detection", "recognition"],
                               providers=providers, provider_options=provider_options,
                               sess_options=opts)
            det = int(self.model_cfg.get("det_size") or 640)
            ctx_id = 0 if providers and str(providers[0]).startswith("CUDA") else -1
            app.prepare(ctx_id=ctx_id, det_size=(det, det))
            # Warm up the sessions so the first real request does not pay graph setup.
            try:
                app.get(np.zeros((480, 640, 3), dtype=np.uint8), max_num=1)
            except Exception as exc:  # noqa: BLE001 - warmup must never block startup
                self.log(f"[face-engine] warmup failed (ignored): {exc!r}")
            self._app = app
            self._loaded_at = time.time()
            active = sorted({p for model in app.models.values()
                             for p in getattr(getattr(model, "session", None), "get_providers", lambda: [])()})
            self.log(f"[face-engine] loaded {name} requested={providers} active={active} "
                     f"det_size={det} in {time.time() - t0:.2f}s")
            self._load_pad(threads)

    def _load_pad(self, threads: int):
        """Load the optional passive anti-spoofing classifier (MiniFASNetV2, 80x80)."""
        if not self._pad_cfg.get("enabled", True):
            return
        path = str(self._pad_cfg.get("model_path")
                   or "/home/cloud/maas/vision/service/models-root/models/minifasnet/minifasnet_v2.onnx")
        if not os.path.exists(path):
            self._pad_error = f"model not found: {path}"
            self.log(f"[face-engine] passive liveness disabled: {self._pad_error}")
            return
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(self._pad_cfg.get("ort_threads") or 1)
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self._pad = ort.InferenceSession(path, sess_options=opts,
                                             providers=["CPUExecutionProvider"])
            self._pad_input = self._pad.get_inputs()[0].name
            # Warm up so the first login does not pay graph setup.
            self._pad.run(None, {self._pad_input: np.zeros((1, 3, 80, 80), dtype=np.float32)})
            self.log(f"[face-engine] passive liveness loaded: {path}")
        except Exception as exc:  # noqa: BLE001
            self._pad = None
            self._pad_error = repr(exc)
            self.log(f"[face-engine] passive liveness failed to load: {exc!r}")

    @property
    def liveness_ready(self) -> bool:
        return self._pad is not None

    def pad_score(self, bgr, bbox) -> dict | None:
        """Return ``{"score": live_probability, "probs": [live, print, replay]}``."""
        if self._pad is None:
            return None
        x1, y1, x2, y2 = [float(v) for v in bbox]
        h, w = bgr.shape[:2]
        side = max(x2 - x1, y2 - y1) * float(self._pad_cfg.get("crop_scale") or 2.7)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        nx1, ny1 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
        nx2, ny2 = min(w, int(cx + side / 2)), min(h, int(cy + side / 2))
        if nx2 - nx1 < 8 or ny2 - ny1 < 8:
            return {"score": 0.0, "probs": [0.0, 0.0, 1.0], "error": "crop_too_small"}
        crop = bgr[ny1:ny2, nx1:nx2]
        size = int(self._pad_cfg.get("input_size") or 80)
        import cv2
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
        x = crop.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        logits = self._pad.run(None, {self._pad_input: x})[0][0].astype(np.float64)
        logits -= logits.max()
        e = np.exp(logits)
        probs = (e / e.sum()).tolist()
        return {"score": round(float(1.0 - probs[1] - probs[2]), 6),
                "probs": [round(float(v), 6) for v in probs]}

    @property
    def ready(self) -> bool:
        return self._app is not None

    @property
    def info(self) -> dict:
        return {
            "ready": self.ready,
            "model": self.model_cfg.get("name", "buffalo_l"),
            "detector": "SCRFD-10GF (det_10g.onnx)",
            "recognizer": "ArcFace ResNet-50 / WebFace600K (w600k_r50.onnx)",
            "embedding_dim": 512,
            "det_size": self.model_cfg.get("det_size", 640),
            "requested_providers": self.model_cfg.get("providers"),
            "active_providers": sorted({p for model in (self._app.models.values() if self._app else [])
                                        for p in getattr(getattr(model, "session", None),
                                                         "get_providers", lambda: [])()}),
            "passive_liveness": {
                "ready": self.liveness_ready,
                "model": "MiniFASNetV2 (80x80)",
                "error": self._pad_error,
            },
            "loaded_at": self._loaded_at,
        }

    # ------------------------------------------------------------------ image handling

    def _decode(self, data: bytes):
        from PIL import Image, ImageOps
        max_side = int(self.cfg.get("limits", {}).get("max_image_side", 4096))
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception as exc:  # noqa: BLE001
            raise FaceError("invalid_image", "cannot decode image (JPEG/PNG/WebP expected)") from exc
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1])
            img = background
        else:
            img = img.convert("RGB")
        if max(img.size) > max_side:
            ratio = max_side / float(max(img.size))
            img = img.resize((max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
                             Image.Resampling.LANCZOS)
        rgb = np.asarray(img, dtype=np.uint8)
        bgr = rgb[:, :, ::-1].copy()
        # Strip EXIF/location metadata by re-encoding.  This is also what gets stored.
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=92, optimize=True)
        return bgr, out.getvalue(), img.size

    @staticmethod
    def _sharpness(bgr, bbox) -> float:
        import cv2
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        h, w = bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        crop = bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # ------------------------------------------------------------------ inference

    def analyze(self, data: bytes, max_faces: int | None = None,
                require_single: bool = False, choose_largest: bool = False) -> dict:
        """Detect faces and compute embeddings.

        Returns ``{"width","height","jpeg","faces":[{bbox,det_score,quality,embedding}]}``.
        ``jpeg`` is the metadata-stripped re-encoding of the input.
        """
        if self._app is None:
            raise FaceError("model_not_ready", "face model is still loading", 503)
        bgr, jpeg, size = self._decode(data)
        limit = max_faces or int(self.rec_cfg.get("max_faces_per_image", 20))
        det_score_min = float(self.rec_cfg.get("min_det_score", 0.5))
        min_px = float(self.rec_cfg.get("min_face_px", 32))
        t0 = time.perf_counter()
        faces = self._app.get(bgr, max_num=int(limit))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        # Drop low-confidence detections, then order by area (largest first).
        kept = []
        for f in faces:
            bbox = [float(v) for v in f.bbox]
            w = max(0.0, bbox[2] - bbox[0])
            h = max(0.0, bbox[3] - bbox[1])
            if float(f.det_score) < det_score_min or min(w, h) < min_px:
                continue
            kept.append((w * h, f, bbox))
        kept.sort(key=lambda item: -item[0])
        if require_single and not kept:
            raise FaceError("no_face", "no usable face detected",
                            details={"det_score_min": det_score_min, "min_face_px": min_px})
        if require_single and len(kept) > 1:
            if choose_largest:
                kept = kept[:1]
            else:
                raise FaceError("multiple_faces",
                                "the image contains more than one face; crop it or set choose_largest=true",
                                400, {"faces": [{"bbox": b, "det_score": float(f.det_score)}
                                                for _, f, b in kept[:10]],
                                      "count": len(kept)})
        out = []
        for _, f, bbox in kept:
            emb = np.asarray(f.normed_embedding, dtype=np.float32)
            item = {
                "bbox": [round(v, 2) for v in bbox],
                "det_score": round(float(f.det_score), 6),
                "quality": round(self._sharpness(bgr, bbox), 2),
                "embedding": emb,
            }
            kps = getattr(f, "kps", None)
            if kps is not None:
                item["kps"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in kps]
            pad = self.pad_score(bgr, bbox)
            if pad is not None:
                item["pad_score"] = pad["score"]
                item["pad_probs"] = pad["probs"]
            out.append(item)
        if require_single and not out:
            raise FaceError("no_face", "no usable face detected",
                            details={"det_score_min": det_score_min, "min_face_px": min_px})
        return {
            "width": size[0], "height": size[1], "jpeg": jpeg,
            "faces": out, "infer_ms": round(latency_ms, 2),
        }

    def embed_one(self, data: bytes, max_faces: int | None = None) -> dict:
        """Convenience helper for verify-by-reference: returns one face's embedding."""
        return self.analyze(data, max_faces=max_faces, require_single=True, choose_largest=True)