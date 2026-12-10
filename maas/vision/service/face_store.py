#!/usr/bin/env python3
"""Face service storage layer.

Design
------
* **Per-API-key isolation is structural**: every person/face row carries ``key_id`` and
  every SQL query filters on it.  Object keys are namespaced ``face/keys/<key_id>/...``.
* **Local disk is the working copy, MinIO is the durable copy.**  ``person.json`` (metadata +
  embeddings) and the sanitized JPEG are written atomically, then queued for upload.  The
  SQLite database is only an index and can be rebuilt from ``person.json`` files.
* **Restart safety**: on boot we optionally restore missing objects from MinIO and then
  re-index every local ``person.json``.  Upload failures are persisted in
  ``backup_state`` and retried by the maintenance thread, so a MinIO outage never loses data.
* **Keys are stored as SHA-256 hashes**; the plaintext is shown exactly once (at approval or
  first retrieval by the applicant).

This module deliberately has no FastAPI/insightface dependency so it can be unit-tested
and used by the ``facectl`` CLI.
"""
from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import json
import os
import queue
import re
import secrets
import shlex
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- errors


class StoreError(Exception):
    """Base error carrying a stable machine-readable code."""

    def __init__(self, code: str, message: str, status: int = 400, details=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.details = details


class NotFound(StoreError):
    def __init__(self, message: str = "not found"):
        super().__init__("not_found", message, 404)


class Conflict(StoreError):
    def __init__(self, message: str, details=None):
        super().__init__("conflict", message, 409, details)


class QuotaExceeded(StoreError):
    def __init__(self, message: str, details=None):
        super().__init__("quota_exceeded", message, 403, details)


class RateLimited(StoreError):
    def __init__(self, retry_after: float):
        super().__init__("rate_limited", "too many requests", 429,
                         {"retry_after_s": round(retry_after, 2)})


# --------------------------------------------------------------------------- helpers


def sha256_hex(value: str | bytes) -> str:
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def iso(ts: float | None) -> str | None:
    if not ts:
        return None
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def bj_date(ts: float | None = None) -> str:
    ts = ts or time.time()
    return (_dt.datetime.fromtimestamp(ts, _dt.timezone.utc)
            + _dt.timedelta(hours=8)).strftime("%Y-%m-%d")


def _atomic_write(path: Path, data: bytes, mode: int = 0o600):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _parse_env_file(path: Path) -> dict:
    """Parse a simple ``export KEY=VALUE`` file without executing it."""
    out: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            try:
                parts = shlex.split(v, comments=False, posix=True)
                out[k.strip()] = parts[0] if parts else ""
            except ValueError:
                out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


# --------------------------------------------------------------------------- rate limiting


class TokenBucket:
    """In-process token bucket.  One instance per (kind, id) in Store.rate_limiter."""

    def __init__(self, rps: float, burst: float):
        self.rps = max(0.01, float(rps))
        self.burst = max(1.0, float(burst))
        self.tokens = self.burst
        self.updated = time.monotonic()
        self.lock = threading.Lock()

    def take(self) -> float | None:
        """Return ``None`` if allowed, else seconds to wait."""
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.burst, self.tokens + (now - self.updated) * self.rps)
            self.updated = now
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return None
            return (1.0 - self.tokens) / self.rps


# --------------------------------------------------------------------------- main store

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=10000;

CREATE TABLE IF NOT EXISTS keys(
    key_id          TEXT PRIMARY KEY,
    key_hash        TEXT NOT NULL UNIQUE,
    key_prefix      TEXT NOT NULL,
    app_name        TEXT NOT NULL,
    contact         TEXT NOT NULL,
    purpose         TEXT,
    scopes          TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'active',
    created_at      REAL NOT NULL,
    expires_at      REAL,
    last_used_at    REAL,
    rate_limit_rps  REAL NOT NULL DEFAULT 10,
    max_persons     INTEGER NOT NULL DEFAULT 1000,
    note            TEXT,
    request_id      TEXT
);

CREATE TABLE IF NOT EXISTS key_requests(
    request_id       TEXT PRIMARY KEY,
    secret_hash      TEXT NOT NULL,
    app_name         TEXT NOT NULL,
    contact          TEXT NOT NULL,
    purpose          TEXT NOT NULL,
    requested_scopes TEXT,
    status           TEXT NOT NULL DEFAULT 'pending',
    created_at       REAL NOT NULL,
    decided_at       REAL,
    decided_by       TEXT,
    note             TEXT,
    key_id           TEXT,
    delivery_secret  TEXT,
    ip               TEXT
);
CREATE INDEX IF NOT EXISTS idx_key_requests_status ON key_requests(status, created_at);

CREATE TABLE IF NOT EXISTS persons(
    person_id   TEXT PRIMARY KEY,
    key_id      TEXT NOT NULL,
    external_id TEXT,
    name        TEXT,
    metadata    TEXT,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    status      TEXT NOT NULL DEFAULT 'active',
    UNIQUE(key_id, external_id)
);
CREATE INDEX IF NOT EXISTS idx_persons_key ON persons(key_id, created_at);

CREATE TABLE IF NOT EXISTS faces(
    face_id    TEXT PRIMARY KEY,
    person_id  TEXT NOT NULL,
    key_id     TEXT NOT NULL,
    embedding  BLOB NOT NULL,
    dim        INTEGER NOT NULL,
    det_score  REAL,
    quality    REAL,
    bbox       TEXT,
    image_key  TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_faces_key ON faces(key_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);

CREATE TABLE IF NOT EXISTS audit(
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    key_id     TEXT,
    action     TEXT NOT NULL,
    status     INTEGER,
    latency_ms REAL,
    ip         TEXT,
    request_id TEXT,
    detail     TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit(ts);
CREATE INDEX IF NOT EXISTS idx_audit_key ON audit(key_id, ts);

CREATE TABLE IF NOT EXISTS idempotency(
    key_id       TEXT NOT NULL,
    idem_key     TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    response     TEXT NOT NULL,
    status       INTEGER NOT NULL,
    created_at   REAL NOT NULL,
    PRIMARY KEY(key_id, idem_key)
);

CREATE TABLE IF NOT EXISTS backup_state(
    path        TEXT PRIMARY KEY,
    object_key  TEXT NOT NULL,
    uploaded_at REAL,
    size        INTEGER,
    updated_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_deletes(
    object_key TEXT PRIMARY KEY,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS liveness_sessions(
    session_id  TEXT PRIMARY KEY,
    key_id      TEXT NOT NULL,
    challenge   TEXT NOT NULL,
    purpose     TEXT,
    created_at  REAL NOT NULL,
    expires_at  REAL NOT NULL,
    used_at     REAL
);
CREATE INDEX IF NOT EXISTS idx_liveness_key ON liveness_sessions(key_id, expires_at);
"""


class FaceStore:
    def __init__(self, cfg: dict, log=print):
        self.cfg = cfg
        self.log = log
        self.data_dir = Path(cfg["data_dir"]).expanduser()
        self.keys_dir = self.data_dir / "keys"
        self.audit_dir = self.data_dir / "audit"
        self.db_path = self.data_dir / "face.db"
        self.admin_key_file = Path(cfg["auth"]["admin_key_file"]).expanduser()
        self.minio_cfg = cfg.get("minio") or {}
        self.prefix = str(self.minio_cfg.get("prefix") or "face").strip("/")
        # Biometric photos are opt-in.  Default: keep only 512-d templates.
        self.store_images = bool((cfg.get("storage") or {}).get("store_face_images", False))
        self._lock = threading.RLock()
        self._db: sqlite3.Connection | None = None
        self._index_cache: dict[str, dict] = {}
        self._bucket_lock = threading.Lock()
        self._buckets: dict[tuple[str, str], TokenBucket] = {}
        self._last_touch: dict[str, float] = {}
        self._minio_cache: dict = {"cli": None, "bucket": None, "at": 0.0, "err": None}
        self._upq: queue.Queue = queue.Queue(maxsize=int(cfg.get("backup", {}).get("queue_max", 10000)))
        self._dirty = False
        self._audit_dirty: set[str] = set()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._started_at = time.time()
        self.stats_counters = {
            "uploads_ok": 0, "uploads_fail": 0, "deletes_ok": 0, "deletes_fail": 0,
            "db_snapshots": 0, "restored_files": 0, "reindexed": 0,
        }

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.keys_dir.mkdir(parents=True, exist_ok=True)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.admin_key_file.parent.mkdir(parents=True, exist_ok=True)

        self.admin_key = self._load_or_create_admin_key()

        # Download the metadata DB before opening it if this is a fresh disk.  The data dir is
        # persistent in this pod, but restore makes the service portable to another pod.
        self._maybe_restore_db()

        self._db = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._db.commit()

        # Apply durable deletes *before* restoring, otherwise a crash between "local files
        # deleted" and "S3 objects deleted" would resurrect the person from the backup.
        self._apply_pending_deletes()
        self._restore_files_if_needed()
        self._reindex_from_local()
        self._rescan_pending()

        self._worker = threading.Thread(target=self._maintenance_loop, name="face-backup", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ lifecycle

    def close(self):
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=5)
        with self._lock:
            if self._db:
                self._db.commit()
                self._db.close()
                self._db = None

    # ------------------------------------------------------------------ admin key

    def _load_or_create_admin_key(self) -> str:
        env_key = os.environ.get("FACE_ADMIN_KEY", "").strip()
        if env_key:
            return env_key
        try:
            if self.admin_key_file.exists():
                key = self.admin_key_file.read_text(encoding="utf-8").strip()
                if key:
                    return key
        except OSError:
            pass
        key = "fa_admin_" + secrets.token_urlsafe(36)
        _atomic_write(self.admin_key_file, (key + "\n").encode(), mode=0o600)
        self.log(f"[face-store] generated admin key at {self.admin_key_file} (mode 600)")
        return key

    def verify_admin(self, supplied: str | None) -> bool:
        if not supplied:
            return False
        return secrets.compare_digest(supplied.strip(), self.admin_key)

    # ------------------------------------------------------------------ minio

    def _minio_credentials(self) -> tuple[str, str, str, str]:
        env = os.environ
        ep = env.get("MINIO_ENDPOINT", "")
        ak = env.get("MINIO_ACCESS_KEY") or env.get("MINIO_AK", "")
        sk = env.get("MINIO_SECRET") or env.get("MINIO_SK", "")
        bucket = env.get("MINIO_BUCKET", "")
        if not (ep and ak and sk and bucket):
            file_vals = _parse_env_file(Path.home() / ".minio.env")
            ep = ep or file_vals.get("MINIO_ENDPOINT", "")
            ak = ak or file_vals.get("MINIO_ACCESS_KEY", file_vals.get("MINIO_AK", ""))
            sk = sk or file_vals.get("MINIO_SECRET", file_vals.get("MINIO_SK", ""))
            bucket = bucket or file_vals.get("MINIO_BUCKET", "")
        # Explicit config values win over everything (never store secrets in config; used in tests).
        ep = self.minio_cfg.get("endpoint") or ep
        ak = self.minio_cfg.get("access_key") or ak
        sk = self.minio_cfg.get("secret_key") or sk
        bucket = self.minio_cfg.get("bucket") or bucket
        return ep, ak, sk, bucket

    def minio_client(self):
        """Return ``(client, bucket)`` or ``(None, None)`` when object storage is unavailable."""
        if not self.minio_cfg.get("enabled", True):
            return None, None
        now = time.time()
        cached = self._minio_cache
        if cached["cli"] is not None:
            return cached["cli"], cached["bucket"]
        if cached["err"] and now - cached["at"] < 60:
            return None, None
        ep, ak, sk, bucket = self._minio_credentials()
        if not (ep and ak and sk and bucket):
            cached.update(at=now, err="no-credentials")
            return None, None
        try:
            from minio import Minio  # imported lazily: tests without minio still work
            import urllib3
            http_client = urllib3.PoolManager(
                timeout=urllib3.Timeout(connect=2.0, read=15.0),
                retries=urllib3.Retry(total=2, backoff_factor=0.3,
                                      status_forcelist=[500, 502, 503, 504]))
            cli = Minio(ep.replace("http://", "").replace("https://", ""),
                        access_key=ak, secret_key=sk, http_client=http_client,
                        secure=ep.startswith("https://"), region="us-east-1")
            if not cli.bucket_exists(bucket):
                cli.make_bucket(bucket)
            cached.update(cli=cli, bucket=bucket, at=now, err=None)
            return cli, bucket
        except Exception as exc:  # noqa: BLE001 - degrade, never crash the API
            cached.update(at=now, cli=None, bucket=None, err=repr(exc))
            self.log(f"[face-store] minio unavailable: {exc!r}")
            return None, None

    def _object_key(self, local_path: Path) -> str:
        rel = local_path.resolve().relative_to(self.data_dir.resolve()).as_posix()
        return f"{self.prefix}/{rel}"

    # ------------------------------------------------------------------ backup plumbing

    def _enqueue_upload(self, local_path: Path, object_key: str | None = None):
        object_key = object_key or self._object_key(local_path)
        try:
            size = local_path.stat().st_size
        except OSError:
            return
        with self._lock:
            self._db.execute(
                """INSERT INTO backup_state(path, object_key, uploaded_at, size, updated_at)
                   VALUES(?,?,?,?,?)
                   ON CONFLICT(path) DO UPDATE SET object_key=excluded.object_key,
                     uploaded_at=NULL, size=excluded.size, updated_at=excluded.updated_at""",
                (str(local_path), object_key, None, size, time.time()))
            self._db.commit()
        try:
            self._upq.put_nowait(("upload", str(local_path), object_key))
        except queue.Full:
            self.log("[face-store] backup queue full; file stays pending in backup_state")

    def _enqueue_delete(self, object_key: str):
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO pending_deletes(object_key, created_at) VALUES(?,?)",
                             (object_key, time.time()))
            self._db.commit()
        try:
            self._upq.put_nowait(("delete", None, object_key))
        except queue.Full:
            self.log("[face-store] delete queue full; object stays pending in pending_deletes")

    def _apply_pending_deletes(self):
        """Synchronously finish deletes left over by a previous process (before restore)."""
        try:
            with self._lock:
                rows = self._db.execute("SELECT object_key FROM pending_deletes").fetchall()
            for row in rows:
                try:
                    self._delete_object(row["object_key"])
                except Exception as exc:  # noqa: BLE001 - keep the row, retry later
                    self.log(f"[face-store] startup delete pending for {row['object_key']}: {exc!r}")
                    break
        except Exception as exc:  # noqa: BLE001
            self.log(f"[face-store] startup delete scan failed: {exc!r}")

    def _put_object(self, local_path: str | Path, object_key: str):
        cli, bucket = self.minio_client()
        if cli is None:
            raise RuntimeError("minio unavailable")
        p = Path(local_path)
        ctype = "application/json" if p.suffix == ".json" else (
            "image/jpeg" if p.suffix in (".jpg", ".jpeg") else "application/octet-stream")
        cli.fput_object(bucket, object_key, str(p), content_type=ctype)
        with self._lock:
            self._db.execute("UPDATE backup_state SET uploaded_at=?, size=?, updated_at=? WHERE path=?",
                             (time.time(), p.stat().st_size, time.time(), str(p)))
            self._db.execute("DELETE FROM pending_deletes WHERE object_key=?", (object_key,))
            self._db.commit()
        self.stats_counters["uploads_ok"] += 1

    def _delete_object(self, object_key: str):
        cli, bucket = self.minio_client()
        if cli is None:
            raise RuntimeError("minio unavailable")
        try:
            cli.remove_object(bucket, object_key)
        except Exception:
            # Object may already be gone; treat that as success.
            try:
                cli.stat_object(bucket, object_key)
                raise
            except Exception:
                pass
        with self._lock:
            self._db.execute("DELETE FROM pending_deletes WHERE object_key=?", (object_key,))
            self._db.commit()
        self.stats_counters["deletes_ok"] += 1

    def _maintenance_loop(self):
        last_snapshot = 0.0
        last_audit = 0.0
        last_rescan = time.time()
        while not self._stop.is_set():
            try:
                op, path, object_key = self._upq.get(timeout=1.0)
            except queue.Empty:
                op = None
            if op == "upload":
                try:
                    self._put_object(path, object_key)
                except Exception as exc:  # noqa: BLE001
                    self.stats_counters["uploads_fail"] += 1
                    self.log(f"[face-store] upload failed {object_key}: {exc!r}")
                    if not self._stop.is_set():
                        time.sleep(1.0)
                        try:
                            self._upq.put_nowait(("upload", path, object_key))
                        except queue.Full:
                            pass
            elif op == "delete":
                try:
                    self._delete_object(object_key)
                except Exception as exc:  # noqa: BLE001
                    self.stats_counters["deletes_fail"] += 1
                    self.log(f"[face-store] delete failed {object_key}: {exc!r}")
                    if not self._stop.is_set():
                        time.sleep(1.0)
                        try:
                            self._upq.put_nowait(("delete", None, object_key))
                        except queue.Full:
                            pass

            now = time.time()
            if now - last_rescan > 30:
                last_rescan = now
                self._rescan_pending()
            if now - last_audit > 5:
                last_audit = now
                self._flush_audit()
            snapshot_s = float(self.cfg.get("backup", {}).get("db_snapshot_s", 300))
            if self._dirty and now - last_snapshot > snapshot_s:
                last_snapshot = now
                try:
                    self.backup_db()
                except Exception as exc:  # noqa: BLE001
                    self.log(f"[face-store] db snapshot failed: {exc!r}")

    def _rescan_pending(self):
        """Requeue objects that are local but not (or no longer) uploaded."""
        try:
            with self._lock:
                rows = self._db.execute(
                    "SELECT path, object_key FROM backup_state WHERE uploaded_at IS NULL").fetchall()
                known = {r["path"] for r in self._db.execute("SELECT path FROM backup_state").fetchall()}
                deletes = [r["object_key"] for r in self._db.execute("SELECT object_key FROM pending_deletes")]
            for row in rows:
                try:
                    self._upq.put_nowait(("upload", row["path"], row["object_key"]))
                except queue.Full:
                    break
            # Files created by an older process (or before backup_state existed).
            for p in self._walk_data_files():
                if str(p) not in known:
                    self._enqueue_upload(p)
            for okey in deletes:
                try:
                    self._upq.put_nowait(("delete", None, okey))
                except queue.Full:
                    break
        except Exception as exc:  # noqa: BLE001
            self.log(f"[face-store] rescan failed: {exc!r}")

    def _walk_data_files(self):
        for path in self.keys_dir.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".jpg", ".jpeg"):
                yield path

    def _flush_audit(self):
        if not self._audit_dirty:
            return
        with self._lock:
            files = list(self._audit_dirty)
            self._audit_dirty.clear()
        for name in files:
            self._enqueue_upload(self.audit_dir / name)

    def backup_db(self):
        """Consistent hot snapshot of SQLite, then queue it for upload."""
        if not self.db_path.exists():
            return
        tmp = self.data_dir / "face.db.snapshot"
        src = sqlite3.connect(str(self.db_path), timeout=30)
        try:
            dst = sqlite3.connect(str(tmp))
            try:
                src.backup(dst)
            finally:
                dst.close()
        finally:
            src.close()
        # Keep the snapshot at a stable key so a fresh pod can find it.
        self._enqueue_upload(tmp, f"{self.prefix}/db/face.db")
        self._dirty = False
        self.stats_counters["db_snapshots"] += 1

    # ------------------------------------------------------------------ restore / reindex

    def _maybe_restore_db(self):
        if self.db_path.exists():
            return
        cli, bucket = self.minio_client()
        if cli is None:
            return
        key = f"{self.prefix}/db/face.db"
        try:
            cli.stat_object(bucket, key)
        except Exception:
            return
        tmp = self.data_dir / "face.db.restore"
        try:
            cli.fget_object(bucket, key, str(tmp))
            os.replace(tmp, self.db_path)
            self.log(f"[face-store] restored metadata db from s3://{bucket}/{key}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"[face-store] db restore failed: {exc!r}")

    def _restore_files_if_needed(self):
        """On an empty data dir, pull all person records/images from MinIO."""
        if not self.minio_cfg.get("restore_on_start", True):
            return
        existing = list(self.keys_dir.rglob("person.json"))
        if existing:
            return
        cli, bucket = self.minio_client()
        if cli is None:
            return
        prefix = f"{self.prefix}/keys/"
        count = 0
        try:
            for obj in cli.list_objects(bucket, prefix=prefix, recursive=True):
                name = obj.object_name
                if not (name.endswith(".json") or name.endswith(".jpg") or name.endswith(".jpeg")):
                    continue
                rel = name[len(self.prefix) + 1:]
                dst = self.data_dir / rel
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".restore")
                cli.fget_object(bucket, name, str(tmp))
                os.replace(tmp, dst)
                count += 1
            if count:
                self.log(f"[face-store] restored {count} objects from s3://{bucket}/{prefix}")
                self.stats_counters["restored_files"] += count
        except Exception as exc:  # noqa: BLE001
            self.log(f"[face-store] file restore failed: {exc!r}")

    def _reindex_from_local(self):
        """Make SQLite agree with person.json files (the source of truth)."""
        n = 0
        for path in self.keys_dir.rglob("person.json"):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                person = doc["person"]
                faces = doc.get("faces") or []
                key_id = person["key_id"]
                if key_id not in str(path):
                    # Never trust a record filed under another key's directory.
                    self.log(f"[face-store] skip misplaced person.json {path}")
                    continue
                with self._lock:
                    self._db.execute(
                        """INSERT INTO persons(person_id,key_id,external_id,name,metadata,created_at,updated_at,status)
                           VALUES(?,?,?,?,?,?,?,?)
                           ON CONFLICT(person_id) DO UPDATE SET external_id=excluded.external_id,
                             name=excluded.name, metadata=excluded.metadata, updated_at=excluded.updated_at""",
                        (person["person_id"], key_id, person.get("external_id"), person.get("name"),
                         json.dumps(person.get("metadata") or {}, ensure_ascii=False),
                         float(person.get("created_at") or time.time()),
                         float(person.get("updated_at") or time.time()), person.get("status", "active")))
                    self._db.execute("DELETE FROM faces WHERE person_id=?", (person["person_id"],))
                    for face in faces:
                        emb = base64.b64decode(face["embedding_b64"])
                        self._db.execute(
                            """INSERT OR REPLACE INTO faces(face_id,person_id,key_id,embedding,dim,det_score,
                               quality,bbox,image_key,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                            (face["face_id"], person["person_id"], key_id, emb, int(face.get("dim") or 512),
                             face.get("det_score"), face.get("quality"),
                             json.dumps(face.get("bbox") or []), face.get("image_key"),
                             float(face.get("created_at") or time.time())))
                    self._db.commit()
                n += 1
            except Exception as exc:  # noqa: BLE001
                self.log(f"[face-store] cannot reindex {path}: {exc!r}")
        if n:
            self._invalidate_all()
            self.stats_counters["reindexed"] = n
            self.log(f"[face-store] reindexed {n} persons from local files")

    # ------------------------------------------------------------------ key management

    def _key_public(self, row: sqlite3.Row | dict) -> dict:
        d = dict(row)
        d.pop("key_hash", None)
        d.pop("delivery_secret", None)
        d["scopes"] = d.get("scopes", "").split(",") if isinstance(d.get("scopes"), str) else d.get("scopes")
        d["created_at"] = iso(d.get("created_at"))
        d["expires_at"] = iso(d.get("expires_at"))
        d["last_used_at"] = iso(d.get("last_used_at"))
        return d

    def create_key_request(self, app_name: str, contact: str, purpose: str,
                           requested_scopes: list[str] | None, ip: str | None) -> dict:
        request_id = "req_" + secrets.token_hex(12)
        secret = "reqsec_" + secrets.token_urlsafe(32)
        scopes = ",".join(requested_scopes or ["read", "write"])
        now = time.time()
        with self._lock:
            self._db.execute(
                """INSERT INTO key_requests(request_id,secret_hash,app_name,contact,purpose,
                   requested_scopes,status,created_at,ip) VALUES(?,?,?,?,?,?,'pending',?,?)""",
                (request_id, sha256_hex(secret), app_name, contact, purpose, scopes, now, ip))
            self._db.commit()
            self._dirty = True
        out = {
            "request_id": request_id,
            "request_secret": secret,
            "status": "pending",
            "created_at": iso(now),
            "next_step": ("Give request_id to the service operator for approval. "
                          "Then POST /face/v1/keys/apply/{request_id}/retrieve with "
                          "{\"request_secret\": \"...\"} to receive the API key exactly once."),
        }
        auto = bool(self.cfg.get("api_keys", {}).get("auto_approve", False))
        if auto:
            approved = self.approve_request(request_id, scopes=["read", "write"], decided_by="auto")
            out.update(status="approved", api_key=approved["api_key"], key_id=approved["key_id"],
                       expires_at=approved["expires_at"], auto_approved=True)
        return out

    def get_key_request(self, request_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM key_requests WHERE request_id=?", (request_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d.pop("secret_hash", None)
        d.pop("delivery_secret", None)
        d["created_at"] = iso(d.get("created_at"))
        d["decided_at"] = iso(d.get("decided_at"))
        return d

    def approve_request(self, request_id: str, scopes: list[str] | None = None,
                        rate_limit_rps: float | None = None, max_persons: int | None = None,
                        expires_days: int | None = None, note: str | None = None,
                        decided_by: str = "admin") -> dict:
        now = time.time()
        with self._lock:
            req = self._db.execute("SELECT * FROM key_requests WHERE request_id=?", (request_id,)).fetchone()
            if not req:
                raise NotFound("application not found")
            if req["status"] == "rejected":
                raise Conflict("application was rejected")
            if req["status"] == "approved" and req["key_id"]:
                # Idempotent approval: issue a fresh key only if the old one was not delivered?
                # Safer: refuse, so a leaked admin response cannot mint duplicate keys silently.
                raise Conflict("application already approved", {"key_id": req["key_id"]})

            key_cfg = self.cfg.get("api_keys", {})
            final_scopes = scopes or (req["requested_scopes"] or "read,write").split(",")
            final_scopes = [s for s in final_scopes if s in ("read", "write")] or ["read", "write"]
            rps = float(rate_limit_rps if rate_limit_rps is not None
                        else key_cfg.get("default_rate_limit_rps", 10))
            maxp = int(max_persons if max_persons is not None
                       else key_cfg.get("default_max_persons", 1000))
            days = int(expires_days if expires_days is not None
                       else key_cfg.get("default_expires_days", 365))
            expires_at = now + days * 86400 if days > 0 else None

            key_id = "key_" + secrets.token_hex(10)
            raw_key = "face_sk_" + secrets.token_urlsafe(32)
            key_hash = sha256_hex(raw_key)
            key_prefix = raw_key[:16] + "..." + raw_key[-4:]
            self._db.execute(
                """INSERT INTO keys(key_id,key_hash,key_prefix,app_name,contact,purpose,scopes,status,
                   created_at,expires_at,rate_limit_rps,max_persons,note,request_id)
                   VALUES(?,?,?,?,?,?,?,'active',?,?,?,?,?,?)""",
                (key_id, key_hash, key_prefix, req["app_name"], req["contact"], req["purpose"],
                 ",".join(final_scopes), now, expires_at, rps, maxp, note, request_id))
            self._db.execute(
                """UPDATE key_requests SET status='approved', decided_at=?, decided_by=?,
                   note=?, key_id=?, delivery_secret=? WHERE request_id=?""",
                (now, decided_by, note, key_id, raw_key, request_id))
            self._db.commit()
            self._dirty = True
        self.audit(None, "key.approve", 200, detail={"key_id": key_id, "request_id": request_id,
                                                    "scopes": final_scopes})
        return {
            "key_id": key_id,
            "api_key": raw_key,
            "key_prefix": key_prefix,
            "app_name": req["app_name"],
            "scopes": final_scopes,
            "rate_limit_rps": rps,
            "max_persons": maxp,
            "expires_at": iso(expires_at),
            "note": "The API key is shown only once. Store it in the applicant's secret manager.",
        }

    def reject_request(self, request_id: str, note: str | None = None, decided_by: str = "admin") -> dict:
        now = time.time()
        with self._lock:
            req = self._db.execute("SELECT * FROM key_requests WHERE request_id=?", (request_id,)).fetchone()
            if not req:
                raise NotFound("application not found")
            if req["status"] == "approved":
                raise Conflict("application already approved")
            self._db.execute(
                "UPDATE key_requests SET status='rejected', decided_at=?, decided_by=?, note=? WHERE request_id=?",
                (now, decided_by, note, request_id))
            self._db.commit()
        self.audit(None, "key.reject", 200, detail={"request_id": request_id})
        return {"request_id": request_id, "status": "rejected"}

    def retrieve_key(self, request_id: str, request_secret: str) -> dict:
        with self._lock:
            req = self._db.execute("SELECT * FROM key_requests WHERE request_id=?", (request_id,)).fetchone()
            if not req or not secrets.compare_digest(req["secret_hash"], sha256_hex(request_secret)):
                raise NotFound("application not found or secret mismatch")
            if req["status"] == "rejected":
                raise StoreError("rejected", "application was rejected", 403)
            if req["status"] != "approved":
                return {"status": "pending", "request_id": request_id,
                        "message": "Waiting for operator approval."}
            if not req["delivery_secret"]:
                raise StoreError("already_delivered",
                                 "API key was already delivered; contact the operator for rotation", 410)
            raw_key = req["delivery_secret"]
            key_row = self._db.execute("SELECT * FROM keys WHERE key_id=?", (req["key_id"],)).fetchone()
            self._db.execute("UPDATE key_requests SET delivery_secret=NULL WHERE request_id=?", (request_id,))
            self._db.commit()
        self.audit(key_row["key_id"], "key.retrieve", 200, detail={"request_id": request_id})
        return {
            "status": "approved",
            "key_id": req["key_id"],
            "api_key": raw_key,
            "app_name": req["app_name"],
            "scopes": (key_row["scopes"] or "").split(",") if key_row else [],
            "expires_at": iso(key_row["expires_at"] if key_row else None),
            "warning": "This key is shown only once. Never put it in git, logs, or browser code.",
        }

    def list_key_requests(self, status: str | None = None, limit: int = 100) -> list[dict]:
        q = "SELECT * FROM key_requests"
        args: list = []
        if status:
            q += " WHERE status=?"
            args.append(status)
        q += " ORDER BY created_at DESC LIMIT ?"
        args.append(max(1, min(int(limit), 500)))
        with self._lock:
            rows = self._db.execute(q, args).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d.pop("secret_hash", None)
            d.pop("delivery_secret", None)
            d["created_at"] = iso(d.get("created_at"))
            d["decided_at"] = iso(d.get("decided_at"))
            out.append(d)
        return out

    def list_keys(self, include_revoked: bool = False, limit: int = 200) -> list[dict]:
        q = "SELECT * FROM keys"
        if not include_revoked:
            q += " WHERE status='active'"
        q += " ORDER BY created_at DESC LIMIT ?"
        with self._lock:
            rows = self._db.execute(q, (max(1, min(int(limit), 1000)),)).fetchall()
        return [self._key_public(r) for r in rows]

    def revoke_key(self, key_id: str, reason: str | None = None) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM keys WHERE key_id=?", (key_id,)).fetchone()
            if not row:
                raise NotFound("key not found")
            self._db.execute("UPDATE keys SET status='revoked', note=? WHERE key_id=?",
                             ((reason or row["note"] or "")[:500], key_id))
            self._db.commit()
        self.audit(key_id, "key.revoke", 200, detail={"reason": reason})
        return {"key_id": key_id, "status": "revoked"}

    def update_key(self, key_id: str, scopes: list[str] | None = None,
                   rate_limit_rps: float | None = None, max_persons: int | None = None,
                   expires_days: int | None = None, note: str | None = None) -> dict:
        """Adjust a live key's scopes/quota/limit without rotating the secret."""
        now = time.time()
        sets: list[str] = []
        args: list = []
        if scopes is not None:
            final = [s for s in scopes if s in ("read", "write")]
            if not final:
                raise StoreError("invalid_field", "scopes must contain read and/or write")
            sets.append("scopes=?")
            args.append(",".join(sorted(set(final))))
        if rate_limit_rps is not None:
            if not (0.1 <= float(rate_limit_rps) <= 1000):
                raise StoreError("invalid_field", "rate_limit_rps must be between 0.1 and 1000")
            sets.append("rate_limit_rps=?")
            args.append(float(rate_limit_rps))
        if max_persons is not None:
            if not (1 <= int(max_persons) <= 10_000_000):
                raise StoreError("invalid_field", "max_persons must be between 1 and 10000000")
            sets.append("max_persons=?")
            args.append(int(max_persons))
        if expires_days is not None:
            if not (0 <= int(expires_days) <= 3650):
                raise StoreError("invalid_field", "expires_days must be between 0 and 3650")
            sets.append("expires_at=?")
            args.append(now + int(expires_days) * 86400 if int(expires_days) > 0 else None)
        if note is not None:
            sets.append("note=?")
            args.append(str(note)[:500])
        if not sets:
            raise StoreError("invalid_field", "nothing to update")
        with self._lock:
            row = self._db.execute("SELECT * FROM keys WHERE key_id=?", (key_id,)).fetchone()
            if not row:
                raise NotFound("key not found")
            used = self._db.execute(
                "SELECT COUNT(*) c FROM persons WHERE key_id=? AND status='active'",
                (key_id,)).fetchone()["c"]
            if max_persons is not None and int(max_persons) < used:
                raise StoreError("invalid_field",
                                 f"max_persons ({max_persons}) is below current usage ({used})",
                                 details={"used": used})
            self._db.execute(f"UPDATE keys SET {', '.join(sets)} WHERE key_id=?", (*args, key_id))
            self._db.commit()
            row = self._db.execute("SELECT * FROM keys WHERE key_id=?", (key_id,)).fetchone()
        with self._bucket_lock:
            self._buckets.pop(("key", key_id), None)   # pick up the new rate immediately
        self.audit(key_id, "key.update", 200,
                   detail={"scopes": scopes, "rate_limit_rps": rate_limit_rps,
                           "max_persons": max_persons, "expires_days": expires_days})
        return self._key_public(row)

    def authenticate(self, raw_key: str, scope: str | None = None) -> dict:
        if not raw_key or not raw_key.startswith("face_sk_"):
            raise StoreError("invalid_api_key", "missing or malformed API key", 401)
        h = sha256_hex(raw_key)
        with self._lock:
            row = self._db.execute("SELECT * FROM keys WHERE key_hash=?", (h,)).fetchone()
        if not row or not secrets.compare_digest(row["key_hash"], h):
            raise StoreError("invalid_api_key", "invalid API key", 401)
        if row["status"] != "active":
            raise StoreError("key_revoked", "API key is revoked", 401)
        if row["expires_at"] and float(row["expires_at"]) < time.time():
            raise StoreError("key_expired", "API key has expired", 401)
        scopes = (row["scopes"] or "").split(",")
        if scope and scope not in scopes:
            raise StoreError("insufficient_scope", f"key lacks scope '{scope}'", 403,
                             {"required": scope, "granted": scopes})
        wait = self._bucket_for(("key", row["key_id"]), float(row["rate_limit_rps"] or 10)).take()
        if wait is not None:
            raise RateLimited(wait)
        now = time.time()
        if now - self._last_touch.get(row["key_id"], 0) > 60:
            self._last_touch[row["key_id"]] = now
            with self._lock:
                self._db.execute("UPDATE keys SET last_used_at=? WHERE key_id=?", (now, row["key_id"]))
                self._db.commit()
        return self._key_public(row)

    # ------------------------------------------------------------------ idempotency

    def idem_get(self, key_id: str, idem_key: str, request_hash: str) -> tuple[int, dict] | None:
        if not idem_key:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM idempotency WHERE key_id=? AND idem_key=?", (key_id, idem_key)).fetchone()
        if not row:
            return None
        if not secrets.compare_digest(row["request_hash"], request_hash):
            raise Conflict("Idempotency-Key was already used with a different request body")
        return int(row["status"]), json.loads(row["response"])

    def idem_put(self, key_id: str, idem_key: str, request_hash: str, status: int, response: dict):
        if not idem_key:
            return
        with self._lock:
            self._db.execute(
                """INSERT OR REPLACE INTO idempotency(key_id,idem_key,request_hash,response,status,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (key_id, idem_key, request_hash, json.dumps(response, ensure_ascii=False), status, time.time()))
            self._db.execute("DELETE FROM idempotency WHERE created_at < ?", (time.time() - 7 * 86400,))
            self._db.commit()

    def rate_limit_ip(self, ip: str, rps: float, burst: float):
        wait = self._bucket_for(("ip", ip or "unknown"), rps, burst).take()
        if wait is not None:
            raise RateLimited(wait)

    def _bucket_for(self, ident: tuple[str, str], rps: float, burst: float | None = None) -> TokenBucket:
        with self._bucket_lock:
            bucket = self._buckets.get(ident)
            if bucket is None or bucket.rps != max(0.01, float(rps)):
                bucket = TokenBucket(rps, burst if burst is not None else max(2.0, min(rps * 2, 8.0)))
                self._buckets[ident] = bucket
            if len(self._buckets) > 10000:  # bound memory: drop idle buckets
                for k in list(self._buckets)[:2000]:
                    if self._buckets[k].tokens >= self._buckets[k].burst:
                        self._buckets.pop(k, None)
            return bucket

    # ------------------------------------------------------------------ persons

    def _key_limit(self, key: dict):
        with self._lock:
            n = self._db.execute("SELECT COUNT(*) c FROM persons WHERE key_id=? AND status='active'",
                                 (key["key_id"],)).fetchone()["c"]
        maxp = int(key.get("max_persons") or 0)
        if maxp and n >= maxp:
            raise QuotaExceeded(f"person quota exceeded ({maxp})", {"max_persons": maxp, "used": n})

    def _person_public(self, row: sqlite3.Row | dict, faces: list | None = None) -> dict:
        d = dict(row)
        d["metadata"] = json.loads(d.get("metadata") or "{}")
        d["created_at"] = iso(d.get("created_at"))
        d["updated_at"] = iso(d.get("updated_at"))
        if faces is not None:
            d["faces"] = faces
        return d

    def _face_public(self, row: sqlite3.Row | dict, include_embedding: bool = False) -> dict:
        d = dict(row)
        d.pop("embedding", None)
        d["bbox"] = json.loads(d.get("bbox") or "[]")
        d["created_at"] = iso(d.get("created_at"))
        if include_embedding:
            d["embedding_b64"] = base64.b64encode(row["embedding"]).decode("ascii")
        return d

    def add_person(self, key: dict, external_id: str | None, name: str | None,
                   metadata: dict | None, faces: list[dict]) -> dict:
        """Create a person with 1..N faces.  ``faces`` items contain an already-encoded JPEG."""
        if not faces:
            raise StoreError("no_faces", "at least one face image is required")
        max_faces = int(self.cfg.get("limits", {}).get("max_faces_per_person", 10))
        if len(faces) > max_faces:
            raise StoreError("too_many_faces", f"at most {max_faces} face images per person")
        self._key_limit(key)
        person_id = "per_" + secrets.token_hex(12)
        now = time.time()
        try:
            with self._lock:
                self._db.execute(
                    """INSERT INTO persons(person_id,key_id,external_id,name,metadata,created_at,updated_at,status)
                       VALUES(?,?,?,?,?,?,?,'active')""",
                    (person_id, key["key_id"], external_id, name,
                     json.dumps(metadata or {}, ensure_ascii=False), now, now))
                face_rows = []
                for item in faces:
                    face_id = "fac_" + secrets.token_hex(12)
                    emb = np.asarray(item["embedding"], dtype=np.float32)
                    row = {
                        "face_id": face_id, "person_id": person_id, "key_id": key["key_id"],
                        "embedding": emb.tobytes(), "dim": int(emb.size),
                        "det_score": float(item.get("det_score") or 0.0),
                        "quality": float(item.get("quality") or 0.0),
                        "bbox": json.dumps([round(float(x), 2) for x in item.get("bbox") or []]),
                        "image_key": (f"keys/{key['key_id']}/persons/{person_id}/faces/{face_id}.jpg"
                                  if self.store_images else None),
                        "created_at": now,
                    }
                    self._db.execute(
                        """INSERT INTO faces(face_id,person_id,key_id,embedding,dim,det_score,quality,
                           bbox,image_key,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (row["face_id"], row["person_id"], row["key_id"], row["embedding"], row["dim"],
                         row["det_score"], row["quality"], row["bbox"], row["image_key"], row["created_at"]))
                    face_rows.append({**row, "embedding_b64": base64.b64encode(row["embedding"]).decode("ascii")})
                self._db.commit()
        except sqlite3.IntegrityError as exc:
            raise Conflict("external_id already exists for this API key",
                           {"external_id": external_id}) from exc

        # Persist the manifest (templates only by default), then queue the durable copy.
        # Raw photos are written only when storage.store_face_images is explicitly enabled.
        if self.store_images:
            for face_row, item in zip(face_rows, faces):
                img_path = self.data_dir / face_row["image_key"]
                _atomic_write(img_path, item["image"], mode=0o600)
                self._enqueue_upload(img_path)
        doc = {
            "schema": 2 if not self.store_images else 1,
            "person": {
                "person_id": person_id, "key_id": key["key_id"], "external_id": external_id,
                "name": name, "metadata": metadata or {}, "created_at": now, "updated_at": now,
                "status": "active",
            },
            "faces": [{k: face_row[k] for k in
                       ("face_id", "embedding_b64", "dim", "det_score", "quality", "bbox",
                        "image_key", "created_at") if k != "image_key" or face_row[k]}
                      for face_row in face_rows],
            "privacy": {"photos_stored": bool(self.store_images)},
        }
        manifest = self.keys_dir / key["key_id"] / "persons" / person_id / "person.json"
        _atomic_write(manifest, _json_bytes(doc))
        self._enqueue_upload(manifest)
        self._dirty = True
        self._invalidate(key["key_id"])
        self.audit(key["key_id"], "person.create", 200,
                   detail={"person_id": person_id, "faces": len(face_rows),
                           "external_id": external_id})
        with self._lock:
            row = self._db.execute("SELECT * FROM persons WHERE person_id=?", (person_id,)).fetchone()
            face_public = [self._face_public(f) for f in
                           self._db.execute("SELECT * FROM faces WHERE person_id=? ORDER BY created_at",
                                            (person_id,)).fetchall()]
        return self._person_public(row, face_public)

    def add_faces(self, key: dict, person_id: str, faces: list[dict]) -> dict:
        max_faces = int(self.cfg.get("limits", {}).get("max_faces_per_person", 10))
        with self._lock:
            person = self._db.execute("SELECT * FROM persons WHERE person_id=? AND key_id=?",
                                      (person_id, key["key_id"])).fetchone()
            if not person:
                raise NotFound("person not found")
            current = [self._face_public(r) for r in self._db.execute(
                "SELECT * FROM faces WHERE person_id=? ORDER BY created_at", (person_id,)).fetchall()]
        if len(current) + len(faces) > max_faces:
            raise QuotaExceeded(f"at most {max_faces} face images per person",
                                {"current": len(current), "max_faces": max_faces})
        now = time.time()
        new_rows = []
        for item in faces:
            face_id = "fac_" + secrets.token_hex(12)
            emb = np.asarray(item["embedding"], dtype=np.float32)
            row = {
                "face_id": face_id, "person_id": person_id, "key_id": key["key_id"],
                "embedding": emb.tobytes(), "dim": int(emb.size),
                "det_score": float(item.get("det_score") or 0.0),
                "quality": float(item.get("quality") or 0.0),
                "bbox": json.dumps([round(float(x), 2) for x in item.get("bbox") or []]),
                "image_key": (f"keys/{key['key_id']}/persons/{person_id}/faces/{face_id}.jpg"
                                  if self.store_images else None),
                "created_at": now,
            }
            with self._lock:
                self._db.execute(
                    """INSERT INTO faces(face_id,person_id,key_id,embedding,dim,det_score,quality,
                       bbox,image_key,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (row["face_id"], row["person_id"], row["key_id"], row["embedding"], row["dim"],
                     row["det_score"], row["quality"], row["bbox"], row["image_key"], row["created_at"]))
                self._db.execute("UPDATE persons SET updated_at=? WHERE person_id=?", (now, person_id))
                self._db.commit()
            if self.store_images:
                img_path = self.data_dir / row["image_key"]
                _atomic_write(img_path, item["image"], mode=0o600)
                self._enqueue_upload(img_path)
            new_rows.append(row)
        # Rewrite the manifest with the complete face set.
        with self._lock:
            all_faces = self._db.execute("SELECT * FROM faces WHERE person_id=? ORDER BY created_at",
                                         (person_id,)).fetchall()
            person_row = self._db.execute("SELECT * FROM persons WHERE person_id=?", (person_id,)).fetchone()
        doc = {
            "schema": 2 if not self.store_images else 1,
            "person": {
                "person_id": person_id, "key_id": key["key_id"],
                "external_id": person_row["external_id"], "name": person_row["name"],
                "metadata": json.loads(person_row["metadata"] or "{}"),
                "created_at": person_row["created_at"], "updated_at": now, "status": "active",
            },
            "faces": [{"face_id": f["face_id"],
                       "embedding_b64": base64.b64encode(f["embedding"]).decode("ascii"),
                       "dim": f["dim"], "det_score": f["det_score"], "quality": f["quality"],
                       "bbox": json.loads(f["bbox"] or "[]"),
                       **({"image_key": f["image_key"]} if f["image_key"] else {}),
                       "created_at": f["created_at"]} for f in all_faces],
            "privacy": {"photos_stored": bool(self.store_images)},
        }
        manifest = self.keys_dir / key["key_id"] / "persons" / person_id / "person.json"
        _atomic_write(manifest, _json_bytes(doc))
        self._enqueue_upload(manifest)
        self._dirty = True
        self._invalidate(key["key_id"])
        self.audit(key["key_id"], "person.add_faces", 200,
                   detail={"person_id": person_id, "faces_added": len(new_rows)})
        return {"person_id": person_id, "face_ids": [r["face_id"] for r in new_rows],
                "face_count": len(all_faces), "updated_at": iso(now)}

    def delete_face(self, key: dict, person_id: str, face_id: str) -> dict:
        """Delete one template.  The last remaining face deletes the empty person."""
        with self._lock:
            person = self._db.execute("SELECT * FROM persons WHERE person_id=? AND key_id=?",
                                      (person_id, key["key_id"])).fetchone()
            face = self._db.execute(
                "SELECT * FROM faces WHERE face_id=? AND person_id=? AND key_id=?",
                (face_id, person_id, key["key_id"])).fetchone()
            if not person or not face:
                raise NotFound("face not found")
            self._db.execute("DELETE FROM faces WHERE face_id=?", (face_id,))
            now = time.time()
            self._db.execute("UPDATE persons SET updated_at=? WHERE person_id=?", (now, person_id))
            self._db.commit()
            remaining = self._db.execute(
                "SELECT * FROM faces WHERE person_id=? ORDER BY created_at",
                (person_id,)).fetchall()

        if face["image_key"]:
            img_path = self.data_dir / face["image_key"]
            try:
                img_path.unlink()
            except OSError:
                pass
            self._enqueue_delete(f"{self.prefix}/{face['image_key']}")
            with self._lock:
                self._db.execute("DELETE FROM backup_state WHERE path=?", (str(img_path),))
                self._db.commit()

        if not remaining:
            result = self.delete_person(key, person_id)
            return {"person_id": person_id, "face_id": face_id, "deleted": True,
                    "person_deleted": True, "face_count": 0,
                    "faces_deleted_with_person": result.get("faces_deleted", 0)}

        # Rewrite the manifest with the remaining templates.
        doc = {
            "schema": 2 if not self.store_images else 1,
            "person": {
                "person_id": person_id, "key_id": key["key_id"],
                "external_id": person["external_id"], "name": person["name"],
                "metadata": json.loads(person["metadata"] or "{}"),
                "created_at": person["created_at"], "updated_at": now, "status": "active",
            },
            "faces": [{"face_id": f["face_id"],
                       "embedding_b64": base64.b64encode(f["embedding"]).decode("ascii"),
                       "dim": f["dim"], "det_score": f["det_score"], "quality": f["quality"],
                       "bbox": json.loads(f["bbox"] or "[]"),
                       **({"image_key": f["image_key"]} if f["image_key"] else {}),
                       "created_at": f["created_at"]} for f in remaining],
            "privacy": {"photos_stored": bool(self.store_images)},
        }
        manifest = self.keys_dir / key["key_id"] / "persons" / person_id / "person.json"
        _atomic_write(manifest, _json_bytes(doc))
        self._enqueue_upload(manifest)
        self._dirty = True
        self._invalidate(key["key_id"])
        self.audit(key["key_id"], "person.face.delete", 200,
                   detail={"person_id": person_id, "face_id": face_id,
                           "face_count": len(remaining)})
        return {"person_id": person_id, "face_id": face_id, "deleted": True,
                "person_deleted": False, "face_count": len(remaining)}

    def get_person(self, key: dict, person_id: str) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM persons WHERE person_id=? AND key_id=?",
                                   (person_id, key["key_id"])).fetchone()
            if not row:
                raise NotFound("person not found")
            faces = [self._face_public(f) for f in self._db.execute(
                "SELECT * FROM faces WHERE person_id=? ORDER BY created_at", (person_id,)).fetchall()]
        return self._person_public(row, faces)

    def find_person(self, key: dict, person_id: str | None = None,
                    external_id: str | None = None) -> dict:
        with self._lock:
            if person_id:
                row = self._db.execute("SELECT * FROM persons WHERE person_id=? AND key_id=?",
                                       (person_id, key["key_id"])).fetchone()
            elif external_id is not None:
                row = self._db.execute("SELECT * FROM persons WHERE external_id=? AND key_id=?",
                                       (external_id, key["key_id"])).fetchone()
            else:
                raise StoreError("bad_request", "person_id or external_id is required")
            if not row:
                raise NotFound("person not found")
            faces = [self._face_public(f) for f in self._db.execute(
                "SELECT * FROM faces WHERE person_id=? ORDER BY created_at", (row["person_id"],)).fetchall()]
        return self._person_public(row, faces)

    def list_persons(self, key: dict, q: str | None = None, limit: int = 50, offset: int = 0) -> dict:
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        where = "WHERE key_id=? AND status='active'"
        args: list = [key["key_id"]]
        if q:
            where += " AND (name LIKE ? OR external_id LIKE ?)"
            args += [f"%{q}%", f"%{q}%"]
        with self._lock:
            total = self._db.execute(f"SELECT COUNT(*) c FROM persons {where}", args).fetchone()["c"]
            rows = self._db.execute(
                f"SELECT * FROM persons {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                args + [limit, offset]).fetchall()
            out = []
            for row in rows:
                cnt = self._db.execute("SELECT COUNT(*) c FROM faces WHERE person_id=?",
                                       (row["person_id"],)).fetchone()["c"]
                d = self._person_public(row)
                d["face_count"] = cnt
                out.append(d)
        return {"persons": out, "total": total, "limit": limit, "offset": offset}

    def delete_person(self, key: dict, person_id: str) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM persons WHERE person_id=? AND key_id=?",
                                   (person_id, key["key_id"])).fetchone()
            if not row:
                raise NotFound("person not found")
            faces = self._db.execute("SELECT * FROM faces WHERE person_id=?", (person_id,)).fetchall()
            self._db.execute("DELETE FROM faces WHERE person_id=?", (person_id,))
            self._db.execute("DELETE FROM persons WHERE person_id=?", (person_id,))
            self._db.commit()
        # Local files first, then durable copies.
        pdir = self.keys_dir / key["key_id"] / "persons" / person_id
        if pdir.exists():
            for p in sorted(pdir.rglob("*"), reverse=True):
                try:
                    if p.is_file():
                        p.unlink()
                    elif p.is_dir():
                        p.rmdir()
                except OSError:
                    pass
            try:
                pdir.rmdir()
            except OSError:
                pass
        for face in faces:
            if face["image_key"]:
                self._enqueue_delete(f"{self.prefix}/{face['image_key']}")
        self._enqueue_delete(f"{self.prefix}/keys/{key['key_id']}/persons/{person_id}/person.json")
        with self._lock:
            for face in faces:
                if face["image_key"]:
                    self._db.execute("DELETE FROM backup_state WHERE path=?",
                                     (str(self.data_dir / face["image_key"]),))
            self._db.execute("DELETE FROM backup_state WHERE path=?",
                             (str(self.data_dir / "keys" / key["key_id"] / "persons" / person_id
                                  / "person.json"),))
            self._db.commit()
        self._dirty = True
        self._invalidate(key["key_id"])
        self.audit(key["key_id"], "person.delete", 200, detail={"person_id": person_id})
        return {"person_id": person_id, "deleted": True, "faces_deleted": len(faces)}

    def get_face_image_path(self, key: dict, person_id: str, face_id: str) -> Path:
        with self._lock:
            row = self._db.execute(
                "SELECT image_key FROM faces WHERE face_id=? AND person_id=? AND key_id=?",
                (face_id, person_id, key["key_id"])).fetchone()
        if not row or not row["image_key"]:
            raise StoreError("image_not_stored",
                             "this service stores embeddings only; raw photos are not retained", 404)
        path = (self.data_dir / row["image_key"]).resolve()
        if not str(path).startswith(str(self.data_dir.resolve())):
            raise NotFound("face not found")
        if not path.exists():
            raise NotFound("face image is not available locally")
        return path

    # ------------------------------------------------------------------ search

    def _invalidate(self, key_id: str):
        with self._lock:
            self._index_cache.pop(key_id, None)

    def _invalidate_all(self):
        with self._lock:
            self._index_cache.clear()

    def _index(self, key_id: str) -> dict:
        with self._lock:
            idx = self._index_cache.get(key_id)
            if idx is not None:
                return idx
            rows = self._db.execute(
                """SELECT f.face_id, f.person_id, f.embedding, f.dim, p.external_id, p.name,
                          p.metadata, p.status
                   FROM faces f JOIN persons p ON p.person_id=f.person_id
                   WHERE f.key_id=? AND p.status='active'""", (key_id,)).fetchall()
            if rows:
                dim = int(rows[0]["dim"])
                matrix = np.empty((len(rows), dim), dtype=np.float32)
                person_ids: list[str] = []
                face_ids: list[str] = []
                people: dict[str, dict] = {}
                for i, row in enumerate(rows):
                    vec = np.frombuffer(row["embedding"], dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    matrix[i] = vec / norm if norm else vec
                    person_ids.append(row["person_id"])
                    face_ids.append(row["face_id"])
                    people[row["person_id"]] = {
                        "person_id": row["person_id"], "external_id": row["external_id"],
                        "name": row["name"], "metadata": json.loads(row["metadata"] or "{}"),
                    }
            else:
                matrix = np.zeros((0, 512), dtype=np.float32)
                person_ids, face_ids, people = [], [], {}
            idx = {"matrix": matrix, "person_ids": person_ids, "face_ids": face_ids,
                   "people": people, "built_at": time.time()}
            self._index_cache[key_id] = idx
            return idx

    def search(self, key: dict, queries: list[np.ndarray], threshold: float,
               top_k: int = 1) -> list[list[dict]]:
        """Cosine search restricted to this API key.  Returns one ranked list per query."""
        idx = self._index(key["key_id"])
        matrix = idx["matrix"]
        out: list[list[dict]] = []
        if matrix.size == 0:
            return [[] for _ in queries]
        for query in queries:
            q = np.asarray(query, dtype=np.float32)
            norm = float(np.linalg.norm(q))
            if norm:
                q = q / norm
            sims = matrix @ q
            best: dict[str, tuple[float, int]] = {}
            # argpartition is faster but this loop is also needed to collapse multiple faces per
            # person; n is small for a per-key namespace and it keeps the code exact.
            order = np.argsort(-sims)
            for i in order:
                pid = idx["person_ids"][int(i)]
                if pid not in best:
                    best[pid] = (float(sims[int(i)]), int(i))
                if len(best) >= max(1, int(top_k)):
                    break
            ranked = []
            for pid, (score, pos) in sorted(best.items(), key=lambda kv: -kv[1][0]):
                if score < threshold:
                    continue
                ranked.append({
                    "score": round(score, 6),
                    "person": idx["people"][pid],
                    "face_id": idx["face_ids"][pos],
                })
            out.append(ranked)
        return out

    def verify(self, key: dict, person_id: str, query: np.ndarray, threshold: float) -> dict:
        idx = self._index(key["key_id"])
        rows = [i for i, pid in enumerate(idx["person_ids"]) if pid == person_id]
        if not rows:
            raise NotFound("person not found")
        q = np.asarray(query, dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm:
            q = q / norm
        sims = idx["matrix"][rows] @ q
        best_i = rows[int(np.argmax(sims))]
        score = float(np.max(sims))
        people = idx["people"].get(person_id, {"person_id": person_id})
        return {
            "match": score >= threshold,
            "score": round(score, 6),
            "threshold": threshold,
            "person": people,
            "face_id": idx["face_ids"][best_i],
        }

    # ------------------------------------------------------------------ audit / stats

    def audit(self, key_id: str | None, action: str, status: int | None = None,
              latency_ms: float | None = None, ip: str | None = None,
              request_id: str | None = None, detail: dict | None = None):
        now = time.time()
        line = {
            "ts": iso(now), "key_id": key_id, "action": action, "status": status,
            "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
            "ip": ip, "request_id": request_id, "detail": detail or {},
        }
        try:
            with self._lock:
                self._db.execute(
                    "INSERT INTO audit(ts,key_id,action,status,latency_ms,ip,request_id,detail) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (now, key_id, action, status, latency_ms, ip, request_id,
                     json.dumps(detail or {}, ensure_ascii=False)))
                self._db.execute("DELETE FROM audit WHERE ts < ?", (now - 90 * 86400,))
                self._db.commit()
        except Exception as exc:  # noqa: BLE001
            self.log(f"[face-store] audit db write failed: {exc!r}")
        name = f"audit-{bj_date(now)}.jsonl"
        try:
            with open(self.audit_dir / name, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            with self._lock:
                self._audit_dirty.add(name)
        except OSError as exc:
            self.log(f"[face-store] audit file write failed: {exc!r}")

    def audit_rows(self, key_id: str | None = None, limit: int = 100) -> list[dict]:
        q = "SELECT * FROM audit"
        args: list = []
        if key_id:
            q += " WHERE key_id=?"
            args.append(key_id)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 1000)))
        with self._lock:
            rows = self._db.execute(q, args).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ liveness sessions

    def create_liveness_session(self, key: dict, purpose: str | None = None) -> dict:
        lc = self.cfg.get("liveness") or {}
        if not lc.get("enabled", True):
            raise StoreError("liveness_disabled", "liveness checking is disabled", 503)
        challenges = [c for c in (lc.get("challenges") or
                                  ["turn_left", "turn_right", "look_up", "look_down"])]
        challenge = secrets.choice(challenges)
        session_id = "live_" + secrets.token_hex(12)
        now = time.time()
        ttl = int(lc.get("session_ttl_s", 120))
        with self._lock:
            self._db.execute(
                "INSERT INTO liveness_sessions(session_id,key_id,challenge,purpose,created_at,expires_at) "
                "VALUES(?,?,?,?,?,?)",
                (session_id, key["key_id"], challenge, purpose, now, now + ttl))
            self._db.execute("DELETE FROM liveness_sessions WHERE expires_at < ?", (now - 86400,))
            self._db.commit()
        self.audit(key["key_id"], "liveness.session", 200,
                   detail={"session_id": session_id, "challenge": challenge, "purpose": purpose})
        return {
            "session_id": session_id,
            "challenge": challenge,
            "purpose": purpose,
            "expires_at": iso(now + ttl),
            "expires_in_s": ttl,
            "min_frames": int(lc.get("min_frames", 3)),
            "max_frames": int(lc.get("max_frames", 8)),
        }

    def consume_liveness_session(self, key: dict, session_id: str,
                                 purpose: str | None = None) -> dict:
        now = time.time()
        with self._lock:
            row = self._db.execute("SELECT * FROM liveness_sessions WHERE session_id=?",
                                   (session_id,)).fetchone()
            if not row or row["key_id"] != key["key_id"]:
                raise NotFound("liveness session not found")
            if row["used_at"]:
                raise Conflict("liveness session already used; request a new one")
            if float(row["expires_at"]) < now:
                raise StoreError("session_expired", "liveness session expired; request a new one", 400)
            if purpose and row["purpose"] and row["purpose"] != purpose:
                raise StoreError("wrong_purpose",
                                 f"this session is for '{row['purpose']}', not '{purpose}'", 400)
            self._db.execute("UPDATE liveness_sessions SET used_at=? WHERE session_id=?", (now, session_id))
            self._db.commit()
        return dict(row)

    def key_usage(self, key_id: str) -> dict:
        with self._lock:
            persons = self._db.execute(
                "SELECT COUNT(*) c FROM persons WHERE key_id=? AND status='active'", (key_id,)).fetchone()["c"]
            faces = self._db.execute("SELECT COUNT(*) c FROM faces WHERE key_id=?", (key_id,)).fetchone()["c"]
            row = self._db.execute("SELECT * FROM keys WHERE key_id=?", (key_id,)).fetchone()
            last = self._db.execute(
                "SELECT MAX(ts) t FROM audit WHERE key_id=?", (key_id,)).fetchone()["t"]
        return {"persons": persons, "faces": faces, "max_persons": row["max_persons"] if row else None,
                "rate_limit_rps": row["rate_limit_rps"] if row else None,
                "last_activity_at": iso(last)}

    def stats(self) -> dict:
        with self._lock:
            keys = self._db.execute("SELECT COUNT(*) c FROM keys WHERE status='active'").fetchone()["c"]
            pending = self._db.execute("SELECT COUNT(*) c FROM key_requests WHERE status='pending'").fetchone()["c"]
            persons = self._db.execute("SELECT COUNT(*) c FROM persons WHERE status='active'").fetchone()["c"]
            faces = self._db.execute("SELECT COUNT(*) c FROM faces").fetchone()["c"]
            per_key = self._db.execute(
                """SELECT p.key_id, COUNT(DISTINCT p.person_id) persons, COUNT(f.face_id) faces
                   FROM persons p LEFT JOIN faces f ON f.person_id=p.person_id
                   WHERE p.status='active' GROUP BY p.key_id ORDER BY persons DESC LIMIT 20""").fetchall()
            pending_up = self._db.execute(
                "SELECT COUNT(*) c FROM backup_state WHERE uploaded_at IS NULL").fetchone()["c"]
            pending_del = self._db.execute("SELECT COUNT(*) c FROM pending_deletes").fetchone()["c"]
        cli, bucket = self.minio_client()
        return {
            "uptime_s": int(time.time() - self._started_at),
            "active_keys": keys,
            "pending_requests": pending,
            "persons": persons,
            "faces": faces,
            "per_key": [dict(r) for r in per_key],
            "backup": {
                "minio_ok": cli is not None,
                "bucket": bucket,
                "prefix": self.prefix,
                "pending_uploads": pending_up,
                "pending_deletes": pending_del,
                "queue_size": self._upq.qsize(),
                **self.stats_counters,
            },
        }