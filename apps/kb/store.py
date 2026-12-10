"""个人知识库（RAG）存储与检索模块：<uid>/.kb/<doc>.json。"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np


KB_MAX_CHARS = 1_200_000
KB_CHUNK = 700
KB_OVERLAP = 120


def chunk_text(text: str, chunk_size: int = KB_CHUNK, overlap: int = KB_OVERLAP) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text or "").strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 2 <= chunk_size:
            cur = (cur + "\n\n" + p).strip()
            continue
        if cur:
            chunks.append(cur)
        if len(p) <= chunk_size:
            cur = p
        else:
            step = max(1, chunk_size - overlap)
            for j in range(0, len(p), step):
                part = p[j:j + chunk_size].strip()
                if part:
                    chunks.append(part)
            cur = ""
    if cur:
        chunks.append(cur)
    return chunks


class KnowledgeBaseStore:
    def __init__(
        self,
        get_cfg: Callable[[], dict[str, Any]],
        ws_dir_fn: Callable[[str], Path],
        ws_path_fn: Callable[[str, str], Path],
        fetch_fn: Callable[[str, int], dict[str, Any]],
        doc_extract_mod: Any,
        dbg_fn: Callable[..., None],
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        rerank_fn: Callable[[str, list[str]], list[float] | None] | None = None,
    ) -> None:
        self._get_cfg = get_cfg
        self._ws_dir = ws_dir_fn
        self._ws_path = ws_path_fn
        self._fetch = fetch_fn
        self._doc_extract = doc_extract_mod
        self._dbg = dbg_fn
        self._embed_override = embed_fn
        self._rerank_override = rerank_fn
        self.lock = threading.Lock()

    def kb_root(self, uid: str) -> Path:
        d = self._ws_dir(uid) / ".kb"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self._embed_override is not None:
            return self._embed_override(texts)
        cfg = self._get_cfg()
        out: list[list[float]] = []
        url = str(cfg.get("embed_url") or "")
        if not url:
            raise ValueError("嵌入服务未配置")
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            body = json.dumps({"model": cfg.get("embed_model") or "bge-m3", "input": batch}).encode()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=float(cfg.get("embed_timeout_s") or 30)) as r:
                data = json.loads(r.read().decode())
            rows = data.get("data") or []
            rows.sort(key=lambda x: x.get("index", 0))
            out.extend([list(map(float, x.get("embedding") or [])) for x in rows])
        if len(out) != len(texts):
            raise ValueError("嵌入服务返回的数量不对")
        return out

    def doc_text_from_bytes(self, data: bytes, name: str) -> str:
        ext = (name.rsplit(".", 1)[-1] or "").lower()
        fmt = {
            "pdf": "pdf", "docx": "docx", "xlsx": "xlsx", "xls": "xls", "csv": "csv",
            "md": "text", "markdown": "text", "txt": "text", "json": "text", "py": "text",
            "js": "text", "ts": "text", "html": "html", "htm": "html", "rtf": "rtf",
        }.get(ext)
        if fmt and self._doc_extract is not None:
            try:
                d = self._doc_extract.extract_text(data, fmt, name, self._get_cfg().get("documents") or {})
                return str(d.get("text") or "")
            except Exception:
                if fmt != "text":
                    raise
        return data.decode("utf-8", "replace")

    def add(
        self,
        uid: str,
        name: str = "",
        text: str | None = None,
        path: str | None = None,
        url: str | None = None,
    ) -> dict[str, Any]:
        source = ""
        if path:
            f = self._ws_path(uid, path)
            if not f.is_file():
                raise ValueError("知识库文件不存在")
            text = self.doc_text_from_bytes(f.read_bytes(), f.name)
            source = path
            name = name or f.name
        elif url:
            d = self._fetch(url, KB_MAX_CHARS)
            text = str(d.get("text") or "")
            source = url
            name = name or str(d.get("title") or url)
        text = str(text or "").strip()
        if not text:
            raise ValueError("知识库内容为空")
        text = text[:KB_MAX_CHARS]
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("切块后没有内容")
        if len(chunks) > 400:
            chunks = chunks[:400]
        vecs = self.embed_texts(chunks)
        name = (name or f"资料-{time.strftime('%m%d-%H%M%S')}")[:120]
        doc_id = "d" + hashlib.sha256((uid + name + source + str(time.time())).encode()).hexdigest()[:12]
        payload = {
            "id": doc_id, "name": name, "source": source or "(粘贴文本)", "created": time.time(),
            "chars": len(text), "chunks": [{"text": c, "vec": v} for c, v in zip(chunks, vecs)],
        }
        f = self.kb_root(uid) / f"{doc_id}.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)
        return {"id": doc_id, "name": name, "source": payload["source"], "chunks": len(chunks), "chars": len(text)}

    def docs(self, uid: str) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.kb_root(uid).glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def list(self, uid: str) -> dict[str, Any]:
        docs = self.docs(uid)
        return {
            "count": len(docs),
            "chunks": sum(len(d.get("chunks") or []) for d in docs),
            "docs": [{
                "id": d.get("id"), "name": d.get("name"), "source": d.get("source"),
                "chunks": len(d.get("chunks") or []), "chars": d.get("chars"),
                "created": d.get("created"),
            } for d in docs],
        }

    def delete(self, uid: str, doc_id: str) -> dict[str, Any]:
        doc_id = re.sub(r"[^A-Za-z0-9_.-]", "", str(doc_id or ""))
        f = self.kb_root(uid) / f"{doc_id}.json"
        if f.exists():
            f.unlink()
        return {"ok": True, "id": doc_id}

    def rerank(self, query: str, docs: list[str]) -> list[float] | None:
        if self._rerank_override is not None:
            return self._rerank_override(query, docs)
        cfg = self._get_cfg()
        url = str(cfg.get("rerank_url") or "")
        if not url or not docs:
            return None
        try:
            body = json.dumps({"model": "bge-reranker-v2-m3", "query": query, "documents": docs}).encode()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=float(cfg.get("rerank_timeout_s") or 30)) as r:
                data = json.loads(r.read().decode())
            rows = sorted(data.get("results") or [], key=lambda x: x.get("index", 0))
            return [float(x.get("relevance_score") or 0) for x in rows]
        except Exception as e:  # noqa: BLE001
            self._dbg(f"kb rerank failed: {e!r}")
            return None

    def search(self, uid: str, q: str, k: int = 6, rerank: bool = True) -> dict[str, Any]:
        q = str(q or "").strip()
        if not q:
            raise ValueError("检索词为空")
        docs = self.docs(uid)
        if not docs:
            return {"query": q, "results": [], "note": "知识库还是空的，先用 kb_add 加资料"}
        qv = np.array(self.embed_texts([q])[0], dtype=np.float32)
        qn = float(np.linalg.norm(qv)) or 1.0
        cand = []
        for d in docs:
            for c in d.get("chunks") or []:
                v = np.array(c.get("vec") or [], dtype=np.float32)
                if not v.size:
                    continue
                cos = float(np.dot(qv, v) / (qn * (float(np.linalg.norm(v)) or 1.0)))
                cand.append({
                    "text": c.get("text") or "", "name": d.get("name"),
                    "source": d.get("source"), "cos": cos,
                })
        cand.sort(key=lambda x: x["cos"], reverse=True)
        top = cand[:40]
        scores = self.rerank(q, [c["text"] for c in top]) if rerank else None
        if scores is not None and len(scores) == len(top):
            for c, s in zip(top, scores):
                c["rerank"] = s
            top.sort(key=lambda x: (x.get("rerank", 0), x["cos"]), reverse=True)
        for c in top:
            c["score"] = c.get("rerank", c["cos"])
            c["text"] = c["text"][:1200]
        lim = max(1, min(int(k or 6), 20))
        return {"query": q, "count": len(top[:lim]), "results": top[:lim], "reranked": scores is not None}
