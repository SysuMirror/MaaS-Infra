"""Long-context RAG engine: incremental embeddings, reranker, sessions, and prompt assembly.

Extracted from rag-proxy/rag_proxy.py.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from typing import Callable

import numpy as np

from infra.rag.chunking import (
    Chunk,
    Turn,
    Unit,
    chunk_messages as _chunk_messages_default,
    classify,
    parse_turns,
    trim_at_line_tail,
)
from infra.rag.window_guard import (
    count_margin,
    est_prompt_tokens,
    est_tokens,
    http_json,
    image_allowance,
    message_text,
    sha1,
)


class Session:
    def __init__(self, key: str, engine: "ContextEngine | None" = None):
        self.key = key
        self._engine = engine
        self.lock = threading.RLock()
        self.created = self.updated = time.time()
        self.chunks: list[Chunk] = []
        self.hashes: set[str] = set()
        self.vectors: dict[str, np.ndarray] = {}
        self.stable_block: str | None = None
        self.stable_chunks: list[Chunk] = []
        self.stable_detail: dict | None = None
        self.stable_block_query = ""
        self.stable_block_at = 0.0
        self.assemblies = 0
        self.count_hashes: list[str] = []
        self.count_total = 0
        self.hist_hashes: list[str] = []

    def reset(self):
        """同一会话键下的历史对不上：清空检索状态，两段对话绝不互相污染。"""
        self.chunks, self.hashes, self.vectors = [], set(), {}
        self.stable_block, self.stable_block_query, self.stable_block_at = None, "", 0.0
        self.stable_chunks = []
        self.stable_detail = None
        self.count_hashes, self.count_total = [], 0
        self.hist_hashes = []
        self.created = time.time()

    def ingest(self, messages: list) -> list[Chunk]:
        """把新出现的内容分块并排队嵌入；返回本次新增的块。"""
        eng = self._engine
        cfg = eng._get_cfg() if eng is not None else {"chars_per_token": 2.5, "chunk_tokens": 768, "chunk_overlap_tokens": 128}
        chunks = eng._chunk_messages(messages) if eng is not None else _chunk_messages_default(messages, cfg)
        fresh = []
        for c in chunks:
            if c.hash in self.hashes:
                continue
            self.hashes.add(c.hash)
            c.idx = len(self.chunks)
            self.chunks.append(c)
            fresh.append(c)
        if fresh and (cfg.get("retrieve_mode") or "vector").lower() != "rerank":
            if eng is not None:
                eng.enqueue_embed(fresh)
        return fresh

    def refresh_vectors(self):
        eng = self._engine
        if eng is None:
            return
        with eng.emb_lock:
            for c in self.chunks:
                if c.hash not in self.vectors and c.hash in eng.emb_cache:
                    self.vectors[c.hash] = eng.emb_cache[c.hash]


def session_key(headers, body: dict) -> str:
    h = headers.get("X-Strata-Session") or headers.get("x-strata-session")
    if h:
        return "hdr:" + h.strip()[:128]
    msgs = body.get("messages") or []
    system = body.get("system") or ""
    if isinstance(system, list):
        system = " ".join(b.get("text", "") for b in system if isinstance(b, dict))
    first_user = ""
    for m in msgs:
        if m.get("role") == "user":
            first_user = message_text(m)
            break
    return "auto:" + sha1(str(system) + "\x00" + first_user)[:16]


def cosine_matrix(sess: Session, query_vec: np.ndarray) -> list[tuple[Chunk, float]]:
    out = []
    qn = np.linalg.norm(query_vec) + 1e-9
    for c in sess.chunks:
        v = sess.vectors.get(c.hash)
        if v is None:
            continue
        out.append((c, float(np.dot(v, query_vec) / (np.linalg.norm(v) * qn + 1e-9))))
    return out


def bound_query(text: str, cfg: dict) -> str:
    limit = int(cfg.get("query_max_tokens", 2048))
    if est_tokens(text, cfg) <= limit:
        return text
    keep = int(limit * cfg["chars_per_token"])
    return text[: keep // 4] + "\n...\n" + text[-(keep * 3 // 4):]


def query_text(messages: list, cfg: dict) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return bound_query(message_text(m), cfg)
    return bound_query(message_text(messages[-1]), cfg) if messages else ""


def recent_window(
    messages: list,
    turns: list[Turn],
    budget_tokens: int,
    cfg: dict,
) -> tuple[list, set[int], set[int], int, dict[int, str]]:
    """从后往前按整回合收集逐字保留的消息，返回 (消息, 保留的回合号, 保留的消息序号, token 数, trimmed_kept)。"""
    def cost_of(units: list[Unit]) -> int:
        return sum(est_tokens(u.text, cfg) + 8 for u in units)

    picked: list[Unit] = []
    turns_kept: set[int] = set()
    total = 0
    for t in reversed(turns):
        units = t.units
        cost = cost_of(units)
        if picked and total + cost > budget_tokens:
            break
        if cost > budget_tokens:
            units = list(t.units)
            room = budget_tokens
            keep: set[int] = set()
            for k in sorted(range(len(units)), key=lambda k: est_tokens(units[k].text, cfg)):
                c = est_tokens(units[k].text, cfg) + 8
                if c <= room:
                    room -= c
                    keep.add(k)
            for k in sorted(range(len(units)), key=lambda k: est_tokens(units[k].text, cfg)):
                if k in keep or room <= 512:
                    continue
                u = units[k]
                txt = trim_at_line_tail(u.text, max(1024, int(room * cfg["chars_per_token"])))
                if est_tokens(txt, cfg) + 8 <= room:
                    units[k] = Unit(u.msg_idx, u.turn, u.kind, u.role, u.name, txt, trimmed=True)
                    room -= est_tokens(txt, cfg) + 8
                    keep.add(k)
            if not keep:
                u = units[-1]
                txt = trim_at_line_tail(u.text, max(512, int(budget_tokens * cfg["chars_per_token"])))
                units = [Unit(u.msg_idx, u.turn, u.kind, u.role, u.name, txt, trimmed=True)]
            else:
                units = [u for k, u in enumerate(units) if k in keep]
        turns_kept.add(t.idx)
        picked.extend(units)
        total += cost_of(units)
    picked.reverse()
    trimmed_kept: dict[int, str] = {}
    for u in picked:
        if getattr(u, "trimmed", False):
            prev = trimmed_kept.get(u.msg_idx)
            trimmed_kept[u.msg_idx] = (prev + "\n" + u.text) if prev else u.text
    msgs_kept = {u.msg_idx for u in picked}
    out = [
        dict(messages[u.msg_idx], content=u.text) if u.trimmed else messages[u.msg_idx]
        for u in picked
    ]
    return out, turns_kept, msgs_kept, total, trimmed_kept


def role_weight(role: str) -> float:
    return {"user": 1.0, "assistant": 0.8, "tool": 0.4, "system": 0.5}.get(role, 0.5)


def render_block(chosen: list[Chunk]) -> str:
    """按原始先后顺序渲染检索块，每换一条回合打一行结构标签。"""
    if not chosen:
        return ""
    parts = ["[Earlier conversation excerpts retrieved for the current question]"]
    last_turn = None
    for c in sorted(chosen, key=lambda x: (x.turn, x.idx, x.part)):
        if c.turn != last_turn:
            parts.append(
                f"--- turn {c.turn} · {c.turn_label} ---"
                if c.turn_label
                else f"--- turn {c.turn} ---"
            )
            last_turn = c.turn
        tag = f" part {c.part + 1}/{c.n_parts}" if c.n_parts > 1 else ""
        parts.append(f"[{c.role}{tag}]\n{c.text}")
    return "\n\n".join(parts)


def expand_context(
    chosen: list[Chunk],
    sess: Session,
    budget_tokens: int,
    used: int,
    cfg: dict,
) -> list[Chunk]:
    """结构补全：补齐选中块所在回合或同消息分段/紧邻分段/回合锚点。"""
    ratio = float(cfg.get("context_expand_ratio", 0.25))
    expand_budget = min(int(budget_tokens * ratio), budget_tokens - used)
    if expand_budget <= 0:
        return []
    by_turn: dict[int, list[Chunk]] = {}
    for c in sess.chunks:
        by_turn.setdefault(c.turn, []).append(c)
    have = {c.idx for c in chosen}
    added: list[Chunk] = []
    spent = 0
    for c in list(chosen):
        siblings = by_turn.get(c.turn) or []
        if len(siblings) < 2:
            continue
        whole = [s for s in siblings if s.idx not in have]
        cost = sum(est_tokens(s.text, cfg) + 24 for s in whole)
        if cost and spent + cost <= expand_budget:
            chosen.extend(whole)
            have.update(s.idx for s in whole)
            added.extend(whole)
            spent += cost
            continue
        anchor = siblings[0]
        for s in siblings:
            if s.idx in have:
                continue
            same_msg = s.msg_idx == c.msg_idx
            near = abs(s.idx - c.idx) <= 1
            is_anchor = s is anchor
            if not (same_msg or near or is_anchor):
                continue
            t = est_tokens(s.text, cfg) + 24
            if spent + t > expand_budget:
                continue
            chosen.append(s)
            have.add(s.idx)
            added.append(s)
            spent += t
    return added


def _stride_sample(items: list, k: int) -> list:
    n = len(items)
    if n <= k or k <= 0:
        return items
    step = n / float(k)
    return [items[int(i * step)] for i in range(k)]


def _query_terms(query: str) -> list[str]:
    q = (query or "").lower()
    terms = re.findall(r"[a-z0-9_\-]{2,}", q)
    for run in re.findall(r"[\u4e00-\u9fff]+", q):
        if len(run) == 1:
            terms.append(run)
        for i in range(len(run) - 1):
            terms.append(run[i:i + 2])
    seen, out = set(), []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:32]


def _lexical_top(chunks: list, query: str, k: int) -> list:
    terms = _query_terms(query)
    if not terms or k <= 0:
        return []
    scored = []
    for c in chunks:
        low = c.text.lower()
        hits = 0
        for t in terms:
            hits += low.count(t)
        if hits:
            scored.append((c, hits / (1.0 + len(low) / 400.0)))
    if not scored:
        return []
    scored.sort(key=lambda x: -x[1])
    return [c for c, _ in scored[:k]]


def _split_segments(text: str, max_chars: int) -> list[str]:
    out: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if len(line) <= max_chars:
            out.append(line)
            continue
        cur = ""
        for part in re.split(r"(?<=[。！？!?;；.])", line):
            if not part:
                continue
            if len(cur) + len(part) <= max_chars:
                cur += part
                continue
            if cur:
                out.append(cur)
                cur = ""
            while len(part) > max_chars:
                out.append(part[:max_chars])
                part = part[max_chars:]
            cur = part
        if cur:
            out.append(cur)
    return out[:24]


def _chunk_in_recent(
    c: Chunk,
    recent_turns: set[int],
    recent_msg_idx: set[int],
    trimmed_kept: dict[int, str] | None,
) -> bool:
    if trimmed_kept and c.msg_idx in trimmed_kept:
        return c.text in trimmed_kept[c.msg_idx]
    return c.msg_idx in recent_msg_idx


class ContextEngine:
    """Stateful RAG engine managing incremental embedding cache, rerank cache, sessions, and assembly."""

    def __init__(
        self,
        get_cfg: Callable[[], dict],
        counters: dict,
        log_fn: Callable = lambda *a: None,
        dbg_fn: Callable = lambda *a: None,
        lane_window_fn: Callable[[str | None], int] | None = None,
        count_tokens_fn: Callable | None = None,
        chunk_messages_fn: Callable | None = None,
        build_memory_block_fn: Callable | None = None,
        http_json_fn: Callable = http_json,
        session_cls: type | None = None,
    ):
        self._get_cfg = get_cfg
        self._counters = counters
        self._log = log_fn
        self._dbg = dbg_fn
        self._lane_window = lane_window_fn or (lambda up=None: int(self._get_cfg()["max_context"]))
        self._count_tokens = count_tokens_fn or (lambda *a, **kw: None)
        self._chunk_messages = chunk_messages_fn or (lambda msgs: _chunk_messages_default(msgs, self._get_cfg()))
        self._build_memory_block_hook = build_memory_block_fn
        self._http_json = http_json_fn
        self._session_cls = session_cls or Session

        self.emb_cache: dict[str, np.ndarray] = {}
        self.emb_dim: int = 0
        self.emb_lock = threading.Lock()
        self.emb_queue: "queue.Queue[str]" = queue.Queue()
        self.emb_seen: set[str] = set()
        self.emb_texts: dict[str, str] = {}

        self.rerank_cache: dict[str, tuple[float, list[float]]] = {}
        self.rerank_lock = threading.Lock()

        self.sessions: dict[str, Session] = {}
        self.sessions_lock = threading.Lock()

    def embed_texts(self, texts: list[str]) -> list[np.ndarray] | None:
        cfg = self._get_cfg()
        try:
            r = self._http_json(
                cfg["embed_url"],
                {"input": texts, "model": cfg["embed_model"]},
                cfg["embed_timeout_s"],
            )
            data = sorted(r["data"], key=lambda d: d["index"])
            return [np.asarray(d["embedding"], dtype=np.float32) for d in data]
        except Exception as e:
            self._dbg("embed failed:", e)
            return None

    def embedding_worker(self):
        backoff = 1.0
        while True:
            cfg = self._get_cfg()
            batch: list[tuple[str, str]] = []
            try:
                h = self.emb_queue.get(timeout=1.0)
                batch.append((h, self.emb_texts.get(h, "")))
                while len(batch) < cfg["embed_batch"]:
                    try:
                        h2 = self.emb_queue.get_nowait()
                        batch.append((h2, self.emb_texts.get(h2, "")))
                    except queue.Empty:
                        break
            except queue.Empty:
                continue
            batch = [(h, t) for h, t in batch if t]
            if not batch:
                continue
            texts = [t for _, t in batch]
            vecs = self.embed_texts(texts)
            if vecs is None:
                self._counters["embed_errors"] += 1
                time.sleep(min(backoff, 30.0))
                backoff = min(backoff * 2, 30.0)
                for h, _ in batch:
                    self.emb_queue.put(h)
                continue
            backoff = 1.0
            with self.emb_lock:
                for (h, _), v in zip(batch, vecs):
                    self.emb_cache[h] = v
                    self.emb_dim = len(v)
            self._counters["embeds_done"] += len(batch)
            for h, _ in batch:
                self.emb_texts.pop(h, None)

    def enqueue_embed(self, chunks: list[Chunk]):
        with self.emb_lock:
            for c in chunks:
                if c.hash in self.emb_cache or c.hash in self.emb_seen:
                    continue
                self.emb_seen.add(c.hash)
                self.emb_texts[c.hash] = c.text
                self.emb_queue.put(c.hash)
                self._counters["embeds_queued"] += 1

    def rerank(self, query: str, docs: list[str]) -> list[float] | None:
        cfg = self._get_cfg()
        key = sha1(query + "\x00" + "\x00".join(docs))
        with self.rerank_lock:
            hit = self.rerank_cache.get(key)
            if hit and time.time() - hit[0] < cfg["rerank_cache_ttl_s"]:
                self._counters["rerank_cache_hits"] += 1
                return hit[1]
        try:
            r = self._http_json(
                cfg["rerank_url"],
                {"query": query, "documents": docs},
                cfg["rerank_timeout_s"],
            )
            scores = [0.0] * len(docs)
            for item in r.get("results", []):
                i = int(item["index"])
                if 0 <= i < len(docs):
                    scores[i] = float(item["relevance_score"])
        except Exception as e:
            self._dbg("rerank failed:", e)
            return None
        self._counters["rerank_calls"] += 1
        with self.rerank_lock:
            if len(self.rerank_cache) > 512:
                self.rerank_cache.clear()
            self.rerank_cache[key] = (time.time(), scores)
        return scores

    def get_session(self, key: str) -> Session:
        cfg = self._get_cfg()
        now = time.time()
        with self.sessions_lock:
            if len(self.sessions) >= cfg["max_sessions"] or (self.sessions and not self.sessions.get(key)):
                for k in [k for k, s in self.sessions.items() if now - s.updated > cfg["session_ttl_s"]]:
                    self.sessions.pop(k, None)
                while len(self.sessions) >= cfg["max_sessions"]:
                    oldest = min(self.sessions, key=lambda k: self.sessions[k].updated)
                    self.sessions.pop(oldest, None)
            s = self.sessions.get(key)
            if s is None:
                s = self._session_cls(key) if self._session_cls is not Session else Session(key, engine=self)
                if getattr(s, "_engine", None) is None:
                    s._engine = self
                self.sessions[key] = s
            s.updated = now
            return s

    def build_memory_block_rerank(
        self,
        sess: Session,
        query: str,
        budget_tokens: int,
        recent_turns: set[int],
        recent_msg_idx: set[int],
        trimmed_kept: dict[int, str] | None = None,
    ):
        cfg = self._get_cfg()
        t0 = time.time()
        pool = [
            c for c in sess.chunks
            if not _chunk_in_recent(c, recent_turns, recent_msg_idx, trimmed_kept)
        ]
        if not pool:
            return "", 0, 0.0, [], {}

        topn = int(cfg.get("lexical_top_n", 300))
        cands = _lexical_top(pool, query, topn)
        prefilter = "lexical"
        if len(cands) < topn:
            seen = {id(c) for c in cands}
            for c in _stride_sample(pool, topn * 3):
                if len(cands) >= topn:
                    break
                if id(c) not in seen:
                    seen.add(id(c))
                    cands.append(c)
            prefilter = "lexical+stride" if len(cands) > 0 else "stride"

        seg_chars = int(cfg.get("rerank_segment_chars", 200))
        segs, owners = [], []
        for c in cands:
            for s in _split_segments(c.text, seg_chars):
                segs.append(s)
                owners.append(c)
        if not segs:
            return "", 0, 0.0, [], {}
        cap = int(cfg.get("rerank_max_segments", 1600))
        if len(segs) > cap:
            keep = _stride_sample(list(range(len(segs))), cap)
            segs = [segs[i] for i in keep]
            owners = [owners[i] for i in keep]

        scores = self.rerank(query, segs)
        if scores is None:
            self._counters["degraded"] += 1
            self._dbg("rerank unavailable - degrading to recent window only")
            return "", 0, 0.0, [], {}
        best: dict[int, float] = {}
        for c, s in zip(owners, scores):
            k = id(c)
            if s > best.get(k, -1.0):
                best[k] = s

        n = len(sess.chunks)
        scored = []
        for c in cands:
            r = best.get(id(c))
            if r is None:
                continue
            recency = float(np.exp(-(n - c.idx) / max(32.0, n * 0.5)))
            s = (
                cfg["score_w_rerank"] * r
                + cfg["score_w_recency"] * recency
                + cfg["score_w_role"] * role_weight(c.role)
            )
            scored.append((c, s, None, r))
        scored.sort(key=lambda x: -x[1])

        per_turn_max = int(cfg.get("per_turn_max", 4))
        per_turn: dict[int, int] = {}
        picked = []
        for item in scored:
            turn = item[0].turn
            if per_turn.get(turn, 0) >= per_turn_max:
                continue
            per_turn[turn] = per_turn.get(turn, 0) + 1
            picked.append(item)

        chosen, used = [], 0
        for c, s, cos, r in picked:
            t = est_tokens(c.text, cfg) + 24
            if used + t > budget_tokens:
                continue
            chosen.append(c)
            used += t
        if not chosen:
            return "", 0, 0.0, [], {}
        added = expand_context(chosen, sess, budget_tokens, used, cfg)
        used += sum(est_tokens(c.text, cfg) + 24 for c in added)

        smap = {id(c): (s, cos, r) for c, s, cos, r in picked}
        chunks = []
        for c in list(chosen) + list(added):
            s, cos, r = smap.get(id(c), (None, None, None))
            chunks.append({
                "idx": c.idx, "turn": c.turn, "turn_label": c.turn_label, "role": c.role,
                "kind": c.kind, "chars": len(c.text), "tokens": c.tokens,
                "part": c.part, "n_parts": c.n_parts, "expanded": id(c) not in smap,
                "score": round(s, 4) if s is not None else None,
                "cos": None,
                "rerank": round(r, 4) if r is not None else None,
            })
        detail = {
            "chunks": chunks, "candidates": len(cands), "pool": len(pool), "reranked": True,
            "mode": "rerank", "prefilter": prefilter, "segments": len(segs),
        }
        self._log(
            f"rerank-retrieve: pool={len(pool)} prefilter={prefilter}->{len(cands)} "
            f"segments={len(segs)} picked={len(chosen)} +expand {len(added)} in {time.time() - t0:.2f}s"
        )
        return render_block(chosen), used, time.time() - t0, chosen, detail

    def build_memory_block(
        self,
        sess: Session,
        messages: list,
        query: str,
        budget_tokens: int,
        recent_turns: set[int],
        recent_msg_idx: set[int],
        trimmed_kept: dict[int, str] | None = None,
    ):
        cfg = self._get_cfg()
        if (cfg.get("retrieve_mode") or "vector").lower() == "rerank":
            return self.build_memory_block_rerank(
                sess, query, budget_tokens, recent_turns, recent_msg_idx, trimmed_kept
            )
        t0 = time.time()
        sess.refresh_vectors()
        if self.emb_dim == 0:
            return "", 0, 0.0, [], {}
        qh = sha1("Q\x00" + query)
        with self.emb_lock:
            qv = self.emb_cache.get(qh)
            if qv is None and qh not in self.emb_seen:
                self.emb_seen.add(qh)
                self.emb_texts[qh] = query
                self.emb_queue.put(qh)
        wait_s = float(cfg.get("embed_wait_s", 120))
        waited0 = time.time()
        last_missing, last_progress = None, time.time()
        while sess.chunks:
            sess.refresh_vectors()
            missing = sum(1 for c in sess.chunks if c.hash not in sess.vectors)
            with self.emb_lock:
                qv = qv if qv is not None else self.emb_cache.get(qh)
            if missing == 0 and qv is not None:
                break
            if missing != last_missing:
                last_missing, last_progress = missing, time.time()
            if time.time() - waited0 >= wait_s or time.time() - last_progress >= 15.0:
                break
            time.sleep(0.2)
        dt = time.time() - waited0
        if dt >= 2.0:
            self._log(f"embed wait: {len(sess.chunks) - (last_missing or 0)}/{len(sess.chunks)} blocks in {dt:.1f}s")
        if not sess.vectors:
            return "", 0, 0.0, [], {}
        if qv is None:
            deadline = time.time() + 10.0
            while qv is None and time.time() < deadline:
                time.sleep(0.1)
                with self.emb_lock:
                    qv = self.emb_cache.get(qh)
            if qv is None:
                self._dbg("query embedding not ready - degrading")
                return "", 0, 0.0, [], {}
        cands = [
            (c, s) for c, s in cosine_matrix(sess, qv)
            if not _chunk_in_recent(c, recent_turns, recent_msg_idx, trimmed_kept)
        ]
        if not cands:
            return "", 0, 0.0, [], {}
        cands.sort(key=lambda x: -x[1])
        cands = cands[: cfg["retrieve_candidates"]]
        top = cands[: cfg["rerank_candidates"]]
        rr = self.rerank(query, [c.text for c, _ in top])
        rerank_live = rr is not None
        if rr is None:
            rr = [0.0] * len(top)
        n = len(sess.chunks)
        scored = []
        for (c, cos), r in zip(top, rr):
            recency = float(np.exp(-(n - c.idx) / max(32.0, n * 0.5)))
            s = (
                cfg["score_w_rerank"] * r
                + cfg["score_w_recency"] * recency
                + cfg["score_w_role"] * role_weight(c.role)
            )
            scored.append((c, s, cos, r))
        scored.sort(key=lambda x: -x[1])
        lam = float(cfg["mmr_lambda"])
        picked: list[tuple[Chunk, float, float, float]] = []
        used_tokens = 0
        while scored and len(picked) < 512:
            best, best_v = None, -1e9
            for cand in scored:
                c, s, cos, r = cand
                sim_max = 0.0
                for c2, *_ in picked:
                    v1, v2 = sess.vectors.get(c.hash), sess.vectors.get(c2.hash)
                    if v1 is None or v2 is None:
                        continue
                    sim_max = max(
                        sim_max,
                        float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)),
                    )
                v = lam * s - (1 - lam) * sim_max
                if v > best_v:
                    best, best_v = cand, v
            picked.append(best)
            scored.remove(best)
            used_tokens += est_tokens(best[0].text, cfg) + 24
            if used_tokens >= budget_tokens:
                break
        chosen, used = [], 0
        for c, s, cos, r in sorted(list(picked), key=lambda x: -x[1]):
            t = est_tokens(c.text, cfg) + 24
            if used + t > budget_tokens:
                continue
            chosen.append(c)
            used += t
        if not chosen:
            return "", 0, 0.0, [], {}
        added = expand_context(chosen, sess, budget_tokens, used, cfg)
        used += sum(est_tokens(c.text, cfg) + 24 for c in added)
        if added:
            self._dbg(f"context expand: +{len(added)} sibling/anchor blocks ({used} tok)")
        smap = {id(c): (s, cos, r) for c, s, cos, r in picked}
        chunks = []
        for c in list(chosen) + list(added):
            s, cos, r = smap.get(id(c), (None, None, None))
            chunks.append({
                "idx": c.idx, "turn": c.turn, "turn_label": c.turn_label, "role": c.role,
                "kind": c.kind, "chars": len(c.text), "tokens": c.tokens,
                "part": c.part, "n_parts": c.n_parts, "expanded": id(c) not in smap,
                "score": round(s, 4) if s is not None else None,
                "cos": round(cos, 4) if cos is not None else None,
                "rerank": round(r, 4) if r is not None else None,
            })
        detail = {
            "chunks": chunks, "candidates": len(top), "pool": len(sess.chunks),
            "reranked": bool(rerank_live and any(rr)),
        }
        return render_block(chosen), used, time.time() - t0, chosen, detail

    def assemble(
        self,
        sess: Session,
        body: dict,
        messages: list,
        total_tokens: int,
        up: str | None = None,
    ) -> tuple[dict, dict]:
        """超窗时的 RAG 组装。返回 (新的请求体, 组装信息)。"""
        cfg = self._get_cfg()
        gen_reserve = body.get("max_tokens") or cfg["gen_reserve_default"]
        gen_reserve = min(int(gen_reserve), cfg["gen_reserve_max"])
        budget = self._lane_window(up) - cfg["ctx_slack"] - gen_reserve

        turns = parse_turns(messages)
        recent, recent_turns, recent_msg_idx, recent_tokens, trimmed_kept = recent_window(
            messages, turns, cfg["recent_window_tokens"], cfg
        )

        system_msgs = [m for m in messages if classify(m)[0] == "system"]
        system = body.get("system")
        head_tokens = (
            est_tokens(str(system or ""), cfg)
            + sum(est_tokens(message_text(m), cfg) + 8 for m in system_msgs)
            + est_tokens(json.dumps(body.get("tools") or [], ensure_ascii=False), cfg)
        )
        memory_budget = max(0, budget - head_tokens - recent_tokens - cfg["memory_min_tokens"])

        q = query_text(messages, cfg)
        info = {
            "budget": budget, "recent_tokens": recent_tokens, "memory_budget": memory_budget,
            "memory_tokens": 0, "retrieve_ms": 0.0, "reused_block": False,
            "turns_total": len(turns), "turns_recent": len(recent_turns),
            "trimmed_recent_msgs": len(trimmed_kept),
            "query_chars": len(q or ""), "query_sha": sha1(q or "")[:12],
            "candidates": None, "pool": None, "reranked": None, "chosen_detail": None,
            "need_compact": None, "block_cov": None,
        }

        fresh = (
            sess.stable_block and sess.stable_block_at
            and time.time() - sess.stable_block_at < cfg["assembly_ttl_s"]
        )
        need_compact = memory_budget <= 0
        chosen: list[Chunk] = list(sess.stable_chunks)
        if fresh and not need_compact and cfg.get("block_drift_rebuild") and chosen:
            docs = [
                c.text[: int(cfg.get("block_check_chars", 600))]
                for c in chosen[: int(cfg.get("block_check_docs", 128))]
            ]
            sc = self.rerank(q, docs) if docs else None
            if sc:
                best = max(sc)
                info["block_cov"] = round(best, 3)
                if best < float(cfg.get("block_relevance_min", 0.30)):
                    fresh = False
                    self._counters["block_rebuilds"] += 1
                    self._dbg(f"block rebuild: best relevance in block = {best:.4f}")
        info["need_compact"] = need_compact
        if fresh and not need_compact and est_tokens(sess.stable_block, cfg) <= memory_budget:
            block, bt = sess.stable_block, est_tokens(sess.stable_block, cfg)
            chosen = list(sess.stable_chunks)
            info["reused_block"] = True
            info["chosen_detail"] = sess.stable_detail
            self._counters["assembly_reused"] += 1
        else:
            bmb = self._build_memory_block_hook or self.build_memory_block
            block, bt, ms, chosen, det = bmb(
                sess, messages, q, memory_budget, recent_turns, recent_msg_idx, trimmed_kept
            )
            info["retrieve_ms"] = ms
            info["chosen_detail"] = det
            if det:
                info["candidates"], info["pool"], info["reranked"] = (
                    det["candidates"], det["pool"], det["reranked"]
                )
            if block:
                sess.stable_block, sess.stable_block_query, sess.stable_block_at = block, q, time.time()
                sess.stable_chunks = list(chosen)
                sess.stable_detail = det
            self._counters["assembly_rebuilt"] += 1
        info["memory_tokens"] = bt
        info["memory_blocks"] = len(chosen)
        info["block_chars"] = len(block or "")
        sess.assemblies += 1

        def build(blk: str) -> list:
            ms = list(system_msgs)
            if blk:
                ms.append({"role": "user", "content": blk})
                ms.append({"role": "assistant", "content": "(noted - using those earlier excerpts as reference)"})
            return ms + list(recent)

        new_messages = build(block)
        extra = {"system": body.get("system"), "tools": body.get("tools")}
        extra_text = str(body.get("system") or "") + json.dumps(body.get("tools") or [], ensure_ascii=False)

        def fit_count(msgs: list) -> tuple[int, bool]:
            n = self._count_tokens(msgs, extra, up)
            if n is None:
                return est_prompt_tokens(msgs, cfg, extra_text), False
            return n + image_allowance(msgs, cfg), True

        for _ in range(4):
            exact, _ = fit_count(new_messages)
            if exact + count_margin(exact, cfg) <= budget:
                break
            if chosen:
                keep_n = max(1, int(len(chosen) * 0.7))
                dropped = len(chosen) - keep_n
                chosen = chosen[:keep_n]
                block = render_block(chosen)
                bt = sum(c.tokens + 24 for c in chosen)
                info["shrunk"] = f"-{dropped} blocks"
                new_messages = build(block)
            else:
                break
        else:
            block, bt, chosen = "", 0, []
            new_messages = build("")
            info["shrunk"] = "block dropped"

        head_n = len(system_msgs) + (2 if block else 0)
        for _ in range(64):
            n, _ = fit_count(new_messages)
            if n + count_margin(n, cfg) <= budget:
                break
            i = max(
                range(len(new_messages)),
                key=lambda k: len(message_text(new_messages[k])) if new_messages[k].get("role") != "system" else -1,
                default=-1,
            )
            if i >= 0 and len(message_text(new_messages[i])) >= 4096:
                keep = max(2048, int(len(message_text(new_messages[i])) * 0.6))
                new_messages = list(new_messages)
                new_messages[i] = dict(
                    new_messages[i],
                    content=trim_at_line_tail(message_text(new_messages[i]), keep),
                )
                info["shrunk"] = True
                continue
            dropped = None
            for k in range(head_n, len(new_messages)):
                if new_messages[k].get("role") != "system":
                    dropped = k
                    break
            if dropped is None:
                self._dbg("assemble: 砍无可砍仍超预算，交给窗口守卫压 max_tokens")
                break
            new_messages = new_messages[:dropped] + new_messages[dropped + 1:]
            info["shrunk"] = True
            info["recent_dropped"] = info.get("recent_dropped", 0) + 1
        info["memory_tokens"] = bt
        info["memory_blocks"] = len(chosen)
        final, final_exact = fit_count(new_messages)
        info["final_tokens"] = final
        info["final_exact"] = final_exact
        new_body = dict(body)
        new_body["messages"] = new_messages
        return new_body, info
