"""Structure-first conversation turn parsing and natural-boundary chunking.

Extracted from rag-proxy/rag_proxy.py so chunking can be tested and reused
independently of the HTTP gateway.
"""
from __future__ import annotations

import re

from infra.rag.window_guard import est_tokens, message_text, sha1


def classify(msg: dict) -> tuple[str, str]:
    """把一条消息归入对话结构，返回 (kind, 工具名)。kind ∈ system/user/assistant/tool_call/tool_result。"""
    role = str(msg.get("role", "?"))
    c = msg.get("content")
    blocks = c if isinstance(c, list) else []
    names: list[str] = []
    has_tool_use = has_tool_result = False
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "tool_use":
            has_tool_use = True
            names.append(str(b.get("name", "")))
        elif t == "tool_result":
            has_tool_result = True
    if role in ("system", "developer"):
        return "system", ""
    if role in ("tool", "function"):
        return "tool_result", ""
    if role == "assistant":
        if isinstance(msg.get("tool_calls"), list):
            names += [
                str((tc.get("function") or {}).get("name", ""))
                for tc in msg["tool_calls"]
                if isinstance(tc, dict)
            ]
        if msg.get("tool_calls") or has_tool_use:
            return "tool_call", ",".join(n for n in names if n)
        return "assistant", ""
    if role == "user":
        return ("tool_result", "") if has_tool_result else ("user", "")
    return role, ""


class Unit:
    """一个结构单元 = 一条消息（用户输入 / agent 回复 / 工具调用 / 工具返回）。"""

    __slots__ = ("msg_idx", "turn", "kind", "role", "name", "text", "trimmed")

    def __init__(
        self,
        msg_idx: int,
        turn: int,
        kind: str,
        role: str,
        name: str,
        text: str,
        trimmed: bool = False,
    ):
        self.msg_idx, self.turn, self.kind, self.role = msg_idx, turn, kind, role
        self.name, self.text, self.trimmed = name, text, trimmed


class Turn:
    """一条回合：一个用户输入 + 它引发的所有 agent 步骤（工具调用/工具返回/回答）。"""

    __slots__ = ("idx", "units", "msg_from", "msg_to")

    def __init__(self, idx: int, units: list[Unit], msg_from: int, msg_to: int):
        self.idx, self.units, self.msg_from, self.msg_to = idx, units, msg_from, msg_to

    def label(self) -> str:
        """给模型看的结构说明，例如 `user → assistant(tool_call: vault_get) → tool_result → assistant`。"""
        steps: list[str] = []
        for u in self.units:
            if u.kind == "tool_call":
                steps.append(f"assistant(tool_call: {u.name})" if u.name else "assistant(tool_call)")
            elif u.kind == "tool_result":
                steps.append("tool_result")
            else:
                steps.append(u.kind)
        out: list[str] = []
        for s in steps:
            if not out or out[-1] != s:
                out.append(s)
        return " → ".join(out)


def parse_turns(messages: list) -> list[Turn]:
    """把 messages 解析成回合；system 消息单独出去（不进检索、逐字保留在组装头部）。"""
    turns: list[Turn] = []
    cur: Turn | None = None
    for i, m in enumerate(messages):
        kind, name = classify(m)
        if kind == "system":
            continue
        text = message_text(m).strip()
        if not text:
            continue
        if kind == "user" or cur is None:
            cur = Turn(len(turns), [], i, i)
            turns.append(cur)
        cur.units.append(Unit(i, cur.idx, kind, str(m.get("role", "?")), name, text))
        cur.msg_to = i
    return [t for t in turns if t.units]


def _pack(pieces: list[str], target: int, overlap: int) -> list[str]:
    """把边界片段装箱成 ≤target 字符的块；重叠只带整片段（整行/整句）。"""
    out: list[str] = []
    cur, cur_pieces = "", []
    for p in pieces:
        if not p:
            continue
        if cur and len(cur) + len(p) > target:
            out.append(cur)
            carry, acc = [], 0
            for q in reversed(cur_pieces):
                if acc + len(q) > overlap:
                    break
                carry.insert(0, q)
                acc += len(q)
            cur, cur_pieces = "".join(carry), carry
        cur += p
        cur_pieces.append(p)
    if cur.strip():
        out.append(cur)
    return out


def split_unit(text: str, target_tokens: int, overlap_tokens: int, cfg: dict | None = None) -> list[str]:
    """按自然边界切一条长内容，优先级：行 → 段落 → 句子 → 硬切。"""
    cpt = float((cfg or {}).get("chars_per_token", 2.5))
    target = max(400, int(target_tokens * cpt))
    overlap = max(0, int(overlap_tokens * cpt))
    if len(text) <= target:
        return [text]
    lines = text.split("\n")
    if len(lines) >= 8 and max(len(l) for l in lines) <= target * 0.6:
        parts = _pack([l + "\n" for l in lines], target, overlap)
    else:
        pieces: list[str] = []
        for p in re.split(r"(\n\s*\n)", text):
            if not p:
                continue
            if len(p) > target:
                pieces.extend(re.split(r"(?<=[。！？!?.])\s", p))
            else:
                pieces.append(p)
        parts = _pack(pieces, target, overlap)
    final: list[str] = []
    for c in parts:
        while len(c) > target * 1.5:
            final.append(c[:target])
            c = c[max(1, target - overlap):]
        final.append(c)
    return [c for c in final if c.strip()]


def trim_at_line_tail(text: str, keep_chars: int) -> str:
    """保留尾部，并把切口往前挪到行首。"""
    if len(text) <= keep_chars:
        return text
    cut = len(text) - max(1, keep_chars)
    nl = text.find("\n", cut)
    if 0 <= nl < cut + 4096:
        cut = nl + 1
    return text[cut:]


class Chunk:
    """检索块：一个结构单元或一条超长消息按自然边界切出的一段。"""

    __slots__ = (
        "idx", "turn", "turn_label", "msg_idx", "msg_from", "msg_to",
        "role", "kind", "text", "hash", "tokens", "part", "n_parts",
    )

    def __init__(
        self,
        idx: int,
        turn: int,
        turn_label: str,
        msg_from: int,
        msg_to: int,
        role: str,
        kind: str,
        text: str,
        part: int = 0,
        n_parts: int = 1,
        chars_per_token: float = 2.5,
    ):
        self.idx, self.turn, self.turn_label = idx, turn, turn_label
        self.msg_from, self.msg_to, self.msg_idx = msg_from, msg_to, msg_from
        self.role, self.kind, self.text = role, kind, text
        self.part, self.n_parts = part, n_parts
        self.hash = sha1(f"{role}\x00{text}")
        self.tokens = max(1, int(len(text) / chars_per_token))


def chunk_turn(turn: Turn, cfg: dict) -> list[Chunk]:
    """把一个回合切成块：一个结构单元 = 一块，单条超预算按自然边界再切。"""
    out: list[Chunk] = []
    target = cfg["chunk_tokens"]
    cpt = cfg["chars_per_token"]
    label = turn.label()
    for u in turn.units:
        if est_tokens(u.text, cfg) > target:
            pieces = split_unit(u.text, target, cfg["chunk_overlap_tokens"], cfg)
            for k, p in enumerate(pieces):
                out.append(
                    Chunk(
                        len(out), turn.idx, label, u.msg_idx, u.msg_idx,
                        u.role, u.kind, p, k, len(pieces), chars_per_token=cpt,
                    )
                )
            continue
        out.append(
            Chunk(
                len(out), turn.idx, label, u.msg_idx, u.msg_idx,
                u.role, u.kind, u.text, chars_per_token=cpt,
            )
        )
    return out


def chunk_messages_legacy(messages: list, cfg: dict) -> list[Chunk]:
    """旧的分块方式（按长度硬切），保留用于 A/B 对照与 structure_chunking=false 回退。"""
    chunks: list[Chunk] = []
    cpt = cfg["chars_per_token"]
    for i, m in enumerate(messages):
        text = message_text(m).strip()
        if not text:
            continue
        role = str(m.get("role", "?"))
        if est_tokens(text, cfg) <= cfg["chunk_tokens"]:
            chunks.append(Chunk(len(chunks), -1, "", i, i, role, role, text, chars_per_token=cpt))
        else:
            pieces = split_unit(text, cfg["chunk_tokens"], cfg["chunk_overlap_tokens"], cfg)
            for k, p in enumerate(pieces):
                chunks.append(
                    Chunk(len(chunks), -1, "", i, i, role, role, p, k, len(pieces), chars_per_token=cpt)
                )
    return chunks


def chunk_messages(messages: list, cfg: dict) -> list[Chunk]:
    if not cfg.get("structure_chunking", True):
        return chunk_messages_legacy(messages, cfg)
    chunks: list[Chunk] = []
    for t in parse_turns(messages):
        for c in chunk_turn(t, cfg):
            c.idx = len(chunks)
            chunks.append(c)
    return chunks
