"""O5 duplex function-call (FC) protocol: symbol table, FSM and constrained-decoding masks.

A model-agnostic port of llama-omni's ``tools/omni/omni_fc_protocol.{h,cpp}`` (MIT).  The trunk
engine only understands generic token constraints (``ban_ids`` / ``allow_ids``); this module owns
the slot protocol semantics:

    <unit> [<user_video_slot>...<user_audio_slot>...] [<input_event_slot>...]
      <ai_spoken_slot> (<|listen|> | <|speak|> ... <|turn_eos|>? <|chunk_eos|>) </ai_spoken_slot>
      <ai_non_spoken_slot> ... </ai_non_spoken_slot>
    </unit>

The FSM produces per-step ``StepOptions`` (model/framework symbols); ``model_constraints`` turns
the model options into engine ``ban_ids`` / ``allow_ids`` lists.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, Iterable


class Sym(IntEnum):
    UnknownControl = -5
    Ordinary = -4
    SystemPrefill = -3
    UnitPrefill = -2
    SessionEnd = -1

    UnitStart = 0
    UnitEnd = 1
    UserVideoSlotStart = 2
    UserVideoSlotEnd = 3
    UserAudioSlotStart = 4
    UserAudioSlotEnd = 5
    InputEventSlotStart = 6
    InputEventSlotEnd = 7
    ToolResponseEventStart = 8
    ToolResponseEventEnd = 9
    StandaloneEventStart = 10
    StandaloneEventEnd = 11
    ToolCallIdStart = 12
    ToolCallIdEnd = 13
    ToolStarted = 14
    EventBudgetReached = 15
    ToolResponseStreaming = 16
    AiSpokenSlotStart = 17
    AiSpokenSlotEnd = 18
    Listen = 19
    Speak = 20
    SpokenSlotEos = 21
    SpokenTurnEos = 22
    TtsPad = 23
    AiNonSpokenSlotStart = 24
    AiNonSpokenSlotEnd = 25
    NoAction = 26
    ThinkStart = 27
    ThinkEnd = 28
    ToolCallStart = 29
    ToolCallEnd = 30
    NonSpokenEos = 31
    NonSpokenBudgetReached = 32
    NonSpokenHold = 33
    NonSpokenAbort = 34
    ToolResponseStart = 35
    ToolResponseEnd = 36
    ImStart = 37
    ImEnd = 38
    AudioStart = 39
    AudioEnd = 40
    TokenCount = 41


TOKEN_SPECS: list[tuple[Sym, str, str]] = [
    (Sym.UnitStart, "unit", "<unit>"),
    (Sym.UnitEnd, "unit_end", "</unit>"),
    (Sym.UserVideoSlotStart, "user_video_slot", "<user_video_slot>"),
    (Sym.UserVideoSlotEnd, "user_video_slot_end", "</user_video_slot>"),
    (Sym.UserAudioSlotStart, "user_audio_slot", "<user_audio_slot>"),
    (Sym.UserAudioSlotEnd, "user_audio_slot_end", "</user_audio_slot>"),
    (Sym.InputEventSlotStart, "input_event_slot", "<input_event_slot>"),
    (Sym.InputEventSlotEnd, "input_event_slot_end", "</input_event_slot>"),
    (Sym.ToolResponseEventStart, "tool_response_event", "<tool_response_event>"),
    (Sym.ToolResponseEventEnd, "tool_response_event_end", "</tool_response_event>"),
    (Sym.StandaloneEventStart, "standalone_event", "<standalone_event>"),
    (Sym.StandaloneEventEnd, "standalone_event_end", "</standalone_event>"),
    (Sym.ToolCallIdStart, "tool_call_id", "<tool_call_id>"),
    (Sym.ToolCallIdEnd, "tool_call_id_end", "</tool_call_id>"),
    (Sym.ToolStarted, "tool_started", "<|tool_started|>"),
    (Sym.EventBudgetReached, "event_budget_reached", "<|event_budget_reached|>"),
    (Sym.ToolResponseStreaming, "tool_response_streaming", "<|tool_response_streaming|>"),
    (Sym.AiSpokenSlotStart, "ai_spoken_slot", "<ai_spoken_slot>"),
    (Sym.AiSpokenSlotEnd, "ai_spoken_slot_end", "</ai_spoken_slot>"),
    (Sym.Listen, "listen", "<|listen|>"),
    (Sym.Speak, "speak", "<|speak|>"),
    (Sym.SpokenSlotEos, "spoken_slot_eos", "<|chunk_eos|>"),
    (Sym.SpokenTurnEos, "spoken_turn_eos", "<|turn_eos|>"),
    (Sym.TtsPad, "tts_pad", "<|tts_pad|>"),
    (Sym.AiNonSpokenSlotStart, "ai_non_spoken_slot", "<ai_non_spoken_slot>"),
    (Sym.AiNonSpokenSlotEnd, "ai_non_spoken_slot_end", "</ai_non_spoken_slot>"),
    (Sym.NoAction, "no_action", "<|no_action|>"),
    (Sym.ThinkStart, "think_start", "<think>"),
    (Sym.ThinkEnd, "think_end", "</think>"),
    (Sym.ToolCallStart, "tool_call_start", "<tool_call>"),
    (Sym.ToolCallEnd, "tool_call_end", "</tool_call>"),
    (Sym.NonSpokenEos, "non_spoken_eos", "<|non_spoken_eos|>"),
    (Sym.NonSpokenBudgetReached, "non_spoken_budget_reached", "<|non_spoken_budget_reached|>"),
    (Sym.NonSpokenHold, "non_spoken_hold", "<|non_spoken_hold|>"),
    (Sym.NonSpokenAbort, "non_spoken_abort", "<|non_spoken_abort|>"),
    (Sym.ToolResponseStart, "tool_response", "<tool_response>"),
    (Sym.ToolResponseEnd, "tool_response_end", "</tool_response>"),
    (Sym.ImStart, "im_start", "<|im_start|>"),
    (Sym.ImEnd, "im_end", "<|im_end|>"),
    (Sym.AudioStart, "audio_start", "<|audio_start|>"),
    (Sym.AudioEnd, "audio_end", "<|audio_end|>"),
]
LITERAL = {sym: lit for sym, _n, lit in TOKEN_SPECS}
NAME = {sym: name for sym, name, _l in TOKEN_SPECS}


def resolve_token_ids(encode: Callable[[str], list[int]]) -> tuple[dict[Sym, int], list[Sym]]:
    table: dict[Sym, int] = {}
    missing: list[Sym] = []
    for sym, _name, lit in TOKEN_SPECS:
        try:
            ids = encode(lit)
        except Exception:
            ids = []
        if len(ids) == 1:
            table[sym] = int(ids[0])
        else:
            missing.append(sym)
    return table, missing


def build_reverse(table: dict[Sym, int]) -> dict[int, Sym]:
    return {int(v): sym for sym, v in table.items()}


def symbol_of(table: dict[Sym, int], reverse: dict[int, Sym], token: int,
              is_ordinary: Callable[[int], bool]) -> Sym:
    sym = reverse.get(int(token))
    if sym is not None:
        return sym
    if is_ordinary(int(token)):
        return Sym.Ordinary
    return Sym.UnknownControl


# --------------------------------------------------------------------------- FSM

class Phase(IntEnum):
    BeforeSystem = 0
    BetweenUnits = 1
    UnitOpen = 2
    Prefilled = 3
    Spoken = 4
    SpokenDone = 5
    SpokenClosed = 6
    NonSpoken = 7
    NonSpokenDone = 8
    NonSpokenClosed = 9
    Ended = 10


class SpokenStep(IntEnum):
    First = 0
    SpeakNoText = 1
    SpeakText = 2
    AfterTurnEos = 3
    AfterPad = 4


@dataclass
class StepOptions:
    track: str = "frame"            # frame | spoken | non_spoken
    model: list[Sym] = field(default_factory=list)
    framework: list[Sym] = field(default_factory=list)

    def add_model(self, sym: Sym) -> None:
        if sym not in self.model:
            self.model.append(sym)

    def add_framework(self, sym: Sym) -> None:
        if sym not in self.framework:
            self.framework.append(sym)

    def model_has(self, sym: Sym) -> bool:
        return sym in self.model

    def framework_has(self, sym: Sym) -> bool:
        return sym in self.framework

    def forced(self) -> tuple[Sym, str] | None:
        if len(self.model) + len(self.framework) != 1:
            return None
        if len(self.model) == 1:
            if self.model[0] == Sym.Ordinary:
                return None
            return self.model[0], "model"
        return self.framework[0], "framework"


@dataclass
class _SlotLocal:
    first: bool = True
    open_stream: str = "none"       # none | think | tool_call
    closed: int = 0
    n_decode: int = 0


class FcFsm:
    def __init__(self, tolerate_listen_during_open_turn: bool = False):
        self.phase = Phase.BeforeSystem
        self.unit_index = -1
        self.turn_open = False
        self.stream = "none"
        self.stream_payload = 0
        self.eos_owed = False
        self.spoken = SpokenStep.First
        self.turn_open_at_slot_start = False
        self.ns = _SlotLocal()
        self.tolerate = tolerate_listen_during_open_turn

    # -- options
    def options(self) -> StepOptions:
        opts = StepOptions()
        if self.phase == Phase.BeforeSystem:
            opts.add_framework(Sym.SystemPrefill)
        elif self.phase == Phase.BetweenUnits:
            opts.add_framework(Sym.UnitStart)
        elif self.phase == Phase.UnitOpen:
            opts.add_framework(Sym.UnitPrefill)
        elif self.phase == Phase.Prefilled:
            opts.add_framework(Sym.AiSpokenSlotStart)
        elif self.phase == Phase.SpokenDone:
            opts.add_framework(Sym.AiSpokenSlotEnd)
        elif self.phase == Phase.SpokenClosed:
            opts.add_framework(Sym.AiNonSpokenSlotStart)
        elif self.phase == Phase.NonSpokenDone:
            opts.add_framework(Sym.AiNonSpokenSlotEnd)
        elif self.phase == Phase.NonSpokenClosed:
            opts.add_framework(Sym.UnitEnd)
        elif self.phase == Phase.Spoken:
            opts.track = "spoken"
            self._build_spoken_options(opts)
        elif self.phase == Phase.NonSpoken:
            opts.track = "non_spoken"
            self._build_non_spoken_options(opts)
            if self.ns.n_decode >= 1:
                opts.add_framework(Sym.NonSpokenBudgetReached)
        return opts

    def _build_spoken_options(self, opts: StepOptions) -> None:
        if self.spoken == SpokenStep.First:
            if self.turn_open:
                opts.add_model(Sym.Speak)
            else:
                opts.add_model(Sym.Listen)
                opts.add_model(Sym.Speak)
        elif self.spoken == SpokenStep.SpeakNoText:
            opts.add_model(Sym.Ordinary)
            opts.add_model(Sym.SpokenTurnEos)
            if self.turn_open_at_slot_start:
                opts.add_model(Sym.TtsPad)
        elif self.spoken == SpokenStep.SpeakText:
            opts.add_model(Sym.Ordinary)
            opts.add_model(Sym.SpokenTurnEos)
            opts.add_model(Sym.SpokenSlotEos)
        elif self.spoken in (SpokenStep.AfterTurnEos, SpokenStep.AfterPad):
            opts.add_model(Sym.SpokenSlotEos)

    def _build_non_spoken_options(self, opts: StepOptions) -> None:
        if self.ns.open_stream != "none":
            if self.ns.open_stream == "tool_call" and self.stream_payload == 0:
                opts.add_model(Sym.Ordinary)
                return
            opts.add_model(Sym.Ordinary)
            opts.add_model(Sym.ThinkEnd if self.ns.open_stream == "think" else Sym.ToolCallEnd)
            return
        if self.ns.first:
            if self.eos_owed:
                opts.add_model(Sym.NonSpokenEos)
            else:
                opts.add_model(Sym.NoAction)
            opts.add_model(Sym.ThinkStart)
            opts.add_model(Sym.ToolCallStart)
            return
        opts.add_model(Sym.NonSpokenEos)
        opts.add_model(Sym.ThinkStart)
        opts.add_model(Sym.ToolCallStart)

    # -- advance
    def advance(self, symbol: Sym, actor: str = "any") -> bool:
        opts = self.options()
        if symbol == Sym.SessionEnd:
            if not (self.phase == Phase.BetweenUnits and self.stream == "none" and self.unit_index >= 0):
                return False
            self.phase = Phase.Ended
            return True
        if actor == "any":
            in_pool = symbol in opts.model or symbol in opts.framework
        elif actor == "model":
            in_pool = symbol in opts.model
        else:
            in_pool = symbol in opts.framework
        if not in_pool:
            if (self.tolerate and actor != "framework" and symbol == Sym.Listen
                    and self.phase == Phase.Spoken and self.turn_open):
                self.turn_open = False
                self.phase = Phase.SpokenDone
                return True
            return False
        if self.phase == Phase.Spoken:
            self._advance_spoken(symbol)
        elif self.phase == Phase.NonSpoken:
            self._advance_non_spoken(symbol)
        else:
            self._advance_frame(symbol)
        return True

    def _advance_frame(self, symbol: Sym) -> None:
        if self.phase == Phase.BeforeSystem:
            self.phase = Phase.BetweenUnits
        elif self.phase == Phase.BetweenUnits:
            if symbol == Sym.UnitStart:
                self.unit_index += 1
                self.phase = Phase.UnitOpen
        elif self.phase == Phase.UnitOpen:
            self.phase = Phase.Prefilled
        elif self.phase == Phase.Prefilled:
            if symbol == Sym.AiSpokenSlotStart:
                self.spoken = SpokenStep.First
                self.turn_open_at_slot_start = self.turn_open
                self.phase = Phase.Spoken
        elif self.phase == Phase.SpokenDone:
            if symbol == Sym.AiSpokenSlotEnd:
                self.phase = Phase.SpokenClosed
        elif self.phase == Phase.SpokenClosed:
            if symbol == Sym.AiNonSpokenSlotStart:
                self.ns = _SlotLocal(open_stream=self.stream)
                self.phase = Phase.NonSpoken
        elif self.phase == Phase.NonSpokenDone:
            if symbol == Sym.AiNonSpokenSlotEnd:
                self.phase = Phase.NonSpokenClosed
        elif self.phase == Phase.NonSpokenClosed:
            if symbol == Sym.UnitEnd:
                self.phase = Phase.BetweenUnits

    def _advance_spoken(self, symbol: Sym) -> None:
        if symbol == Sym.Ordinary:
            self.spoken = SpokenStep.SpeakText
        elif symbol == Sym.TtsPad:
            self.spoken = SpokenStep.AfterPad
        elif symbol in (Sym.Listen, Sym.SpokenSlotEos):
            self.phase = Phase.SpokenDone
        elif symbol == Sym.Speak:
            self.turn_open = True
            self.spoken = SpokenStep.SpeakNoText
        elif symbol == Sym.SpokenTurnEos:
            self.turn_open = False
            self.spoken = SpokenStep.AfterTurnEos

    def _advance_non_spoken(self, symbol: Sym) -> None:
        ns = self.ns
        if symbol == Sym.NonSpokenBudgetReached:
            self.stream = ns.open_stream
            self.eos_owed = ns.open_stream == "none"
            if ns.open_stream == "none":
                self.stream_payload = 0
            self.phase = Phase.NonSpokenDone
            return
        ns.first = False
        ns.n_decode += 1
        if symbol in (Sym.NoAction, Sym.NonSpokenEos):
            self.stream = "none"
            self.stream_payload = 0
            self.eos_owed = False
            self.phase = Phase.NonSpokenDone
            return
        if symbol in (Sym.ThinkStart, Sym.ToolCallStart):
            ns.open_stream = "think" if symbol == Sym.ThinkStart else "tool_call"
            self.stream_payload = 0
            self.eos_owed = False
            return
        if symbol in (Sym.ThinkEnd, Sym.ToolCallEnd):
            ns.open_stream = "none"
            ns.closed += 1
            self.stream = "none"
            self.stream_payload = 0
            self.eos_owed = False
            return
        if symbol == Sym.Ordinary:
            self.stream_payload += 1

    def state_label(self) -> str:
        return f"{self.phase.name.lower()} unit={self.unit_index} turn_open={int(self.turn_open)}"


def model_constraints(options: StepOptions, table: dict[Sym, int], non_ordinary_ids: Iterable[int],
                      all_ids: set[int]) -> tuple[list[int], list[int]]:
    """Translate the model options of an FC step into engine (ban_ids, allow_ids).

    Mirrors omni_fc_protocol.cpp mask_spec(): Ordinary keeps every non-control token and bans the
    protocol/control tokens that are not allowed; otherwise only the listed model symbols are legal.
    """
    allow_ordinary = Sym.Ordinary in options.model
    allowed = [int(table[s]) for s in options.model if s != Sym.Ordinary and s in table]
    allowed_set = set(allowed)
    if not allow_ordinary:
        return [], allowed
    ban = [int(t) for t in non_ordinary_ids if int(t) not in allowed_set]
    # protocol tokens that are somehow ordinary-type must still be banned unless allowed
    for sym, tid in table.items():
        if sym in options.model:
            continue
        if int(tid) not in ban:
            ban.append(int(tid))
    return ban, []


# --------------------------------------------------------------------------- tool calls

TOOL_PREAMBLE = "You are provided with function signatures within <tools></tools> XML tags:\n"
TOOL_GUIDELINES = (
    "\nTool usage guidelines:\n"
    "- You may call zero or more functions. If no function calls are needed, "
    "just answer normally and do not include any <function ... </function>.\n"
    "- When calling a function, return an XML object within <function ... </function> using:\n"
    "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
    "- param-value may be multi-line. If it contains <, & or newline characters, "
    "wrap it in a CDATA block: "
    "<param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"
)
PARSE_ERROR_PREFIX = "工具调用解析失败，无法执行该工具调用。错误信息："
_CALL_COUNTER_START = 1
_FUNC_NAME_RE = re.compile(r"<function\b[^>]*\bname\s*=\s*\"([^\"]+)\"")


@dataclass
class ToolCall:
    wire: str = ""
    name: str = ""
    arguments: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def parse_tool_schemas(tools_json: str | None) -> list[dict]:
    if not tools_json:
        return []
    try:
        arr = json.loads(tools_json) if isinstance(tools_json, str) else tools_json
    except Exception:
        return []
    out = []
    if not isinstance(arr, list):
        return out
    for item in arr:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        types = {}
        for pname, pspec in props.items():
            types[pname] = _schema_type(pspec)
        out.append({"name": name, "types": types, "required": list(params.get("required") or []),
                    "schema": params, "properties": props})
    return out


def _schema_type(spec):
    """Return the schema's type(s) as a tuple of strings (supports ["string","null"] unions)."""
    if not isinstance(spec, dict):
        return ("any",)
    t = spec.get("type")
    if isinstance(t, list):
        out = [str(x) for x in t if isinstance(x, str)]
        return tuple(out) if out else ("any",)
    return (str(t),) if t else ("any",)


def render_tool_system_block(tools: list) -> str:
    if not tools:
        return ""
    return (TOOL_PREAMBLE + "<tools>\n" + json.dumps(tools, ensure_ascii=False) + "\n</tools>\n"
            + TOOL_GUIDELINES)


def _cast_single(text: str, typ: str):
    if typ in ("string", "any"):
        return text
    if typ == "boolean":
        low = text.strip().lower()
        if low in ("true", "false"):
            return low == "true"
        raise ValueError("boolean must be exactly 'true' or 'false'")
    if typ == "integer":
        return int(text.strip().replace("_", ""))
    if typ == "number":
        v = json.loads(text.strip())
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise ValueError("number is not valid JSON")
        return v
    if typ in ("array", "object"):
        v = json.loads(text.strip())
        if (typ == "array") != isinstance(v, list) or (typ == "object") != isinstance(v, dict):
            raise ValueError(f"valid JSON but not {typ}")
        return v
    if typ == "null":
        if text.strip() == "null":
            return None
        raise ValueError("expected null")
    return text


def _cast_param(text: str, is_empty: bool, typ):
    types = (typ,) if isinstance(typ, str) else tuple(typ or ("any",))
    if is_empty:
        if "null" in types:
            return None
        if "string" in types or "any" in types:
            return ""
        if "boolean" in types:
            return False
        if "integer" in types or "number" in types:
            return 0
        if "array" in types:
            return []
        if "object" in types:
            return {}
    if text.strip() == "null" and "null" in types:
        return None
    last_error = None
    for t in types:
        if t == "null":
            continue
        try:
            return _cast_single(text, t)
        except Exception as exc:
            last_error = exc
    if "null" in types and text.strip() == "":
        return None
    raise ValueError(str(last_error or "empty element but type allows neither null nor string"))


def _resolve_ref(root: dict, ref: str) -> dict:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError("$ref only supports local JSON Pointer: " + str(ref))
    node = root
    for raw in ref[2:].split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise ValueError("cannot resolve $ref " + ref)
        node = node[part]
    if not isinstance(node, dict):
        raise ValueError("$ref " + ref + " does not point to a schema object")
    return node


def _json_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a) == set(b) and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _check_enum_const(value, schema: dict, root: dict, seen: list[str] | None = None) -> None:
    seen = seen or []
    node = schema
    while isinstance(node, dict):
        if isinstance(node.get("enum"), list):
            if not any(_json_equal(value, item) for item in node["enum"]):
                raise ValueError(f"{json.dumps(value, ensure_ascii=False)} is not one of "
                                 + json.dumps(node["enum"], ensure_ascii=False))
        if "const" in node and not _json_equal(value, node["const"]):
            raise ValueError(f"{json.dumps(value, ensure_ascii=False)} was expected to be "
                             + json.dumps(node["const"], ensure_ascii=False))
        ref = node.get("$ref")
        if not isinstance(ref, str) or ref in seen:
            break
        seen.append(ref)
        node = _resolve_ref(root, ref)


def _cast_by_schema(text: str, is_none: bool, schema: dict, root: dict,
                    seen: list[str] | None = None):
    """Cast a <param> body to the JSON value dictated by a JSON Schema property (mirrors omni_fc.cpp)."""
    if not isinstance(schema, dict):
        raise ValueError("schema is not an object")
    if "$ref" in schema:
        ref = schema.get("$ref")
        if isinstance(ref, str) and seen and ref in seen:
            raise ValueError("cyclic $ref: " + ref)
        resolved = _resolve_ref(root, ref)
        sub_seen = list(seen or []) + ([ref] if isinstance(ref, str) else [])
        return _cast_by_schema(text, is_none, resolved, root, sub_seen)
    for key in ("anyOf", "oneOf"):
        if isinstance(schema.get(key), list) and schema[key]:
            last_error = "no branch"
            for sub in schema[key]:
                try:
                    return _cast_by_schema(text, is_none, sub, root, seen)
                except Exception as exc:
                    last_error = str(exc)
            raise ValueError(f"all {key} branches failed; last error: {last_error}")
    if "type" not in schema or schema.get("type") is None:
        raise ValueError("schema has no type")
    types = _schema_type(schema)
    if is_none:
        if "null" in types:
            return None
        if "string" in types:
            return ""
        raise ValueError("empty element but type allows neither null nor string")
    if text.strip() == "null" and "null" in types:
        value = None
    else:
        last_error = None
        value = None
        ok = False
        for t in types:
            if t == "null":
                continue
            try:
                value = _cast_single(text, t)
                ok = True
                break
            except Exception as exc:
                last_error = exc
        if not ok:
            raise ValueError(f"cannot cast to any allowed type; last error: {last_error or 'no type'}")
    _check_enum_const(value, schema, root, seen)
    return value


def parse_tool_call(wire: str, schemas: list[dict] | None = None) -> ToolCall:
    call = ToolCall(wire=wire)
    text = wire.strip()
    if not text:
        call.error = "tool call is not XML"
        return call
    # the wire is the content inside <tool_call>...</tool_call>: <function name="...">...</function>
    try:
        root = ET.fromstring(text)
    except Exception as exc:
        call.error = f"invalid tool call XML: {exc}"
        m = _FUNC_NAME_RE.search(text)
        if m:
            call.name = m.group(1)
        return call
    if root.tag != "function":
        call.error = "root tag must be <function>"
        return call
    name = root.attrib.get("name")
    if not name:
        call.error = "<function> missing name attribute"
        return call
    call.name = name
    schema = None
    if schemas:
        schema = next((s for s in schemas if s["name"] == name), None)
        if schema is None:
            call.error = f"no tool definition matched function name: {name}"
            return call
    params: dict = {}
    for child in root:
        if child.tag != "param":
            call.error = f"only <param> is allowed inside <function>, got <{child.tag}>"
            return call
        pname = child.attrib.get("name")
        if not pname:
            call.error = "<param> missing name attribute"
            return call
        raw = child.text or ""
        params[pname] = raw
    if schema is not None:
        for required in schema["required"]:
            if required not in params:
                call.error = f"missing required param '{required}' for '{name}'"
                return call
        for pname in params:
            if pname not in schema["types"]:
                call.error = f"<param name=\"{pname}\"> is not in the properties of '{name}'"
                return call
    args: dict = {}
    for pname, raw in params.items():
        try:
            if schema is not None and isinstance(schema.get("schema"), dict):
                prop = schema.get("properties", {}).get(pname)
                if not isinstance(prop, dict):
                    raise ValueError("schema has no type")
                args[pname] = _cast_by_schema(raw, raw == "", prop, schema["schema"])
            else:
                typ = schema["types"].get(pname, "any") if schema is not None else "any"
                args[pname] = _cast_param(raw, raw == "", typ)
        except Exception as exc:
            call.error = f"param '{pname}': {exc}"
            return call
    call.params = params
    call.arguments = args
    return call
