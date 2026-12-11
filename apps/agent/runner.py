"""服务端 Agent Runner：持久化事件流、多轮工具调用、取消与断点恢复。"""
from __future__ import annotations

import base64
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable


AGENT_MAX_ROUNDS = 8
AGENT_KEEP_S = 86400

EMPTY_HINT_FOR_AGENT = "上一次回答只输出了思考就结束了，没有给用户任何内容。请直接给出最终回答；如果需要工具，请正常发起工具调用，不要把工具调用写进思考里。"
CONTINUE_HINT_FOR_AGENT = "上一条回答因长度上限被截断。请从断点自然接着写，不要重复已写内容，也不要重新开头或道歉。"

AGENT_TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "list_files", "description": "列出工作空间文件（可给子目录 path）",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "read_file", "description": "读取工作空间里的一个文本文件",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "写/覆盖一个文件（自动建目录）",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}}, "required": ["path", "text"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "把文件里的 old_text 替换成 new_text（先读再改）",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {"name": "search_files", "description": "在工作空间里全文搜索",
     "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}},
    {"type": "function", "function": {"name": "run_code", "description": "运行代码/小项目；env: python/ds/node/cpp/lab；改 lab 代码后验证用 in_place=true, cwd=llm-study-lab",
     "parameters": {"type": "object", "properties": {"env": {"type": "string"}, "code": {"type": "string"},
      "timeout": {"type": "number"}, "in_place": {"type": "boolean"}, "cwd": {"type": "string"},
      "force": {"type": "boolean"}, "files": {"type": "object"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "start_job", "description": "启动后台任务（训练/长跑），立刻返回 job id",
     "parameters": {"type": "object", "properties": {"args": {"type": "array", "items": {"type": "string"}},
      "env": {"type": "string"}, "cwd": {"type": "string"}, "timeout": {"type": "number"}, "force": {"type": "boolean"}}, "required": ["args"]}}},
    {"type": "function", "function": {"name": "job_status", "description": "看后台任务状态与增量日志",
     "parameters": {"type": "object", "properties": {"id": {"type": "string"}, "offset": {"type": "number"}}, "required": ["id"]}}},
    {"type": "function", "function": {"name": "job_stop", "description": "停止后台任务",
     "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}},
    {"type": "function", "function": {"name": "kb_add", "description": "把文本/文件/网页存进个人知识库",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "text": {"type": "string"},
      "path": {"type": "string"}, "url": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "kb_search", "description": "检索个人知识库（向量召回 + 精排）",
     "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "k": {"type": "number"}}, "required": ["q"]}}},
    {"type": "function", "function": {"name": "search_web", "description": "联网搜索，返回标题、链接与摘要",
     "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}},
    {"type": "function", "function": {"name": "fetch_url", "description": "打开网页读正文",
     "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "image_search", "description": "搜图，返回图片直链",
     "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}},
    {"type": "function", "function": {"name": "service_status", "description": "查看全部 AI 服务与 GPU 的实时状态",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "generate_image", "description": "生成图片并保存到工作空间；refs 可给参考图 URL",
     "parameters": {"type": "object", "properties": {"prompt": {"type": "string"},
      "size": {"type": "string"}, "steps": {"type": "integer"}, "refs": {"type": "array", "items": {"type": "string"}}}, "required": ["prompt"]}}},
]


def normalize_image_size(raw: Any) -> str:
    s = str(raw or "").strip().lower().replace("×", "x").replace(" ", "")
    w = h = 0
    is_ratio = (":" in s or "/" in s)
    m = re.match(r"^(\d+)\s*[:/]\s*(\d+)$", s)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
    else:
        m = re.match(r"^(\d+)\s*x\s*(\d+)$", s)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
    if not is_ratio and w > 0 and h > 0 and w * h <= 4_600_000 and min(w, h) >= 128:
        w2 = max(256, min(2752, int(round(w / 16.0)) * 16))
        h2 = max(256, min(2048, int(round(h / 16.0)) * 16))
        if w2 % 16 == 0 and h2 % 16 == 0 and w2 * h2 <= 4_600_000:
            return f"{w2}x{h2}"
    ratio = (w / h) if (w > 0 and h > 0) else 1.0
    area = (w * h) if (w > 0 and h > 0 and not is_ratio) else 1024 * 1024
    allowed = [
        (512, 512), (832, 480), (1024, 1024), (1024, 768), (1024, 1536),
        (832, 1248), (768, 1024), (1280, 720), (720, 1280), (2048, 864),
        (1664, 1664), (2048, 2048), (2752, 1536),
    ]
    best = min(allowed, key=lambda x: (abs(math.log((x[0] / x[1]) / ratio)), abs(x[0] * x[1] - area)))
    return f"{best[0]}x{best[1]}"


class AgentRunner:
    def __init__(
        self,
        get_cfg: Callable[[], dict[str, Any]],
        get_api_key: Callable[[], str],
        resolve_upstream_fn: Callable[[str], str],
        ws_dir_fn: Callable[[str], Path],
        ws_path_fn: Callable[[str, str], Path],
        ws_tree_fn: Callable[[str], list[dict[str, Any]]],
        ws_search_fn: Callable[[str, str], list[dict[str, Any]]],
        ws_image_url_fn: Callable[[str, str], str],
        run_code_fn: Callable[..., dict[str, Any]],
        job_start_fn: Callable[..., dict[str, Any]],
        job_status_fn: Callable[[str, str, int], dict[str, Any]],
        job_stop_fn: Callable[[str, str], dict[str, Any]],
        kb_add_fn: Callable[..., dict[str, Any]],
        kb_search_fn: Callable[..., dict[str, Any]],
        tool_search_fn: Callable[[str, int], dict[str, Any]],
        tool_fetch_fn: Callable[[str, int], dict[str, Any]],
        tool_image_search_fn: Callable[[str, int], dict[str, Any]],
        concurrency_fn: Callable[[], dict[str, Any]],
        spark_key_fn: Callable[[], str],
        stream_fn: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        self._get_cfg = get_cfg
        self._get_api_key = get_api_key
        self._resolve_upstream = resolve_upstream_fn
        self._ws_dir = ws_dir_fn
        self._ws_path = ws_path_fn
        self._ws_tree = ws_tree_fn
        self._ws_search = ws_search_fn
        self._ws_image_url = ws_image_url_fn
        self._run_code = run_code_fn
        self._job_start = job_start_fn
        self._job_status = job_status_fn
        self._job_stop = job_stop_fn
        self._kb_add = kb_add_fn
        self._kb_search = kb_search_fn
        self._tool_search = tool_search_fn
        self._tool_fetch = tool_fetch_fn
        self._tool_image_search = tool_image_search_fn
        self._concurrency = concurrency_fn
        self._spark_key = spark_key_fn
        self._stream_override = stream_fn
        self.runs: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()

    def agent_dir(self) -> Path:
        return Path(self._get_cfg().get("agent_runs_dir") or "/home/cloud/logs/agent-runs")

    def log_path(self, run_id: str) -> Path:
        d = self.agent_dir() / run_id[:2]
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{run_id}.jsonl"

    def meta_path(self, run_id: str) -> Path:
        return self.log_path(run_id).with_suffix(".json")

    def write_meta(self, run: dict[str, Any]) -> None:
        try:
            p = self.meta_path(run["id"])
            p.write_text(json.dumps({
                k: run.get(k) for k in (
                    "id", "uid", "chat_id", "status", "created", "finished",
                    "model", "round", "error", "usage",
                )
            }, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def emit(self, run: dict[str, Any], typ: str, **fields: Any) -> None:
        with self.lock:
            run["seq"] = int(run.get("seq") or 0) + 1
            ev = {"seq": run["seq"], "type": typ, "ts": time.time(), **fields}
            run["events"].append(ev)
            if len(run["events"]) > 5000:
                run["events"] = run["events"][-4000:]
            try:
                with open(run["log"], "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            except OSError:
                pass
            cond = run.get("cond")
        if cond is not None:
            with cond:
                cond.notify_all()

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self.lock:
            r = self.runs.get(run_id)
            if r is not None:
                return r
        p = self.log_path(run_id)
        if not p.exists():
            return None
        events = []
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass
        except OSError:
            return None
        meta = {}
        try:
            meta = json.loads(self.meta_path(run_id).read_text(encoding="utf-8"))
        except Exception:
            pass
        return {
            "id": run_id, "events": events, "seq": events[-1]["seq"] if events else 0,
            "status": meta.get("status") or "lost", "log": str(p), "cond": None,
            "uid": meta.get("uid"), "chat_id": meta.get("chat_id"),
        }

    def events_after(self, run: dict[str, Any], cursor: int) -> list[dict[str, Any]]:
        with self.lock:
            return [e for e in run.get("events", []) if int(e.get("seq") or 0) > cursor]

    def cleanup(self) -> None:
        now = time.time()
        with self.lock:
            for rid, r in list(self.runs.items()):
                if r.get("status") != "running" and now - float(r.get("created") or 0) > AGENT_KEEP_S:
                    self.runs.pop(rid, None)

    def generate_image(self, uid: str, a: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        prompt = str(a.get("prompt") or "").strip()
        if not prompt:
            return {"error": "prompt 不能为空"}, None
        base = str((self._get_cfg().get("spark") or {}).get("base_url") or "https://spark.ssemarket.cn").rstrip("/")
        key = self._spark_key()
        size = normalize_image_size(a.get("size"))
        try:
            steps = int(a.get("steps") or 8)
        except Exception:
            steps = 8
        steps = max(1, min(steps, 8))
        refs = [str(x) for x in (a.get("refs") or []) if str(x).startswith(("http://", "https://"))][:1]
        payload: dict[str, Any] = {"prompt": prompt, "size": size, "steps": steps}
        path = "/image/v1/images/generations"
        if refs:
            try:
                with urllib.request.urlopen(urllib.request.Request(refs[0], headers={"User-Agent": "Mozilla/5.0"}),
                                            timeout=30) as rr:
                    raw = rr.read(20 * 1024 * 1024)
                payload["image"] = "data:image/png;base64," + base64.b64encode(raw).decode()
                path = "/image/v1/images/edits"
            except Exception:
                pass

        def call(p: str, data_obj: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                base + p,
                data=json.dumps(data_obj).encode(),
                headers={
                    "Content-Type": "application/json",
                    **({"Authorization": "Bearer " + key} if key else {}),
                },
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read().decode("utf-8", "replace"))

        try:
            data = call(path, payload)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            if path.endswith("/edits"):
                payload.pop("image", None)
                try:
                    data = call("/image/v1/images/generations", payload)
                except urllib.error.HTTPError as e2:
                    body2 = e2.read().decode("utf-8", "replace")[:500]
                    return {"error": f"生图服务 {e2.code}: {body2}（参考图版本也失败：{body}）"}, None
                except Exception as e2:  # noqa: BLE001
                    return {"error": f"生图请求失败: {e2!r}（参考图版本也失败：{body}）"}, None
            else:
                return {"error": f"生图服务 {e.code}: {body}"}, None
        except Exception as e:  # noqa: BLE001
            return {"error": f"生图请求失败: {e!r}"}, None
        d = (data.get("data") or [{}])[0]
        b64 = d.get("b64_json")
        if not b64:
            return {"error": "生图服务没有返回图片数据"}, None
        payload_bytes = base64.b64decode(b64)
        name = f"{int(time.time())}-{uuid.uuid4().hex[:6]}.png"
        (self._ws_dir(uid) / "images" / name).write_bytes(payload_bytes)
        url = self._ws_image_url(uid, name)
        return {
            "ok": True, "seed": d.get("seed"), "image_url": url, "path": f"images/{name}",
            "size": size, "steps": steps, "note": "图片已生成并显示在对话里",
        }, url

    def execute_tool(self, uid: str, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
        a = args or {}
        if name == "list_files":
            entries = self._ws_tree(uid)
            base = str(a.get("path") or "").strip().strip("/")
            if base:
                entries = [e for e in entries if e["path"] == base or e["path"].startswith(base + "/")]
            return {"entries": [e["path"] + ("/" if e["dir"] else "") for e in entries]}, None
        if name == "read_file":
            f = self._ws_path(uid, str(a.get("path") or ""))
            if not f.is_file():
                return {"error": "没有这个文件"}, None
            raw = f.read_bytes()
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".pdf", ".docx", ".xlsx", ".xls", ".pptx"):
                return {"path": a.get("path"), "binary": True, "bytes": len(raw)}, None
            return {"path": a.get("path"), "text": raw.decode("utf-8", "replace")[:40000]}, None
        if name == "write_file":
            f = self._ws_path(uid, str(a.get("path") or ""))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(str(a.get("text") or ""), encoding="utf-8")
            return {"ok": True, "path": a.get("path"), "bytes": len(str(a.get("text") or ""))}, None
        if name == "edit_file":
            f = self._ws_path(uid, str(a.get("path") or ""))
            text = f.read_text(encoding="utf-8", errors="replace") if f.is_file() else ""
            old = str(a.get("old_text") or "")
            if not old:
                return {"ok": False, "error": "old_text 不能为空"}, None
            at = text.find(old)
            if at < 0:
                return {"ok": False, "error": "没找到 old_text（先 read_file 确认原文，包括缩进）"}, None
            next_text = text[:at] + str(a.get("new_text") or "") + text[at + len(old):]
            f.write_text(next_text, encoding="utf-8")
            return {"ok": True, "path": a.get("path"), "replaced_at": at}, None
        if name == "search_files":
            return {"hits": self._ws_search(uid, str(a.get("q") or ""))}, None
        if name == "run_code":
            r = self._run_code(
                uid, str(a.get("env") or "python"), str(a.get("code") or ""),
                float(a.get("timeout") or 60), files=a.get("files"),
                in_place=bool(a.get("in_place")), cwd_rel=a.get("cwd") or None,
                force=bool(a.get("force")),
            )
            return r, None
        if name == "start_job":
            return self._job_start(
                uid, str(a.get("env") or "lab"), a.get("args") or [],
                cwd_rel=a.get("cwd") or None, timeout_s=float(a.get("timeout") or 1800),
                force=bool(a.get("force")),
            ), None
        if name == "job_status":
            return self._job_status(uid, str(a.get("id") or ""), int(a.get("offset") or 0)), None
        if name == "job_stop":
            return self._job_stop(uid, str(a.get("id") or "")), None
        if name == "kb_add":
            return self._kb_add(uid, str(a.get("name") or ""), text=a.get("text"), path=a.get("path"), url=a.get("url")), None
        if name == "kb_search":
            return self._kb_search(uid, str(a.get("q") or ""), int(a.get("k") or 6)), None
        if name == "search_web":
            return self._tool_search(str(a.get("q") or ""), 5), None
        if name == "fetch_url":
            return self._tool_fetch(str(a.get("url") or ""), 8000), None
        if name == "image_search":
            return self._tool_image_search(str(a.get("q") or ""), 6), None
        if name == "service_status":
            cur = self._concurrency()
            return {
                "lanes": [{"label": l.get("label"), "up": l.get("up"), "model": (l.get("engine") or {}).get("model")}
                          for l in cur.get("lanes", [])],
                "services": [{"label": s.get("label"), "up": s.get("up"), "calls": s.get("calls")}
                             for s in cur.get("services", [])],
                "gpus": [{"index": g.get("index"), "used_gib": round((g.get("used_mib") or 0) / 1024, 1),
                          "util": g.get("util")} for g in cur.get("gpus", [])],
            }, None
        if name == "generate_image":
            return self.generate_image(uid, a)
        return {"error": f"unknown tool {name}"}, None

    def engine_stream(self, up: str, body: dict[str, Any]):
        if self._stream_override is not None:
            yield from self._stream_override(up, body)
            return
        req = urllib.request.Request(
            up + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "x-api-key": self._get_api_key()},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    yield json.loads(data)
                except Exception:
                    continue

    def worker(self, run: dict[str, Any]) -> None:
        uid = run["uid"]
        messages = list(run["messages"])
        model = run["model"]
        up = self._resolve_upstream(model)
        empty_retry = 0
        length_retry = 0
        try:
            for rnd in range(1, int(run.get("max_rounds") or AGENT_MAX_ROUNDS) + 1):
                if run["cancel"].is_set():
                    self.emit(run, "cancelled")
                    run["status"] = "cancelled"
                    return
                run["round"] = rnd
                body: dict[str, Any] = {
                    "model": model, "messages": messages, "stream": True,
                    "tools": AGENT_TOOL_SCHEMAS, "tool_choice": "auto",
                    "max_tokens": 16384, "temperature": 0,
                }
                if run.get("params"):
                    body.update({
                        k: v for k, v in run["params"].items()
                        if k in ("temperature", "top_p", "top_k", "reasoning_effort", "max_tokens")
                    })
                content_parts, reasoning_parts = [], []
                calls: dict[int, dict[str, Any]] = {}
                finish = None
                usage = None
                for j in self.engine_stream(up, body):
                    if run["cancel"].is_set():
                        break
                    if j.get("usage"):
                        usage = j["usage"]
                        self.emit(run, "usage", usage=usage)
                    ch0 = (j.get("choices") or [{}])[0]
                    if ch0.get("finish_reason"):
                        finish = ch0["finish_reason"]
                    d = ch0.get("delta") or {}
                    if d.get("reasoning_content"):
                        piece = d["reasoning_content"]
                        reasoning_parts.append(piece)
                        self.emit(run, "reasoning", content=piece, round=rnd)
                    if d.get("content"):
                        piece = d["content"]
                        content_parts.append(piece)
                        self.emit(run, "content", content=piece, round=rnd)
                    for tc in d.get("tool_calls") or []:
                        idx = int(tc.get("index") or 0)
                        cur = calls.setdefault(idx, {
                            "id": tc.get("id") or f"call_{rnd}_{idx}",
                            "name": "", "arguments": "",
                        })
                        if tc.get("id"):
                            cur["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            cur["name"] += fn["name"]
                        if fn.get("arguments"):
                            cur["arguments"] += fn["arguments"]
                content = "".join(content_parts)
                reasoning = "".join(reasoning_parts)
                if run["cancel"].is_set():
                    run["status"] = "cancelled"
                    self.emit(run, "cancelled")
                    return
                if not calls:
                    if not content.strip() and reasoning.strip() and empty_retry < 1:
                        empty_retry += 1
                        messages.append({"role": "assistant", "content": ""})
                        messages.append({"role": "user", "content": EMPTY_HINT_FOR_AGENT})
                        continue
                    if finish == "length" and content.strip() and length_retry < 2:
                        length_retry += 1
                        messages.append({"role": "assistant", "content": content})
                        messages.append({"role": "user", "content": CONTINUE_HINT_FOR_AGENT})
                        continue
                    run["usage"] = usage
                    self.emit(run, "done", finish=finish or "stop", usage=usage, round=rnd)
                    run["status"] = "done"
                    run["finished"] = time.time()
                    return
                tool_calls = []
                for idx in sorted(calls):
                    c = calls[idx]
                    try:
                        args = json.loads(c["arguments"] or "{}")
                    except Exception:
                        args = {}
                    tool_calls.append({
                        "id": c["id"], "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                    })
                    self.emit(run, "tool_call", id=c["id"], name=c["name"], arguments=args, round=rnd)
                messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
                for idx in sorted(calls):
                    c = calls[idx]
                    if run["cancel"].is_set():
                        break
                    try:
                        args = json.loads(c["arguments"] or "{}")
                    except Exception:
                        args = {}
                    t0 = time.perf_counter()
                    try:
                        result, image = self.execute_tool(uid, c["name"], args)
                        ok = not (isinstance(result, dict) and result.get("error"))
                    except Exception as e:  # noqa: BLE001
                        result, image, ok = {"error": f"{type(e).__name__}: {e}"}, None, False
                    text = json.dumps(result, ensure_ascii=False)
                    self.emit(
                        run, "tool_result", id=c["id"], name=c["name"], ok=ok, text=text,
                        image=image, ms=round((time.perf_counter() - t0) * 1000), round=rnd,
                    )
                    messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})
            run["status"] = "done"
            self.emit(run, "done", finish="limit", usage=None, round=run.get("round"))
            run["finished"] = time.time()
        except Exception as e:  # noqa: BLE001
            run["status"] = "error"
            run["error"] = f"{type(e).__name__}: {e}"
            self.emit(run, "error", message=run["error"])
            run["finished"] = time.time()
        finally:
            self.write_meta(run)

    def start(
        self,
        uid: str,
        chat_id: str,
        model: str,
        messages: list[dict[str, Any]],
        max_rounds: int = AGENT_MAX_ROUNDS,
        params: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages 不能为空")
        if len(json.dumps(messages, ensure_ascii=False)) > 4 * 1024 * 1024:
            raise ValueError("上下文过大（上限 4MB）")
        rid = "ar" + uuid.uuid4().hex[:16]
        run = {
            "id": rid, "uid": uid, "chat_id": chat_id, "model": model,
            "messages": messages, "max_rounds": max_rounds, "params": params or {},
            "status": "running", "seq": 0, "events": [], "created": time.time(),
            "log": str(self.log_path(rid)), "cancel": threading.Event(),
        }
        run["cond"] = threading.Condition(self.lock)
        with self.lock:
            self.runs[rid] = run
        self.write_meta(run)
        self.cleanup()
        threading.Thread(target=self.worker, args=(run,), daemon=True).start()
        return rid
