"""Apps-Workspace 文件空间、LLM Lab 副本管理、签名图片链接与全文检索。"""
from __future__ import annotations

import hashlib
import hmac
import json
import shutil
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable


SKILL_MAX = 64 * 1024
LAB_SKIP_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".venv", "venv"}
LAB_SKIP_FILES = {".DS_Store"}
WS_HIDE_PARTS = {
    "__pycache__", "node_modules", ".git", ".venv", "venv", ".ipynb_checkpoints",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".cache", ".tox",
}
WS_HIDE_SUFFIX = {".pyc", ".pyo"}
TEXT_SEARCH_EXT = {
    ".md", ".txt", ".json", ".yaml", ".yml", ".js", ".ts", ".py", ".css", ".html",
    ".csv", ".log", ".toml", ".sh", ".vue",
}


def ws_safe(name: str) -> str:
    name = str(name or "").strip()
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError("非法文件名")
    return name


class WorkspaceFiles:
    def __init__(
        self,
        get_cfg: Callable[[], dict[str, Any]],
        get_api_key: Callable[[], str],
        log_fn: Callable[..., None],
    ) -> None:
        self._get_cfg = get_cfg
        self._get_api_key = get_api_key
        self._log = log_fn
        self.ws_lock = threading.Lock()
        self.lab_lock = threading.Lock()

    def ws_root(self) -> Path:
        return Path(self._get_cfg().get("workspace_root") or "/home/cloud/workspaces")

    def lab_cfg(self) -> dict[str, Any]:
        lab = self._get_cfg().get("lab") or {}
        return {
            "template": Path(lab.get("template") or "/home/cloud/apps/workspace/runtime/llm-study-lab"),
            "dirname": str(lab.get("dirname") or "llm-study-lab"),
            "python": str(lab.get("python") or "/home/cloud/apps/workspace/runtime/llm-lab/.venv/bin/python"),
            "gpu": str(lab.get("gpu") or "2"),
            "enabled": bool(lab.get("enabled", True)),
        }

    def lab_dir(self, uid: str) -> Path:
        return self.ws_root() / uid / self.lab_cfg()["dirname"]

    def ensure_lab(self, uid: str, force: bool = False, backup: bool = True) -> Path:
        cfg = self.lab_cfg()
        dest = self.lab_dir(uid)
        marker = dest / ".lab-seeded"
        with self.lab_lock:
            if cfg["enabled"] and force and dest.exists():
                if backup:
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    dest.rename(dest.with_name(dest.name + f".bak-{stamp}"))
                else:
                    shutil.rmtree(dest, ignore_errors=True)
            src = cfg["template"]
            if not cfg["enabled"]:
                return dest
            if marker.exists():
                if src.is_dir() and (src / ".git").is_dir() and not (dest / ".git").exists():
                    try:
                        shutil.copytree(src / ".git", dest / ".git", dirs_exist_ok=True)
                    except OSError as e:
                        self._log(f"lab .git repair failed for {uid}: {e!r}")
                return dest
            if not src.is_dir():
                self._log(f"lab template missing: {src}")
                dest.mkdir(parents=True, exist_ok=True)
                return dest
            tmp = dest.with_name(dest.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True, exist_ok=True)
            for p in src.rglob("*"):
                rel = p.relative_to(src)
                if any(part in LAB_SKIP_DIRS for part in rel.parts):
                    continue
                if p.name in LAB_SKIP_FILES or p.suffix in (".pyc", ".pyo") or p.name.endswith(".tar.gz"):
                    continue
                target = tmp / rel
                if p.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                elif p.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        shutil.copy2(p, target)
                    except OSError:
                        pass
            (tmp / "AGENTS.md").write_text(
                "# LLM Lab 工作区说明（给 Agent）\n\n"
                "这是你的个人副本，模板来自 ~/llm-study-lab。\n\n"
                "- 环境：`python main.py doctor` 自检；`source activate.sh` 或直接用 lab 环境运行。\n"
                "- 测试：`pytest -m stage1 -q` … `pytest -m stage7 -q`；每完成一个阶段就跑对应测试。\n"
                "- 骨架：`minillm/` 里 27 个 `TODO(sX-yyy)`；参考答案在 git 分支 `solution`。\n"
                "- 训练产物写在本目录（checkpoints/、data/），不要写到 /tmp。\n"
                "- 改代码前先读 `START_HERE.md` 与 `docs/`；不要删测试来让它变绿。\n",
                encoding="utf-8",
            )
            (tmp / ".lab-seeded").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"), encoding="utf-8")
            dest.mkdir(parents=True, exist_ok=True)
            for child in list(dest.iterdir()):
                if child.name == ".lab-seeded":
                    continue
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            for child in list(tmp.iterdir()):
                child.rename(dest / child.name)
            shutil.rmtree(tmp, ignore_errors=True)
        return dest

    def ws_dir(self, uid: str) -> Path:
        d = self.ws_root() / uid
        (d / "skills").mkdir(parents=True, exist_ok=True)
        (d / "images").mkdir(parents=True, exist_ok=True)
        try:
            self.ensure_lab(uid)
        except Exception as e:  # noqa: BLE001
            self._log(f"ensure_lab({uid}) failed: {e!r}")
        return d

    def ws_skills(self, uid: str) -> list[dict[str, Any]]:
        d = self.ws_dir(uid) / "skills"
        out = []
        for f in sorted(d.glob("*.md")):
            try:
                head = f.read_text(encoding="utf-8", errors="replace")[:400]
            except Exception:
                head = ""
            title = head.splitlines()[0].lstrip("# ").strip() if head else f.stem
            out.append({
                "name": f.stem, "file": f.name, "title": title[:80],
                "size": f.stat().st_size, "updated": f.stat().st_mtime,
            })
        return out

    def ws_mcp(self, uid: str) -> list[dict[str, Any]]:
        p = self.ws_dir(uid) / "mcp.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def ws_write_mcp(self, uid: str, servers: list[dict[str, Any]]) -> None:
        p = self.ws_dir(uid) / "mcp.json"
        p.write_text(json.dumps(servers, ensure_ascii=False, indent=1), encoding="utf-8")

    def ws_img_sig(self, uid: str, name: str, exp: int) -> str:
        return hmac.new(
            self._get_api_key().encode(),
            f"{uid}|{name}|{exp}".encode(),
            hashlib.sha256,
        ).hexdigest()[:32]

    def ws_image_url(self, uid: str, name: str, days: int = 7) -> str:
        exp = int(time.time()) + days * 86400
        return (
            f"/workspace/image?uid={urllib.parse.quote(uid)}&name={urllib.parse.quote(name)}"
            f"&exp={exp}&sig={self.ws_img_sig(uid, name, exp)}"
        )

    def ws_images(self, uid: str) -> list[dict[str, Any]]:
        d = self.ws_dir(uid) / "images"
        out = []
        for f in sorted(d.glob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True)[:60]:
            out.append({
                "name": f.name, "size": f.stat().st_size, "updated": f.stat().st_mtime,
                "url": self.ws_image_url(uid, f.name),
            })
        return out

    def ws_path(self, uid: str, rel: str) -> Path:
        rel = (rel or "").strip().lstrip("/")
        if rel in ("", "."):
            return self.ws_dir(uid)
        parts = [x for x in rel.split("/") if x not in ("", ".")]
        if any(x == ".." or x.startswith(".") for x in parts):
            raise ValueError("非法路径")
        return self.ws_dir(uid).joinpath(*parts)

    def ws_tree(self, uid: str, max_entries: int = 4000) -> list[dict[str, Any]]:
        root = self.ws_dir(uid)
        out = []
        for p in sorted(root.rglob("*")):
            if len(out) >= max_entries:
                break
            rel = p.relative_to(root).as_posix()
            if any(part.startswith(".") or part in WS_HIDE_PARTS for part in rel.split("/")):
                continue
            if p.suffix.lower() in WS_HIDE_SUFFIX:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            out.append({
                "path": rel, "dir": p.is_dir(),
                "size": 0 if p.is_dir() else st.st_size, "mtime": st.st_mtime,
            })
        return out

    def ws_search(self, uid: str, q: str, limit: int = 60) -> list[dict[str, Any]]:
        q = (q or "").strip()
        if not q:
            return []
        root = self.ws_dir(uid)
        out = []
        low = q.lower()
        for f in root.rglob("*"):
            if len(out) >= limit:
                break
            if not f.is_file() or f.suffix.lower() not in TEXT_SEARCH_EXT:
                continue
            try:
                rel = f.relative_to(root).as_posix()
            except ValueError:
                continue
            if any(part.startswith(".") for part in rel.split("/")):
                continue
            try:
                if f.stat().st_size > 1024 * 1024:
                    continue
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if low in line.lower():
                    out.append({"path": rel, "line": i, "text": line.strip()[:200]})
                    if len(out) >= limit:
                        break
        return out

    def ws_meta(
        self,
        uid: str,
        kb_list_fn: Callable[[str], dict[str, Any]],
        job_list_fn: Callable[[str, int], list[dict[str, Any]]],
    ) -> dict[str, Any]:
        d = self.ws_dir(uid)
        cfg = self.lab_cfg()
        return {
            "user": uid,
            "root": str(d),
            "skills": self.ws_skills(uid),
            "mcp": [{"name": s.get("name"), "url": s.get("url")} for s in self.ws_mcp(uid)],
            "images": self.ws_images(uid),
            "lab": {
                "dir": cfg["dirname"], "python": cfg["python"], "gpu": cfg["gpu"],
                "exists": self.lab_dir(uid).is_dir(),
            },
            "kb": kb_list_fn(uid),
            "jobs": job_list_fn(uid, 10),
        }
