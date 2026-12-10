"""Apps 层代码沙盒执行与后台训练/长跑任务管理器（从 rag_proxy.py 剥离）。"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable


DEFAULT_SANDBOX = {
    "root": "/home/cloud/apps/workspace/runtime/sandbox/run",
    "envs": [
        {"id": "python", "label": "Python（标准库）", "argv": ["/usr/bin/python3", "-I"], "ext": "py",
         "note": "系统 Python 3.12，只有标准库"},
        {"id": "ds", "label": "Python 数据科学", "argv": ["/home/cloud/apps/workspace/runtime/sandbox/img/venv/bin/python", "-I"], "ext": "py",
         "note": "numpy / pandas / matplotlib（共享同一个镜像 venv）"},
        {"id": "node", "label": "Node.js", "argv": ["/usr/bin/node"], "ext": "js", "note": "node 18"},
        {"id": "cpp", "label": "C++17（g++）", "argv": [], "ext": "cpp", "compile": True,
         "note": "g++ -O2 -std=c++17；编译后直接运行"},
        {"id": "lab", "label": "LLM Lab（PyTorch 2.6 / CUDA）", "argv": [], "ext": "py", "lab": True,
         "note": "llm-lab 的 venv（torch 2.6+cu124），默认用 GPU2；可跑 main.py / pytest"},
    ],
}


class _CompileFailed(Exception):
    pass


def gpu_pressure(gpu_id: str) -> tuple[bool, str]:
    """看压力文件里这张卡的读数（不是全机均值）。信号过期按未知处理（放行，别误伤）。"""
    try:
        p = json.loads(Path("/shared/pressure/pressure.json").read_text())
        if time.time() - float(p.get("ts") or 0) > 30:
            return True, ""
        idx = int(gpu_id)
        for c in p.get("gpu_cards") or []:
            if int(c.get("index", -1)) == idx:
                mem, util = float(c.get("mem") or 0), float(c.get("util") or 0)
                if mem >= 0.95 or util >= 0.98:
                    return False, f"GPU{idx} 忙（显存 {mem:.0%} / 利用率 {util:.0%}）"
                return True, ""
    except Exception:
        pass
    return True, ""


def write_project_files(work: Path, files: Any) -> list[str]:
    """把 {相对路径: 内容} 写进工作目录。路径必须留在目录内。"""
    written = []
    if not isinstance(files, dict):
        return written
    if len(files) > 64:
        raise ValueError("文件太多（上限 64 个）")
    total = 0
    for rel, content in files.items():
        rel = str(rel or "").lstrip("/")
        parts = [x for x in rel.split("/") if x not in ("", ".")]
        if not rel or any(x == ".." or x.startswith(".") for x in parts):
            raise ValueError(f"非法文件路径: {rel}")
        text = str(content or "")
        total += len(text)
        if total > 4_000_000:
            raise ValueError("文件总大小超过 4MB")
        f = work.joinpath(*parts)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
        written.append(rel)
    return written


def pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


class SandboxManager:
    """代码沙盒与后台任务执行器（依赖通过回调注入，零全局耦合）。"""

    def __init__(
        self,
        get_lab_cfg: Callable[[], dict],
        get_ws_dir: Callable[[str], Path],
        resolve_ws_path: Callable[[str, str], Path],
        sandbox_cfg: dict | None = None,
        job_max_running: int = 2,
    ) -> None:
        self._get_lab_cfg = get_lab_cfg
        self._get_ws_dir = get_ws_dir
        self._resolve_ws_path = resolve_ws_path
        self.sandbox = sandbox_cfg if sandbox_cfg is not None else dict(DEFAULT_SANDBOX)
        self.jobs: dict[str, dict] = {}
        self.jobs_lock = threading.Lock()
        self.job_max_running = job_max_running

    def env_spec(self, env_id: str) -> dict:
        env = next((e for e in self.sandbox["envs"] if e["id"] == env_id), None)
        if env is None:
            raise ValueError(f"没有这个环境: {env_id}")
        return env

    def env_argv(self, env: dict) -> list[str]:
        if env.get("lab"):
            return [self._get_lab_cfg()["python"]]
        return list(env.get("argv") or [])

    @staticmethod
    def sandbox_limits(timeout_s: float, lab: bool = False):
        import resource

        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (int(timeout_s) + 2, int(timeout_s) + 5))
            mem = (24 if lab else 6) << 30
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
            fsize = (512 if lab else 20) << 20
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
            resource.setrlimit(resource.RLIMIT_NOFILE, (1024 if lab else 256, 1024 if lab else 256))

        return limits

    def sandbox_envvars(self, env: dict, work: Path) -> dict:
        e = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(work if not env.get("lab") else Path("/home/cloud")),
            "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "4",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "4",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        if env.get("lab"):
            e["CUDA_VISIBLE_DEVICES"] = self._get_lab_cfg()["gpu"]
            e["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            e["HF_HOME"] = "/home/cloud/.cache/huggingface"
        return e

    def run_code(
        self,
        uid: str,
        env_id: str,
        code: str,
        timeout_s: float = 30.0,
        files=None,
        stdin: str = "",
        in_place: bool = False,
        cwd_rel: str | None = None,
        force: bool = False,
    ) -> dict:
        env = self.env_spec(env_id)
        code = str(code or "")
        if len(code) > 400_000:
            raise ValueError("代码太长（上限 400KB）")
        timeout_s = max(1.0, min(float(timeout_s or 30), 600.0 if env.get("lab") or in_place else 120.0))
        if env.get("lab") and not force:
            ok, why = gpu_pressure(self._get_lab_cfg()["gpu"])
            if not ok:
                raise ValueError(f"GPU 压力过高，暂不启动训练/推理：{why}。需要立即运行请传 force=true")

        if in_place:
            work = self._resolve_ws_path(uid, cwd_rel or self._get_lab_cfg()["dirname"])
            if not work.is_dir():
                raise ValueError("工作目录不存在")
            write_project_files(work, files or {})
            run_file = work / ".agent-run.py"
            if code.strip():
                run_file.write_text(code, encoding="utf-8")
            cleanup = [run_file] if code.strip() else []
        else:
            base = Path(self.sandbox["root"]) / re.sub(r"[^A-Za-z0-9_.-]", "_", uid)
            base.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="run-", dir=str(base)))
            cleanup = []
            write_project_files(work, files or {})
            run_file = work / f"main.{env['ext']}"
            if code.strip() or not files:
                run_file.write_text(code, encoding="utf-8")

        t0 = time.perf_counter()
        timed_out = False
        out = err = ""
        rc = -1
        try:
            if env.get("compile"):
                sources = sorted(str(p) for p in work.rglob("*") if p.suffix.lower() in (".cpp", ".cc", ".cxx", ".c"))
                if not sources:
                    sources = [str(run_file)]
                exe = work / "main.bin"
                cc = subprocess.run(
                    ["/usr/bin/g++", "-O2", "-std=c++17", "-pthread", *sources, "-o", str(exe)],
                    cwd=str(work), capture_output=True, text=True, errors="replace",
                    env=self.sandbox_envvars(env, work), timeout=min(timeout_s, 120),
                )
                if cc.returncode != 0:
                    out, err, rc = cc.stdout, cc.stderr, cc.returncode
                    raise _CompileFailed
                argv = [str(exe)]
            else:
                argv = [*self.env_argv(env)]
                target = str(run_file) if (code.strip() or not files) else None
                if target:
                    argv.append(target)
                else:
                    for name in ("main.py", "app.py", "index.js", "main.cpp"):
                        if (work / name).exists():
                            argv.append(str(work / name))
                            break
                if not target and len(argv) == len(self.env_argv(env)):
                    raise ValueError("没有入口文件：请给 code，或 files 里放 main.py")
            r = subprocess.run(
                argv, cwd=str(work), timeout=timeout_s, input=stdin or None,
                capture_output=True, text=True, errors="replace",
                env=self.sandbox_envvars(env, work),
                preexec_fn=self.sandbox_limits(timeout_s, bool(env.get("lab") or in_place)),
            )
            out, err, rc = r.stdout, r.stderr, r.returncode
        except subprocess.TimeoutExpired as e:
            timed_out = True
            out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            rc = -1
        except _CompileFailed:
            pass
        finally:
            for f in cleanup:
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass

        produced = []
        if not in_place:
            try:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                dest = self._get_ws_dir(uid) / "runs" / stamp
                for f in sorted(work.rglob("*")):
                    if not f.is_file() or f.name in {run_file.name, "main.bin"}:
                        continue
                    rel = f.relative_to(work).as_posix()
                    if any(part.startswith(".") for part in rel.split("/")):
                        continue
                    target = dest / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
                    produced.append(f"runs/{stamp}/{rel}")
            except Exception:  # noqa: BLE001
                produced = []
            finally:
                shutil.rmtree(work, ignore_errors=True)

        return {
            "env": env_id, "exit": rc, "timed_out": timed_out, "files": produced,
            "cwd": str(work), "in_place": in_place,
            "ms": round((time.perf_counter() - t0) * 1000),
            "stdout": out[-64000:], "stderr": err[-32000:],
        }

    def jobs_root(self, uid: str) -> Path:
        d = self._get_ws_dir(uid) / "runs" / "jobs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def job_read_meta(self, uid: str, jid: str) -> dict | None:
        p = self.jobs_root(uid) / f"{jid}.json"
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def job_write_meta(self, uid: str, jid: str, meta: dict) -> None:
        p = self.jobs_root(uid) / f"{jid}.json"
        try:
            p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass

    def job_argv(self, env: dict, args: list[str]) -> list[str]:
        if not args:
            raise ValueError("缺少命令")
        head = args[0]
        py = self._get_lab_cfg()["python"] if env.get("lab") else (self.env_argv(env) or ["/usr/bin/python3"])[0]
        if head in ("python", "python3"):
            return [py, *args[1:]]
        if head in ("pytest",):
            return [py, "-m", "pytest", *args[1:]]
        if head in ("pip",):
            return [py, "-m", "pip", *args[1:]]
        if head == "node":
            return ["/usr/bin/node", *args[1:]]
        if head in ("g++", "gcc"):
            return ["/usr/bin/" + head, *args[1:]]
        if head in ("bash", "sh"):
            return ["/bin/bash", *args[1:]]
        if head.endswith((".py", ".pyi")):
            return [py, *args]
        return args

    def job_start(
        self,
        uid: str,
        env_id: str,
        args,
        files=None,
        cwd_rel: str | None = None,
        timeout_s: float = 1800.0,
        force: bool = False,
    ) -> dict:
        env = self.env_spec(env_id)
        if isinstance(args, str):
            args = shlex.split(args)
        args = [str(x) for x in (args or [])]
        timeout_s = max(10.0, min(float(timeout_s or 1800), 21600.0))
        if env.get("lab") and not force:
            ok, why = gpu_pressure(self._get_lab_cfg()["gpu"])
            if not ok:
                raise ValueError(f"GPU 压力过高，暂不启动：{why}。需要立即运行请传 force=true")
        with self.jobs_lock:
            running = [j for j in self.jobs.values() if j.get("uid") == uid and j.get("status") == "running"]
            if len(running) >= self.job_max_running:
                raise ValueError(f"你已有 {len(running)} 个后台任务在跑（上限 {self.job_max_running}），先等它结束或停掉一个")
        cwd = self._resolve_ws_path(uid, cwd_rel or self._get_lab_cfg()["dirname"])
        if not cwd.is_dir():
            raise ValueError("工作目录不存在")
        write_project_files(cwd, files or {})
        jid = "j" + uuid.uuid4().hex[:10]
        log = self.jobs_root(uid) / f"{jid}.log"
        argv = self.job_argv(env, args)
        meta = {
            "id": jid, "uid": uid, "env": env_id, "args": args, "argv": argv,
            "cwd": str(cwd), "started": time.time(), "status": "running", "exit": None,
            "log": str(log), "timeout_s": timeout_s,
        }
        lf = open(log, "ab", buffering=0)
        try:
            proc = subprocess.Popen(
                argv, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=self.sandbox_envvars(env, cwd),
                preexec_fn=self.sandbox_limits(timeout_s, bool(env.get("lab"))),
                start_new_session=True,
            )
        except Exception:
            lf.close()
            raise
        meta["pid"] = proc.pid
        with self.jobs_lock:
            self.jobs[jid] = {**meta, "proc": proc, "logfh": lf}
        self.job_write_meta(uid, jid, meta)

        def watch():
            try:
                rc = proc.wait(timeout=timeout_s)
                status = "done" if rc == 0 else "failed"
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
                rc = proc.wait()
                status = "timeout"
            except Exception:
                rc, status = -1, "failed"
            finally:
                try:
                    lf.close()
                except Exception:
                    pass
                with self.jobs_lock:
                    cur = self.jobs.get(jid)
                    if cur is not None:
                        cur.update({"status": status, "exit": rc, "finished": time.time(), "proc": None})
                m = self.job_read_meta(uid, jid) or meta
                m.update({"status": status, "exit": rc, "finished": time.time()})
                self.job_write_meta(uid, jid, m)

        threading.Thread(target=watch, daemon=True).start()
        return {"id": jid, "status": "running", "pid": proc.pid, "log": f"runs/jobs/{jid}.log"}

    def job_status(self, uid: str, jid: str, offset: int = 0, max_bytes: int = 200_000) -> dict:
        with self.jobs_lock:
            j = self.jobs.get(jid)
            if j is not None and j.get("uid") != uid:
                j = None
        if j is None:
            m = self.job_read_meta(uid, jid)
            if not m:
                raise ValueError("没有这个任务")
            if m.get("status") == "running" and m.get("pid") and not pid_alive(m["pid"]):
                m.update({"status": "lost", "finished": time.time()})
                self.job_write_meta(uid, jid, m)
            j = m
        p = Path(j.get("log") or "")
        size = p.stat().st_size if p.exists() else 0
        offset = max(0, min(int(offset or 0), size))
        raw = b""
        try:
            with open(p, "rb") as f:
                f.seek(offset)
                raw = f.read(min(max_bytes, max(0, size - offset)))
            log = raw.decode("utf-8", "replace")
        except OSError:
            log = ""
        out = {k: j.get(k) for k in ("id", "status", "exit", "pid", "env", "args", "cwd",
                                     "started", "finished", "timeout_s")}
        out.update({"size": size, "offset": offset, "next_offset": offset + len(raw), "log": log})
        return out

    def job_stop(self, uid: str, jid: str) -> dict:
        with self.jobs_lock:
            j = self.jobs.get(jid)
            if j is not None and j.get("uid") != uid:
                j = None
            proc = j.get("proc") if j else None
        if j is None:
            m = self.job_read_meta(uid, jid)
            if not m:
                raise ValueError("没有这个任务")
            pid = m.get("pid")
            if pid and m.get("status") == "running":
                try:
                    os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
                except Exception:
                    pass
            return {"id": jid, "stopped": True}
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        return {"id": jid, "stopped": True}

    def job_list(self, uid: str, limit: int = 30) -> list:
        out = []
        seen = set()
        with self.jobs_lock:
            for j in self.jobs.values():
                if j.get("uid") == uid and j.get("status") == "running":
                    out.append({k: j.get(k) for k in ("id", "status", "exit", "pid", "env", "args",
                                                      "started", "finished", "timeout_s")})
                    seen.add(j["id"])
        for p in sorted(self.jobs_root(uid).glob("j*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if m.get("id") in seen:
                continue
            if m.get("status") == "running" and m.get("pid") and not pid_alive(m["pid"]):
                m.update({"status": "lost", "finished": time.time()})
                self.job_write_meta(uid, m["id"], m)
            out.append({k: m.get(k) for k in ("id", "status", "exit", "pid", "env", "args",
                                              "started", "finished", "timeout_s")})
            if len(out) >= limit:
                break
        return out
