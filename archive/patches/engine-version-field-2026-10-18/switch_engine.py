#!/usr/bin/env python3
# 文件职责总述：
# 本脚本是 SSEStraBed 引擎的运维工具：在 legacy / ssebed 两套引擎配置之间按 lane 滚动切换。
# 它写入 active-<lane>.env、经 supervisor 重启程序、做健康检查与 1-token 冒烟，失败自动回滚。
# 默认只打印计划，必须显式加 --yes 才会执行线上变更；密钥只留在 deploy/engines/ 且权限 0600。
"""switch_engine.py - 在多个引擎配置之间丝滑切换（SSEStraBed）

设计目标
========
1. **不改 supervisor.conf**（平台维护，只读）：supervisor 仍然执行
   `/home/cloud/Strata/run-iq3_xxs-{a,b}.sh`，这两个脚本被改成薄分发器，
   从 `~/deploy/engines/active-{a,b}.env` 读取本次要跑的引擎。
2. **按 lane 滚动切换**：A=8091/GPU0，B=8092/GPU1。一次只停一条 lane，
   另一条继续服务；健康检查通过后再切下一条。
3. **失败自动回滚**：切换前保存 active env；启动后等 `/health` + 一次
   1-token 冒烟请求；任何一步失败就恢复旧 env、重启旧引擎。
4. **配置与密钥留在 deploy/engines/**（0700/0600，不进 git），
   脚本本身不含任何密钥。

前提
====
- 已执行过 `init-profiles`，生成 legacy / ssebed 两套 profile。
- `~/Strata/run-iq3_xxs-{a,b}.sh` 已换成 `deploy/run-a-dispatcher.sh` 的内容
  （见 deploy/README-switch.md）。
- 生产切换需要用户同意；脚本默认只打印计划，必须加 `--yes` 才执行。

示例
====
  python3 deploy/switch_engine.py status
  python3 deploy/switch_engine.py init-profiles
  python3 deploy/switch_engine.py switch ssebed --lanes b --dry-run
  python3 deploy/switch_engine.py switch ssebed --lanes b --yes
  python3 deploy/switch_engine.py switch ssebed --yes
  python3 deploy/switch_engine.py rollback --yes
  python3 deploy/switch_engine.py build ssebed
"""

from __future__ import annotations  # 延迟求值类型注解，允许 list[str] 等写法在旧 Python 上也可用

import argparse  # 命令行参数与子命令解析
import contextlib  # 上下文管理器工具（closing、contextmanager）
import fcntl  # POSIX 文件锁，保证同一时间只有一个切换在跑
import hashlib  # SHA-256，用于记录构建产物的指纹
import json  # 读写 profile / 引擎配置 / HTTP 响应
import os  # 环境变量、文件权限、原子替换
import re  # 从 CMakeLists.txt 解析项目版本号
import shutil  # which()、复制文件
import signal  # 信号处理（当前仅导入备用）
import socket  # 探测端口是否开放
import subprocess  # 调用 supervisorctl / cmake / taskset 等外部命令
import sys  # 进程退出码
import time  # 时间戳、sleep、monotonic 计时
import urllib.error  # HTTP 错误类型
import urllib.request  # 发 HTTP 请求做健康检查/冒烟
from dataclasses import dataclass, field  # 数据类，描述 lane 与 profile
from pathlib import Path  # 面向对象的路径操作

# Project rule: timestamps are Beijing time (the Pod's system clock is UTC).
# 项目规则：日志时间一律北京时间（Pod 系统时钟是 UTC）。
os.environ.setdefault("TZ", "Asia/Shanghai")  # 若未设置时区则设为上海
try:  # time.tzset 仅 POSIX 可用
    time.tzset()  # 让 time.strftime 按新时区生效
except AttributeError:  # non-POSIX; leave the system zone
    pass  # 非 POSIX 平台忽略

ROOT = Path("/home/cloud")  # 用户主目录（持久化盘）
ENG_DIR = ROOT / "deploy" / "engines"  # 引擎 profile / active env 所在目录
PROFILES = ENG_DIR / "profiles"  # 各 profile 的 JSON 定义
LOG_DIR = ROOT / "logs"  # 日志目录
SUPERVISOR_CONF = ROOT / "deploy" / "supervisord.conf"  # 平台维护的 supervisor 配置（只读）
SUPERVISORCTL = shutil.which("supervisorctl") or str(ROOT / ".local/bin/supervisorctl")  # 定位 supervisorctl
API_KEY_FILE = LOG_DIR / "strata-api-key.txt"  # 引擎 API key 文件（不进 git）
STATE_LOCK = ENG_DIR / "switch.lock"  # 切换互斥锁文件
SWITCH_LOG = LOG_DIR / "switch-engine.log"  # 本脚本自身的操作日志

LEGACY_HOME = ROOT / "Strata"  # 原引擎目录
SSEBED_HOME = ROOT / "SSEStraBed"  # 改造后的引擎目录
DEFAULT_PYTHON = LEGACY_HOME / ".venv/bin/python"  # 默认 Python（服务层与工具链）
CMAKE = LEGACY_HOME / ".venv/bin/cmake"  # cmake 可执行文件
NINJA = LEGACY_HOME / ".venv/bin/ninja"  # ninja 构建器
CUDACXX = "/usr/local/cuda/bin/nvcc"  # CUDA 编译器路径

# 两条 lane 的默认参数：端口、CPU 亲和、GPU 编号、supervisor 程序名。
LANE_DEFAULTS = {
    # A 道：快道，GPU0
    "a": {"port": 8091, "taskset": "0-15", "gpu": 0, "program": "strata-a"},
    # B 道：普道，GPU1
    "b": {"port": 8092, "taskset": "38-53", "gpu": 1, "program": "strata-b"},
}  # 结束 LANE_DEFAULTS 字典


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def log(msg: str) -> None:  # 统一日志：带北京时间前缀，同时打印到终端并追加到日志文件
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"  # 组装带时间戳的日志行
    print(line, flush=True)  # 立即输出到终端（flush 保证实时可见）
    LOG_DIR.mkdir(parents=True, exist_ok=True)  # 确保日志目录存在
    with SWITCH_LOG.open("a", encoding="utf-8") as f:  # 以追加模式打开脚本日志
        f.write(line + "\n")  # 写入一行日志


def run(cmd: list[str], *, check: bool = True, timeout: int | None = None,  # run 的关键字参数续行（timeout）
        env: dict | None = None, capture: bool = True,  # run 的关键字参数续行（env/capture）
        cwd: Path | None = None) -> subprocess.CompletedProcess:  # 统一的外部命令执行封装
    log("$ " + " ".join(cmd))  # 先记录将执行的命令
    return subprocess.run(cmd, check=check, timeout=timeout, env=env, cwd=cwd,  # subprocess.run 参数续行
                          text=True, capture_output=capture)  # 调用子进程并返回结果


def http_json(url: str, key: str | None = None, timeout: float = 3.0) -> dict:  # GET 一个 JSON 接口并解析
    req = urllib.request.Request(url, headers={"Accept": "application/json"})  # 构造请求，声明接受 JSON
    if key:  # 若提供了 API key
        req.add_header("x-api-key", key)  # 兼容 x-api-key 认证方式
        req.add_header("Authorization", f"Bearer {key}")  # 同时兼容 Bearer 认证
    with urllib.request.urlopen(req, timeout=timeout) as r:  # 发起请求（带超时）
        return json.loads(r.read().decode("utf-8"))  # 读取响应体并按 UTF-8 解析 JSON


def api_key() -> str | None:  # 从密钥文件读取引擎 API key
    try:  # 文件可能不存在或无内容
        return API_KEY_FILE.read_text(encoding="utf-8").strip().splitlines()[0]  # 取第一行非空内容
    except (OSError, IndexError):  # 读失败或文件为空
        return None  # 返回 None 表示没有 key


def port_open(port: int) -> bool:  # 探测本机 TCP 端口是否可连接
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:  # 创建并确保关闭 socket
        s.settimeout(0.5)  # 连接超时 0.5 秒
        return s.connect_ex(("127.0.0.1", port)) == 0  # 返回 0 表示连接成功（端口开放）


def wait_port_closed(port: int, timeout: float = 35.0) -> bool:  # 等待端口释放（进程真正退出）
    end = time.monotonic() + timeout  # 计算截止时间
    while time.monotonic() < end:  # 在超时前轮询
        if not port_open(port):  # 端口已关闭
            return True  # 成功
        time.sleep(0.5)  # 每 0.5 秒重试
    return not port_open(port)  # 超时后再确认一次


@contextlib.contextmanager  # 上下文管理器装饰器
def switch_lock():  # 切换期间持有排他文件锁，防止两个切换并发执行
    ENG_DIR.mkdir(parents=True, exist_ok=True)  # 确保锁文件所在目录存在
    f = STATE_LOCK.open("w")  # 打开（创建）锁文件
    try:  # 尝试申请排他锁（失败走 except）
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # 非阻塞地申请排他锁
    except BlockingIOError:  # 已有其它进程持锁
        raise SystemExit(f"另一个切换正在进行（锁：{STATE_LOCK}）")  # 直接退出并提示
    try:  # 尝试进入临界区
        yield  # 把控制权交给 with 块内的调用者
    finally:  # 无论是否异常都释放锁
        fcntl.flock(f, fcntl.LOCK_UN)  # 无论成功失败都释放锁
        f.close()  # 关闭锁文件


# --------------------------------------------------------------------------
# profile / env
# --------------------------------------------------------------------------
@dataclass
class Lane:  # 一条服务 lane 的运行时参数
    name: str  # lane 名：a 或 b
    port: int  # 本 lane 的监听端口（8091/8092）
    taskset: str  # CPU 亲和范围（taskset -c）
    config: Path  # 该 lane 使用的引擎 JSON 配置
    gpu: int = 0  # 绑定的 GPU 编号
    program: str = ""  # supervisor 程序名（strata-a / strata-b）

    def __post_init__(self):  # 数据类初始化后自动补默认程序名
        self.program = self.program or LANE_DEFAULTS[self.name]["program"]  # 未显式给出则取 lane 默认值


@dataclass  # 数据类装饰器（Lane）
class Profile:  # 一套引擎 profile（legacy 或 ssebed）
    name: str  # profile 名
    home: Path  # 引擎源码/工作目录
    server_py: Path  # Python 服务层入口
    binary: Path  # C++ 引擎二进制
    python: Path = DEFAULT_PYTHON  # 运行服务使用的 Python
    vision_exe: Path | None = None  # 可选的视觉编码器可执行文件
    lanes: dict[str, Lane] = field(default_factory=dict)  # lane 名到 Lane 的映射

    @staticmethod  # 静态方法装饰器（Profile.load）
    def load(path: Path) -> "Profile":  # 从 profile.json 加载
        d = json.loads(path.read_text(encoding="utf-8"))  # 读取并解析 JSON
        lanes = {}  # 结果 lane 字典
        for name, l in (d.get("lanes") or {}).items():  # 遍历配置中的每条 lane
            lanes[name] = Lane(name=name,  # Lane 构造参数续行
                               port=int(l.get("port", LANE_DEFAULTS[name]["port"])),  # 端口，缺省取默认值
                               taskset=str(l.get("taskset", LANE_DEFAULTS[name]["taskset"])),  # CPU 亲和
                               config=Path(l["config"]),  # 引擎配置文件路径（必填）
                               gpu=int(l.get("gpu", LANE_DEFAULTS[name]["gpu"])))  # GPU 编号
        return Profile(name=d["name"], home=Path(d["home"]), server_py=Path(d["server_py"]),  # Profile 构造参数续行
                       binary=Path(d["binary"]), python=Path(d.get("python", DEFAULT_PYTHON)),  # Profile 构造参数续行
                       vision_exe=Path(d["vision_exe"]) if d.get("vision_exe") else None,  # Profile 构造参数续行
                       lanes=lanes)  # 组装 Profile 对象并返回

    def save(self) -> None:  # 把 profile 持久化为 JSON
        PROFILES.mkdir(parents=True, exist_ok=True)  # 确保 profile 根目录存在
        d = {  # 组装可序列化字典
            "name": self.name,  # profile 名
            "home": str(self.home),  # 引擎目录
            "server_py": str(self.server_py),  # 服务层入口
            "binary": str(self.binary),  # 引擎二进制
            "python": str(self.python),  # 解释器路径
            "lanes": {n: {"port": l.port, "taskset": l.taskset, "gpu": l.gpu,  # lanes 字典推导续行
                          "config": str(l.config)} for n, l in self.lanes.items()},  # 各 lane 参数
        }  # 结束序列化字典
        if self.vision_exe:  # 可选视觉编码器
            d["vision_exe"] = str(self.vision_exe)  # 仅在存在时写入
        p = PROFILES / self.name / "profile.json"  # 目标文件
        p.parent.mkdir(parents=True, exist_ok=True)  # 确保 profile 子目录存在
        p.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")  # 写出格式化 JSON


def env_path(lane: str) -> Path:  # 返回某条 lane 的 active env 文件路径
    return ENG_DIR / f"active-{lane}.env"  # deploy/engines/active-a.env 或 active-b.env


def read_env(lane: str) -> dict[str, str]:  # 解析 active-<lane>.env 为键值字典
    out: dict[str, str] = {}  # 结果字典
    p = env_path(lane)  # 目标文件
    if not p.exists():  # 文件不存在（尚未切换过）
        return out  # 返回空字典
    for line in p.read_text(encoding="utf-8").splitlines():  # 逐行读取
        line = line.strip()  # 去掉首尾空白
        if not line or line.startswith("#") or "=" not in line:  # 跳过空行/注释/无等号行
            continue  # 处理下一行
        k, v = line.split("=", 1)  # 只按第一个等号拆分
        out[k.strip()] = v.strip().strip("'\"")  # 键值去空白并去掉成对引号
    return out  # 返回解析结果


def write_env(profile: Profile, lane: Lane, *, save_prev: bool = True) -> None:  # 写入 lane 的 active env
    """原子写入 active-<lane>.env；旧文件先备份为 .prev。"""  # 说明：先备份、写临时文件、再原子替换
    ENG_DIR.mkdir(parents=True, exist_ok=True)  # 确保目录存在
    p = env_path(lane.name)  # 目标 env 路径
    if save_prev and p.exists():  # 需要保留旧配置且旧文件存在
        shutil.copy2(p, p.with_suffix(".env.prev"))  # 备份为 .env.prev（保留元数据）
    body = "\n".join([  # 组装 env 文件内容
        f"# written by switch_engine.py at {time.strftime('%Y-%m-%d %H:%M:%S')}",  # 写入时间戳注释
        f"ENGINE_NAME={profile.name}",  # 引擎 profile 名
        f"PYTHON={profile.python}",  # 解释器路径
        f"SERVER_PY={profile.server_py}",  # 服务层脚本
        f"CONFIG={lane.config}",  # 引擎配置路径
        f"CWD={profile.home}",  # 工作目录
        f"TASKSET={lane.taskset}",  # CPU 亲和
        f"PORT={lane.port}",  # 监听端口
        "",  # 末尾空行
    ])  # 结束 env 内容列表
    tmp = p.with_suffix(".env.tmp")  # 同目录临时文件，保证同一文件系统内可原子替换
    tmp.write_text(body, encoding="utf-8")  # 写入临时文件
    os.chmod(tmp, 0o600)  # 权限收紧为仅属主可读写（含密钥）
    os.replace(tmp, p)  # 原子替换为正式 env 文件


def restore_prev_env(lane: str) -> bool:  # 用 .prev 备份恢复 active env
    p = env_path(lane)  # 当前 env 路径
    prev = p.with_suffix(".env.prev")  # 备份路径
    if not prev.exists():  # 没有备份
        return False  # 报告未恢复
    shutil.copy2(prev, p)  # 覆盖回旧 env
    return True  # 恢复成功


def resolve_profile(name: str) -> Profile:  # 按名称解析并加载 profile
    p = PROFILES / name / "profile.json"  # profile 定义文件
    if not p.exists():  # 未初始化
        raise SystemExit(f"找不到 profile：{p}（先跑 init-profiles）")  # 提示先初始化
    return Profile.load(p)  # 加载并返回


# --------------------------------------------------------------------------
# supervisor / health
# --------------------------------------------------------------------------
def sup(*args: str, check: bool = True) -> subprocess.CompletedProcess:  # 调用 supervisorctl（带本项目的配置）
    return run([SUPERVISORCTL, "-c", str(SUPERVISOR_CONF), *args], check=check, timeout=90)  # 90 秒超时


def sup_status() -> dict[str, str]:  # 解析 `supervisorctl status` 输出为 {程序名: 状态}
    out = sup("status", check=False).stdout or ""  # 即使有 FATAL 也返回 0，故 check=False
    res: dict[str, str] = {}  # 结果字典
    for line in out.splitlines():  # 逐行解析
        parts = line.split()  # 按空白切分
        if len(parts) >= 2:  # 至少"名称 状态"两列
            res[parts[0]] = parts[1]  # 记录程序名与状态
    return res  # 返回状态表


def wait_supervisor_running(program: str, timeout: float = 30.0) -> None:  # 等待 supervisor 程序进入 RUNNING
    """start 之后先确认 supervisor 没把进程判成 FATAL/BACKOFF/EXITED，避免白等 6 分钟。"""
    end = time.monotonic() + timeout  # 截止时间
    while time.monotonic() < end:  # 超时前轮询
        state = sup_status().get(program, "?")  # 查询当前状态
        if state in ("FATAL", "BACKOFF", "EXITED", "STOPPED"):  # 明确失败的状态
            raise RuntimeError(f"supervisor 程序 {program} 状态 {state}（看 ~/deploy/logs/{program}.err.log）")  # 立即失败
        if state == "RUNNING":  # 已正常运行
            return  # 返回
        time.sleep(1)  # 每秒重试
    raise TimeoutError(f"supervisor 程序 {program} 在 {timeout:.0f}s 内未进入 RUNNING")  # 超时


def engine_log_path(config: Path) -> Path | None:  # 从 lane 配置中解析引擎日志路径
    """The engine log path from the lane config (used to stream load progress)."""  # 用于实时显示模型加载进度
    try:  # 尝试读取并解析配置
        cfg = json.loads(config.read_text(encoding="utf-8-sig"))  # 读取配置（容忍 BOM）
    except (OSError, ValueError):  # 文件不可读或 JSON 非法
        return None  # 无法确定日志路径
    log_path = cfg.get("log")  # 读取 log 字段
    if not log_path:  # 未配置
        return None  # 返回 None
    p = Path(str(log_path))  # 转为 Path
    if not p.is_absolute():  # 相对路径
        p = Path(str(cfg.get("cwd") or config.parent)) / p  # 相对 cwd（或配置文件目录）解析
    return p  # 返回绝对化后的日志路径


def _follow_new(path: Path, pos: int) -> int:  # 增量读取日志文件并打印新增内容
    """Print the bytes appended since `pos`; return the new offset."""  # 返回新的读取偏移
    try:  # 尝试获取文件状态
        st = path.stat()  # 获取文件状态
    except OSError:  # 文件暂不存在
        return pos  # 保持原偏移
    if st.st_size < pos:          # truncated/rotated  # 文件被截断或轮转
        pos = 0  # 从头重新读
    if st.st_size == pos:  # 没有新增内容
        return pos  # 直接返回
    try:  # 尝试读取新增日志
        with path.open("rb") as f:  # 二进制打开
            f.seek(pos)  # 定位到上次读取位置
            data = f.read()  # 读取新增字节
            pos = f.tell()  # 更新偏移
    except OSError:  # 读取失败
        return pos  # 保持原偏移
    for line in data.decode("utf-8", "replace").splitlines():  # 按 UTF-8 解码（坏字节替换）
        if line.strip():  # 跳过空行
            log(f"[engine] {line}")  # 输出引擎日志行
    return pos  # 返回新偏移


def wait_health(port: int, timeout: float = 900.0, *, quiet: bool = False,  # wait_health 的关键字参数续行
                follow_log: Path | None = None) -> dict:  # 等待 lane 的 HTTP 服务真正就绪
    """等 /health + /v1/status.loaded；返回 status dict。

    With `follow_log`, new engine-log lines are echoed to this terminal while
    waiting, so a long expert-arena load shows its per-layer progress instead of
    only the `waiting lane` heartbeat.
    """
    key = api_key()  # 读取 API key
    end = time.monotonic() + timeout  # 截止时间
    last = ""  # 最近一次探测结果描述
    next_note = 0.0  # 下次打印心跳的时间
    pos = follow_log.stat().st_size if follow_log and follow_log.exists() else 0  # 日志跟随起点（从当前末尾开始）
    while time.monotonic() < end:  # 超时前轮询
        if follow_log is not None:  # 需要跟随日志
            pos = _follow_new(follow_log, pos)  # 先把新增日志打印出来
        try:  # 尝试探测健康与状态
            h = http_json(f"http://127.0.0.1:{port}/health", None, 2.0)  # 探测 /health
            st = http_json(f"http://127.0.0.1:{port}/v1/status", key, 3.0)  # 查询引擎状态
            loaded = st.get("loaded")  # 模型是否加载完成
            if h.get("status") == "ok" and (loaded is True or loaded is None):  # 健康且模型已加载（None 表示旧接口不报此字段）
                if follow_log is not None:  # 返回前再补读一次日志
                    _follow_new(follow_log, pos)  # 输出剩余新增内容
                if not quiet:  # 非静默模式
                    log(f"lane {port} ready: model={st.get('model')} engine={st.get('engine')} "
                        f"engine_version={st.get('engine_version')}")  # 打印就绪信息（含构建版本）
                return st  # 返回状态字典
            last = f"health={h.get('status')} loaded={loaded}"  # 记录未就绪原因
        except Exception as e:  # noqa: BLE001  # 连接失败/超时等
            last = repr(e)  # 记录异常描述
        if time.monotonic() >= next_note:  # 每 15 秒打印一次心跳
            if not quiet:  # 非静默模式
                log(f"  waiting lane {port}: {last}")  # 输出当前等待状态
            next_note = time.monotonic() + 15  # 安排下一次心跳
        time.sleep(2)  # 每 2 秒轮询一次
    raise TimeoutError(f"lane {port} 在 {timeout:.0f}s 内未就绪（最后：{last}）")  # 超时


def drain(port: int, timeout: float = 30.0) -> None:  # 停止前等待在途请求处理完
    """等引擎在途请求归零；超时只警告（stop 会取消剩余请求）。"""
    key = api_key()  # 读取 API key
    end = time.monotonic() + timeout  # 截止时间
    while time.monotonic() < end:  # 超时前轮询
        try:  # 尝试查询运行状态
            st = http_json(f"http://127.0.0.1:{port}/v1/status", key, 3.0)  # 查询运行状态
            inflight = int((st.get("activity") or {}).get("in_flight") or 0)  # 在途请求数
            serving = int((st.get("concurrency") or {}).get("serving") or 0)  # 正在生成的并发数
            if inflight <= 0 and serving <= 0:  # 都没有了
                log(f"lane {port} drained")  # 打印已排空
                return  # 返回
            log(f"  draining lane {port}: in_flight={inflight} serving={serving}")  # 打印排空进度
        except Exception:  # noqa: BLE001  # 引擎已不可达
            return  # 已经不可达，视为 drain 完成
        time.sleep(2)  # 每 2 秒检查一次
    log(f"WARN: lane {port} 在 {timeout:.0f}s 内未完全 drain，继续停止（在途请求会被取消）")  # 超时仅警告


def smoke(port: int, config: Path) -> None:  # 1-token 冒烟测试：确认能真正生成
    """1-token 冒烟：确认引擎真的能生成，而不只是 /health 活着。"""
    key = api_key()  # 读取 API key
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))  # 读取引擎配置（取模型名）
    model = cfg.get("model_name") or "strata"  # 模型名，缺省为 strata
    body = json.dumps({  # 构造最小 chat 请求
        "model": model,  # 模型名
        "messages": [{"role": "user", "content": "ping"}],  # 单条 ping 消息
        "max_tokens": 1,  # 只生成 1 个 token
        "stream": False,  # 非流式
    }).encode()  # 编码为字节
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,  # 构造 chat 请求的参数续行
                                 headers={"Content-Type": "application/json"})  # 构造 POST 请求
    if key:  # 若有 API key
        req.add_header("x-api-key", key)  # 兼容 x-api-key
        req.add_header("Authorization", f"Bearer {key}")  # 兼容 Bearer
    with urllib.request.urlopen(req, timeout=120) as r:  # 发起请求（加载后首次生成可能较慢）
        if r.status != 200:  # 非 200
            raise RuntimeError(f"smoke HTTP {r.status}")  # 报错
        data = json.loads(r.read().decode("utf-8"))  # 解析响应
    if not (data.get("choices") or []):  # 没有 choices 说明没有真正生成
        raise RuntimeError(f"smoke 返回没有 choices：{str(data)[:200]}")  # 报错并截断输出
    log(f"lane {port} smoke ok")  # 冒烟通过


# --------------------------------------------------------------------------
# init profiles
# --------------------------------------------------------------------------
def rewrite_ssebed_config(src: Path, dst: Path, home: Path, binary: Path, lane: str,
                          vision_exe: Path | None) -> None:  # 基于原配置生成 ssebed 专用配置
    cfg = json.loads(src.read_text(encoding="utf-8-sig"))  # 保留 api_key，但不打印  # 读取原配置（含密钥，勿输出）
    cfg["exe"] = str(binary)  # 指向 ssebed 的 C++ 引擎二进制
    cfg["cwd"] = str(home)  # 工作目录改为 SSEStraBed
    cfg.setdefault("log", str(home / "logs" / f"strata-iq3_xxs-{lane}.log"))  # 若原配置无 log 则补默认值
    cfg["log"] = str(home / "logs" / f"strata-iq3_xxs-{lane}.log")  # 统一指定 lane 日志路径
    # --expert-profile / --pack / --native / --mtp stay as they are: those runtime data
    # files live in ~/Strata or ~/Strata-data and are shared by both engines.
    # 专家表 / pack / native / MTP 等运行期数据仍指向 ~/Strata(-data)，两套引擎共享，故保持不变。
    if isinstance(cfg.get("vision"), dict):  # 若配置含视觉编码器段
        cfg["vision"]["exe"] = str(vision_exe or (LEGACY_HOME / "engine/strata-vision"))  # 指向视觉可执行文件
    dst.parent.mkdir(parents=True, exist_ok=True)  # 确保目标目录存在
    dst.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")  # 写出新配置
    os.chmod(dst, 0o600)  # 配置含密钥：仅属主可读写


def cmd_init_profiles(args: argparse.Namespace) -> int:  # 子命令 init-profiles：生成 legacy 与 ssebed 两套 profile
    del args  # 该子命令不需要参数
    PROFILES.mkdir(parents=True, exist_ok=True)  # 确保 profile 根目录存在
    # legacy: 直接引用原目录，不复制含密钥的配置
    legacy = Profile(name="legacy", home=LEGACY_HOME,
                     server_py=LEGACY_HOME / "serve/server.py",  # Profile 构造参数续行
                     binary=LEGACY_HOME / "build/strata",  # Profile 构造参数续行
                     vision_exe=LEGACY_HOME / "engine/strata-vision",  # Profile 构造参数续行
                     lanes={  # lanes 字典开始续行
                         n: Lane(n, LANE_DEFAULTS[n]["port"], LANE_DEFAULTS[n]["taskset"],  # Lane 构造参数续行
                                 LEGACY_HOME / f"strata-iq3_xxs-{n}.json", LANE_DEFAULTS[n]["gpu"])  # Lane 构造参数续行
                         for n in ("a", "b")})  # 两条 lane 均指向原目录配置
    legacy.save()  # 写出 legacy profile
    log(f"profile legacy -> {PROFILES/'legacy/profile.json'}")  # 记录位置

    # ssebed: 只替换 C++ 引擎；Python 服务层 / 前端 / tokenizer / 视觉编码器继续用原目录。
    # 这样 SSEStraBed 只需要保留引擎源码，不需要复制 serve/、tools/、data/。
    vision = LEGACY_HOME / "engine/strata-vision"  # 复用原视觉编码器
    ssebed = Profile(name="ssebed", home=SSEBED_HOME,  # ssebed Profile 构造参数续行
                     server_py=LEGACY_HOME / "serve/server.py",  # 服务层仍用原目录
                     binary=SSEBED_HOME / "build/strata",  # 引擎二进制换成 SSEStraBed 的构建产物
                     vision_exe=vision,  # ssebed Profile 构造参数续行
                     lanes={})  # lane 稍后逐个填充
    for n in ("a", "b"):  # 为两条 lane 生成配置
        dst = PROFILES / "ssebed" / f"strata-{n}.json"  # 目标配置路径
        rewrite_ssebed_config(LEGACY_HOME / f"strata-iq3_xxs-{n}.json", dst,  # rewrite_ssebed_config 参数续行
                              SSEBED_HOME, ssebed.binary, n, vision)  # 基于原配置改写
        ssebed.lanes[n] = Lane(n, LANE_DEFAULTS[n]["port"], LANE_DEFAULTS[n]["taskset"],  # Lane 构造参数续行
                               dst, LANE_DEFAULTS[n]["gpu"])  # 登记该 lane
        log(f"wrote {dst} (0600, contains the API key: do not commit)")  # 提醒不要提交密钥
    ssebed.save()  # 写出 ssebed profile
    log(f"profile ssebed -> {PROFILES/'ssebed/profile.json'}")  # 记录位置
    return 0  # 成功


# --------------------------------------------------------------------------
# build / dev
# --------------------------------------------------------------------------
DEV_PROFILE = "ssebed"  # 开发流程默认使用的 profile
CPU_TEST_TARGETS = [  # 可独立构建并运行的 CPU-only 回归测试目标
    "strata-gguf", "strata-dequant",  # 引擎基础库目标
    "suffix_drafter_test", "controller_test", "draft_policy_test",  # 后缀草稿/控制器/草稿策略测试
    "conv_cache_test", "coupled_draft_test", "bf16_bits_test",  # 卷积缓存/耦合草稿/bf16 位操作测试
    "file_expert_source_test", "expert_profile_save_test",  # 文件专家源/专家 profile 保存测试
    # expert_layout_test / native_dense_ple_key_test / expert_cache_per_layer_test are declared
    # under STRATA_NATIVE_EXPERTS before that option is defined in the upstream CMake, so they
    # are not buildable in this tree; the corresponding source stays in tests/ for later use.
    # 上述三个目标依赖 STRATA_NATIVE_EXPERTS，而该选项在上游 CMake 中定义较晚，本树无法构建。
    "gguf_reader_test", "gguf_split_test",  # GGUF 读取/分片解析测试
]  # 结束 CPU 测试目标列表
CPU_TEST_RE = ("^(suffix_drafter_test|controller_test|draft_policy_test|conv_cache_test|"  # ctest 过滤正则续行
               "coupled_draft_test|bf16_bits_test|file_expert_source_test|"  # ctest 过滤正则续行
               "expert_profile_save_test|gguf_reader_test|gguf_split_test)$")  # ctest -R 过滤正则：只跑 CPU 测试


def _cmake_env() -> dict:  # 构造 cmake 运行环境（确保找得到 CUDA 编译器）
    env = dict(os.environ)  # 复制当前环境
    env["CUDACXX"] = CUDACXX  # 指定 nvcc 路径
    env["PATH"] = "/usr/local/cuda/bin:" + env.get("PATH", "")  # 把 CUDA bin 放到 PATH 最前
    return env  # 返回新环境


def _configure(profile: Profile, build_dir: Path, tests: bool) -> None:  # 运行 CMake 配置
    log(f"configure {build_dir} (tests={'ON' if tests else 'OFF'})")  # 记录配置动作
    run([str(CMAKE), "-S", str(profile.home), "-B", str(build_dir), "-G", "Ninja",  # cmake 参数续行
         f"-DCMAKE_MAKE_PROGRAM={NINJA}", "-DCMAKE_BUILD_TYPE=Release",  # cmake 参数续行
         "-DSTRATA_ENABLE_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=89",  # cmake 参数续行
         f"-DSTRATA_GGML_DIR={profile.home / 'third_party/llama.cpp'}",  # cmake 参数续行
         f"-DSTRATA_BUILD_TESTS={'ON' if tests else 'OFF'}"],  # Ninja + Release + CUDA(sm_89) + ggml 路径 + 测试开关
        env=_cmake_env(), timeout=900)  # 带上 CUDA 环境，最长 15 分钟


def _build_targets(profile: Profile, build_dir: Path, targets: list[str], log_name: str) -> int:  # 构建指定目标
    """Build the given targets with taskset 16-31 (the production lanes own 0-15 / 38-53)."""  # 用 CPU 16-31，避开生产 lane
    label = ",".join(targets) if targets else "(all)"  # 日志中的目标描述
    log(f"build {build_dir} targets={label} (log: {LOG_DIR/log_name})")  # 记录构建开始
    cmd = ["taskset", "-c", "16-31", str(CMAKE), "--build", str(build_dir)]  # 限定 CPU 亲和后调用 cmake --build
    if targets:  # 指定了目标
        cmd += ["--target", *targets]  # 追加目标列表
    cmd += ["-j", "16"]  # 16 路并行编译
    with (LOG_DIR / log_name).open("a", encoding="utf-8") as lf:  # 追加写构建日志
        rc = subprocess.run(cmd, env=_cmake_env(), stdout=lf, stderr=subprocess.STDOUT).returncode  # 执行并捕获返回码
    return rc  # 返回构建退出码


def _build_info(profile: Profile) -> dict:  # 收集二进制指纹与源码新鲜度信息
    info: dict = {"binary": str(profile.binary), "exists": profile.binary.exists()}  # 二进制路径与是否存在
    if profile.binary.exists():  # 若二进制已存在
        h = hashlib.sha256(profile.binary.read_bytes()).hexdigest()  # 计算 SHA-256
        st = profile.binary.stat()  # 取文件元数据
        info.update({"sha256": h, "size": st.st_size, "mtime": st.st_mtime,  # info.update 字典续行
                     "mtime_text": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))})  # 记录大小/时间
    src_mtimes = []  # 源码最近修改时间集合
    for sub in ("src", "include"):  # 扫描源码目录
        root = profile.home / sub  # 子目录
        if root.exists():  # 目录存在
            for p in root.rglob("*"):  # 递归遍历
                if p.is_file():  # 只看文件
                    try:  # 尝试读取文件属性
                        src_mtimes.append(p.stat().st_mtime)  # 记录 mtime
                    except OSError:  # 文件可能刚被删除
                        pass  # 忽略
    info["source_mtime"] = max(src_mtimes) if src_mtimes else 0  # 取最新源码修改时间
    info["stale"] = bool(info.get("mtime") and info["source_mtime"] > info["mtime"])  # 源码比二进制新即视为过期
    build_info = profile.home / "build" / "dev-build.json"  # 上次构建记录文件
    if build_info.exists():  # 若存在
        try:  # 尝试读取上次构建记录
            info["last_build"] = json.loads(build_info.read_text(encoding="utf-8"))  # 读取上次记录
        except (OSError, ValueError):  # 文件损坏
            pass  # 忽略
    manifest = profile.home / "build" / "BUILD.json"  # serve 读取的构建身份
    if manifest.exists():
        try:
            info["manifest"] = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return info  # 返回构建信息


BUILD_COUNTER = "build-number.txt"  # 构建计数器：每次成功 build 加 1


def _next_build_number(profile: Profile) -> int:  # 读取并递增 build/build-number.txt
    path = profile.home / "build" / BUILD_COUNTER  # 计数器文件
    try:  # 第一次构建时文件不存在
        n = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        n = 0
    n += 1  # 每次成功构建 +1；只是“有没有变化”的标记，不承诺语义版本
    path.parent.mkdir(parents=True, exist_ok=True)  # 确保 build/ 存在
    tmp = path.with_suffix(".tmp")  # 同目录临时文件，原子替换
    tmp.write_text(f"{n}\n", encoding="utf-8")
    os.replace(tmp, path)
    return n


def _project_version(profile: Profile) -> str | None:  # 从 CMakeLists.txt 取 project(strata VERSION x.y.z)
    try:
        text = (profile.home / "CMakeLists.txt").read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"project\s*\(\s*strata\s+VERSION\s+([0-9][0-9.]*)", text, re.I)
    return m.group(1) if m else None


def _write_build_manifest(profile: Profile, build: int) -> None:  # 写 build/BUILD.json（serve 从二进制同目录读取）
    info = _build_info(profile)  # 复用指纹收集
    meta = {  # 引擎身份：名字/语义版本/构建号/时间/二进制指纹
        "engine": profile.name,
        "version": _project_version(profile),
        "build": build,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sha256": info.get("sha256"),
        "size": info.get("size"),
        "mtime": info.get("mtime"),
        "source": "local",
    }
    out = profile.home / "build" / "BUILD.json"  # 必须在二进制同目录，StrataEngine 从这里读
    out.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_build_info(profile: Profile, build: int) -> None:  # 把本次构建信息写入 build/dev-build.json
    info = _build_info(profile)  # 收集信息
    info["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")  # 记录构建时刻
    info["build"] = build  # 构建号（与 BUILD.json 一致）
    out = profile.home / "build" / "dev-build.json"  # 输出文件
    out.parent.mkdir(parents=True, exist_ok=True)  # 确保目录存在
    out.write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")  # 写出 JSON


def build_profile(profile: Profile) -> None:  # 配置并构建运行目标 strata
    build = profile.home / "build"  # 构建目录
    _configure(profile, build, tests=False)  # CMake 配置（关闭测试）
    rc = _build_targets(profile, build, ["strata"], "ssebed-build.log")  # 构建 strata 目标
    if rc != 0:  # 构建失败
        raise SystemExit(f"build failed (rc={rc})，见 {LOG_DIR/'ssebed-build.log'}")  # 退出并指向日志
    n = _next_build_number(profile)  # 成功才递增
    _write_build_info(profile, n)  # 记录构建指纹
    _write_build_manifest(profile, n)  # 写 serve 读取的 BUILD.json
    log(f"build ok: {profile.binary} (build {n})")  # 打印成功与构建号


def cmd_build(args: argparse.Namespace) -> int:  # 子命令 build
    profile = resolve_profile(args.profile)  # 解析 profile
    if profile.name == "legacy":  # legacy 不在本脚本构建
        raise SystemExit("legacy 是原目录，不在本脚本里构建")  # 拒绝
    if getattr(args, "dry_run", False):  # 仅演示
        log(f"[dry-run] configure {profile.home}/build and build target strata")  # 打印计划
        return 0  # 成功返回
    build_profile(profile)  # 真正构建
    return 0  # 成功


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------
def cmd_status(args: argparse.Namespace) -> int:  # 子命令 status：打印 supervisor、两条 lane 与代理的健康状况
    del args  # 该子命令不需要参数
    ss = sup_status()  # 读取 supervisor 各程序状态
    key = api_key()  # 读取 API key
    print("\n== supervisor ==")  # 标题
    for name in ("rag-proxy", "strata-a", "strata-b", "strata"):  # 关注的服务
        print(f"  {name:14s} {ss.get(name, '?')}")  # 对齐打印状态
    for lane in ("a", "b"):  # 逐条 lane
        e = read_env(lane)  # 读取 active env
        port = int(e.get("PORT", LANE_DEFAULTS[lane]["port"]))  # 端口（以 active env 为准）
        print(f"\n== lane {lane.upper()} ({port}) ==")  # lane 标题
        if not e:  # 尚未切换
            print("  active env: (none, fallback to legacy run script)")  # 说明回落到旧脚本
        else:  # 已切换
            print(f"  engine : {e.get('ENGINE_NAME')}")  # 引擎名
            print(f"  home   : {e.get('CWD')}")  # 工作目录
            print(f"  config : {e.get('CONFIG')}")  # 配置路径
            print(f"  python : {e.get('PYTHON')}")  # 解释器
        try:  # 尝试查询引擎状态
            st = http_json(f"http://127.0.0.1:{port}/v1/status", key, 3.0)  # 查询引擎状态
            print(f"  health : loaded={st.get('loaded')} model={st.get('model')} "  # health 打印字符串续行
                  f"engine={st.get('engine')} engine_version={st.get('engine_version')} "  # 语义版本 + 构建版本
                  f"in_flight={(st.get('activity') or {}).get('in_flight')}")  # 打印加载/模型/引擎/在途数
        except Exception as e:  # noqa: BLE001  # 服务不可达
            print(f"  health : DOWN ({e})")  # 标记 DOWN
    try:  # 尝试查询代理健康
        h = http_json("http://127.0.0.1:8080/health", None, 3.0)  # 查询 8080 代理
        print(f"\n== proxy ==\n  {h.get('status')} upstream={h.get('upstream')} "  # 代理打印字符串续行
              f"upstreams={h.get('upstreams')}")  # 打印代理状态与上游
    except Exception as e:  # noqa: BLE001  # 代理不可达
        print(f"\n== proxy ==\n  DOWN ({e})")  # 标记 DOWN
    return 0  # 成功


# --------------------------------------------------------------------------
# switch / rollback
# --------------------------------------------------------------------------
def switch_lane(profile: Profile, lane: Lane, *, timeout: float, drain_timeout: float,
                do_smoke: bool, dry: bool) -> None:  # 把一条 lane 滚动切换到目标 profile
    name = lane.name  # lane 名
    log(f"--- switch lane {name.upper()} -> {profile.name} (port {lane.port}) ---")  # 标题
    problems = []  # 预检发现的问题列表
    if not profile.binary.exists():  # 目标二进制必须存在
        problems.append(f"binary 不存在：{profile.binary}（先跑 build {profile.name}）")  # 记录缺失
    if not profile.server_py.exists():  # 服务层脚本必须存在
        problems.append(f"server.py 不存在：{profile.server_py}")  # 记录缺失
    if not lane.config.exists():  # 引擎配置必须存在
        problems.append(f"config 不存在：{lane.config}")  # 记录缺失

    (profile.home / "logs").mkdir(parents=True, exist_ok=True)  # 确保引擎日志目录存在
    follow = engine_log_path(lane.config)  # 解析引擎日志路径用于跟随加载进度
    old = read_env(name)  # 当前 active env
    had_old = env_path(name).exists()  # 之前是否已有 active env
    log(f"old: {old.get('ENGINE_NAME', 'legacy(fallback)')} / {old.get('CONFIG', 'original')}")  # 打印旧引擎
    log(f"new: {profile.name} / {lane.config}")  # 打印新引擎

    if dry:  # 仅演练
        for p in problems:  # 打印预检问题
            log(f"[dry-run] WARN: {p}")  # 警告
        log(f"[dry-run] drain {lane.port} -> stop {lane.program} -> write env -> start -> health")  # 打印将执行的步骤
        return  # 不实际改动
    if problems:  # 有阻塞性问题
        raise SystemExit("；".join(problems))  # 直接退出

    drain(lane.port, drain_timeout)  # 等在途请求排空
    sup("stop", lane.program)  # 停止该 lane
    if not wait_port_closed(lane.port):  # 确认端口已释放
        raise RuntimeError(f"端口 {lane.port} 仍被占用，停止失败")  # 停不下来则报错
    write_env(profile, lane, save_prev=True)  # 写入新 active env（旧值备份为 .prev）
    sup("start", lane.program)  # 让 supervisor 用新 env 启动
    try:  # 尝试进入启动验证流程
        wait_supervisor_running(lane.program)  # 先确认不是 FATAL/BACKOFF
        wait_health(lane.port, timeout, follow_log=follow)  # 等待模型加载完成
        if do_smoke:  # 需要冒烟时
            smoke(lane.port, lane.config)  # 发送 1-token 请求验证生成
    except Exception:  # 任何一步失败
        log(f"ERROR: lane {name.upper()} 启动失败，回滚")  # 记录回滚
        sup("stop", lane.program, check=False)  # 停掉启动失败的进程
        wait_port_closed(lane.port)  # 等端口释放
        if had_old:  # 之前有旧 env
            if restore_prev_env(name):  # 恢复旧 env
                log(f"restored {env_path(name)}.prev")  # 记录已恢复
        else:  # 首次从 legacy 回落，没有 .prev
            env_path(name).unlink(missing_ok=True)  # 删除新 env，回到调度器原始行为
            log("removed the new env (original fallback restored)")  # 记录
        sup("start", lane.program)  # 用旧配置重启
        wait_health(lane.port, timeout, quiet=False, follow_log=follow)  # 等旧引擎恢复
        raise  # 把原始异常继续抛出
    log(f"lane {name.upper()} switched to {profile.name}")  # 切换成功


def cmd_switch(args: argparse.Namespace) -> int:  # 子命令 switch：把指定 lane 切到目标 profile
    profile = resolve_profile(args.profile)  # 解析目标 profile
    lanes = [s.strip() for s in args.lanes.split(",") if s.strip()]  # 解析逗号分隔的 lane 列表
    for n in lanes:  # 校验 lane 存在
        if n not in profile.lanes:  # profile 未定义该 lane
            raise SystemExit(f"profile {profile.name} 没有 lane {n}")  # 退出
    if not args.dry_run and not args.yes:  # 既非演练又未确认
        log("计划（未执行）：")  # 打印计划
        for n in lanes:  # 每个 lane
            lane = profile.lanes[n]  # lanen 对象
            log(f"  lane {n.upper()}: {lane.port} -> {profile.name} / {lane.config}")  # 打印目标
        log("加 --yes 才执行；加 --dry-run 只看计划。")  # 提示确认方式
        return 0  # 未执行
    with switch_lock():  # 加互斥锁
        for n in lanes:  # 默认 b 先、a 后，见 argparse 默认  # 逐条滚动切换
            switch_lane(profile, profile.lanes[n], timeout=args.timeout,  # switch_lane 参数续行
                        drain_timeout=args.drain_timeout, do_smoke=not args.no_smoke,  # switch_lane 参数续行
                        dry=args.dry_run)  # 单条 lane 切换
    if not args.dry_run:  # 实际切换后
        # 两条都切完后确认代理视角
        try:
            h = http_json("http://127.0.0.1:8080/health", None, 5.0)  # 查询代理健康
            log(f"proxy health: {h.get('status')} upstreams={h.get('upstreams')}")  # 打印上游状态
        except Exception as e:  # noqa: BLE001  # 代理不可达
            log(f"WARN: proxy health 不可达：{e}")  # 仅警告
    return 0  # 成功


def cmd_rollback(args: argparse.Namespace) -> int:  # 子命令 rollback：恢复 .prev 并重启 lane
    lanes = [s.strip() for s in args.lanes.split(",") if s.strip()]  # 解析 lane 列表
    if not args.yes and not args.dry_run:  # 未确认且非演练
        log("计划（未执行）：恢复 active-{a,b}.env.prev 并重启对应 lane；加 --yes 执行。")  # 打印计划
        return 0  # 未执行
    with switch_lock():  # 加互斥锁
        for n in lanes:  # 逐条处理
            prev = env_path(n).with_suffix(".env.prev")  # 备份 env 路径
            program = LANE_DEFAULTS[n]["program"]  # supervisor 程序名
            port = LANE_DEFAULTS[n]["port"]  # 端口
            current = read_env(n)  # 当前 active env
            if not prev.exists() and not current:  # 既无备份也无 active env
                log(f"lane {n.upper()}: 没有 .prev，也没有 active env，跳过")  # 跳过
                continue  # 下一条 lane
            log(f"--- rollback lane {n.upper()} ---")  # 标题
            if args.dry_run:  # 演练模式
                what = f"restore {prev}" if prev.exists() else "remove active env (legacy fallback)"  # 描述动作
                log(f"[dry-run] stop {program} -> {what} -> start -> health")  # 打印计划
                continue  # 下一条 lane
            drain(port, args.drain_timeout)  # 排空在途请求
            sup("stop", program)  # 停止程序
            wait_port_closed(port)  # 等端口释放
            if prev.exists():  # 有备份
                restore_prev_env(n)  # 恢复旧 env
            else:  # 无备份
                # First switch from the legacy fallback has no .prev: removing the env
                # restores the dispatcher's original legacy behavior.
                # 首次从 legacy 回落时没有 .prev：删除 env 即可恢复调度器原始行为。
                env_path(n).unlink(missing_ok=True)  # 删除新 env
                log("no .prev: removed active env (legacy fallback)")  # 记录
            sup("start", program)  # 重启
            wait_supervisor_running(program)  # 确认进入 RUNNING
            cfg_path = read_env(n).get("CONFIG")  # 重启后读取配置路径
            follow = engine_log_path(Path(cfg_path)) if cfg_path else None  # 解析日志路径
            wait_health(port, args.timeout, follow_log=follow)  # 等待旧引擎就绪
            log(f"lane {n.upper()} rolled back")  # 完成
    return 0  # 成功


# --------------------------------------------------------------------------
# dev workflow: build -> test -> optionally run on lane a/b
# --------------------------------------------------------------------------
def dev_profile(name: str = DEV_PROFILE) -> Profile:  # 解析开发流程使用的 profile
    """Resolve an explicitly named engine profile (legacy / ssebed)."""
    return resolve_profile(name or DEV_PROFILE)  # 为空时回落到默认 profile


def cmd_dev_build(args: argparse.Namespace) -> int:  # dev build 子命令
    profile = dev_profile(args.profile)  # 解析 profile
    if profile.name == "legacy":  # legacy 不在此构建
        raise SystemExit("legacy 是原目录，不在 SSEStraBed 的脚本里构建")  # 拒绝
    if args.dry_run:  # 演练
        log(f"[dry-run] configure {profile.home}/build and build target strata")  # 打印计划
        return 0  # 成功
    build_profile(profile)  # 实际构建
    return 0  # 成功


def _cpu_tests(profile: Profile) -> int:  # 构建并运行 CPU-only 回归测试
    """Build + run the CPU-only regression set. No production process is touched."""  # 不触碰生产进程
    test_build = profile.home / "build-tests"  # 测试专用构建目录
    _configure(profile, test_build, tests=True)  # 打开测试选项进行配置
    failed_targets: list[str] = []  # 构建失败的目标
    for target in CPU_TEST_TARGETS:  # 逐个目标构建（便于隔离失败）
        rc = _build_targets(profile, test_build, [target], "ssebed-tests-build.log")  # 构建单个目标
        if rc != 0:  # 失败
            failed_targets.append(target)  # 记录
            log(f"  target {target}: build FAILED")  # 打印
    ctest = str(Path(profile.python).parent / "ctest")  # 与 Python 同环境安装的 ctest
    rc_ctest = run([ctest, "--test-dir", str(test_build), "--output-on-failure",  # ctest 参数续行
                    "--timeout", "180", "-R", CPU_TEST_RE],  # ctest 参数续行
                   check=False, timeout=900, capture=False).returncode  # 按正则过滤运行 CPU 测试
    if failed_targets:  # 有目标没编译出来
        log(f"CPU test targets failed to build: {', '.join(failed_targets)}")  # 汇总
    # The Python HTTP layer is not part of this engine-only tree; its tests stay in ~/Strata.
    # Python HTTP 层不在此纯引擎仓库中，其测试仍留在 ~/Strata。
    return 1 if (failed_targets or rc_ctest != 0) else 0  # 任一失败即返回 1


def _gpu_tests(profile: Profile, lane_name: str, timeout: float) -> int:  # 停一条 lane 跑完整 GPU ctest 后再恢复
    """Stop one lane, run the full ctest suite on its GPU, restart the lane afterwards."""  # 维护窗口操作
    lane = profile.lanes[lane_name]  # 目标 lane
    program = lane.program  # supervisor 程序名
    test_build = profile.home / "build-tests"  # 测试构建目录
    log(f"GPU tests on lane {lane_name.upper()} / GPU{lane.gpu}: stopping {program} for the duration")  # 记录
    log("WARN: this is a maintenance-window action; the other lane keeps serving")  # 另一条 lane 仍在服务
    drain(lane.port, 30)  # 先排空在途请求
    sup("stop", program)  # 停止该 lane
    if not wait_port_closed(lane.port):  # 确认端口释放
        raise RuntimeError(f"端口 {lane.port} 仍被占用")  # 失败则报错
    rc = 1  # 默认失败码
    try:  # 尝试执行 GPU 测试
        _configure(profile, test_build, tests=True)  # 配置测试构建
        brc = _build_targets(profile, test_build, [], "ssebed-tests-build.log")  # 构建全部测试目标
        if brc != 0:  # 构建失败
            log("full test build failed; see ~/logs/ssebed-tests-build.log")  # 指向日志
            return brc  # 直接返回失败码
        env = _cmake_env()  # 构造运行环境
        env["CUDA_VISIBLE_DEVICES"] = str(lane.gpu)  # 只让测试看到该 lane 的 GPU
        ctest = str(Path(profile.python).parent / "ctest")  # ctest 路径
        r = run([ctest, "--test-dir", str(test_build), "--output-on-failure",  # ctest 参数续行
                 "--timeout", str(int(timeout)), "-E", "^(ple_parity|platform_memory_test)$"],  # ctest 参数续行
                check=False, timeout=None, env=env, capture=False)  # 排除两个不适用的测试后跑全量
        rc = r.returncode  # 记录退出码
    finally:  # 无论测试结果如何都要恢复服务
        log(f"restarting {program} with its current profile")  # 记录重启
        sup("start", program)  # 重启 lane
        wait_supervisor_running(program)  # 确认 RUNNING
        wait_health(lane.port, 900)  # 等待模型重新加载完成
    return rc  # 返回测试结果


def cmd_dev_test(args: argparse.Namespace) -> int:  # dev test 子命令
    profile = dev_profile(args.profile)  # 解析 profile
    if profile.name == "legacy":  # legacy 测试在别处
        raise SystemExit("legacy 的测试在 ~/Strata（原目录），不在这个副本里跑")  # 拒绝
    if args.dry_run:  # 演练
        log("[dry-run] configure build-tests (STRATA_BUILD_TESTS=ON)，构建 CPU 测试集并运行 ctest")  # 打印计划
        if args.gpu:  # 若要求 GPU 测试
            if not args.lane:  # 必须指定 lane
                raise SystemExit("GPU 测试需要 --lane a|b")  # 报错
            log(f"[dry-run] stop lane {args.lane.upper()} / GPU{profile.lanes[args.lane].gpu}，"  # 日志字符串续行
                "跑完整 ctest，再重启该 lane")  # 打印 GPU 测试计划
        return 0  # 成功
    if args.gpu:  # GPU 测试路径
        if not args.yes:  # 会停服务，必须确认
            raise SystemExit("GPU 测试会停一条 lane；确认后加 --yes")  # 拒绝
        if not args.lane:  # 必须指定 lane
            raise SystemExit("GPU 测试需要 --lane a|b")  # 报错
        return _gpu_tests(profile, args.lane, args.timeout)  # 执行 GPU 测试
    return _cpu_tests(profile)  # 默认执行 CPU 测试


def _lanes_arg(lane: str) -> str:  # 把 dev 的 --lane both 展开成切换顺序
    if lane == "both":  # 两条都切
        return "b,a"   # 先普道，后快道；一次只停一条  # 先 B 后 A，降低对默认用户的影响
    return lane  # 单条原样返回


def cmd_dev_run(args: argparse.Namespace) -> int:  # dev run：把开发引擎切到指定 lane
    profile = dev_profile(args.profile)  # 解析 profile
    lanes = _lanes_arg(args.lane)  # 展开 lane 列表
    if "a" in lanes:  # 涉及快道 A
        log("WARN: 快道 A（8091 / *-fast）会停机 30-90s；真实用户会受影响")  # 提示影响
    if "b" in lanes:  # 涉及普道 B
        log("WARN: 普道 B（8092 / 默认模型）会停机 30-90s；默认用户会受影响")  # 提示影响
    log(f"target engine: {profile.name}  ({profile.binary})")  # 打印目标引擎
    ns = argparse.Namespace(profile=profile.name, lanes=lanes, timeout=args.timeout,  # Namespace 参数续行
                            drain_timeout=args.drain_timeout, no_smoke=args.no_smoke,  # Namespace 参数续行
                            yes=args.yes, dry_run=args.dry_run)  # 组装 switch 所需参数
    return cmd_switch(ns)  # 复用 switch 逻辑


def cmd_dev_rollback(args: argparse.Namespace) -> int:  # dev rollback：复用 rollback 逻辑
    ns = argparse.Namespace(lanes=_lanes_arg(args.lane), timeout=args.timeout,  # Namespace 参数续行
                            drain_timeout=args.drain_timeout, yes=args.yes,  # Namespace 参数续行
                            dry_run=args.dry_run)  # 组装参数
    return cmd_rollback(ns)  # 调用通用回滚


def cmd_dev_status(args: argparse.Namespace) -> int:  # dev status：通用状态 + 构建指纹
    profile = dev_profile(args.profile)  # 解析 profile
    rc = cmd_status(argparse.Namespace())  # 先打印通用状态
    info = _build_info(profile)  # 收集构建信息
    print("\n== dev build ==")  # 标题
    print(f"  home   : {profile.home}")  # 引擎目录
    print(f"  binary : {info.get('binary')}")  # 二进制路径
    if info.get("exists"):  # 二进制存在
        print(f"  sha256 : {info['sha256'][:16]}...  size={info['size']}  mtime={info['mtime_text']}")  # 指纹/大小/时间
        print(f"  stale  : {info.get('stale')}  (source newer than binary?)")  # 源码是否比二进制新
        lb = info.get("last_build") or {}
        man = info.get("manifest") or {}
        build_no = lb.get("build", man.get("build"))
        if build_no is not None:  # 有构建号（dev-build.json 或 BUILD.json）
            print(f"  build  : {build_no}  "  # 构建号（每次成功 build +1）
                  f"built_at={lb.get('built_at') or man.get('built_at')}")  # 上次构建时间
    else:  # 二进制不存在
        print("  binary : MISSING (run: switch-engine dev build)")  # 提示构建
    for lane in ("a", "b"):  # 打印各 lane 当前引擎
        e = read_env(lane)  # 读取 active env
        print(f"  lane {lane.upper()}: {e.get('ENGINE_NAME', 'legacy(fallback)')}")  # lane 引擎名
    return rc  # 返回通用状态的退出码


def cmd_dev_cycle(args: argparse.Namespace) -> int:  # dev cycle：构建 + CPU 测试 + 可选切换
    profile = dev_profile(args.profile)  # 解析 profile
    if profile.name == "legacy":  # legacy 不参与
        raise SystemExit("legacy 是原目录，不在 SSEStraBed 的脚本里 build/test")  # 拒绝
    if not args.skip_build:  # 需要构建
        if args.dry_run:  # 演练
            log("[dry-run] build")  # 打印
        else:  # else 分支（实际构建）
            build_profile(profile)  # 实际构建
    if not args.skip_tests:  # 需要测试
        if args.dry_run:  # 演练
            log("[dry-run] CPU tests")  # 打印
        else:  # else 分支（实际测试）
            if _cpu_tests(profile) != 0:  # 跑 CPU 测试
                log("CPU tests failed; stopping before any lane switch")  # 测试失败
                return 1  # 决不切换线上
    if args.lane:  # 指定了要切换的 lane
        if not args.yes or args.dry_run:  # 未确认或演练
            prefix = "[dry-run] 会执行：" if args.dry_run else "tests passed. 下一步（未执行）："  # 前缀
            log(f"{prefix}switch-engine dev run {profile.name} --lane {args.lane} --yes")  # 提示下一步
            return 0  # 不切换
        ns = argparse.Namespace(profile=profile.name, lane=args.lane, timeout=args.timeout,  # Namespace 参数续行
                                drain_timeout=args.drain_timeout, no_smoke=False,  # Namespace 参数续行
                                yes=True, dry_run=args.dry_run)  # 组装 dev run 参数
        return cmd_dev_run(ns)  # 执行切换
    log("build/tests done; 未指定 --lane，未切换任何 lane")  # 未指定 lane：只构建测试
    return 0  # 成功


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:  # 程序入口：构造参数解析器并分发子命令
    ap = argparse.ArgumentParser(description="SSEStraBed engine switcher")  # 顶层解析器
    sub = ap.add_subparsers(dest="cmd", required=True)  # 必须有子命令，结果写入 args.cmd

    sub.add_parser("status", help="show active profiles / supervisor / lane health")  # status 子命令
    sub.add_parser("profiles", help="list profiles").set_defaults(cmd="profiles")  # profiles 子命令
    sub.add_parser("init-profiles", help="create legacy + ssebed profiles").set_defaults(cmd="init-profiles")  # 初始化 profile

    b = sub.add_parser("build", help="build the profile's engine")  # build 子命令
    b.add_argument("profile")  # 目标 profile 名
    b.add_argument("--dry-run", action="store_true")  # 只打印计划

    s = sub.add_parser("switch", help="switch lanes to a profile")  # switch 子命令
    s.add_argument("profile")  # 目标 profile 名
    s.add_argument("--lanes", default="b,a", help="comma list, default b,a")  # lane 列表，默认先 B 后 A
    s.add_argument("--timeout", type=float, default=900.0, help="health wait seconds")  # 健康等待秒数
    s.add_argument("--drain-timeout", type=float, default=30.0)  # 排空等待秒数
    s.add_argument("--no-smoke", action="store_true")  # 跳过 1-token 冒烟
    s.add_argument("--yes", action="store_true")  # 确认执行
    s.add_argument("--dry-run", action="store_true")  # 只演练

    r = sub.add_parser("rollback", help="restore active-*.env.prev")  # rollback 子命令
    r.add_argument("--lanes", default="b,a")  # lane 列表
    r.add_argument("--timeout", type=float, default=900.0)  # 健康等待秒数
    r.add_argument("--drain-timeout", type=float, default=30.0)  # 排空等待秒数
    r.add_argument("--yes", action="store_true")  # 确认执行
    r.add_argument("--dry-run", action="store_true")  # 只演练

    # ---- dev workflow: 改完代码后 build / test / 可选切到某条 lane ----
    d = sub.add_parser("dev", help="build/test the modified engine; optionally run it on lane a or b")  # dev 子命令组
    ds = d.add_subparsers(dest="dev_cmd", required=True)  # dev 的二级子命令

    db = ds.add_parser("build", help="build the modified engine (runtime target)")  # dev build
    db.add_argument("profile", nargs="?", default=DEV_PROFILE, help="engine profile (default: ssebed)")  # 可选 profile
    db.add_argument("--dry-run", action="store_true")  # 只演练

    dt = ds.add_parser("test", help="run regression tests (CPU by default; --gpu stops a lane)")  # dev test
    dt.add_argument("profile", nargs="?", default=DEV_PROFILE, help="engine profile (default: ssebed)")  # 可选 profile
    dt.add_argument("--gpu", action="store_true", help="run the full GPU suite; requires --lane and --yes")  # 跑 GPU 全量
    dt.add_argument("--lane", choices=["a", "b"], help="lane whose GPU runs the tests")  # 用哪条 lane 的 GPU
    dt.add_argument("--yes", action="store_true")  # 确认会短暂停服
    dt.add_argument("--timeout", type=float, default=900.0, help="per-test timeout seconds")  # 单测超时
    dt.add_argument("--dry-run", action="store_true")  # 只演练

    dr = ds.add_parser("run", help="switch the named engine onto lane a/b for live testing")  # dev run
    dr.add_argument("profile", nargs="?", default=DEV_PROFILE, help="engine profile (default: ssebed)")  # 可选 profile
    dr.add_argument("--lane", choices=["a", "b", "both"], default="b")  # 目标 lane
    dr.add_argument("--timeout", type=float, default=900.0)  # 健康等待
    dr.add_argument("--drain-timeout", type=float, default=30.0)  # 排空等待
    dr.add_argument("--no-smoke", action="store_true")  # 跳过冒烟
    dr.add_argument("--yes", action="store_true")  # 确认执行
    dr.add_argument("--dry-run", action="store_true")  # 只演练

    drb = ds.add_parser("rollback", help="roll the selected lane back to its previous engine")  # dev rollback
    drb.add_argument("--lane", choices=["a", "b", "both"], default="b")  # 目标 lane
    drb.add_argument("--timeout", type=float, default=900.0)  # 健康等待
    drb.add_argument("--drain-timeout", type=float, default=30.0)  # 排空等待
    drb.add_argument("--yes", action="store_true")  # 确认执行
    drb.add_argument("--dry-run", action="store_true")  # 只演练

    dst = ds.add_parser("status", help="lane health + build hash/mtime")  # dev status
    dst.add_argument("profile", nargs="?", default=DEV_PROFILE, help="engine profile (default: ssebed)")  # 可选 profile

    dc = ds.add_parser("cycle", help="build + CPU tests + optionally switch a lane")  # dev cycle
    dc.add_argument("profile", nargs="?", default=DEV_PROFILE, help="engine profile (default: ssebed)")  # 可选 profile
    dc.add_argument("--lane", choices=["a", "b", "both"], help="switch after build/tests; omit to only build/test")  # 测试后是否切换
    dc.add_argument("--skip-build", action="store_true")  # 跳过构建
    dc.add_argument("--skip-tests", action="store_true")  # 跳过测试
    dc.add_argument("--timeout", type=float, default=900.0)  # 健康等待
    dc.add_argument("--drain-timeout", type=float, default=30.0)  # 排空等待
    dc.add_argument("--yes", action="store_true")  # 确认执行
    dc.add_argument("--dry-run", action="store_true")  # 只演练

    args = ap.parse_args(argv)  # 解析命令行
    if args.cmd == "status":  # 状态
        return cmd_status(args)  # 分发
    if args.cmd == "profiles":  # 列出 profile
        for p in sorted(PROFILES.glob("*/profile.json")):  # 扫描 profile 定义
            print(p.parent.name)  # 打印 profile 名
        return 0  # 成功
    if args.cmd == "init-profiles":  # 初始化 profile
        return cmd_init_profiles(args)  # 分发
    if args.cmd == "build":  # 构建
        return cmd_build(args)  # 分发
    if args.cmd == "switch":  # 切换
        return cmd_switch(args)  # 分发
    if args.cmd == "rollback":  # 回滚
        return cmd_rollback(args)  # 分发
    if args.cmd == "dev":  # dev 工作流
        if args.dev_cmd == "build":  # 构建
            return cmd_dev_build(args)  # 分发
        if args.dev_cmd == "test":  # 测试
            return cmd_dev_test(args)  # 分发
        if args.dev_cmd == "run":  # 运行到 lane
            return cmd_dev_run(args)  # 分发
        if args.dev_cmd == "rollback":  # 回滚
            return cmd_dev_rollback(args)  # 分发
        if args.dev_cmd == "status":  # 状态
            return cmd_dev_status(args)  # 分发
        if args.dev_cmd == "cycle":  # 构建+测试+切换
            return cmd_dev_cycle(args)  # 分发
        raise SystemExit(f"unknown dev command {args.dev_cmd}")  # 未知 dev 子命令
    raise SystemExit(f"unknown command {args.cmd}")  # 未知顶层命令


if __name__ == "__main__":  # 作为脚本直接运行时
    try:  # 尝试运行主流程
        sys.exit(main())  # 用 main 的返回值作为退出码
    except KeyboardInterrupt:  # 用户 Ctrl-C
        log("interrupted")  # 记录中断
        sys.exit(130)  # 约定 130 表示被 SIGINT 终止
