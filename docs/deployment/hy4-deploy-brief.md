# Hy4-Flash 部署作业书(在 ai-infra Pod 内部署)

> **给 pod 内的 agent:** 请在**本 pod**(`group-ai-infra-*`,节点 wz8,3×RTX 4090D 24G,pod 内存上限 216Gi,76 vCPU)里
> 把腾讯 **Hy4-Flash**(用 **Strata** 引擎)起成**两路(两个完全独立的实例)**,**一卡一路**,长上下文 **128K**,
> 由 **supervisord** 托管(开机能起、崩了能自愈)。宿主侧我已经把引擎包、权重、tokenizer 全部下好放好,
> 你只需要:**校验 → 安装 → 写配置 → 起服务 → 自测 → 回报**。
>
> 作业书里给了**完整命令和配置文件模板**,请照着做,不要自由发挥资源分配。

---

## 0. 验收标准(做到这些就算完成)

| # | 项 | 判据 |
|---|---|---|
| 1 | 两个端点 | `curl 127.0.0.1:8091/health` 与 `:8092/health` 都返回 `"status": "ok"` |
| 2 | 模型名 | `curl 127.0.0.1:8091/v1/models` 里有 `hy4-flash-sq-96`(8092 同) |
| 3 | 上下文 | 两路都是 `--max-context 131072`(128K) |
| 4 | 托管 | `supervisorctl status` 里 `strata-a`、`strata-b` 都是 `RUNNING`,且配置里 `autorestart=true` |
| 5 | 真请求 | 一次**长上下文**的真实生成请求成功(见 §6.2),并报出 tok/s |
| 6 | 干净 | 全程没改平台配置、没动 `/shared`、没碰 GPU2 |

---

## 1. 硬约束(违反即算失败)

1. **只用 GPU0 和 GPU1,一卡一路。** GPU2 被别的 pod 占着(`nvidia-smi` 里 ~18GB),**绝对不要碰**。
2. `/shared`(宿主 `/mnt/sdb/shared`)在 pod 里是 **readOnly**。要写的东西一律写 `/home/cloud` 或 `/data`。
3. 起服务用 **supervisord**。**不要用 `nohup ... &`**——这个环境里后台进程会被工具带走(exit 144);必须后台时用 `setsid`。
4. **任何"停 / 删 / 覆盖 / 重建"操作,先停下来向人报告并拿到同意。**
   本作业书里唯一被预先允许的破坏性动作是 **§3-P1 停掉现有的 qwen 两路**(而且同样要先报告)。
5. 不要 `git add -A`(这个平台常有多个人同时改);本任务根本不需要动 git。
6. 下面 §4 的配置模板**逐字照抄**,只改 `gpu`/`port`/日志名/api_key 这几处。

---

## 2. 已经就位的东西(宿主路径 → pod 路径)

| 东西 | 宿主路径 | pod 内路径(pod 里用这个) | 状态 |
|---|---|---|---|
| Hy4 引擎本体 `strata-hy4` 0.1.66 | `/mnt/sdb/groups/ai-infra/home/engines/dl/strata-hy4-0.1.66-linux-x86_64-cuda-cuda12.tar.gz` | `/home/cloud/engines/dl/…` **已解到** `/home/cloud/engines/source/strata-hy4-0.1.66/` | ✅ 已解 |
| serve 层 control 0.1.66 | 同上目录 `strata-control-0.1.66-linux-x86_64.tar.gz` | `/home/cloud/engines/dl/…` | ⬜ 待解(见 §4.1) |
| 权重 SQ-96 包 | `/mnt/sdb/shared/weights/Hy4-Flash-Strata/` | `/shared/weights/Hy4-Flash-Strata/Hy4-Flash-SQ-96.strata` | 宿主侧下载中;作业开始前应为 100% |
| Engram Q8 分片 | `(sda 系统盘)` | `/var/log/nvidia-mps/hy4/Hy4-Flash-Engram-Q8.strata` | ✅ |
| Vision 分片 | 同上 | `/var/log/nvidia-mps/hy4/Hy4-Flash-Vision.strata` | ✅ |
| tokenizer | `/mnt/sdb/shared/weights/Hy4-Flash-Strata/tokenizer/` | 同路径(**只读**,要拷出来) | ✅ |
| 哈希清单 | 同上 `SHA256SUMS.txt` | 同路径 | ✅ |

**权重文件的权威大小与 SHA-256(必须一一对上):**

```
89,577,742,336  B  3b1c5755a220c69892b3d2dbad506b8593a30be24b17a390ecbd1642c0c1e14c  Hy4-Flash-SQ-96.strata
67,584,905,216  B  ab0cf9b3f9c64bd25f6212d4508e7443ab8b9bc133fbccc7bdfb83510a20c2c1  Hy4-Flash-Engram-Q8.strata
       934,092,800  B  ef09bceff8f01b8d226d2dc56aef09cec719b21b45783ee9b5d64e7241b72a09  Hy4-Flash-Vision.strata
```

---

## 3. 前置检查(逐条过;任一条不过 → **停下报告**,不要硬闯)

### P1. GPU0 / GPU1 必须是空的

```
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
```

现在卡 0/1 各被 **qwen-3.8-flash 的两路**(supervisord 的 `strata-a`/`strata-b`,host 侧进程名 `strata-host`,各占 ~22.5GB)占满。
起 Hy4 两路前**必须先停掉它们**:

```sh
supervisorctl -c /home/cloud/deploy/supervisord.conf status
# 先向人报告,得到同意后再:
supervisorctl -c /home/cloud/deploy/supervisord.conf stop strata-a strata-b
```

> ⚠️ `strata-a`/`strata-b` 是**目前对外提供 qwen-3.8-flash 的生产服务**。停掉之后、Hy4 起来之前,对外服务是**断的**。
> 所以这是一个"**一次性停机窗口**",请一次做完:停 qwen → 起 Hy4 → 验证通过 → 再回报。
> **回滚命令(任何时候要退回去就执行):**
> ```sh
> supervisorctl -c /home/cloud/deploy/supervisord.conf start strata-a strata-b
> ```

确认停机后卡是空的(应该 ≤ 几百 MiB):

```
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

### P2. Engram / Vision 必须能在 pod 里读到(在 SSD 上)

```sh
ls -l /var/log/nvidia-mps/hy4/
```

期望正好这两个文件:

```
-rw-rw-r-- 1 cloud cloud 67584905216 … Hy4-Flash-Engram-Q8.strata
-rw-rw-r-- 1 cloud cloud   934092800 … Hy4-Flash-Vision.strata
```

**为什么是 `/var/log/nvidia-mps`:** pod 挂进来的 **rw hostPath** 里,只有 `/tmp/nvidia-mps` 和 `/var/log/nvidia-mps` 落在
**sda 系统盘 SSD** 上(`df -h /var/log/nvidia-mps` → `/dev/sda4`)。Engram 分片是**随机 4KiB 读**,
放机械盘(`/shared` = `/dev/sdb`)会把速度打穿,所以必须放 SSD。
如果这里没有这两个文件 → **停下报告**(宿主侧需要把文件挪过来;备选方案见 §8)。

### P3. 权重完整性

```sh
cd /shared/weights/Hy4-Flash-Strata && sha256sum -c SHA256SUMS.txt 2>&1 | grep -E "SQ-96|Engram|Vision"
cd /var/log/nvidia-mps/hy4 && sha256sum -c <(grep -E "Engram|Vision" /shared/weights/Hy4-Flash-Strata/SHA256SUMS.txt)
```

必须全部 `OK`。任何一个 `FAILED` → 停下报告(宿主侧重下)。

### P4. 内存预算

```sh
cat /sys/fs/cgroup/memory.max      # pod 上限,约 216GiB = 232GB
free -g                            # 当前用量
```

**每路约需 72 GB 常驻内存**(推导见 §5)。两路 ≈ **145 GB**。停掉 qwen 之后 pod 里大约只剩 30–40 GB 基线,
余量够但**不宽裕**。如果 `free` 显示可用 < 170GB,先只起一路(§6.1 只做 lane A),并向人报告。

---

## 4. 安装(照抄)

### 4.1 解出 serve 层(control 0.1.66)—— **必须用 0.1.66**

pod 里现有的 `/home/cloud/Strata/serve/server.py` 是 **0.1.59**(老分支,`grep -c hy4_kind` = 0),
**不认识 Hy4**(没有 `serve/hy4_kind.py`)。Hy4 必须用 0.1.66 的 serve 层。

```sh
sudo mkdir -p /home/cloud/engines/source/strata-control-0.1.66
sudo tar xzf /home/cloud/engines/dl/strata-control-0.1.66-linux-x86_64.tar.gz \
     -C /home/cloud/engines/source/strata-control-0.1.66
sudo chown -R cloud:cloud /home/cloud/engines/source/strata-control-0.1.66

# 自检:必须能打印 help(说明依赖齐全;pod 的 venv 已经验证过可用)
cd /home/cloud/engines/source/strata-control-0.1.66
/home/cloud/Strata/.venv/bin/python serve/server.py --help | head -5
grep -c "hy4flash" serve/hy4_kind.py      # 应为非 0
```

> Python 解释器就用 pod 现成的 `/home/cloud/Strata/.venv/bin/python`(0.1.66 serve 的依赖它都有,已实测)。

### 4.2 引擎自检

```sh
cd /home/cloud/engines/source/strata-hy4-0.1.66
export LD_LIBRARY_PATH=$PWD:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
./strata-hy4 --version
./strata-hy4 --info /shared/weights/Hy4-Flash-Strata/Hy4-Flash-SQ-96.strata
```

`--info` 应该打印一行 `arch=hy4flash drafter=dfly2 images=1 …`。
（若 `drafter` 或 `images` 不是这个值,记下来在回报里说明——serve 层会自动降级,不影响启动。）

### 4.3 tokenizer 目录(必须是**可写**目录)

serve 层会从 `.strata` 文件里自己生成 `vocab.json` 到这个目录,所以**不能**放 `/shared`(只读)。

```sh
mkdir -p /home/cloud/hy4/tokenizer
cp -v /shared/weights/Hy4-Flash-Strata/tokenizer/tokenizer.json \
      /shared/weights/Hy4-Flash-Strata/tokenizer/chat_template.jinja \
      /home/cloud/hy4/tokenizer/
```

### 4.4 两个 lane 的 profile 目录 + 配置 JSON

```sh
mkdir -p /home/cloud/deploy/engines/profiles/hy4
```

写 **`/home/cloud/deploy/engines/profiles/hy4/strata-a.json`**(lane A / GPU0 / 8091):

```json
{
  "arch": "hy4flash",
  "exe": "/home/cloud/engines/source/strata-hy4-0.1.66/strata-hy4",
  "args": [
    "--native", "/shared/weights/Hy4-Flash-Strata/Hy4-Flash-SQ-96.strata",
    "--engram", "/var/log/nvidia-mps/hy4/Hy4-Flash-Engram-Q8.strata",
    "--vision", "/var/log/nvidia-mps/hy4/Hy4-Flash-Vision.strata",
    "--max-context", "131072",
    "--vram-experts-gb", "12.5",
    "--ram-experts-gb", "71"
  ],
  "cwd": "/home/cloud/engines/source/strata-hy4-0.1.66",
  "tokenizer": "/home/cloud/hy4/tokenizer",
  "model_name": "hy4-flash-sq-96",
  "log": "/home/cloud/logs/strata-hy4-a.log",
  "lib_dirs": [
    "/home/cloud/engines/source/strata-hy4-0.1.66",
    "/usr/local/cuda/bin",
    "/usr/local/cuda/lib64"
  ],
  "port": 8091,
  "fit_max_tokens": true,
  "gpu": 0,
  "gpus_asked": true,
  "host": "127.0.0.1",
  "api_key": "<REDACTED: 见 logs/strata-api-key.txt，密钥不进文档>",
  "env": { "STRATA_STEP_STATS": "/home/cloud/logs/step-stats-hy4-a.jsonl" }
}
```

**`strata-b.json` 就是把 3 个地方改掉:** `"gpu": 1`、`"port": 8092`、日志名 `strata-hy4-b.log` / `step-stats-hy4-b.jsonl`。

> `api_key` 请沿用**现有 profile 里那把**(与 qwen 两路一致,客户端只认一个 key):
> `grep -o '"api_key": "[^"]*"' /home/cloud/deploy/engines/profiles/unified-061/strata-a.json`
> 若人要求换新 key,两路必须用**同一个**新 key。

**字段说明(不用改):**

* `arch`/`exe`:显式给 `hy4flash` 与**引擎绝对路径**。这样 serve 层直接认它是 Hy4 引擎,不去走"component 组件仓库"那套
  (否则会去找 `~/.local/share/strata/components/shapes/…` 并要签名校验)。
* `args`:传给引擎的全部参数,serve 层会**原样**传给 `strata-hy4 --serve`(它还会自己补 `--session-reuse 1`,以及
  在 `--info` 说 `drafter=dfly2` 时补 `--draft dfly2`)。**不要**加 `--threads` / `--pool-workers` / `--spec` /
  `--kv` / `--kv-resident` / `--vram-reserve-mib` / `--expert-profile` / `--mtp` 等 Flash-Next 专有 flag —— 这个引擎不认,
  一给就 `unknown arg` 起不来(§7-1)。
* `--vram-experts-gb 12.5` / `--ram-experts-gb 71`:专家权重放哪、放多少(见 §5 推导)。用显式数字是为了**两路加起来
  一定能塞进 pod 的内存上限**,不靠引擎自己猜。
* `gpu`:0/1 对应 `nvidia-smi` 的卡号,serve 层会把它翻成 `CUDA_VISIBLE_DEVICES`。
* `fit_max_tokens: true`:prompt 放得下但 `max_tokens` 放不下时,自动缩短 max_tokens(而不是 400)。

### 4.5 切换 dispatcher 指向(备份旧 env)

pod 里 `strata-a`/`strata-b` 两个 supervisord program 跑的是
`/home/cloud/Strata/run-iq3_xxs-{a,b}.sh`,这两个脚本是**dispatcher**:它们 `source` 同目录的
`active-{a,b}.env`,按里面的 `CONFIG/PORT/TASKSET/PYTHON/SERVER_PY` 起引擎。所以我们不改 supervisord.conf,
只改这两个 env 文件(并备份)。

```sh
cd /home/cloud/deploy/engines
cp -p active-a.env active-a.env.prev.hy4
cp -p active-b.env active-b.env.prev.hy4
```

写 **`active-a.env`**:

```sh
ENGINE_NAME=hy4
PYTHON=/home/cloud/Strata/.venv/bin/python
SERVER_PY=/home/cloud/engines/source/strata-control-0.1.66/serve/server.py
CONFIG=/home/cloud/deploy/engines/profiles/hy4/strata-a.json
CWD=/home/cloud/engines/source/strata-control-0.1.66
TASKSET=0-15
PORT=8091
```

写 **`active-b.env`**:同上,但 `CONFIG=…/hy4/strata-b.json`、`TASKSET=38-53`、`PORT=8092`。

> `TASKSET` 沿用 qwen 两路原来的 CPU 绑核(A=0-15,B=38-53),避免两路互相抢 CPU。
> 权限:这两个文件原来是 `0600 cloud`,改完保持 `chmod 600`、属主 `cloud`(dispatcher 是 cloud 身份跑的)。

---

## 5. 资源估算(为什么是这些数字)

来源:引擎包内 `strata_control/hy4_fit.py`(权威公式)。单卡 4090D = 24GiB = **25.77 GB**,`ctx = 131072`:

```
kv_extra(128K)     = (131072 − 20480) × 34.7e-6        = 3.84 GB     # KV + 上下文工作区
non_expert(ctx)    = 2.00 + 3.84                        = 5.84 GB     # 常驻显存里的非专家部分
gpu_room           = 25.77 − 6.50(含 5 层 drafter) − 5.84 − 0.50(Linux 预留) ≈ 12.9 GB
in VRAM            = min(82.93, gpu_room)               ≈ 12.9 GB     # 最热的专家
in RAM             = min(82.93 − 12.9, ram_room)        ≈ 70.0 GB     # 其余专家
ram_room           = ram − 5.10(系统) − 0.90(Engram 热缓存) − 0.93(Vision)
```

SQ-96 的 `bodies_gb = 82.93`(专家),`dense_gb = 6.50`(主干)。所以:

* **每路 ≈ 12.9 GB 显存 + ≈ 70 GB 内存**(再加 Engram 热缓存 0.9 + Vision 0.93 + 固定 embed 0.38 + 余量 ≈ **72–75 GB 常驻**)。
* 两路 ≈ **145–150 GB** < pod 上限 232 GB ✅(但要把 qwen 两路停掉,它们现在占 ~147 GB)。
* Engram(67.58 GB)与 Vision **不进内存/显存**,运行时按需从 SSD 随机读。
* 这就是 §4.4 里 `--vram-experts-gb 12.5`(留 0.4GB 给驱动/工作区)、`--ram-experts-gb 71` 的来历:
  12.5 + 71 = 83.5 ≥ 82.93 → **专家全驻留,一个字节都不从盘上流式读**(盘是机械盘,流式读会非常慢)。

> 如果启动时 OOM(`supervisorctl status` 显示 `FATAL` 或 dmesg/cgroup 有 oom-kill),把 `--ram-experts-gb` 降到 66
> 并加 `--ssd-experts`(让多出来的专家从盘上读,慢但不会死),然后回报。

---

## 6. 启动与验证

### 6.1 起服务

```sh
supervisorctl -c /home/cloud/deploy/supervisord.conf start strata-a strata-b
sleep 5
supervisorctl -c /home/cloud/deploy/supervisord.conf status
tail -f /home/cloud/logs/strata-hy4-a.log      # 或 deploy/logs/strata-a.out.log
```

**首次加载很慢**:要从盘(机械盘 /shared)顺序读 89.6 GB 的包 + 从 SSD 读 Engram 的表,几分钟量级。
看到 serve 层打印 `ready: http://127.0.0.1:8091/v1` 才算起好。`startsecs=15` 只是"进程没立刻死"的判断,不代表加载完成。

**先只起 lane A**,确认健康、看 RSS,再起 lane B:

```sh
supervisorctl -c /home/cloud/deploy/supervisord.conf start strata-a
# 等 ready …
ps -o pid,rss,cmd -C strata-hy4        # RSS 应该在 70–80 GB 一量级
cat /sys/fs/cgroup/memory.current      # 距 memory.max 至少留 30GB 再起第二路
supervisorctl -c /home/cloud/deploy/supervisord.conf start strata-b
```

### 6.2 冒烟(两路都做)

```sh
KEY=VxGEH0vMJYTXhYD0MGaclfP1rypB03u0lqP2Re9dWdw
for P in 8091 8092; do
  echo "== $P =="
  curl -s -m 10 http://127.0.0.1:$P/health; echo
  curl -s -m 10 http://127.0.0.1:$P/v1/models -H "Authorization: Bearer $KEY" | head -c 300; echo
  curl -s -m 120 http://127.0.0.1:$P/v1/chat/completions \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d '{"model":"hy4-flash-sq-96","messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":64}' \
    | head -c 500; echo
done
```

**长上下文测试**(证明 128K 真的能用):从 pod 里造一个 ~100K token 的 prompt,
例如把一段中文文本重复到 ~300KB 再请求,必须**不报 400**,并在日志里看到它按 131072 的 ctx 工作。
（若 serve 报 `prompt exceeds context` 说明 `--max-context` 没生效,回报。）

### 6.3 速度(tok/s)

用流式请求数 token 数并计时(参考,两路各测一次 + 两路同时跑一次):

```sh
python3 - <<'PY'
import json,time,urllib.request
P=8091; KEY="VxGEH0vMJYTXhYD0MGaclfP1rypB03u0lqP2Re9dWdw"
body=json.dumps({"model":"hy4-flash-sq-96","stream":True,
  "messages":[{"role":"user","content":"写一段 300 字的产品介绍"}],"max_tokens":400}).encode()
r=urllib.request.Request(f"http://127.0.0.1:{P}/v1/chat/completions",data=body,
  headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"})
t0=time.time(); n=0
for line in urllib.request.urlopen(r):
    if line.startswith(b"data: ") and b"[DONE]" not in line: n+=1
dt=time.time()-t0
print(f"port {P}: {n} chunks / {dt:.1f}s = {n/dt:.1f} tok/s(粗算)")
PY
```

把两路**同时**跑这个脚本,记下"单路 tok/s"和"两路并发时各自 tok/s"。

### 6.4 自愈确认

```sh
supervisorctl -c /home/cloud/deploy/supervisord.conf status   # 两个都要 RUNNING
grep -E "autostart|autorestart" /home/cloud/deploy/supervisord.conf
```

---

## 7. 已知坑(务必读,能省几小时)

1. **`strata-hy4` 0.1.66 只认它自己的 flag**(从二进制里 dump 出来的权威清单):
   * 取值:`--native`(= `--model`,模型文件)、`--engram`、`--vision`、`--max-context`、`--gpus`、`--devices`、
     `--layer-split`、`--draft`(off/dfly2/auto)、`--kv`、`--vram-experts-gb`、`--ram-experts-gb`、`--engram-cache-mib`、
     `--conversation-cache-dir`、`--conversation-cache-gib`、`--image`、`--image-max-pixels`、`--temperature`、`--top-p`、
     `--top-k`、`--min-p`、`--seed`、`--chunk`、`--tokens`、`--out`、`--spec-*`
   * 开关:`--serve`、`--info`、`--export-tokenizer`、`--ssd-experts`、`--dump`、`--all-logits`、`--save-logits`、
     `--no-engram`、`--no-index`、`--load-only`
   * **不认**(给了就 `unknown arg`,进程直接起不来):`--threads`、`--pool-workers`、`--spec`、`--prefill`、`--batch*`、
     `--kv-resident`、`--vram-reserve-mib`、`--expert-profile`、`--expert-cache`、`--ple-io`、`--mtp`、
     `--conversation-cache-slots`、`--port`/`--host`/`--api-key`/`--tokenizer`(这些是 serve 层的,不是引擎的)等。
   * ⚠️ control 0.1.66 的 `serve/hy4_kind.py` 里有一段把 `--pool-workers N` **翻译成** `--threads N` 的逻辑(#6497),
     对这个引擎版本是**错的**(引擎不认 `--threads`)→ **配置里千万不要出现 `--pool-workers`**。
2. `--help` / `-h` / `--usage` **不存在**(会打 "unknown arg");不带参数会打一行 usage。要了解引擎就 `--version` / `--info`。
3. serve 层会自动:补 `--session-reuse 1`;`--info` 说 `drafter=dfly2` 才补 `--draft dfly2`;
   `images != 1` 时**悄悄删掉** `--vision <分片>` 并在日志里说
   `Hy4-Flash: this engine does not read images yet, so it starts without the image reader`。看到这行说明引擎版本没图片能力,不影响文本。
4. 引擎**拒绝** `logprobs` / `logit_bias`(serve 层直接返回 400,不是 bug)。
5. `/shared` 只读;本机 `huggingface.co` / `github.com` 直连被断(要下载走代理 `http://172.16.156.28:7890`)。
   **本任务不需要下载任何东西**,全部已就位。
6. **不要用 `curl --max-time` 拉大文件**(会在中途掐断,之前 746MiB 的引擎包就是这么被截断的);真需要下载用
   `aria2c --continue=true --max-tries=0`。
7. 引擎进程名是 `strata-hy4`;host 侧看到的老引擎叫 `strata-host`。别把两个搞混。
8. 两路的 api_key 必须**一致**。

---

## 8. 备选方案(如果 Engram 读不到)—— 只报告,别自己动

正解是给 `clouds/group-ai-infra` 的 Deployment 加一个 hostPath 卷:

```yaml
volumes:
  - name: hy4-ssd
    hostPath: { path: /srv/hy4, type: DirectoryOrCreate }
containers[0].volumeMounts:
  - { name: hy4-ssd, mountPath: /srv/hy4 }
```

这样 `/srv/hy4`(本身就是 sda 系统盘)在 pod 里可见。代价是 **pod 会重建一次**(`nodeSelector: yatterra/node=wz8`
已经钉着节点,重建会落回 wz8,是安全的),而且要改平台的 deploys.json。
**这属于平台侧改动,pod 内的 agent 做不了 → 停下报告。**

> 现状:`/var/log/nvidia-mps`(rw hostPath,落在 `/dev/sda4`)是**不需要任何平台改动**就能用的 SSD 路径,
> 所以 §3-P2 优先用它。`/srv/hy4` 只是更"正规"的备选。

---

## 9. 回滚(任何一步出问题)

```sh
# 1) 停 Hy4 两路
supervisorctl -c /home/cloud/deploy/supervisord.conf stop strata-a strata-b

# 2) 把 dispatcher 指回 qwen
cd /home/cloud/deploy/engines
cp -p active-a.env.prev.hy4 active-a.env
cp -p active-b.env.prev.hy4 active-b.env

# 3) 起回 qwen
supervisorctl -c /home/cloud/deploy/supervisord.conf start strata-a strata-b
supervisorctl -c /home/cloud/deploy/supervisord.conf status
```

回滚**不改任何平台配置**,只动这两个 env 文件。

---

## 10. 回报格式(做完请按这个结构汇报)

```
## 结果
- lane A(8091/GPU0): RUNNING / ❌   | 启动耗时:  __ s  | RSS ___ GB
- lane B(8092/GPU1): RUNNING / ❌   | 启动耗时:  __ s  | RSS ___ GB
- /health: ✓ / ✗      /v1/models: hy4-flash-sq-96 ✓/✗

## 速度
- 单路(A):  __ tok/s(短) / __ tok/s(128K 长上下文)
- 单路(B):  __ tok/s
- 两路并发: A __ tok/s + B __ tok/s

## 校验
- sha256: SQ-96 ✓  Engram ✓  Vision ✓
- `strata-hy4 --info` 原样输出: ______

## 遇到的坑 / 偏差
- ______(包括任何我让你"先报告"的动作,实际是怎么处理的)
```

---

### 附:关键路径速查

| 用途 | 路径 |
|---|---|
| 引擎本体 | `/home/cloud/engines/source/strata-hy4-0.1.66/strata-hy4` |
| serve 层 | `/home/cloud/engines/source/strata-control-0.1.66/serve/server.py` |
| Python | `/home/cloud/Strata/.venv/bin/python` |
| 权重(SQ-96,只读) | `/shared/weights/Hy4-Flash-Strata/Hy4-Flash-SQ-96.strata` |
| Engram / Vision(SSD) | `/var/log/nvidia-mps/hy4/` |
| tokenizer(可写) | `/home/cloud/hy4/tokenizer/` |
| lane 配置 | `/home/cloud/deploy/engines/profiles/hy4/strata-{a,b}.json` |
| dispatcher env | `/home/cloud/deploy/engines/active-{a,b}.env` |
| supervisord | `-c /home/cloud/deploy/supervisord.conf`(program:`strata-a`,`strata-b`) |
| 日志 | `/home/cloud/logs/strata-hy4-{a,b}.log`,`/home/cloud/deploy/logs/strata-{a,b}.out.log` |
