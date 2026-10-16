# 网关运维手册 —— 改完配置怎么让它生效

> 适用：外网唯一入口 **RAG 网关 `rag-proxy`（:8080）**、前端静态页、以及**引擎（strata-a/b）的重启边界**。
> 一句话前提：**8080 是对外的，停一秒外面就断一秒**，所以任何重启前先想清楚代价、先验证配置、重启后立刻自检。

---

## 0. 速查（最常用的四条）

```bash
CTL="/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf"

$CTL status                    # 谁在跑
$CTL restart rag-proxy         # 让 config.json 的改动生效（1~3 秒断流）
$CTL tail -f rag-proxy stdout  # 跟着看日志
curl -s http://127.0.0.1:8080/health   # 起来没有、上游通不通
```

**`-c /home/cloud/deploy/supervisord.conf` 不能省** —— 不带它 supervisorctl 会去连 `localhost:9001`，
报 `refused connection`（我们走的是 unix socket，见 §1）。

---

## 1. 谁在管这些进程

| 项 | 值 |
|---|---|
| 进程管理器 | supervisor（平台约定：容器启动脚本自动拉起，pod 重建后自己回来） |
| 主程序 | `~/.local/bin/supervisord`（普通用户装的，**不要**用系统 systemd） |
| 配置文件 | `~/deploy/supervisord.conf` ← **平台维护，不要手改** |
| 控制入口 | `~/.local/bin/supervisorctl -c ~/deploy/supervisord.conf` |
| socket | `~/deploy/supervisor.sock`（unix socket，本机可用） |
| 日志目录 | `~/deploy/logs/<程序>.out.log` / `.err.log` |
| 开机自启 | 只要 `~/deploy/supervisord.conf` 在，容器启动脚本就会拉起来（`autostart=true` 的程序随之启动） |

**当前受管的程序**（`$CTL status` 的实际输出）：

| 程序 | 是什么 | 端口 | 重启代价 |
|---|---|---|---|
| `rag-proxy` | 外网唯一入口（RAG 网关 + 记录 + 对话同步） | 8080 | **1~3 秒断流**，在途请求会断 |
| `strata-a` | 引擎实例 A（快道，GPU0，核 0-15） | 127.0.0.1:8091 | **五到八分钟**（要重读几十 GB 权重） |
| `strata-b` | 引擎实例 B（普道，GPU1，核 38-53） | 127.0.0.1:8092 | 同上 |
| `strata` | 单卡模式的引擎（`layout.sh` 切布局用，平时 STOPPED） | — | — |
| `layout-restore` | 开机恢复布局的一次性任务，跑完就 EXITED，**正常** | — | — |

---

## 2. 改 `rag_proxy` 的配置 → 怎么重启

### 2.1 先搞清"哪些改动需要重启"

**全部都需要。** 网关的配置是**启动时读一次**（`main()` 里 `load_config()` → 全局 `CFG`），
之后不再读盘 —— 没有热加载。包括 `infer_store`（推理记录）、`model_routes`（模型分流）、
窗口/检索预算、`oauth`、日志开关…… 改完一律要 `restart rag-proxy`。

> 例外只有一个：**前端**（页面）不需要重启任何东西，见 §5。

### 2.2 配置文件在哪

| 文件 | 作用 |
|---|---|
| `~/rag-proxy/config.json` | **线上配置**（唯一的生效来源） |
| `~/rag-proxy/config-test-*.json` | 各种测试/临时实例的配置，**不影响线上**（详见 §4） |
| `~/rag-proxy/rag_proxy.py` | 代码（改代码同样要重启才生效） |
| `~/logs/strata-api-key.txt` | 引擎 API key（代理内部用，**别外传**） |
| `~/rag-proxy/.session-secret` | 登录会话签名密钥（删了=所有人重新登录） |
| `~/.minio.env` | 对象存储凭证（记录归档/对话同步用；chmod 600，不进 git） |

### 2.3 标准流程（照做即可，别跳步）

```bash
CTL="/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf"
cd ~/rag-proxy

# ---- 0) 改之前先备份，回滚才有得回
cp config.json "config.json.bak-$(date +%Y%m%d-%H%M)"

# ---- 1) 改配置（用编辑器改 config.json）……

# ---- 2) 语法自检：JSON 不合法的话，重启 = 直接把网关停在那里起不来
python3 -m json.tool config.json > /dev/null && echo "JSON 合法"

# ---- 3) （强烈建议）先起一个临时实例验证，别拿线上试 —— 见 §4

# ---- 4) 重启（1~3 秒断流）
$CTL restart rag-proxy

# ---- 5) 自检：五条命令（见 §3），任何一条不对就按 §2.4 回滚
```

### 2.4 出问题怎么回滚

```bash
cd ~/rag-proxy
cp config.json.bak-20261016-1200 config.json     # 换回上一步那份
/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf restart rag-proxy
```

**如果起不来（`status` 显示 FATAL / 反复重启）**：先看日志尾部，那里的报错通常就是原因：

```bash
tail -40 ~/deploy/logs/rag-proxy.err.log
tail -40 ~/deploy/logs/rag-proxy.out.log
```

常见就三种：JSON 写坏了、`api_key_file` 路径不对、端口被别的临时实例占着（见 §7）。

### 2.5 重启会带来什么副作用（心里有数）

- **在途的流式回答会断**（客户端要重发）——所以别在有人正长回答时重启；
- **网关侧的会话状态清零**：`/health` 的 `sessions` 归零，之前攒的检索块/前缀复用没了 →
  重启后**第一轮长请求会明显慢**（要重新嵌入+组装），几轮之后回到正常；
- **推理记录不受影响**：写盘是后台线程，重启时没封口的分段会在下次启动时自动收尾并补传到对象存储
  （见 `~/docs/services/inference-records.md` §11）；
- 引擎（GPU 上那两个实例）**完全不受影响**，正在生成的推理不会被这次重启打断。

---

## 3. 重启后的自检（五条，永远按这个来）

```bash
KEY=$(cat ~/logs/strata-api-key.txt)

# ① 网关活着、上游两条通道都在
curl -s http://127.0.0.1:8080/health | python3 -m json.tool | head -20
#    期望：status=ok、upstream=ok、upstreams 里 8091/8092 都是 ok

# ② 监控数据接口（前端监控页的数据源，不需要登录）
curl -s -o /dev/null -w "concurrency %{http_code}\n" http://127.0.0.1:8080/concurrency   # 200

# ③ 需要登录的接口仍然拦得住（不是"谁都放行"）
curl -s -o /dev/null -w "chats %{http_code}\n"     http://127.0.0.1:8080/chats            # 401
curl -s -o /dev/null -w "infer/list %{http_code}\n" http://127.0.0.1:8080/infer/list      # 401

# ④ 真实跑一次推理（最硬的证据：网关到引擎整条链路通不通）
curl -s -m 120 -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash","messages":[{"role":"user","content":"说一句你好"}],"max_tokens":16,"stream":false}' \
  | python3 -c "import sys,json;d=json.load(sys.stdin);print('回答:',(d['choices'][0]['message'].get('content') or '')[:40])"

# ⑤ 推理记录：这次自检应该也留下一条（有记录=记录链路没问题）
curl -s -H "Authorization: Bearer $KEY" "http://127.0.0.1:8080/infer/list?limit=1" \
  | python3 -c "import sys,json;d=json.load(sys.stdin);print('记录数',d['total'],d['rows'][0]['id'] if d['rows'] else '')"

# ⑥ 日志里没有 Traceback
grep -c "Traceback" ~/deploy/logs/rag-proxy.out.log
```

**一条命令版**（改完 config 想一把梭，建议还是逐条看）：

```bash
CTL="/home/cloud/.local/bin/supervisorctl -c /home/cloud/deploy/supervisord.conf"
python3 -m json.tool ~/rag-proxy/config.json >/dev/null && $CTL restart rag-proxy && sleep 3 \
  && curl -s http://127.0.0.1:8080/health | head -c 200 && echo \
  && curl -s -o /dev/null -w "concurrency %{http_code}  " http://127.0.0.1:8080/concurrency \
  && curl -s -o /dev/null -w "chats %{http_code}\n" http://127.0.0.1:8080/chats
```

---

## 4. （推荐）先在临时实例上试，别拿线上当试验田

改配置前最稳的做法：**换一个端口起一份副本**，跑通了再动线上。测试脚本 `test-auth-routes.sh`
就是这套路（临时端口 + 临时配置 + 临时会话密钥，完全不碰线上）。

```bash
# 起一个临时实例：端口 8181、记录落到 /tmp（不污染线上的索引/分段）
mkdir -p /tmp/gwtest && python3 - <<'PY'
import json
cfg = json.load(open("/home/cloud/rag-proxy/config.json", encoding="utf-8"))
cfg["listen_port"] = 8181
cfg.setdefault("infer_store", {}).update({"dir": "/tmp/gwtest/segs", "db": "/tmp/gwtest/infer.db",
                                          "minio_prefix": "infer-test-playground"})
json.dump(cfg, open("/tmp/gwtest/config.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
PY
/home/cloud/Strata/.venv/bin/python /home/cloud/rag-proxy/rag_proxy.py \
    --config /tmp/gwtest/config.json > /tmp/gwtest/out.log 2>&1 &

sleep 3
curl -s -o /dev/null -w "临时实例健康 %{http_code}\n" http://127.0.0.1:8181/health
tail -20 /tmp/gwtest/out.log          # 有报错这里立刻能看到

kill %1                                # 试完关掉（**别留在那儿**，会占端口、也会往真引擎发轮询）
```

要点：临时实例**是连真引擎的**（会轮询 /v1/status、/metrics，也可能真的发推理），
所以别拿它做压测；试配置本身没问题。

---

## 5. 前端（页面）改了怎么发布：**不用重启任何东西**

引擎按请求读静态文件，所以发新版就是"把文件换掉"。

```bash
cd ~/Strata/serve/webapp
./tools/deploy.sh                 # 构建到暂存目录 → 逐个拷贝 → index.html 最后覆盖（切换窗口最小）
```

`deploy.sh` 会把产物发到 **`~/Strata/serve/web/`**（引擎静态服务目录），并清掉旧哈希文件。
页面改动的效果：**用户刷新即见**，不需要重启网关，更不需要重启引擎。

> 注意引擎只服务 `/web/<扁平文件名>`、`/fonts/<名>`（没有子目录）——
> 这是 `vite.config.js` 里 `assetsDir:"" / cssCodeSplit:false / base:"/web/"` 的原因，改构建配置前先读 `README`。

---

## 6. 引擎（strata-a / strata-b）：**红线，别随手重启**

- 引擎配置：`~/Strata/strata-iq3_xxs-a.json`（快道/GPU0）、`~/Strata/strata-iq3_xxs-b.json`（普道/GPU1）；
  启动脚本：`~/Strata/run-iq3_xxs-a.sh` / `-b.sh`（里面钉了 CPU 核和端口）；
  supervisor 里的程序名就叫 `strata-a` / `strata-b`。
- **重启一次 ≈ 5~8 分钟**（要重新读几十 GB 权重、重建专家缓存），这期间那条通道的对话全不可用；
  两条一起重启 = 服务整体停摆。实测一轮冷启恢复约 **418 秒**。
- 所以：**任何"改引擎配置 / 换二进制 = 重启引擎"的操作，必须先跟用户确认**（这是本项目写死的红线）。
  真要动，优先**一次只重启一条通道**（先 B 后 A），另一条还能对外服务。
- 判断引擎是否需要动，先看状态：`curl -s http://127.0.0.1:8080/concurrency | python3 -m json.tool | head -40`
  （两条通道的 up/槽位/GPU/在途都在里面，不需要登录）。

---

## 7. 常见症状 → 怎么办

| 症状 | 多半是 | 怎么办 |
|---|---|---|
| `$CTL status` 显示 `rag-proxy FATAL` / 反复重启 | config.json 写坏了、`api_key_file` 找不着、端口被占 | 看 `~/deploy/logs/rag-proxy.err.log` 尾部；回滚配置 |
| supervisorctl 报 `refused connection` | 忘了 `-c ~/deploy/supervisord.conf` | 补上 `-c` |
| 端口被占用起不来 | 有临时实例/别的测试还开着 | `pgrep -af rag_proxy.py` 看清是谁，别杀线上那个（PID 会比测试实例老、且被 supervisor 管着） |
| 重启后第一轮对话很慢 | 会话状态清零（检索块/前缀复用没了） | 正常，几轮后恢复；不是故障 |
| 页面 401 一片 / 「记录」页报需要登录 | 没登录、也没填 API token | 页头登录，或「关于 → 设置」里填 token |
| 长对话回答变短/变差 | 检索/组装被降级（例如内网嵌入端点不可达） | 看 `/health` 的 `counters`：`embeds_done=0` 且 `embed_errors` 增长 = 嵌入端点坏了，见 `~/docs/services/rag.md` 的端点；改完 RAG 配置怎么验证见 `~/docs/services/rag-config-testing.md` |
| 推理记录里"上下文"一列全是「透传（估算）」 | 同上：组装路径没跑起来（窗口内不需要组装时也是这个值，属正常） | 先确认 `assembled` 计数有没有在涨 |

---

## 8. 不要做的事

- **别手改 `~/deploy/supervisord.conf`** —— 平台维护，改了 pod 重建后会被覆盖，出问题不好排查；
- **别 `kill -9` 线上进程**：supervisor 会拉起，但会留下未封口的分段、断掉在途请求，
  正常姿势是 `$CTL restart <程序>`；
- **别把密钥写进代码 / git / 文档**：key 在 `~/logs/strata-api-key.txt`、对象存储凭证在 `~/.minio.env`、
  会话密钥在 `~/rag-proxy/.session-secret`，都是 600 且已进 `.gitignore`；
- **别在负载高的时候重启**：先看 `/shared/pressure/pressure.json`（`level` 有 `high` 就等一等）；
- 别用 `nohup ... &` 起"临时线上实例"占着 8080 —— 8080 只有 supervisor 那一个主人。

---

## 9. 关键路径速查

```
网关代码        ~/rag-proxy/rag_proxy.py          记录模块 ~/rag-proxy/infer_store.py
网关配置        ~/rag-proxy/config.json           登录   ~/rag-proxy/.session-secret
网关日志        ~/deploy/logs/rag-proxy.out.log / .err.log
记录索引/分段   ~/logs/infer.db   ~/logs/infer-segs/<日期>/
对象存储        s3://qwen-3.8-flash/infer/…（归档）· backup/…（每日备份）· 凭证 ~/.minio.env
对话同步        ~/logs/chats/（MinIO 不可用时的本机兜底）
引擎配置        ~/Strata/strata-iq3_xxs-a.json / -b.json
引擎启动脚本    ~/Strata/run-iq3_xxs-a.sh / -b.sh
前端工程        ~/Strata/serve/webapp/（发布 ~/Strata/serve/web/，用 tools/deploy.sh）
进程管理        ~/deploy/supervisord.conf（只读）· 控制 ~/.local/bin/supervisorctl -c …
服务文档        ~/docs/services/inference-records.md（记录）· ~/docs/services/rag.md（内网端点）
```

---

_相关：`~/docs/deployment/STRATA-DEPLOYMENT.md`（引擎侧部署全貌）、`~/docs/deployment/POD-ENV-NOTES.md`（环境与坑）。_
