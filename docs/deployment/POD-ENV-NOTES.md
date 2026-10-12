# Pod 环境勘察笔记 —— qwen-3.8-flash-next 部署前

> 勘察时间：2026-10-03 16:20 UTC ｜ pod: `group-qwen-3-8-flash-next-799cbdb7-nzpgp` ｜ namespace: `clouds`

## 1. 容器与资源

| 项 | 值 |
|---|---|
| 系统 | Ubuntu 24.04，k3s 容器（PID1 = tini → bash 初始化脚本 → sshd） |
| 用户 | `cloud`，**passwordless sudo 可用** |
| CPU | cgroup 限额 **16 核**（cpu.max 1600000/100000，宿主 76 核 Intel Xeon 8368Q） |
| 内存 | cgroup 限额 **100 GiB**（当前用 ~3 GiB） |
| 磁盘 | `/home/cloud` **13 TB 可用**，持久化 hostPath（`/dev/sdb`），pod 重建不丢 |
| Python | 3.12.3 + pip 24.0（系统级），仅装了 8 个包；`supervisor 4.3.0` 已就位；venv 可用 |
| AI 依赖 | **无 torch / vllm / sglang**，需要自行安装（PyPI 直连正常） |
| 工具 | git / curl / wget / tmux 有；git-lfs、aria2、kubectl、docker **没有** |
| 网络 | `pypi.org` ✅ ｜ `www.modelscope.cn` ✅ ｜ `hf-mirror.com` ✅ ｜ `huggingface.co` ❌ 不可达 |

## 2. GPU（关键约束：与他 pod 共享）

- 3× **RTX 4090 D 24GB**（sm89），driver 580.173.02 / CUDA 13.0
- GPU 通过 **NVIDIA MPS**（`/tmp/nvidia-mps/control`）被多个 pod 共享；`nvidia-smi` 里其他进程显示为 `[Not Found]`（不在本容器 PID namespace）
- 勘察时余量：**GPU0 free 1.8G（93% 占用）｜ GPU1 free 8.6G ｜ GPU2 free 6.3G**，合计约 16.6G —— 部署前必须现查
- 拓扑：**GPU1+GPU2 同 NUMA（NODE 连接）**，GPU0 在另一 NUMA（SYS）；无 NVLink

## 3. 目录约定

| 路径 | 用途 |
|---|---|
| `~/deploy/programs/` | 部署的程序（启动脚本/代码） |
| `~/deploy/logs/` | **标准日志目录**（服务 stdout/stderr 应写这里） |
| `~/deploy/supervisord.conf` | **待创建** —— 存在即触发 pod 启动时自动拉起 |
| `~/deploy/supervisord.pid` / `supervisor.sock` | supervisord 运行时文件（init 启动前会清理陈旧文件） |
| `~/deploy/supervisord.boot.log` | init 自动拉起 supervisord 时的引导日志 |
| `~/logs/` | 另一日志目录（当前空） |
| `/shared/` | 只读共享盘（同 /dev/sdb） |
| `/shared/weights/` | 只读权重库（当前 10 个模型，**无 qwen-3.8-flash-next**） |
| `/shared/pressure/pressure.json` | 节点压力信号，约 5s 刷一次 |

`/shared/weights/` 现有：Qwen3.8-27B-AWQ-INT4 (20G)、GPT-SoVITS-v2pro (14G)、microsoft-Mage-Flow-Turbo (17G)、minicpm-o-4_5 (19G)、Spark-X2.5-4B (7.7G)、Ling-3.0-tiny-int4 (5.5G)、bge-m3 (4.3G)、minicpm-v-4_6 (2.5G)、bge-reranker-v2-m3 (2.2G)、PaddleOCR-VL-1.6 (1.8G)。`/shared` 读取约 **217 MB/s**（20G 模型冷读 ~1.5 分钟）。

## 4. Pod 逻辑与"自动拉起"规则（从 PID1 脚本还原）

pod 重建后 PID1 依次执行：

1. 建立 `~/deploy/programs`、`~/deploy/logs`、`~/logs`；
2. 缺 `~/.local/bin/supervisord` 则 `pip install --user supervisor`；
3. **存活校验**：读 `~/deploy/supervisord.pid`，用 `/proc/<pid>/cmdline` 验证是不是真的 supervisord（陈旧 pidfile 会污染 PID namespace，注释里提到 rag pod 曾因此重建后没起来）；不匹配就删掉 pid/sock；
4. 若 supervisord 没在跑 **且** `~/deploy/supervisord.conf` 存在 → 后台 `supervisord -c ~/deploy/supervisord.conf`（日志追加到 `supervisord.boot.log`）；
5. `exec sshd -D -e` 对外提供 SSH。

**⇒ 推论出的部署规则**：只要把程序放进 `~/deploy/programs/`、把 `supervisord.conf`（`autostart=true`）放到 `~/deploy/`，之后无论 pod 怎么重建都会自动拉起；现场重载用 `supervisorctl` 即可。日志按约定写 `~/deploy/logs/`。supervisord 的 unix socket 惯例放 `~/deploy/supervisor.sock`（与 init 的清理逻辑对应）。

**deploy.sh 目前容器内不存在** —— 坐标未知，待确认是平台经 SSH（网关 10.42.0.1 登录 cloud 用户）注入执行，还是需要我们自己写。若自写，建议职责：同步 programs/conf → `supervisorctl reread && update && restart`。

## 5. 线索：平台期望的应用形态

`~/.claude/settings.json` 的 allow 列表留有上一类部署的痕迹，暗示标准交付物是一个监听 **127.0.0.1:8080** 的应用：

- 健康检查：`GET /api/me`、`GET /api/config`（含 `infer_ready` 字段）
- 资源/库管理：`scripts/backfill_library.py`、`tests/test_assets.py`、`app/*.py`

## 6. 部署 qwen-3.8-flash-next 待办清单

- [ ] 确认权重来源与落盘位置（`/shared/weights` 只读且没有该模型；可选 ModelScope / hf-mirror 下载，或平台同步）
- [ ] 确认 deploy.sh 来源与调用方式
- [ ] 选推理引擎并安装（vllm/sglang 等，需适配 sm89 + 共享显存环境）
- [ ] 起服务前查 `pressure.json` + `nvidia-smi` 实余量，用 `CUDA_VISIBLE_DEVICES` 选卡（多卡优先 GPU1+2）
- [ ] 程序入 `~/deploy/programs/`，conf 入 `~/deploy/`，日志出 `~/deploy/logs/`，`autostart=true`

## 7. 常用命令

```bash
nvidia-smi                     # GPU 实况（注意他人占用）
cat /shared/pressure/pressure.json   # 节点压力（cpu/gpu/gpu_mem/mem/bw + level）
free -h                        # 容器口径内存（/usr/local/bin/free 已改写）
~/deploy/../.local/bin/supervisorctl -c ~/deploy/supervisord.conf status
tail -f ~/deploy/logs/<svc>.log
```

## 8. Strata 项目 & 模型下载（补充）

- `/home/cloud/Strata` = **Strata**（llama.cpp 系的 Qwen3.8-Flash-Next 推理引擎，C++/CUDA + Python 服务 + 8080 端口 API/网页），git 仓库 origin `https://github.com/Niko1221/Strata.git`。Agent 安装指南在 `docs/AI_SETUP.md`（受 `AGENTS.md` 约束：不暴露 8080 于外网除非配 API key）。
- 模型文件走 **GGUF**（ISTA-DASLab GSQ-RCO 量化），不是 HF safetensors；默认放 `<Strata 同级>/Strata-data/models/<尺寸>/`，可用 `--data-dir/--models-dir/--gguf-dir` 改。
- **已定尺寸：IQ3_XXS**（用户速度优先拍板：官方 62 tok/s、质量 great、下载 76.7GB；可选 Q2_0=94 最快 / IQ2_XS=79 / IQ3_S=53 最慢最好）。pod 内无足够存储、/shared 只读，**由用户在可写 /shared 的机器上下载**。交付物：`download-qwen3.8-flash-next.sh`（SIZE 可切换、默认 IQ3_XXS；平铺下载到 `/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-$SIZE`；断点续传 + 字节数 + SHA-256；走 hf-mirror ~6.3MB/s，全量约 3.5h）＋ `download-guide-qwen3.8-flash-next.md`（指南）。布局可直接作为 Strata `--gguf-dir`。已打包为 `qwen3.8-flash-next-download-v2.tar.gz`（含模型下载脚本 + MTP 预取脚本 + mtp_fetch.py + 指南 + README + SHA256SUMS；下载 URL、字节数、SHA-256 均与 HF API 逐项复核，解包后实测自足可用）。v1 包已删除。

**2026-10-04 复核：权重已就位且完整可用** —— `/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/` 三个文件：字节数精确匹配、SHA-256 与官方发布值全部一致；GGUF v3 结构完好（分片1 1223 张量 + 分片2 1 张量 = split.tensors.count 1224，split 0/2 + 1/2 呼应；架构 qwen4exp，context 262144，专家 512/激活 10；mmproj 为 clip 视觉编码器 449M）；权限 1003:1003 rw-rw-r-- 全局可读。**MTP draft 层**（~5.2GB、31 个张量、来自 Qwen/Qwen3.8-Flash-Next）：已交付 `download-mtp-draft.sh` + `mtp_fetch.py`（纯标准库、按 Range 只取 31 个 mtp.* 张量、逐张量 SHA256、可续传；已在 pod 内实测全流程，走 hf-mirror）。**2026-10-04 状态：用户已在可写机器执行完毕** —— `/shared/weights/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/mtp/` 下 31 个张量齐全（5,214,301,696 B），pod 侧独立重算 SHA-256 **31/31 与发布方固定值一致**，manifest 与官方表一致。部署时把该 `mtp/` 目录拷入 pod 数据目录（`Strata-data/mtp/`），setup 即跳过网络、本地打包复用。
- 需要的文件（repo `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`，revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09`）：
  - `IQ3_S/…-IQ3_S-00001-of-00002.gguf` 54,817,524,224 B（sha256 4c1eb2ce…aca3）
  - `IQ3_S/…-IQ3_S-00002-of-00002.gguf` 28,800,138,432 B（sha256 316b46f3…e113）
  - `mmproj-Qwen3.8-Flash-Next-BF16.gguf` 907,543,008 B（sha256 b1a82259…9bd0）
- 首次启动另有 ~5GB MTP draft 层（来自 `Qwen/Qwen3.8-Flash-Next` 原仓库，setup 自动拉取）。
- **/shared 写不进去**：ro 挂载 + 容器无 CAP_SYS_ADMIN（连 remount 都不行），发布到 /shared 需宿主机侧操作；用户已知晓，暂缓下载（"当前存储不够"）。
- 网络：PyPI ✅ / ModelScope ✅ / hf-mirror.com ✅ / huggingface.co ❌（Strata setup 支持 `HF_ENDPOINT`）。

## 9. Strata 部署记录（2026-10-04，已完成并对外服务）

> 📄 完整部署文档见 **`/home/cloud/docs/deployment/STRATA-DEPLOYMENT.md`**（原理、过程、验证结果、运维手册、附录）。

- **引擎**：Linux 无预编译包（所有 release 只有 Windows 资产）→ 源码编译。github.com 不通但 codeload.github.com 通 → 预先用 codeload 拉钉住 commit 的 llama.cpp 源码放 `third_party/llama.cpp/`（setup 见即复用）。编译用挂载的 CUDA 12.4（sm_89 无版本门槛），约 10 分钟。
- **模型文件**：/shared 只读，setup 校验后要写 `.done` 标记会失败 → 在 pod 数据目录放**符号链接**指向 /shared（`/home/cloud/Strata-data/models/IQ3_XXS/*.gguf → /shared/weights/...`），标记写在本地侧；MTP 从 /shared 拷入 pod 后本地打包（mtp_pack + mtp_rt）。
- **服务**：supervisord 管理（`~/deploy/supervisord.conf`，autostart/autorestart/stopasgroup；socket/pid 与 PID1 清理约定一致）→ **pod 重建自动拉起**。启动脚本 `~/Strata/run-iq3_xxs.sh`；**0.0.0.0:8080**，OpenAI(`/v1/chat/completions`) + Anthropic(`/v1/messages`) 双协议；API key 在 `~/logs/strata-api-key.txt`；模型名 `qwen3.8-flash-next-iq3_xxs`；**上下文 262144**（KV int8、resident 32768、KV streaming 3.09GiB 在 RAM）；跑在 **GPU1**（CUDA_VISIBLE_DEVICES=1）。
- **关键调优（性能差 7 倍的根因）**：引擎 `--pool-workers` 默认"每个物理核"=76，而 pod cgroup 只有 16 核配额 → 严重 CFS 节流（累计 2242s），prompt/decode 全被拖死。改成 `--pool-workers 12` 后**节流归零**。另加 `--ple-io ram`（28.8GB PLE 查表进页缓存；`mlock` 因硬限 8MB 不可用，引擎自动降级为 touch 页，效果接近）。均写入 `strata-iq3_xxs.json` 的 args，重启即生效。
- **性能实测**：冷启动 8.5 tok/s → 渐热 22.9 → 缓存热 **71.8 tok/s**（超官方同档参考 62），草稿接受率 ~65%。
- **多模态（已开启）**：`--vision`（GPU 编码器 strata-vision，`--max-tokens 1024`）+ `--vram-reserve-mib 700`；`/health` 显示 `images: true`；实测读图准确（文字/图形/颜色全对），带图请求 37.4 tok/s。
- **并发模型**：HTTP 层全收（ThreadingHTTPServer），生成**严格单序列 FIFO 排队**（"One sequence at a time behind a FIFO"）；`GET /status`（busy/queued/phase/tokens_per_s）与 `GET /slots`（单槽）可观测（需 API key）；**无内建队列上限/超时/429**——要"过载拒绝"需在入口层（网关）做。
- **本盘特性**：随机读 6.9ms（机械盘级）/ 顺序 ~217MB/s；PLE 表读盘就是它的命门。
- **MinIO 归档**：`minio-upload.py` 上传模型+MTP 到桶 `qwen-3.8-flash`（in-cluster，10.43.122.213:9000），后台运行中，日志 `~/logs/minio-upload.log`。
- 备份配置：`~/Strata/strata-iq3_xxs.json`（引擎全部参数）、`~/deploy/supervisord.conf`。

**并发批处理（2026-10-04 晚，已完成）**：集成社区 PR #559（blange48，commit bd400f77；base 恰为本仓库 99f3dbd；17 文件 +2057/−110）+ 本地加固补丁（引擎重启 epoch 失效、unload 守卫、/status 状态字段、batch_test 工具兼容；见 `archive/patches/strata-hardening.patch`）。配置 `--batch 4`。实测（热态）：solo 1 路 76.8；2 路每路 52.0/52.9（合计 104.0）；4 路每路 ~34.8（合计 138.2）。验证全绿：官方 batch_test 逐 token 一致（精确档）、超槽 5 路全对题、断连不串流、崩溃注入（在途批请求时 kill -9 → 全部 503 干净快速失败、挂起慢客户端干净关闭、自动重启 418s 恢复）。回滚：`engine/strata.pre-batch` + 去掉 `--batch`（见 STRATA-DEPLOYMENT.md §7.5）。已知限制见 §7.4（槽内无 MTP 草稿、timings 字段偶发缺失等）。

## 10. 备注

- `pressure.json` 当前：cpu/gpu/mem/bw 全 `low`，`gpu_mem 0.75`（节点显存已用 75%）。
- SSH 入口：`10.42.0.1 → 10.42.0.232:22`（VSCode Remote）；pod 主机名即 pod 名。
- 本容器内无 k8s 凭据可用（API 访问被安全策略禁止），pod 状态只能从容器内推断。
