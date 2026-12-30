# MiniCPM-o 5.5 主干与插件化改造（2026-12-30）

## 1. 目标与边界

目标：把 MiniCPM-o 5.5 全模态能力接入**现有 Strata qwen35 引擎 + MaaS runtime**，不替换入口、
路由和主推理引擎；主干只保留模型无关的通用契约，其余拆为可插拔插件：

- **主干（Strata C++ core / MaaS runtime）**
  - 通用多模态 embedding 流 MME1（SVE1 兼容）+ 通用 `PromptPlan`/`MediaRecord` 契约；
  - 通用 ModalityPlugin 注册表（按模型元数据匹配、提供 PromptPlanner）；
  - 通用 HID1 hidden-state 流与 serve `hidden_out=<path>`；
  - MaaS `Service.prepare` / `generate_raw` 插件挂载点；协议插件 HTTP/WS 路由钩子；
  - `StrataEngine.generate(..., hidden_out=...)`；frontend 保留音频 content part。
- **模型插件 `minicpmo`（`maas/llm/plugins/minicpmo/` + Strata `src/models/minicpmo/`）**
  - MiniCPM-o 5.5 识别、prompt 布局、canvas M-RoPE 规划（C++ `plugin.hpp`）；
  - 原生模态 worker `strata-omni-plugin`：vision encoder → MME1、Whisper audio encoder →
    MME1、20 层 ggml talker + Token2Wav → 24 kHz WAV；
  - Python 插件：chat template 渲染/placeholder 展开、worker 进程管理、HID1 过滤与 TTS 调用。
- **协议插件（`maas/llm/plugins/protocols/`）**
  - `omni_http`：`/v1/stream/{omni_init,prefill,decode,break}` + `/v1/health` `/live`；
  - `realtime`：WebSocket `/backend`（`session.init` / `input.append` / `session.close`），
    `turn_based` / `full_duplex` / FC 事件框架；
  - `duplex.py`：模型无关的 `ConversationSession`（历史、unit、TTS、事件生成）；
  - 主干 OpenAI `/v1/chat/completions`、Anthropic `/v1/messages` 继续可用；同一模型可同时挂多个协议插件。

## 2. 关键文件

### Strata worktree `/home/cloud/wt/minicpmo55-adapt`（`feat/minicpmo55-adapt`）
- 主干：
  - `include/strata/core/multimodal_prompt.hpp`、`modality_plugin.hpp`、`hidden_stream.hpp`
  - `include/strata/artifact/gguf_reader.hpp`：`qwen35moe.nextn_predict_layers` 可缺省（0 MTP）
  - `src/models/qwen35/q36_engine.cu`：MME1/SVE1 通用 planner、MiniCPM prompt 插件调用、Q4_K 反量化、
    `hidden_out` HID1 导出
- MiniCPM 模型插件：
  - `include/strata/models/minicpmo/plugin.hpp`（prompt/canvas M-RoPE/能力位）
  - `src/models/minicpmo/plugin/`（`omni_plugin.*`、`vision.cpp`、`audition.cpp`、`tts_engine.*`、
    `token2wav/`、`media_io.cpp`、`mme1.h`、`omni_plugin_main.cpp`）
  - `src/vision/CMakeLists.txt` 增加 `strata-omni-plugin` 目标
- 测试：`tests/core/model_family_test.cpp`、`tests/core/multimodal_prompt_test.cpp`、
  `tests/integration/minicpmo_strata_harness.py`

### MaaS `/home/cloud/maas/llm`
- 主干接线：`runtime/serve/server.py`（model/protocol 插件装载与路由钩子、`generate_raw`）、
  `runtime/serve/frontend.py`（音频 content part）、`adapters/strata_serve/engine_ipc.py`（`hidden_out`）
- 插件：`plugins/{__init__,registry,mme1}.py`、`plugins/minicpmo/{model,prompt,workers,hidden}.py`、
  `plugins/protocols/{common,duplex,omni_http,realtime,wsutil}.py`
- 测试：`plugins/tests/test_minicpmo_plugins.py`、`plugins/tests/minicpmo_maas_harness.py`
- 配置模板：`profiles/minicpmo-o55.example.json`、说明 `plugins/README.md`

## 3. 实现要点

- **Vision**：native worker 解码图片 → llama.cpp-omni 移植的 SigLIP + vit_merger + DownsampleMLP（ggml CUDA）
  → MME1（缩略图 + slices + canvas/offset/flags）。与 llama-omni 参考 MME1 fixture 逐 float 位对比：
  `test.png`/`wide.png` headers 与 tensor 数据 `maxdiff=0.0`。
- **Audio**：Whisper encoder + audio projector → MME1；CPU 与 CUDA 结果一致（cos≈0.99999）；
  与 Strata 引擎注入后对自生成中文语音转写正确。
- **TTS**：默认从主引擎 `hidden_out` 读取 HID1，过滤普通文本 token（GGUF token_type==1），
  `emb_text(token) + L2Norm(projector_semantic(hidden))` 构造 condition；ggml 20 层 talker
  （RoPE/RMSNorm/SwiGLU/KV cache + head_code）采样 0..6561 audio token；`Token2WavSession`
  输出 24 kHz PCM/WAV（16-bit mono）。测试：6 text tokens → 100 audio tokens / 99,840 samples
  (4.16 s)，talker 302 ms、T2W 508 ms；闭环音频编码 + Strata 转写得到「噢，你好，今天过得怎么样？」。
- **协议插件**：`omni_http` 复用 `Service.generate_raw` 与 TTS side files（`wav_0.wav` /
  `tts_output_merged.wav` / `generation_done.flag`）；`realtime` 用通用 `ConversationSession`
  维护历史、unit 计数和事件，支持 turn-based text/image/audio/TTS、full_duplex 单位/视频帧/TTS、
  FC 事件帧与错误关闭。

## 4. 验证结果

| 测试 | 结果 |
| --- | --- |
| C++ `model_family_test` / `multimodal_prompt_test`（default-geometry build） | ALL PASSED |
| Strata GPU harness（文本/视觉单图/宽图 slices/音频/hidden_out+GENI） | 5/5 PASS（此前窗口） |
| `strata-omni-plugin` vision 输出 vs llama-omni 参考 MME1（test/wide） | headers + 数值 maxdiff=0.0 |
| TTS talker+Token2Wav 闭环（Strata hidden → WAV → audio encoder → Strata） | 转写正确；4.16 s @ 24kHz rms≈0.08 |
| MaaS plugin unit tests（MME1/HID1/prompt/registry/events） | 5/5 PASS |
| MaaS 全栈 harness（OpenAI text/image/audio + omni_http 9 项 + realtime WS 6 项） | **15/15 PASS**（`/home/cloud/logs/minicpmo-server/maas_harness.log`） |
| 既有 MaaS `test_server`/`test_lifecycle`/`test_silence`（148 tests） | 既有失败与本次无关（web 静态资源名、fake engine 缺 `ctl`） |

## 5. 已知边界

- 当前 `realtime` 的 `full_duplex` 是**单位级状态机 + 每单位走现有 Strata 请求/响应推理路径**
  （累积历史、带媒体/TTS、FC 事件框架），不是 llama-omni 的增量 KV 滑动窗口 +
  `<|listen|>/<|speak|>` 同步决策 + FC 约束解码；真正的同时听/说需要给 Strata q36 serve
  增加增量音频 prefill / KV 滑动窗口/保留接口。插件边界（protocol `duplex.py` + model plugin
  capability）已按此预留。
- 模型原生 `MiniCPM-o` 的 `<image_id>` 未启用（O5.5 模板 `use_image_id=false`），与参考一致；
  audio 1 秒小片段的质量受音频内容与 prompt 影响，自生成中文语音闭环验证正常。
- 生产未切换：当前生产仍为 Qwen4 release；测试结束恢复 `strata-a` + `health-watchdog` 并复验契约。

## 6. 补充：生产基线合并与线上验收版本（2026-12-30 晚）

- 基线差异说明：生产 release `qwen4-opt-main-20261217` 来自 MaaS-Infra main `20144aaf` 的 `engine/` 子树 `8dfc283`（含 DEC-3 serve 拆分/qwen4 plugin）；原内层 worktree 基点 `c9db8e20e` 虽 `q36_engine.cu` 等文件一致，但整树不同。
- 已在外层仓库新建 worktree `/home/cloud/wt/maas-minicpmo-prod`（分支 `feat/minicpmo55-prod`，基于 `20144aaf`），把多模态主干改动移植到 20144aaf 的 engine 子树，构建通过：
  - `strata`、`strata-q36`、`multimodal_prompt_test`、`plugin_kernel_registry_test`、`qwen4_plugin_test` 全部 PASS。
- 新不可变 release：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230`（`strata` sha256 `84b00de122f52e8eb6ef2a2be76462af37a614ca74b0aa2f9a86d192393439e1`；`strata-vision` 未改沿用原文件）。
- 已走生产门禁切线上：停 `health-watchdog` → 停 `strata-a` → 切 `releases/current` → 启 `strata-a` → `verify_contract.py` **20/20 PASS** → 重启 watchdog；线上 `/health` 显示 `engine_version=strata-qwen4-0.1.61-sha.84b00de1`，模型 Q8_0 Uncensored 3-GPU（profile 的 `model_name` 显示字符串仍为旧 `qwen4-35b-iq3_xxs`，实际权重为 Q8_0 路径，PLE 沿用 base IQ4_NL 表）。
- 回滚：`ln -sfn /home/cloud/maas/llm/releases/qwen4-opt-main-20261217 /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`。
- 额外缺口修复：audio worker >30s 改走 `audition_offline_encode_chunked`（33.3s 测试 330 tokens），vision worker 支持 `SETMAX`，`omni_http` 透传 `max_slice_nums`；realtime WebSocket 增加 `/v1/realtime` 别名。
- 仍未完成：模型原生同步全双工（增量 KV/滑动窗口 + listen/speak + FC 约束解码）、TTS 生成中流式 PCM、OpenAI 普通模式音频输出、视频文件解码抽帧、完整发布包与 soak 回归。


## 7. 2026-12-30 收尾：真·全双工、FC 约束解码、流式 TTS、标准协议、视频与发布

### 7.1 真·全双工（O5 原生）
- **Prompt 对齐 llama-omni O5**：`<|im_start|>system\nStreaming Duplex Conversation! <system>\n<|audio_start|>` +
  参考音频 embedding + `<|audio_end|><|im_end|>\n`；unit 前缀累积
  `<unit> [<user_video_slot>…] [<user_audio_slot>…] <ai_spoken_slot>`，生成后追加
  `<stop></ai_spoken_slot></unit>`（`<stop>` = `<|listen|>` / `<|chunk_eos|>` / `<|chunk_tts_eos|>`，max_new 时补 `chunk_eos`）。
- **采样约束**：`ban_ids` 屏蔽 slot/event 协议 token 与 `<|tts_pad|>`（`<|chunk_eos|>` 保留为自然停）；`<|turn_eos|>` 作为回合边界可继续生成。
- **C++ 规划修复**：duplex 音频记录（`kMediaDuplexUnit`）仅在 `<unk>` 占位单元处消费，修复此前在 `<unit>` 标记处误报
  “placeholder cell is not <unk>”。
- **KV 前缀复用**：engine 日志验证跨 unit `reused 127/175、179/295`，新增视频帧 unit `179/295 -> 116 fresh` 正常。
- **验证**：WS `/backend` 多 unit（listen→speak→视频帧 speak）；响应变为流式逐 token text delta；unit 音频按 Token2Wav 窗口流式推送。

### 7.2 FC（Function Calling）约束解码与工具事件
- 新增 `mechanism`：
  - `plugins/protocols/fc_protocol.py`：O5 slot 协议 Sym 表、`FcFsm`（BeforeSystem→BetweenUnits→UnitOpen→Prefilled→Spoken/NonSpoken→…）、
    `model_constraints()`（allow_ordinary 时屏蔽非文本/协议 token；否则只允许指定符号）、tool call XML 解析与 JSON Schema 参数类型转换。
  - `plugins/minicpmo/fc.py`：FC system prompt（`<|im_start|>system\n` + text/audio segments + tools 块 + `<|im_end|>`）、
    unit 媒体 prefill、`<input_event_slot>` 编解码（tool_started/tool_response/standalone_event）、spoken/non-spoken 双 slot 驱动、
    约束贪心解码（每步 `max_new=1` + `ban_ids/allow_ids`，KV 前缀增量复用）、完整事件流
    `response.unit.started / spoken.delta / spoken.end / think.* / tool_call.* / non_spoken.end / unit.committed / warning`。
  - **引擎通用接口**：`q36 serve` GEN 支持 `ban_ids=a,b,c`、`allow_ids=a,b,c`（`sampling_keys` 透传），不内含任何模型协议逻辑。
- **验证**：FC unit 生成 tool_call → `get_weather({"city":"北京"})`（`arguments` 结构化解析正确）；
  `tool_result.delta/done` + `standalone_event` 进入下一 unit，`tool_events=[tool_started/tool_response]`、`standalone_events=[ev1]`；
  think 流事件、non-spoken budget 与跨 unit carry 正常；FC + TTS 语音流式输出（两 unit 产出 PCM delta）。

### 7.3 TTS 流式化
- 引擎 HID1 每条记录 `fflush`，供 Python 增量 tail。
- `strata-omni-plugin tts` 新增流式命令：`TSB <duplex|simplex> <seed>`、`TSU <chunk.hid> <eot> <pcm_prefix>`、`TSA`；
  talker KV 跨 chunk 续用；Token2Wav 通过 `feed_unit` 增量产 PCM，并逐块写 `<prefix>.<k>.f32` 并输出 `PIECE` 行。
- 新增 `plugins/minicpmo/tts_stream.py`：增量读取 HID、过滤普通文本/turn_eos、按 chunk 驱动 worker（simplex 用于 OpenAI/omni_http/turn-based，
  duplex 用于全双工/FC 按 turn 内 chunk 续用），逐 PCM 块回调协议层推送 audio delta；取消/断连时 `TSA` 立即丢弃。
- **验证**：omni_http SSE 逐 token 文本 + 音频 event（3 块）并落盘 `wav_0.wav`/`generation_done.flag`，闭环转写「你好，今天过得怎么样？」；
  OpenAI 流式音频 pcm16 转写同样正确；全双工/FC 音频按窗口推送（28-token T2W 窗口，turn_eos 时 finalize）。

### 7.4 普通 OpenAI / 标准协议
- `/v1/chat/completions` 支持音频输出：`modalities:["text","audio"]` 或 `audio:{format:"wav"|"pcm16"}`；
  非流式返回 `message.audio={id,data,format,sample_rate,transcript}`（wav 或 pcm16 base64）；
  流式逐 token `delta.content` + 逐块 `delta.audio.data`（pcm16 24k）；文本 SSE 仍逐 token 低延迟。
- `/v1/realtime` 增加标准 OpenAI Realtime 事件兼容：`session.created/updated`、
  `input_audio_buffer.append/commit/clear`、`conversation.item.create`、`response.create` →
  `response.created/output_item.added/content_part.added/audio_transcript.delta/audio.delta/*.done/response.done`；
  pcm16 输入自动封装 WAV；`/backend` 自定义 `session.init` 协议保留，且 `/v1/realtime` 仍兼容 `session.init`。
- 普通思考/工具调用模板路径未改；`verify_contract.py` 20/20。

### 7.5 视频 / 多模态 / 资源
- OpenAI/Anthropic/WS content part 支持 `video`/`video_url`/`input_video`：ffmpeg（`/shared/opt/ffmpeg/7/bin/ffmpeg`）抽帧（默认 1fps、≤8 帧）转为多图组进入 MME1。
- 多图 + 音频组合验证（两张图 + 音频：转写与图像描述均正确）。
- `max_slice_nums`：vision worker `SETMAX` 生效并在后续默认请求恢复 `max_slices`（缓存键区分切片数）。
- 模态 worker 支持 `idle_unload_s` 定时卸载与下次按需启动（线程守护）。
- TTS `hidden_out` 与 batch 共存策略（当时版）：模型插件曾声明 `requires_single_request=True`，服务启动自动剥离 `--batch/--slots`；见第 11 节已升级为 batch 内隐藏态流式导出（`requires_single_request=False`）。

### 7.6 发布与验证汇总
- 新不可变 release：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230b`
  - `strata` sha256 `b3e48ab4cf82e8c054cb07be10c81982d74f6e934d43a10f4d0bcddbb906d8ce`
  - `strata-q36` sha256 `723263102b1d9f99d2d894dd686c24b93e0b9abdfe5ebb3f45087ab139ed9ef2`
  - `strata-omni-plugin` sha256 `096ef5cf0b2ed7e55f44904171412292694aa9b5ecb90c5ed0959f0dd4cc1dcd`
  - `strata-vision` 沿用 `acae4a1d...`；内置 tokenizer pack、`profiles/minicpmo-o55.json`、`BUILD.json`/`RELEASE.json`
  - 生产门禁：停 watchdog → 切 `releases/current` → 启 `strata-a` → `/health` = `strata-qwen4+strata-q36+strata-omni-plugin-0.1.61-sha.b3e48ab4` → `verify_contract.py` **20/20 PASS** → 启 watchdog。
  - 回滚：`ln -sfn /home/cloud/maas/llm/releases/qwen4-minicpmo-20261230 /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`（或再回滚 `qwen4-opt-main-20261217`）。
- 代码提交（2026-12-30 更新为 `Sakjijdidji55 <3238499590@qq.com>`）：
- 外层 worktree `feat/minicpmo55-prod`：`c6d57423`（薄主干+插件）→ `e6648db4`（README）；已推送 `origin/feat/minicpmo55-prod`（MaaS-Infra）。
- 内层 worktree `feat/minicpmo55-adapt`：`73c427e8f`（C++ 主干/插件/流式 TTS）→ `c721902b8`（README）；远端未配置可写 remote（upstream DISABLED），待配置 `Sakjijdidji55/Strata` fork 后推送。
- 测试汇总：
  | 测试 | 结果 |
  | --- | --- |
  | MaaS 全栈 harness（release 产物） | **22/22 PASS**（`docs/reports/evidence-20261230/maas-plugins-final/maas_harness_report.json`） |
  | 插件 CPU 单测（含 FC FSM/工具解析/空闲卸载） | 8/8 OK |
  | strata_serve 单测 | 13/13 OK |
  | serve test_server（137 tests） | 136 pass；1 既有 web 静态资源名失败（与本次无关） |
  | C++ multimodal_prompt_test / plugin_kernel_registry_test / qwen4_plugin_test | ALL PASS |
  | 生产契约 verify_contract | 20/20 PASS |

### 7.7 已知限制
- 全双工非 FC 采样为 temperature 0.7（模型 listen/speak 决策存在随机性）；FC 为约束贪心。
- Token2Wav 以 28 个 audio token 窗口流式出 PCM（与参考实现一致），短 unit 的音频会延迟到后续 unit 累积或 turn_eos 冲刷。
- FC 每步一次 GEN（`max_new=1`）实现逐 token 约束，计算量约为常规解码 2×；后续可在引擎加入逐 step mask 脚本优化。
- OpenAI 音频输出暂不支持与 tools / structured response_format 组合；视频默认 1fps、最多 8 帧。


## 8. 2026-12-30 后续：分支推送与 CPU 强化测试 / 缺陷修复

- **分支推送**（身份 `Sakjijdidji55 <3238499590@qq.com>`，SSH 认证 Sakjijdidji55）：
  - 外层 `feat/minicpmo55-prod` 已推送到 `origin`（`SysuMirror/MaaS-Infra`），提交 `c6d57423` → `e6648db4`。
  - 内层 `feat/minicpmo55-adapt` 已本地重写同一身份（`73c427e8f` → `c721902b8`）；该仓库仅有 `upstream`（push DISABLED），在添加 `Sakjijdidji55/Strata` 远端的推送步骤被自动模式权限拦截，待用户批准/配置远端后推送。
  - 主树 MaaS Python 插件改动（`maas/llm/plugins/`、`runtime/serve/server.py`、`frontend.py`、`engine_ipc.py`）仍留在主树工作区，未并入上述分支（主树 `master` 与 `origin/main` 历史分叉且含大量无关未提交改动）。
- **新增 CPU 强化测试**（不占 GPU、不影响生产推理）：
  - `plugins/tests/test_minicpmo_stress.py`：真实 tokenizer 协议 token 解析、FC FSM 120 轮回放（4 unit/回、随机合法路径 + 掩码不变量）、tool XML/JSON Schema 边界与 2000 条随机 fuzz、视频 part 归一化与抽帧展开、StreamingTTS 状态机（空数据/分块/增量 HID）。
  - `plugins/tests/minicpmo_protocol_stress.py`：MockEngine+minicpmo 插件协议压测（OpenAI 流式/非流式、Anthropic、OpenAI Realtime 文本、自定义 WS turn_based、错误帧与半开连接、omni_http 错误、流中断取消），30s 并发 soak：700 次操作 0 失败，进程 fd 数保持 17。
  - C++ `qwen35_sampling_test` 新增 `ban_ids/allow_ids` 约束用例：282 checks passed。
- **本轮修复**：
  - `fc_protocol`：可空 union schema（`["string","null"]`）参数转换（此前 `null` 被当字符串）。
  - `StreamingTTS`：无任何条件 token 时 `finish()` 改为 `abort`，避免对空条件合成随机音频；异常路径统一 abort。
  - `omni_http`：SSE 已开始后异常改为 SSE error 事件（不再试图写 JSON 500）。
  - OpenAI 音频流：TTS 启动移到 SSE 头之前；流异常时终止 TTS 并发送流内错误；非流式/流式临时 hid/wav 清理。
  - `workers.maybe_idle_unload`：持全部模态锁再卸载，消除与在途请求的竞态；编码结果缓存加 LRU 上限（默认 256）并删除淘汰文件；`close()` 清理临时目录。
  - 请求级临时文件清理：duplex 每 unit 的合并 MME1/hid/wav、FC 每步 hid 与每 unit MME1、omni_http/openai 的 hid/wav、向量化临时文件，避免长期运行 `/tmp` 增长。
  - 非插件模型收到视频输入时明确 400 拒绝，避免输出内部 sentinel 文本。
  - `test_minicpmo_plugins.py` FakeWorkers 补齐 `max_slices` 签名（既有测试修复）。
- **生产状态**：本轮所有强化测试均在 CPU/mock 完成，未停止或重启生产 `strata-a`，未发起 GPU 负载；生产仍为 release `qwen4-minicpmo-20261230b`（`/health` sha.b3e48ab4），`strata-a`/`health-watchdog`/`rag-proxy` RUNNING。


## 9. 2026-12-30 晚：Q8_0 多卡部署与长压测

### 9.1 Q8_0 多卡（GPU0+GPU1 主干 / GPU2 模态 worker）
- 修正测试配置：此前 Q4_K_M 单卡引擎 + 模态 worker GPU1 不能代表部署形态；改用 **Q8_0（37.8GB）**。
- 当前 q36 原先只有单设备路径，Q8_0 无法装入 24GB 单卡。已为 q36 实现 `--peer-device N` **peer 专家层**：
  - GPU0：稠密权重 4.32GiB + 117/256 专家/层槽位（14.57GiB）+ engine buffers → 约 23.4GiB；
  - GPU1：peer 专家层 139/256 专家/层（5560 专家，17.31GiB）→ 约 18.5GiB；
  - host：全部专家 pinned host arena 31.88GiB（重平衡/CPU pool 备用，实际压测中 CPU pool 条目 0，100% batch entries 在 GPU 计算，peer 1200 万+ entries 路由执行）；
  - GPU2：vision/audio/TTS worker 权重（约 5.7GiB）→ 三张卡均加载权重。
- 新增 `--hybrid-rows 512`：`T<=512` 的 prompt/unit rows 走 GPU0+peer rows path（约 600–800 tok/s），避免小 unit 掉到 streamed prompt path（约 335 tok/s）。
- 已验证：`strata-q36` 退出统计显示 `hybrid experts: ... 100% batch entries on GPU, 0 CPU pool`，`CUDA1 peer experts: 12,036,634 entries`。

### 9.2 长上下文滑窗与长时全双工/FC 压测
- **上下文滑窗**（`plugins/minicpmo/duplex.py` / `fc.py`）：保留 system（含参考音频/tools），按完整 unit 丢弃最旧历史；触发时保留量上限 512 tokens（触发阈值 `ctx-8-reserve`），引擎因 prefix 不再匹配自动安全 reset 重读保留窗口。
- **压力结果（Q8 3卡，release c 产物）**：
  | 测试 | 结果 |
  | --- | --- |
  | MaaS 全栈 harness（Q8 / release c） | **22/22 PASS**（`docs/reports/evidence-20261230/maas-plugins-q8-final/`） |
  | 长 prompt：OpenAI 5419 tokens / Anthropic 5000+ / omni_http 5000+ | 全部 200；超上下文（12000 tokens）均 400 不崩溃 |
  | 全双工长流（140 units + TTS + video/8） | 72.1s，1 次 trim，0 错，max 13.98s（trim 时）/其余 <0.7s |
  | 全双工长流（220 units + TTS + video/4） | 90.4s，1 次 trim，0 错，max 0.92s |
  | 全双工长流（260 units + TTS + 每 unit 视频） | 120.7s，**3 次 trim**，0 错，max 0.79s；RSS 309.97→310.17MB 持平，fd 28→29，GPU 显存稳定 |
  | FC 长流（100 units） | 37.5s，0 错，max 0.85s |
  | FC 长流（180 units） | 75.8s，**1 次 trim**（保留 4 units/427 tokens），0 错，max 0.86s，RSS 稳定 |
  | 原生 TTS worker 长流（180 chunks, duplex） | 22.5s，17.66MB PCM，184 pieces，talker KV reset 1 次；abort/restart 正常 |
  | 协议并发压测（Q8，20s，2 workers） | 104 次操作 0 失败 0 超时；OpenAI/Anthropic/Realtime/WS/omni 错误路径全过 |
  | FC omni 模式（单帧图+音频） | GPU 实测通过，tool_call 正确 |

### 9.3 本轮修复
- FC JSON Schema 补全 `$ref`/`anyOf`/`oneOf`/`enum`/`const`；多步 FC unit 用 RLock 与普通请求串行，避免中途 KV 被抢。
- TTS worker 长回合 talker KV 满时自动 reset 并继续（不再失败）。
- StreamingTTS 空数据 abort、SSE 异常路径、OpenAI 音频流清理、worker idle-unload 锁竞态、临时文件清理/缓存上限。
- 环境 helper：带 `--peer-device` 时不再自动追加 `--layer-split`（避免无意义参数）。
- 新增 CPU 压测/长压测脚本：`plugins/tests/test_minicpmo_stress.py`（13/13）、`minicpmo_protocol_stress.py`、`minicpmo_long_soak.py`、`minicpmo_tts_soak.py`。

### 9.4 发布与生产恢复
- 新 release：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230c`
  - `strata` `b3e48ab4...`（与 b 相同）
  - `strata-q36` `4ad67fe4097c9f900da9a4a487a792fe31568c40a62a6da58f58b6c7a60e9ae0`（peer 专家层 + hybrid-rows）
  - `strata-omni-plugin` `f667b640deb0658a07ef27e30e962778be0c591d4d25288e46a21a4706c03113`（talker KV reset）
  - `strata-vision` `acae4a1d...`；tokenizer；`profiles/minicpmo-o55.json`（Q8 + peer-device 1 + hybrid-rows 512 + gpu [0,1] + worker_gpu 2）
- 提交：主树 `feat/minicpmo55-plugins` `e21b72e5`；外层 `feat/minicpmo55-prod` `e0d89af4`；内层 `feat/minicpmo55-adapt` `914958bec`。
- 生产已切 `current -> qwen4-minicpmo-20261230c`，`strata-a` 恢复，`verify_contract.py` **20/20 PASS**，`health-watchdog` 已恢复；测试进程全部清理。


## 10. 2026-12-30 晚：Q8 多卡吞吐与混合协议并发实测

测量环境：release `qwen4-minicpmo-20261230c`，Q8_0，GPU0+GPU1 主干（peer 专家层）+ GPU2 模态 worker；`max_context=8192`；服务 measure 结果见 `docs/reports/evidence-20261230/maas-plugins-q8-final/bench-mixed.json`。

### 10.1 单请求/单会话基线
| 场景 | TTFT | 总耗时 | 解码速度 |
| --- | --- | --- | --- |
| OpenAI `/v1/chat/completions` stream，62 tokens | 0.060s（中位） | 0.63–0.69s | **104.1–107.2 tok/s**（engine 106.5） |
| Anthropic `/v1/messages` non-stream，62 tokens | – | 0.63s | **98.4 tok/s**（engine 109.0） |
| OpenAI Realtime `/v1/realtime` text，61 tokens | 0.074s | 0.635s | engine 108.9 tok/s |
| omni_http SSE，61 tokens | 0.075s | 0.636s | engine 108.7 tok/s |
| 全双工 `/backend` 单会话 20 units（无 TTS） | p50 **0.238s** / p95 0.331s | 4.77s | 16 listen / 8 text events；KV reuse **11023/12061 (91.4%)** |

### 10.2 混合协议并发（全双工 + 普通 API 同时跑）
场景 B：1 条全双工 WS 流（40 units） + 2 路 OpenAI 流式（各 4 个 30-token 请求） + Anthropic（3 个 30-token） + OpenAI Realtime text（3 个）同时发起：
- **0 服务器错误、0 协议错误**，总耗时 14.77s；
- OpenAI 流式 decode **106.6–115.5 tok/s**（与单请求基本一致）；但 TTFT 排队升高到 **0.107–1.37s**；
- Anthropic 30 tokens 用时 1.0–1.56s（端到端 19–30 tok/s）；Realtime TTFT 1.0–1.3s；
- 全双工 p50 0.256s、p95 **1.568s**、max 1.62s（solo p95 0.331s）；
- engine 汇总：54 requests / 510 generated / 119.0 tok/s；KV reuse **41202/44120 = 93.4%**，全量重置 4 次（协议切换时）。

场景 C：全双工带 TTS（20 units + audio delta） + 4 个 OpenAI 30-token 流：
- 0 errors，总耗时 6.15s；全双工 p50 0.22s / p95 0.712s，音频 3 events / 257KB；OpenAI decode 106.6–112.9 tok/s，TTFT 0.066–0.39s。

场景 D：2 路并发 OpenAI 流式（各 3 个 30-token）：
- 0 errors，总耗时 1.95s；单请求 decode ~106 tok/s，TTFT ~0.37s（单引擎 FIFO 串行排队）。

### 10.3 结论与已知限制
- 混合协议并发**不会出现协议错乱或 5xx**；Q8 2-card 解码速度在并发下保持 ~105–115 tok/s。
- 单引擎单 KV 会话 + FIFO 的代价：跨协议切换/并发时 TTFT 排队约 0.1–1.4s、少量 full reset（全双工重读前缀；滑窗 trim 后重读 <1s）；全双工在重后台流下 p95 延迟由 0.33s 升到 ~1.57s。
- 若需更低混合延迟，需要多会话 KV slots / 真批处理；第 11 节已实现 `--sessions` 多会话缓存与 `--batch 4` 批槽（含 hidden_out）。
- 同时修复测试客户端 WSClient 握手时未保留与 101 响应同包到达的 WebSocket 首帧（并发高负载下偶发 Realtime 测试漏 `session.created`；服务端无此问题）。


## 11. 2026-12-30 夜：KV 复用、批处理并发与全协议强化（release d）

### 11.1 引擎与调度改造（把原引擎能力补进 MiniCPM 引擎）
- **多会话 KV 缓存（`--sessions N`）**：单请求模式下保留 N 份会话状态（GDN 递归状态 + K/V + 位置 + 图片映射），
  `pick_session`/`match_len` 选择最长前缀复用；`--batch 4` 时每个批槽本身就是一份会话缓存，BGEN 准入时可从
  其它空闲会话 `copy_session` 复制最长匹配前缀（跨协议切换复用对话前缀）。
- **真批处理 + hidden_out 共存**：`q36 serve` 在 `--batch 4` 下支持 `BGEN/BGENI` 槽位写 HID1（每槽独立
  `HiddenStreamWriter`）：准入时写 prompt 尾 token 的 hidden，批窗口 `window_plain` 中把每行 `hmain` 写回该槽的
  HID1（逐条 flush），槽结束/取消时关闭文件；`--batch-mtp` 与 hidden_out 组合显式拒绝。
- **服务层**：`StrataEngine.generate_batched(..., hidden_out=...)` 将 `hidden_out` 透传到 GEN/GENI/BGEN/BGENI 控制头，
  隐藏态请求关闭 solo 抢占/让出（`BYIELD`）；`StrataEngine.generate` 不再拒绝 batch 模式下的 hidden_out；
  MiniCPM 模型插件 `requires_single_request=False`；profile 增加 `--batch 4`（单请求模式仍可用 `--sessions 4`）。
- **可观测性**：批槽完成/一步结束时输出与单请求相同格式的 `strata serve: session N: prompt ... reused ... generated ...`
  统计行，benchmark 与线上日志可完整统计批请求的 KV 复用率、fresh read、吞吐。
- **能力面补全**：OpenAI 工具调用实测可用（非流式 tools 26 tokens 返回 `tool_calls`，`finish_reason=tool_calls`）；
  原有 FC 约束解码、Realtime、OpenAI 音频输出、视频抽帧、TTS 流式均保留。

### 11.2 并发吞吐与 KV 复用实测（Q8，3 卡，batch 4）
| 场景 | 结果 |
| --- | --- |
| 1 路 OpenAI 流（64 tokens） | decode **106.3–107.5 tok/s**，wall 0.64–0.71s，TTFT 0.05–0.11s |
| 2 路并发 OpenAI（各 64 tokens） | 每路 decode 79.6–84.9 tok/s，wall 0.875s，聚合 **146.2–146.5 tok/s**（≈1.46×），TTFT 0.055–0.130s |
| 4 路并发 OpenAI（各 64 tokens） | 每路 decode 58.7–67.6 tok/s，wall 1.18s，聚合 **214.6–216.9 tok/s**（≈2.16×），TTFT 0.055–0.250s |
| 混合协议（全双工 40 units + OpenAI×2 + Anthropic + Realtime） | 0 errors，13.25s（release c 串行 14.77s）；全双工 p50 0.266s / p95 **1.013s**（原 1.568s）；全双工+API 并发下 OpenAI 每路 26–56 tok/s（4 路共享 GPU），engine 统计 55 请求/514 generated，KV reuse **40940/44146=92.7%**，full reset 5 |
| 混合协议 + 全双工 TTS（20 units + 4 OpenAI） | 0 errors，6.85s；全双工 p50 0.237s / p95 1.349s，音频 3 events/257KB；OpenAI 54–110 tok/s |
| 2 路并发 OpenAI（各 30 tokens） | 0 errors，wall 1.40s（原串行 1.95s），每路 74–86 tok/s |
| **多协议同时并发**（2 条全双工 25 units（其一 TTS）+ FC 20 units + OpenAI 6 + Anthropic 4 + Realtime 4） | **0 errors，24.57s**；全双工 p50 1.05s；FC tool_call 正确、TTS 音频 257KB；OpenAI 23–48 tok/s；Realtime TTFT 0.17–1.98s（共享 2 卡 GPU 竞争代价） |
| Q8 全栈 harness（release 候选 q36 batch） | **22/22 PASS**（`maas_harness_q8_batch_report.json`） |
| 协议并发压测（20s，6 workers） | **154 ok / 0 fail / 0 timeout**，7/7 协议错误路径检查 PASS |
| 长稳（batch 4，TTS+video/20） | 全双工 100 units：0 errors，预热后 p50 0.41s / max 0.48s（首 unit 1.33s 为 worker 懒加载）；FC 40 units TTS：0 errors，p50 0.30s / max 0.33s；长 prompt OpenAI 5419 tokens 200 / 12000 tokens 400，Anthropic 200，omni 200/400 |
| 插件 CPU 单测 + strata_serve 单测 + C++ sampling | 21/21 OK；13/13 OK；282 checks PASS |
| GPU 显存 | GPU0 ~23.4GiB / GPU1 ~19.6GiB / GPU2 ~9.8GiB，三卡均实际加载权重 |

### 11.3 发布 d 与生产恢复
- 新不可变 release：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230d`
  - `strata` `b3e48ab4...`（Qwen4 主干，与 c 相同）
  - `strata-q36` **`aa657fad70b9a43ecba9e8285a9112d59342e929dd1c5afee4465f70058767d9`**（peer 专家层 + `--sessions` + `--batch` hidden_out + 批槽统计）
  - `strata-omni-plugin` `f667b640...`、`strata-vision` `acae4a1d...`、tokenizer 同 c
  - `profiles/minicpmo-o55.json`：Q8_0 + `--peer-device 1 --hybrid-rows 512 --batch 4`，gpu [0,1]，worker_gpu 2
- 回滚：`ln -sfn /home/cloud/maas/llm/releases/qwen4-minicpmo-20261230c /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`
- 生产恢复：测试 server/workers 已全部停止；`current -> d`；`strata-a` 启动（按 `active-a.env` 仍跑 Qwen4 3-GPU profile），`health` 正常；
  `/usr/bin/python3 /home/cloud/tools/verify_contract.py` **20/20 PASS**；`health-watchdog` 已启动运行。MiniCPM profile 已在 release d 中更新为 batch 4，可直接用配置起 18093/8093 测试或切换。

### 11.4 已知限制（更新）
- 批槽共享同一张 GPU：并发时单流速度下降（4 路约 60–68 tok/s，聚合 216 tok/s）；对延迟敏感的实时对话宜限 1–2 路或单流。
- 多模态协议请求（duplex/FC/TTS）仍通过 `Service.fifo` 串行保护 KV 单元；普通 OpenAI/Anthropic/Realtime 可与之并行批处理。
- `--batch-mtp` 与 hidden_out 暂不共存（显式报错）；MiniCPM-o 当前未启用 MTP 头。
- 多路全双工 + FC 同时高负载时延迟上升明显（如 FC max 2.6s、Realtime TTFT ~2s），但无协议错乱或 5xx。
- OpenAI 音频输出仍不支持与 tools / structured response_format 组合；视频默认 1fps、最多 8 帧。


## 12. 2026-12-30 夜：Q8 速度根因定位与修复（release e）

### 12.1 问题与基线
用户反馈 Q8 速度慢于 llama.cpp/llama-omni 与现产 Qwen4，并发也偏弱。同机实测基线：
- 本引擎 Q4_K_M 单卡全 VRAM（无 peer）：**243.6 tok/s**（`--bench-tg 64`），与 llama-omni Q4_K_M 既往 248 tok/s 一致。
- llama-omni-server Q8_0 2-GPU layer split（`-ngl 99 -sm layer`，同权重）：LLM 仅文本 `n_past` 26→111 = 85 tokens / 0.588s ≈ **144.5 tok/s**。
- 本引擎 Q8_0 2-GPU peer（release d）：**111.7 tok/s**（`--bench-tg 64`），服务端单流 ~104–107 tok/s；4 路聚合 **216 tok/s**。
- 模型几何（GGUF）：40 层 + 0 MTP，256 专家/层，top_k=8；活跃权重/token ≈ 稠密 2.65GiB（含 output head 0.54GiB）+ 8/256 专家 1.07GiB ≈ **3.72GiB**。Q8 文件 36.9GB vs Q4 21.2GB（约 1.74×）。

### 12.2 定位到的根因（profile 证据）
`STRATA_Q36_PROFILE=1` 插桩显示 Q8 peer 路径每 token 在 `moe_hybrid_cpu`/`peer_share` 中重复：
1. **无 P2P 的 xq 拷贝串行化**：4090D 无 NVLink 且 GeForce 驱动 `cudaDeviceCanAccessPeer=0`；旧代码 `cudaMemcpyPeerAsync` 失败后回退到每层 `D2H → cudaStreamSynchronize(st) → H2D`，而 `ev_xq` 在 GPU0 专家 kernel/shared expert **之后**才记录，导致每层 GPU1 专家 kernel 必须等 GPU0 专家 kernel 全部完成才启动，且 host 每层全流同步。
2. **每层 host 等待/同步**：修复前 48 tokens（1920 层）profile 中 route_wait 119ms、peer_build 119ms、peer_wait 79ms、merge 13ms、gpu_func 24ms；总解码 0.408s，约 80%+ 时间消耗在 peer 编排/等待。修复前 GPU0 与 GPU1 专家计算**完全串行**。
3. **单流带宽上限**：Q8 活跃 3.72GiB/token；4090D 有效带宽实测约 440–530GB/s（Q4 243 tok/s、Q8 141 tok/s 反推一致），因此单流理论屋顶 ~140–150 tok/s（llama-omni Q8 实测 144.5 佐证）。Qwen4 单流更快来自更小的 active weights + MTP/DFlash2 投机多 token/步（MiniCPM-o GGUF 无 MTP 层）。
4. **并发**：batch 4/8 批槽受每层 peer 串行影响，4 路聚合仅 216 tok/s；且 GPU0 专家槽位占用 VRAM，batch 8 KV 放不下。

### 12.3 修复内容
- **Peer xq 异步暂存**：在 `moe_hybrid_gpu` 中、GPU0 专家 kernel 之前把 xq 通过独立 `P.cpy` 流 + 事件 `ev_xq`/`ev_xq_staged` 暂存到 pinned host（显式检测无 P2P 时走 staging），`peer_share` 只等待很小的 D2H 拷贝而不是 GPU0 专家 kernel；GPU0 与 GPU1 专家 kernel 真正并行。去除重复 `ev_xq` 记录、无 CPU/peer 时跳过 `h_h` D2H（`peer_all_covered`）。
- **释放 GPU0 VRAM 支持 batch 8**：`--expert-slots 80`（GPU0 80/256 专家，12.45→9.96GiB）+ `--peer-slots 156`（GPU1 156/256，19.42GiB）+ 剩余 **20/256 专家放 CPU 池**（33 线程、2 NUMA slice，权重来自 31.88GiB pinned host RAM）。8 个会话 KV 2.97GiB 后 GPU0 用 ~21.3GiB、GPU1 ~20.7GiB、GPU2 模态 worker ~9.8GiB，三卡均有余量。
- **CPU/RAM 参与推理**：31.88GiB 全专家 pinned host arena 常驻；CPU ExpertPool 并行计算冷尾专家（长测退出统计：4,878,945 / 4,963,667 GPU entries=98.3%，84,722 CPU entries=1.7%，CPU 仅 6.23s/长测）；`rebalance` 自动把热点专家换入 GPU 槽位，CPU 保留冷尾，几乎不拖慢延迟。
- **profile/诊断**：保留 `STRATA_Q36_PROFILE=1`（分层耗时/CPU/peer 统计）、`STRATA_Q36_NO_GRAPH=1` 诊断开关（默认关闭）。

### 12.4 修复后实测（release e，Q8，GPU0 80 + GPU1 156 + CPU 20 专家/层，batch 8）
| 场景 | 修复前（d，batch4） | 修复后（e，batch8） |
| --- | --- | --- |
| 单流 OpenAI 64 tok | 104–107 tok/s（engine） | **133–140 tok/s**（engine 136.8；standalone `bench-tg` 138–146） |
| 1 路 OpenAI 62 tok | TTFT 0.060 / 0.63–0.69s | TTFT **0.053s** / **0.48–0.57s**，decode **133.1 tok/s** |
| Anthropic 62 tok | 98.4 tok/s | **119.7 tok/s** |
| 2 路并发 OpenAI 64 tok | 聚合 146 tok/s（各 80–85） | 聚合 **179–184 tok/s**（各 98–106） |
| 4 路并发 OpenAI 64 tok | 聚合 215–217 tok/s（各 59–68） | 聚合 **270–272 tok/s**（各 75–87） |
| **8 路并发 OpenAI 64 tok** | 无（4 槽上限） | 聚合 **343–345 tok/s**（各 48–59；此前 B 轮最高 375） |
| 混合协议（全双工40 + OpenAI×2 + Anthropic + Realtime） | 13.25s，duplex p95 1.013s | **12.60s**，duplex p50 0.264s / p95 **0.830s**，0 errors，KV reuse 41348/44552=92.8% |
| 混合 + TTS（20 units + 4 OpenAI） | 6.85s | **6.20s**，duplex p50 0.223s / p95 0.653s，音频 6 events/572KB，0 errors |
| 2 路 OpenAI（各 3×30 tok） | 1.40s | **1.14s**（各 91–106 tok/s） |
| 多协议同时并发（2 全双工 + FC20 + OpenAI6 + Anthropic4 + Realtime4） | 24.57s | **21.09s**，0 errors；duplex p50 0.77s，FC p50 1.00s |
| Q8 全栈 harness | 22/22 | **22/22 PASS** |
| 协议并发压测（20s/6 workers） | 154 ok | **205 ok / 0 fail / 0 timeout** |
| 长稳（duplex100 TTS+video、FC40 TTS、长 prompt 5419） | 0 err | **0 err**；OpenAI 5419 tok 200 / 12000 tok 400，Anthropic 200，omni 200/400；context_trims 0；talker_resets 0 |
| 对比 llama-omni Q8（同机 2 GPU） | 111.7 vs 144.5（-23%） | **138–146 vs 144.5（-1~4%）**；Q4 对比 243.6 vs llama ~248 |
| CPU/RAM 使用 | CPU pool 0 entries | CPU 池 20 专家/层（冷尾 1.7% entries），31.88GiB pinned RAM；GPU0/1/2 均加载权重 |

### 12.5 发布 e 与生产恢复
- 新不可变 release：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230e`
  - `strata` `b3e48ab4...`（Qwen4 主干）
  - `strata-q36` **`7669a2e1b10f6541d967bf17395d01c18f3d20f372d6b606dfb3cb55a9c39f0f`**
  - `strata-omni-plugin` `f667b640...`、`strata-vision` `acae4a1d...`、tokenizer 同前
  - `profiles/minicpmo-o55.json`：Q8_0 + `--peer-device 1 --hybrid-rows 512 --batch 8 --expert-slots 80 --peer-slots 156 --max-context 8192`
- 回滚到 d：`ln -sfn /home/cloud/maas/llm/releases/qwen4-minicpmo-20261230d /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`
- 生产恢复：测试 server/workers 全停；`current -> e`；`strata-a`（active-a.env 的 Qwen4 3-GPU profile）健康；`verify_contract.py` **20/20 PASS**；`health-watchdog` 运行。
- 证据：`docs/reports/evidence-20261230/maas-plugins-q8-final/` 新增 `bench-batch-concurrency-final.json`、`bench-mixed-final.json`、`bench-multi-proto-final.json`、`maas_harness_q8_final_report.json`、`protocol_stress_final.log`、`long_soak_final.log`、`config-q8-final.json`、`profile-release-e.json`。

### 12.6 结论与边界
- Q8 单流已基本触达单卡显存带宽屋顶（与 llama-omni Q8 持平）；要显著超过 ~145 tok/s 需降量化（Q4_K_M 实测 243 tok/s，可另建 profile）或引入可用草稿模型的投机解码（MiniCPM-o 5.5 GGUF 无 MTP 头）。
- 并发从 4 槽 216 tok/s 提升到 8 槽 343–375 tok/s 聚合（单流 48–59 tok/s/路）；适合多路批量/后台，超低延迟实时对话建议控制并发 ≤2。
- CPU/RAM 作为冷专家第三层（20/256 专家/层）与 pinned 全专家池；占比再提高会让 CPU 成为 T=1/并发瓶颈（实测 peer-slots 100/80 时单流降到 ~120/113 tok/s），当前 80+156+20 为延迟/内存/吞吐平衡点。
