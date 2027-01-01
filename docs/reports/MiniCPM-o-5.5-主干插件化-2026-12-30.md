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


## 13. 2026-12-31 凌晨：P0 语音优先调度 + 三卡权重分摊 + P1 Prefill 专家预取（release f）

### 13.1 P0：OmniAgent-Flow 式语音优先/时间片调度
- 新增 `runtime/serve/priority_lock.py`：`PriorityRLock` 保持 `RLock` 的 `with/acquire/release` 兼容 API，按优先级排序（`voice/full_duplex=0`、`normal=1`、`think/tool/fc_non_spoken=2`），同优先级 FIFO；提供 `yield_turn(priority, timeout)` 让低优先级时间片主动等待高优先级 waiter，并暴露统计（voice_waits / voice_wait_max_ms / low_yields / preemptions）到 `/v1/status.concurrency.scheduler`。
- `Service.generate_raw(..., priority=)`：全双工/duplex/FC spoken 走 `voice` 优先级；FC non-spoken（think/tool）走 `low`。`--batch` 模式下 FC `step()` 不再持整 unit 的引擎 FIFO（原会把语音 unit 堵到整个 think/tool 完成），每个 `_step_token` 独立按优先级获取；FC non-spoken 默认按 `non_spoken_slice_tokens=8` / `non_spoken_slice_ms=40` 切片，在片间 `yield_turn` 让出引擎给等待的语音 unit，同一 unit 随后继续完成（可跨时间片）。
- 验证（`minicpmo_priority_bench.py`，最终 Q8 3-GPU 服务）：
  - 长 FC think unit（`non_spoken_budgets_while_listening=300`）：**5.18s、289 个 think delta、305 events，完整 committed**；
  - 同时另一 WS 会话全双工 3 个 voice unit：**0.292s / 0.208s / 0.204s**，均正常返回文本；0 errors；
  - `scheduler`: `voice_waits=3`、`voice_wait_max_ms=12.7ms`、`low_waits=3`、`low_yields=112`、`preemptions=3`。
  - 旧行为下 FC 整 unit 持锁会让语音 unit 等到 5.2s 的 FC 完成；现在语音延迟保持在 ~0.2–0.3s。
- 单元测试：`plugins/tests/test_minicpmo_priority.py` 6 项（优先级排序、重入、非阻塞 busy、yield_turn、取消）全过。

### 13.2 三卡权重分摊（Q8 专家层分布到 GPU0/GPU1/GPU2）
- q36 `--peer-device` 扩展为多 peer tier：
  - `--peer-device 1,2`（或 `--peer-devices`）与 `--peer-slots 130,95` 按顺序分配专家；本配置：
    - **GPU0**：稠密 Q8（~4.32GiB）+ **31/256 专家/层** + 8 会话 KV（2.97GiB）+ 引擎缓冲 → ~15.1GiB
    - **GPU1**：**130/256 专家/层**（peer[0]，16.19GiB）→ ~17.4GiB
    - **GPU2**：**95/256 专家/层**（peer[1]，11.83GiB）+ vision/audio/TTS worker（GPU2 共 ~17–22GiB，仍有余量）
    - 三卡合计 31+130+95 = **256/256 专家层全覆盖**；全量 31.88GiB 仍在 pinned host RAM 备用。
  - 每个 peer 独立 arena/scratch/table/stream/event；`peer_owner` 按层记录了专家归属；`moe_hybrid_gpu/cpu` 统一分类 0=GPU0、1=CPU、2+pidx=peer；`k_merge_cpu` 合并所有非 GPU0 行。
  - 新增 **peer host dispatch runner threads**（配置 env `STRATA_Q36_PEER_THREADS=1`）：每个 peer 一个常驻宿主线程，启动时 `cudaSetDevice(peer)` 一次，按层构建表 + H2D + 启动 kernel，避免主线程每层多次 `cudaSetDevice`；主线程继续 GPU0 + CPU 池工作并行。长时间测试退出统计 GPU0 881,940 entries、GPU1 4,140,833、GPU2 3,244,287、CPU 助算 125,972，三卡均实际参与计算。
  - **CPU/RAM 助算**：`--cpu-assist-pct 2 --cpu-assist-min-rows 8`：T>=8（prefill/8 路 batch）时把 2% 的 peer-owned entries 交给 CPU 池（读 31.88GiB pinned host 副本），T=1 解码不走 CPU 助算，保证单流不退化；长测 CPU 池 125,972 entries / 4.9s，真正用上 CPU+内存。CPU 占满率可调。

### 13.3 P1：Prefill 专家输入预取/重叠与共享暂存
- **共享 xq staging**：所有 peer 共用一次 GPU0→host pinned 的 xq D2H 拷贝（`xq_cpy` 流 + `ev_xq_ready/ev_xq_staged`），避免每个 peer 各拷贝一遍；在 GPU0 专家 kernel 之前启动，`peer_build_table` 在 host 构建完表后才等待事件（重叠拷贝与建表）。
- **h_h 异步 D2H**：`h_h`（CPU 池输入）走独立 `h_cpy` 流，`ev_route` 只等极小的 `h_ids`；host 先构建 peer 表/启动 peer kernel，只有存在 CPU entries 时才等 `ev_h_staged`，把 512-row prefill 中 4MB×40 层的 h_h 拷贝隐藏到 GPU 工作后面。
- **peer 表构建与启动拆分**：`peer_build_table`（主机）与 `peer_kernel_launch`（设备切换内 H2D+launch）分离，两 peer 共用一个 staged xq 事件；peer 表构建不阻塞另一个 peer。
- 实测 `pp512`（Q8，3 卡，含 CPU assist 2%）：**985.5 / 986.3 tok/s**（release e 2 卡 883.5 / 886.9）→ **+11.1%**；`STRATA_Q36_PROFILE` 显示 peer_build_ms 从 267ms 降到 3.4ms（7800 layers 规模对比）。

### 13.4 性能与回归汇总（release f，Q8，3 卡，batch 8）
| 场景 | release e（2 卡，batch8） | release f（3 卡 + P0/P1/runner） |
| --- | --- | --- |
| 单流 OpenAI 64 tok | 133–140 tok/s | **133.8 / 132.7 tok/s**（server decode） |
| 2 路并发聚合 | 179–184 tok/s | **172–190 tok/s** |
| 4 路并发聚合 | 270–272 tok/s | **304–309 tok/s**（+12–14%） |
| 8 路并发聚合 | 343–375 tok/s | **395–409 tok/s**（+8–10%） |
| pp512 prefill | 887 tok/s | **986 tok/s**（+11%） |
| Q8 专家分布 | GPU0 80 + GPU1 156 | **GPU0 31 + GPU1 130 + GPU2 95 = 256**；GPU0 15.1 / GPU1 17.4 / GPU2 17.0 GiB |
| P0 长 FC think + 语音并发 | FC 整 unit 持锁，语音等待 ~5s | FC 5.18s 完成 305 events；语音 0.292/0.208/0.204s；voice_wait_max 12.7ms |
| 全栈 harness | 22/22 | **22/22 PASS** |
| 协议并发压测 10s/6 workers | 205 ok（20s） | **106 ok / 0 fail / 0 timeout**（10s） |
| 长 prompt | 5419 tok 200 / 12000 tok 400 | **5419 200 / 12000 400；Anthropic 200；omni 200/400** |
| P0/P1 单测 | – | priority 6/6；插件 27/27；sampling 282 checks |
| GPU 使用 | GPU2 仅 worker | **三卡均实际加载专家并参与计算**（长测 GPU1 4.14M / GPU2 3.24M / GPU0 0.88M entries，CPU 0.13M entries） |

### 13.5 发布 f 与生产恢复
- 新不可变 release：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230f`
  - `strata` `b3e48ab4...`（Qwen4 主干）；`strata-q36` **`db009112ff34b07ce7d72009274e7bc759152d13f1c20a66994bb2b124ac32a1`**；`strata-omni-plugin` `f667b640...`；`strata-vision` `acae4a1d...`
  - `profiles/minicpmo-o55.json`：Q8_0 + `--max-context 8192 --chunk 512 --vision --peer-devices 1,2 --peer-slots 130,95 --hybrid-rows 512 --batch 8 --expert-slots 31 --cpu-assist-pct 2 --cpu-assist-min-rows 8`，`env: {"STRATA_Q36_PEER_THREADS":"1"}`
- 回滚 e：`ln -sfn /home/cloud/maas/llm/releases/qwen4-minicpmo-20261230e /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`
- 生产恢复：测试 server/workers 全停；`current -> f`；`strata-a`（Qwen4 3-GPU profile）健康；`verify_contract.py` **20/20 PASS**；`health-watchdog` 运行。
- 证据：`docs/reports/evidence-20261230/maas-plugins-q8-final/` 新增 `priority-bench-3gpu.json`、`bench-batch-concurrency-3gpu-final.json`、`maas_harness_q8_final3_report.json`、`protocol_stress_final3.log`、`long_prompts_final3.log`、`config-q8-final3.json`、`profile-release-f.json`、`p0-p1-3gpu-summary.md`。

### 13.6 边界说明
- 单流 Q8 仍受 GPU0 dense 权重带宽约束（dense 2.65GiB/token）；三卡分摊后 GPU1/GPU2 已承担 225/256 专家，dense 仍在 GPU0，单流约 133–140 tok/s；3 卡收益主要体现在并发（8 路 409 tok/s）与 prefill（986 tok/s）。要进一步提高单流只能降低 dense 精度（混合量化实验 Q4 dense + Q8 experts 实测 ~167 tok/s，但 FC harness 一项行为变化，未作为默认发布）或引入草稿模型投机解码（模型无 MTP）。
- P0 目前是跨会话/时间片语音优先；同一 FC 会话内部仍按 O5 unit 顺序（spoken 先于 non-spoken），同一会话的下一 unit 需等待当前 unit committed。


## 14. 2026-12-31 上午：流式 PCM 音频输入 + 服务端 VAD / 连续语音（runtime）

### 14.1 新模块 `plugins/protocols/audio_stream.py`
- 纯标准库实现（无 webrtcvad 依赖）：
  - `StreamingVad`：20ms 帧、RMS 计算、绝对阈值（`threshold_dbfs` 默认 -45）+ 自适应噪声底（EMA）、`min_speech_ms`（默认 120ms）连续语音才起说、`pre_roll_ms`（默认 200ms）保留起始音频、`silence_ms`（默认 500ms）静音端点、`min_utterance_ms`（默认 200ms）丢弃短脉冲、`max_utterance_ms`（默认 10s）强制切片；事件 `speech_started / utterance / speech_stopped / silence_dropped`。
  - `StreamingAudioInput`：VAD 模式或固定切片模式（`vad:false, chunk_ms`），`commit()` 手动冲刷；任意采样率（编码 worker 的 miniaudio 会重采样到 16k）。
  - `pcm16_to_wav / wav_to_pcm16` WAV 封装/解析。

### 14.2 原生 `/backend` 流式 PCM
- 新消息：
  - `input.audio.start`：`sample_rate`（默认 16000）、`vad`（dict 参数或 false）、`chunk_ms`（固定模式）→ `input.audio.started`；
  - `input.audio.append`：base64 PCM16 单声道片段（乱序/任意长度，内部按帧拼接；也接受 WAV 片段，自动取头部采样率）；
  - `input.audio.commit`：手动冲刷当前缓冲为一个 unit（push-to-talk）；
  - `input.audio.stop`：冲刷/停止 → `input.audio.stopped`。
- VAD 端点后自动生成 unit：先发 `input.audio.speech_started`（检测到说话）与 `input.audio.speech_stopped`（端点，含 duration_ms/reason），再把该段 PCM 包成 WAV 作为 `audio_base64` 送入现有 `ConversationSession` 全双工/FC 管线。
- **异步读/工作线程分离**：`input.audio.start` 启动 session worker 线程（`minicpmo-ws-worker`），WS 读线程持续接收 PCM 帧并做 VAD，worker 串行执行 unit 推理并发送响应；推理期间不阻塞后续音频接收；`WSConn` 增加发送锁保证多线程事件不交错；session.close 停 worker。
- 支持 `turn_based` / `full_duplex` / `fc_duplex`（与普通 `input.append`、FC tool_result 事件可混用；unit 顺序由 worker 队列保持）。
- 实测（Q8 3-GPU，`out.wav` 24kHz 前 2s 语音 + 0.9s 静音按 20ms 帧连续发送）：
  - native VAD：`input.audio.started/speech_started/speech_stopped` + `response.unit.started/delta/committed`，耗时 **0.324s**，模型文本回复「在的在的，」；0 errors；
  - 固定切片（`vad:false, chunk_ms:300`，0.45s 语音 + commit）：`input.audio.started` → 2 个 unit 均 committed；
  - OpenAI `/v1/realtime` 服务端 VAD（`turn_detection: server_vad`）：`speech_started → speech_stopped → committed → conversation.item.created → response.created ... response.done`，0.659s 完成，0 errors。

### 14.3 OpenAI `/v1/realtime` 服务端 VAD
- `session.update.turn_detection` 支持 `{"type":"server_vad"|"semantic_vad", "threshold":0.5, "silence_duration_ms":500, "prefix_padding_ms":200, "sample_rate":24000}`（OpenAI `threshold` 0..1 映射到 dBFS；默认参数）：
  - `input_audio_buffer.append` 的 base64 PCM16（默认 24kHz，也接受 WAV 片段）喂入 `StreamingAudioInput`；
  - 自动发 `input_audio_buffer.speech_started / speech_stopped / committed`、`conversation.item.created`，并调用 `respond(pcm, sample_rate)` 走既有 OpenAI Realtime 响应事件；
  - `input_audio_buffer.clear` 重置 VAD；`turn_detection:null` 保持原手动 commit/response.create 流程不变（harness 原 Realtime 22/22 回归通过）。
- 重构 `_loop_custom` 的 unit 分发为 `_dispatch_custom_input`，新增 `_emit_openai` VAD 事件处理；`WSConn.send` 加锁。

### 14.4 验证
- 新增 CPU 单测 `plugins/tests/test_minicpmo_stream_audio.py`：**7/7 PASS**（VAD 端点、预卷、短脉冲丢弃、max_utterance 切片、噪声底、固定 chunk、手动 commit、WAV 往返）。
- 新增集成测试 `plugins/tests/minicpmo_stream_audio_test.py`：**3/3 PASS**（原生 VAD / 原生固定切片 / OpenAI server_vad），结果 `docs/reports/evidence-20261230/maas-plugins-q8-final/stream-audio-report.json`。
- 原全栈 harness 在流式改动后重跑：**22/22 PASS**（`maas_harness_q8_streaming_report.json`）。
- 本次为 runtime/Python 改动，引擎 release f 二进制不变；生产已恢复 `strata-a` Qwen4 + watchdog 并复验 20/20。


## 15. 2026-12-31 下午：剩余特性全量补齐（release g；引擎 paged KV/SharedKV/FP16/offload/checkpoint + batch16 + runtime 补齐）

### 15.1 同 FC 会话跨 unit 抢占/续跑
- `protocols/realtime.py`：`/backend` 会话初始化后即启动异步 worker；FC unit 运行期间（`st["busy"]>0` 或队列非空）同 WS 新到的 `input.append`/流式 audio unit 路由到**同会话抢占子会话**（非 FC 全双工 `ConversationSession`，共享 session_id/system prompt；`input_id` 前缀 `preempt_`），原 FC unit 继续运行并最终发出 `response.think.* / tool_call.* / response.unit.committed`；子会话可立即输出文本/可选 TTS 并 `response.unit.committed`；之后 FC 会话继续下一 unit 或 tool_result 正常续跑。FC 事件补齐 `input_id`，便于客户端区分事件归属。
- 实测（`plugins/tests/minicpmo_fc_preempt_test.py`，最终配置）：
  - f0（长 FC unit）`0.115s` 开始输出、`f0_committed=3.843s`，305 events（含 think/tool）；
  - 期间同 WS 注入 voice unit v1：`0.250s` 首事件、`preempt_v1 committed=0.415s`，早于 f0 committed；
  - f0 完成后发 f1（后续 FC unit）：正常 think/spoken + committed=7.833s；0 errors，ok=true。
- 旧路径下同会话第二 unit 需等当前 FC unit 完整 committed；现在语音/新 unit 在 0.4s 内返回，FC 继续。

### 15.2 普通 OpenAI/Anthropic 请求纳入全局语音优先调度
- `server.py`：`Service.normal_gate = Semaphore(batch-1)`（仅 batch 引擎），普通 OpenAI/Anthropic（含 OpenAI audio 生成段）占用最多 batch-1 个槽，保留 1 个槽给语音/插件流量；`Service.run` 与 `generate_raw` 向引擎传递 priority（普通=1、voice=0、low=2）。
- `engine_ipc.py` `_CtlPriorityLock`：等待队列 `[seq, prompt_tokens, arrived, priority]`，排序键 `(priority, score, seq)`；`StrataEngine.supports_priority=True`；`generate/generate_batched` 接收 priority。
- 实测（`minicpmo_global_priority_test.py`，7 路普通长流：6 OpenAI + 1 Anthropic，各 600 tokens，8.9s 跑完，0 errors）：
  - 期间全双工 voice 3 units：`0.286s / 0.196s / 0.224s`（与空载 0.2–0.3s 持平）；ok=true。
- 单测/回归：`test_minicpmo_priority.py` 6/6；`minicpmo_priority_bench.py` 长 FC 3.79s/289 think deltas，voice 0.294/0.214/0.248s，`voice_wait_max_ms=16.9ms`、`low_yields=98`。

### 15.3 >8 槽与 continuous batching（batch 16）
- 根因修复：`q36_engine.cu` 的行暂存 `hrow` 各字段原来硬编码 8 行偏移（T>8 时 token/cell/slot/delta 相互覆盖 → illegal memory access）；改为 `kVerify` 动态分段（8 段 × kVerify）；同时 batch rows 在 `T>8` 时不再走单会话 prompt GEMM 分支（该分支不支持多会话 RowSel），改走 paged split-K attention（每 256-cell page 一个 block）。`kVerify = strata::kernels::kWindowMaxT`，16 宽构建需 `-DSTRATA_WINDOW_MAX_T=16` 与 kernels 一致。CMake `engine-build` 以 `-DSTRATA_WINDOW_MAX_T=16` 重配重编。
- continuous batching 由现有 `generate_batched`（solo→batch 晋升、空闲槽 BGEN、槽内 BT 流式、空闲槽随时接纳新请求）保证；batch16 下实测（`minicpmo_batch16_test.py`，最终配置）：
  - 16 路并发 OpenAI 64 tok：`1.0s`，16/16 成功，聚合 `212–215 tok/s`；
  - continuous：8 路长请求（300 tok）运行中 0.3s 后插入 8 路短请求（16 tok）：短请求 `1.10s` 全部完成（103 tok），长请求 `5.29s` 完成 2366 tok，聚合 **447 tok/s**；
  - 24 路并发（>16 槽排队）：`1.01s`，24/24 成功，0 errors；
  - 正确性对拍：batch16 与 solo greedy 输出完全一致（Paris）；16 路首都问答全部正确。
- 启动显存（batch16，8192 ctx）：FP32 paged KV 512 页×10MiB（5.0GiB）+ GDN 状态 ~0.94GiB（3.44GiB 初始估算/会话总 5.94GiB）；FP16 页 5MiB，总 3.44GiB，初始化后 GPU0 余量 11.44→**13.44 GiB**。

### 15.4 paged KV / SharedKV / KV 量化 / host offload / 会话 checkpoint
- **paged KV**：q36 新增 256-cell 页（每页含全部 10 个 attention 层的 K/V；`--kv-fp16` 时 5MiB/页，FP32 10MiB/页）；每会话 `kv_page[]` 页表 + 设备端 `d_page_tabs[n_sess][page_blocks]`；`k_attn_prep / k_attn_part / k_kv_f16` 模板化按页寻址；页按需分配/释放，`--kv-pages` 可限页数。
- **SharedKV**：`copy_session(src,dst)` 对完整 256-cell 前缀块**引用共享（refs++，零拷贝）**，仅对末尾 partial 块做私有拷贝（COW）；目标会话后续追加写入新页不污染源会话。实测（强制跨槽复制）`session 0 <- 2 SharedKV: pos=785 shared=3 copied=1`；续写请求只读 20 token、`cache_n=785`、回答 OK；0 errors。
- **KV 量化 `--kv-fp16`**：KV cache 存 FP16（加载/写/读转换在 kernel 内模板完成），页大小/显存减半；精度验证（14 条 greedy 文本用例 + 长对话）对 FP32：**13/14 输出逐字一致**（1 条同义词 animals→creatures），速度基本持平（205.0 vs 205.8 tok/s 平均单请求口径）。最终 profile 启用 `--kv-fp16`。
- **host offload `--offload-idle`**：请求结束（BDONE / solo DONE）后把空闲会话的私有页 D2H 到 pinned host 内存并 `cudaFree` 设备页（共享页保留），下次使用时 `ensure_session_pages` 自动 H2D 恢复；实测长 prompt（1227 token）完成后 GPU0 显存回落（多次累计 16074→15906 MiB；单次约 72MiB），续写请求仍命中 `cache_n=1229`、0.059s 返回 APPLE；0 errors。默认 profile 未开启，可按需加 `--offload-idle`。
- **会话 checkpoint**：引擎 serve 新增 `SNAP <slot> <path>` / `REST <slot> <path>`；Python `StrataEngine.session_checkpoint_save/load` + HTTP `POST /v1/sessions/save|load`（同源/API key 保护）。文件含头校验（KV 类型/ctx/层数/页大小）、live tokens、img keys、GDN conv+S、hlast、全部 KV 页；支持跨引擎重启恢复。
  - 实测：1227-token 对话 checkpoint 88MB（FP16 KV 25MB + GDN 状态 ~60MB）；save 0.065s / load 0.058s；**重启引擎进程后 load**，续写 `cache_n=1229`、只读 23 token、0.057s 返回 APPLE；不存在路径返回 400。测试脚本 `plugins/tests/minicpmo_checkpoint_test.py` 通过。

### 15.5 OpenAI 音频+tools/structured、TTS API、FC max_new=1、视频自动抽帧
- **TTS API**（`server.py _openai_audio`）：
  - `audio.format`: `wav` / `pcm16` / **`mp3`**（ffmpeg libmp3lame 64k；实测 96KB、magic ID3）；`audio.speed` 0.5–2.0（atempo；1.5× 时长/字节数下降）；`audio.voice` 字符串或整数 → 确定性 TTS seed（alice 两次输出字节完全相同，bob 不同）；返回 `audio.speed/voice` 元信息。
  - 实测：wav 576KB RIFF、mp3 96KB ID3、speed1.5 384KB RIFF、alice 562604B×2 一致、bob 462764B。
- **音频+tools / structured**（非流式）：`_openai_audio` 支持 tools（OutputParser 解析 function call，返回 `finish_reason=tool_calls`、不合成音频）与 `response_format` schema（`validated_json` 校验后合成音频）。实测：
  - audio+tools → `tool_calls=[get_weather({"city":"Beijing"})]`、finish=tool_calls；
  - audio+structured+mp3+speed1.2 → `{"city":"Paris","country":"France"}` + ID3 mp3 135020B。
  - 修复：音频路径改用 `Detokenizer` 解码（原 `decode_text` 过滤 USER_DEFINED `<tool_call>` 导致无法解析）；修复 Event 变量遮蔽；`stream=true` 与 audio+tools/structured 或 mp3/speed 组合返回明确 400。
- **FC 每步 max_new=1 优化**：`engine_ipc` 单请求 `alone and left>=1` 走 solo GEN（不再强制 BGEN 槽），`_make_yield_state` 对 `max_new<=1` 关闭 BYIELD；FC 单步约束解码减少槽准入开销；priority bench / preempt 测试 FC 3.79–5.18s 正常。
- **duplex/FC 视频自动抽帧**：`workers.MiniCPMWorkers.video_frames` + `video_sources()` 规范化顶层 `video/video_url/input_video`（字符串/列表/嵌套 `{"video_url":{"url":...}}`）与 `messages[].content` 视频 part；ffmpeg 默认 fps=1 最多 8 帧、长边≤896。实测 duplex `messages/video` 返回「A red square frame and a blue circle.」，`video_url` 正常；FC 顶层 `video:[data:...]` 不再报 media input 错误。

### 15.6 混合量化模型（Q4_K_M dense + Q8_0 experts）精度验证与默认决策
- 用 `--tokens/--force/--dump-full-logits` 在 140-prompt + 120-target tokens 的 held-out 中英混合文本上计算 NLL（相同 paged KV/peer 配置）：
  - Q8_0 基线：NLL **1.7228**，PPL **5.600**，bits/token **2.486**，top-1 **60.0%**（72/120）；
  - 混合 Q4-dense+Q8-exp：NLL **1.7660**，PPL **5.847**（+4.4%），bits/token **2.548**，top-1 **59.2%**（71/120）；
  - 同机 standalone 本次测量 prefill/decode 451.5/117.9 vs Q8 690.5/128.9 tok/s（不同加载/缓存状态有波动；此前 harness 曾测 ~167 tok/s 单流），且既有全栈 harness 该模型 21/22（`ws_fc_tts` 行为变化）。
- **决策：混合量化不设为默认**，继续以 Q8_0 为默认发布；混合 GGUF 保留为实验模型/profile 备选，待更完整的行为回归（尤其 FC/TTS）与更大样本 PPL 通过后再评估。KV FP16 则已验证 13/14 greedy 逐字一致且省 2GiB，默认启用。

### 15.7 最终配置回归汇总（Q8，3 卡，batch16 + FP16 paged KV）
| 测试 | 结果 |
| --- | --- |
| 全栈 harness (`minicpmo_maas_harness.py`) | **22/22 PASS** |
| 流式音频/VAD (`minicpmo_stream_audio_test.py`) | **3/3 PASS**（native VAD 0.323s / fixed / OpenAI VAD 0.673s） |
| 单测 plugins / priority / stream_audio / stress | **8/8, 6/6, 7/7, 13/13 PASS** |
| 协议并发压测（45s / 6 workers） | **473 ok / 0 fail / 0 timeout**，7 protocol checks pass |
| 长稳（duplex100 + FC40 TTS/video + long prompts 5419） | **0 errors**；duplex p50 0.37s max 0.42s；FC 40 units 40 audio events；long 5419 tok 200 / over 400；context_trims 0 |
| FC 同会话抢占 (`minicpmo_fc_preempt_test.py`) | **ok=true**（v1 0.415s < f0 3.843s，f1 续跑 committed） |
| 全局语音优先（7 普通长流并发） | voice 0.286/0.196/0.224s；7 长流全部 200/0 errors |
| batch16 / continuous / 24 并发 | 16/16 ok；short 1.10s / long 5.29s 447 tok/s；24/24 ok |
| SharedKV / checkpoint / offload | shared=3 copied=1；跨重启 load cache_n=1229 + APPLE；显存回落 ~72MiB；0 errors |
| TTS mp3/speed/voice + audio tools/structured + video auto | 全部 200 且字段/格式正确（见 §15.5） |
| 混合量化精度（120 tok NLL） | PPL 5.847 vs 5.600（+4.4%）→ 不默认 |

### 15.8 发布 g、回滚与生产状态
- 新不可变 release：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230g`
  - `strata` `b3e48ab4...`（Qwen4 主干不变）；`strata-q36` **`c0d11283cf5128de9efd6ba78051421d741eaf5c503073a87ef25d0cbb621110`**（16-wide build）；`strata-omni-plugin` `f667b640...`；`strata-vision` `acae4a1d...`；tokenizer 同前；`BUILD.json` version `0.1.61-minicpmo-20261230g`；
  - `profiles/minicpmo-o55.json` sha `27658c4a...`：Q8_0 + `--max-context 8192 --chunk 512 --vision --peer-devices 1,2 --peer-slots 130,95 --hybrid-rows 512 --batch 16 --expert-slots 31 --cpu-assist-pct 2 --cpu-assist-min-rows 8 --kv-fp16`，`gpu:[0,1,2]`，`STRATA_Q36_PEER_THREADS=1`。
- 回滚 f：`ln -sfn /home/cloud/maas/llm/releases/qwen4-minicpmo-20261230f /home/cloud/maas/llm/releases/current && supervisorctl -c /home/cloud/deploy/supervisord.conf restart strata-a`
- 代码提交：main `537ff807`（feat/minicpmo55-plugins，runtime+plugins+skills+tests）；outer `9a3e7201`（feat/minicpmo55-prod，q36_engine.cu）；inner `819675a27`（feat/minicpmo55-adapt，同步 q36_engine.cu）。
- **生产状态（需用户确认后恢复）**：测试 server/workers 已停止；生产 `strata-a` / `health-watchdog` 自 05:49 UTC 起仍 STOPPED；`releases/current` 仍指向 **f**（未切 g）。原因：此前 batch16 非法访存把宿主机共享 MPS server（host PID 158911）打到 FAULT（`cudaSetDevice` 返回 807 MPS server is not ready；`/var/log/nvidia-mps/server.log` 有 failed accept status 807 / unable to shutdown due 5 active clients）；直接 CUDA（`CUDA_MPS_PIPE_DIRECTORY=/tmp/no-mps CUDA_MPS_LOG_DIRECTORY=/tmp/no-mps-log`）实测正常。恢复生产二选一：① 管理员重启宿主机 MPS server 后按原 active-a.env 启动；② 用户批准修改 `~/deploy/engines/active-a.env` 加直接 CUDA env（并选择 current=f 或 g）后启动 `strata-a` + `health-watchdog` 并跑 `verify_contract.py` 20/20。由于权限门禁拦截了生产 release 切换/active-a.env 修改，本会话未越权执行。

### 15.9 未完成/边界（明确列出）
- **dense 多卡切分 / 真跨卡 pipeline 未实现**：当前三卡分摊的是 routed experts（每层 peer tier + 多卡并发 expert 计算）；GPU0 dense（注意力/GDN/共享专家投影 ~2.65GiB/token）仍在 GPU0，单流仍受其带宽限制。真正把 dense 层/权重切到 GPU1/GPU2 或做跨卡层间 pipeline 需要重写 `forward/layer` 的多设备缓冲区与同步（q36 无 P2P，需 pinned host 中继），并重新放置每层 attention KV 页与 GDN 状态；本次未完成，不应声称已支持。
- KV 量化实现的是 **FP16 KV**（`--kv-fp16`），未做 int8/Q8 KV；paged KV 目前仅覆盖 attention KV，GDN 循环状态仍每会话常驻显存（checkpoint/offload 随会话状态单独搬运）。
- `--offload-idle` 只 offload 空闲会话的私有页（共享页保留），且默认 profile 未开启。
- 生产 `strata-a` 恢复被共享 MPS fault 与权限门禁阻塞（见 §15.8），需用户确认恢复方式；当前 `releases/current` 仍指向 release f，release g 已创建待切换。


## 16. 2026-12-31 下午续：INT8 KV + GDN 状态 host offload + 3-GPU LM-head 切分（release h）

### 16.1 INT8 KV（`--kv-q8` / `--kv-int8`）
- paged KV 新增第三种存储模式：K/V 存 int8，按 **(head, cell)** 存 float scale（每个 (kvh, cell) 的 K/V 各 1 个 scale，对称量化 max/127）；kernel 模板 `KV_F32/KV_F16/KV_I8`：`k_attn_prep` 用 block_max 求每 token 每头 max 并量化写入，`k_attn_part` / `k_kv_f16` 读取时反量化；`--kv-q8` 与 `--kv-fp16` 互斥，要求 `head_dim == 256`（启动校验）。
- 页大小：每 attention 层 K/V int8 2×256×2×256B=256KiB + scales 2×2×256×4=4KiB -> 全部 10 层 **2.54 MiB/页**（FP16 5 MiB / FP32 10 MiB）；batch16 512 页池仅 1.27 GiB（FP16 2.5 GiB / FP32 5.0 GiB）；初始化后 GPU0 余量 15.07–15.24 GiB（含 head split）。
- 精度验证（同 held-out 140 prompt + 120 target NLL）：**INT8 PPL 5.620 / bits 2.491 / top-1 60.0%** vs FP32 5.600 / 2.486 / 60.0%（PPL +0.36%）；14 条 greedy 诊断用例 13/14 与 FP32 逐字一致（1 条同义改写）；14 条评测 hash 与 FP16 INT8 配置一致（`b5d250e5...`）。最终 profile 启用 `--kv-q8`。

### 16.2 GDN conv/S 状态 host offload（`--offload-idle`）
- 之前 `--offload-idle` 只 offload attention KV 私有页；现在同一路径把会话的 **GDN conv/S 循环状态**（30 层，约 60MB/会话）也 D2H 到 pinned host 内存并 `cudaFree` 设备副本，同时在 `d_conv_tab/d_S_tab` 中写入空指针；`ensure_session_pages/ensure_session_state` 在任何 forward/复制/checkpoint 前自动 H2D 恢复并刷新设备表；`reset/copy_session/save/load` 都会先确保状态驻留。
- 实测（INT8 + `--offload-idle`）：长 prompt 请求完成后 GPU0 显存下降 **80 MiB**（attention pages ~13MiB + GDN state ~60MiB + 对齐），随后续写请求自动恢复并 `cache_n=1229`、0.071s 返回 APPLE；0 errors。注意：`--offload-idle` 默认 profile 未开（batch16 突发并发下每会话收尾拷贝略降吞吐：16CONC 1.25s vs 0.98s、short 1.49s vs 1.19s），可按需开启。

### 16.3 dense 多卡切分：LM head 按词表行 3 卡并行（`--head-split`）
- 最大单张 dense 矩阵 `output.weight`（Q8_0，248168×2048，515MiB）不再整张放 GPU0：按词表行切为 3 片（GPU0/1/2 各 **82723 / 82723 / 82722** 行），每片单独上传并生成 packed Q8 副本；`head_rows_split` 在 GPU0 量化激活、复制 q8 输入到 GPU1/2，3 卡并行 `native_mmvq`，每卡本地 `k_head_max` 求 (max, idx)，只回传 2×rows 标量到主机合并全局 pick（greedy 不搬完整 logits）；采样需要完整 logits 时 `host_logits/host_logits_row` 按片聚合成完整词表向量。head split 模式下关闭 graph capture（推理路径本已因 hybrid experts 关图）。
- 验证：14/14 评测文本与非切分 **逐字完全一致**（greedy 输出 bitwise 等价，sha 相同）；受控单流 128-token（3 次）：`--head-split` **147.0 / 147.5 / 150.2 tok/s** vs 无 head split INT8 **135.6 / 140.4 / 143.0 tok/s**（约 **+7–9%**）；GPU0 显存约 **-816 MiB**（15050→14234 MiB）；batch16 无 offload 最终配置：16 路并发 0.98s 聚合 212 tok/s，continuous short 1.19s / long 5.94s 402 tok/s，24 并发 1.19s 全成。
- **边界（明确）**：这是对最大 dense 矩阵（LM head，约 25% dense 活跃字节）的 tensor-row 多卡切分；每层 attention/GDN/shared-expert 的 dense 权重仍在 GPU0，**未实现**层间 dense 切分或真正跨卡 layer pipeline；要做需要重写 `forward/layer` 的多设备缓冲区/每层状态与 MoE 跨卡编排。

### 16.4 最终配置回归（Q8，3 卡，batch16 + `--kv-q8` + `--head-split`，无 offload-idle）
| 测试 | 结果 |
| --- | --- |
| 全栈 harness | **22/22 PASS** |
| 质量评测 14 用例 | 14/14 文本正常，输出 hash 与 INT8 基线一致 |
| batch16 / continuous / 24 并发 | 16/16 0.98s 212 tok/s；short 1.19s，long 5.94s 402 tok/s；24/24 1.19s |
| priority bench | FC 4.08s，voice 0.290/0.233/0.207s，FC committed，0 err |
| 协议压测 (45s/6 workers) | **462 ok / 0 fail / 0 timeout**，7 protocol checks pass |
| 长稳 (duplex100+FC40 TTS/video+long prompts) | **0 errors**；duplex p50 0.42s max 0.52s；FC 40 units 0 err；long 5419/200、over 400；context_trims 0 |
| stream audio / FC preempt / global priority | 3/3 PASS / ok=true / ok=true |
| 会话 checkpoint（INT8 v2） | save(slot=-1)/load(slot=0) 本进程 + **跨引擎重启** 均 `cache_n=1229`、0.057s 返回 APPLE |
| GDN offload | 显存 -80MiB，续写恢复 cache_n=1229/0.071s APPLE |
| NLL（120 tok） | INT8 PPL 5.620 vs FP32 5.600（+0.36%）；top1 60% 持平 |

### 16.5 release h 与提交
- 新不可变 release：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230h`
  - `strata` `b3e48ab4...`（Qwen4 不变）；`strata-q36` **`ed17805ed88a444eb8d493a0671598e7e31ab00ebcddab32af10e361f34c2acf`**（16-wide，含 INT8 KV/GDN offload/head split/checkpoint v2）；`strata-omni-plugin` `f667b640...`；`strata-vision` `acae4a1d...`；tokenizer 同前；
  - `profiles/minicpmo-o55.json` sha `6b4d6961...`：Q8_0 + `--max-context 8192 --chunk 512 --vision --peer-devices 1,2 --peer-slots 130,95 --hybrid-rows 512 --batch 16 --expert-slots 31 --cpu-assist-pct 2 --cpu-assist-min-rows 8 --kv-q8 --head-split`，`gpu:[0,1,2]`，`STRATA_Q36_PEER_THREADS=1`。
- 回滚：release g（`qwen4-minicpmo-20261230g`）/ 生产原 f。
- 提交：outer `99ab5561`（feat/minicpmo55-prod）、inner `5684e91f7`（feat/minicpmo55-adapt）、main（feat/minicpmo55-plugins）见下一条 commit。
- 生产状态不变：`current` 仍指向 f，`strata-a`/`health-watchdog` 仍 STOPPED（共享 MPS fault + 权限门禁，需用户确认恢复方式）。


## 17. 2026-12-31 下午续：协议/功能细节补齐 + 全双工真实场景与实时打断（runtime）

### 17.1 OpenAI 音频全组合（流式 + MCP）
- `_openai_audio` 重写：保留 plain pcm16/wav 的 `StreamingTTS` 增量路径；新增通用流式路径支持 **audio+tools、audio+structured、mp3、speed、MCP 工具轮次**（stream=true）。
  - mp3/speed/tools/structured 流式：文本/tool_calls/reasoning 事件实时 SSE；音频在生成/校验结束后合成、转码并以正确格式（wav/pcm16/mp3 + speed）作为音频 chunk 返回；structured 失败输出 `structured_output_failed` SSE 错误。
  - audio+tools 流式：OutputParser(stream_tools=True) 输出标准 OpenAI `tool_calls` delta（id/name/arguments 分片），finish_reason=tool_calls，无音频；纯文本回复仍流式返回音频。
  - **audio+MCP**：`_openai` 不再拒绝；`run_with_mcp` 增加 audio_state，逐轮将 hidden_out 写入 HID 文件，只在最终回答轮合成 TTS；流式同样先流文本/tool/mcp 事件，末尾返回音频；own tool_calls 照常返回 finish=tool_calls。
  - 修复 audio 路径 `embeddings` 传递（图片/音频参考输入）；`Service.run` 增加 hidden_out 参数供 MCP 轮次写 HID。
- 实测（release h profile，Q8 3 卡）：
  - stream mp3+speed1.5：0.85s，文本「你好，很高兴见到你！」，音频 mp3(ID3) 16,364B；
  - stream structured(json_object)+wav：1.10s，内容 `{"city":"Paris","country":"France"}` + wav 311KB；
  - stream tools（天气）：0.47s，8 个 tool_calls delta 合并 `{"city":"Beijing"}`，finish=tool_calls，0 audio；
  - stream tools 纯文本「你好。」：0.59s，1 个 pcm16 audio chunk 115,200B，finish=stop；
  - 非流式 audio+tools/structured（此前已测）+ CPU mock 测试 MCP 非流式/流式（含 mcp 事件、最终 audio）全部 200。

### 17.2 同 FC 会话抢占子会话：FC 协议 + 历史上下文 + 工具路由
- `MiniCPMFCState` 维护每个已提交 unit 边界的 `_committed` 快照；新增 `fork_committed()`：克隆 system/tools/prior units/prefix_ids/streams/fsm/unit_index 到抢占子会话，并给 fork 分配不冲突的 `tool_call_id` 段；`owns_call()` 支持按 call_id 路由 tool_result/delta/done。
- `realtime.ensure_preempt_worker` 的抢占子会话改为 `fc_duplex=True` 并用 `fork_committed` 初始化，因此抢占 unit 走完整 FC 槽协议（spoken slot + non-spoken think/tool_call + `response.spoken.end/non_spoken.end/unit.committed`），并携带提交历史与 tools；原 FC unit 继续运行并提交，之后主会话继续。
- `ConversationSession.ensure_native` 修复首 unit 前发送 `standalone_event`/`tool_result` 报 `not a function-calling session` 的 bug。
- 实测：tools_only FC 单元 f0 与抢占 v1 均输出 FC 协议事件（think + tool_call）；f0 call_id `tc_000001`、抢占 call_id 落在独立段（如 `tc_96201000`/`tc_10254000`）；客户端用抢占 call_id 回传 `tool_result` 不报错、不关闭主会话，后续 v2 正常 committed；computer_use 场景 3 步分别拿到 `tc_000001..3` 并完成 tool_result 回传。

### 17.3 视频：可配置抽帧 + 自动抽音轨 + FC omni 多帧
- `workers.video_frames` 新增 `max_side`（默认 896，128–2048 clamp）；`video_options()` 统一解析 `video_options`/`video_fps`/`video_max_frames`/`video_max_side`/`video_extract_audio` 与 item 字段：`{fps:0.05–10, max_frames:1–64, max_side, extract_audio:true}`。
- 新增 `workers.video_audio()`：ffmpeg 抽取视频首条音轨为 16 kHz 单声道 WAV；`duplex.py`/`fc.py`/`prompt.py` 在无显式音频时自动把视频音轨送入音频编码器，可 `extract_audio:false` 关闭；显式音频优先。
- FC `input_mode:"omni"` 不再截断为 1 帧，支持多帧编码（与 duplex 一致）。
- 实测：duplex 带音频视频+`video_options`（fps2/4帧/max_side320）→ 回答画面红框；关闭音轨仍正常；FC omni 3 帧视频 committed 且输出 spoken/think/tool_call；CPU 单测验证 3 帧抽取、音轨 WAV 64KB、无音轨返回 None。

### 17.4 TTS API 真实参考音色
- `audio.voice` 支持：`voices`/`plugins.minicpmo.voices` 配置映射（名字→路径/URL/data URL 或 `{reference_audio, seed}`）、直接音频 path/http/data URL、`{name, reference_audio, seed}` 对象；缺失时保留确定性 seed 兼容。
- 参考音色通过 **llama-omni turn-based voice-clone prompt** 注入：system 消息携带 `"Clone the voice in the provided audio prompt." + <audio ref> + 风格说明`，经模型生成 hidden states 再 TTS；响应 audio 元数据增加 `voice_type: "reference" | "seed"`。
- 实测（同一文本/seed）：无参考（seed）文本「我是MiniCPM系列模型…」wav 361KB；参考 `default_ref_audio.wav` 文本「你好呀，我是面壁智能助手小钢炮…」wav 245KB；参考 `out.wav` wav 299KB；参考 `audio_test_case_0000.wav` wav 226KB；均 voice_type=reference、格式正确。说明：音色差异来自参考音频条件化，未引入外部 speaker embedding 评分。

### 17.5 全双工实时打断（barge-in）与场景测试
- 新增取消链路：`TurnResult.interrupted`；`ConversationSession.handle_input(..., cancel=)` → `duplex_step(..., cancel)` → `generate_raw(..., cancel=cancel)`；中断的 partial unit 不写入前缀，输出 `response.interrupted(reason=barge_in)` 后仍发 metrics/committed(interrupted=true)（兼容等待 committed 的客户端），TTS 回调在中止后不再发送 audio delta。
- `realtime.py` worker 每个 unit 维护 `st["cancel"]`；同 `/backend` 全双工会话在 worker busy 时：
  - VAD `speech_started` 检测到新语音 → 立即 set 取消当前回答；
  - 新 `input.append` 到达 → 取消当前回答并排队新 unit；
  - FC 会话仍走抢占子会话（fork FC）逻辑，不影响 FC 工具协议。
- 新增场景测试 `plugins/tests/minicpmo_full_duplex_scenarios_test.py`：
  1. **打电话**：`/backend` 全双工 + `use_tts/generate_audio` + streaming PCM VAD；连续 caller 语音，在 assistant 响应途中发送下一句 → `stream_1..4` committed，`stream_3` 在 0.507s 收到 `response.interrupted`，无 late audio、0 errors；
  2. **computer use**：FC + `computer_action` + 截图 + tool_result 3 步循环 → 3 步全部 committed 且分别返回 `tc_000001..3`，tool_result 路由成功；同会话长 FC unit 期间新截图触发抢占子会话（FC 协议事件 committed），0 errors；
  3. **watch 网课**：全双工 + 视频帧/视频音轨自动抽取 + TTS；`lesson0/1/2` committed，`lesson1` 在回答中被 `lesson2` 打断（0.691s `response.interrupted`），0 errors。
  - 结果：`/tmp/minicpmo_full_duplex_scenarios.json`，三个场景 ok=true。
- 回归：最终 runtime 下 full harness **22/22 PASS**、stream audio **3/3 PASS**；CPU 单测 plugins 8/8、priority 6/6、stream_audio 7/7、stress 13/13、新增 protocol_gaps 4/4 PASS。

### 17.6 仍未完成 / 边界
- **dense 层内多卡切分 / 真跨卡 layer pipeline 仍未实现**：目前多卡切分仍只有 release h 的 LM head 词表行切分 + routed experts 分摊；每层 attention/GDN/shared-expert dense 权重仍在 GPU0。
- OpenAI `/v1/realtime` `server_vad` 的响应仍为读循环内同步生成（VAD 3/3 通过，但未实现服务端 speech_started 异步取消 barge-in）；实时打断在原生 `/backend` 全双工验证。
- audio+MCP 的真实 MCP 服务端到端（非 mock）尚未在 GPU 服务上跑；CPU mock 已覆盖非流式/流式事件与音频。FC 抢占子会话的 committed unit 未回并到主 FC 历史（fork 读取主历史，主分支继续时不含抢占分支）。
- 视频自动音轨只取首个视频首条音轨；视频 options 有 clamp；TTS 参考音色未接外部 speaker 验证。
- 生产恢复：测试完成后已重启 `strata-a` + `health-watchdog`，`verify_contract.py` **20/20 PASS**（Qwen4 在线）。

## 18. dense 层内 3 卡切分（`--dense-split`）与 OpenAI Realtime 异步 barge-in（2026-12-31 19:18 北京时间）

### 18.1 dense 层内多卡切分（`--dense-split`）
- **实现（q36 引擎）**：`Mat` 增加 `MatSlice{device,row0,rows,d}`；`--dense-split` 在加载时把每层 attention/GDN/MTP dense 投影矩阵（`attn_qkv/attn_gate/ssm_out/attn_q/attn_k/attn_v/attn_output` 与 `nextn.eh_proj`）按输出行切分到 `dense_devs`（GPU0 + peer devices，最多 3 卡；`--dense-split-weights w0,w1,w2` 可调比例）。
- **分组与同步**：`dense_apply_group` 把共享输入的矩阵合并为一个阶段（GDN `qkv+gate`；attention `q+k+v`），每 peer 一次输入 staging、一次输出 D2H/ready 事件；`dense_apply` 处理单矩阵（`ssm_out`/`wo`）；激活经 pinned host 暂存、per-peer 非阻塞 stream + CUDA event 往返、2D `cudaMemcpy2DAsync` 写回 GPU0 完整输出。
- **shared expert 放置**：`ffn_gate/up/down_shexp` 整矩阵放到最后一张 peer 卡（`dense_shared_dev`），在 peer 本地完成 gate/up→SwiGLU→q8→down，异步与 GPU0 MoE experts 重叠；GPU0 只收最终 `sy`，避免每层共享专家两次跨卡同步。
- **状态/兼容**：KV/GDN 状态仍走原有 paged KV/SharedKV/offload-idle/checkpoint 路径；`--head-split`、3 卡 expert tiers、batch16、INT8 KV、`--offload-idle` 与 dense split 可组合；`dense_touch()` 跟踪 `prep/quant/add_rms_q/moe_out_small/swiglu_quantize` 输入代次，避免 peer 复用旧激活。
- **正确性**：
  - 构造 tiny synthetic qwen35moe GGUF（4 层、N=256、256 experts/top8、head_dim=256、3 GPU）：`--dense-split` 与 baseline 在 T=1/T=4/T=16/T=40、serve `GEN`（含 temperature/top_k 采样）、`--head-split` 组合、`--kv-q8/--kv-fp16/--offload-idle` 下输出 token 一致，无错误。
  - 真实 MiniCPM-o 5.5 Q8_0（3×4090D，profile h 参数 + `--dense-split`）：T=4 prompt + 8/16 token greedy 输出与 release h baseline 一致。
- **性能实测（同机 3×4090D，`cudaDeviceCanAccessPeer=0` 无 P2P，PCIe/host staging 路径）**：
  - release h baseline（profile 参数 + `STRATA_Q36_PEER_THREADS=1`，n=16）：**156.9 tok/s**；dev baseline 与 release h 基本一致（149.3 vs 150.6 tok/s）。
  - `--dense-split` 全量切分 eager：n=8 **108.8 tok/s**（未开 peer 线程；开启 peer 线程后把 ssm_out/wo 留在 GPU0 的变体 n=16 **126.8 tok/s**）；prompt `--bench-pp 512` 约 **892 tok/s**。
  - 阶段微基准：单次跨卡阶段（flag/D2H/H2D/小核/事件）约 **44 µs**；每 token 120 阶段（qkv+gate、ssm_out、shared 约 3×40）仅阶段开销约 5 ms。尽管 dense 权重读写从 GPU0 分摊到 3 卡，**每层 2–3 次 PCIe 往返的延迟超过了带宽收益**，当前硬件/无 P2P 条件下单流反而比 GPU0 驻留 dense 慢。
- **决策**：`--dense-split` 作为**可选实验能力**保留并验证完整正确性；release `qwen4-minicpmo-20261231i` 的 profile 不含该参数（生产单流最优仍为 GPU0 dense + 3 卡 expert/head split + INT8 paged KV）。有 P2P/NVLink 或需多流吞吐时可通过 flag 启用（`--dense-split --dense-split-weights ...`）。q36 sha256 `d924a4d546406c8a260bbcd21ae5f852776674b920b9919231cedbd98e7c90de`。

### 18.2 OpenAI `/v1/realtime` server_vad 异步 barge-in
- `_loop_openai` 响应对 worker 线程异步执行：`resp_state` 保存线程/cancel event/rid；VAD `speech_started` 立即 set 当前 cancel，`respond()` 取消并 join 上一响应后启动新响应；`response.done` 按 `Response.interrupted`/cancel 输出 `cancelled`，正常输出 `completed`；`nid` 加锁，worker 内部发送做断连容错。
- 共享取消链路：`ConversationSession.handle_input(..., cancel=)` 传入 `duplex_step`/`generate_raw`；取消后 partial unit 不写入历史，TTS abort 且后续 audio delta 不再发送；OpenAI realtime 与 native `/backend` 共用该语义。
- 新增 CPU mock 测试 `test_server_vad_speech_started_cancels_inflight_response`（24k PCM VAD 流式，首响应流式中途语音 barge-in → 第一响应 `response.done cancelled`、第二响应 `completed`、无错误、cancel 后无 late delta）；`test_minicpmo_protocol_gaps` 5/5、`test_minicpmo_stream_audio` 7/7、`test_minicpmo_plugins` 8/8 全过。提交 main `2a750d53`。

### 18.3 提交/备份/生产状态
- 提交：main `2a750d53`（realtime 异步取消）；outer `d24baa49` / inner `b0e2d0b59`（q36 dense split）。
- 发布：`qwen4-minicpmo-20261231i`（base h，profile 仍为 h 参数不启用 dense split；strata-q36 sha `d924a4d5...`）；已备份报告/发布元数据到 MinIO 桶 `qwen-3.8-flash`。
- 生产：本轮经用户明确同意临时停 `strata-a` + `health-watchdog` 做真实 MiniCPM 测试；测试后已恢复 `strata-a`（Qwen4，pid 3084827）与 `health-watchdog`，`/usr/bin/python3 /home/cloud/tools/verify_contract.py` **20/20 PASS**。
- 仍未完成/边界：真正跨卡 layer pipeline（按层分 stage，状态/权重按层放置）未做——其单流串行阶段不减少 dense 计算时间，主要面向多流吞吐；dense split 受本机无 P2P 的 PCIe 往返延迟限制未在生产启用；OpenAI realtime 异步取消在 CPU mock 实测，GPU 端真流式尚未单独复测（native /backend 场景已实测）；共享专家整卡放 peer（非 3 卡 row-split）是性能取舍。

## 19. Skill 完善与 Web 接入页（2026-12-31 20:29 北京时间）

- **Skill 更新**：`maas/llm/plugins/skills/minicpmo-computer-use/SKILL.md` 按 release i 重新整理：模型能力/限制、release i 与 profile 路径（已修正 release i profile 内 exe/cwd/tokenizer/worker_exe 指回 i 目录，profile sha `f992e331…`）、协议矩阵（OpenAI/Anthropic/omni_http/native `/backend`/OpenAI `/v1/realtime`/checkpoint）、FC 抢占子会话已更新为 FC fork（tools/历史/独立 call_id 段 + `owns_call`）、video_options/音轨/FC omni 多帧、TTS 参考音色、OpenAI 音频流式组合/MCP、原生与 realtime barge-in、dense split 实验边界与性能/验证命令。
- **Web 接入页**：主站（ai.ssemarket.cn，`maas/llm/runtime/serve/webapp`）新增「接入」标签页（`#skill`，`src/views/SkillView.vue`）：
  - Vite 构建时把 `SKILL.md` 内嵌进前端包（`vite.config.js` 读取 skill 文件并通过 define 注入），页面渲染完整 Skill 文档；
  - 页面顶部展示动态接入地址（OpenAI/Anthropic/TTS `/v1`、WebSocket `/backend` `/v1/realtime`）与部署说明（当前 8093 生产为 Qwen4，MiniCPM 需 release i 的 minicpmo-o55 profile 单独/切换部署）；
  - 按钮：复制 Skill Markdown、下载 `minicpmo-computer-use.SKILL.md`、安装到「我的工作空间」Skill（复用 `/workspace/skill`，未登录/无 token 时跳登录）；
  - `store.js` 注册 `skill` tab（中文「接入」/英文 Access），更新 `smoke.mjs`/`verify-live.mjs` 标签页断言；构建产物已发布到 `serve/web`（前端静态文件热加载，无需重启引擎）。
- **部署/验证**：`vite build` 成功、构建 JS 全量 `node --check` 通过、新旧静态资源差异仅为哈希 chunk 更新（tokens/components/app.css/logo/sprite 不变）、`infra-guide.js` 保留引用；本地 8093 与公网 `https://ai.ssemarket.cn/` 均返回新 `index.html` 与新 `app-CGuhbBxu.js`；`verify_contract.py` **20/20 PASS**。Puppeteer smoke 因容器缺 `libglib-2.0.so.0` 无法在当前环境启动浏览器（构建/语法/HTTP 已验证）。

## 20. 修正：Skill 改为纯 Markdown 链接（2026-12-31 20:39 北京时间）

- 按用户要求，Skill 是给 agent 读的，不需要 Web UI 页面和站点弹窗：已**撤回主站「接入」tab / SkillView 页面**（`webapp` 与 `serve/web` 恢复原前端产物，不再有额外页面、按钮或 infra 引导弹窗影响）；`SKILL.md` 内容保留 release i 版本。
- 提供纯 Markdown 公开链接（无需登录，动态读取 `maas/llm/plugins/skills/minicpmo-computer-use/SKILL.md`）：
  - `https://ai.ssemarket.cn/skills/minicpmo-computer-use.md`
  - 兼容 `/skill/minicpmo-computer-use.md` 与无 `.md` 别名；`Content-Type: text/markdown; charset=utf-8`、`Content-Disposition: inline`、`Access-Control-Allow-Origin: *`。
  - 实现：`platform/gateway/runtime/rag_proxy.py` 的 `_serve_skill_md()`（GET/HEAD），热读文件，不缓存旧内容。
- 验证：经用户同意短暂重启 `rag-proxy`（不改模型 `strata-a`），`curl https://ai.ssemarket.cn/skills/minicpmo-computer-use.md` 返回 **200 / 19,941 bytes / text/markdown**，本地 `/tmp/skill_public.md` 与仓库 `SKILL.md` 逐字节一致；主站恢复旧 `app-Cd39q_jt.js`（无 skill tab）；`verify_contract.py` **20/20 PASS**。

## 21. 生产上线 MiniCPM-o 5.5 + Qwen model-id 兼容（2026-12-31 21:00 北京时间）

- 经用户要求“先上去跑跑试试”，已将 `strata-a`（8093，gateway 单上游）切到 release i MiniCPM profile：`active-a.env` 备份 `active-a.env.bak-pre-minicpmo-20261231-*`，`CONFIG=.../qwen4-minicpmo-20261231i/profiles/minicpmo-o55.json`、`CWD=.../qwen4-minicpmo-20261231i`；profile 增加 `aliases:["qwen4-35ba3b","qwen3.8-flash","qwen3.8-flash-fast","strata-a","strata-b"]` 与 `CUDA_MPS_PIPE_DIRECTORY=/tmp/no-mps`（本 pod 共享 MPS client 不可用，Qwen4 profile 本就走 direct CUDA）；profile sha `335299d6…`。
- 上线验证：`/health` 返回 model `MiniCPM-o-5.5`、engine `0.1.61-minicpmo-20261231i`、loaded=true；公网 `https://ai.ssemarket.cn/v1/chat/completions` 用原 Qwen id `qwen4-35ba3b`/`qwen3.8-flash`/`qwen3.8-flash-fast`/`strata-a`/`strata-b` 非流式/流式全部 HTTP 200 且响应 model 回显请求 id；`MiniCPM-o-5.5` 也可经默认上游调用；图片 `image_url` 返回“红色正方形边框+蓝色圆形”；`verify_contract.py` **20/20 PASS**（含 qwen4-35ba3b 非流式 391、qwen3.8-flash 流式 247、Anthropic 399）；health-watchdog 已恢复。
- 已知差异/边界：`/health.images=false` 因为 MiniCPM 的视觉走插件而非顶层 `vision`（API image_url 实测可用，Web UI 能力位待后续修）；gateway `/v1/models` 仍列原 5 个 Qwen route id（兼容目标），`/v1/status` 已显示 MiniCPM-o-5.5；监控 lane_labels 仍写 “Qwen4 池”（仅展示标签）；回滚：恢复 `active-a.env.bak-pre-minicpmo-*` 并 `supervisorctl restart strata-a`（Qwen4 约 3 分钟冷启动）。

## 22. 生产上下文修正为 128K（2026-12-31 22:10 北京时间）

- 根因：模型 GGUF 元数据 `qwen35moe.context_length = 262144`（256K）、`rope.freq_base = 1e7`；早期测试 profile 的 `--max-context 8192` 被误沿用，导致 gateway 阶梯窗口上限 8184（9980 tokens 请求 400）。
- 发布 `qwen4-minicpmo-20261231j`（release i 基座硬链）：profile `--max-context 131072 --batch 4`（其余三卡专家 31/130/95、INT8 paged KV/SharedKV/head split/aliases 同 i；profile sha `4b193c1cf8dd29ce06e2170d578e5cee3b9b88e52c0246f6b054ddcb508cc578`）；128K 下每会话 1.33 GiB（KV≈1.27 GiB+GDN≈0.06 GiB），batch4 共 5.31 GiB；batch16 需 ~21.3 GiB，GPU0 不可行。
- 切换：active-a.env → release j，备份 `active-a.env.bak-pre-128k-20261231-210846`；引擎启动 init 后 9.06 GiB free，warmup 0.7s；`/health max_context=131072`；`verify_contract.py` **20/20 PASS**；gateway OpenAI 12618-token prompt（qwen4-35ba3b）成功返回 OK（13.6s，prefill ~928 tok/s）；health-watchdog 已恢复。
- 已知限制：并发槽由 16 降为 4（128K 显存约束）；模型标签/版本仍显示 binary `0.1.61-minicpmo-20261231i`（同一二进制，仅 profile 不同）；后续如需 128K×16 并发需 KV 页池多卡/host 改造。

## 23. TTFT：q36 BYIELD 抢占 + 并发解码窗口（2026-12-31 21:30 北京时间）

- **现场**（生产日志 21:12）：9957-token 长 prompt 单次 prefill 9848ms；在此期间另一路 570-token 请求 `generated 35 tokens in 10005ms (3.5 tok/s)`；`[sched] held control line 9.9s ... blocks other requests' TTFT`。
- **根因**：① 服务层 `engine_ipc` 的 BYIELD 协作抢占只对主引擎实现，q36 的 `poll_control()` 直接丢弃 BYIELD，长 prefill 全程占控制行，短请求 TTFT 被拖到 ~10s；② q36 在 prefill chunk 间只跑 `read_windows=1` 个 decode 窗口，其他并发槽解码被压到 3.5 tok/s；③ q36 profile 用 `--chunk` 而非 `--prefill`，服务层 `_prefill_chunk_from_args` 未识别。
- **Prefill 参数对比（30s 级启动 ×3，pp1024/tg8）**：`cpu-assist=0/chunk512` 936.8/925.0/939.6 tok/s；`chunk1024/rows1024/cpu0` 927.2/925.1/928.0；`chunk2048/rows2048/cpu0` 951.7/958.9/942.3；tg8 ~132–140。三者基本一致（~930–960 tok/s），说明当前 ~1k tok/s prefill 屋顶不是 CPU assist 或 chunk 粒度，而是 Q8 hybrid 三卡无 P2P 下每层 peer 隐藏输出经 pinned host 往返的 PCIe 带宽/同步限制；CPU assist/chunk 保持原设置。
- **修复（release k）**：`q36_engine.cu` 实现 BYIELD：`poll_control` 捕获 `BYIELD <slot>`，在下一个 prompt chunk 边界停止（要求剩余 ≥2 chunk、文本、无 hidden/images），`YIELDED <slot> <q>` + `DONE 0 ... cancel` + `BADM slot 0`；solo GEN 用 `copy_session` 把部分状态停到服务层预留槽，BGEN 原地保留在 adm 槽；服务层 `--chunk` 也参与 `min_remaining` 推导。profile 加 `STRATA_Q36_READ_WINDOWS=8` 给并发解码 8 个窗口/chunk。
- **验证**：合成 tiny q36 BGEN/GEN 均 `YIELDED 1 64`/`YIELDED 2 64` 后同槽续读复用 64 token、输出与不打断一致；adapter `test_preempt_yield/test_strata_serve` 15/15 通过；生产 `/health max_context=131072`，`verify_contract.py` 20/20 PASS。真实并发（4912-token 长请求 + 短请求）：短请求 TTFT **0.203s**（长请求首 token 5.42s），长请求续读 `1024 reused`；短请求 150 token 与长 prefill 并行 TTFT **0.232s**、总 3.266s、~49.8 tok/s（修复前同类并发仅 3.5 tok/s）。
- **发布**：`qwen4-minicpmo-20261231k`（base j；q36 sha `8253539340a26ca4c604520b4174624fe8a2a47b61e9b4f4caec592b2b953a9f`；profile sha `11cbbc3933bceafb986107059fb7c5c923ea5a5c879b0971480b8dadb01fa4b2`；active-a.env 备份 `active-a.env.bak-pre-ttft-20261231-212626`）。剩余大项：长 prompt 本身 ~1k tok/s 的 prefill 屋顶要真跨卡 layer pipeline（消除每层 PCIe 隐藏态往返）才能大幅下降。
