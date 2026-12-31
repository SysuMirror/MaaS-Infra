---
name: minicpmo-computer-use
description: MiniCPM-o 5.5 全模态接入与 computer-use 指南：文本/图片/音频/视频帧输入，文本/24kHz 语音/工具调用输出；覆盖 OpenAI/Anthropic/omni_http、原生 WebSocket /backend 全双工与 FC、OpenAI /v1/realtime（server_vad 异步 barge-in）、流式 PCM VAD、TTS 参考音色、视频自动抽帧/音轨、事件表、限制、性能与验证命令。做 computer use、全双工语音/视觉代理、Realtime/FC 接入或排查协议时使用。
---

# MiniCPM-o 5.5 全模态接入与 Computer Use Skill

## 0. 模型能力与部署现状

- **模型**：MiniCPM-o 5.5（GGUF `MiniCPM-o-5_5-Q8_0.gguf`，qwen35moe：40 层、256 experts/top-8、head_dim 256、上下文默认 8192，profile 可调）。
- **模态**：输入 `text` / `image` / `audio`(16k 或自动重采样 WAV/PCM) / `video`（服务端自动抽帧，也可直接传多帧）；输出 **文本 + 24kHz 单声道语音 + tool_call**。**不能生图/生视频**。
- **最新不可变 release**：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261231i`（base h；q36 sha `d924a4d5…`；默认 profile 仍为 Q8 + batch16 + `--kv-q8` + `--head-split` + 3 卡 experts）。
  - `--dense-split`（attention/GDN dense 行跨 3 卡切分 + shared expert 放 peer）为**可选实验项**，在无 P2P 的本机 PCIe 往返延迟下单流反而更慢，默认 profile 不启用。
- **部署注意**：MiniCPM 服务与 Qwen4 生产服务不是同一个 profile；检查 `deploy/context.json`/profile 的 `port`、`exe`、`plugins.minicpmo` worker 路径后再启动。切换生产前确认 GPU（3×4090D，单卡显存需同时容纳 experts/worker）并跑 `verify_contract.py`。
- **鉴权**：配置 `api_key` 时，HTTP 带 `Authorization: Bearer <key>` 或 `x-api-key: <key>`；WebSocket 握手同样带 header。密钥只放环境/密钥管理，不进代码/git/文档。

### 0.1 协议一览

| 协议 / 入口 | 类型 | 适用场景 |
| --- | --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions（流式/非流式） | 文本/图片/音频输入、tools、`response_format` structured、`strata_mcp`、音频输出（wav/pcm16/mp3/speed/voice） |
| `POST /v1/messages` | Anthropic Messages（流式/非流式） | Claude 客户端/代码助手 |
| `POST /v1/stream/omni_init` `prefill` `decode` `break` | 原生 omni HTTP SSE | 老 omni 前端/逐 token 文本+音频 SSE，`use_tts/duplex_mode/fc_mode` |
| `WS /backend` | 原生全双工/FC/实时线协议 | **computer use / 语音全双工 / FC 工具循环**（`session.init` / `input.append` / `tool_result` / `input.audio.*`） |
| `WS /v1/realtime` | OpenAI Realtime 兼容 | OpenAI Realtime 客户端；`turn_detection: server_vad` 异步 barge-in |
| `POST /v1/sessions/save` `load` | paged KV/GDN 状态 checkpoint | 长对话跨重启/换卡恢复前缀，避免重 prefill |

其他：`GET /health`、`GET /v1/models`、`GET /props`、`GET /slots`、`GET /mcp`；`POST /v1/chat/completions/count_tokens`、`/v1/messages/count_tokens`、`/v1/chat/completions/batch`。

---

## 1. 快速接入：OpenAI / Anthropic / 音频 / TTS

### 1.1 OpenAI 文本/图片/音频/视频

```bash
BASE=http://127.0.0.1:18093   # 换成实际服务的端口；公网用 $PUBLIC_URL
KEY=...                       # 若服务启用了 api_key

curl -s $BASE/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{
  "model": "MiniCPM-o-5.5",
  "messages": [{"role":"user","content":[
    {"type":"text","text":"描述这张图"},
    {"type":"image_url","image_url":{"url":"data:image/png;base64,<...>"}}
  ]}],
  "stream": false
}'
```

- 音频输入：OpenAI 格式 `{"type":"input_audio","input_audio":{"data":"<base64 wav>","format":"wav"}}`；也接受 `{"type":"audio","source":"data:audio/wav;base64,..."}`/本地路径/URL。
- 视频输入：`{"type":"video","data":"data:video/mp4;base64,..."}` 或 `video_url`/`input_video`（路径/URL/裸 base64）；服务端自动抽帧（默认 `fps=1`、`max_frames=8`、`max_side=896`，可用顶层 `video_options` 或 `video_fps/video_max_frames/video_max_side/video_extract_audio` 调整）。未显式给音频时默认抽取视频首条音轨（`extract_audio:false` 关闭）。
- `response_format:{"type":"json_object"|"json_schema",...}` structured output：服务端 `prompt_and_validate`，失败返回 `structured_output_failed`。
- tools：标准 OpenAI `tools`/`tool_choice`；MCP 工具仅在请求带 `"strata_mcp": true`（且服务配置了 MCP、请求来自同源页面或授权）时提供。

### 1.2 音频输出 / TTS

在 `/v1/chat/completions` 请求加：

```json
{"modalities": ["text", "audio"],
 "audio": {"format": "wav", "speed": 1.0, "voice": "alice"}}
```

- `audio.format`: `wav` / `pcm16` / `mp3`（ffmpeg libmp3lame）。
- `audio.speed`: `0.5–2.0`（atempo）。
- `audio.voice`:
  - 配置名（`voices` / `plugins.minicpmo.voices` 中映射的名字）→ `voice_type:"reference"`；
  - 直接参考音频 path / http(s) URL / `data:audio/wav;base64,...` → `voice_type:"reference"`；
  - `{name, reference_audio, seed}` 对象；
  - 字符串/整数 seed → 确定性 seed，`voice_type:"seed"`（同样输入/seed 输出字节稳定）。
  - 参考音通过 voice-clone system prompt 注入（llama-omni 风格），未接外部 speaker embedding。
- 响应 `message.audio` 含 base64 音频、`format/speed/voice/voice_type`（非流式）；流式 SSE：plain pcm16/wav 增量音频 chunk；mp3/speed/tools/structured/MCP 组合文本/工具事件实时、音频在末尾按格式返回（`stream=true` 支持全部组合；无 MCP 时 `audio+structured` schema 校验失败会发 `structured_output_failed` SSE）。
- 兼容：audio+tools 调用工具时 `finish_reason=tool_calls` 且**不合成音频**；audio+MCP 逐轮写 HID、最终回答轮才合成 TTS；流式纯文本回复正常返回音频。

### 1.3 Anthropic

`POST /v1/messages` 使用 Anthropic 格式（`system`、`messages` 中 `image`/`document`/`audio` part、`stream:true` SSE），图片/音频走同一模型插件；长上下文与 OpenAI 路径一致。

---

## 2. 原生 `/backend` 全双工 / FC（Computer Use 推荐）

### 2.0 会话模式

```json
POST /backend WebSocket
调用：ws.send(json.dumps(msg))
```

初始化：

```json
{"type":"session.init","payload":{
  "mode":"full_duplex",
  "use_tts":false,
  "generate_audio":false,
  "system_prompt":"You are a computer-use agent. Reply with the next action."
}}
```

- `mode`: `turn_based` | `full_duplex`；`fc_duplex:true`（必须配 `mode:"full_duplex"`）启用约束解码 FC。
- `use_tts` 与 `generate_audio` 同时为 true 才输出语音 `response.output.delta(kind="audio")`；纯 computer use 建议关闭降延迟。
- 返回 `{"type":"session.created","session_id":"sess_...","mode":"full_duplex","model":"MiniCPM-o-5.5","protocol":"realtime"}`。
- `/v1/realtime` 兼容 `session.init` 老协议，但有标准事件；原生 `/backend` 的事件更细（见下表）。

### 2.1 普通全双工 unit（无工具）

推荐 `messages` 同时放指令+截图：

```json
{"type":"input.append","input":{
  "input_id":"step_001",
  "messages":[{"role":"user","content":[
    {"type":"text","text":"任务：打开设置页面。根据截图给下一步操作。"},
    {"type":"image","data":"data:image/png;base64,<PNG>"}
  ]}]
}}
```

也可直接顶层 `video_frames`（一帧或多帧，data URL/裸 base64/路径/URL）、`audio_base64`、`text`（注意同时给 `messages` 与顶层字段时以 messages 为准）。

事件直到 `response.unit.committed`：

| 事件 | 含义 |
| --- | --- |
| `response.unit.started` | 开始本 unit |
| `response.output.delta` | 流式输出；`kind`: `text` / `audio` / `listen` |
| `response.unit.metrics` | token/延迟指标 |
| `response.unit.committed` | 本 unit 完成，可发下一帧/下一 unit |
| `response.interrupted` | 原生全双工 barge-in 打断（`reason:"barge_in"`） |
| `session.closed` / `error` | 会话关闭/unit 错误（看 `reason`/`message`） |

- `kind:"audio"` 的 `audio` 是 **24kHz 单声道 float32 PCM base64**（非 WAV）；客户端按需转 int16/WAV 播放。
- 不要在同一 session 并发发多个 unit；收到 `response.unit.committed` 再发下一个。结束发 `{"type":"session.close"}`。

### 2.2 FC 全双工（工具调用，Computer Use 推荐）

```json
{"type":"session.init","payload":{
  "mode":"full_duplex","fc_duplex":true,"input_mode":"omni",
  "use_tts":false,"generate_audio":false,
  "system":{"segments":[{"kind":"text","text":"You are a computer-use agent. Call a tool to act."}],
    "tools":[{"type":"function","function":{
      "name":"computer_action","description":"Perform a mouse/keyboard action",
      "parameters":{"type":"object","properties":{
        "action":{"type":"string","enum":["click","type","key","scroll","wait"]},
        "x":{"type":"integer"},"y":{"type":"integer"},"text":{"type":"string"}},
        "required":["action"]}}}]},
  "config":{"max_spoken_tokens":12}
}}
```

- `input_mode`: `"audio"`/`"omni"`；omni 支持同 unit 多张截图/多帧（不再截断为 1 帧）；`video_frames`/`video` 均可。
- FC 事件：`response.spoken.delta/end`、`response.think.*`、`response.tool_call.begin/delta/done`、`response.non_spoken.end`、`response.unit.committed`；工具调用 id 形如 `tc_000001`。
- 执行工具后回传（进入下一 unit 的 `<input_event_slot>`）：

```json
{"type":"tool_result","tool_call_id":"tc_000001","content":"{\"ok\":true}"}
{"type":"standalone_event","content":"page loaded","event_id":"evt_1"}
```

支持 `tool_result.delta` + `tool_result.done` 流式拼接。结果排队给下一 unit；不要在当前 unit 中途注入。
- FC `max_new=1` 步进优化：每步约束解码减少槽开销；单步 thinking 长时仍按时间片让出语音。
- **同会话抢占/续跑**：一个 FC unit 运行期间（think/tool 阶段）再发 `input.append`/流式音频 unit，会 fork 一个携带 **tools、历史、FSM 与独立 tool_call_id 段** 的 FC 抢占子会话，立即按 FC 槽协议返回并 committed；原 FC unit 继续运行并提交。客户端按 `input_id` / `tool_call_id` 区分；`owns_call` 确保 tool_result 路由到正确分支。实测 300-token 长 FC 期间语音 unit ~0.2–0.4s 返回。

### 2.3 流式 PCM 音频输入 + 服务端 VAD（连续语音/全双工）

原生 `/backend`：

```json
{"type":"input.audio.start","sample_rate":16000,
 "vad":{"threshold_dbfs":-45,"silence_ms":500,"min_speech_ms":120,
        "max_utterance_ms":10000,"pre_roll_ms":200,"noise_mult":3}}
```

- 返回 `input.audio.started`；连续发 `{"type":"input.audio.append","audio":"<base64 raw pcm16/或 WAV 片段>"}`（20–100ms/片）。
- VAD 事件：`input.audio.speech_started` → 静音/最长时长 → `input.audio.speech_stopped` 并自动生成 unit（`response.*` / committed）；太短噪声 → `input.audio.speech_dropped`。
- 推理在独立 worker 线程，不阻塞 PCM 帧接收；`input.audio.commit` 冲刷，`input.audio.stop` 返回 `input.audio.stopped`。
- `vad:false` 走定长切片：`{"sample_rate":24000,"vad":false,"chunk_ms":1000}`。
- **barge-in**：新语音（`speech_started`）或新 `input.append` 会设置 cancel，当前 partial unit 发 `response.interrupted(reason="barge_in")`，不写入历史，TTS 中止且后续不发送 audio delta；committed 仍会发送（带 `interrupted:true`）供等待 committed 的客户端兼容。
- 场景测试：`plugins/tests/minicpmo_full_duplex_scenarios_test.py`（打电话/computer-use/watch 网课），实测 `stream_3` 0.507s interrupted、lesson1 0.691s interrupted、0 errors。

---

## 3. OpenAI `/v1/realtime`（含 server_vad 异步 barge-in）

连接 `WS /v1/realtime`（服务端先发 `session.created`）：

```json
{"type":"session.update","session":{
  "instructions":"You are a helpful assistant. Answer briefly.",
  "modalities":["text"],
  "turn_detection":{"type":"server_vad","threshold":0.5,
    "silence_duration_ms":500,"prefix_padding_ms":200,"min_speech_ms":120}
}}
```

- 手动流程：`input_audio_buffer.append`（base64 pcm16/24kHz 或 WAV 片段）→ `input_audio_buffer.commit` → `response.create`。
- `turn_detection` 设置后自动发 `input_audio_buffer.speech_started` / `speech_stopped` / `committed` / `conversation.item.created` 并自动响应。
- 响应事件：`response.created`、`response.output_text.delta`（或 audio 模式 `response.audio_transcript.delta`/`response.audio.delta`）、`response.output_text.done`、`response.content_part.done`、`response.output_item.done`、`response.done`。
- **异步 barge-in（本轮新增）**：响应用独立 worker 线程生成；VAD `speech_started` 立即取消 in-flight 响应（`response.done` 状态 `"cancelled"`），随后新的 utterance 正常生成 `"completed"` 响应；无 late delta。`response.create` 也会 cancel/join 上一响应。`modalities` 可含 `audio`（`voice` 支持名字/seed/参考音频路径或 data URL）。
- 也支持原生自定义首帧 `session.init` 走 `/backend` 事件循环（兼容旧客户端）。

---

## 4. 视频自动抽帧与音轨、会话 checkpoint

### 4.1 视频输入

- 顶层 `video` / `video_url` / `input_video`（字符串/列表/`{"video_url":{"url":...}}`）或 `messages[].content[]` 的视频 part（`video`/`video_url`/`input_video`）。
- 源：`data:video/mp4;base64,...`、本地路径、http(s) URL、裸 base64。
- `video_options` / `video_fps` / `video_max_frames` / `video_max_side` / `video_extract_audio`：
  - `fps` 默认 1.0（0.05–10）、`max_frames` 默认 8（1–64）、`max_side` 默认 896（128–2048）、`extract_audio` 默认 true；
  - 无显式音频时自动抽取视频首条音轨为 16k 单声道 WAV 送入音频编码器；显式音频优先。
- FC omni 支持多帧（实测：3 帧视频 committed 且带 spoken/think/tool_call）；单帧截图 computer use 用 `messages` 图片即可。

### 4.2 会话 checkpoint

```json
POST /v1/sessions/save {"slot": -1, "path": "/tmp/session.ckpt"}
POST /v1/sessions/load {"slot": 0,  "path": "/tmp/session.ckpt"}
```

- `slot:-1` = 当前最近使用的会话（默认）；`slot` 0..batch-1 指定槽位。需 `Content-Type: application/json` + 同源/API key。
- 保存 paged KV 全部页 + GDN conv/S + hlast + live token/图片 key/pos/rdelta；文件头带几何/量化校验（不同 KV 布局/ctx 不可混用）。
- 实测 1229-token 对话 save 0.065s/load 0.058s，续写 `cache_n=1229` 直接复用；INT8 KV v2 跨重启恢复命中。

---

## 5. Computer Use 实战建议与限制

1. **上下文/滑窗**：默认 `--max-context 8192`；duplex/FC 保留 system+最近完整 unit，目标约 512 tokens。长任务把状态/历史动作摘要写进 `system_prompt` 或工具结果文本；不要指望旧截图一直保留。
2. **分辨率/slice**：vision worker 默认 `max_slices=9`；长边建议 ~1024–1400（1400×700 约 444 visual rows/总 prompt ~484 tokens；640×480 约 324 tokens）。截图越大 slice 越多、编码越慢。
3. **延迟/并发**：纯 computer use `use_tts:false`；首次懒加载 vision/audio/TTS worker 需 1–3s；无图全双工 unit p50 ~0.2–0.4s（Q8 3 卡 batch16，单流 ~150 tok/s；不同负载/图片会有波动）。共享 GPU 时单路实时 computer use 建议 ≤2 路并发；更高并发会拉长 TTFT/unit 延迟。
4. **`listen`**：模型可能输出 `kind:"listen"`（暂不行动）；客户端应有超时/重试或下一帧再询问，不假设 100% 必回动作。
5. **错误处理**：
   - `session.closed` + `reason:"invalid_init"`：检查 `mode`/`fc_duplex`；`fc_duplex` 必须配 `mode:"full_duplex"`；
   - `unexpected_message_type`：初始化后只发 `input.append` / `session.close` / FC `tool_result`/`standalone_event`；
   - `model_protocol_error`：FC 状态机/约束解码错误，关闭重建 session；
   - 超时/断连关闭旧 socket，新建 session，不复用旧 `session_id`；
   - HTTP 400 带 `error.message`（如超上下文、音频格式、structured 失败）；超上下文不崩溃但会拒绝。
6. **引擎能力边界**：Q8 三卡、INT8 paged KV、SharedKV、GDN offload-idle（可选）、LM-head 3 分片、3 卡 experts、batch16；`--dense-split` 可选但本机无 P2P 下单流更慢，不用于生产默认。TTS 参考音色为条件化效果，无外部 speaker 评分；视频默认只取首音轨；audio+MCP 真 MCP 服务端端到端在测试机上未跑（mock 覆盖），接通前请验证你的 MCP server。

---

## 6. 最小 Python 客户端骨架（stdlib + 任意 WebSocket 库）

```python
# 仅示意协议；实际可用 plugins/tests/minicpmo_maas_harness.py 的 WSClient 做参考
import base64, json, time

# ws = connect("ws://HOST:PORT/backend", headers={"Authorization": "Bearer KEY"})
ws.send(json.dumps({"type": "session.init", "payload": {
    "mode": "full_duplex", "use_tts": False, "generate_audio": False,
    "system_prompt": "You are a computer-use agent. Reply with the next action."}}))
assert json.loads(ws.recv())["type"] == "session.created"

for step in range(5):
    png = base64.b64encode(open("screenshot.png", "rb").read()).decode()
    ws.send(json.dumps({"type": "input.append", "input": {
        "input_id": f"step_{step}",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "根据当前截图给下一步鼠标/键盘操作。"},
            {"type": "image", "data": "data:image/png;base64," + png}
        ]}]}}))
    text = []
    while True:
        e = json.loads(ws.recv())
        t = e.get("type")
        if t == "response.output.delta":
            if e.get("kind") == "text": text.append(e.get("text", ""))
            elif e.get("kind") == "audio":
                pcm_f32 = base64.b64decode(e["audio"])  # 24k mono float32；自行播放
            elif e.get("kind") == "listen":
                pass
        elif t == "response.interrupted":
            break
        elif t in ("error", "session.closed"):
            raise RuntimeError(e)
        elif t == "response.unit.committed":
            break
    print("".join(text))
    # execute action -> new screenshot -> next unit

ws.send(json.dumps({"type": "session.close"}))
```

FC 客户端流程：`session.init(fc_duplex=true, system.tools=[...])` → `input.append`（截图/音频）→ 收 `response.tool_call.done` → 发 `tool_result`（带 `tool_call_id`）→ 等待下一 committed；若中途用户说话/新截图，按 `input_id`/`tool_call_id` 处理 fork 抢占子会话事件。

---

## 7. 验证命令与参考

- CPU 单测：
  ```bash
  /home/cloud/maas/llm/runtime/.venv/bin/python -m unittest \
    maas.llm.plugins.tests.test_minicpmo_protocol_gaps \
    maas.llm.plugins.tests.test_minicpmo_stream_audio \
    maas.llm.plugins.tests.test_minicpmo_plugins -v
  ```
- 真实服务协议/场景（需要启动 MiniCPM profile，port 按 profile）：
  - 全栈 harness：`plugins/tests/minicpmo_maas_harness.py --port 18093 --report /tmp/harness.json`（OpenAI text/image/audio/audio-output、omni_http、native realtime、OpenAI realtime 等）；
  - 流式场景：`plugins/tests/minicpmo_full_duplex_scenarios_test.py`（打电话/computer-use/watch 网课 + barge-in）；
  - 长压/稳定性：`plugins/tests/minicpmo_protocol_stress.py`、`minicpmo_long_soak.py`、`minicpmo_checkpoint_test.py`。
- 实现位置：`maas/llm/plugins/minicpmo/{duplex.py,fc.py,workers.py,tts_stream.py}`、`protocols/{realtime.py,duplex.py,audio_stream.py,omni_http.py}`、`runtime/serve/server.py`；引擎 `strata-q36`（release i）。
- 详细报告：`/home/cloud/docs/reports/MiniCPM-o-5.5-主干插件化-2026-12-30.md`（§7–18）。
