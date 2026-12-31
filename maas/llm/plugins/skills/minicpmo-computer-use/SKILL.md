---
name: minicpmo-computer-use
description: 用 MiniCPM-o 5.5 的 WebSocket /backend 全双工接口 + 视频帧/截图做 computer-use 或全双工视觉语音代理（逐 unit 发截图，收文本/语音/工具调用）。当用户要做 computer use、截图驱动代理、全双工音频+视频对话、MiniCPM-o Realtime/FC 接入或排查 /backend 协议时使用；包含请求格式、事件表、上下文/分辨率限制、性能配置与验证命令。
---

# MiniCPM-o 5.5 全双工 + 截图（computer use）接入指南

## 0. 先确认你要接的是哪条链路

- 原生全双工 / O5 协议：**WebSocket `/backend`**，消息类型是 `session.init` / `input.append` / `session.close`。
- `/v1/realtime` 是 OpenAI Realtime 兼容循环（`session.update` / `input_audio_buffer.*` / `response.create`），**不是**本 skill 的 O5 unit 级全双工。
- OpenAI `/v1/chat/completions`、Anthropic `/v1/messages`、`omni_http`（`/v1/stream/*`）都是回合制，不是全双工。
- MiniCPM-o 5.5 输出只有 **文本 + 24kHz 语音 + tool_call**；输入 text/image/audio/video frames；**不能生图/生视频**。

**当前部署注意**：
- 生产 `strata-a`（:8093）目前跑的是 Qwen4 profile；MiniCPM-o 5.5 已打进不可变 release
  `/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230e`（`profiles/minicpmo-o55.json`）。
- 测试/调试 MiniCPM 服务可用：`/home/cloud/logs/minicpmo-server/config-q8-final.json`（端口 18093）。
  启动前确认 GPU0/1 空闲（生产 Qwen4 会占满三卡），测试结束恢复生产，别在生产窗口随意重启。
- 鉴权：如果服务配置了 `api_key`，WebSocket 握手带 `Authorization: Bearer <key>` 或 `x-api-key: <key>`。
  密钥只放环境变量/密钥管理，不写进代码/git/文档。

---

## 1. 建立全双工会话

```json
{
  "type": "session.init",
  "payload": {
    "mode": "full_duplex",
    "use_tts": false,
    "generate_audio": false,
    "system_prompt": "You are a computer-use agent. Given a screenshot and task, reply with the next action."
  }
}
```

服务端返回：

```json
{"type": "session.created", "session_id": "sess_...", "mode": "full_duplex", "model": "MiniCPM-o-5.5", "protocol": "realtime"}
```

- `use_tts` + `generate_audio`：都开才出语音 `response.output.delta(kind="audio")`；纯 computer use 建议先关掉 TTS，延迟更低。
- `system_prompt`：任务/动作格式约定/历史摘要放这里，见 §5 上下文滑窗限制。

---

## 2. Computer use 推荐请求格式（截图 + 指令同 unit）

**推荐用 `messages`**（顶层 `video_frames` 与顶层 `text` 当前不会同时拼接）：

```json
{
  "type": "input.append",
  "input": {
    "input_id": "step_001",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "任务：打开设置页面。当前截图如上，请给出下一步鼠标或键盘操作。"},
          {"type": "image", "data": "data:image/png;base64,<截图>"}
        ]
      }
    ]
  }
}
```

也支持同一 unit 里放音频（`{"type":"audio","data":"data:audio/wav;base64,..."}`）。
`data` / `video_frames` 的元素可以是 `data:image/...;base64,...`、裸 base64、本地路径或 http(s) URL；
PNG/JPEG/BMP/GIF 原样处理，其他格式或带透明通道会转 RGB PNG（透明底变白）。

**纯帧/音频驱动（不带文字）** 可以直接用顶层字段：

```json
{
  "type": "input.append",
  "input": {
    "input_id": "step_002",
    "video_frames": ["data:image/png;base64,<截图>"],
    "audio_base64": "<可选音频>"
  }
}
```
`video_frames` 可多帧（非 FC 模式），每帧按一个图片组编码；computer use 一般**每步 1 张最新截图**就够。

---

## 3. 读事件直到 `response.unit.committed`

| 事件 | 含义 |
| --- | --- |
| `response.unit.started` | 开始处理本 unit |
| `response.output.delta` | 流式输出，`kind` 取值见下 |
| `response.unit.metrics` | token/耗时指标 |
| `response.unit.committed` | 本 unit 结束，可发下一张截图 |
| `session.closed` | 会话结束/异常（看 `reason`） |
| `error` | 非 FC 模式的单 unit 异常，可继续下一 unit |

`response.output.delta` 的 `kind`：
- `"listen"`：模型选择先听/不动作（computer use 时表示暂不执行动作，等下一帧）
- `"text"`：文本增量（把 `text` 拼接起来）
- `"audio"`：语音增量，`audio` 字段是 **24kHz 单声道 float32 PCM 的 base64**（长度是 4 的倍数，不是 WAV 头）；客户端按需转 int16/WAV 播放。

收到 `response.unit.committed` 后再发下一个 `input.append`；不要并发发多个 unit 到同一个 session。
结束时发 `{"type":"session.close"}`。

---

## 4. FC 全双工（computer use 推荐：让模型返回结构化动作）

在同一个 `/backend` 上初始化 FC：

```json
{
  "type": "session.init",
  "payload": {
    "mode": "full_duplex",
    "fc_duplex": true,
    "input_mode": "audio",
    "use_tts": false,
    "generate_audio": false,
    "system": {
      "segments": [{"kind": "text", "text": "You are a computer-use agent. Call a tool to act."}],
      "tools": [
        {
          "type": "function",
          "function": {
            "name": "computer_action",
            "description": "Perform a mouse/keyboard action",
            "parameters": {
              "type": "object",
              "properties": {
                "action": {"type": "string", "enum": ["click", "type", "key", "scroll", "wait"]},
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "text": {"type": "string"}
              },
              "required": ["action"]
            }
          }
        }
      ]
    },
    "config": {"max_spoken_tokens": 12}
  }
}
```

FC 模式下：
- `input.append` 带 `video_frames`（**`input_mode:"omni"` 当前只保留 1 帧**；做 computer use 每步一张截图即可）。
- 事件：`response.spoken.delta/end`、`response.think.*`、`response.tool_call.begin/delta/done`、`response.non_spoken.end`、`response.unit.committed`。
- 执行工具后回传结果，进入下一个 unit 的 `<input_event_slot>`：
  ```json
  {"type": "tool_result", "tool_call_id": "tc_...", "content": "{\"ok\":true}"}
  {"type": "standalone_event", "content": "page loaded", "event_id": "evt_1"}
  ```
  也支持 `tool_result.delta` + `tool_result.done` 流式拼接。
- 工具结果/standalone 事件会排队给下一 unit，不要指望当前 unit 中途被注入。

---

## 5. 限制与 computer use 实战建议

1. **上下文 8192（release e 默认） + 滑窗裁剪**：duplex/FC 会保留 system + 最近完整 unit，目标约 512 tokens；高分辨率截图一帧可能几百 token，旧截图很快被裁掉。
   - 长任务把任务状态/历史动作摘要写进 `system_prompt` 或工具结果文本；
   - 不要把整段操作历史指望模型记住，客户端自己维护状态。
2. **分辨率 / slice**：vision worker MME1 默认 `max_slices=9`（profile `plugins.minicpmo.max_slices`）；截图越大 slice 越多、token 越多、编码越慢。
   - 建议把桌面截图缩到长边 ~1024–1400（参考：1400×700 宽图约 444 visual rows / 总 prompt 484 tokens；640×480 约 324 tokens）。
   - 不需要每步都加音频；纯 computer use 用 `use_tts:false` 可明显降延迟。
3. **延迟**：全新截图需要 GPU2 vision worker 编码（相同内容有哈希缓存）；首次会懒加载 worker（~1–3s）；全双工无图 unit p50 ~0.2–0.4s（Q8 batch8 profile）。
4. **并发**：服务端 8 个 batch 槽；共享 GPU，单路实时 computer use 建议 ≤2 路并发。多路高负载会拉长 TTFT/unit 延迟。
5. **listen 事件**：模型可能输出 `kind:"listen"` 表示暂不行动；不要按 100% 必回动作假设，设置客户端超时/重试或下一帧再问。
6. **错误处理**：
   - `session.closed` + `reason:"invalid_init"`：检查 `mode`/`fc_duplex` 组合（`fc_duplex` 要求 `mode:"full_duplex"`）；
   - `reason:"unexpected_message_type"`：session.init 之后只发 `input.append` / `session.close` / FC 的 `tool_result`/`standalone_event`；
   - `reason:"model_protocol_error"`：FC 状态机/约束解码错误，重连新 session；
   - 超时/断连后关闭旧 socket，新建 session，不要复用旧 `session_id`。

---

## 6. 最小客户端伪代码（Python，可用 harness 的 WSClient）

```python
# 参考实现：/home/cloud/maas/llm/plugins/tests/minicpmo_maas_harness.py 的 WSClient
import base64, json, sys, time
sys.path.insert(0, "/home/cloud/maas/llm/plugins/tests")
from minicpmo_maas_harness import WSClient

ws = WSClient("127.0.0.1", 18093, "/backend", timeout=120)  # 有 api_key 时握手加 Authorization 头
ws.send_json({"type": "session.init", "payload": {
    "mode": "full_duplex", "use_tts": False, "generate_audio": False,
    "system_prompt": "You are a computer-use agent. Reply with the next action."}})
ev = ws.recv_json(timeout=30)
assert ev and ev["type"] == "session.created", ev

for step in range(5):
    png_b64 = base64.b64encode(open("screenshot.png", "rb").read()).decode()
    t0 = time.time()
    ws.send_json({"type": "input.append", "input": {
        "input_id": f"step_{step}",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "当前任务：... 请给出下一步操作。"},
            {"type": "image", "data": "data:image/png;base64," + png_b64},
        ]}]}})
    text = []
    while True:
        e = ws.recv_json(timeout=120)
        if e is None:
            raise RuntimeError("ws closed")
        t = e.get("type")
        if t == "response.output.delta":
            if e.get("kind") == "text":
                text.append(e.get("text", ""))
            elif e.get("kind") == "audio":
                pcm_f32 = base64.b64decode(e.get("audio") or "")
                # 自行播放/转 int16；采样率 24000，单声道 float32
            elif e.get("kind") == "listen":
                pass
        elif t == "error":
            print("unit error:", e); break
        elif t == "session.closed":
            raise RuntimeError(f"session closed: {e}")
        elif t == "response.unit.committed":
            break
    print("action text:", "".join(text), "latency", round(time.time() - t0, 3))
    # 执行动作 -> 重新截图 -> 下一 unit

ws.send_json({"type": "session.close"})
ws.close()
```

---

## 7. 验证与参考

- 全栈 harness（含 `ws_full_duplex_units` / `ws_full_duplex_tts` / `ws_full_duplex_fc` 带视频帧测试）：
  ```bash
  cd /home/cloud/maas/llm/plugins/tests
  PYTHONPATH=/home/cloud/maas/llm:/home/cloud/maas/llm/runtime:/home/cloud \
    /home/cloud/maas/llm/runtime/.venv/bin/python minicpmo_maas_harness.py \
    --port 18093 --config /home/cloud/logs/minicpmo-server/config-q8-final.json \
    --report /tmp/minicpmo_harness.json
  ```
- 代码：`maas/llm/plugins/minicpmo/duplex.py`（O5 全双工）、`maas/llm/plugins/minicpmo/fc.py`（FC）、
  `maas/llm/plugins/protocols/realtime.py`（WS `/backend` 线协议）、`workers.py`（图像/音频/TTS 编码）。
- 发布 profile：`/home/cloud/maas/llm/releases/qwen4-minicpmo-20261230e/profiles/minicpmo-o55.json`。
- 性能/限制报告：`docs/reports/MiniCPM-o-5.5-主干插件化-2026-12-30.md` §11–12。
