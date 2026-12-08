# Serve 层特殊 token 转义（根治 Claude 早停 / 只 thinking）

日期：2026-10-18（北京时间）  
状态：**已部署到快道 A（8091，2026-10-18 14:15–14:22 北京时间）**；
普道 B（8092）仍为旧代码，待另约窗口。A 的重启经用户同意，B 未动。

## 问题

Claude Code 经 `api.ssemarket.cn` 中转调用本 Pod 模型时，prompt / tool result 里出现
`<|endoftext|>` / `<|im_end|>` 字面量（`generate.cpp` 的注释），`Strata/serve/server.py`
用 `parse_special=True` 编码整个 rendered prompt，字面量变成真正的 CONTROL token。
模型在 thinking / 工具参数里复述这行时生成 EOS token，引擎按 `eos_ids` 结束轮次：
thinking 被截断、正文为空，或工具 JSON 被截断。

完整证据：`docs/reports/CLAUDE-EARLY-STOP-2026-10-18.md`。

## 修复

- `Strata/serve/frontend.py`：新增控制 token 提取与转义。
  - 从 tokenizer 的 `special_tokens` + `token_types` 取 type 3（CONTROL）字面量（本 pack 27 个）。
  - 在用户内容的字面量第一个字符后插入 `U+2063`（INVISIBLE SEPARATOR）：
    `<|im_end|>` → `<⁣|im_end|>`；tokenizer 不再把它匹配成 248046/248044。
  - 覆盖 message content、reasoning_content、tool_calls arguments、tool description/parameters；
    不碰图片 source、名字/ID/dict key。
- `Strata/serve/server.py`：
  - `Service.prepare` 在 render/tokenize 前调用转义；`/v1/messages/count_tokens` 同样转义
    （计数与实际 prompt 一致）。
  - `Detokenizer.push` 从模型输出中剥离 `U+2063`，客户端/工具 JSON 仍看到原始字面量。
  - `/metrics` / `/v1/status` 新增 `prompt_escapes` 与 `stops_while_reasoning` 计数。
  - `STRATA_ESCAPE_SPECIAL=0` 可关闭转义（A/B 或紧急回滚；需重启）。
- 不改引擎 C++：EOS 语义本身正确；问题在 prompt 编码层。
- 不改 `rag-proxy`：serve 是最后一道，覆盖所有客户端。

## 测试结果（2026-10-18，未部署）

- `serve.test_server` 新增 `SpecialTokenEscape` 7 个测试：全部通过。
- 全量 `serve.test_server`：**124/125 通过**；唯一失败是既有的
  `WebApp.test_page_and_files`（线上 index 已换成 `app-CXUPqADB.js`，测试仍找 `web/app.js`，
  与本次改动无关；项目记录里也已知跳过）。
- 真实 pack tokenizer 离线检查：未转义 prompt 含 248044×1 / 248046×3；转义后
  248044×0 / 248046×2（模板自身的 turn marker 保留），`<|im_start|>` 计数不变。
- 真实模型 A/B（普道 8092，2 次小请求）：
  - 未转义：`content=None`，reasoning 截断在 `... end-of-turn token (`（复现）；
  - 转义：`content` 正常（206 tokens），无早停。

## 部署（A 已完成，B 待定）

用户要求先动 **快道 A**（普道 B 是外部常用通道，不能先停）：

```bash
# 2026-10-18 14:15:36 已执行；14:22:51 ready（约 7m15s 冷启动）
supervisorctl -c ~/deploy/supervisord.conf restart strata-a
```

A 部署后验证（已通过）：

- 直接 8091，原始 prompt（含 `<|endoftext|>` / `<|im_end|>`）：
  HTTP 200、4.3 s、completion 219、`finish=stop`、**content 非空**；
  `/v1/status`：`prompt_escapes={"calls":1,"literals":2}`、`stops_while_reasoning=0`。
- 走完整代理（`model=qwen3.8-flash-fast` → 8091，等同 Claude Code 通道）：
  HTTP 200、2.7 s、completion 225、**content 非空**、`cached_tokens=108`；
  `prompt_escapes={"calls":2,"literals":4}`、`stops_while_reasoning=0`。
- 原样复述场景（最接近 Edit `old_string`）：HTTP 200、4.9 s、completion 369；
  `content` 与原始行完全一致（含 `<|endoftext|>` / `<|im_end|>` 文本），无 U+2063 残留；
  `prompt_escapes={"calls":3,"literals":6}`、`stops_while_reasoning=0`。
- 原始 incident prompt 重放（18 messages / 54 tools / prompt 50,237 tokens；
  输出限制收到 4000/2000）：HTTP 200、42.5 s、completion 2,146、`finish=tool_calls`、
  1 个 Bash 工具调用（`grep` 查 Options 字段用法），reasoning 6,003 字符；
  无 marker/EOS 残留；`prompt_escapes={"calls":4,"literals":9}`、`stops_while_reasoning=0`。
  **模型不再中途停止，而是继续执行任务。**
- 两条通道 `/health` 均 ok；A 日志无 error/traceback；B 未动、期间保持在线。

**普道 B 仍待部署**（需要用户同意另约窗口）。14:12:34（A 重启前）B 出现一次 A 类早停
`20261018-141234-591df7`（prompt 4493、completion 469、content 0、reasoning 1202、finish stop），
说明 B 也需要这个补丁；本次没有对 B 做任何操作。

```bash
supervisorctl -c ~/deploy/supervisord.conf restart strata-b
# 观察 ~/deploy/logs/strata-b.out.log 出现 READY；然后验证：
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8092/v1/status | python3 -m json.tool | grep -A3 prompt_escapes
# 发一条含特殊 token 的测试请求，确认返回正文而不是 content=None
```

部署后复查：

```bash
python3 -I ~/tools/scan_claude_early_stop.py --date $(TZ=Asia/Shanghai date +%F)
```

期望 `A_think_only_special` / `A_tool_json_truncated` 为 0；
`/v1/status` 的 `prompt_escapes.literals` 随真实流量增长，
`stops_while_reasoning` 不再因 A 类场景增长。

## 回滚

```bash
BK=~/archive/patches/serve-special-token-escape-2026-10-18
cp "$BK/server.py.before"  ~/Strata/serve/server.py
cp "$BK/frontend.py.before" ~/Strata/serve/frontend.py
cp "$BK/test_server.py.before" ~/Strata/serve/test_server.py
supervisorctl -c ~/deploy/supervisord.conf restart strata-a strata-b
```

或设置 `STRATA_ESCAPE_SPECIAL=0` 后重启（同样需要一次重启）。

## 附：generate.cpp 中文注释清理

同目录 `~/archive/patches/generate-cpp-cn-cleanup-2026-10-18/`
（`generate.cpp.with-cn-annotations` + `remove-cn-annotations.patch`）。

- 清理了 `~/SSEStraBed/src/program/generate.cpp` 中未完成的 121 行中文注释块/65 处行内注释；
- 保留英文原注释、ssebed 的 load-logging 代码、`stop_eos` 的英文注释；
- `strip_comments` 等价检查：清理前后 **code-only 行完全一致**；
- 纯注释改动，**不需要重编/重启引擎**。
