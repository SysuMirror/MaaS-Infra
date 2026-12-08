# 引擎版本字段（engine_version / engine_build）补丁备份

日期：2026-10-18  
状态：**已部署到快道 A（8091，2026-10-18 22:45–22:51）**；
普道 B（8092）仍旧代码，待另约窗口。A 现在返回 `engine_version=ssebed-0.1.38-b0`。

## 改动

- `Strata/serve/server.py`：
  - `StrataEngine` 从二进制同目录 `BUILD.json` 读 `engine/version/build/built_at/sha256`；
  - `Service.engine_identity()` / `engine_version()`；
  - `/health`、`/v1/status`、OpenAI/Anthropic 响应（非流式 + 流式首/末 chunk / message_start）加字段。
- `Strata/serve/test_server.py`：`EngineVersion` 6 个测试。
- `SSEStraBed/deploy/switch_engine.py`：成功 build 后 `build/build-number.txt` +1，写 `build/BUILD.json`；
  `dev status` / `status` / ready 日志显示构建号。
- `Strata/setup.py`：legacy 本地编译后同样 +1 并写 `~/Strata/build/BUILD.json`。
- `SSEStraBed/切换引擎用户手册.md` §6.1：字段说明与验证命令。

## 当前初始 manifest

- `~/SSEStraBed/build/BUILD.json` → `ssebed-0.1.38-b0`
- `~/Strata/build/BUILD.json` → `legacy-0.1.38-b0`

下一次 `switch-engine dev build ssebed` 成功 → b1。

## 测试

- `serve.test_server.EngineVersion` 6/6 通过；
- 全量 `serve.test_server` 130/131（唯一失败为既有 `WebApp.test_page_and_files`）；
- 构建计数器 helper 临时目录测试 → 1/2/3，manifest 字段正确。

## 部署

A 已完成：22:45:11 重启 `strata-a`，22:51:47 ready（约 6m36s）；B 未动。

```bash
KEY=$(cat ~/logs/strata-api-key.txt)
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8091/v1/status \
  | python3 -m json.tool | grep -A7 engine_version
```

A 实测返回：

```text
engine_version = "ssebed-0.1.38-b0"
engine_build   = {"name":"ssebed","version":"0.1.38","build":0,
                  "built_at":"2026-10-17 23:17:15","sha256":"3d3f3c9d..."}
```

对话响应（OpenAI 非流式、代理 `qwen3.8-flash-fast`、流式首/末 chunk、Anthropic 非流式）
均已带字段；clean 请求 `content="OK"`、`finish=stop`。
**B 仍需另约窗口重启**；下一次 `dev build` 成功后 A 重启会显示 `b1`。
