/** Automated unit & safety tests for SysuMirror Pi Ops Agent. */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { SessionStore, buildTranscriptItems, sanitizeContextMessages } from "./session_store.mjs";
import { createOpsTools, describeConfirmation, requiresConfirmation } from "./tools.mjs";

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "infra-agent-test-"));
try {
  // 1. Tool inventory & confirmation safety rules
  const tools = createOpsTools();
  const names = new Set(tools.map((t) => t.name));
  for (const req of [
    "get_cluster_overview",
    "get_gpu_detail",
    "get_infer_analytics",
    "search_infer_requests",
    "get_routing_health",
    "read_log",
    "get_storage_status",
    "read_project_file",
    "run_readonly_cmd",
    "run_diagnostic_probe",
    "manage_service",
    "manage_gpu",
    "cleanup_storage",
  ]) {
    assert.ok(names.has(req), `missing tool ${req}`);
  }
  assert.equal(requiresConfirmation("get_cluster_overview", {}), false);
  assert.equal(requiresConfirmation("run_diagnostic_probe", { kind: "text_probe" }), false);
  assert.equal(requiresConfirmation("manage_service", { name: "strata-a", action: "restart" }), true);
  assert.equal(requiresConfirmation("manage_gpu", { operation: "llm", gpus: [0], dry_run: true }), false);
  assert.equal(requiresConfirmation("manage_gpu", { operation: "llm", gpus: [0], dry_run: false }), true);
  assert.equal(requiresConfirmation("cleanup_storage", { target: "vision_tmp" }), true);
  assert.ok(describeConfirmation("manage_service", { name: "strata-a", action: "restart" }).includes("strata-a"));
  assert.ok(describeConfirmation("cleanup_storage", { target: "vision_tmp" }).includes("视觉"));

  // 2. read_project_file secret guard
  const readFileTool = tools.find((t) => t.name === "read_project_file");
  await assert.rejects(() => readFileTool.execute("t1", { rel_path: "platform/gateway/runtime/.session-secret" }));
  await assert.rejects(() => readFileTool.execute("t2", { rel_path: "deploy/infra-admin-token.txt" }));
  await assert.rejects(() => readFileTool.execute("t3", { rel_path: "../../etc/passwd" }));

  // 3. sanitizeContextMessages: aborted turn before new user message is closed cleanly
  const abortedHist = [
    { role: "user", content: [{ type: "text", text: "查 GPU" }], timestamp: 1 },
    { role: "assistant", content: [{ type: "toolCall", id: "tc1", name: "get_gpu_detail", arguments: {} }], stopReason: "toolUse", timestamp: 2 },
    { role: "toolResult", toolCallId: "tc1", content: [{ type: "text", text: "{}" }], timestamp: 3 },
    { role: "assistant", content: [{ type: "text", text: "GPU 0..." }], stopReason: "aborted", errorMessage: "Request was aborted", timestamp: 4 },
    { role: "user", content: [{ type: "text", text: "你好" }], timestamp: 5 },
  ];
  const san = sanitizeContextMessages(abortedHist, 20);
  assert.equal(san.length, 5);
  assert.equal(san[3].role, "assistant");
  assert.equal(san[3].stopReason, "stop");
  assert.ok(san[3].content[0].text.includes("中止"));

  // 4. sanitizeContextMessages: windowing NEVER starts on toolResult or assistant
  const longHist = [];
  for (let i = 0; i < 12; i++) {
    longHist.push({ role: "user", content: [{ type: "text", text: `q${i}` }], timestamp: i * 10 });
    longHist.push({ role: "assistant", content: [{ type: "toolCall", id: `c${i}`, name: "get_gpu_detail", arguments: {} }], stopReason: "toolUse", timestamp: i * 10 + 1 });
    longHist.push({ role: "toolResult", toolCallId: `c${i}`, content: [{ type: "text", text: "ok" }], timestamp: i * 10 + 2 });
    longHist.push({ role: "assistant", content: [{ type: "text", text: `a${i}` }], stopReason: "stop", timestamp: i * 10 + 3 });
  }
  const win = sanitizeContextMessages(longHist, 10);
  assert.equal(win[0].role, "user", "sliced window must start on user boundary");
  assert.ok(win.length <= 10 && win.length >= 4);

  // 5. buildTranscriptItems: merges multi-turn tool calls under ONE chronological assistant item
  const multiTurn = [
    { role: "user", content: [{ type: "text", text: "全面体检" }], timestamp: 100 },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "先看总览" },
        { type: "toolCall", id: "tc-a", name: "get_cluster_overview", arguments: {} },
      ],
      stopReason: "toolUse",
      timestamp: 101,
    },
    { role: "toolResult", toolCallId: "tc-a", content: [{ type: "text", text: '{"ok":true}' }], isError: false, timestamp: 102 },
    {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "再查日志" },
        { type: "toolCall", id: "tc-b", name: "read_log", arguments: { source: "strata-llm" } },
      ],
      stopReason: "toolUse",
      timestamp: 103,
    },
    { role: "toolResult", toolCallId: "tc-b", content: [{ type: "text", text: "INFO ok" }], isError: false, timestamp: 104 },
    {
      role: "assistant",
      content: [{ type: "text", text: "集群健康。" }],
      stopReason: "stop",
      timestamp: 105,
    },
  ];
  const transcript = buildTranscriptItems(multiTurn);
  assert.equal(transcript.length, 2, "1 user + 1 cohesive assistant item");
  assert.equal(transcript[1].blocks.length, 5);
  assert.deepEqual(
    transcript[1].blocks.map((b) => b.type),
    ["thinking", "tool", "thinking", "tool", "text"]
  );
  assert.equal(transcript[1].blocks[1].done, true);
  assert.equal(transcript[1].blocks[3].done, true);

  // 6. SessionStore persistence, reload, list, delete
  const store = new SessionStore(tmpDir);
  const rec = store.create(null, { title: "测试会话", thinking: false });
  store.save(rec);
  const list = store.list();
  assert.equal(list.length, 1);
  assert.equal(list[0].id, rec.id);
  assert.equal(list[0].thinking, false);

  const store2 = new SessionStore(tmpDir);
  const loaded = store2.get(rec.id);
  assert.ok(loaded);
  assert.equal(loaded.title, "测试会话");
  assert.equal(loaded.thinking, false);

  store2.remove(rec.id);
  assert.equal(store2.get(rec.id), null);
  console.log("[PASS] infra-agent unit & safety tests passed (6/6)");
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
