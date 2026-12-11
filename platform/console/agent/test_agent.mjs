/** Automated unit & safety tests for SysuMirror Pi Ops Agent. */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { SessionStore } from "./session_store.mjs";
import { createOpsTools, describeConfirmation, requiresConfirmation } from "./tools.mjs";

const tools = createOpsTools();
const byName = new Map(tools.map((t) => [t.name, t]));

// 1. All 12 expected tools registered with TypeBox schemas
assert.equal(tools.length, 12, `expected 12 ops tools, got ${tools.length}`);
for (const name of [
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
]) {
  assert.ok(byName.has(name), `missing tool ${name}`);
}

// 2. Confirmation gate policy
assert.equal(requiresConfirmation("get_cluster_overview", {}), false);
assert.equal(requiresConfirmation("read_log", { source: "strata-llm" }), false);
assert.equal(requiresConfirmation("manage_gpu", { operation: "llm", gpus: [0], dry_run: true }), false);
assert.equal(requiresConfirmation("manage_gpu", { operation: "llm", gpus: [0], dry_run: false }), true);
assert.equal(requiresConfirmation("manage_service", { name: "face-service", action: "restart" }), true);
assert.ok(describeConfirmation("manage_service", { name: "face-service", action: "restart" }).includes("face-service"));

// 3. File reader safety guards (must reject secrets & traversal)
const readTool = byName.get("read_project_file");
for (const bad of [
  "platform/gateway/runtime/.session-secret",
  "platform/gateway/runtime/config.json",
  "deploy/infra-admin-token.txt",
  "../../etc/passwd",
  ".minio.env",
]) {
  await assert.rejects(() => readTool.execute("tc1", { rel_path: bad }), `expected ${bad} to be rejected`);
}
// Safe file read succeeds
const okRead = await readTool.execute("tc2", { rel_path: "platform/AGENTS.md", start_line: 1, end_line: 5 });
assert.ok(okRead.content[0].text.includes("platform/AGENTS.md"));

// 4. Stopping rag-proxy must always be rejected
await assert.rejects(
  () => byName.get("manage_service").execute("tc3", { name: "rag-proxy", action: "stop" }),
  /禁止/
);

// 5. SessionStore persistence CRUD
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-agent-test-"));
try {
  const st = new SessionStore(tmpDir);
  const rec = st.create(null, { title: "测试会话", thinking: false });
  st.save(rec);
  const listed = st.list();
  assert.equal(listed.length, 1);
  assert.equal(listed[0].id, rec.id);
  const reloaded = new SessionStore(tmpDir).get(rec.id);
  assert.ok(reloaded);
  assert.equal(reloaded.title, "测试会话");
  st.remove(rec.id);
  assert.equal(st.list().length, 0);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

console.log("PASS: test_agent.mjs (tools, safety guards, confirmation gate, session persistence)");
