/** Automated unit & safety tests for SysuMirror Pi Ops Agent. */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { SessionStore, buildTranscriptItems, computeContextBreakdown, sanitizeContextMessages } from "./session_store.mjs";
import { GUEST_ALLOWED_TOOLS } from "./config.mjs";
import { createOpsTools, describeConfirmation, requiresConfirmation } from "./tools.mjs";
import { assertSafePublicUrl, assertSafeQuery, extractSafePlainText, isPrivateIp, webFetchBatch } from "./web_tools.mjs";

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
    "web_search",
    "web_fetch",
  ]) {
    assert.ok(names.has(req), `missing tool ${req}`);
  }
  assert.equal(tools.length, 15, `expected 15 admin tools, got ${tools.length}`);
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

  // 7. Queue (followUp) & Steer enqueue, promote, remove, clear
  const q1 = store2.enqueue(loaded, { mode: "followup", parts: [{ type: "text", text: "第一步排队" }], ts: 1001 });
  const q2 = store2.enqueue(loaded, { mode: "followup", parts: [{ type: "text", text: "第二步排队" }], ts: 1002 });
  assert.equal(store2.publicQueueView(loaded).length, 2);
  assert.equal(loaded.agent.hasQueuedMessages(), true);
  assert.equal(store2.promoteQueued(loaded, q2.id), true);
  assert.equal(store2.publicQueueView(loaded)[0].id, q2.id);
  assert.equal(store2.publicQueueView(loaded)[0].mode, "steer");
  assert.equal(store2.removeQueued(loaded, q1.id), true);
  assert.equal(store2.publicQueueView(loaded).length, 1);
  store2.clearQueued(loaded);
  assert.equal(store2.publicQueueView(loaded).length, 0);
  assert.equal(loaded.agent.hasQueuedMessages(), false);

  // 8. Context breakdown calculation across all 4 buckets
  const bd = computeContextBreakdown(multiTurn);
  assert.ok(bd.contextTokens > 0);
  assert.ok(bd.breakdown.system > 0);
  assert.ok(bd.breakdown.user > 0);
  assert.ok(bd.breakdown.tools > 0);
  assert.ok(bd.breakdown.assistant > 0);
  assert.equal(bd.breakdown.system + bd.breakdown.user + bd.breakdown.tools + bd.breakdown.assistant, bd.contextTokens);

  // 8b. Calibrated estimator (was ~1.6K underestimate; real guest prompt is ~3K tokens)
  const bdGuestBase = computeContextBreakdown([{ role: "user", content: "你好", timestamp: 1 }], null, "guest");
  assert.equal(bdGuestBase.tokenSource, "estimate");
  assert.ok(
    bdGuestBase.contextTokens >= 2500 && bdGuestBase.contextTokens <= 3800,
    `guest system+tools estimate should be ~3K, got ${bdGuestBase.contextTokens}`
  );
  // Exact usage + trailing message must estimate only the tail (not drop it or reuse stale count)
  const bdTail = computeContextBreakdown(
    [
      { role: "assistant", content: [{ type: "text", text: "ok" }], usage: { input: 300, cacheRead: 1000, output: 50 }, timestamp: 1 },
      { role: "user", content: "后续问题", timestamp: 2 },
    ],
    { tps: 10, live: false },
    "guest"
  );
  assert.equal(bdTail.tokenSource, "usage_plus_estimate");
  assert.ok(bdTail.contextTokens > 1350, "tail estimate should extend exact usage");
  assert.equal(bdTail.breakdown.system + bdTail.breakdown.user + bdTail.breakdown.tools + bdTail.breakdown.assistant, bdTail.contextTokens);
  const bdExact = computeContextBreakdown(
    [{ role: "assistant", content: [{ type: "text", text: "ok" }], usage: { input: 300, cacheRead: 1000, output: 50 }, timestamp: 1 }],
    null,
    "guest"
  );
  assert.equal(bdExact.tokenSource, "usage");
  assert.equal(bdExact.contextTokens, 1350);
  assert.equal(bdExact.breakdown.system + bdExact.breakdown.user + bdExact.breakdown.tools + bdExact.breakdown.assistant, 1350);

  // 9. Guest tool whitelist: ONLY 6 public read-only tools, zero mutating/log/file/cmd/probe tools
  const guestTools = createOpsTools("guest", { dispatchUi: async () => ({ ok: true }), requestConfirm: async () => false });
  const guestNames = guestTools.map((t) => t.name);
  assert.equal(guestTools.length, GUEST_ALLOWED_TOOLS.size);
  for (const n of guestNames) {
    assert.ok(GUEST_ALLOWED_TOOLS.has(n), `Unexpected guest tool: ${n}`);
  }
  for (const forbidden of ["read_log", "read_project_file", "run_readonly_cmd", "run_diagnostic_probe", "manage_service", "manage_gpu", "cleanup_storage"]) {
    assert.ok(!guestNames.includes(forbidden), `Guest must NOT have tool: ${forbidden}`);
  }

  // 10. Strict cross-role & cross-owner session isolation
  const adminScope = { role: "admin", owner: "admin" };
  const guestA = { role: "guest", owner: "guest:aaa111" };
  const guestB = { role: "guest", owner: "guest:bbb222" };
  const rAdm = store2.create(null, { role: "admin", owner: "admin", title: "管理员机密排查" });
  store2.save(rAdm);
  const rGA = store2.create(null, { role: "guest", owner: "guest:aaa111", title: "游客A体验" });
  store2.save(rGA);
  assert.equal(store2.getForScope(rAdm.id, adminScope).status, 200);
  assert.equal(store2.getForScope(rAdm.id, guestA).status, 403);
  assert.equal(store2.getForScope(rGA.id, guestA).status, 200);
  assert.equal(store2.getForScope(rGA.id, guestB).status, 403);
  assert.equal(store2.getForScope(rGA.id, adminScope).status, 403);
  assert.ok(!store2.list(guestA).some((s) => s.id === rAdm.id));
  assert.ok(store2.list(guestA).some((s) => s.id === rGA.id));
  assert.equal(store2.list(guestB).length, 0);

  // 11. Guest context breakdown uses smaller 6-tool base & guest session carries role="guest"
  const gTr = store2.formatTranscript(rGA);
  assert.equal(gTr.role, "guest");
  const bdGuest = computeContextBreakdown(multiTurn, null, "guest");
  assert.ok(bdGuest.breakdown.system < bd.breakdown.system);

  // 12. SSRF Guard blocks loopback, private IPv4/IPv6, IPv4-mapped IPv6, cloud metadata, internal DNS, non-http, credentials, non-standard ports
  assert.equal(isPrivateIp("127.0.0.1"), true);
  assert.equal(isPrivateIp("10.0.0.1"), true);
  assert.equal(isPrivateIp("172.16.5.1"), true);
  assert.equal(isPrivateIp("192.168.1.1"), true);
  assert.equal(isPrivateIp("169.254.169.254"), true);
  assert.equal(isPrivateIp("100.64.0.1"), true);
  assert.equal(isPrivateIp("::1"), true);
  assert.equal(isPrivateIp("::ffff:127.0.0.1"), true);
  assert.equal(isPrivateIp("::ffff:7f00:1"), true);
  assert.equal(isPrivateIp("fe80::1"), true);
  assert.equal(isPrivateIp("fc00::1"), true);
  assert.equal(isPrivateIp("1.1.1.1"), false);
  assert.equal(isPrivateIp("8.8.8.8"), false);

  for (const badUrl of [
    "http://127.0.0.1:18096/sessions",
    "http://localhost:8080/api/infra/config",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.1/",
    "http://172.16.0.1/",
    "http://192.168.1.1/",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://group-embeding.clouds.svc.cluster.local/",
    "http://metadata.google.internal/",
    "file:///etc/passwd",
    "javascript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "http://user:pass@1.1.1.1/",
    "http://1.1.1.1:8080/",
  ]) {
    let blocked = false;
    try {
      await assertSafePublicUrl(badUrl);
    } catch {
      blocked = true;
    }
    assert.ok(blocked, `SSRF guard failed to block: ${badUrl}`);
  }
  await assertSafePublicUrl("https://1.1.1.1/");

  // 13. XSS & Active-Content Stripping on untrusted HTML
  const dirtyHtml = `<!doctype html><html><head><title>Safe &amp; <b>Title</b></title>
    <style>body{display:none}</style><script>alert(document.cookie)</script></head>
    <body><!-- secret comment --><p>Hello <b>World</b></p>
    <img src="x" onerror="alert(1)"><svg onload="alert(2)"><script>evil()</script></svg>
    <iframe src="https://evil.test/x"></iframe><object data="x"></object>
    <a href="javascript:alert(3)" onclick="steal()">ClickMe</a></body></html>`;
  const clean = extractSafePlainText(dirtyHtml, "text/html", 2000);
  assert.equal(clean.title, "Safe & Title");
  assert.ok(clean.text.includes("Hello World"));
  assert.ok(clean.text.includes("ClickMe"));
  assert.ok(!/alert\(|document\.cookie|onerror|onload|onclick|<script|<iframe|<svg|secret comment/i.test(clean.text));

  // 14. Frontend Markdown renderer XSS hardening
  const mdPath = path.resolve(path.dirname(new URL(import.meta.url).pathname), "../web/src/utils/markdown.js");
  if (fs.existsSync(mdPath)) {
    const { renderMarkdown } = await import(mdPath);
    const xssMd = [
      `<script>alert(1)</script>`,
      `<img src=x onerror=alert(1)>`,
      `<svg/onload=alert(1)>`,
      `[bad1](javascript:alert(1))`,
      `[bad2](data:text/html,<script>alert(1)</script>)`,
      `[bad3](//evil.example/x)`,
      `![tracker](https://evil.example/pixel.png)`,
      `[bad4](/api/infra/logout)`,
      `[SafeGo](/api/infra/search/go/0123456789abcd)`,
      `[SGLang](https://github.com/sgl-project/sglang?a=1&b=2)`,
    ].join("\n");
    const rendered = renderMarkdown(xssMd);
    assert.ok(!/<script\b/i.test(rendered), "rendered must not contain raw <script>");
    assert.ok(!/<img\b/i.test(rendered), "rendered must not render external <img>");
    assert.ok(!/<svg\b/i.test(rendered), "rendered must not contain raw <svg>");
    assert.ok(!/href="javascript:/i.test(rendered), "javascript: href must be blocked");
    assert.ok(!/href="data:/i.test(rendered), "data: href must be blocked");
    assert.ok(!/href="\/\//i.test(rendered), "protocol-relative // href must be blocked");
    assert.ok(!/href="\/api\/infra\/logout"/i.test(rendered), "arbitrary internal path href must be blocked");
    assert.ok(rendered.includes('href="/api/infra/search/go/0123456789abcd"'), "DB-bound 302 search redirect link must be allowed");
    assert.ok(rendered.includes('href="https://github.com/sgl-project/sglang?a=1&amp;b=2"'), "safe https link with query must render cleanly without double escaping");
    assert.ok(rendered.includes('rel="noopener noreferrer nofollow ugc"'), "external links must include strict rel attributes");
  }

  // 15. Concurrent webFetchBatch isolates per-URL SSRF rejections cleanly in parallel
  const batchRes = await webFetchBatch([
    "http://127.0.0.1:18096/sessions",
    "http://169.254.169.254/latest/meta-data/",
    "javascript:alert(1)",
  ]);
  assert.equal(batchRes.batch, true);
  assert.equal(batchRes.total, 3);
  assert.equal(batchRes.succeeded, 0);
  assert.ok(batchRes.pages.every((p) => p.ok === false && p.error));

  // 16. Content compliance guard blocks NSFW / illegal queries & adult domains before touching network
  for (const badQ of ["涩情小故事", "成人影视推荐", "erotic fiction", "在线博彩网站"]) {
    let blocked = false;
    try { assertSafeQuery(badQ); } catch { blocked = true; }
    assert.ok(blocked, `Compliance guard failed to block query: ${badQ}`);
  }
  assert.equal(assertSafeQuery("SGLang PagedExperts 架构原理"), "SGLang PagedExperts 架构原理");
  for (const badHostUrl of ["https://www.pornhub.com/video", "https://example.com/erotic-story"]) {
    let blocked = false;
    try { await assertSafePublicUrl(badHostUrl); } catch { blocked = true; }
    assert.ok(blocked, `Compliance guard failed to block URL: ${badHostUrl}`);
  }

  // 17. Browser-Use UI tools registered with strict Admin vs Guest RBAC
  const { UI_TOOL_NAMES } = await import("./ui_tools.mjs");
  const admNames = new Set(rAdm.agent.state.tools.map((t) => t.name));
  const gstNames = new Set(rGA.agent.state.tools.map((t) => t.name));
  for (const n of UI_TOOL_NAMES) {
    assert.ok(admNames.has(n), `admin missing UI tool ${n}`);
    assert.ok(gstNames.has(n), `guest missing UI tool ${n}`);
  }
  const gstNav = rGA.agent.state.tools.find((t) => t.name === "ui_navigate");
  let guestNavBlocked = false;
  try { await gstNav.execute("tc-gnav", { route: "logs" }); } catch { guestNavBlocked = true; }
  assert.ok(guestNavBlocked, "guest ui_navigate must reject admin-only route logs");

  // 18. Browser-Use SSE -> resolveUiAction round-trip RPC
  const uiEvents = [];
  const fakeRes = { write: (chunk) => uiEvents.push(chunk) };
  rAdm.sseClients.add(fakeRes);
  const pDisp = store2.dispatchUiAction(rAdm, "inspect", { include_summary: true }, null);
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(rAdm.pendingUiActions.size, 1);
  const [cid] = [...rAdm.pendingUiActions.keys()];
  assert.ok(uiEvents.some((e) => e.includes("event: ui_takeover") && e.includes("\"active\":true")));
  assert.ok(uiEvents.some((e) => e.includes("event: ui_action") && e.includes(cid)));
  assert.equal(store2.resolveUiAction(rAdm, cid, { ok: true, snapshot: "Page: /infra#/overview" }), true);
  const dispOut = await pDisp;
  assert.equal(dispOut.ok, true);
  assert.equal(dispOut.snapshot, "Page: /infra#/overview");

  // 19. Two-phase HITL confirmation on high-risk ui_click
  const admClick = rAdm.agent.state.tools.find((t) => t.name === "ui_click");
  const pClick = admClick.execute("tc-hi", { ref_id: "e9", label: "重启 strata-a" }, null);
  await new Promise((r) => setTimeout(r, 15));
  const [cid1] = [...rAdm.pendingUiActions.keys()];
  store2.resolveUiAction(rAdm, cid1, { ok: true, needs_confirm: true, ref_id: "e9", target_label: "重启 strata-a", risk: "high" });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(rAdm.pendingConfirms.size, 1, "high-risk ui_click must trigger HITL confirm_request");
  const [cfmEntry] = [...rAdm.pendingConfirms.values()];
  assert.equal(cfmEntry.toolName, "ui_click");
  cfmEntry.resolve(true);
  await new Promise((r) => setTimeout(r, 15));
  const [cid2] = [...rAdm.pendingUiActions.keys()];
  assert.equal(rAdm.pendingUiActions.get(cid2).args.confirmed, true, "second ui_click dispatch must carry confirmed=true");
  store2.resolveUiAction(rAdm, cid2, { ok: true, target_label: "重启 strata-a", snapshot: "ok" });
  const clickRes = await pClick;
  assert.ok(clickRes.content[0].text.includes("重启 strata-a"));

  // 20. userTakeover immediately cancels pending UI actions and emits ui_takeover active=false
  const pHold = store2.dispatchUiAction(rAdm, "scroll", { direction: "down" }, null);
  await new Promise((r) => setTimeout(r, 15));
  store2.userTakeover(rAdm);
  const holdOut = await pHold;
  assert.equal(holdOut.abortedByUser, true);
  assert.equal(rAdm.uiTakeoverActive, false);
  assert.ok(uiEvents.some((e) => e.includes("event: ui_takeover") && e.includes("user_takeover")));
  rAdm.sseClients.delete(fakeRes);

  store2.remove(rAdm.id);
  store2.remove(rGA.id);
  store2.remove(rec.id);
  assert.equal(store2.get(rec.id), null);
  console.log("[PASS] infra-agent unit & safety tests passed (20/20)");
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
