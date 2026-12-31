/**
 * SysuMirror AI Infra SRE Ops Agent HTTP + SSE Sidecar.
 * Features: Dual-role RBAC (admin vs guest read-only with strict session isolation & rate limits),
 * SSE keepalive heartbeat, live reconnect stream (/events),
 * Queue (followUp) + Steer management, /compact summarization, rename, HITL confirm.
 */
import http from "node:http";
import { AGENT_HOST, AGENT_PORT, MODEL_ID, SSE_HEARTBEAT_MS } from "./config.mjs";
import { SessionStore, normalizeThinkingLevel } from "./session_store.mjs";

const store = new SessionStore();

// Lightweight in-memory guest rate limiter (fail-safe protection for shared GPU cluster)
const GUEST_RPM_LIMIT = 12;
const GUEST_CONCURRENT_LIMIT = 3;
const guestRateLog = new Map(); // owner -> number[] timestamps

function checkGuestRateLimit(owner) {
  const now = Date.now();
  const windowStart = now - 60_000;
  const hist = (guestRateLog.get(owner) || []).filter((t) => t > windowStart);
  if (hist.length >= GUEST_RPM_LIMIT) {
    guestRateLog.set(owner, hist);
    return "访客请求过于频繁（每分钟上限 12 次），请稍候再试或登录管理员账号。";
  }
  let activeGuests = 0;
  for (const rec of store.sessions.values()) {
    if (rec.role === "guest" && rec.agent?.state?.isStreaming) activeGuests += 1;
  }
  if (activeGuests >= GUEST_CONCURRENT_LIMIT) {
    return "当前访客体验通道繁忙，请稍候几秒再试。";
  }
  hist.push(now);
  guestRateLog.set(owner, hist);
  if (guestRateLog.size > 500) {
    for (const [k, v] of guestRateLog.entries()) {
      if (!v.length || v[v.length - 1] < windowStart) guestRateLog.delete(k);
    }
  }
  return null;
}

/** Fail-closed caller scope extracted from trusted gateway proxy headers. */
function getCallerScope(req) {
  const role = req.headers["x-infra-role"] === "admin" ? "admin" : "guest";
  const owner =
    role === "admin"
      ? "admin"
      : String(req.headers["x-infra-owner"] || "guest:anon")
          .replace(/[^a-zA-Z0-9:_.-]/g, "")
          .slice(0, 80) || "guest:anon";
  return { role, owner };
}

function sendJson(res, status, obj) {
  const buf = Buffer.from(JSON.stringify(obj), "utf-8");
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": buf.length,
    "Cache-Control": "no-store",
  });
  res.end(buf);
}

async function readJson(req) {
  const chunks = [];
  let len = 0;
  for await (const ch of req) {
    len += ch.length;
    if (len > 12 * 1024 * 1024) throw new Error("Body too large (max 12MB)");
    chunks.push(ch);
  }
  if (!chunks.length) return {};
  return JSON.parse(Buffer.concat(chunks).toString("utf-8"));
}

function buildUserContent(msg, attachments = [], pageCtx = "") {
  const parts = [];
  let text = String(msg || "").trim();
  const safeAtts = Array.isArray(attachments) ? attachments.slice(0, 4) : [];
  const fileBlocks = [];
  const imageBlocks = [];

  for (const att of safeAtts) {
    if (!att || typeof att !== "object") continue;
    if (att.type === "image" && typeof att.data === "string" && att.data.length > 0) {
      const mime = String(att.mimeType || "image/png");
      if (/^image\/(png|jpeg|jpg|webp|gif)$/i.test(mime)) {
        const cleanB64 = att.data.replace(/^data:[^;]+;base64,/, "");
        imageBlocks.push({ type: "image", data: cleanB64, mimeType: mime === "image/jpg" ? "image/jpeg" : mime });
      }
    } else if (att.type === "file" && typeof att.text === "string") {
      const fname = String(att.name || "attachment.txt").replace(/[\r\n\]]+/g, "_").slice(0, 80);
      const body = att.text.slice(0, 48000);
      fileBlocks.push(`[附件文件: ${fname}]\n\`\`\`\n${body}\n\`\`\``);
    }
  }

  if (!text) {
    if (imageBlocks.length && fileBlocks.length) text = "请结合图片和附件内容帮我分析排查。";
    else if (imageBlocks.length) text = "请查看这张图片并帮我分析。";
    else if (fileBlocks.length) text = "请查看附件内容并帮我分析。";
  }

  const prefix = pageCtx && /当前页|这个页面|这里|本页/.test(text) ? `[当前控制台页面: ${pageCtx}]\n` : "";
  const fullText = [prefix + text, ...fileBlocks].filter(Boolean).join("\n\n");
  if (fullText) parts.push({ type: "text", text: fullText });
  parts.push(...imageBlocks);
  return { parts, hasImages: imageBlocks.length > 0, hasFiles: fileBlocks.length > 0 };
}

function attachSse(req, res, rec) {
  res.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-store",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
  });
  res.flushHeaders?.();
  rec.sseClients.add(res);
  const hb = setInterval(() => {
    try {
      res.write(`: ping ${Date.now()}\n\n`);
    } catch {
      cleanup();
    }
  }, SSE_HEARTBEAT_MS);
  hb.unref?.();

  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    clearInterval(hb);
    rec.sseClients.delete(res);
  };
  req.on("close", cleanup);
  res.on("close", cleanup);
  return cleanup;
}

function lookupScopedOrReply(res, sid, scope) {
  const { status, rec } = store.getForScope(sid, scope);
  if (!rec) {
    sendJson(res, status, {
      ok: false,
      error: status === 403 ? "无权访问该会话" : "Session not found",
    });
    return null;
  }
  return rec;
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || "/", `http://${AGENT_HOST}:${AGENT_PORT}`);
    const p = url.pathname;
    const method = req.method || "GET";
    const scope = getCallerScope(req);

    if (p === "/health" && method === "GET") {
      return sendJson(res, 200, {
        ok: true,
        engine: "@mariozechner/pi-agent-core",
        model: MODEL_ID,
        port: AGENT_PORT,
        role: scope.role,
      });
    }

    if (p === "/sessions" && method === "GET") {
      return sendJson(res, 200, { ok: true, data: store.list(scope), role: scope.role });
    }

    if (p === "/sessions" && method === "POST") {
      const body = await readJson(req);
      const rec = store.create(null, {
        role: scope.role,
        owner: scope.owner,
        title: body.title || (scope.role === "guest" ? "访客只读会话" : "新运维会话"),
        thinking: body.thinking ?? true,
        thinkingLevel: body.thinkingLevel,
      });
      store.save(rec);
      return sendJson(res, 200, { ok: true, data: store.formatTranscript(rec) });
    }

    // Queue item delete: DELETE /sessions/:id/queue/:qid
    const mQueueItem = p.match(/^\/sessions\/([a-zA-Z0-9_-]+)\/queue\/([a-zA-Z0-9_-]+)$/);
    if (mQueueItem && method === "DELETE") {
      const rec = lookupScopedOrReply(res, mQueueItem[1], scope);
      if (!rec) return;
      const ok = store.removeQueued(rec, mQueueItem[2]);
      return sendJson(res, ok ? 200 : 404, { ok, data: store.publicQueueView(rec) });
    }

    // Queue sub-actions: /sessions/:id/queue/(promote|clear)
    const mQueueAct = p.match(/^\/sessions\/([a-zA-Z0-9_-]+)\/queue\/(promote|clear)$/);
    if (mQueueAct && method === "POST") {
      const rec = lookupScopedOrReply(res, mQueueAct[1], scope);
      if (!rec) return;
      if (mQueueAct[2] === "clear") {
        store.clearQueued(rec);
        return sendJson(res, 200, { ok: true, data: [] });
      }
      const body = await readJson(req);
      const ok = store.promoteQueued(rec, String(body.id || ""));
      return sendJson(res, ok ? 200 : 404, { ok, data: store.publicQueueView(rec) });
    }

    const mSess = p.match(/^\/sessions\/([a-zA-Z0-9_-]+)(?:\/(chat|events|abort|steer|queue|confirm|compact|rename|ui-result|ui-takeover))?$/);
    if (mSess) {
      const sid = mSess[1];
      const action = mSess[2] || "";

      if (!action && method === "GET") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        return sendJson(res, 200, { ok: true, data: store.formatTranscript(rec) });
      }

      if (!action && method === "DELETE") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        store.remove(sid);
        return sendJson(res, 200, { ok: true });
      }

      if (action === "rename" && method === "POST") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        const body = await readJson(req);
        const title = String(body.title || "").trim().slice(0, 48);
        if (!title) return sendJson(res, 400, { ok: false, error: "标题不能为空" });
        rec.title = title;
        rec.updatedAt = new Date().toISOString();
        store.save(rec);
        rec.broadcast("session", { id: rec.id, title: rec.title });
        return sendJson(res, 200, { ok: true, data: { id: rec.id, title: rec.title } });
      }

      if (action === "compact" && method === "POST") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        try {
          const result = await store.compact(rec);
          return sendJson(res, 200, { ok: true, data: result });
        } catch (err) {
          return sendJson(res, 400, { ok: false, error: String(err?.message || err) });
        }
      }

      if (action === "events" && method === "GET") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        const cleanup = attachSse(req, res, rec);
        res.write(`event: snapshot\ndata: ${JSON.stringify(store.formatTranscript(rec))}\n\n`);
        if (!rec.agent.state.isStreaming) {
          res.write(`event: done\ndata: ${JSON.stringify({ ok: true })}\n\n`);
          cleanup();
          res.end();
          return;
        }
        try {
          await rec.agent.waitForIdle();
        } finally {
          cleanup();
          try { res.end(); } catch {}
        }
        return;
      }

      if (action === "abort" && method === "POST") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        for (const entry of rec.pendingConfirms.values()) {
          try { entry.resolve(false); } catch {}
        }
        store.cancelAllUiActions(rec, "任务已中止");
        if (rec.uiTakeoverActive) {
          rec.uiTakeoverActive = false;
          rec.broadcast("ui_takeover", { active: false, reason: "abort" });
        }
        store.clearQueued(rec);
        rec.agent.abort();
        return sendJson(res, 200, { ok: true });
      }

      if (action === "confirm" && method === "POST") {
        if (scope.role !== "admin") {
          return sendJson(res, 403, { ok: false, error: "Admin permission required" });
        }
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        const body = await readJson(req);
        const entry = rec.pendingConfirms.get(String(body.confirm_id || ""));
        if (!entry) return sendJson(res, 404, { ok: false, error: "Confirmation expired or not found" });
        entry.resolve(!!body.approved);
        return sendJson(res, 200, { ok: true, approved: !!body.approved });
      }

      if (action === "ui-result" && method === "POST") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        const body = await readJson(req);
        const ok = store.resolveUiAction(rec, body.call_id, body.result || body);
        if (!ok) return sendJson(res, 404, { ok: false, error: "UI action expired or not found" });
        return sendJson(res, 200, { ok: true });
      }

      if (action === "ui-takeover" && method === "POST") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        store.userTakeover(rec);
        return sendJson(res, 200, { ok: true });
      }

      if ((action === "steer" || action === "queue") && method === "POST") {
        const rec = lookupScopedOrReply(res, sid, scope);
        if (!rec) return;
        if (scope.role !== "admin") {
          const limited = checkGuestRateLimit(scope.owner);
          if (limited) return sendJson(res, 429, { ok: false, error: limited });
        }
        const body = await readJson(req);
        const msg = String(body.message || "").trim();
        const atts = Array.isArray(body.attachments) ? body.attachments : [];
        if (!msg && !atts.length) return sendJson(res, 400, { ok: false, error: "Empty message" });
        const mode = action === "steer" ? "steer" : body.mode === "steer" ? "steer" : "followup";
        const { parts } = buildUserContent(msg, atts);
        const entry = store.enqueue(rec, { mode, parts, ts: Date.now() });
        return sendJson(res, 200, { ok: true, data: entry, queuedItems: store.publicQueueView(rec) });
      }

      if (action === "chat" && method === "POST") {
        const lookup = store.getForScope(sid, scope);
        if (lookup.status === 403) {
          return sendJson(res, 403, { ok: false, error: "无权访问该会话" });
        }
        if (scope.role !== "admin") {
          const limited = checkGuestRateLimit(scope.owner);
          if (limited) return sendJson(res, 429, { ok: false, error: limited });
        }
        const rec = lookup.rec || store.create(sid, { role: scope.role, owner: scope.owner });
        const body = await readJson(req);
        const msg = String(body.message || "").trim();
        const atts = Array.isArray(body.attachments) ? body.attachments : [];
        if (!msg && !atts.length) return sendJson(res, 400, { ok: false, error: "消息和附件不能同时为空" });

        if (body.thinkingLevel !== undefined || typeof body.thinking === "boolean") {
          const lvl = normalizeThinkingLevel(body.thinkingLevel ?? body.thinking, rec.thinking);
          rec.thinkingLevel = lvl;
          rec.thinking = lvl !== "off";
          rec.agent.state.thinkingLevel = lvl;
        }
        if (rec.title === "新运维会话" || rec.title === "访客只读会话") {
          const baseTitle = msg || (atts[0]?.type === "image" ? `图片: ${atts[0].name || "截图"}` : `附件: ${atts[0]?.name || "文件"}`);
          rec.title = baseTitle.slice(0, 24) + (baseTitle.length > 24 ? "…" : "");
        }

        const pageCtx = body.page_route ? String(body.page_route).trim() : "";
        const { parts } = buildUserContent(msg, atts, pageCtx);

        const cleanup = attachSse(req, res, rec);
        res.write(`event: session\ndata: ${JSON.stringify({ id: rec.id, title: rec.title, role: rec.role })}\n\n`);

        try {
          if (rec.agent.state.isStreaming) {
            const mode = body.mode === "steer" ? "steer" : "followup";
            store.enqueue(rec, { mode, parts, ts: Date.now() });
            await rec.agent.waitForIdle();
          } else {
            await rec.agent.prompt({ role: "user", content: parts, timestamp: Date.now() });
          }
        } catch (err) {
          const em = String(err?.message || err);
          if (!/abort/i.test(em)) {
            rec.broadcast("error", { message: em });
          }
        } finally {
          cleanup();
          try { res.end(); } catch {}
        }
        return;
      }
    }

    sendJson(res, 404, { ok: false, error: `Not found: ${method} ${p}` });
  } catch (err) {
    if (!res.headersSent) sendJson(res, 500, { ok: false, error: String(err?.message || err) });
    else try { res.end(); } catch {}
  }
});

function shutdown() {
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 3000).unref();
}
process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);

server.listen(AGENT_PORT, AGENT_HOST, () => {
  console.log(`[infra-agent] Pi Ops Agent listening on http://${AGENT_HOST}:${AGENT_PORT} (model=${MODEL_ID})`);
});
