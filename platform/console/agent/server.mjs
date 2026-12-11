/**
 * SysuMirror AI Infra SRE Ops Agent HTTP + SSE Sidecar.
 * Mounted behind rag_proxy /api/infra/agent/* (protected by ConsoleAuth).
 * Features: SSE keepalive heartbeat, live reconnect stream (/events), steer broadcast, HITL confirm.
 */
import http from "node:http";
import { AGENT_HOST, AGENT_PORT, MODEL_ID, SSE_HEARTBEAT_MS } from "./config.mjs";
import { SessionStore } from "./session_store.mjs";

const store = new SessionStore();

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

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || "/", `http://${AGENT_HOST}:${AGENT_PORT}`);
    const p = url.pathname;
    const method = req.method || "GET";

    if (p === "/health" && method === "GET") {
      return sendJson(res, 200, {
        ok: true,
        engine: "@mariozechner/pi-agent-core",
        model: MODEL_ID,
        port: AGENT_PORT,
      });
    }

    if (p === "/sessions" && method === "GET") {
      return sendJson(res, 200, { ok: true, data: store.list() });
    }

    if (p === "/sessions" && method === "POST") {
      const body = await readJson(req);
      const rec = store.create(null, { title: body.title || "新运维会话", thinking: body.thinking ?? true });
      store.save(rec);
      return sendJson(res, 200, { ok: true, data: store.formatTranscript(rec) });
    }

    const mSess = p.match(/^\/sessions\/([a-zA-Z0-9_-]+)(?:\/(chat|events|abort|steer|confirm))?$/);
    if (mSess) {
      const sid = mSess[1];
      const action = mSess[2] || "";

      if (!action && method === "GET") {
        const rec = store.get(sid);
        if (!rec) return sendJson(res, 404, { ok: false, error: "Session not found" });
        return sendJson(res, 200, { ok: true, data: store.formatTranscript(rec) });
      }

      if (!action && method === "DELETE") {
        store.remove(sid);
        return sendJson(res, 200, { ok: true });
      }

      // Live SSE reconnect endpoint for an active session
      if (action === "events" && method === "GET") {
        const rec = store.get(sid);
        if (!rec) return sendJson(res, 404, { ok: false, error: "Session not found" });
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
        const rec = store.get(sid);
        if (!rec) return sendJson(res, 404, { ok: false, error: "Session not found" });
        for (const entry of rec.pendingConfirms.values()) {
          try { entry.resolve(false); } catch {}
        }
        rec.agent.abort();
        return sendJson(res, 200, { ok: true });
      }

      if (action === "confirm" && method === "POST") {
        const rec = store.get(sid);
        if (!rec) return sendJson(res, 404, { ok: false, error: "Session not found" });
        const body = await readJson(req);
        const entry = rec.pendingConfirms.get(String(body.confirm_id || ""));
        if (!entry) return sendJson(res, 404, { ok: false, error: "Confirmation expired or not found" });
        entry.resolve(!!body.approved);
        return sendJson(res, 200, { ok: true, approved: !!body.approved });
      }

      if (action === "steer" && method === "POST") {
        const rec = store.get(sid);
        if (!rec) return sendJson(res, 404, { ok: false, error: "Session not found" });
        const body = await readJson(req);
        const msg = String(body.message || "").trim();
        const atts = Array.isArray(body.attachments) ? body.attachments : [];
        if (!msg && !atts.length) return sendJson(res, 400, { ok: false, error: "Empty message" });
        const ts = Date.now();
        const { parts } = buildUserContent(msg, atts);
        rec.agent.steer({ role: "user", content: parts, timestamp: ts });
        rec.broadcast("steer_injected", { text: msg, ts });
        return sendJson(res, 200, { ok: true });
      }

      if (action === "chat" && method === "POST") {
        const rec = store.get(sid) || store.create(sid);
        const body = await readJson(req);
        const msg = String(body.message || "").trim();
        const atts = Array.isArray(body.attachments) ? body.attachments : [];
        if (!msg && !atts.length) return sendJson(res, 400, { ok: false, error: "消息和附件不能同时为空" });

        if (typeof body.thinking === "boolean") {
          rec.thinking = body.thinking;
          rec.agent.state.thinkingLevel = body.thinking ? "low" : "off";
        }
        if (rec.title === "新运维会话") {
          const baseTitle = msg || (atts[0]?.type === "image" ? `图片: ${atts[0].name || "截图"}` : `附件: ${atts[0]?.name || "文件"}`);
          rec.title = baseTitle.slice(0, 24) + (baseTitle.length > 24 ? "…" : "");
        }

        const pageCtx = body.page_route ? String(body.page_route).trim() : "";
        const { parts } = buildUserContent(msg, atts, pageCtx);

        const cleanup = attachSse(req, res, rec);
        res.write(`event: session\ndata: ${JSON.stringify({ id: rec.id, title: rec.title })}\n\n`);

        try {
          if (rec.agent.state.isStreaming) {
            const ts = Date.now();
            rec.agent.steer({ role: "user", content: parts, timestamp: ts });
            rec.broadcast("steer_injected", { text: msg, ts });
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
