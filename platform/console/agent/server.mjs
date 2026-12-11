/**
 * SysuMirror AI Infra SRE Ops Agent HTTP + SSE Sidecar.
 * Mounted behind rag_proxy /api/infra/agent/* (protected by ConsoleAuth).
 */
import http from "node:http";
import { AGENT_HOST, AGENT_PORT, MODEL_ID } from "./config.mjs";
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
    if (len > 2 * 1024 * 1024) throw new Error("Body too large");
    chunks.push(ch);
  }
  if (!chunks.length) return {};
  return JSON.parse(Buffer.concat(chunks).toString("utf-8"));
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

    const mSess = p.match(/^\/sessions\/([a-zA-Z0-9_-]+)(?:\/(chat|abort|steer|confirm))?$/);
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

      if (action === "abort" && method === "POST") {
        const rec = store.get(sid);
        if (!rec) return sendJson(res, 404, { ok: false, error: "Session not found" });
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
        if (!msg) return sendJson(res, 400, { ok: false, error: "Empty message" });
        rec.agent.steer({ role: "user", content: msg, timestamp: Date.now() });
        return sendJson(res, 200, { ok: true });
      }

      if (action === "chat" && method === "POST") {
        const rec = store.get(sid) || store.create(sid);
        const body = await readJson(req);
        const msg = String(body.message || "").trim();
        if (!msg) return sendJson(res, 400, { ok: false, error: "消息不能为空" });

        if (typeof body.thinking === "boolean") {
          rec.thinking = body.thinking;
          rec.agent.state.thinkingLevel = body.thinking ? "low" : "off";
        }
        if (rec.title === "新运维会话" && msg.length > 0) {
          rec.title = msg.slice(0, 22) + (msg.length > 22 ? "…" : "");
        }

        res.writeHead(200, {
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache, no-store",
          Connection: "keep-alive",
          "X-Accel-Buffering": "no",
        });
        res.write(`event: session\ndata: ${JSON.stringify({ id: rec.id, title: rec.title })}\n\n`);

        rec.sseClients.add(res);
        req.on("close", () => rec.sseClients.delete(res));

        try {
          if (rec.agent.state.isStreaming) {
            rec.agent.steer({ role: "user", content: msg, timestamp: Date.now() });
            await rec.agent.waitForIdle();
          } else {
            await rec.agent.prompt(msg);
          }
        } catch (err) {
          rec.broadcast("error", { message: String(err?.message || err) });
        } finally {
          rec.sseClients.delete(res);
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
