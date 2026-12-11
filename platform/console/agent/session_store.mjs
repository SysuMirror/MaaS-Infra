/** Persistent session store, Pi Agent lifecycle, HITL confirmation gate, and transcript formatter. */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { Agent } from "@mariozechner/pi-agent-core";
import {
  CONTEXT_WINDOW_MSGS,
  MAX_SAVED_SESSIONS,
  SESSIONS_DIR,
  SYSTEM_PROMPT,
  makeQwenModel,
  readLlmApiKey,
} from "./config.mjs";
import { createOpsTools, describeConfirmation, requiresConfirmation } from "./tools.mjs";

export class SessionStore {
  constructor(dir = SESSIONS_DIR) {
    this.dir = dir;
    this.sessions = new Map();
    fs.mkdirSync(this.dir, { recursive: true });
  }

  fileFor(id) {
    const safe = String(id).replace(/[^a-zA-Z0-9_-]/g, "");
    return path.join(this.dir, `${safe}.json`);
  }

  save(rec) {
    const payload = {
      id: rec.id,
      title: rec.title,
      createdAt: rec.createdAt,
      updatedAt: rec.updatedAt,
      thinking: rec.thinking,
      messages: rec.agent.state.messages,
    };
    const fp = this.fileFor(rec.id);
    const tmp = fp + ".tmp";
    fs.writeFileSync(tmp, JSON.stringify(payload, null, 2), "utf-8");
    fs.renameSync(tmp, fp);
    this.pruneOld();
  }

  pruneOld() {
    try {
      const files = fs
        .readdirSync(this.dir)
        .filter((f) => f.endsWith(".json"))
        .map((f) => {
          const fp = path.join(this.dir, f);
          return { f, fp, mtime: fs.statSync(fp).mtimeMs };
        })
        .sort((a, b) => b.mtime - a.mtime);
      for (const old of files.slice(MAX_SAVED_SESSIONS)) {
        const sid = old.f.slice(0, -5);
        if (!this.sessions.get(sid)?.agent?.state?.isStreaming) {
          fs.unlinkSync(old.fp);
          this.sessions.delete(sid);
        }
      }
    } catch {}
  }

  create(id = null, initial = null) {
    const sid = id || `ops-${Date.now().toString(36)}-${crypto.randomBytes(3).toString("hex")}`;
    const rec = {
      id: sid,
      title: initial?.title || "新运维会话",
      createdAt: initial?.createdAt || new Date().toISOString(),
      updatedAt: initial?.updatedAt || new Date().toISOString(),
      thinking: initial?.thinking ?? true,
      sseClients: new Set(),
      pendingConfirms: new Map(),
      agent: null,
    };

    rec.broadcast = (evtName, data) => {
      const line = `event: ${evtName}\ndata: ${JSON.stringify(data)}\n\n`;
      for (const res of rec.sseClients) {
        try {
          res.write(line);
        } catch {
          rec.sseClients.delete(res);
        }
      }
    };

    const agent = new Agent({
      sessionId: sid,
      toolExecution: "parallel",
      initialState: {
        systemPrompt: SYSTEM_PROMPT,
        model: makeQwenModel(),
        thinkingLevel: rec.thinking ? "low" : "off",
        tools: createOpsTools(),
        messages: Array.isArray(initial?.messages) ? initial.messages : [],
      },
      getApiKey: () => readLlmApiKey(),
      transformContext: async (msgs) => (msgs.length <= CONTEXT_WINDOW_MSGS ? msgs : msgs.slice(-CONTEXT_WINDOW_MSGS)),
      beforeToolCall: async (ctx, signal) => {
        const toolName = ctx.toolCall.name;
        const args = ctx.args || {};
        if (!requiresConfirmation(toolName, args)) return undefined;

        const confirmId = `cfm-${crypto.randomBytes(4).toString("hex")}`;
        const summary = describeConfirmation(toolName, args);
        return await new Promise((resolve) => {
          const entry = {
            id: confirmId,
            toolCallId: ctx.toolCall.id,
            toolName,
            args,
            summary,
            resolve: (approved) => {
              rec.pendingConfirms.delete(confirmId);
              rec.broadcast("confirm_resolved", { confirm_id: confirmId, approved });
              if (approved) resolve(undefined);
              else resolve({ block: true, reason: "管理员拒绝了此变更操作，请尊重管理员决定并停止执行该变更。" });
            },
          };
          rec.pendingConfirms.set(confirmId, entry);
          rec.broadcast("confirm_request", {
            confirm_id: confirmId,
            tool_call_id: ctx.toolCall.id,
            tool_name: toolName,
            args,
            summary,
          });
          if (signal) {
            signal.addEventListener(
              "abort",
              () => {
                if (rec.pendingConfirms.has(confirmId)) {
                  rec.pendingConfirms.delete(confirmId);
                  resolve({ block: true, reason: "任务已取消" });
                }
              },
              { once: true }
            );
          }
        });
      },
    });

    agent.subscribe((ev) => {
      if (ev.type === "agent_start") {
        rec.broadcast("status", { running: true });
      } else if (ev.type === "message_update") {
        const ame = ev.assistantMessageEvent;
        if (!ame) return;
        if (ame.type === "thinking_delta") rec.broadcast("thinking_delta", { delta: ame.delta || "" });
        else if (ame.type === "text_delta") rec.broadcast("text_delta", { delta: ame.delta || "" });
      } else if (ev.type === "tool_execution_start") {
        rec.broadcast("tool_start", {
          tool_call_id: ev.toolCallId,
          tool_name: ev.toolName,
          args: ev.args || {},
        });
      } else if (ev.type === "tool_execution_end") {
        const txt = (ev.result?.content || []).map((c) => c.text || "").join("\n");
        rec.broadcast("tool_end", {
          tool_call_id: ev.toolCallId,
          tool_name: ev.toolName,
          is_error: !!ev.isError,
          preview: txt.slice(0, 1400),
        });
      } else if (ev.type === "message_end" && ev.message?.role === "assistant") {
        if (ev.message.stopReason === "error" && ev.message.errorMessage) {
          rec.broadcast("error", { message: ev.message.errorMessage });
        }
        rec.updatedAt = new Date().toISOString();
        try { this.save(rec); } catch {}
      } else if (ev.type === "agent_end") {
        rec.updatedAt = new Date().toISOString();
        try { this.save(rec); } catch {}
        rec.broadcast("status", { running: false });
        rec.broadcast("done", { ok: true });
      }
    });

    rec.agent = agent;
    this.sessions.set(sid, rec);
    return rec;
  }

  get(id) {
    if (this.sessions.has(id)) return this.sessions.get(id);
    const fp = this.fileFor(id);
    if (!fs.existsSync(fp)) return null;
    try {
      const data = JSON.parse(fs.readFileSync(fp, "utf-8"));
      return this.create(id, data);
    } catch {
      return null;
    }
  }

  remove(id) {
    const rec = this.sessions.get(id);
    if (rec) {
      try { rec.agent.abort(); } catch {}
      this.sessions.delete(id);
    }
    const fp = this.fileFor(id);
    if (fs.existsSync(fp)) fs.unlinkSync(fp);
  }

  list() {
    const byId = new Map();
    for (const fn of fs.readdirSync(this.dir)) {
      if (!fn.endsWith(".json")) continue;
      try {
        const d = JSON.parse(fs.readFileSync(path.join(this.dir, fn), "utf-8"));
        if (d?.id) {
          byId.set(d.id, {
            id: d.id,
            title: d.title || "运维会话",
            createdAt: d.createdAt,
            updatedAt: d.updatedAt,
            thinking: d.thinking ?? true,
            messageCount: (d.messages || []).filter((m) => m.role === "user" || m.role === "assistant").length,
            isRunning: false,
          });
        }
      } catch {}
    }
    for (const [id, rec] of this.sessions.entries()) {
      byId.set(id, {
        id,
        title: rec.title,
        createdAt: rec.createdAt,
        updatedAt: rec.updatedAt,
        thinking: rec.thinking,
        messageCount: (rec.agent.state.messages || []).filter((m) => m.role === "user" || m.role === "assistant").length,
        isRunning: !!rec.agent.state.isStreaming,
      });
    }
    return [...byId.values()]
      .sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")))
      .slice(0, 30);
  }

  formatTranscript(rec) {
    const raw = rec.agent.state.messages || [];
    const toolResults = new Map();
    for (const m of raw) {
      if (m.role === "toolResult" && m.toolCallId) {
        const txt = (m.content || []).map((c) => c.text || "").join("\n");
        toolResults.set(m.toolCallId, { text: txt.slice(0, 1500), isError: !!m.isError });
      }
    }
    const items = [];
    for (const m of raw) {
      if (m.role === "user") {
        const text =
          typeof m.content === "string"
            ? m.content
            : (m.content || []).map((c) => c.text || "").join("");
        items.push({ role: "user", text, ts: m.timestamp });
      } else if (m.role === "assistant") {
        const blocks = Array.isArray(m.content) ? m.content : [];
        const thinking = blocks.filter((b) => b.type === "thinking").map((b) => b.thinking || "").join("\n").trim();
        const text = blocks.filter((b) => b.type === "text").map((b) => b.text || "").join("").trim();
        const tools = blocks
          .filter((b) => b.type === "toolCall")
          .map((tc) => {
            const tr = toolResults.get(tc.id);
            return {
              id: tc.id,
              name: tc.name,
              args: tc.arguments || {},
              done: !!tr,
              isError: tr?.isError || false,
              result: tr?.text || "",
            };
          });
        if (thinking || text || tools.length || m.errorMessage) {
          items.push({
            role: "assistant",
            thinking,
            text,
            tools,
            error: m.errorMessage || "",
            stopReason: m.stopReason,
            ts: m.timestamp,
          });
        }
      }
    }
    return {
      id: rec.id,
      title: rec.title,
      thinking: rec.thinking,
      isRunning: !!rec.agent.state.isStreaming,
      pendingConfirms: [...rec.pendingConfirms.values()].map((c) => ({
        confirm_id: c.id,
        tool_call_id: c.toolCallId,
        tool_name: c.toolName,
        args: c.args,
        summary: c.summary,
      })),
      items,
    };
  }
}
