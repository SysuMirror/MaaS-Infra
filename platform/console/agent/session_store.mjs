/**
 * Persistent session store, Pi Agent lifecycle, HITL confirmation gate,
 * safe context windowing, and unified chronological block transcript formatter.
 */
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

const CONTEXT_WINDOW_TOKENS = 131072;

function computeTranscriptMetrics(rawMessages, lastMetrics = null) {
  let latestUsage = null;
  if (Array.isArray(rawMessages)) {
    for (let i = rawMessages.length - 1; i >= 0; i--) {
      const m = rawMessages[i];
      if (m?.role === "assistant" && m.usage && ((m.usage.input || 0) + (m.usage.cacheRead || 0) + (m.usage.output || 0) > 0)) {
        latestUsage = m.usage;
        break;
      }
    }
  }
  const inputTokens = latestUsage?.input || 0;
  const cacheReadTokens = latestUsage?.cacheRead || 0;
  const outputTokens = latestUsage?.output || 0;
  const contextTokens = inputTokens + cacheReadTokens + outputTokens;
  const contextPct = Math.min(100, Number(((contextTokens * 100) / CONTEXT_WINDOW_TOKENS).toFixed(1)));
  return {
    tps: lastMetrics?.tps ?? null,
    live: !!lastMetrics?.live,
    contextTokens: contextTokens || lastMetrics?.contextTokens || 0,
    contextWindow: CONTEXT_WINDOW_TOKENS,
    contextPct: contextTokens ? contextPct : (lastMetrics?.contextPct || 0),
    inputTokens,
    cacheReadTokens,
    outputTokens: outputTokens || lastMetrics?.outputTokens || 0,
  };
}

/**
 * Sanitize & window message history before sending to Qwen:
 * 1. Replace aborted/errored assistant turns with a clean closed assistant marker so
 *    a previous toolResult never leaks into the next unrelated user prompt.
 * 2. Window to at most `maxMsgs` messages, ALWAYS starting on a `user` boundary so
 *    we never slice in the middle of a toolCall/toolResult pair (which triggers HTTP 400).
 */
export function sanitizeContextMessages(msgs, maxMsgs = CONTEXT_WINDOW_MSGS) {
  if (!Array.isArray(msgs) || !msgs.length) return [];

  const cleaned = [];
  for (let i = 0; i < msgs.length; i++) {
    const m = msgs[i];
    if (m.role === "assistant" && (m.stopReason === "aborted" || m.stopReason === "error")) {
      // Only keep a compact closed assistant stub if followed by another user turn,
      // preventing an earlier toolResult from confusing the next user turn.
      const hasFollowingUser = msgs.slice(i + 1).some((x) => x.role === "user");
      if (hasFollowingUser) {
        cleaned.push({
          ...m,
          stopReason: "stop",
          errorMessage: undefined,
          content: [{ type: "text", text: m.stopReason === "aborted" ? "[该轮回复已被管理员中止]" : "[该轮执行异常结束]" }],
        });
      }
      continue;
    }
    cleaned.push(m);
  }

  if (cleaned.length <= maxMsgs) return cleaned;

  let start = cleaned.length - maxMsgs;
  // Advance until we land on a clean `user` message boundary
  while (start < cleaned.length && cleaned[start]?.role !== "user") {
    start += 1;
  }
  if (start >= cleaned.length) {
    // Fallback: walk backwards to find the last user message
    start = cleaned.length - 1;
    while (start > 0 && cleaned[start]?.role !== "user") start -= 1;
  }
  return cleaned.slice(start);
}

/**
 * Convert raw Pi messages (plus optional in-flight live state) into a clean UI transcript
 * where each user prompt is followed by ONE cohesive assistant turn containing
 * chronological `blocks: [{ type: 'thinking'|'tool'|'text', ... }]`.
 */
export function buildTranscriptItems(rawMessages, liveState = null) {
  const raw = Array.isArray(rawMessages) ? rawMessages : [];
  const toolResults = new Map();
  for (const m of raw) {
    if (m.role === "toolResult" && m.toolCallId) {
      const txt = (m.content || []).map((c) => c.text || "").join("\n");
      toolResults.set(m.toolCallId, { text: txt.slice(0, 16000), isError: !!m.isError });
    }
  }

  const items = [];
  let curAssistant = null;

  for (const m of raw) {
    if (m.role === "user") {
      curAssistant = null;
      const blocks = Array.isArray(m.content) ? m.content : [];
      const rawText =
        typeof m.content === "string"
          ? m.content
          : blocks.filter((c) => c.type === "text").map((c) => c.text || "").join("\n");
      const images = blocks
        .filter((c) => c.type === "image" && c.data)
        .map((c) => ({ mimeType: c.mimeType || "image/png", data: c.data }));
      // Extract clean file attachment headers & @mention hints so user bubbles stay tidy
      const files = [];
      const mentions = [];
      let visibleText = rawText.replace(/\n*\[附件文件:\s*([^\]]+)\]\n```[\s\S]*?```/g, (_, fname) => {
        files.push({ name: fname.trim() });
        return "";
      });
      visibleText = visibleText.replace(/^\[引用对象:\s*([^\]]+)\]\n?/m, (_, mlist) => {
        for (const token of mlist.split(/[，,]\s*/)) {
          const t = token.trim();
          if (t) mentions.push(t);
        }
        return "";
      });
      visibleText = visibleText.replace(/^\[当前控制台页面:\s*[^\]]+\]\n?/, "").trim();
      items.push({
        id: `u-${m.timestamp || items.length}`,
        role: "user",
        text: visibleText,
        images,
        files,
        mentions,
        ts: m.timestamp || Date.now(),
      });
    } else if (m.role === "assistant") {
      const blocks = Array.isArray(m.content) ? m.content : [];
      const extracted = [];
      for (const b of blocks) {
        if (b.type === "thinking" && b.thinking && b.thinking.trim()) {
          extracted.push({ type: "thinking", text: b.thinking.trim(), streaming: false });
        } else if (b.type === "toolCall") {
          const tr = toolResults.get(b.id);
          const abortedNoResult = !tr && !liveState?.active;
          extracted.push({
            type: "tool",
            id: b.id,
            name: b.name,
            args: b.arguments || {},
            done: !!tr || abortedNoResult,
            aborted: abortedNoResult,
            isError: tr?.isError || false,
            result: tr?.text || "",
          });
        } else if (b.type === "text" && b.text && b.text.trim()) {
          extracted.push({ type: "text", text: b.text });
        }
      }

      const isAborted = m.stopReason === "aborted";
      const errMsg = !isAborted && m.stopReason === "error" ? (m.errorMessage || "模型响应异常") : "";
      if (!extracted.length && !errMsg && !isAborted) continue;

      if (!curAssistant) {
        curAssistant = {
          id: `a-${m.timestamp || items.length}`,
          role: "assistant",
          blocks: [],
          aborted: false,
          error: "",
          streaming: false,
          ts: m.timestamp || Date.now(),
        };
        items.push(curAssistant);
      }
      curAssistant.blocks.push(...extracted);
      if (isAborted) curAssistant.aborted = true;
      if (errMsg) curAssistant.error = errMsg;
    }
  }

  // Merge in-flight streaming blocks when reconnecting to an active run
  if (liveState?.active && liveState.blocks.length) {
    if (!curAssistant) {
      curAssistant = {
        id: `a-live-${liveState.startedAt}`,
        role: "assistant",
        blocks: [],
        aborted: false,
        error: "",
        streaming: true,
        ts: liveState.startedAt,
      };
      items.push(curAssistant);
    } else {
      curAssistant.streaming = true;
    }
    // Append only live blocks that haven't been flushed into agent.state.messages yet
    const existingToolIds = new Set(curAssistant.blocks.filter((b) => b.type === "tool").map((b) => b.id));
    for (const lb of liveState.blocks) {
      if (lb.type === "tool" && existingToolIds.has(lb.id)) {
        const match = curAssistant.blocks.find((b) => b.type === "tool" && b.id === lb.id);
        if (match && lb.done) {
          match.done = lb.done;
          match.isError = lb.isError;
          match.result = lb.result;
          match.durationMs = lb.durationMs;
        }
        continue;
      }
      curAssistant.blocks.push({ ...lb });
    }
  } else if (liveState?.active) {
    if (!curAssistant) {
      items.push({
        id: `a-live-${liveState.startedAt}`,
        role: "assistant",
        blocks: [],
        aborted: false,
        error: "",
        streaming: true,
        ts: liveState.startedAt,
      });
    } else {
      curAssistant.streaming = true;
    }
  }

  return items;
}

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
      toolTimers: new Map(),
      live: { active: false, startedAt: 0, blocks: [] },
      turnTiming: { startAt: 0, firstTokAt: 0, deltaChars: 0, lastEmitAt: 0 },
      lastMetrics: null,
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

    const ensureLiveBlock = (type) => {
      const last = rec.live.blocks[rec.live.blocks.length - 1];
      if (last && last.type === type && last.streaming) return last;
      const nb = { type, text: "", streaming: true, startedAt: Date.now() };
      rec.live.blocks.push(nb);
      return nb;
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
      transformContext: async (msgs) => sanitizeContextMessages(msgs, CONTEXT_WINDOW_MSGS),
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
                  rec.broadcast("confirm_resolved", { confirm_id: confirmId, approved: false, cancelled: true });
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
        rec.live = { active: true, startedAt: Date.now(), blocks: [] };
        rec.broadcast("status", { running: true });
      } else if (ev.type === "message_start" && ev.message?.role === "assistant") {
        // Fresh LLM turn within this run — close previous live text/thinking blocks
        for (const b of rec.live.blocks) {
          if (b.streaming) {
            b.streaming = false;
            if (b.startedAt && !b.durationMs) b.durationMs = Date.now() - b.startedAt;
          }
        }
        rec.turnTiming = { startAt: Date.now(), firstTokAt: 0, deltaChars: 0, lastEmitAt: 0 };
        rec.broadcast("turn_start", { ts: Date.now() });
      } else if (ev.type === "message_update") {
        const ame = ev.assistantMessageEvent;
        if (!ame) return;
        const trackLiveSpeed = (deltaStr) => {
          const now = Date.now();
          if (!rec.turnTiming.firstTokAt) rec.turnTiming.firstTokAt = now;
          rec.turnTiming.deltaChars += deltaStr.length;
          if (now - rec.turnTiming.lastEmitAt >= 260) {
            rec.turnTiming.lastEmitAt = now;
            const elapsedSec = Math.max(0.25, (now - rec.turnTiming.firstTokAt) / 1000);
            // Approximate CJK/English hybrid tokens (~1.6 chars/token) during live stream
            const estOut = Math.max(1, Math.round(rec.turnTiming.deltaChars / 1.6));
            const estTps = Number((estOut / elapsedSec).toFixed(1));
            const base = computeTranscriptMetrics(rec.agent.state.messages, rec.lastMetrics);
            rec.lastMetrics = {
              ...base,
              tps: estTps,
              live: true,
              outputTokens: estOut,
              contextTokens: Math.max(base.contextTokens, estOut),
              contextPct: Math.min(100, Number(((Math.max(base.contextTokens, estOut) * 100) / CONTEXT_WINDOW_TOKENS).toFixed(1))),
            };
            rec.broadcast("metrics", rec.lastMetrics);
          }
        };
        if (ame.type === "thinking_delta" && ame.delta) {
          const blk = ensureLiveBlock("thinking");
          blk.text += ame.delta;
          rec.broadcast("thinking_delta", { delta: ame.delta });
          trackLiveSpeed(ame.delta);
        } else if (ame.type === "text_delta" && ame.delta) {
          // Close any open thinking block when answer text begins
          for (const b of rec.live.blocks) {
            if (b.type === "thinking" && b.streaming) {
              b.streaming = false;
              b.durationMs = Date.now() - (b.startedAt || Date.now());
            }
          }
          const blk = ensureLiveBlock("text");
          blk.text += ame.delta;
          rec.broadcast("text_delta", { delta: ame.delta });
          trackLiveSpeed(ame.delta);
        }
      } else if (ev.type === "tool_execution_start") {
        for (const b of rec.live.blocks) {
          if (b.streaming) {
            b.streaming = false;
            if (b.startedAt && !b.durationMs) b.durationMs = Date.now() - b.startedAt;
          }
        }
        const now = Date.now();
        rec.toolTimers.set(ev.toolCallId, now);
        rec.live.blocks.push({
          type: "tool",
          id: ev.toolCallId,
          name: ev.toolName,
          args: ev.args || {},
          done: false,
          isError: false,
          result: "",
          startedAt: now,
        });
        rec.broadcast("tool_start", {
          tool_call_id: ev.toolCallId,
          tool_name: ev.toolName,
          args: ev.args || {},
        });
      } else if (ev.type === "tool_execution_end") {
        const started = rec.toolTimers.get(ev.toolCallId);
        rec.toolTimers.delete(ev.toolCallId);
        const durationMs = started ? Date.now() - started : undefined;
        const txt = (ev.result?.content || []).map((c) => c.text || "").join("\n");
        const lb = rec.live.blocks.find((b) => b.type === "tool" && b.id === ev.toolCallId);
        if (lb) {
          lb.done = true;
          lb.isError = !!ev.isError;
          lb.result = txt.slice(0, 16000);
          lb.durationMs = durationMs;
        }
        rec.broadcast("tool_end", {
          tool_call_id: ev.toolCallId,
          tool_name: ev.toolName,
          is_error: !!ev.isError,
          duration_ms: durationMs,
          preview: txt.slice(0, 16000),
        });
      } else if (ev.type === "message_end" && ev.message?.role === "assistant") {
        // Message is now persisted in agent.state.messages; reset live delta buffer for next turn
        rec.live.blocks = [];
        const usage = ev.message.usage || {};
        const outTok = usage.output || 0;
        const elapsedSec = Math.max(0.08, (Date.now() - (rec.turnTiming.firstTokAt || rec.turnTiming.startAt || Date.now())) / 1000);
        const exactTps = outTok > 0 ? Number((outTok / elapsedSec).toFixed(1)) : (rec.lastMetrics?.tps ?? null);
        const m = computeTranscriptMetrics([...(rec.agent.state.messages || []), ev.message], { tps: exactTps, live: false });
        rec.lastMetrics = m;
        rec.broadcast("metrics", m);
        if (ev.message.stopReason === "aborted") {
          rec.broadcast("aborted", { message: "已中止当前回复" });
        } else if (ev.message.stopReason === "error") {
          rec.broadcast("error", { message: ev.message.errorMessage || "模型响应出错" });
        }
        rec.updatedAt = new Date().toISOString();
        try { this.save(rec); } catch {}
      } else if (ev.type === "agent_end") {
        rec.live = { active: false, startedAt: 0, blocks: [] };
        rec.toolTimers.clear();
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
      for (const entry of rec.pendingConfirms.values()) {
        try { entry.resolve(false); } catch {}
      }
      try { rec.agent.abort(); } catch {}
      rec.broadcast("deleted", { id });
      for (const res of rec.sseClients) {
        try { res.end(); } catch {}
      }
      rec.sseClients.clear();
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
            messageCount: (d.messages || []).filter((m) => m.role === "user").length,
            isRunning: false,
            pendingConfirmCount: 0,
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
        messageCount: (rec.agent.state.messages || []).filter((m) => m.role === "user").length,
        isRunning: !!rec.agent.state.isStreaming,
        pendingConfirmCount: rec.pendingConfirms.size,
      });
    }
    return [...byId.values()]
      .sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")))
      .slice(0, 30);
  }

  formatTranscript(rec) {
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
      metrics: computeTranscriptMetrics(rec.agent.state.messages, rec.lastMetrics),
      items: buildTranscriptItems(rec.agent.state.messages, rec.live),
    };
  }
}
