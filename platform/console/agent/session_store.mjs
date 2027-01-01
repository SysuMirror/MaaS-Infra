/**
 * Persistent session store, Pi Agent lifecycle, HITL confirmation gate,
 * Queue (followUp) & Steer orchestration, Context Occupancy Breakdown,
 * /compact summarization, and unified chronological block transcript formatter.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { Agent } from "@mariozechner/pi-agent-core";
import {
  CONTEXT_WINDOW_MSGS,
  GUEST_ALLOWED_TOOLS,
  LLM_BASE_URL,
  MAX_GUEST_SESSIONS_TOTAL,
  MAX_SAVED_SESSIONS,
  MODEL_ID,
  SESSIONS_DIR,
  SYSTEM_PROMPT,
  SYSTEM_PROMPT_GUEST,
  makeQwenModel,
  readLlmApiKey,
} from "./config.mjs";
import { createOpsTools, describeConfirmation, requiresConfirmation } from "./tools.mjs";

export const CONTEXT_WINDOW_TOKENS = 131072;

// Token estimator calibrated to the gateway's window_guard config
// (platform/gateway/runtime/config.json: tok_per_char_cjk=1.05, tok_per_char_digit=1.05,
//  tok_per_char_other=0.7). The previous 0.72/0.28 heuristic under-counted mixed
// Chinese + JSON/tool-schema prompts by ~1.9x (guest system+tools read 1.6K instead of ~3K).
function estimateStrTokens(s) {
  if (!s) return 0;
  const str = String(s);
  let cjk = 0;
  let digit = 0;
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code > 0x2e7f) cjk += 1;
    else if (code >= 48 && code <= 57) digit += 1;
  }
  const other = str.length - cjk - digit;
  return Math.ceil(cjk * 1.05 + digit * 1.05 + other * 0.7);
}

function estimateMessageTokens(m) {
  const out = { user: 0, tools: 0, assistant: 0 };
  if (!m || typeof m !== "object") return out;
  if (m.role === "user") {
    if (typeof m.content === "string") {
      out.user += estimateStrTokens(m.content) + 4;
    } else if (Array.isArray(m.content)) {
      for (const b of m.content) {
        if (!b) continue;
        if (b.type === "text") out.user += estimateStrTokens(b.text);
        else if (b.type === "image") out.user += 768;
      }
      out.user += 4;
    }
  } else if (m.role === "toolResult") {
    const txt = (m.content || []).map((c) => c.text || "").join("\n");
    out.tools += estimateStrTokens(txt) + 8;
  } else if (m.role === "assistant") {
    const blocks = Array.isArray(m.content) ? m.content : [];
    for (const b of blocks) {
      if (!b) continue;
      if (b.type === "thinking") out.assistant += estimateStrTokens(b.thinking);
      else if (b.type === "text") out.assistant += estimateStrTokens(b.text);
      else if (b.type === "toolCall") out.tools += estimateStrTokens(b.name + JSON.stringify(b.arguments || {})) + 12;
    }
  }
  return out;
}

function staticPromptToolsTokens(role = "admin") {
  const prompt = role === "guest" ? SYSTEM_PROMPT_GUEST : SYSTEM_PROMPT;
  const tools = createOpsTools(role);
  const schemaText = JSON.stringify(
    tools.map((t) => ({ name: t.name, description: t.description, parameters: t.parameters }))
  );
  return estimateStrTokens(prompt) + estimateStrTokens(schemaText);
}

const STATIC_SYSTEM_TOOLS_TOKENS = {
  admin: staticPromptToolsTokens("admin"),
  guest: staticPromptToolsTokens("guest"),
};

/**
 * Compute detailed context occupancy breakdown across 4 real buckets + KV prefix cache stats.
 * Reconciles with exact server-reported `usage` whenever available.
 */
export function computeContextBreakdown(rawMessages, lastMetrics = null, role = "admin") {
  const msgs = Array.isArray(rawMessages) ? rawMessages : [];
  const activeMsgs = sanitizeContextMessages(msgs, CONTEXT_WINDOW_MSGS);

  let latestUsage = null;
  let usageIdx = -1;
  for (let i = 0; i < activeMsgs.length; i++) {
    const m = activeMsgs[i];
    if (m?.role !== "assistant" || !m.usage) continue;
    const u = m.usage;
    if ((u.input || 0) + (u.cacheRead || 0) + (u.output || 0) + (u.cacheWrite || 0) > 0) {
      latestUsage = u;
      usageIdx = i;
    }
  }

  // Messages covered by the latest exact usage vs. trailing messages added afterwards
  // (a new user turn, a tool result, or the in-flight assistant placeholder).
  let before = { user: 0, tools: 0, assistant: 0 };
  let tail = { user: 0, tools: 0, assistant: 0 };
  for (let i = 0; i < activeMsgs.length; i++) {
    const e = estimateMessageTokens(activeMsgs[i]);
    const dst = usageIdx >= 0 && i > usageIdx ? tail : before;
    dst.user += e.user;
    dst.tools += e.tools;
    dst.assistant += e.assistant;
  }

  const staticBase = role === "guest" ? STATIC_SYSTEM_TOOLS_TOKENS.guest : STATIC_SYSTEM_TOOLS_TOKENS.admin;
  const estSystem = msgs.length > 0 ? staticBase : 0;

  const inputTokens = latestUsage?.input || 0;
  const cacheReadTokens = latestUsage?.cacheRead || 0;
  const cacheWriteTokens = latestUsage?.cacheWrite || 0;
  const outputTokens = latestUsage?.output || 0;
  const exactBase = inputTokens + cacheReadTokens + outputTokens + cacheWriteTokens;
  const tailTotal = tail.user + tail.tools + tail.assistant;

  const estBeforeTotal = estSystem + before.user + before.tools + before.assistant;
  const estTotal = estSystem + before.user + before.tools + before.assistant + tailTotal;
  const scale = exactBase > 0 && estBeforeTotal > 0 ? exactBase / estBeforeTotal : 1;

  const contextTokens = exactBase > 0 ? exactBase + tailTotal : estTotal;
  const systemTokens = Math.round(estSystem * scale);
  const userTokens = Math.round(before.user * scale) + tail.user;
  const toolTokens = Math.round(before.tools * scale) + tail.tools;
  const assistantTokens = Math.max(0, contextTokens - systemTokens - userTokens - toolTokens);

  const contextPct = Math.min(100, Number(((contextTokens * 100) / CONTEXT_WINDOW_TOKENS).toFixed(1)));
  const promptTotal = inputTokens + cacheReadTokens + cacheWriteTokens;
  const cacheHitPct = promptTotal > 0 ? Math.round((cacheReadTokens * 100) / promptTotal) : null;
  const tokenSource = exactBase <= 0 ? "estimate" : tailTotal > 0 ? "usage_plus_estimate" : "usage";

  return {
    tps: lastMetrics?.tps ?? null,
    live: !!lastMetrics?.live,
    contextTokens,
    contextWindow: CONTEXT_WINDOW_TOKENS,
    contextPct,
    remainingTokens: Math.max(0, CONTEXT_WINDOW_TOKENS - contextTokens),
    inputTokens,
    cacheReadTokens,
    cacheHitPct,
    outputTokens: outputTokens || lastMetrics?.outputTokens || 0,
    tokenSource,
    estimated: tokenSource !== "usage",
    messageCount: msgs.length,
    activeMessageCount: activeMsgs.length,
    windowLimit: CONTEXT_WINDOW_MSGS,
    windowTrimmed: msgs.length > activeMsgs.length,
    breakdown: {
      system: systemTokens,
      user: userTokens,
      tools: toolTokens,
      assistant: assistantTokens,
    },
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
  while (start < cleaned.length && cleaned[start]?.role !== "user") {
    start += 1;
  }
  if (start >= cleaned.length) {
    start = cleaned.length - 1;
    while (start > 0 && cleaned[start]?.role !== "user") start -= 1;
  }
  return cleaned.slice(start);
}

export function extractUserBubbleMeta(content) {
  const blocks = Array.isArray(content) ? content : [];
  const rawText =
    typeof content === "string"
      ? content
      : blocks.filter((c) => c.type === "text").map((c) => c.text || "").join("\n");
  const images = blocks
    .filter((c) => c.type === "image" && c.data)
    .map((c) => ({ mimeType: c.mimeType || "image/png", data: c.data }));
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
  return { text: visibleText, images, files, mentions };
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
      const meta = extractUserBubbleMeta(m.content);
      items.push({
        id: `u-${m.timestamp || items.length}`,
        role: "user",
        text: meta.text,
        images: meta.images,
        files: meta.files,
        mentions: meta.mentions,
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

const VALID_THINK_LEVELS = new Set(["off", "low", "medium", "high"]);

export function normalizeThinkingLevel(level, boolFallback = true) {
  if (typeof level === "string" && VALID_THINK_LEVELS.has(level)) return level;
  if (typeof level === "boolean") return level ? "low" : "off";
  return boolFallback ? "low" : "off";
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
      role: rec.role || "admin",
      owner: rec.owner || "admin",
      title: rec.title,
      createdAt: rec.createdAt,
      updatedAt: rec.updatedAt,
      thinking: rec.thinkingLevel !== "off",
      thinkingLevel: rec.thinkingLevel,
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
      const adminFiles = [];
      const guestFiles = [];
      for (const f of fs.readdirSync(this.dir)) {
        if (!f.endsWith(".json")) continue;
        const fp = path.join(this.dir, f);
        const mtime = fs.statSync(fp).mtimeMs;
        if (f.startsWith("guest-")) guestFiles.push({ f, fp, mtime });
        else adminFiles.push({ f, fp, mtime });
      }
      adminFiles.sort((a, b) => b.mtime - a.mtime);
      guestFiles.sort((a, b) => b.mtime - a.mtime);
      for (const old of [...adminFiles.slice(MAX_SAVED_SESSIONS), ...guestFiles.slice(MAX_GUEST_SESSIONS_TOTAL)]) {
        const sid = old.f.slice(0, -5);
        if (!this.sessions.get(sid)?.agent?.state?.isStreaming) {
          fs.unlinkSync(old.fp);
          this.sessions.delete(sid);
        }
      }
    } catch {}
  }

  publicQueueView(rec) {
    return (rec.queuedItems || []).map((q) => ({
      id: q.id,
      mode: q.mode,
      text: q.visibleText,
      mentions: q.mentions || [],
      fileCount: (q.files || []).length,
      imageCount: q.imageCount || 0,
      ts: q.ts,
    }));
  }

  syncQueues(rec) {
    rec.agent.clearAllQueues();
    for (const q of rec.queuedItems) {
      const msg = { role: "user", content: q.parts, timestamp: q.ts };
      if (q.mode === "steer") rec.agent.steer(msg);
      else rec.agent.followUp(msg);
    }
    rec.broadcast("queue_update", { items: this.publicQueueView(rec) });
  }

  enqueue(rec, { mode = "followup", parts, ts = Date.now() }) {
    const safeMode = mode === "steer" ? "steer" : "followup";
    const meta = extractUserBubbleMeta(parts);
    const entry = {
      id: `q-${crypto.randomBytes(3).toString("hex")}`,
      mode: safeMode,
      parts,
      visibleText: meta.text,
      mentions: meta.mentions,
      files: meta.files,
      imageCount: meta.images.length,
      images: meta.images,
      ts,
    };
    rec.queuedItems.push(entry);
    this.syncQueues(rec);
    return entry;
  }

  promoteQueued(rec, qid) {
    const idx = rec.queuedItems.findIndex((q) => q.id === qid);
    if (idx < 0) return false;
    rec.queuedItems[idx].mode = "steer";
    // Move promoted steer item ahead of followup items
    const [item] = rec.queuedItems.splice(idx, 1);
    const firstFollowIdx = rec.queuedItems.findIndex((q) => q.mode === "followup");
    if (firstFollowIdx < 0) rec.queuedItems.push(item);
    else rec.queuedItems.splice(firstFollowIdx, 0, item);
    this.syncQueues(rec);
    return true;
  }

  removeQueued(rec, qid) {
    const before = rec.queuedItems.length;
    rec.queuedItems = rec.queuedItems.filter((q) => q.id !== qid);
    if (rec.queuedItems.length === before) return false;
    this.syncQueues(rec);
    return true;
  }

  requestConfirm(rec, toolCallId, toolName, args, summary, signal) {
    const confirmId = `cfm-${crypto.randomBytes(4).toString("hex")}`;
    return new Promise((resolve) => {
      const entry = {
        id: confirmId,
        toolCallId,
        toolName,
        args,
        summary,
        resolve: (approved) => {
          rec.pendingConfirms.delete(confirmId);
          rec.broadcast("confirm_resolved", { confirm_id: confirmId, approved });
          resolve(!!approved);
        },
      };
      rec.pendingConfirms.set(confirmId, entry);
      rec.broadcast("confirm_request", {
        confirm_id: confirmId,
        tool_call_id: toolCallId,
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
              resolve(false);
            }
          },
          { once: true }
        );
      }
    });
  }

  dispatchUiAction(rec, op, args, signal) {
    const run = async () => {
      if (signal?.aborted) return { ok: false, error: "任务已取消" };
      if (rec.uiAbortedByUser) return { ok: false, abortedByUser: true, error: "用户已接管页面控制权" };
      if (!rec.sseClients || rec.sseClients.size === 0) {
        return { ok: false, error: "当前没有活跃的 /infra 浏览器窗口连接，请直接改用后端只读工具查询。" };
      }
      if (!rec.uiTakeoverActive && op !== "clear_highlight") {
        rec.uiTakeoverActive = true;
        rec.broadcast("ui_takeover", { active: true });
      }
      const callId = `ui-${crypto.randomBytes(5).toString("hex")}`;
      return await new Promise((resolve) => {
        let settled = false;
        const finish = (payload) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          rec.pendingUiActions.delete(callId);
          if (signal) signal.removeEventListener("abort", onAbort);
          resolve(payload);
        };
        const onAbort = () => finish({ ok: false, error: "任务已取消" });
        const timer = setTimeout(() => finish({ ok: false, error: "页面响应超时（22s），请确认控制台标签页处于打开状态" }), 22000);
        if (signal) signal.addEventListener("abort", onAbort, { once: true });
        rec.pendingUiActions.set(callId, { id: callId, op, args, resolve: finish });
        rec.broadcast("ui_action", {
          call_id: callId,
          session_id: rec.id,
          op,
          args,
        });
      });
    };
    const next = rec.uiQueue.then(run, run);
    rec.uiQueue = next.catch(() => {});
    return next;
  }

  resolveUiAction(rec, callId, payload) {
    const entry = rec.pendingUiActions.get(String(callId || ""));
    if (!entry) return false;
    entry.resolve(payload || { ok: false, error: "空回传" });
    return true;
  }

  cancelAllUiActions(rec, reason = "已取消", abortedByUser = false) {
    for (const entry of rec.pendingUiActions.values()) {
      try {
        entry.resolve({ ok: false, abortedByUser, error: reason });
      } catch {}
    }
    rec.pendingUiActions.clear();
  }

  userTakeover(rec) {
    rec.uiAbortedByUser = true;
    rec.uiTakeoverActive = false;
    this.cancelAllUiActions(rec, "用户手动接管页面控制权", true);
    for (const entry of rec.pendingConfirms.values()) {
      if (entry.toolName === "ui_click") {
        try { entry.resolve(false); } catch {}
      }
    }
    rec.broadcast("ui_takeover", { active: false, reason: "user_takeover" });
  }

  clearQueued(rec) {
    rec.queuedItems = [];
    this.syncQueues(rec);
  }

  create(id = null, initial = null) {
    const role = initial?.role === "guest" ? "guest" : "admin";
    const owner = role === "admin" ? "admin" : String(initial?.owner || "guest:anon").slice(0, 80);
    const prefix = role === "guest" ? "guest" : "ops";
    const sid = id || `${prefix}-${Date.now().toString(36)}-${crypto.randomBytes(3).toString("hex")}`;
    const thinkingLevel = normalizeThinkingLevel(initial?.thinkingLevel ?? initial?.thinking, true);
    const rec = {
      id: sid,
      role,
      owner,
      title: initial?.title || (role === "guest" ? "访客只读会话" : "新运维会话"),
      createdAt: initial?.createdAt || new Date().toISOString(),
      updatedAt: initial?.updatedAt || new Date().toISOString(),
      thinking: thinkingLevel !== "off",
      thinkingLevel,
      sseClients: new Set(),
      pendingConfirms: new Map(),
      pendingUiActions: new Map(),
      uiQueue: Promise.resolve(),
      uiTakeoverActive: false,
      uiAbortedByUser: false,
      queuedItems: [],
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
      steeringMode: "one-at-a-time",
      followUpMode: "one-at-a-time",
      initialState: {
        systemPrompt: role === "guest" ? SYSTEM_PROMPT_GUEST : SYSTEM_PROMPT,
        model: makeQwenModel(),
        thinkingLevel,
        tools: createOpsTools(role, {
          dispatchUi: (op, args, signal) => this.dispatchUiAction(rec, op, args, signal),
          requestConfirm: (toolCallId, toolName, args, summary, signal) =>
            this.requestConfirm(rec, toolCallId, toolName, args, summary, signal),
        }),
        messages: Array.isArray(initial?.messages) ? initial.messages : [],
      },
      getApiKey: () => readLlmApiKey(),
      transformContext: async (msgs) => sanitizeContextMessages(msgs, CONTEXT_WINDOW_MSGS),
      beforeToolCall: async (ctx, signal) => {
        const toolName = ctx.toolCall.name;
        const args = ctx.args || {};
        // Defense-in-depth RBAC lock: guest sessions can NEVER run any non-whitelist tool
        if (rec.role !== "admin" && !GUEST_ALLOWED_TOOLS.has(toolName)) {
          return {
            block: true,
            reason: "当前为访客只读模式，仅允许查询公开脱敏指标；该操作需要管理员权限。",
          };
        }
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
        rec.uiAbortedByUser = false;
        rec.live = { active: true, startedAt: Date.now(), blocks: [] };
        rec.broadcast("status", { running: true });
      } else if (ev.type === "message_start" && ev.message?.role === "user") {
        // Check if this user message came from our Queue (followUp) or Steer queue
        const qIdx = rec.queuedItems.findIndex((q) => q.ts === ev.message.timestamp);
        if (qIdx >= 0) {
          const [consumed] = rec.queuedItems.splice(qIdx, 1);
          rec.broadcast("queue_update", { items: this.publicQueueView(rec) });
          rec.broadcast("queued_started", {
            id: consumed.id,
            mode: consumed.mode,
            text: consumed.visibleText,
            mentions: consumed.mentions,
            files: consumed.files,
            images: consumed.images,
            ts: consumed.ts,
          });
        }
      } else if (ev.type === "message_start" && ev.message?.role === "assistant") {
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
            const estOut = Math.max(1, Math.round(rec.turnTiming.deltaChars / 1.6));
            const estTps = Number((estOut / elapsedSec).toFixed(1));
            const base = computeContextBreakdown(rec.agent.state.messages, rec.lastMetrics, rec.role);
            rec.lastMetrics = {
              ...base,
              tps: estTps,
              live: true,
              outputTokens: estOut,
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
        rec.live.blocks = [];
        const usage = ev.message.usage || {};
        const outTok = usage.output || 0;
        const elapsedSec = Math.max(0.08, (Date.now() - (rec.turnTiming.firstTokAt || rec.turnTiming.startAt || Date.now())) / 1000);
        const exactTps = outTok > 0 ? Number((outTok / elapsedSec).toFixed(1)) : (rec.lastMetrics?.tps ?? null);
        const stateMsgs = Array.isArray(rec.agent.state.messages) ? rec.agent.state.messages : [];
        const lastMsg = stateMsgs[stateMsgs.length - 1];
        // pi-agent-core already appends the assistant message to state.messages before
        // emitting message_end; only append when it is missing (avoid double counting).
        const alreadyIncluded =
          lastMsg === ev.message ||
          (lastMsg && lastMsg.role === ev.message?.role && lastMsg.timestamp === ev.message?.timestamp);
        const msgsForMetrics = alreadyIncluded ? stateMsgs : [...stateMsgs, ev.message];
        const m = computeContextBreakdown(msgsForMetrics, { tps: exactTps, live: false }, rec.role);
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
        if (rec.uiTakeoverActive) {
          rec.uiTakeoverActive = false;
          rec.broadcast("ui_takeover", { active: false, reason: "agent_end" });
        }
        this.cancelAllUiActions(rec, "任务已结束");
        rec.live = { active: false, startedAt: 0, blocks: [] };
        rec.toolTimers.clear();
        if (rec.queuedItems.length && !rec.agent.hasQueuedMessages()) {
          rec.queuedItems = [];
          rec.broadcast("queue_update", { items: [] });
        }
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

  /** Summarize older turns with Qwen4 to free context tokens while preserving recent turns. */
  async compact(rec) {
    if (rec.agent.state.isStreaming) {
      throw new Error("当前会话正在运行中，请等本轮结束或中止后再压缩上下文");
    }
    const msgs = rec.agent.state.messages || [];
    const userIndices = [];
    for (let i = 0; i < msgs.length; i++) {
      if (msgs[i].role === "user") userIndices.push(i);
    }
    if (userIndices.length < 2) {
      throw new Error("当前对话轮数较少，无需压缩");
    }

    const beforeMetrics = computeContextBreakdown(msgs, rec.lastMetrics, rec.role);
    // Keep the most recent user turn intact; summarize everything before it
    const splitIdx = userIndices[userIndices.length - 1];
    const older = msgs.slice(0, splitIdx);
    const tail = msgs.slice(splitIdx);

    const digestLines = [];
    for (const m of older) {
      if (m.role === "user") {
        const meta = extractUserBubbleMeta(m.content);
        digestLines.push(`[用户] ${meta.text.slice(0, 600)}`);
      } else if (m.role === "assistant") {
        const txt = (m.content || []).filter((b) => b.type === "text").map((b) => b.text).join("\n").trim();
        const tcs = (m.content || []).filter((b) => b.type === "toolCall").map((b) => `${b.name}(${JSON.stringify(b.arguments || {})})`);
        if (tcs.length) digestLines.push(`[工具调用] ${tcs.join(", ")}`);
        if (txt) digestLines.push(`[助手] ${txt.slice(0, 1200)}`);
      } else if (m.role === "toolResult") {
        const txt = (m.content || []).map((c) => c.text || "").join("\n").slice(0, 400);
        digestLines.push(`[工具返回 ${m.toolName || ""}] ${txt}`);
      }
    }

    const rawDigest = digestLines.join("\n").slice(0, 28000);
    const apiKey = readLlmApiKey();
    const res = await fetch(`${LLM_BASE_URL}/chat/completions`, {
      method: "POST",
      signal: AbortSignal.timeout(45000),
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: MODEL_ID,
        max_tokens: 1024,
        temperature: 0.2,
        chat_template_kwargs: { enable_thinking: false },
        messages: [
          {
            role: "system",
            content:
              "你是运维会话上下文压缩器。请将历史排障记录提炼为简洁、高密度的中文结构化检查点（保留关键指标数值、GPU/服务/节点名、已确认结论、已执行或被拒操作、待处理项），不要编造，控制在 400 字以内。",
          },
          { role: "user", content: rawDigest },
        ],
      }),
    });
    if (!res.ok) throw new Error(`摘要模型返回 HTTP ${res.status}`);
    const data = await res.json();
    const summary = String(data?.choices?.[0]?.message?.content || "").trim();
    if (!summary) throw new Error("摘要生成为空");

    const now = Date.now();
    // Strip stale pre-compaction usage on preserved tail assistant messages so
    // post-compaction context breakdown reflects the actually compacted history
    // immediately (until the next LLM turn provides fresh server usage).
    const cleanTail = tail.map((m) =>
      m.role === "assistant"
        ? {
            ...m,
            usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
          }
        : m
    );
    const compacted = [
      {
        role: "user",
        content: [{ type: "text", text: "【已压缩历史上下文摘要】" }],
        timestamp: now - 2,
      },
      {
        role: "assistant",
        content: [{ type: "text", text: `**历史排障上下文摘要**\n\n${summary}` }],
        api: "openai-completions",
        provider: "sysumirror-qwen",
        model: MODEL_ID,
        usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
        stopReason: "stop",
        timestamp: now - 1,
      },
      ...cleanTail,
    ];

    rec.agent.state.messages = compacted;
    rec.updatedAt = new Date().toISOString();
    rec.lastMetrics = computeContextBreakdown(compacted, { tps: rec.lastMetrics?.tps ?? null, live: false }, rec.role);
    this.save(rec);
    const afterMetrics = rec.lastMetrics;
    const savedPct =
      beforeMetrics.contextTokens > 0
        ? Math.max(0, Math.round(((beforeMetrics.contextTokens - afterMetrics.contextTokens) * 100) / beforeMetrics.contextTokens))
        : 0;
    return {
      beforeTokens: beforeMetrics.contextTokens,
      afterTokens: afterMetrics.contextTokens,
      savedPct,
      summary,
      transcript: this.formatTranscript(rec),
    };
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

  /** Scope-checked lookup: ensures guests can NEVER read or mutate admin or other-guest sessions. */
  getForScope(id, scope = { role: "admin", owner: "admin" }) {
    const rec = this.get(id);
    if (!rec) return { status: 404, rec: null };
    const wantRole = scope?.role === "guest" ? "guest" : "admin";
    const wantOwner = wantRole === "admin" ? "admin" : String(scope?.owner || "guest:anon");
    if (rec.role !== wantRole || rec.owner !== wantOwner) {
      return { status: 403, rec: null };
    }
    return { status: 200, rec };
  }

  remove(id) {
    const rec = this.sessions.get(id);
    if (rec) {
      for (const entry of rec.pendingConfirms.values()) {
        try { entry.resolve(false); } catch {}
      }
      rec.queuedItems = [];
      try { rec.agent.clearAllQueues(); } catch {}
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

  list(scope = { role: "admin", owner: "admin" }) {
    const wantRole = scope?.role === "guest" ? "guest" : "admin";
    const wantOwner = wantRole === "admin" ? "admin" : String(scope?.owner || "guest:anon");
    const byId = new Map();
    for (const fn of fs.readdirSync(this.dir)) {
      if (!fn.endsWith(".json")) continue;
      try {
        const d = JSON.parse(fs.readFileSync(path.join(this.dir, fn), "utf-8"));
        const dRole = d?.role === "guest" ? "guest" : "admin";
        const dOwner = dRole === "admin" ? "admin" : String(d?.owner || "");
        if (d?.id && dRole === wantRole && dOwner === wantOwner) {
          byId.set(d.id, {
            id: d.id,
            role: dRole,
            title: d.title || (dRole === "guest" ? "访客只读会话" : "运维会话"),
            createdAt: d.createdAt,
            updatedAt: d.updatedAt,
            thinking: d.thinking ?? true,
            thinkingLevel: normalizeThinkingLevel(d.thinkingLevel ?? d.thinking, true),
            messageCount: (d.messages || []).filter((m) => m.role === "user").length,
            isRunning: false,
            pendingConfirmCount: 0,
            queuedCount: 0,
          });
        }
      } catch {}
    }
    for (const [id, rec] of this.sessions.entries()) {
      if (rec.role !== wantRole || rec.owner !== wantOwner) continue;
      byId.set(id, {
        id,
        role: rec.role,
        title: rec.title,
        createdAt: rec.createdAt,
        updatedAt: rec.updatedAt,
        thinking: rec.thinkingLevel !== "off",
        thinkingLevel: rec.thinkingLevel,
        messageCount: (rec.agent.state.messages || []).filter((m) => m.role === "user").length,
        isRunning: !!rec.agent.state.isStreaming,
        pendingConfirmCount: rec.pendingConfirms.size,
        queuedCount: rec.queuedItems.length,
      });
    }
    const maxItems = wantRole === "guest" ? 12 : 30;
    return [...byId.values()]
      .sort((a, b) => String(b.updatedAt || "").localeCompare(String(a.updatedAt || "")))
      .slice(0, maxItems);
  }

  formatTranscript(rec) {
    return {
      id: rec.id,
      role: rec.role || "admin",
      title: rec.title,
      thinking: rec.thinkingLevel !== "off",
      thinkingLevel: rec.thinkingLevel,
      isRunning: !!rec.agent.state.isStreaming,
      queuedItems: this.publicQueueView(rec),
      pendingConfirms: [...rec.pendingConfirms.values()].map((c) => ({
        confirm_id: c.id,
        tool_call_id: c.toolCallId,
        tool_name: c.toolName,
        args: c.args,
        summary: c.summary,
      })),
      metrics: computeContextBreakdown(rec.agent.state.messages, rec.lastMetrics, rec.role),
      items: buildTranscriptItems(rec.agent.state.messages, rec.live),
    };
  }
}
