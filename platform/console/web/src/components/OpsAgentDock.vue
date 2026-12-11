<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { showToast, store, toggleAgentCenter } from "../stores/console";
import { renderMarkdown } from "../utils/markdown";
import { formatArgChips, formatConfirmMeta, summarizeToolOutput } from "../utils/formatters";
import GlassSwitch from "./ui/GlassSwitch.vue";
import Icon from "./ui/Icon.vue";

const sessions = ref([]);
const currentId = ref("");
const items = ref([]);
const pendingConfirms = ref([]);
const inputText = ref("");
const thinkingOn = ref(true);
const streaming = ref(false);
const wide = ref(false);
const showSessions = ref(false);
const userScrolledUp = ref(false);
const bodyEl = ref(null);
const inputRef = ref(null);
const nowTick = ref(Date.now());

let streamAbort = null; // Aborts ONLY the local browser fetch reader on session switch/unmount
let scrollRaf = 0;
let tickTimer = null;

const toolLabels = {
  get_cluster_overview: "集群总览",
  get_gpu_detail: "显卡与进程详情",
  get_infer_analytics: "推理统计分析",
  search_infer_requests: "检索推理记录",
  get_routing_health: "路由与节点探测",
  read_log: "读取实时日志",
  get_storage_status: "磁盘存储状态",
  read_project_file: "读取项目文件",
  run_readonly_cmd: "只读系统诊断",
  run_diagnostic_probe: "在线巡检",
  manage_service: "服务启停控制",
  manage_gpu: "GPU 调度",
  cleanup_storage: "清理临时存储",
};

const routePrompts = {
  overview: [
    "全面体检当前集群状态、告警和 GPU 利用率",
    "查看 3 张 4090D 的显存占用和具体进程归属",
    "分析近 24h 推理延迟分位（P50/P95/P99）和异常请求",
    "排查当前离线节点并检查相关错误日志",
  ],
  gpu: [
    "详细分析当前 3 张 4090D 与 Spark 的显存构成和进程归属",
    "预检将 LLM 切换为双卡 [0, 1] 或释放 GPU 1 的影响（dry_run）",
    "查看当前显卡温度、功耗、时钟与是否有邻 Pod 抢占",
  ],
  infer: [
    "分析近 24h 推理延迟分位（P50/P95/P99）和 KV 缓存命中率",
    "查一下最近失败/超时的异常推理请求并定位原因",
    "触发一次文本 3 题在线探活检查服务质量",
  ],
  services: [
    "检查所有 Supervisord 托管进程和 6 个下游节点的健康状态",
    "运行一次 20/20 接口契约门禁巡检",
    "排查当前离线节点或隧道异常的原因",
  ],
  governance: [
    "检查磁盘、/tmp 与视觉缓存占用，评估是否需要清理",
    "查看当前网关并发、流控配置与告警状态",
    "检查最近的运维审计和系统负载",
  ],
  logs: [
    "扫描 strata-llm 和 rag-proxy-err 最近日志中的报错与异常",
    "查看 health-watchdog 和 tts-tunnel-err 最近日志",
    "检查 infra-agent 自身运行日志是否有异常",
  ],
};

const quickPrompts = computed(() => routePrompts[store.route] || routePrompts.overview);

const currentTitle = computed(() => {
  if (!currentId.value) return "Pi 运维 Agent";
  const hit = sessions.value.find((s) => s.id === currentId.value);
  return hit?.title || "新运维会话";
});

const anyRunning = computed(() => streaming.value || sessions.value.some((s) => s.isRunning));
const totalPendingConfirms = computed(
  () => pendingConfirms.value.length || sessions.value.reduce((acc, s) => acc + (s.pendingConfirmCount || 0), 0)
);

function fmtLocalTime(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    return `${mm}-${dd} ${hh}:${mi}`;
  } catch {
    return "";
  }
}

function fmtDur(ms) {
  if (ms == null || ms < 0) return "";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
}

function toolHint(t) {
  const a = t?.args || {};
  if (t.name === "read_log" && a.source) return a.q ? `${a.source} · ${a.q}` : a.source;
  if (t.name === "get_infer_analytics" && a.range) return a.range;
  if (t.name === "search_infer_requests") return a.request_id || (a.errors_only ? "仅异常" : a.q || a.model || "");
  if (t.name === "read_project_file" && a.rel_path) return a.rel_path;
  if (t.name === "run_readonly_cmd" && a.preset) return a.preset;
  if (t.name === "run_diagnostic_probe" && a.kind) return a.kind;
  if (t.name === "manage_service" && a.name) return `${a.action} ${a.name}`;
  if (t.name === "manage_gpu" && a.operation) return `${a.operation}${a.dry_run !== false ? " (预检)" : ""}`;
  if (t.name === "cleanup_storage" && a.target) return a.target;
  return "";
}

function thinkingTail(text) {
  const s = String(text || "").trim().replace(/\s+/g, " ");
  return s.length > 72 ? "…" + s.slice(-72) : s;
}

function extractAnswerText(m) {
  return (m.blocks || [])
    .filter((b) => b.type === "text" && b.text)
    .map((b) => b.text)
    .join("\n\n")
    .trim();
}

function scheduleScroll(force = false) {
  if (!force && userScrolledUp.value) return;
  if (scrollRaf) return;
  scrollRaf = requestAnimationFrame(() => {
    scrollRaf = 0;
    const el = bodyEl.value;
    if (!el) return;
    if (force || !userScrolledUp.value) {
      el.scrollTop = el.scrollHeight;
      if (force) userScrolledUp.value = false;
    }
  });
}

function onBodyScroll() {
  const el = bodyEl.value;
  if (!el) return;
  const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
  userScrolledUp.value = dist > 72;
}

function onBodyClick(e) {
  // Delegated copy handler for Markdown fenced code blocks
  const btn = e.target?.closest?.("[data-copy-code]");
  if (btn) {
    const code = btn.closest(".md-codeblock")?.querySelector("pre code")?.textContent || "";
    if (code) {
      navigator.clipboard
        ?.writeText(code)
        .then(() => {
          const orig = btn.textContent;
          btn.textContent = "已复制";
          setTimeout(() => (btn.textContent = orig), 1400);
        })
        .catch(() => showToast("复制失败"));
    }
  }
}

function autoResizeInput() {
  const el = inputRef.value;
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(130, Math.max(44, el.scrollHeight))}px`;
}

function focusInput() {
  nextTick(() => {
    inputRef.value?.focus();
    autoResizeInput();
  });
}

function detachLocalStream() {
  if (streamAbort) {
    try {
      streamAbort.abort();
    } catch {}
    streamAbort = null;
  }
}

function hydrateItems(rawItems) {
  return (rawItems || []).map((it) => {
    if (it.role !== "assistant") return { ...it };
    return {
      ...it,
      blocks: (it.blocks || []).map((b) => ({
        ...b,
        _open: false,
      })),
    };
  });
}

function findOrCreateActiveAssistant() {
  const last = items.value[items.value.length - 1];
  if (last && last.role === "assistant") return last;
  const fresh = {
    id: `a-${Date.now()}`,
    role: "assistant",
    blocks: [],
    aborted: false,
    error: "",
    streaming: true,
    ts: Date.now(),
  };
  items.value.push(fresh);
  return fresh;
}

function closeOpenBlocks(assistantMsg, markAbortedTools = false) {
  for (const b of assistantMsg.blocks) {
    if (b.streaming) {
      b.streaming = false;
      if (b.startedAt && !b.durationMs) b.durationMs = Date.now() - b.startedAt;
    }
    if (markAbortedTools && b.type === "tool" && !b.done) {
      b.done = true;
      b.aborted = true;
    }
  }
}

function toolStatusLabel(blk) {
  if (!blk.done) return `调用中 ${fmtDur(nowTick.value - (blk.startedAt || nowTick.value))}`;
  if (blk.aborted) return "已中止";
  if (blk.isError && String(blk.result || "").includes("管理员拒绝")) return "已拒绝";
  const base = blk.isError ? "失败" : "完成";
  return blk.durationMs ? `${base} · ${fmtDur(blk.durationMs)}` : base;
}

function toolDotClass(blk) {
  if (!blk.done) return "warn ap-dot-pulse";
  if (blk.aborted) return "muted-dot";
  if (blk.isError && String(blk.result || "").includes("管理员拒绝")) return "warn";
  return blk.isError ? "err" : "ok";
}

async function consumeSseStream(res, sid) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "";
  let curEvent = "";
  let receivedTerminal = false;

  const handleEvt = (evt, data) => {
    // Strict session guard: never mutate UI if user switched to another session!
    if (currentId.value !== sid) return;

    if (evt === "snapshot") {
      items.value = hydrateItems(data.items);
      pendingConfirms.value = data.pendingConfirms || [];
      thinkingOn.value = data.thinking ?? thinkingOn.value;
      streaming.value = !!data.isRunning;
      scheduleScroll(true);
      return;
    }

    if (evt === "session") {
      const hit = sessions.value.find((s) => s.id === data.id);
      if (hit && data.title) hit.title = data.title;
      return;
    }

    if (evt === "steer_injected") {
      // Close the previous assistant message cleanly and insert the steer bubble,
      // then subsequent tokens will start a brand-new assistant bubble AFTER it!
      const prev = items.value[items.value.length - 1];
      if (prev && prev.role === "assistant") {
        closeOpenBlocks(prev);
        prev.streaming = false;
      }
      // Avoid duplicating if optimistic bubble already exists with same timestamp/text
      const tail = items.value[items.value.length - 1];
      if (!(tail && tail.role === "user" && tail._steer && tail.text === data.text)) {
        items.value.push({
          id: `u-steer-${data.ts || Date.now()}`,
          role: "user",
          text: data.text,
          _steer: true,
          ts: data.ts || Date.now(),
        });
      }
      items.value.push({
        id: `a-steer-${Date.now()}`,
        role: "assistant",
        blocks: [],
        aborted: false,
        error: "",
        streaming: true,
        ts: Date.now(),
      });
      scheduleScroll();
      return;
    }

    if (evt === "turn_start") {
      const target = findOrCreateActiveAssistant();
      closeOpenBlocks(target);
      target.streaming = true;
      return;
    }

    if (evt === "thinking_delta") {
      const target = findOrCreateActiveAssistant();
      target.streaming = true;
      let last = target.blocks[target.blocks.length - 1];
      if (!last || last.type !== "thinking" || !last.streaming) {
        closeOpenBlocks(target);
        last = { type: "thinking", text: "", streaming: true, startedAt: Date.now(), _open: false };
        target.blocks.push(last);
      }
      last.text += data.delta || "";
      scheduleScroll();
      return;
    }

    if (evt === "text_delta") {
      const target = findOrCreateActiveAssistant();
      target.streaming = true;
      let last = target.blocks[target.blocks.length - 1];
      if (!last || last.type !== "text" || !last.streaming) {
        closeOpenBlocks(target);
        last = { type: "text", text: "", streaming: true, startedAt: Date.now() };
        target.blocks.push(last);
      }
      last.text += data.delta || "";
      scheduleScroll();
      return;
    }

    if (evt === "tool_start") {
      const target = findOrCreateActiveAssistant();
      closeOpenBlocks(target);
      target.streaming = true;
      if (!target.blocks.some((b) => b.type === "tool" && b.id === data.tool_call_id)) {
        target.blocks.push({
          type: "tool",
          id: data.tool_call_id,
          name: data.tool_name,
          args: data.args || {},
          done: false,
          isError: false,
          result: "",
          startedAt: Date.now(),
          _open: false,
        });
      }
      scheduleScroll();
      return;
    }

    if (evt === "tool_end") {
      const target = findOrCreateActiveAssistant();
      const tc = [...target.blocks].reverse().find((b) => b.type === "tool" && b.id === data.tool_call_id);
      if (tc) {
        tc.done = true;
        tc.isError = !!data.is_error;
        tc.result = data.preview || "";
        tc.durationMs = data.duration_ms ?? (tc.startedAt ? Date.now() - tc.startedAt : undefined);
      }
      scheduleScroll();
      return;
    }

    if (evt === "confirm_request") {
      if (!pendingConfirms.value.some((c) => c.confirm_id === data.confirm_id)) {
        pendingConfirms.value.push(data);
      }
      scheduleScroll(true);
      return;
    }

    if (evt === "confirm_resolved") {
      pendingConfirms.value = pendingConfirms.value.filter((c) => c.confirm_id !== data.confirm_id);
      return;
    }

    if (evt === "aborted") {
      receivedTerminal = true;
      const target = findOrCreateActiveAssistant();
      closeOpenBlocks(target, true);
      target.aborted = true;
      target.streaming = false;
      streaming.value = false;
      return;
    }

    if (evt === "error") {
      receivedTerminal = true;
      const target = findOrCreateActiveAssistant();
      closeOpenBlocks(target);
      target.error = data.message || "执行出错";
      target.streaming = false;
      return;
    }

    if (evt === "done") {
      receivedTerminal = true;
      const target = items.value[items.value.length - 1];
      if (target && target.role === "assistant") {
        closeOpenBlocks(target);
        target.streaming = false;
      }
      streaming.value = false;
      scheduleScroll();
      return;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() || "";
    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      if (!line || line.startsWith(":")) continue; // ignore keepalive ping comments
      if (line.startsWith("event:")) {
        curEvent = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const payload = line.slice(5).trim();
        if (payload) {
          try {
            handleEvt(curEvent, JSON.parse(payload));
          } catch {}
        }
      }
    }
  }
  return receivedTerminal;
}

async function attachLiveEvents(sid) {
  detachLocalStream();
  const ctrl = new AbortController();
  streamAbort = ctrl;
  streaming.value = true;
  try {
    const res = await fetch(`/api/infra/agent/sessions/${encodeURIComponent(sid)}/events`, {
      method: "GET",
      credentials: "same-origin",
      signal: ctrl.signal,
    });
    if (!res.ok || !res.body) {
      streaming.value = false;
      return;
    }
    await consumeSseStream(res, sid);
  } catch (err) {
    if (err?.name !== "AbortError" && currentId.value === sid) {
      // Fallback: sync latest transcript
      const r = await infraApi.agentGetSession(sid);
      if (r.ok && r.data && currentId.value === sid) {
        items.value = hydrateItems(r.data.items);
        pendingConfirms.value = r.data.pendingConfirms || [];
        streaming.value = !!r.data.isRunning;
      }
    }
  } finally {
    if (streamAbort === ctrl) streamAbort = null;
    if (currentId.value === sid) {
      streaming.value = false;
      loadSessions(false);
    }
  }
}

async function loadSessions(autoOpenFirst = true) {
  const r = await infraApi.agentSessions();
  if (r.ok && Array.isArray(r.data)) {
    sessions.value = r.data;
    if (autoOpenFirst && !currentId.value && !items.value.length && r.data.length) {
      await openSession(r.data[0].id);
    }
  }
}

async function openSession(sid) {
  detachLocalStream();
  currentId.value = sid;
  showSessions.value = false;
  userScrolledUp.value = false;
  pendingConfirms.value = [];
  streaming.value = false;

  const r = await infraApi.agentGetSession(sid);
  if (currentId.value !== sid) return;
  if (r.ok && r.data) {
    items.value = hydrateItems(r.data.items);
    pendingConfirms.value = r.data.pendingConfirms || [];
    thinkingOn.value = r.data.thinking ?? true;
    streaming.value = !!r.data.isRunning;
    await nextTick();
    scheduleScroll(true);
    if (r.data.isRunning) {
      attachLiveEvents(sid);
    }
  }
}

function startNewDraft() {
  // Lazy session creation: clean draft view without writing empty junk files to disk
  detachLocalStream();
  currentId.value = "";
  items.value = [];
  pendingConfirms.value = [];
  streaming.value = false;
  showSessions.value = false;
  userScrolledUp.value = false;
  focusInput();
}

async function removeSession(sid) {
  if (currentId.value === sid) {
    detachLocalStream();
    currentId.value = "";
    items.value = [];
    pendingConfirms.value = [];
    streaming.value = false;
  }
  await infraApi.agentDeleteSession(sid);
  await loadSessions(false);
}

async function copyReply(m) {
  const text = extractAnswerText(m);
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    showToast("已复制回答");
  } catch {
    showToast("复制失败");
  }
}

async function copyText(txt, msg = "已复制") {
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    showToast(msg);
  } catch {
    showToast("复制失败");
  }
}

function retryLast(idx) {
  for (let i = idx - 1; i >= 0; i--) {
    if (items.value[i]?.role === "user" && items.value[i].text) {
      sendPrompt(items.value[i].text);
      return;
    }
  }
}

async function sendPrompt(customText = null) {
  const text = String(customText ?? inputText.value).trim();
  if (!text) return;
  if (customText === null) {
    inputText.value = "";
    nextTick(autoResizeInput);
  }
  showSessions.value = false;
  userScrolledUp.value = false;

  // If currently streaming in this session, steer mid-run!
  if (streaming.value && currentId.value) {
    const sid = currentId.value;
    const r = await infraApi.agentSteer(sid, text);
    if (!r.ok) showToast(r.error || "追加指令失败");
    return;
  }

  // Lazy-create session only when actually sending a message
  let sid = currentId.value;
  if (!sid) {
    const cr = await infraApi.agentCreateSession({
      title: text.slice(0, 24) + (text.length > 24 ? "…" : ""),
      thinking: thinkingOn.value,
    });
    if (!cr.ok || !cr.data) return showToast("创建 Agent 会话失败");
    sid = cr.data.id;
    currentId.value = sid;
    sessions.value = [
      {
        id: sid,
        title: cr.data.title || text.slice(0, 24),
        updatedAt: new Date().toISOString(),
        thinking: thinkingOn.value,
        messageCount: 1,
        isRunning: true,
        pendingConfirmCount: 0,
      },
      ...sessions.value.filter((s) => s.id !== sid),
    ];
  }

  items.value.push({ id: `u-${Date.now()}`, role: "user", text, ts: Date.now() });
  const assistantMsg = {
    id: `a-${Date.now()}`,
    role: "assistant",
    blocks: [],
    aborted: false,
    error: "",
    streaming: true,
    ts: Date.now(),
  };
  items.value.push(assistantMsg);
  streaming.value = true;
  scheduleScroll(true);

  detachLocalStream();
  const ctrl = new AbortController();
  streamAbort = ctrl;

  try {
    const res = await fetch(`/api/infra/agent/sessions/${encodeURIComponent(sid)}/chat`, {
      method: "POST",
      credentials: "same-origin",
      signal: ctrl.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        thinking: thinkingOn.value,
        page_route: store.route,
      }),
    });

    if (!res.ok || !res.body) {
      if (currentId.value === sid) {
        assistantMsg.error = `服务响应异常 (HTTP ${res.status})`;
        assistantMsg.streaming = false;
        streaming.value = false;
      }
      return;
    }

    const terminal = await consumeSseStream(res, sid);

    // If stream ended prematurely (e.g. proxy/network hiccup) without done/aborted, check backend & recover!
    if (!terminal && currentId.value === sid && !ctrl.signal.aborted) {
      const snap = await infraApi.agentGetSession(sid);
      if (snap.ok && snap.data && currentId.value === sid) {
        items.value = hydrateItems(snap.data.items);
        pendingConfirms.value = snap.data.pendingConfirms || [];
        if (snap.data.isRunning) {
          attachLiveEvents(sid);
          return;
        }
      }
    }
  } catch (err) {
    if (err?.name !== "AbortError" && currentId.value === sid) {
      assistantMsg.error = `连接中断: ${String(err?.message || err)}`;
    }
  } finally {
    if (streamAbort === ctrl) streamAbort = null;
    if (currentId.value === sid) {
      for (const it of items.value) {
        if (it.role === "assistant" && it.streaming) {
          closeOpenBlocks(it);
          it.streaming = false;
        }
      }
      streaming.value = false;
      loadSessions(false);
      scheduleScroll();
    }
  }
}

async function stopRun() {
  if (!currentId.value) return;
  const sid = currentId.value;
  await infraApi.agentAbort(sid);
  pendingConfirms.value = [];
  if (currentId.value === sid) {
    const last = items.value[items.value.length - 1];
    if (last && last.role === "assistant" && last.streaming) {
      closeOpenBlocks(last, true);
      last.aborted = true;
      last.streaming = false;
    }
    streaming.value = false;
  }
  showToast("已中止当前推演");
}

async function respondConfirm(confirmId, approved) {
  if (!currentId.value) return;
  pendingConfirms.value = pendingConfirms.value.filter((c) => c.confirm_id !== confirmId);
  const r = await infraApi.agentConfirm(currentId.value, confirmId, approved);
  if (!r.ok) showToast(r.error || "确认失败");
}

function onInputKey(e) {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendPrompt();
  }
}

function onKeyGlobal(e) {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "j") {
    e.preventDefault();
    toggleAgentCenter();
    return;
  }
  if (e.key === "Escape" && store.agentOpen) {
    if (showSessions.value) showSessions.value = false;
    else toggleAgentCenter(false);
  }
}

watch(
  () => store.agentOpen,
  async (open) => {
    if (open) {
      await loadSessions(true);
      if (currentId.value && !streamAbort) {
        // Refresh active session state in case it progressed while panel was closed
        const r = await infraApi.agentGetSession(currentId.value);
        if (r.ok && r.data && store.agentOpen) {
          items.value = hydrateItems(r.data.items);
          pendingConfirms.value = r.data.pendingConfirms || [];
          streaming.value = !!r.data.isRunning;
          if (r.data.isRunning) attachLiveEvents(currentId.value);
        }
      }
      await nextTick();
      scheduleScroll(true);
      focusInput();
    } else {
      showSessions.value = false;
    }
  }
);

watch(streaming, (isRun) => {
  clearInterval(tickTimer);
  if (isRun) {
    nowTick.value = Date.now();
    tickTimer = setInterval(() => {
      nowTick.value = Date.now();
    }, 250);
  }
});

onMounted(() => window.addEventListener("keydown", onKeyGlobal));
onUnmounted(() => {
  detachLocalStream();
  clearInterval(tickTimer);
  if (scrollRaf) cancelAnimationFrame(scrollRaf);
  window.removeEventListener("keydown", onKeyGlobal);
});
</script>

<template>
  <div id="agent-dock-root" class="agent-dock">
    <!-- Expanded Frosted Glass Pi Ops Agent Panel -->
    <Transition name="genie-spring">
      <section v-if="store.agentOpen" class="agent-panel" :class="{ wide }" aria-label="运维 Agent">
        <header class="ap-head">
          <div style="display:flex;align-items:center;gap:9px;min-width:0">
            <span class="ap-avatar" :class="{ pulsing: streaming }">✦</span>
            <div style="min-width:0">
              <div class="ap-title" :title="currentTitle">{{ currentTitle }}</div>
              <div class="ap-sub mono">
                Pi Agent · Qwen4-35B-A3B
                <span v-if="streaming" class="ap-live-tag">运行中</span>
              </div>
            </div>
          </div>
          <div class="btn-row">
            <button
              class="btn icon-btn has-count"
              :class="{ active: showSessions }"
              :title="`历史会话 (${sessions.length})`"
              aria-label="历史会话"
              @click="showSessions = !showSessions"
            >
              <Icon name="history" :size="14" />
              <span v-if="sessions.length" class="mono" style="font-size:11px">{{ sessions.length }}</span>
            </button>
            <button class="btn icon-btn" title="新建会话" aria-label="新建会话" @click="startNewDraft">
              <Icon name="plus" :size="15" />
            </button>
            <button
              class="btn icon-btn desktop-only"
              :title="wide ? '标准宽度' : '加宽面板'"
              aria-label="切换宽度"
              @click="wide = !wide"
            >
              <Icon :name="wide ? 'shrink' : 'expand'" :size="14" />
            </button>
            <button class="btn icon-btn" title="收起 (Esc)" aria-label="收起" @click="toggleAgentCenter(false)">
              <Icon name="close" :size="15" />
            </button>
          </div>
        </header>

        <!-- Sessions Drawer Overlay -->
        <Transition name="pop-spring">
          <div v-if="showSessions" class="ap-sessions">
            <div v-if="!sessions.length" class="muted" style="font-size:12px;padding:12px;text-align:center">
              暂无历史会话
            </div>
            <div
              v-for="s in sessions"
              :key="s.id"
              class="ap-sess-row"
              :class="{ active: s.id === currentId }"
              @click="openSession(s.id)"
            >
              <span class="dot" :class="s.pendingConfirmCount ? 'warn' : s.isRunning ? 'ok' : 'muted-dot'"></span>
              <div style="min-width:0;flex:1">
                <div class="ap-sess-title">{{ s.title }}</div>
                <div class="mono muted" style="font-size:10.5px">
                  {{ fmtLocalTime(s.updatedAt) }} · {{ s.messageCount }} 轮
                  <span v-if="s.isRunning" style="color:var(--accent);font-weight:600"> · 运行中</span>
                </div>
              </div>
              <button class="btn icon-btn sm-ico danger" title="删除会话" aria-label="删除会话" @click.stop="removeSession(s.id)"><Icon name="trash" :size="13" /></button>
            </div>
          </div>
        </Transition>

        <!-- Chat Transcript -->
        <div
          ref="bodyEl"
          class="ap-body"
          @scroll.passive="onBodyScroll"
          @click="onBodyClick"
          @mousedown="showSessions = false"
        >
          <div v-if="!items.length" class="ap-welcome">
            <div class="ap-wel-orb">✦</div>
            <h3>SysuMirror 运维 Agent</h3>
            <p class="muted">
              基于 Pi Agent 封装，直连自部署 Qwen4，实时读取集群指标、13 路日志与 57 万推理记录；高危变更自动弹窗审批。
            </p>
            <div class="ap-quick">
              <button
                v-for="q in quickPrompts"
                :key="q"
                type="button"
                class="ap-qbtn"
                @click="sendPrompt(q)"
              >
                <span>{{ q }}</span>
                <span class="ap-qarrow">↗</span>
              </button>
            </div>
          </div>

          <div v-for="(m, idx) in items" :key="m.id || idx" class="ap-msg" :class="m.role">
            <div v-if="m.role === 'user'" class="ap-bubble-user">
              <span v-if="m._steer" class="ap-steer-pill">追加</span>
              <span>{{ m.text }}</span>
            </div>

            <div v-else class="ap-bubble-ai">
              <!-- Chronological Blocks: thinking -> tool -> text -> tool -> text -->
              <template v-for="(blk, bIdx) in m.blocks" :key="blk.id || `${idx}-${bIdx}`">
                <!-- Thinking Block -->
                <div v-if="blk.type === 'thinking'" class="ap-think" :class="{ live: blk.streaming }">
                  <button type="button" class="ap-fold-btn" @click="blk._open = !blk._open">
                    <span class="ap-think-lbl">
                      <span v-if="blk.streaming" class="ap-pulse-dot"></span>
                      <span>
                        {{ blk.streaming ? `思考中 · ${fmtDur(nowTick - (blk.startedAt || nowTick))}` : "已思考" }}
                      </span>
                      <span v-if="!blk.streaming && blk.durationMs" class="mono muted">
                        {{ fmtDur(blk.durationMs) }}
                      </span>
                    </span>
                    <span class="mono muted">{{ blk._open ? "收起 ▾" : `${blk.text.length} 字 ▸` }}</span>
                  </button>
                  <div v-if="blk.streaming && !blk._open" class="ap-think-preview mono">
                    {{ thinkingTail(blk.text) }}
                  </div>
                  <pre v-if="blk._open" class="ap-think-body">{{ blk.text }}</pre>
                </div>

                <!-- Tool Call Card -->
                <div
                  v-else-if="blk.type === 'tool'"
                  class="ap-tool-card"
                  :class="{
                    running: !blk.done,
                    err: blk.isError && !String(blk.result || '').includes('管理员拒绝'),
                  }"
                >
                  <button type="button" class="ap-tool-head" @click="blk._open = !blk._open">
                    <span class="dot" :class="toolDotClass(blk)"></span>
                    <strong>{{ toolLabels[blk.name] || blk.name }}</strong>
                    <span v-if="toolHint(blk)" class="ap-tool-hint mono">{{ toolHint(blk) }}</span>
                    <span class="mono muted" style="font-size:11px;margin-left:auto;flex-shrink:0">
                      {{ toolStatusLabel(blk) }}
                    </span>
                  </button>
                  <div v-if="blk._open" class="ap-tool-detail">
                    <div v-if="formatArgChips(blk.args).length" class="ap-arg-chips">
                      <span v-for="ch in formatArgChips(blk.args)" :key="ch.label" class="ap-arg-chip">
                        <span class="muted">{{ ch.label }}</span>
                        <strong>{{ ch.value }}</strong>
                      </span>
                    </div>
                    <template v-if="blk.result">
                      <div v-if="!blk._raw && summarizeToolOutput(blk.name, blk.result)" class="ap-tool-kv">
                        <div
                          v-for="(row, rIdx) in summarizeToolOutput(blk.name, blk.result)"
                          :key="rIdx"
                          class="ap-kv-row"
                          :class="{ stack: row.pre }"
                        >
                          <span class="ap-kv-k">{{ row.k }}</span>
                          <pre v-if="row.pre" class="ap-tool-out" style="margin-top:4px">{{ row.v }}</pre>
                          <span v-else class="ap-kv-v">{{ row.v }}</span>
                        </div>
                      </div>
                      <div v-else style="position:relative">
                        <pre class="ap-tool-out">{{ blk.result }}</pre>
                      </div>
                      <div class="ap-tool-foot">
                        <button
                          v-if="summarizeToolOutput(blk.name, blk.result)"
                          type="button"
                          class="ap-copy-btn"
                          @click.stop="blk._raw = !blk._raw"
                        >
                          {{ blk._raw ? "简洁视图" : "原始数据" }}
                        </button>
                        <button
                          type="button"
                          class="ap-copy-btn"
                          @click.stop="copyText(blk.result, '已复制工具输出')"
                        >
                          <Icon name="copy" :size="11" />
                          <span>复制</span>
                        </button>
                      </div>
                    </template>
                  </div>
                </div>

                <!-- Markdown Answer Block -->
                <div
                  v-else-if="blk.type === 'text' && blk.text"
                  class="ap-md"
                  :class="{ 'is-live': blk.streaming }"
                  v-html="renderMarkdown(blk.text)"
                ></div>
              </template>

              <!-- Waiting skeleton before first token/tool arrives -->
              <div v-if="m.streaming && !m.blocks.length" class="ap-waiting">
                <span class="ap-pulse-dot"></span>
                <span>正在连接模型并分析…</span>
              </div>

              <!-- Neutral Aborted Notice -->
              <div v-if="m.aborted" class="ap-aborted-bar">
                <span class="muted">已中止生成</span>
                <button class="btn sm" @click="retryLast(idx)">重新生成</button>
              </div>

              <!-- Error Banner -->
              <div v-if="m.error" class="err-banner mono" style="margin-top:8px">
                <span>{{ m.error }}</span>
                <button class="btn sm" style="margin-left:8px" @click="retryLast(idx)">重试</button>
              </div>

              <!-- Footer Actions -->
              <div v-if="!m.streaming && extractAnswerText(m)" class="ap-msg-foot">
                <button type="button" class="ap-copy-btn" @click="copyReply(m)"><Icon name="copy" :size="12" /><span>复制</span></button>
              </div>
            </div>
          </div>

          <!-- Human-in-the-Loop Confirmation Cards -->
          <div v-for="c in pendingConfirms" :key="c.confirm_id" class="ap-confirm">
            <div class="ap-cfm-head">
              <span class="ap-cfm-badge">{{ formatConfirmMeta(c).badge }}</span>
              <span class="ap-cfm-title">需要管理员确认</span>
            </div>
            <div class="ap-cfm-desc">{{ c.summary }}</div>
            <div class="ap-cfm-kv">
              <div v-for="row in formatConfirmMeta(c).rows" :key="row.label" class="ap-cfm-row">
                <span class="ap-cfm-k">{{ row.label }}</span>
                <span class="ap-cfm-v" :class="{ mono: row.mono }">{{ row.value }}</span>
              </div>
            </div>
            <div v-if="formatConfirmMeta(c).impact" class="ap-cfm-impact">
              {{ formatConfirmMeta(c).impact }}
            </div>
            <div class="btn-row" style="justify-content:flex-end;margin-top:10px">
              <button class="btn sm" @click="respondConfirm(c.confirm_id, false)">拒绝</button>
              <button class="btn sm primary" @click="respondConfirm(c.confirm_id, true)">批准执行</button>
            </div>
          </div>
        </div>

        <!-- Floating Scroll-to-Bottom Pill when user scrolled up -->
        <Transition name="pop-spring">
          <button v-if="userScrolledUp && items.length" type="button" class="ap-jump-bottom" @click="scheduleScroll(true)">
            ↓ 回到底部
          </button>
        </Transition>

        <!-- Composer Footer -->
        <footer class="ap-foot">
          <textarea
            ref="inputRef"
            v-model="inputText"
            rows="2"
            class="ap-textarea"
            :placeholder="streaming ? '运行中可输入追加指令纠偏，或点击停止…' : '输入运维问题或排查指令… (Enter 发送，Shift+Enter 换行)'"
            @input="autoResizeInput"
            @keydown="onInputKey"
          ></textarea>
          <div class="ap-foot-bar">
            <div style="display:flex;align-items:center;gap:10px">
              <GlassSwitch v-model="thinkingOn" label="思考" />
              <span class="mono muted desktop-only" style="font-size:10.5px">⌘J 开关</span>
            </div>
            <div class="btn-row">
              <button v-if="streaming" class="btn sm danger" title="中止当前生成" @click="stopRun">
                <Icon name="stop" :size="12" />
                <span>停止</span>
              </button>
              <button class="btn sm primary" :disabled="!inputText.trim()" @click="sendPrompt()">
                <Icon name="send" :size="13" />
                <span>{{ streaming ? "追加" : "发送" }}</span>
              </button>
            </div>
          </div>
        </footer>
      </section>
    </Transition>

    <!-- Floating Frosted Glass Agent Bubble Orb -->
    <button
      type="button"
      class="agent-orb"
      :class="{ open: store.agentOpen, busy: anyRunning || totalPendingConfirms > 0 }"
      title="Pi 运维 Agent (⌘J)"
      @click="toggleAgentCenter()"
    >
      <svg v-if="anyRunning" class="orb-spin" viewBox="0 0 44 44" width="44" height="44" fill="none">
        <circle cx="22" cy="22" r="19" stroke="rgba(255,255,255,0.28)" stroke-width="2.5" />
        <path d="M22 3 A19 19 0 0 1 41 22" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round" />
      </svg>
      <span class="agent-orb-ico">{{ store.agentOpen ? "×" : "✦" }}</span>
      <span v-if="totalPendingConfirms > 0" class="orb-badge" style="background:var(--warn)">!</span>
    </button>
  </div>
</template>
