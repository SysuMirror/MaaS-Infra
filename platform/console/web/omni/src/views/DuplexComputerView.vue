<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import GlassSelect from "../../../src/components/ui/GlassSelect.vue";
import { auth, openAuthModal } from "../auth";
import { VirtualDesktop } from "../desktop";
import { sleep } from "../media";
import { openLightbox, showToast } from "../ui";

const WS_PATH = "/backend";

const SYSTEM_PROMPT = [
  "你是 MiniCPM-o 5.5 的全双工 computer-use 代理（类似 SkyDive 边说边操作）。",
  "你一边持续听用户说话，一边看最新虚拟桌面截图并调用工具操作桌面。",
  "虚拟桌面截图尺寸 960×600，左上角为坐标原点。左侧有「备忘录」图标（中心约 72,108）和「计算器」图标（中心约 72,234），底部任务栏也有对应按钮；双击图标可打开应用。",
  "规则：",
  "1. 每次只调用一个工具、只做一个动作；坐标必须来自最新截图；",
  "2. 打开应用用 double_click；备忘录打开后 type 的文字会写入备忘录；计算器打开后点击按钮可计算；",
  "3. 任务完成后必须调用 task_complete 并给出简短总结；",
  "4. 用户会随时用语音插话或改任务：听到用户新语音时，优先用简短语音回应并按新要求调整动作；",
  "5. 不要长篇解释，直接调用工具或简短说话。",
].join("\n");

const FC_TOOLS = [
  {
    type: "function",
    function: {
      name: "computer_action",
      description:
        "Perform one mouse/keyboard action on the virtual desktop. Coordinates are in the 960x600 screenshot, origin top-left.",
      parameters: {
        type: "object",
        properties: {
          action: {
            type: "string",
            enum: ["click", "double_click", "type", "key", "scroll", "wait"],
            description: "Action type. Use double_click on desktop icons to open apps.",
          },
          x: { type: "integer", description: "X coordinate in screenshot pixels (0-959)" },
          y: { type: "integer", description: "Y coordinate in screenshot pixels (0-599)" },
          text: { type: "string", description: "Text to type (for action=type)" },
          key: { type: "string", description: "Key name for action=key, e.g. Enter, Backspace, Escape" },
          dx: { type: "integer", description: "Horizontal scroll (action=scroll)" },
          dy: { type: "integer", description: "Vertical scroll (action=scroll)" },
          ms: { type: "integer", description: "Milliseconds to wait (action=wait)" },
        },
        required: ["action"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "task_complete",
      description: "Call this when the user task is fully done, with a short summary of what was achieved.",
      parameters: {
        type: "object",
        properties: { summary: { type: "string", description: "Short summary of the completed task, in the user language." } },
        required: ["summary"],
      },
    },
  },
];

const presets = [
  { label: "在备忘录写一句话", task: "打开备忘录，写下：你好，MiniCPM-o！" },
  { label: "用计算器算 23×19", task: "打开计算器，计算 23 × 19，并告诉我结果。" },
  { label: "连续操作两个应用", task: "打开备忘录，输入：今天也要好好思考。然后打开计算器计算 12 + 30。" },
];

const canvas = ref(null);
const task = ref("打开备忘录，写下：你好，MiniCPM-o！");
const maxSteps = ref(20);
const vadSilence = ref(450);
const ttsSeed = ref(42);
const status = ref("idle"); // idle | connecting | ready | error
const sessionReady = ref(false);
const audioReady = ref(false);
const muted = ref(false);
const autoPaused = ref(false);
const level = ref(0);
const playing = ref(false);
const acting = ref(false);
const taskDone = ref(false);
const recordedSteps = ref([]);
const turns = ref([]);
const turnEl = ref(null);

const closeDiag = ref(null);
const sessionCloseDiag = ref(null);
const lastDiagError = ref("");
const maxStepOptions = [10, 20, 40].map((n) => ({ value: n, label: `最多 ${n} 步` }));
const silenceOptions = [
  { value: 300, label: "300 ms" },
  { value: 450, label: "450 ms" },
  { value: 700, label: "700 ms" },
  { value: 1000, label: "1000 ms" },
];
const seedOptions = [42, 7, 123, 2026, 9527].map((n) => ({ value: n, label: `seed ${n}` }));
const speedLabel = computed(() => "");

const wsUrl = computed(() => {
  const proto = typeof location !== "undefined" && location.protocol === "https:" ? "wss:" : "ws:";
  const host = typeof location !== "undefined" ? location.host : "ai.ssemarket.cn";
  return `${proto}//${host}${WS_PATH}`;
});

let desktop = null;
let ws = null;
let wsManualClose = false;
let connectTimer = null;
let audioCtx = null;
let mediaStream = null;
let sourceNode = null;
let procNode = null;
let muteNode = null;
let playNextAt = 0;
const activeSources = new Set();
let resampleCarry = new Float32Array(0);
let resamplePos = 0;
let stepSeq = 0;
let turnSeq = 0;
let micSendCount = 0;
let inFlightMainIds = new Set();
let sentUnits = new Map();       // myId -> {stepNo, reason, eventId}
let unitStates = new Map();      // gid -> {committed, pending, needsNext, stale, turnId}
let staleIds = new Set();        // base ids cancelled by user voice
let suppressedAudio = new Set();
let seenCalls = new Set();
let turnByGid = new Map();
let pendingUserTurn = null;
let actionChain = Promise.resolve();
let sessionStartedAt = 0;
let readyAt = 0;
let eventCount = 0;
let lastEventType = "";

function nextTurnId() {
  turnSeq += 1;
  return `t${Date.now()}-${turnSeq}`;
}

const statusText = computed(() => {
  if (status.value === "connecting") return "正在连接 /backend WebSocket（FC full_duplex）…";
  if (status.value !== "ready") return status.value === "error" ? "连接失败或已断开" : "未连接";
  if (acting.value) return "正在执行桌面操作（鼠标/键盘）…";
  if (playing.value) return "正在播放 24kHz 语音回复… 直接说话即可插话打断（barge-in）";
  if (audioReady.value) return muted.value ? "会话已连接 · 麦克风已静音" : "实时监听中… 可随时说话插话或改任务";
  return "会话已建立，正在启动音频流…";
});

const badgeText = computed(() => {
  if (status.value === "connecting") return "连接中…";
  if (status.value === "ready") return taskDone.value ? "任务完成 · 继续监听" : autoPaused.value ? "自动操作已暂停" : "全双工运行中";
  return status.value === "error" ? "连接异常" : "待机";
});

const statusPillClass = computed(() => (status.value === "ready" ? "ok" : status.value === "error" ? "err" : status.value === "connecting" ? "info" : ""));

function addTurn(role, text, extra = {}) {
  const t = { id: nextTurnId(), role, text, think: "", loading: false, interrupted: false, error: "", ...extra };
  turns.value = [...turns.value, t];
  nextTick(() => {
    if (turnEl.value) turnEl.value.scrollTop = turnEl.value.scrollHeight;
  });
  return turns.value[turns.value.length - 1];
}

function ensureTurnForGid(gid, role = "assistant") {
  let t = turnByGid.get(gid);
  if (t) return t;
  t = addTurn(role, "", { gid, loading: true, mode: gid.startsWith("preempt_") ? "voice-preempt" : gid.startsWith("stream_") ? "voice" : "desktop" });
  turnByGid.set(gid, t);
  return t;
}

function baseId(gid) {
  return String(gid || "").replace(/^preempt_/, "");
}

function stateFor(gid) {
  let st = unitStates.get(gid);
  if (!st) {
    st = { committed: false, pending: 0, needsNext: false, stale: false, turnId: "" };
    unitStates.set(gid, st);
  }
  return st;
}

function addStep(step) {
  const s = { n: recordedSteps.value.length + 1, ok: true, done: false, ...step };
  recordedSteps.value = [...recordedSteps.value, s];
  return recordedSteps.value[recordedSteps.value.length - 1];
}

function updateStep(s, patch) {
  Object.assign(s, patch);
}

// ── audio: capture 16 kHz PCM16 + playback 24 kHz float32 (FC response.spoken.delta) ──
function b64FromBytes(bytes) {
  let bin = "";
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

function float32ToPcm16Base64(f32) {
  const i16 = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    const s = Math.max(-1, Math.min(1, f32[i]));
    i16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return b64FromBytes(new Uint8Array(i16.buffer, i16.byteOffset, i16.byteLength));
}

function resetResampler() {
  resampleCarry = new Float32Array(0);
  resamplePos = 0;
}

function resampleTo16k(input, inRate) {
  if (inRate === 16000) return input;
  const ratio = inRate / 16000;
  const buf = new Float32Array(resampleCarry.length + input.length);
  buf.set(resampleCarry, 0);
  buf.set(input, resampleCarry.length);
  const out = [];
  let p = resamplePos;
  while (p < buf.length - 1) {
    const i = Math.floor(p);
    const frac = p - i;
    out.push(buf[i] * (1 - frac) + buf[i + 1] * frac);
    p += ratio;
  }
  const consumed = Math.min(buf.length, Math.floor(p));
  resampleCarry = buf.slice(consumed);
  resamplePos = Math.max(0, p - consumed);
  return Float32Array.from(out);
}

function enqueueFloat32Audio24k(b64) {
  if (!audioCtx || !b64) return;
  let bin;
  try {
    bin = atob(b64);
  } catch {
    return;
  }
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const n = Math.floor(bytes.length / 4);
  if (!n) return;
  const view = new DataView(bytes.buffer);
  const f32 = new Float32Array(n);
  for (let i = 0; i < n; i++) f32[i] = view.getFloat32(i * 4, true);
  try {
    const buf = audioCtx.createBuffer(1, n, 24000);
    buf.getChannelData(0).set(f32);
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    const now = audioCtx.currentTime;
    const startAt = Math.max(now + 0.04, playNextAt || now + 0.04);
    src.start(startAt);
    playNextAt = startAt + buf.duration;
    activeSources.add(src);
    playing.value = true;
    src.onended = () => {
      activeSources.delete(src);
      if (!activeSources.size) playing.value = false;
    };
  } catch {
    /* ignore */
  }
}

function stopPlayback() {
  for (const src of [...activeSources]) {
    try {
      src.stop();
    } catch {
      /* ignore */
    }
  }
  activeSources.clear();
  playNextAt = 0;
  playing.value = false;
}

function wsSend(obj) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return false;
  try {
    ws.send(JSON.stringify(obj));
    return true;
  } catch {
    return false;
  }
}

async function startMic() {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("当前浏览器不支持麦克风采集（需要 HTTPS）");
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) throw new Error("当前浏览器不支持 Web Audio API");
  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  audioCtx = new AC();
  if (audioCtx.state === "suspended") await audioCtx.resume().catch(() => {});
  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  procNode = audioCtx.createScriptProcessor(4096, 1, 1);
  muteNode = audioCtx.createGain();
  muteNode.gain.value = 0;
  sourceNode.connect(procNode);
  procNode.connect(muteNode);
  muteNode.connect(audioCtx.destination);
  resetResampler();
  procNode.onaudioprocess = (ev) => {
    if (muted.value) {
      level.value = 0;
      return;
    }
    const input = ev.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < input.length; i += 4) sum += input[i] * input[i];
    const rms = Math.sqrt(sum / Math.max(1, input.length / 4));
    level.value = Math.min(1, rms * 12);
    if (!audioReady.value || !sessionReady.value || !ws || ws.readyState !== WebSocket.OPEN) return;
    const f16 = resampleTo16k(input, audioCtx.sampleRate);
    if (!f16.length) return;
    const b64 = float32ToPcm16Base64(f16);
    if (wsSend({ type: "input.audio.append", audio: b64 })) micSendCount += 1;
  };
}

function stopMic() {
  try {
    procNode?.disconnect();
  } catch {
    /* ignore */
  }
  try {
    sourceNode?.disconnect();
  } catch {
    /* ignore */
  }
  try {
    muteNode?.disconnect();
  } catch {
    /* ignore */
  }
  try {
    mediaStream?.getTracks().forEach((t) => t.stop());
  } catch {
    /* ignore */
  }
  try {
    audioCtx?.close();
  } catch {
    /* ignore */
  }
  procNode = null;
  sourceNode = null;
  muteNode = null;
  mediaStream = null;
  audioCtx = null;
  activeSources.clear();
  playNextAt = 0;
  playing.value = false;
  level.value = 0;
}

function resetProtocolState() {
  inFlightMainIds = new Set();
  sentUnits = new Map();
  unitStates = new Map();
  staleIds = new Set();
  suppressedAudio = new Set();
  seenCalls = new Set();
  turnByGid = new Map();
  pendingUserTurn = null;
  actionChain = Promise.resolve();
  sessionReady.value = false;
  audioReady.value = false;
  acting.value = false;
  taskDone.value = false;
}

function cleanupWs(closeSocket = true) {
  clearTimeout(connectTimer);
  connectTimer = null;
  const sock = ws;
  ws = null;
  if (sock) {
    try {
      sock.onopen = sock.onmessage = sock.onerror = sock.onclose = null;
    } catch {
      /* ignore */
    }
    if (closeSocket) {
      try {
        sock.close();
      } catch {
        /* ignore */
      }
    }
  }
  stopPlayback();
  stopMic();
  resetProtocolState();
}

// ── desktop screenshot units ───────────────────────────────────────
function desktopShotDataUrl() {
  if (!desktop?.canvas) return "";
  try {
    // JPEG keeps WS payload small (typically tens of KB vs ~800KB PNG) and avoids browser
    // WebSocket fragmentation; engine vision accepts JPEG RGB pass-through.
    return desktop.canvas.toDataURL("image/jpeg", 0.86);
  } catch {
    return desktop.screenshot();
  }
}

function sendScreenshotUnit({ taskText = "", reason = "step" } = {}) {
  if (!desktop || !sessionReady.value || status.value !== "ready") return null;
  stepSeq += 1;
  const myId = `step_${stepSeq}`;
  const eventId = `evt_${stepSeq}`;
  const shot = desktopShotDataUrl();
  const raw = shot.slice(shot.indexOf(",") + 1);
  const content =
    taskText ||
    (reason === "initial"
      ? task.value.trim()
      : "请根据最新桌面截图，继续执行用户的任务或用户最新语音要求；若任务已经完成请调用 task_complete。");
  wsSend({ type: "standalone_event", event_id: eventId, content });
  wsSend({
    type: "input.append",
    input: {
      input_id: myId,
      // FC step() reads video_frames as the media slot; avoid duplicating the image in messages.
      video_frames: [raw],
      messages: [{ role: "user", content: [{ type: "text", text: content }] }],
    },
  });
  sentUnits.set(myId, { stepNo: stepSeq, eventId, reason, taskText: content });
  inFlightMainIds.add(myId);
  return myId;
}

function startTaskFromInput() {
  const t = task.value.trim();
  if (!t) {
    showToast("请先输入任务，或点击预设", "info");
    return;
  }
  if (!sessionReady.value) {
    startSession(t);
    return;
  }
  taskDone.value = false;
  autoPaused.value = false;
  // New text task: mark old in-flight steps stale so stale tool calls are rejected.
  for (const id of inFlightMainIds) staleIds.add(id);
  sendScreenshotUnit({ taskText: t, reason: "task" });
}

// ── FC event handlers ──────────────────────────────────────────────
function handleWsEvent(ev) {
  const t = ev?.type;
  if (!t) return;
  eventCount += 1;
  lastEventType = t;
  if (t === "session.created") {
    sessionReady.value = true;
    readyAt = Date.now();
    status.value = "ready";
    clearTimeout(connectTimer);
    connectTimer = null;
    wsSend({
      type: "input.audio.start",
      sample_rate: 16000,
      vad: {
        threshold_dbfs: -45,
        silence_ms: Number(vadSilence.value) || 450,
        min_speech_ms: 120,
        max_utterance_ms: 10000,
        pre_roll_ms: 200,
      },
    });
    taskDone.value = false;
    autoPaused.value = false;
    sendScreenshotUnit({ taskText: task.value.trim(), reason: "initial" });
    return;
  }
  if (t === "input.audio.started") {
    audioReady.value = true;
    return;
  }
  if (t === "input.audio.speech_started") {
    // Barge-in: immediately stop local playback and ignore late audio from in-flight units.
    stopPlayback();
    for (const id of inFlightMainIds) {
      staleIds.add(id);
      suppressedAudio.add(id);
      suppressedAudio.add(`preempt_${id}`);
    }
    for (const id of unitStates.keys()) {
      suppressedAudio.add(id);
      staleIds.add(baseId(id));
    }
    taskDone.value = false;
    pendingUserTurn = addTurn("user", "🎤 正在说话…", { live: true, mode: "voice" });
    return;
  }
  if (t === "input.audio.speech_stopped") {
    if (pendingUserTurn) {
      pendingUserTurn.text = "🎤 语音输入（实时插话 / 新指令）";
      pendingUserTurn.live = false;
      pendingUserTurn = null;
    }
    return;
  }
  if (t === "input.audio.speech_dropped") {
    if (pendingUserTurn) pendingUserTurn.text = "🎤 噪声已忽略";
    pendingUserTurn = null;
    return;
  }
  if (t === "response.unit.started") {
    const gid = ev.input_id || "unit";
    const turn = ensureTurnForGid(gid, "assistant");
    stateFor(gid);
    return;
  }
  if (t === "response.spoken.delta") {
    const gid = ev.input_id || "unit";
    const turn = ensureTurnForGid(gid);
    if (Array.isArray(ev.steps)) {
      for (const st of ev.steps) {
        if (st && st.kind === "text" && st.text) turn.text += st.text;
      }
    }
    if (ev.audio) {
      if (suppressedAudio.has(gid) || staleIds.has(baseId(gid))) return;
      enqueueFloat32Audio24k(ev.audio);
    }
    return;
  }
  if (t === "response.spoken.end") {
    const gid = ev.input_id || "unit";
    const turn = ensureTurnForGid(gid);
    if (!turn.text && ev.full_text) turn.text = ev.full_text;
    if (ev.reason === "listen" && !turn.text) turn.text = turn.text || "（聆听中）";
    return;
  }
  if (t === "response.think.begin") {
    const turn = ensureTurnForGid(ev.input_id || "unit");
    turn.thinking = true;
    return;
  }
  if (t === "response.think.delta") {
    const turn = ensureTurnForGid(ev.input_id || "unit");
    for (const st of ev.steps || []) {
      if (st && st.kind === "text" && st.text) turn.think += st.text;
    }
    return;
  }
  if (t === "response.think.end") {
    const turn = ensureTurnForGid(ev.input_id || "unit");
    turn.thinking = false;
    if (ev.full_text && !turn.think) turn.think = ev.full_text;
    return;
  }
  if (t === "response.tool_call.begin") {
    const gid = ev.input_id || "unit";
    const st = stateFor(gid);
    st.pending += 1;
    return;
  }
  if (t === "response.tool_call.delta") {
    return;
  }
  if (t === "response.tool_call.done") {
    const gid = ev.input_id || "unit";
    handleToolCallDone(gid, ev);
    return;
  }
  if (t === "response.non_spoken.end") {
    const turn = turnByGid.get(ev.input_id || "unit");
    if (turn) turn.thinking = false;
    return;
  }
  if (t === "response.unit.committed") {
    const gid = ev.input_id || "unit";
    const st = stateFor(gid);
    st.committed = true;
    stateFor(gid).committed = true;
    const mid = baseId(gid);
    inFlightMainIds.delete(gid);
    inFlightMainIds.delete(mid);
    const turn = turnByGid.get(gid);
    if (turn) turn.loading = false;
    maybeContinueUnit(gid);
    return;
  }
  if (t === "response.unit.metrics") return;
  if (t === "error") {
    const msg = typeof ev.error === "string" ? ev.error : ev.error?.message || ev.message || "WebSocket 错误";
    showToast(`全双工会话出错：${msg}`, "err", 4600);
    addTurn("assistant", "⚠️ " + msg, { error: true });
    return;
  }
  if (t === "session.closed") {
    if (ev.reason && ev.reason !== "client_close") {
      sessionCloseDiag.value = {
        reason: ev.reason || "",
        message: ev.message || "",
        session_id: ev.session_id || "",
        input_id: ev.input_id || "",
      };
      lastDiagError.value = `session.closed ${ev.reason}${ev.message ? ": " + ev.message : ""}`;
      console.warn("[duplexcu] session.closed", sessionCloseDiag.value);
      showToast(`会话关闭：${ev.reason}${ev.message ? " · " + ev.message : ""}`, "err", 6000);
      status.value = "error";
      // Engine told us the session is dead: close the socket/mic and keep diagnostics visible.
      wsManualClose = true;
      cleanupWs();
    }
    return;
  }
}

function handleToolCallDone(gid, ev) {
  if (seenCalls.has(ev.tool_call_id)) return;
  seenCalls.add(ev.tool_call_id);
  const st = stateFor(gid);
  st.needsNext = true;
  const turn = ensureTurnForGid(gid);
  if (ev.full_text) (turn.toolLines ||= []).push(ev.full_text);
  if (ev.error || !ev.call || !ev.call.name) {
    addStep({
      gid,
      toolCallId: ev.tool_call_id || "",
      name: "parse_error",
      desc: ev.error || ev.full_text || "无法解析工具调用",
      ok: false,
      error: true,
      thumbBefore: desktop?.screenshot() || "",
    });
    // Server auto-queues a tool_response parse error; still ask for a fresh screenshot after commit.
    st.pending = Math.max(0, st.pending - 1);
    maybeContinueUnit(gid);
    return;
  }
  const call = ev.call || {};
  const args = call.arguments || {};
  actionChain = actionChain
    .then(() => executeToolCall(gid, ev.tool_call_id || "", call.name || "", args, st))
    .catch((e) => console.error(e));
}

async function executeToolCall(gid, toolCallId, name, args, st) {
  const before = desktopShotDataUrl();
  const stale = staleIds.has(baseId(gid)) || st.stale;
  const desc = describeCall(name, args);
  if (stale) {
    wsSend({
      type: "tool_result",
      tool_call_id: toolCallId,
      content: JSON.stringify({ ok: false, error: "用户语音插话，已取消该旧动作，请以用户最新语音指令为准" }),
    });
    addStep({ gid, toolCallId, name, desc, ok: false, cancelled: true, result: "已取消（用户插话/新任务）", thumbBefore: before, done: true });
    finishAction(gid, st);
    return;
  }
  if (name === "task_complete") {
    const summary = String(args.summary || "").trim() || "任务完成";
    wsSend({ type: "tool_result", tool_call_id: toolCallId, content: JSON.stringify({ ok: true, summary }) });
    addStep({ gid, toolCallId, name, desc: `task_complete(${JSON.stringify(summary)})`, ok: true, result: summary, thumbBefore: before, thumbAfter: before, done: true });
    taskDone.value = true;
    st.needsNext = false;
    addTurn("assistant", `✅ 任务完成：${summary}`, { mode: "summary" });
    showToast(`任务完成：${summary}`, "ok", 3600);
    finishAction(gid, st);
    return;
  }
  if (name !== "computer_action") {
    wsSend({ type: "tool_result", tool_call_id: toolCallId, content: JSON.stringify({ ok: false, error: `unknown tool: ${name}` }) });
    addStep({ gid, toolCallId, name, desc, ok: false, result: `未知工具 ${name}`, thumbBefore: before, done: true });
    finishAction(gid, st);
    return;
  }
  acting.value = true;
  const step = addStep({ gid, toolCallId, name, desc, ok: true, result: "执行中…", thumbBefore: before, done: false });
  let exec;
  try {
    exec = await desktop.execute(args);
  } catch (e) {
    exec = { ok: false, error: String(e?.message || e) };
  }
  await sleep(140);
  const after = desktopShotDataUrl();
  const result = {
    ok: !!exec.ok,
    message: exec.ok ? exec.message : undefined,
    error: exec.ok ? undefined : exec.error,
    ui_state: desktop.uiState,
  };
  wsSend({ type: "tool_result", tool_call_id: toolCallId, content: JSON.stringify(result) });
  updateStep(step, {
    ok: !!exec.ok,
    desc: `${name}: ${desc}`,
    result: exec.ok ? exec.message : `错误：${exec.error}`,
    thumbAfter: after,
    done: true,
  });
  acting.value = false;
  finishAction(gid, st);
}

function finishAction(gid, st) {
  st.pending = Math.max(0, st.pending - 1);
  maybeContinueUnit(gid);
}

function maybeContinueUnit(gid) {
  const st = unitStates.get(gid);
  if (!st) return;
  if (!st.committed && !st.needsNext) return;
  if (st.pending > 0) return;
  if (!st.committed) return; // wait until unit committed so next append is not routed as self-preemption
  if (!st.needsNext) return;
  if (staleIds.has(baseId(gid)) || st.stale) return;
  if (taskDone.value || status.value !== "ready") return;
  if (autoPaused.value) return;
  const maxN = Number(maxSteps.value) || 20;
  if (stepSeq >= maxN) {
    showToast(`已达到最大自动步数 ${maxN}，已暂停自动截图循环`, "info", 4000);
    autoPaused.value = true;
    return;
  }
  st.needsNext = false;
  const isVoice = gid.startsWith("stream_") || gid.startsWith("preempt_stream_");
  sendScreenshotUnit({
    reason: isVoice ? "voice-followup" : "step",
    taskText: isVoice
      ? "请结合用户最新语音指令和当前最新桌面截图继续操作；若需调整任务请按用户最新要求执行，完成后调用 task_complete。"
      : "",
  });
}

function describeCall(name, args) {
  if (name === "task_complete") return `task_complete(${JSON.stringify(args?.summary ?? "")})`;
  const a = args || {};
  switch (a.action) {
    case "click":
      return `click(${a.x}, ${a.y})`;
    case "double_click":
      return `double_click(${a.x}, ${a.y})`;
    case "type":
      return `type(${JSON.stringify(a.text ?? "")})`;
    case "key":
      return `key(${JSON.stringify(a.key ?? "")})`;
    case "scroll":
      return `scroll(${a.dx ?? 0}, ${a.dy ?? 0})`;
    case "wait":
      return `wait(${a.ms ?? 300})`;
    default:
      return `${name}(${JSON.stringify(a).slice(0, 120)})`;
  }
}

// ── session lifecycle ──────────────────────────────────────────────
async function startSession(initialTask = "") {
  if (status.value === "connecting" || status.value === "ready") return;
  if (initialTask && String(initialTask).trim()) task.value = String(initialTask).trim();
  cleanupWs();
  if (!("WebSocket" in window)) {
    showToast("当前浏览器不支持 WebSocket", "err");
    return;
  }
  status.value = "connecting";
  wsManualClose = false;
  recordedSteps.value = [];
  turns.value = [];
  stepSeq = 0;
  sessionStartedAt = Date.now();
  readyAt = 0;
  eventCount = 0;
  lastEventType = "";
  closeDiag.value = null;
  sessionCloseDiag.value = null;
  lastDiagError.value = "";
  try {
    await startMic();
  } catch (e) {
    cleanupWs();
    status.value = "idle";
    showToast(`无法使用麦克风：${e.message || e}（需要 HTTPS 与麦克风权限）`, "err", 4800);
    return;
  }
  let sock;
  try {
    sock = new WebSocket(wsUrl.value);
  } catch (e) {
    cleanupWs();
    status.value = "error";
    showToast(`无法创建 WebSocket：${e.message || e}`, "err");
    return;
  }
  ws = sock;
  connectTimer = setTimeout(() => {
    if (status.value === "connecting") handleConnectFailure("连接 /backend 超时");
  }, 12000);
  sock.onopen = () => {
    if (ws !== sock) return;
    const payload = {
      mode: "full_duplex",
      fc_duplex: true,
      input_mode: "omni",
      use_tts: true,
      generate_audio: true,
      system: { segments: [{ kind: "text", text: SYSTEM_PROMPT }], tools: FC_TOOLS },
      config: {
        max_spoken_tokens: 16,
        tts_seed: Number(ttsSeed.value) || 42,
        non_spoken_budgets_while_listening: [140],
        non_spoken_budgets_while_speaking: [90],
      },
    };
    wsSend({ type: "session.init", payload });
  };
  sock.onmessage = (e) => {
    if (ws !== sock) return;
    let msg;
    try {
      msg = typeof e.data === "string" ? JSON.parse(e.data) : null;
    } catch {
      return;
    }
    if (msg) {
      try {
        handleWsEvent(msg);
      } catch (err) {
        lastDiagError.value = `event handler error (${msg.type || "?"}): ${err?.message || err}`;
        console.error("[duplexcu] event handler error", err);
      }
    }
  };
  sock.onerror = () => {
    if (ws !== sock) return;
    if (status.value === "connecting") handleConnectFailure("WebSocket 握手/鉴权失败");
  };
  sock.onclose = (ev) => {
    if (ws !== sock) return;
    const info = {
      code: ev.code,
      reason: ev.reason || "",
      wasClean: !!ev.wasClean,
      durationMs: sessionStartedAt ? Date.now() - sessionStartedAt : 0,
      events: eventCount,
      lastEvent: lastEventType,
      sessionClose: sessionCloseDiag.value,
      manual: wsManualClose,
    };
    if (!wsManualClose) {
      closeDiag.value = info;
      console.warn("[duplexcu] websocket closed", info);
    }
    if (wsManualClose) return;
    if (status.value === "connecting") {
      handleConnectFailure(`WebSocket 握手/鉴权失败（close ${ev.code}${ev.reason ? " " + ev.reason : ""}）`);
    } else if (status.value === "ready") {
      lastDiagError.value = `连接断开 close=${ev.code}${ev.reason ? " " + ev.reason : ""} clean=${ev.wasClean} · 持续 ${(info.durationMs / 1000).toFixed(1)}s`;
      cleanupWs(false);
      status.value = "error";
      showToast(`全双工会话连接已断开（close ${ev.code}${ev.reason ? " " + ev.reason : ""}，持续 ${(info.durationMs / 1000).toFixed(1)}s）`, "err", 5200);
    }
  };
}

function handleConnectFailure(reason) {
  if (wsManualClose) return;
  if (!closeDiag.value) {
    closeDiag.value = {
      code: null, reason: "", wasClean: null,
      durationMs: sessionStartedAt ? Date.now() - sessionStartedAt : 0,
      events: eventCount, lastEvent: lastEventType,
      sessionClose: sessionCloseDiag.value, manual: false,
    };
  }
  lastDiagError.value = reason;
  console.warn("[duplexcu] connect failure:", reason, closeDiag.value);
  cleanupWs();
  status.value = "error";
  if (auth.ssoUser) {
    showToast(`${reason}，请稍后重试或查看网关/引擎日志`, "err", 4800);
  } else {
    showToast(`${reason}：全双工 WebSocket 依赖同源 OAuth 登录 Cookie（浏览器 WS 不能自定义 Authorization），请先登录软工集市`, "err", 5600);
    openAuthModal("全双工 Computer Use 使用 WebSocket，需要先通过软工集市登录（同源 Cookie）。");
  }
}

function stopSession() {
  if (readyAt && Date.now() - readyAt < 1200) {
    showToast("会话刚刚建立，如需结束请稍后再点一次", "info", 1600);
    return;
  }
  wsManualClose = true;
  wsSend({ type: "session.close" });
  cleanupWs();
  status.value = "idle";
  muted.value = false;
  autoPaused.value = false;
  closeDiag.value = null;
  sessionCloseDiag.value = null;
  lastDiagError.value = "";
}

function copyDiag() {
  const info = {
    wsUrl: wsUrl.value,
    status: status.value,
    closeDiag: closeDiag.value,
    sessionClose: sessionCloseDiag.value,
    lastError: lastDiagError.value,
    auth: { sso: !!auth.ssoUser, tokenSet: !!auth.token },
    at: new Date().toISOString(),
  };
  const text = JSON.stringify(info, null, 2);
  if (navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(text).then(() => showToast("已复制连接诊断信息", "ok")).catch(() => showToast(text, "info", 6000));
  } else {
    showToast(text, "info", 6000);
  }
}

function toggleMute() {
  muted.value = !muted.value;
  if (muted.value) level.value = 0;
  else resetResampler();
}

function interruptNow() {
  stopPlayback();
  for (const id of unitStates.keys()) suppressedAudio.add(id);
  for (const id of inFlightMainIds) {
    staleIds.add(id);
    suppressedAudio.add(id);
    suppressedAudio.add(`preempt_${id}`);
  }
  for (const id of unitStates.keys()) {
    suppressedAudio.add(id);
    staleIds.add(baseId(id));
  }
  autoPaused.value = true;
  showToast("已打断当前语音/桌面操作，并暂停自动截图循环（可点「继续自动操作」恢复）", "info", 3600);
}

function resumeAuto() {
  autoPaused.value = false;
  taskDone.value = false;
  if (sessionReady.value && status.value === "ready") {
    sendScreenshotUnit({
      reason: "resume",
      taskText: "用户已恢复自动操作：请根据当前最新桌面截图继续执行任务，完成后调用 task_complete。",
    });
  }
}

function resetDesktop() {
  desktop?.reset();
  showToast("虚拟桌面已重置", "ok");
  if (sessionReady.value && status.value === "ready" && !autoPaused.value) {
    sendScreenshotUnit({
      reason: "reset",
      taskText: "桌面已重置，请根据最新截图重新开始当前任务。",
    });
  }
}

function clearLogs() {
  recordedSteps.value = [];
  turns.value = [];
  turnByGid = new Map();
  pendingUserTurn = null;
  actionChain = Promise.resolve();
}

async function copyWsUrl() {
  try {
    await navigator.clipboard.writeText(wsUrl.value);
    showToast(`已复制 WebSocket URL：${wsUrl.value}`, "ok");
  } catch {
    showToast(wsUrl.value, "info", 5000);
  }
}

function applyPreset(p) {
  task.value = p.task;
}

function openImage(src) {
  openLightbox(src);
}

onMounted(() => {
  if (canvas.value) desktop = new VirtualDesktop(canvas.value);
});
onBeforeUnmount(() => {
  wsManualClose = true;
  cleanupWs();
});
</script>

<template>
  <section class="omni-view" data-view="duplex-cu" data-testid="omni-duplex-cu">
    <div class="grid omni-duplex-grid">
      <div class="card">
        <div class="card-h">
          <div>
            <h2>全双工 Computer Use <span class="muted" style="font-weight:400;font-size:12px">边说边操作（类 SkyDive）</span></h2>
            <p class="omni-sub">
              同一 WebSocket（<code>/backend</code> FC full_duplex）持续双向音频 16kHz PCM + server_vad + 24kHz 语音回复，
              同时屏幕截图 + <code>computer_action</code> 工具循环操作虚拟桌面；可随时语音插话打断/改任务。
            </p>
          </div>
          <span class="pill" :class="statusPillClass">{{ badgeText }}</span>
        </div>

        <div v-if="status === 'error' || closeDiag || sessionCloseDiag" class="omni-error-box" style="margin-bottom:10px;flex-direction:column;align-items:stretch;gap:6px" data-testid="omni-duplex-diag">
          <div style="display:flex;gap:6px;align-items:center"><Icon name="close" :size="14" /><strong>全双工会话已断开 / 未建立</strong></div>
          <div class="mono" style="font-size:11px;line-height:1.55;word-break:break-word">
            <div v-if="closeDiag">
              close code={{ closeDiag.code ?? "-" }} · reason={{ closeDiag.reason || "(empty)" }} · clean={{ closeDiag.wasClean ?? "-" }}
              · 持续 {{ ((closeDiag.durationMs || 0) / 1000).toFixed(1) }}s · 收到 {{ closeDiag.events ?? 0 }} 个事件（最后 {{ closeDiag.lastEvent || "-" }}）
            </div>
            <div v-if="sessionCloseDiag">
              session.closed：reason={{ sessionCloseDiag.reason || "-" }} · message={{ sessionCloseDiag.message || "-" }}
            </div>
            <div v-if="lastDiagError">{{ lastDiagError }}</div>
          </div>
          <div class="btn-row">
            <button type="button" class="btn sm" @click="copyDiag"><Icon name="copy" :size="12" /> 复制诊断</button>
            <button v-if="status === 'error'" type="button" class="btn sm primary" data-testid="omni-duplex-retry" @click="startSession()"><Icon name="refresh" :size="12" /> 重试连接</button>
          </div>
        </div>

        <div v-if="!auth.ssoUser" class="omni-error-box" style="margin-bottom:10px">
          <Icon name="lock" :size="14" />
          <span>
            全双工 WebSocket 需要同源 OAuth 登录 Cookie（浏览器 WebSocket 无法自定义 Authorization；API Token 仅用于 HTTP）。
            <a href="/auth/login?next=/omni" style="color:inherit;text-decoration:underline">先登录软工集市</a>
          </span>
        </div>

        <div class="omni-chips">
          <button v-for="p in presets" :key="p.label" type="button" class="chip" :disabled="status === 'connecting'" @click="applyPreset(p)">{{ p.label }}</button>
        </div>

        <div class="omni-canvas-frame">
          <canvas ref="canvas" width="960" height="600" aria-label="虚拟桌面" data-testid="omni-duplex-canvas"></canvas>
        </div>

        <div class="omni-agent-runbar" style="margin-top:10px">
          <input v-model="task" type="text" placeholder="输入桌面任务，或点上方预设…" :disabled="status === 'connecting'" @keydown.enter="startTaskFromInput" />
          <GlassSelect v-model="maxSteps" :options="maxStepOptions" size="sm" min-width="110px" />
          <template v-if="status === 'idle' || status === 'error'">
            <button type="button" class="btn primary" data-testid="omni-duplex-start" @click="startSession()">
              <Icon name="mic" :size="14" /> 开始全双工会话
            </button>
          </template>
          <template v-else-if="status === 'connecting'">
            <button type="button" class="btn primary" disabled data-testid="omni-duplex-connecting">
              <Icon name="loader" :size="14" class="ico-spin" /> 正在连接…
            </button>
          </template>
          <template v-else>
            <button type="button" class="btn danger" data-testid="omni-duplex-stop" @click="stopSession">
              <Icon name="stop" :size="13" /> 结束会话
            </button>
            <button type="button" class="btn" @click="startTaskFromInput">
              <Icon name="send" :size="13" /> 发送当前任务
            </button>
          </template>
        </div>

        <div class="omni-agent-runbar" style="margin-top:8px;align-items:center">
          <button type="button" class="btn sm" :disabled="status !== 'ready'" :class="{ 'active-seg': muted }" @click="toggleMute">
            <Icon :name="muted ? 'volume' : 'mic'" :size="13" /> {{ muted ? "恢复麦克风" : "静音麦克风" }}
          </button>
          <button type="button" class="btn sm" :disabled="status !== 'ready'" @click="interruptNow">
            <Icon name="stop" :size="13" /> 打断语音/暂停自动
          </button>
          <button type="button" class="btn sm" :disabled="status !== 'ready'" :class="{ 'active-seg': !autoPaused }" @click="autoPaused ? resumeAuto() : (autoPaused = true)">
            <Icon :name="autoPaused ? 'play' : 'stop'" :size="12" /> {{ autoPaused ? "继续自动操作" : "暂停自动操作" }}
          </button>
          <button type="button" class="btn sm" :disabled="status === 'connecting'" @click="resetDesktop">重置桌面</button>
          <button type="button" class="btn sm" :disabled="!recordedSteps.length && !turns.length" @click="clearLogs">清空记录</button>
          <span class="pill mono" :class="status === 'ready' ? 'ok' : ''">{{ status === 'ready' ? (muted ? "麦克风静音" : "实时聆听") : status }}</span>
          <span class="pill mono" v-if="playing">播放中</span>
          <span class="pill info mono" v-if="acting">操作中</span>
        </div>

        <p class="omni-hint muted">
          <strong>有点要提示：</strong>建议佩戴耳机，避免扬声器回声触发服务端 VAD 自打断。状态：{{ statusText }}
          · WS 地址 <code>{{ wsUrl }}</code>
          <button type="button" class="chip" style="height:24px;font-size:11px;margin-left:6px" @click="copyWsUrl"><Icon name="copy" :size="11" /> 复制</button>
          <a class="btn sm" href="#/info" style="margin-left:6px"><Icon name="info" :size="12" /> 能力与说明</a>
        </p>
        <div class="omni-voice-transcript" style="margin:8px 0 0;max-height:120px">
          <div v-if="!turns.length" class="muted" style="font-size:11.5px">实时字幕（口语回复 / 思考摘要）会显示在右侧；使用耳机体验更佳。</div>
          <div v-for="t in turns" :key="t.id" class="v-turn" :class="t.role">
            <span class="v-role">{{ t.role === "user" ? "你" : "MiniCPM-o" }}</span>
            <div class="v-body">
              <div class="v-text">{{ t.text || (t.thinking ? "思考中…" : t.loading ? "…" : "") }}</div>
              <div v-if="t.error" class="omni-error-text"><Icon name="close" :size="12" /> {{ t.error }}</div>
            </div>
          </div>
        </div>
      </div>

      <div class="omni-duplex-side">
        <div class="card">
          <div class="card-h">
            <h2>实时对话 / 语音字幕</h2>
            <span class="pill mini mono">{{ turns.length }} 条</span>
          </div>
          <div ref="turnEl" class="omni-duplex-turns">
            <div v-if="!turns.length" class="muted omni-empty-text">
              点击「开始全双工会话」：模型会边听你说话、边看桌面截图并执行动作；随时开口即可插话打断或改任务。
            </div>
            <div v-for="t in turns" :key="t.id" class="v-turn" :class="t.role">
              <span class="v-role">{{ t.role === "user" ? "你" : "MiniCPM-o" }}</span>
              <div class="v-body">
                <div v-if="t.role === 'user'" class="v-text">{{ t.text }}</div>
                <div v-else>
                  <div v-if="t.loading && !t.text && !t.think" class="omni-typing"><i></i><i></i><i></i></div>
                  <div v-if="t.text" class="v-text">{{ t.text }}</div>
                  <details v-if="t.think" class="omni-think-detail">
                    <summary class="muted">思考 <span v-if="t.thinking">中…</span></summary>
                    <pre>{{ t.think.slice(-600) }}</pre>
                  </details>
                  <div v-if="t.error" class="omni-error-text"><Icon name="close" :size="12" /> {{ t.error }}</div>
                </div>
                <div v-if="t.mode" class="omni-msg-meta mono">
                  <span>{{ t.mode === "voice-preempt" ? "preempt 语音插话" : t.mode === "voice" ? "语音" : t.mode === "summary" ? "总结" : "桌面任务" }}</span>
                  <span v-if="t.gid">· {{ t.gid }}</span>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-h">
            <h2>桌面操作轨迹</h2>
            <span class="pill mini mono">{{ recordedSteps.length }} 步</span>
          </div>
          <div class="omni-steps-list" style="max-height:380px">
            <div v-if="!recordedSteps.length" class="muted omni-empty-text">
              开始后，这里显示模型通过 <code>computer_action</code> 执行的动作、结果与前后截图。
            </div>
            <div v-for="s in recordedSteps" :key="s.n" class="omni-step-card" :class="{ error: !s.ok, cancelled: s.cancelled }">
              <div class="step-head">
                <span class="step-no mono">STEP {{ s.n }}</span>
                <span class="pill mini mono" :class="s.cancelled ? 'warn' : s.ok ? 'ok' : 'err'">{{ s.cancelled ? "已取消" : s.ok ? "OK" : "ERR" }}</span>
              </div>
              <div class="step-text mono">{{ s.desc }}</div>
              <div class="step-result">{{ s.result }}</div>
              <div v-if="s.thumbBefore || s.thumbAfter" class="step-thumbs">
                <button v-if="s.thumbBefore" type="button" class="step-thumb" title="操作前" @click="openImage(s.thumbBefore)">
                  <img :src="s.thumbBefore" alt="操作前截图" /><span>操作前</span>
                </button>
                <button v-if="s.thumbAfter" type="button" class="step-thumb" title="操作后" @click="openImage(s.thumbAfter)">
                  <img :src="s.thumbAfter" alt="操作后截图" /><span>操作后</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-h"><h2>参数与提示</h2></div>
          <div class="omni-form-grid">
            <div class="field">
              <label>VAD 静音判定</label>
              <GlassSelect v-model="vadSilence" :options="silenceOptions" size="sm" />
            </div>
            <div class="field">
              <label>语音 seed（TTS）</label>
              <GlassSelect v-model="ttsSeed" :options="seedOptions" size="sm" />
            </div>
          </div>
          <ul class="omni-info-list" style="margin-top:10px">
            <li>同一 <code>/backend</code> FC 会话：<code>input.audio.start(16000, vad)</code> 持续上传 16kHz PCM16；服务端 VAD 断句后自动作为 FC unit 处理。</li>
            <li>模型语音：<code>response.spoken.delta</code>（text 增量 + 24kHz float32 PCM base64）；语音一响即播，用户说话 <code>input.audio.speech_started</code> 立即停播并忽略旧分支迟到音频。</li>
            <li>桌面：每步发截图（<code>input.append.video_frames</code>）+ <code>standalone_event</code>；<code>response.tool_call.done</code> 后本地执行并回传 <code>tool_result</code>，提交后自动发下一张截图。</li>
            <li>并发：FC unit 运行中说话时引擎 fork <code>preempt_*</code> 子会话；旧主分支工具调用会收到取消结果，不阻塞语音；已知限制：fork 分支历史暂不回并主分支（引擎侧特性）。</li>
          </ul>
          <p class="omni-hint muted">操作提示：按住/直接说话即可；说「停一下」「改成打开计算器」等可打断或改任务；也可点「打断语音/暂停自动」。建议使用 Chrome / Edge 并佩戴耳机。</p>
        </div>
      </div>
    </div>
  </section>
</template>
