<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import GlassSelect from "../../../src/components/ui/GlassSelect.vue";
import { renderMarkdown } from "../../../src/utils/markdown";
import { AuthError, voiceTurn } from "../api";
import { base64ToBlob, WavRecorder } from "../media";
import { showToast } from "../ui";

const WS_PATH = "/v1/realtime";

const mode = ref("idle"); // idle | ws | http
const wsState = ref("disconnected"); // disconnected | connecting | ready | error
const httpState = ref("idle"); // idle | listening | thinking | speaking
const wsPlaying = ref(false);
const wsGenerating = ref(false);
const sessionReady = ref(false);
const muted = ref(false);
const level = ref(0);
const transcript = ref([]);
const prompt = ref("请听我说话，用自然、简短的中文语音回复我。");
const voiceSeed = ref("42");
const vadSilence = ref(500);
const speed = ref(1);
const engineInfo = ref("");
const httpElapsed = ref(0);
const wsCloseDiag = ref(null);
const wsSessionCloseDiag = ref(null);
const wsLastError = ref("");

const seedOptions = [
  { value: "42", label: "默认音色 · seed 42" },
  { value: "7", label: "seed 7" },
  { value: "123", label: "seed 123" },
  { value: "2026", label: "seed 2026" },
  { value: "9527", label: "seed 9527" },
];
const silenceOptions = [
  { value: 300, label: "300 ms" },
  { value: 500, label: "500 ms" },
  { value: 800, label: "800 ms" },
  { value: 1200, label: "1200 ms" },
];
const speedLabel = computed(() => Number(speed.value).toFixed(1) + "×");
const wsUrl = computed(() => {
  const proto = typeof location !== "undefined" && location.protocol === "https:" ? "wss:" : "ws:";
  const host = typeof location !== "undefined" ? location.host : "ai.ssemarket.cn";
  return `${proto}//${host}${WS_PATH}`;
});
const badgeText = computed(() => {
  if (mode.value === "ws") {
    if (wsState.value === "connecting") return "WS 连接中…";
    if (wsState.value === "ready") return muted.value ? "WS 已连接 · 麦克风静音" : "WS 全双工 · 实时聆听";
    return "WS 连接异常";
  }
  if (mode.value === "http") {
    return { idle: "HTTP 音频回合 · 待机", listening: "HTTP · 正在听…", thinking: "HTTP · 思考中…", speaking: "HTTP · 正在播放…" }[httpState.value];
  }
  return "待机";
});
const orbState = computed(() => {
  if (mode.value === "ws") {
    if (wsPlaying.value) return "speaking";
    if (wsGenerating.value) return "thinking";
    return wsState.value === "ready" ? "listening" : "";
  }
  if (mode.value === "http") {
    if (httpState.value === "speaking") return "speaking";
    if (httpState.value === "thinking") return "thinking";
    return httpState.value === "listening" ? "listening" : "";
  }
  return "";
});
const statusText = computed(() => {
  if (mode.value === "ws") {
    if (wsState.value === "connecting") return "正在连接同源 /v1/realtime WebSocket…";
    if (wsState.value === "ready") {
      if (wsPlaying.value) return "正在播放 24kHz 语音回复… 直接说话即可打断（barge-in）";
      if (wsGenerating.value) return "模型正在思考并生成语音…";
      return muted.value ? "麦克风已静音（取消静音后继续实时发送 PCM）" : "正在实时聆听… 停顿 0.5s 自动断句并由 server_vad 触发回复";
    }
    return "WebSocket 未就绪";
  }
  if (mode.value === "http") {
    if (httpState.value === "listening") return `正在录音（16kHz WAV）… ${httpElapsed.value.toFixed(1)}s`;
    if (httpState.value === "thinking") return "正在通过 HTTP 音频回合请求模型…";
    if (httpState.value === "speaking") return "正在播放 24kHz 语音回复… 点击话筒可打断";
    return "HTTP 音频回合待机：点击话筒开始说话";
  }
  return "点击「开始全双工语音对话」连接 WebSocket，或使用 HTTP 音频回合";
});

// ── WebSocket full-duplex state ─────────────────────────────────────
let ws = null;
let wsManualClose = false;
let wsSessionCreated = false;
let connectTimer = null;
let sessionUpdateTimer = null;
let audioCtx = null;
let mediaStream = null;
let sourceNode = null;
let procNode = null;
let muteNode = null;
let playNextAt = 0;
const activeSources = new Set();
let resampleCarry = new Float32Array(0);
let resamplePos = 0;
let currentRid = null;
let suppressRid = null;
let currentRidTurn = null;
let pendingUserTurn = null;
let turnSeq = 0;
let wsStartedAt = 0;
let wsReadyAt = 0;
let wsEventCount = 0;
let wsLastEventType = "";

// ── HTTP audio-turn fallback state ─────────────────────────────────
let httpRecorder = null;
let httpAbort = null;
let httpAudioEl = null;
let httpTimer = null;

function nextTurnId() {
  turnSeq += 1;
  return `t${Date.now()}-${turnSeq}`;
}

function addTurn(role, text, extra = {}) {
  const t = { id: nextTurnId(), role, text, loading: false, aborted: false, error: "", ...extra };
  transcript.value = [...transcript.value, t];
  return transcript.value[transcript.value.length - 1];
}

function findTurnByRid(rid) {
  if (!rid) return null;
  for (let i = transcript.value.length - 1; i >= 0; i--) {
    const t = transcript.value[i];
    if (t.rid === rid) return t;
  }
  return null;
}

function b64FromInt16(i16) {
  const bytes = new Uint8Array(i16.buffer, i16.byteOffset, i16.byteLength);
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
  return b64FromInt16(i16);
}

function resetResampler() {
  resampleCarry = new Float32Array(0);
  resamplePos = 0;
}

/** Streaming linear resampler (carries fractional phase across ScriptProcessor blocks). */
function resampleTo24k(input, inRate) {
  if (inRate === 24000) return input;
  const ratio = inRate / 24000;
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

function enqueuePcm24k(b64) {
  if (!audioCtx || !b64) return;
  let bin;
  try {
    bin = atob(b64);
  } catch {
    return;
  }
  const n = bin.length >> 1;
  if (!n) return;
  const f32 = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const lo = bin.charCodeAt(i * 2);
    const hi = bin.charCodeAt(i * 2 + 1);
    let v = lo | (hi << 8);
    if (v >= 0x8000) v -= 0x10000;
    f32[i] = v / 32768;
  }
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
    wsPlaying.value = true;
    src.onended = () => {
      activeSources.delete(src);
      if (!activeSources.size) wsPlaying.value = false;
    };
  } catch {
    /* audio context may be interrupted */
  }
}

function stopWsPlayback() {
  for (const src of [...activeSources]) {
    try {
      src.stop();
    } catch {
      /* ignore */
    }
  }
  activeSources.clear();
  playNextAt = 0;
  wsPlaying.value = false;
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

function sendSessionUpdate() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  wsSend({
    type: "session.update",
    session: {
      instructions: prompt.value.trim() || "请听我说话，用自然、简短的中文语音回复我。",
      modalities: ["audio", "text"],
      voice: voiceSeed.value,
      input_audio_format: "pcm16",
      output_audio_format: "pcm16",
      turn_detection: {
        type: "server_vad",
        threshold: 0.5,
        silence_duration_ms: Number(vadSilence.value) || 500,
        prefix_padding_ms: 200,
        min_speech_ms: 120,
        sample_rate: 24000,
      },
    },
  });
}

function scheduleSessionUpdate() {
  if (mode.value !== "ws" || wsState.value !== "ready") return;
  clearTimeout(sessionUpdateTimer);
  sessionUpdateTimer = setTimeout(() => sendSessionUpdate(), 250);
}

function handleWsEvent(ev) {
  const t = ev?.type;
  if (!t) return;
  wsEventCount += 1;
  wsLastEventType = t;
  if (t === "session.created") {
    wsSessionCreated = true;
    sendSessionUpdate();
    clearTimeout(connectTimer);
    connectTimer = setTimeout(() => {
      if (mode.value === "ws" && seekReadyFalse()) handleWsFailure("等待 session.updated 超时");
    }, 8000);
    return;
  }
  if (t === "session.updated") {
    sessionReady.value = true;
    wsReadyAt = Date.now();
    wsState.value = "ready";
    clearTimeout(connectTimer);
    connectTimer = null;
    return;
  }
  if (t === "input_audio_buffer.speech_started") {
    // Barge-in: stop any playing audio immediately; server cancels in-flight response.
    stopWsPlayback();
    if (currentRid) suppressRid = currentRid;
    if (currentRidTurn && currentRidTurn.loading) {
      currentRidTurn.aborted = true;
    }
    pendingUserTurn = addTurn("user", "🎤 正在说话…", { live: true, mode: "ws" });
    return;
  }
  if (t === "input_audio_buffer.speech_stopped") {
    if (pendingUserTurn) {
      pendingUserTurn.text = "🎤 语音输入（WS 实时）";
      pendingUserTurn.live = false;
    }
    return;
  }
  if (t === "input_audio_buffer.committed" || (t === "conversation.item.created" && ev.item?.role === "user")) {
    if (pendingUserTurn) {
      pendingUserTurn.text = "🎤 语音输入（WS 实时）";
      pendingUserTurn.live = false;
    }
    return;
  }
  if (t === "input_audio_buffer.speech_dropped") {
    if (pendingUserTurn) pendingUserTurn.text = "🎤 噪声已忽略";
    pendingUserTurn = null;
    return;
  }
  if (t === "response.created") {
    const rid = ev.response?.id || "";
    currentRid = rid;
    if (suppressRid === rid) suppressRid = null;
    currentRidTurn = addTurn("assistant", "", { loading: true, rid, mode: "ws" });
    wsGenerating.value = true;
    return;
  }
  if (t === "response.audio_transcript.delta" || t === "response.output_text.delta") {
    const evRid = ev.response_id || currentRid;
    if (suppressRid && evRid === suppressRid) return;
    const turn = findTurnByRid(evRid) || currentRidTurn;
    if (turn) turn.text += String(ev.delta || "");
    return;
  }
  if (t === "response.audio_transcript.done") {
    const turn = findTurnByRid(ev.response_id || currentRid) || currentRidTurn;
    if (turn && ev.transcript) turn.text = String(ev.transcript);
    return;
  }
  if (t === "response.audio.delta") {
    const evRid = ev.response_id || currentRid;
    if (suppressRid && evRid === suppressRid) return;
    if (currentRid && evRid && evRid !== currentRid) return;
    enqueuePcm24k(ev.delta || "");
    return;
  }
  if (t === "response.done") {
    const rid = ev.response?.id || currentRid;
    const status = ev.response?.status || "completed";
    const turn = findTurnByRid(rid) || currentRidTurn;
    if (turn) {
      turn.loading = false;
      if (!turn.text) turn.text = status === "cancelled" ? "（已打断）" : "（仅语音回复）";
      if (status === "cancelled" || turn.aborted) turn.aborted = true;
      if (status === "failed") turn.error = "模型响应失败";
    }
    if (rid === currentRid) {
      currentRid = null;
      currentRidTurn = null;
      wsGenerating.value = false;
    }
    return;
  }
  if (t === "error") {
    const msg = typeof ev.error === "string" ? ev.error : ev.error?.message || ev.message || "WebSocket 错误";
    const turn = currentRidTurn;
    if (turn) {
      turn.loading = false;
      turn.error = msg;
    } else {
      addTurn("assistant", "⚠️ " + msg, { error: true, mode: "ws" });
    }
    wsGenerating.value = false;
    showToast(`语音对话出错：${msg}`, "err", 4600);
    return;
  }
  if (t === "session.closed") {
    if (ev.reason && ev.reason !== "client_close") {
      wsSessionCloseDiag.value = { reason: ev.reason || "", message: ev.message || "", session_id: ev.session_id || "" };
      wsLastError.value = `session.closed ${ev.reason}${ev.message ? ": " + ev.message : ""}`;
      console.warn("[voice] session.closed", wsSessionCloseDiag.value);
      showToast(`会话关闭：${ev.reason}${ev.message ? " · " + ev.message : ""}`, "err", 5200);
      try {
        ws?.close();
      } catch {
        /* ignore */
      }
    }
  }
}

function seekReadyFalse() {
  return !sessionReady.value;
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
    if (!sessionReady.value || !ws || ws.readyState !== WebSocket.OPEN) return;
    const f24 = resampleTo24k(input, audioCtx.sampleRate);
    if (!f24.length) return;
    const b64 = float32ToPcm16Base64(f24);
    wsSend({ type: "input_audio_buffer.append", audio: b64 });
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
  wsPlaying.value = false;
  level.value = 0;
}

function cleanupWs(closeSocket = true) {
  clearTimeout(connectTimer);
  connectTimer = null;
  clearTimeout(sessionUpdateTimer);
  sessionUpdateTimer = null;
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
  stopWsPlayback();
  stopMic();
  sessionReady.value = false;
  wsSessionCreated = false;
  wsState.value = "disconnected";
  wsGenerating.value = false;
  currentRid = null;
  suppressRid = null;
  currentRidTurn = null;
  pendingUserTurn = null;
}

function cleanupHttp() {
  clearInterval(httpTimer);
  httpTimer = null;
  if (httpRecorder) {
    try {
      httpRecorder.abort();
    } catch {
      /* ignore */
    }
    httpRecorder = null;
  }
  try {
    httpAbort?.abort();
  } catch {
    /* ignore */
  }
  httpAbort = null;
  if (httpAudioEl) {
    try {
      httpAudioEl.pause();
    } catch {
      /* ignore */
    }
    httpAudioEl = null;
  }
  httpElapsed.value = 0;
  if (mode.value === "http") httpState.value = "idle";
}

function enterHttpFallback(reason = "") {
  cleanupWs();
  mode.value = "http";
  httpState.value = "idle";
  wsState.value = "fallback";
  if (reason) showToast(reason, "info", 4200);
}

function handleWsFailure(reason) {
  if (wsManualClose) return;
  wsLastError.value = String(reason || "WebSocket 不可用");
  console.warn("[voice] ws failure:", wsLastError.value);
  cleanupWs();
  showToast(`${reason || "WebSocket 不可用"}，已自动切换到 HTTP 音频回合`, "info", 4600);
  mode.value = "http";
  httpState.value = "idle";
  wsState.value = "fallback";
}

async function startWs() {
  if (mode.value === "ws" && wsState.value !== "error") return;
  cleanupHttp();
  cleanupWs();
  if (!("WebSocket" in window)) {
    enterHttpFallback("当前浏览器不支持 WebSocket");
    return;
  }
  wsManualClose = false;
  mode.value = "ws";
  wsState.value = "connecting";
  sessionReady.value = false;
  wsSessionCreated = false;
  muted.value = false;
  wsStartedAt = Date.now();
  wsReadyAt = 0;
  wsEventCount = 0;
  wsLastEventType = "";
  wsCloseDiag.value = null;
  wsSessionCloseDiag.value = null;
  wsLastError.value = "";
  try {
    await startMic();
  } catch (e) {
    cleanupWs();
    mode.value = "idle";
    showToast(`无法使用麦克风：${e.message || e}（需要 HTTPS 与麦克风权限）`, "err", 4800);
    return;
  }
  const url = wsUrl.value;
  let sock;
  try {
    sock = new WebSocket(url);
  } catch (e) {
    handleWsFailure(`无法创建 WebSocket：${e.message || e}`);
    return;
  }
  ws = sock;
  connectTimer = setTimeout(() => {
    if (mode.value === "ws" && !sessionReady.value) handleWsFailure("WebSocket 握手超时");
  }, 12000);
  sock.onopen = () => {
    if (ws !== sock) return;
    wsState.value = "connecting";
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
        wsLastError.value = `event handler error (${msg.type || "?"}): ${err?.message || err}`;
        console.error("[voice] event handler error", err);
      }
    }
  };
  sock.onerror = () => {
    if (ws !== sock) return;
    if (!sessionReady.value) {
      // 401/403 or network error; onclose will trigger fallback
      wsState.value = "error";
      wsLastError.value = "WebSocket onerror (握手/鉴权/网络)";
    }
  };
  sock.onclose = (ev) => {
    if (ws !== sock) return;
    const wasReady = sessionReady.value;
    const info = {
      code: ev.code,
      reason: ev.reason || "",
      wasClean: !!ev.wasClean,
      durationMs: wsStartedAt ? Date.now() - wsStartedAt : 0,
      events: wsEventCount,
      lastEvent: wsLastEventType,
      sessionClose: wsSessionCloseDiag.value,
      manual: wsManualClose,
    };
    if (!wsManualClose) {
      wsCloseDiag.value = info;
      console.warn("[voice] websocket closed", info);
      if (!wasReady) {
        handleWsFailure(`WebSocket 握手/鉴权失败（close ${ev.code}${ev.reason ? " " + ev.reason : ""}）`);
      } else {
        wsLastError.value = `连接已断开 close=${ev.code}${ev.reason ? " " + ev.reason : ""} · 持续 ${(info.durationMs / 1000).toFixed(1)}s`;
        cleanupWs(false);
        showToast(`实时语音连接已断开（close ${ev.code}${ev.reason ? " " + ev.reason : ""}），已切换 HTTP 音频回合`, "info", 5200);
        mode.value = "http";
        httpState.value = "idle";
        wsState.value = "fallback";
      }
    }
  };
}

function stopWs() {
  if (wsReadyAt && Date.now() - wsReadyAt < 1200) {
    showToast("会话刚刚建立，如需结束请稍后再点一次", "info", 1600);
    return;
  }
  wsManualClose = true;
  wsSend({ type: "session.close" });
  cleanupWs();
  mode.value = "idle";
  wsState.value = "disconnected";
  muted.value = false;
  wsCloseDiag.value = null;
  wsSessionCloseDiag.value = null;
  wsLastError.value = "";
}

function copyWsDiag() {
  const info = {
    wsUrl: wsUrl.value,
    mode: mode.value,
    wsState: wsState.value,
    closeDiag: wsCloseDiag.value,
    sessionClose: wsSessionCloseDiag.value,
    lastError: wsLastError.value,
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

function startHttpMode() {
  cleanupWs();
  cleanupHttp();
  mode.value = "http";
  httpState.value = "idle";
}

function soloPlay(el) {
  document.querySelectorAll("audio").forEach((a) => {
    if (a !== el) {
      try {
        a.pause();
      } catch {
        /* ignore */
      }
    }
  });
  return el.play().catch(() => {});
}

// ── HTTP audio-turn fallback (16k WAV → input_audio → 24k WAV) ─────
function startHttpTimer() {
  clearInterval(httpTimer);
  const started = performance.now();
  httpElapsed.value = 0;
  httpTimer = setInterval(() => {
    httpElapsed.value = (performance.now() - started) / 1000;
  }, 120);
}

async function startHttpListening() {
  if (httpState.value === "thinking") return;
  try {
    const rec = new WavRecorder({
      sampleRate: 16000,
      silenceMs: 1500,
      maxDurationMs: 30000,
      voiceThreshold: 0.012,
      onSilence: () => {
        if (httpRecorder === rec) finishHttpAndSend();
      },
      onMax: () => {
        if (httpRecorder === rec) finishHttpAndSend();
      },
    });
    await rec.start();
    httpRecorder = rec;
    httpState.value = "listening";
    startHttpTimer();
  } catch (e) {
    showToast(`无法使用麦克风：${e.message || e}（需要 HTTPS 与浏览器麦克风权限）`, "err", 4800);
    httpState.value = "idle";
  }
}

async function finishHttpAndSend() {
  if (!httpRecorder) return;
  const rec = httpRecorder;
  httpRecorder = null;
  clearInterval(httpTimer);
  httpTimer = null;
  httpState.value = "thinking";
  try {
    const res = await rec.stop();
    if (!res || res.durationSec < 0.35) {
      showToast("录音太短，请再试一次", "info");
      httpState.value = "idle";
      return;
    }
    await sendHttpTurn(res);
  } catch (e) {
    showToast(`录音处理失败：${e.message || e}`, "err");
    httpState.value = "idle";
  }
}

async function sendHttpTurn(rec) {
  const userTurn = addTurn("user", `HTTP 音频回合 · ${rec.durationSec.toFixed(1)} 秒 · 16kHz WAV`, {
    audioUrl: rec.dataUrl,
    mode: "http",
  });
  const assistantTurn = addTurn("assistant", "", { loading: true, mode: "http" });
  httpAbort = new AbortController();
  const started = performance.now();
  try {
    const j = await voiceTurn({
      audioBase64: rec.base64,
      format: "wav",
      prompt: prompt.value.trim(),
      voice: voiceSeed.value,
      speed: Number(speed.value) || 1,
      signal: httpAbort.signal,
    });
    if (!j.text && !j.audio) throw new Error("模型没有返回内容");
    assistantTurn.text = j.text || "（仅语音回复）";
    assistantTurn.loading = false;
    assistantTurn.elapsed = (performance.now() - started) / 1000;
    assistantTurn.usage = j.usage || null;
    if (j.audio?.data) {
      const blob = base64ToBlob(j.audio.data, j.audio.mime || "audio/wav");
      const url = URL.createObjectURL(blob);
      assistantTurn.audioUrl = url;
      assistantTurn.audioFormat = j.audio.format || "wav";
      await nextTick();
      const el = document.querySelector(`audio[data-turn="${assistantTurn.id}"]`);
      if (el) {
        httpAudioEl = el;
        el.addEventListener("ended", () => {
          if (httpAudioEl === el) {
            httpAudioEl = null;
            if (mode.value === "http" && httpState.value === "speaking") httpState.value = "idle";
          }
        });
        httpState.value = "speaking";
        soloPlay(el).catch(() => {
          if (mode.value === "http") httpState.value = "idle";
        });
      } else if (mode.value === "http") {
        httpState.value = "idle";
      }
    } else if (mode.value === "http") {
      httpState.value = "idle";
    }
    void userTurn;
  } catch (e) {
    if (e?.name === "AbortError") {
      assistantTurn.loading = false;
      assistantTurn.aborted = true;
      assistantTurn.text = assistantTurn.text || "已停止";
      if (mode.value === "http") httpState.value = "idle";
    } else {
      assistantTurn.loading = false;
      assistantTurn.error = e?.message || String(e);
      if (!(e instanceof AuthError)) showToast(`语音回合失败：${assistantTurn.error}`, "err", 4800);
      if (mode.value === "http") httpState.value = "idle";
    }
  } finally {
    httpAbort = null;
  }
}

async function toggleHttpTalk() {
  if (mode.value !== "http") {
    startHttpMode();
  }
  if (httpState.value === "idle") {
    await startHttpListening();
  } else if (httpState.value === "listening") {
    await finishHttpAndSend();
  } else if (httpState.value === "speaking") {
    if (httpAudioEl) {
      try {
        httpAudioEl.pause();
        httpAudioEl.currentTime = 0;
      } catch {
        /* ignore */
      }
      httpAudioEl = null;
    }
    if (mode.value === "http") httpState.value = "idle";
    await startHttpListening();
  } else if (httpState.value === "thinking") {
    httpAbort?.abort();
    if (mode.value === "http") httpState.value = "idle";
  }
}

function stopHttp() {
  if (httpState.value === "listening") {
    if (httpRecorder) {
      const rec = httpRecorder;
      httpRecorder = null;
      rec.stop().catch(() => {});
    }
    clearInterval(httpTimer);
    httpTimer = null;
    if (mode.value === "http") httpState.value = "idle";
    showToast("已取消本次录音", "info");
    return;
  }
  if (httpState.value === "thinking") {
    httpAbort?.abort();
    if (mode.value === "http") httpState.value = "idle";
    return;
  }
  if (httpState.value === "speaking") {
    if (httpAudioEl) {
      try {
        httpAudioEl.pause();
        httpAudioEl.currentTime = 0;
      } catch {
        /* ignore */
      }
      httpAudioEl = null;
    }
    if (mode.value === "http") httpState.value = "idle";
  }
}

function clearAll() {
  if (mode.value === "ws") stopWs();
  cleanupHttp();
  transcript.value = [];
  mode.value = "idle";
  wsState.value = "disconnected";
  httpState.value = "idle";
}

async function copyWsUrl() {
  try {
    await navigator.clipboard.writeText(wsUrl.value);
    showToast(`已复制 WebSocket URL：${wsUrl.value}`, "ok");
  } catch {
    showToast(wsUrl.value, "info", 5000);
  }
}

onMounted(() => {
  engineInfo.value = "优先 /v1/realtime WebSocket 全双工（24kHz PCM16 + server_vad + barge-in）；自动回退 HTTP 音频回合。";
});
onBeforeUnmount(() => {
  wsManualClose = true;
  cleanupWs();
  cleanupHttp();
});
</script>

<template>
  <section class="omni-view" data-view="voice" data-testid="omni-voice">
    <div class="grid g-2 omni-voice-grid">
      <div class="card omni-voice-stage">
        <div class="card-h">
          <div>
            <h2>语音对话</h2>
            <p class="omni-sub">
              真·全双工：WebSocket <code>/v1/realtime</code>（24kHz PCM16 流式上传 + server_vad 自动断句 + barge-in 打断），不可用时自动回退 HTTP 音频回合。
            </p>
          </div>
          <span class="pill" :class="mode === 'ws' && wsState === 'ready' ? 'ok' : mode ? 'info' : ''">{{ badgeText }}</span>
        </div>

        <div class="omni-voice-orb-wrap">
          <div class="omni-voice-orb" :class="orbState">
            <span class="vo-ring r1"></span><span class="vo-ring r2"></span><span class="vo-ring r3"></span>
            <span class="vo-core"><Icon :name="orbState === 'speaking' ? 'volume' : 'mic'" :size="30" /></span>
            <span class="vo-bars" :style="{ opacity: orbState === 'listening' ? 0.35 + level * 0.65 : 0.3 }"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>
          </div>
          <div class="omni-voice-status">{{ statusText }}</div>
        </div>

        <div class="omni-voice-controls">
          <template v-if="mode !== 'ws' && mode !== 'http'">
            <button type="button" class="btn primary omni-talk-btn" data-testid="omni-voice-start-ws" @click="startWs">
              <Icon name="mic" :size="16" />
              <span>开始全双工语音对话（WS）</span>
            </button>
            <button type="button" class="btn" data-testid="omni-voice-start-http" @click="startHttpMode">
              <Icon name="chat" :size="14" /> HTTP 音频回合
            </button>
          </template>
          <template v-else-if="mode === 'ws' && wsState === 'connecting'">
            <button type="button" class="btn primary omni-talk-btn" disabled data-testid="omni-voice-connecting">
              <Icon name="loader" :size="15" class="ico-spin" /> 正在连接…
            </button>
            <button type="button" class="btn" :class="{ 'active-seg': muted }" @click="toggleMute" :disabled="true">
              <Icon name="mic" :size="14" /> 静音麦克风
            </button>
          </template>
          <template v-else-if="mode === 'ws'">
            <button type="button" class="btn danger omni-talk-btn" data-testid="omni-voice-stop-ws" @click="stopWs">
              <Icon name="stop" :size="15" /> 结束全双工对话
            </button>
            <button type="button" class="btn" :class="{ 'active-seg': muted }" @click="toggleMute">
              <Icon :name="muted ? 'volume' : 'mic'" :size="14" /> {{ muted ? "恢复麦克风" : "静音麦克风" }}
            </button>
          </template>
          <template v-else>
            <button
              type="button"
              class="btn primary omni-talk-btn"
              :class="{ recording: httpState === 'listening' }"
              data-testid="omni-voice-talk"
              @click="toggleHttpTalk"
            >
              <Icon :name="httpState === 'listening' ? 'stop' : 'mic'" :size="16" />
              <span>
                {{ httpState === "idle" ? "点击说话（HTTP 回退）" : httpState === "listening" ? "说完了 · 发送" : httpState === "thinking" ? "思考中（点击可停止）" : "打断并说话" }}
              </span>
            </button>
            <button type="button" class="btn" :disabled="httpState === 'idle'" @click="stopHttp">停止</button>
            <button type="button" class="btn" title="重新尝试 WebSocket 全双工" @click="startWs">
              <Icon name="refresh" :size="13" /> 重试 WS
            </button>
          </template>
          <button type="button" class="btn" :disabled="!transcript.length" @click="clearAll">清空记录</button>
        </div>

        <div v-if="wsCloseDiag || wsSessionCloseDiag || wsLastError" class="omni-error-box" style="margin-top:10px;flex-direction:column;align-items:stretch;gap:6px" data-testid="omni-voice-diag">
          <div style="display:flex;gap:6px;align-items:center"><Icon name="close" :size="14" /><strong>WebSocket 语音连接诊断</strong></div>
          <div class="mono" style="font-size:11px;line-height:1.55;word-break:break-word">
            <div v-if="wsCloseDiag">close code={{ wsCloseDiag.code }} · reason={{ wsCloseDiag.reason || "(empty)" }} · clean={{ wsCloseDiag.wasClean }} · 持续 {{ ((wsCloseDiag.durationMs || 0) / 1000).toFixed(1) }}s · 收到 {{ wsCloseDiag.events }} 个事件（最后 {{ wsCloseDiag.lastEvent || "-" }}）</div>
            <div v-if="wsSessionCloseDiag">session.closed：reason={{ wsSessionCloseDiag.reason || "-" }} · message={{ wsSessionCloseDiag.message || "-" }}</div>
            <div v-if="wsLastError">{{ wsLastError }}</div>
          </div>
          <div class="btn-row">
            <button type="button" class="btn sm" @click="copyWsDiag"><Icon name="copy" :size="12" /> 复制诊断</button>
            <button type="button" class="btn sm primary" @click="startWs"><Icon name="refresh" :size="12" /> 重试 WS</button>
          </div>
        </div>

        <div class="omni-hint muted">
          <strong>协议：</strong>浏览器 WebSocket 无法自定义 <code>Authorization</code> 头，因此 WS 通道依赖同源 OAuth 登录 Cookie（网关校验会话并代持引擎 key）；仅设置 API Token 时 WS 握手会被 401 拒绝，页面会自动回退到可用 Authorization 头的 HTTP 音频回合。
          当前 WS 地址：<code>{{ wsUrl }}</code>
          <button type="button" class="chip" style="height:24px;font-size:11px;margin-left:6px" @click="copyWsUrl"><Icon name="copy" :size="11" /> 复制</button>
        </div>

        <div v-if="transcript.length" class="omni-voice-transcript">
          <div v-for="t in transcript" :key="t.id" class="v-turn" :class="t.role">
            <span class="v-role">{{ t.role === "user" ? "你" : "MiniCPM-o" }}</span>
            <div class="v-body">
              <div v-if="t.role === 'user'" class="v-text">{{ t.text }}</div>
              <div v-else>
                <div v-if="t.loading && !t.text" class="omni-typing"><i></i><i></i><i></i></div>
                <div v-else-if="t.text" class="ap-md" v-html="renderMarkdown(t.text)"></div>
                <div v-if="t.error" class="omni-error-text"><Icon name="close" :size="13" /> {{ t.error }}</div>
                <div v-if="t.aborted" class="omni-step-note muted">（已打断 / 取消，不再播放后续音频）</div>
              </div>
              <audio v-if="t.audioUrl" :data-turn="t.id" :src="t.audioUrl" controls preload="metadata" @play="soloPlay($event.target)"></audio>
              <div v-if="t.elapsed || t.mode" class="omni-msg-meta mono">
                <span v-if="t.mode">{{ t.mode === "ws" ? "/v1/realtime WS" : "HTTP audio turn" }}</span>
                <span v-if="t.elapsed">· {{ t.elapsed.toFixed(2) }}s</span>
                <span v-if="t.usage"> · 输入 {{ t.usage.prompt_tokens ?? "-" }} / 输出 {{ t.usage.completion_tokens ?? "-" }}</span>
              </div>
            </div>
          </div>
        </div>
        <div v-else class="muted omni-empty-text">
          点击「开始全双工语音对话（WS）」并允许麦克风权限：持续说话即可，停顿约 0.5 秒自动断句，模型 24kHz 语音回复；回复播放时直接开口说话即可打断（barge-in）。
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>语音参数</h2>
          <span class="pill" :class="wsState === 'ready' ? 'ok' : ''">{{ wsState === "ready" ? "/v1/realtime 已就绪" : "WS 未连接" }}</span>
        </div>
        <div class="field">
          <label>系统提示（instructions）</label>
          <textarea v-model="prompt" rows="3" @change="scheduleSessionUpdate"></textarea>
        </div>
        <div class="omni-form-grid" style="margin-top:12px">
          <div class="field">
            <label>音色（seed）</label>
            <GlassSelect v-model="voiceSeed" :options="seedOptions" size="md" @change="scheduleSessionUpdate" />
          </div>
          <div class="field">
            <label>VAD 静音判定（WS）</label>
            <GlassSelect v-model="vadSilence" :options="silenceOptions" size="md" @change="scheduleSessionUpdate" />
          </div>
        </div>
        <div class="field" style="margin-top:12px">
          <label>语速（HTTP 音频回合回退时生效） <span class="mono">{{ speedLabel }}</span></label>
          <input v-model.number="speed" type="range" min="0.5" max="2" step="0.1" />
        </div>
        <div class="omni-voice-tips">
          <h4>怎么试</h4>
          <ul>
            <li>登录软工集市后点击「开始全双工语音对话（WS）」，持续说话即可</li>
            <li>输入 24kHz PCM16 分片经 <code>input_audio_buffer.append</code> 上传；<code>server_vad</code> 自动断句并触发回复</li>
            <li>回复音频为 <code>response.audio.delta</code> base64 PCM16@24kHz，边收边播；说话立即打断播放</li>
            <li>WS 不可用（如仅使用 API Token）时会自动回退 HTTP 音频回合（16kHz WAV 往返）</li>
          </ul>
        </div>
        <div class="omni-hint muted">{{ engineInfo }}</div>
        <div class="btn-row" style="margin-top:12px">
          <a class="btn sm" href="https://ai.ssemarket.cn/skills/minicpmo-computer-use.md" target="_blank" rel="noopener">
            <Icon name="file" :size="13" /> 参考技能文档
          </a>
          <a class="btn sm primary" href="#/duplexcu">
            <Icon name="spark" :size="13" /> 边说边操作（全双工 CU）
          </a>
          <a class="btn sm" href="#/info">
            <Icon name="info" :size="13" /> 能力与说明
          </a>
        </div>
      </div>
    </div>
  </section>
</template>
