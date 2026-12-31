/** Same-origin MiniCPM-o API helpers (/v1/chat/completions, /auth/me, /v1/status). */
import { authHeaders, onAuthRequired } from "./auth";

export const OMNI_MODEL = "MiniCPM-o-5.5";
export const MAX_REQUEST_BYTES = 28 * 1024 * 1024; // gateway max_body_mb = 32

export class ApiError extends Error {
  constructor(message, { status = 0, code = "", detail = "" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

export class AuthError extends ApiError {
  constructor(message) {
    super(message || "对话需要先登录（软工集市账号）或填写 API Token", { status: 401, code: "NOT_LOGGED_IN" });
    this.name = "AuthError";
  }
}

function errMessage(j, fallback) {
  if (!j) return fallback;
  const e = j.error;
  if (typeof e === "string") return e;
  if (e && typeof e === "object") return e.message || e.code || fallback;
  return j.message || j.detail || fallback;
}

export async function postChat(payload, { signal } = {}) {
  const body = JSON.stringify(payload);
  if (body.length > MAX_REQUEST_BYTES) {
    throw new ApiError(
      `请求体过大（约 ${(body.length / 1048576).toFixed(1)} MB），超过网关单次上限 32 MB。请减少图片/视频大小或新开一轮对话。`,
      { status: 413, code: "PAYLOAD_TOO_LARGE" }
    );
  }
  let res;
  try {
    res = await fetch("/v1/chat/completions", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body,
      signal,
    });
  } catch (e) {
    if (e?.name === "AbortError") throw e;
    throw new ApiError(`网络请求失败：${e?.message || e}`);
  }
  if (res.status === 401) {
    const j = await res.json().catch(() => null);
    const msg = errMessage(j, "对话需要先登录（软工集市账号）或填写 API Token");
    onAuthRequired(msg);
    throw new AuthError(msg);
  }
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    let j = null;
    try {
      j = JSON.parse(text);
    } catch {
      /* plain text */
    }
    const msg = errMessage(j, `模型服务返回 HTTP ${res.status}`);
    throw new ApiError(msg, { status: res.status, detail: text.slice(0, 600) });
  }
  return res;
}

function deltaText(delta) {
  if (!delta) return "";
  const c = delta.content;
  if (typeof c === "string") return c;
  if (Array.isArray(c)) return c.map((p) => (typeof p === "string" ? p : p?.text || "")).join("");
  return "";
}

/** Stream a chat completion; returns { text, reasoning, usage, model, finishReason, toolCalls }. */
export async function chatStream(payload, { signal, onDelta, onReasoning, onEvent } = {}) {
  const res = await postChat({ ...payload, stream: true }, { signal });
  const ctype = res.headers.get("content-type") || "";
  if (!ctype.includes("text/event-stream")) {
    const json = await res.json().catch(() => null);
    const msg = json?.choices?.[0]?.message || json?.message || {};
    const text = deltaText(msg) || (typeof msg.content === "string" ? msg.content : "");
    if (text) onDelta?.(text, text);
    return { text, reasoning: msg.reasoning_content || "", usage: json?.usage || null, model: json?.model || payload.model, finishReason: json?.choices?.[0]?.finish_reason || null };
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let full = "";
  let reasoning = "";
  let usage = null;
  let model = payload.model;
  let finishReason = null;
  let toolCalls = [];
  let done = false;

  const handleLine = (raw) => {
    const line = raw.trim();
    if (!line.startsWith("data:")) return false;
    const data = line.slice(5).trim();
    if (!data || data === "[DONE]") return data === "[DONE]";
    let j;
    try {
      j = JSON.parse(data);
    } catch {
      return false;
    }
    if (j?.error) {
      throw new ApiError(errMessage(j, "流式响应返回错误"), { status: 502 });
    }
    onEvent?.(j);
    if (j.model) model = j.model;
    if (j.usage) usage = j.usage;
    const choice = j?.choices?.[0];
    if (!choice) return false;
    if (choice.finish_reason) finishReason = choice.finish_reason;
    const delta = choice.delta || {};
    const r = delta.reasoning_content || delta.reasoning;
    if (typeof r === "string" && r) {
      reasoning += r;
      onReasoning?.(r, reasoning);
    }
    const txt = deltaText(delta) || (typeof choice.message?.content === "string" ? choice.message.content : "");
    if (txt) {
      full += txt;
      onDelta?.(txt, full);
    }
    if (Array.isArray(delta.tool_calls)) toolCalls = toolCalls.concat(delta.tool_calls);
    return false;
  };

  try {
    while (!done) {
      const { done: rdone, value } = await reader.read();
      if (rdone) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx);
        buf = buf.slice(idx + 1);
        if (handleLine(line)) {
          done = true;
          break;
        }
      }
    }
    if (!done && buf.trim()) handleLine(buf);
  } catch (e) {
    try {
      reader.cancel();
    } catch {
      /* ignore */
    }
    throw e;
  }
  return { text: full, reasoning, usage, model, finishReason, toolCalls };
}

export async function chatOnce(payload, { signal } = {}) {
  const res = await postChat({ ...payload, stream: false }, { signal });
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch {
    throw new ApiError("模型返回了无效 JSON", { status: 502, detail: text.slice(0, 400) });
  }
}

export function mimeForAudioFormat(fmt) {
  switch (String(fmt || "wav").toLowerCase()) {
    case "mp3":
      return "audio/mpeg";
    case "pcm16":
      return "audio/L16; rate=24000; channels=1";
    default:
      return "audio/wav";
  }
}

export function extractAudioFromResponse(json, fallbackFormat = "wav") {
  const msg = json?.choices?.[0]?.message || json?.message || {};
  let audio = msg.audio ?? json?.audio ?? null;
  let format = fallbackFormat;
  let voice = null;
  let voiceType = null;
  let sampleRate = 24000;
  let transcript = null;
  if (audio && typeof audio === "object" && !Array.isArray(audio)) {
    format = audio.format || format;
    voice = audio.voice ?? null;
    voiceType = audio.voice_type ?? null;
    sampleRate = Number(audio.sample_rate) || 24000;
    transcript = audio.transcript ?? null;
    audio = audio.data ?? audio.audio ?? audio.b64 ?? audio.base64 ?? audio.content ?? null;
  }
  if (Array.isArray(audio)) audio = audio[0];
  if (typeof audio !== "string" || !audio) return null;
  if (audio.startsWith("data:")) {
    const m = audio.match(/^data:([^;]+);base64,(.*)$/s);
    if (m) return { data: m[2], format, voice, voiceType, sampleRate, transcript, mime: m[1] };
  }
  return { data: audio, format, voice, voiceType, sampleRate, transcript, mime: mimeForAudioFormat(format) };
}

export function messageText(json) {
  const msg = json?.choices?.[0]?.message || json?.message || {};
  if (typeof msg.content === "string") return msg.content;
  if (Array.isArray(msg.content)) return msg.content.map((p) => p?.text || "").join("");
  return "";
}

/** Native TTS via chat.completions audio modality. */
export async function requestTts({ text, voice = "", speed = 1, format = "wav", signal } = {}) {
  const audio = { format, speed };
  if (String(voice || "").trim()) audio.voice = String(voice).trim();
  const json = await chatOnce(
    {
      model: OMNI_MODEL,
      messages: [{ role: "user", content: `请用语音朗读下面这段文字，不要增删内容：\n${text}` }],
      modalities: ["text", "audio"],
      audio,
      max_tokens: 512,
    },
    { signal }
  );
  const ex = extractAudioFromResponse(json, format);
  if (!ex) {
    const t = messageText(json);
    throw new ApiError("模型响应里没有音频字段" + (t ? `（模型文本：${t.slice(0, 120)}）` : ""), { status: 502 });
  }
  return {
    ...ex,
    text: messageText(json),
    transcript: ex.transcript || messageText(json),
    usage: json?.usage || null,
    model: json?.model || OMNI_MODEL,
  };
}

/** One HTTP audio turn: base64 WAV in → text + 24kHz audio out. */
export async function voiceTurn({ audioBase64, format = "wav", prompt = "", voice = "42", speed = 1, maxTokens = 256, signal } = {}) {
  const audioOut = { format: "wav", speed: Math.min(2, Math.max(0.5, Number(speed) || 1)) };
  if (String(voice || "").trim()) audioOut.voice = String(voice).trim();
  const json = await chatOnce(
    {
      model: OMNI_MODEL,
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: prompt || "请听我这段语音，然后用自然、简短的中文语音回复我。" },
            { type: "input_audio", input_audio: { data: audioBase64, format: format || "wav" } },
          ],
        },
      ],
      modalities: ["text", "audio"],
      audio: audioOut,
      stream: false,
      max_tokens: maxTokens,
    },
    { signal }
  );
  const ex = extractAudioFromResponse(json, audioOut.format);
  return {
    text: messageText(json),
    audio: ex,
    usage: json?.usage || null,
    model: json?.model || OMNI_MODEL,
  };
}

export async function fetchEngineStatus() {
  const out = { health: null, status: null, models: null, error: "" };
  try {
    const [h, s, m] = await Promise.all([
      fetch("/health", { credentials: "same-origin", cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch("/v1/status", { credentials: "same-origin", cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch("/v1/models", { credentials: "same-origin", cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    out.health = h;
    out.status = s;
    out.models = m;
  } catch (e) {
    out.error = String(e?.message || e);
  }
  return out;
}
