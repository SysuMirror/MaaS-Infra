/** Client-side media helpers for Omni Lab: images, WAV recording, video frames, samples. */

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function fmtBytes(n) {
  if (!Number.isFinite(n)) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}

export function fmtSec(s) {
  if (!Number.isFinite(s)) return "—";
  return s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)}m ${(s % 60).toFixed(0)}s`;
}

export function fmtClock(d = new Date()) {
  return d.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

export function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(String(fr.result || ""));
    fr.onerror = () => reject(fr.error || new Error("读取文件失败"));
    fr.readAsDataURL(file);
  });
}

export function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => {
      const s = String(fr.result || "");
      resolve(s.slice(s.indexOf(",") + 1));
    };
    fr.onerror = () => reject(fr.error || new Error("读取 Blob 失败"));
    fr.readAsDataURL(blob);
  });
}

export function base64ToBlob(b64, mime) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime || "application/octet-stream" });
}

export function stripDataUrlPrefix(s) {
  const str = String(s || "");
  const i = str.indexOf(",");
  return i >= 0 ? str.slice(i + 1) : str;
}

export function pcm16ToWavBlob(base64pcm, sampleRate = 24000) {
  const bin = atob(base64pcm);
  const n = bin.length;
  const samples = new Int16Array(Math.floor(n / 2));
  for (let i = 0; i < samples.length; i++) {
    const lo = bin.charCodeAt(i * 2);
    const hi = bin.charCodeAt(i * 2 + 1);
    let v = lo | (hi << 8);
    if (v >= 0x8000) v -= 0x10000;
    samples[i] = v;
  }
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  new Int16Array(buffer, 44).set(samples);
  return new Blob([buffer], { type: "audio/wav" });
}

/** Compress/normalize an uploaded image before attaching it as a data URL. */
export async function compressImageFile(file, { maxSide = 1280, quality = 0.86 } = {}) {
  if (!file || !String(file.type || "").startsWith("image/")) throw new Error("不是图片文件");
  if (file.size > 25 * 1024 * 1024) throw new Error("图片超过 25MB");
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error("图片解码失败"));
      im.src = url;
    });
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    if (!w || !h) throw new Error("无法读取图片尺寸");
    const scale = Math.min(1, maxSide / Math.max(w, h));
    const cw = Math.max(1, Math.round(w * scale));
    const ch = Math.max(1, Math.round(h * scale));
    const canvas = document.createElement("canvas");
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cw, ch);
    ctx.drawImage(img, 0, 0, cw, ch);
    const mime = file.type === "image/png" && file.size < 900 * 1024 && scale === 1 ? "image/png" : "image/jpeg";
    const dataUrl = canvas.toDataURL(mime, quality);
    return {
      dataUrl,
      width: cw,
      height: ch,
      mime,
      size: Math.round(stripDataUrlPrefix(dataUrl).length * 0.75),
      originalSize: file.size,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ── WAV recording (16 kHz mono PCM16) ──────────────────────────────
function downsampleBuffer(buffer, inRate, outRate) {
  if (inRate === outRate) return buffer;
  const ratio = inRate / outRate;
  const outLen = Math.max(1, Math.round(buffer.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(buffer.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let n = 0;
    for (let j = start; j < end; j++) {
      sum += buffer[j];
      n++;
    }
    out[i] = n ? sum / n : 0;
  }
  return out;
}

export function encodeWav(float32, sampleRate) {
  const samples = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    samples[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  new Int16Array(buffer, 44).set(samples);
  return new Blob([buffer], { type: "audio/wav" });
}

export class WavRecorder {
  constructor(opts = {}) {
    this.opts = { sampleRate: 16000, silenceMs: 0, maxDurationMs: 30000, voiceThreshold: 0.012, ...opts };
    this.chunks = [];
    this.total = 0;
    this.startedAt = 0;
    this.spoken = false;
    this.lastVoiceAt = 0;
    this._silenceFired = false;
    this._maxFired = false;
    this._stopped = false;
    this._stopPromise = null;
    this.active = false;
  }

  async start() {
    if (this.active) return;
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("当前浏览器不支持麦克风采集（需要 HTTPS 或 localhost）");
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (this.ctx.state === "suspended") await this.ctx.resume().catch(() => {});
    this.source = this.ctx.createMediaStreamSource(this.stream);
    this.proc = this.ctx.createScriptProcessor(4096, 1, 1);
    this.mute = this.ctx.createGain();
    this.mute.gain.value = 0;
    this.source.connect(this.proc);
    this.proc.connect(this.mute);
    this.mute.connect(this.ctx.destination);
    this.chunks = [];
    this.total = 0;
    this.spoken = false;
    this._silenceFired = false;
    this._maxFired = false;
    this._stopped = false;
    this._stopPromise = null;
    this.active = true;
    this.startedAt = performance.now();
    this.lastVoiceAt = this.startedAt;
    this.proc.onaudioprocess = (ev) => {
      if (!this.active) return;
      const d = ev.inputBuffer.getChannelData(0);
      this.chunks.push(new Float32Array(d));
      this.total += d.length;
      let sum = 0;
      for (let i = 0; i < d.length; i += 2) sum += d[i] * d[i];
      const rms = Math.sqrt(sum / Math.max(1, d.length / 2));
      this.opts.onLevel?.(rms);
      const now = performance.now();
      if (rms > this.opts.voiceThreshold) {
        this.spoken = true;
        this.lastVoiceAt = now;
      }
      if (this.opts.silenceMs && this.spoken && !this._silenceFired && now - this.lastVoiceAt > this.opts.silenceMs) {
        this._silenceFired = true;
        this.opts.onSilence?.();
      }
      if (this.opts.maxDurationMs && !this._maxFired && now - this.startedAt > this.opts.maxDurationMs) {
        this._maxFired = true;
        this.opts.onMax?.();
      }
    };
  }

  async stop() {
    if (!this.active) return this._stopPromise || null;
    if (this._stopPromise) return this._stopPromise;
    this._stopPromise = (async () => {
      this.active = false;
      const nativeRate = this.ctx?.sampleRate || 48000;
      const durationMs = performance.now() - this.startedAt;
      try {
        this.proc?.disconnect();
      } catch {
        /* ignore */
      }
      try {
        this.source?.disconnect();
      } catch {
        /* ignore */
      }
      try {
        this.mute?.disconnect();
      } catch {
        /* ignore */
      }
      try {
        this.stream?.getTracks().forEach((t) => t.stop());
      } catch {
        /* ignore */
      }
      try {
        this.ctx?.close();
      } catch {
        /* ignore */
      }
      const merged = new Float32Array(this.total);
      let off = 0;
      for (const c of this.chunks) {
        merged.set(c, off);
        off += c.length;
      }
      const down = downsampleBuffer(merged, nativeRate, this.opts.sampleRate);
      const blob = encodeWav(down, this.opts.sampleRate);
      const dataUrl = await fileToDataURL(blob);
      return {
        blob,
        dataUrl,
        base64: dataUrl.slice(dataUrl.indexOf(",") + 1),
        durationMs,
        durationSec: durationMs / 1000,
        sampleRate: this.opts.sampleRate,
        size: blob.size,
        spoken: this.spoken,
      };
    })();
    return this._stopPromise;
  }

  abort() {
    this.active = false;
    try {
      this.proc?.disconnect();
    } catch {
      /* ignore */
    }
    try {
      this.source?.disconnect();
    } catch {
      /* ignore */
    }
    try {
      this.stream?.getTracks().forEach((t) => t.stop());
    } catch {
      /* ignore */
    }
    try {
      this.ctx?.close();
    } catch {
      /* ignore */
    }
  }
}

// ── video frame extraction ─────────────────────────────────────────
function onceEvent(target, name, timeoutMs = 8000) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      cleanup();
      reject(new Error(`等待 ${name} 超时`));
    }, timeoutMs);
    const onOk = (e) => {
      cleanup();
      resolve(e);
    };
    const onErr = () => {
      cleanup();
      reject(new Error("视频解码失败"));
    };
    const cleanup = () => {
      clearTimeout(timer);
      target.removeEventListener(name, onOk);
      target.removeEventListener("error", onErr);
    };
    target.addEventListener(name, onOk, { once: true });
    target.addEventListener("error", onErr, { once: true });
  });
}

export async function extractFramesFromVideo(file, opts = {}) {
  const fps = Math.min(10, Math.max(0.05, Number(opts.fps) || 1));
  const maxFrames = Math.min(32, Math.max(1, Number(opts.maxFrames) || 8));
  const maxSide = Math.min(1600, Math.max(128, Number(opts.maxSide) || 896));
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;
  try {
    await onceEvent(video, "loadedmetadata", 15000);
    let duration = Number.isFinite(video.duration) ? video.duration : Number(opts.duration) || 0;
    if (!duration) {
      video.currentTime = 1e9;
      await onceEvent(video, "seeked", 5000).catch(() => {});
      duration = Number.isFinite(video.duration) ? video.duration : 0;
    }
    if (!duration || !video.videoWidth) throw new Error("无法读取视频时长或画面尺寸");
    const interval = 1 / fps;
    const times = [];
    for (let t = 0; t < duration - 0.001 && times.length < maxFrames; t += interval) {
      times.push(Math.min(t, Math.max(0, duration - 0.05)));
    }
    if (!times.length) times.push(0);
    const frames = [];
    for (const t of times) {
      video.currentTime = t;
      await onceEvent(video, "seeked", 6000).catch(() => {});
      const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(video.videoWidth * scale));
      c.height = Math.max(1, Math.round(video.videoHeight * scale));
      const ctx = c.getContext("2d");
      ctx.drawImage(video, 0, 0, c.width, c.height);
      frames.push({ t, dataUrl: c.toDataURL("image/jpeg", 0.86) });
    }
    return { duration, width: video.videoWidth, height: video.videoHeight, frames };
  } finally {
    try {
      video.removeAttribute("src");
      video.load();
    } catch {
      /* ignore */
    }
    URL.revokeObjectURL(url);
  }
}

/** Create a short animated sample video entirely in the browser (WebM via MediaRecorder). */
export async function generateSampleVideo() {
  if (typeof MediaRecorder === "undefined") throw new Error("当前浏览器不支持 MediaRecorder，无法生成示例视频");
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 360;
  const ctx = canvas.getContext("2d");
  const stream = canvas.captureStream(24);
  const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((m) => MediaRecorder.isTypeSupported(m)) || "";
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  const chunks = [];
  rec.ondataavailable = (e) => {
    if (e.data?.size) chunks.push(e.data);
  };
  const done = new Promise((resolve) => {
    rec.onstop = () => resolve(new Blob(chunks, { type: mime || "video/webm" }));
  });
  rec.start();
  const start = performance.now();
  const durationMs = 3600;
  await new Promise((resolve) => {
    const tick = () => {
      const elapsed = performance.now() - start;
      const p = Math.min(1, elapsed / durationMs);
      const g = ctx.createLinearGradient(0, 0, 640, 360);
      g.addColorStop(0, "#0b1220");
      g.addColorStop(1, "#1e1b4b");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, 640, 360);
      const x = 80 + (640 - 160) * (0.5 - 0.5 * Math.cos(p * Math.PI * 2));
      const y = 150 + Math.sin(p * Math.PI * 4) * 40;
      const rg = ctx.createRadialGradient(x, y, 4, x, y, 70);
      rg.addColorStop(0, "rgba(103,232,249,0.95)");
      rg.addColorStop(0.35, "rgba(99,102,241,0.55)");
      rg.addColorStop(1, "rgba(99,102,241,0)");
      ctx.fillStyle = rg;
      ctx.beginPath();
      ctx.arc(x, y, 70, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#e2e8f0";
      ctx.font = '600 30px "PingFang SC", system-ui, sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("MiniCPM-o 5.5", 320, 58);
      ctx.font = '16px "PingFang SC", system-ui, sans-serif';
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("示例视频 · 一个光点从左向右移动", 320, 88);
      ctx.fillStyle = "rgba(148,163,184,0.25)";
      ctx.fillRect(80, 300, 480, 6);
      ctx.fillStyle = "#67e8f9";
      ctx.fillRect(80, 300, 480 * p, 6);
      ctx.textAlign = "left";
      ctx.fillStyle = "#64748b";
      ctx.font = "14px ui-monospace, monospace";
      ctx.fillText((p * (durationMs / 1000)).toFixed(1) + "s", 80, 332);
      if (elapsed < durationMs) requestAnimationFrame(tick);
      else resolve();
    };
    requestAnimationFrame(tick);
  });
  await sleep(200);
  rec.stop();
  const blob = await done;
  stream.getTracks().forEach((t) => t.stop());
  return new File([blob], "minicpmo-sample.webm", { type: "video/webm" });
}

// ── sample images ──────────────────────────────────────────────────
export function makeSampleImage(kind = "shapes") {
  const c = document.createElement("canvas");
  c.width = 720;
  c.height = 440;
  const ctx = c.getContext("2d");
  if (kind === "note") {
    ctx.fillStyle = "#fbf6e9";
    ctx.fillRect(0, 0, 720, 440);
    ctx.strokeStyle = "rgba(120,113,108,0.16)";
    ctx.lineWidth = 1;
    for (let y = 120; y < 440; y += 46) {
      ctx.beginPath();
      ctx.moveTo(36, y);
      ctx.lineTo(684, y);
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(220,38,38,0.25)";
    ctx.beginPath();
    ctx.moveTo(84, 0);
    ctx.lineTo(84, 440);
    ctx.stroke();
    ctx.fillStyle = "#7c2d12";
    ctx.font = '700 42px "Kaiti SC","STKaiti","PingFang SC",sans-serif';
    ctx.fillText("今日待办", 120, 96);
    ctx.fillStyle = "#44403c";
    ctx.font = '30px "Kaiti SC","STKaiti","PingFang SC",sans-serif';
    ctx.fillText("1. 给 MiniCPM-o 写一句问候", 120, 160);
    ctx.fillText("2. 让它用语音朗读出来", 120, 206);
    ctx.fillText("3. 记住：先思考，再行动", 120, 252);
    ctx.fillStyle = "#b45309";
    ctx.font = '26px "Kaiti SC","STKaiti",sans-serif';
    ctx.fillText("—— 周一 · 晴", 440, 342);
  } else {
    const g = ctx.createLinearGradient(0, 0, 720, 440);
    g.addColorStop(0, "#f8fafc");
    g.addColorStop(1, "#e2e8f0");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 720, 440);
    ctx.fillStyle = "#dc2626";
    ctx.fillRect(96, 110, 200, 200);
    ctx.fillStyle = "#2563eb";
    ctx.beginPath();
    ctx.arc(520, 210, 100, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#0f172a";
    ctx.font = '600 30px "PingFang SC", system-ui, sans-serif';
    ctx.textAlign = "center";
    ctx.fillText("左边是矩形，右边是圆形", 360, 380);
  }
  return c.toDataURL("image/png");
}

/** Build a short WAV tone sample (used to verify audio uploads without a mic). */
export function makeSampleToneWav(seconds = 1.2, freq = 440) {
  const rate = 16000;
  const n = Math.floor(rate * seconds);
  const f = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    const env = Math.min(1, t * 20) * Math.min(1, (seconds - t) * 20);
    f[i] = Math.sin(2 * Math.PI * freq * t) * 0.18 * env;
  }
  return encodeWav(f, rate);
}
