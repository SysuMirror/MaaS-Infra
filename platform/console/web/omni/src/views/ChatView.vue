<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import GlassSwitch from "../../../src/components/ui/GlassSwitch.vue";
import { renderMarkdown } from "../../../src/utils/markdown";
import { ApiError, AuthError, OMNI_MODEL, chatStream, requestTts } from "../api";
import { base64ToBlob, compressImageFile, extractFramesFromVideo, fileToDataURL, fmtBytes, fmtClock, makeSampleImage, makeSampleToneWav, stripDataUrlPrefix, WavRecorder } from "../media";
import { openLightbox, showToast } from "../ui";

const MAX_IMAGES = 6;
const MAX_AUDIO_BYTES = 20 * 1024 * 1024;
const MAX_VIDEO_BYTES = 60 * 1024 * 1024;

const messages = ref([]);
const attachments = ref([]);
const input = ref("");
const busy = ref(false);
const busyElapsed = ref(0);
const voiceReply = ref(false);
const ttsBusy = ref(false);
const recording = ref(false);
const micBusy = ref(false);
const voiceSeed = ref("42");
const inputEl = ref(null);
const scrollEl = ref(null);
const messagesEl = ref(null);
const imageInput = ref(null);
const audioInput = ref(null);
const videoInput = ref(null);

const conversation = [];
let abortCtrl = null;
let recorder = null;
let timer = null;
let startedAt = 0;
let msgSeq = 0;
const objectUrls = new Set();

const canSend = computed(() => !busy.value && (input.value.trim() || attachments.value.length > 0));

function nextId() {
  msgSeq += 1;
  return `m${Date.now()}-${msgSeq}`;
}

function scrollBottom() {
  nextTick(() => {
    const el = scrollEl.value;
    if (el) el.scrollTop = el.scrollHeight;
  });
}

function autoResize() {
  const el = inputEl.value;
  if (!el) return;
  el.style.height = "auto";
  el.style.height = Math.min(150, el.scrollHeight) + "px";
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
  if ("speechSynthesis" in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      /* ignore */
    }
  }
  el.play().catch(() => {});
}

function addAttachment(att) {
  const id = nextId();
  attachments.value = [...attachments.value, { ...att, id }];
}

function removeAttachment(id) {
  attachments.value = attachments.value.filter((a) => a.id !== id);
}

async function onImagesPicked(e) {
  const files = Array.from(e.target.files || []);
  e.target.value = "";
  for (const file of files) {
    if (attachments.value.filter((a) => a.kind === "image").length >= MAX_IMAGES) {
      showToast(`一次最多添加 ${MAX_IMAGES} 张图片`, "err");
      break;
    }
    try {
      const img = await compressImageFile(file, { maxSide: 1280, quality: 0.86 });
      addAttachment({ kind: "image", name: file.name, dataUrl: img.dataUrl, mime: img.mime, size: img.size, width: img.width, height: img.height });
    } catch (err) {
      showToast(`读取 ${file.name} 失败：${err.message || err}`, "err");
    }
  }
}

async function onAudioPicked(e) {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (!file) return;
  if (file.size > MAX_AUDIO_BYTES) {
    showToast("音频超过 20MB，已跳过", "err");
    return;
  }
  const ext = (file.name.split(".").pop() || "wav").toLowerCase();
  const format = ext === "mp3" ? "mp3" : ext === "wav" ? "wav" : "";
  if (!format) {
    showToast("音频仅支持 WAV / MP3（可先用语音工坊转成 WAV/MP3）", "err");
    return;
  }
  try {
    const dataUrl = await fileToDataURL(file);
    addAttachment({ kind: "audio", name: file.name, dataUrl, format, mime: file.type || (format === "mp3" ? "audio/mpeg" : "audio/wav"), size: file.size });
  } catch (err) {
    showToast(`读取音频失败：${err.message || err}`, "err");
  }
}

async function onVideoPicked(e) {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (file) await addVideoFile(file);
}

async function addVideoFile(file) {
  if (file.size > MAX_VIDEO_BYTES) {
    showToast("视频超过 60MB，已跳过", "err");
    return;
  }
  if (!String(file.type || "").startsWith("video/") && !/\.(mp4|webm|mov|m4v|mkv)$/i.test(file.name)) {
    showToast("请选择视频文件（MP4 / WebM / MOV）", "err");
    return;
  }
  try {
    showToast("正在抽取视频帧…", "info", 1800);
    const meta = await extractFramesFromVideo(file, { fps: 1, maxFrames: 6, maxSide: 768 });
    addAttachment({
      kind: "video",
      name: file.name,
      size: file.size,
      mime: file.type,
      frames: meta.frames,
      duration: meta.duration,
      width: meta.width,
      height: meta.height,
    });
    showToast(`已抽帧 ${meta.frames.length} 帧（${meta.duration.toFixed(1)} 秒视频）`, "ok");
  } catch (err) {
    showToast(`视频处理失败：${err.message || err}`, "err");
  }
}

function addSampleImage(kind) {
  const dataUrl = makeSampleImage(kind);
  if (attachments.value.filter((a) => a.kind === "image").length >= MAX_IMAGES) {
    showToast(`一次最多添加 ${MAX_IMAGES} 张图片`, "err");
    return;
  }
  addAttachment({
    kind: "image",
    name: kind === "shapes" ? "示例-几何图形.png" : "示例-手写便签.png",
    dataUrl,
    mime: "image/png",
    size: Math.round(stripDataUrlPrefix(dataUrl).length * 0.75),
  });
  if (!input.value.trim()) {
    input.value = kind === "shapes" ? "这张图里有什么？请描述颜色和形状。" : "帮我读一下这张便签上写了什么？";
    autoResize();
  }
  inputEl.value?.focus();
}

function addSampleTone() {
  const blob = makeSampleToneWav(1.2, 440);
  const dataUrlPromise = fileToDataURL(blob);
  dataUrlPromise.then((dataUrl) => {
    addAttachment({
      kind: "audio",
      name: "示例-440Hz-1.2s.wav",
      dataUrl,
      format: "wav",
      mime: "audio/wav",
      size: blob.size,
    });
    if (!input.value.trim()) {
      input.value = "请听一下这段音频（示例音调），简单描述你听到了什么。";
      autoResize();
    }
    showToast("已添加示例 WAV 音频", "ok");
  });
}

async function addSampleSpeechAudio() {
  if (ttsBusy.value) return;
  ttsBusy.value = true;
  try {
    const res = await requestTts({ text: "你好，请用一句话介绍一下你自己。", voice: voiceSeed.value, speed: 1, format: "wav" });
    const blob = base64ToBlob(res.data, res.mime || "audio/wav");
    const dataUrl = await fileToDataURL(blob);
    addAttachment({
      kind: "audio",
      name: "示例-语音提问.wav",
      dataUrl,
      format: res.format || "wav",
      mime: res.mime || "audio/wav",
      size: blob.size,
    });
    if (!input.value.trim()) {
      input.value = "上面这段语音说了什么？请按它的要求回答。";
      autoResize();
    }
    showToast("已用 TTS 合成示例语音并添加为输入", "ok");
  } catch (e) {
    if (!(e instanceof AuthError)) showToast(`合成示例语音失败：${e.message || e}`, "err");
  } finally {
    ttsBusy.value = false;
  }
}

function talkSample() {
  voiceReply.value = true;
  input.value = "请用简洁的话介绍一下你的全模态能力，并展示一下语音效果。";
  autoResize();
  sendMessage();
}

async function toggleMic() {
  if (micBusy.value) return;
  if (recording.value && recorder) {
    micBusy.value = true;
    try {
      const rec = recorder;
      recorder = null;
      const res = await rec.stop();
      recording.value = false;
      if (res && res.durationSec > 0.35) {
        addAttachment({
          kind: "audio",
          name: `麦克风录音-${res.durationSec.toFixed(1)}s.wav`,
          dataUrl: res.dataUrl,
          format: "wav",
          mime: "audio/wav",
          size: res.size,
        });
        showToast(`已添加录音（${res.durationSec.toFixed(1)} 秒）`, "ok");
      } else {
        showToast("录音太短，已取消", "info");
      }
    } catch (e) {
      recorder = null;
      recording.value = false;
      showToast(`录音失败：${e.message || e}`, "err");
    } finally {
      micBusy.value = false;
    }
    return;
  }
  try {
    const rec = new WavRecorder({
      silenceMs: 1600,
      maxDurationMs: 30000,
      onSilence: () => {
        if (recorder === rec) toggleMic();
      },
      onMax: () => {
        if (recorder === rec) toggleMic();
      },
    });
    await rec.start();
    recorder = rec;
    recording.value = true;
    showToast("正在录音…说完停顿约 1.5 秒自动结束", "info", 2400);
  } catch (e) {
    showToast(`无法启动麦克风：${e.message || e}`, "err", 4800);
  }
}

function buildParts(text, atts) {
  const parts = [];
  if (text) parts.push({ type: "text", text });
  for (const att of atts) {
    if (att.kind === "image") {
      parts.push({ type: "image_url", image_url: { url: att.dataUrl } });
    } else if (att.kind === "audio") {
      parts.push({ type: "input_audio", input_audio: { data: stripDataUrlPrefix(att.dataUrl), format: att.format || "wav" } });
    } else if (att.kind === "video") {
      if (!att.frames?.length) continue;
      const ts = att.frames.map((f) => `${f.t.toFixed(1)}s`).join("、");
      parts.push({ type: "text", text: `（以下是视频「${att.name}」按抽样时间点抽出的 ${att.frames.length} 帧：${ts}）` });
      for (const f of att.frames) parts.push({ type: "image_url", image_url: { url: f.dataUrl } });
    }
  }
  return parts;
}

async function sendMessage() {
  if (busy.value) return;
  const text = input.value.trim();
  const attsSnapshot = attachments.value.map((a) => ({ ...a }));
  if (!text && !attsSnapshot.length) {
    showToast("先输入内容或添加图片/音频/视频", "info");
    inputEl.value?.focus();
    return;
  }
  const parts = buildParts(text, attsSnapshot);
  if (!parts.length) {
    showToast("没有可发送的内容", "err");
    return;
  }
  input.value = "";
  autoResize();
  attachments.value = [];

  const rawUser = { role: "user", content: parts };
  conversation.push(rawUser);
  const userMsg = { id: nextId(), role: "user", text, attachments: attsSnapshot, ts: fmtClock() };
  const assistantMsg = {
    id: nextId(),
    role: "assistant",
    text: "",
    reasoning: "",
    streaming: true,
    audioUrl: "",
    audioFormat: "",
    elapsed: 0,
    error: "",
    stopped: false,
  };
  messages.value = [...messages.value, userMsg, assistantMsg];
  // Keep a direct reference to the reactive object inside the ref array
  const liveAssistant = messages.value[messages.value.length - 1];
  scrollBottom();

  busy.value = true;
  startedAt = performance.now();
  busyElapsed.value = 0;
  timer = setInterval(() => {
    busyElapsed.value = (performance.now() - startedAt) / 1000;
  }, 150);
  abortCtrl = new AbortController();

  try {
    const payload = {
      model: OMNI_MODEL,
      messages: conversation.slice(-10),
      max_tokens: 1024,
    };
    const res = await chatStream(payload, {
      signal: abortCtrl.signal,
      onDelta: (_d, full) => {
        liveAssistant.text = full;
        scrollBottom();
      },
      onReasoning: (_r, full) => {
        liveAssistant.reasoning = full;
      },
    });
    const finalText = res.text || liveAssistant.text || "（模型返回了空内容）";
    liveAssistant.text = finalText;
    liveAssistant.reasoning = res.reasoning || liveAssistant.reasoning;
    liveAssistant.usage = res.usage || null;
    liveAssistant.model = res.model || OMNI_MODEL;
    liveAssistant.streaming = false;
    liveAssistant.elapsed = (performance.now() - startedAt) / 1000;
    conversation.push({ role: "assistant", content: finalText });
    if (res.usage) {
      liveAssistant.usageText = `输入 ${res.usage.prompt_tokens ?? "-"} · 输出 ${res.usage.completion_tokens ?? "-"}`;
    }
    scrollBottom();
    if (voiceReply.value && finalText.trim()) {
      await attachVoiceReply(liveAssistant, finalText);
    }
  } catch (e) {
    if (e?.name === "AbortError") {
      liveAssistant.streaming = false;
      liveAssistant.stopped = true;
      liveAssistant.elapsed = (performance.now() - startedAt) / 1000;
      if (liveAssistant.text) {
        conversation.push({ role: "assistant", content: liveAssistant.text });
      } else {
        liveAssistant.text = "已停止生成";
        conversation.pop();
      }
    } else {
      liveAssistant.streaming = false;
      liveAssistant.error = e?.message || String(e);
      liveAssistant.elapsed = (performance.now() - startedAt) / 1000;
      conversation.pop();
      if (!(e instanceof AuthError)) showToast(`请求失败：${liveAssistant.error}`, "err", 4600);
    }
  } finally {
    clearInterval(timer);
    timer = null;
    abortCtrl = null;
    busy.value = false;
    scrollBottom();
  }
}

async function attachVoiceReply(msgObj, text) {
  msgObj.ttsBusy = true;
  try {
    const res = await requestTts({ text, voice: voiceSeed.value, speed: 1, format: "wav", signal: abortCtrl?.signal });
    const blob = base64ToBlob(res.data, res.mime || "audio/wav");
    const url = URL.createObjectURL(blob);
    objectUrls.add(url);
    msgObj.audioUrl = url;
    msgObj.audioFormat = res.format || "wav";
    msgObj.audioVoice = res.voice || voiceSeed.value;
    await nextTick();
    const el = messagesEl.value?.querySelector(`audio[data-msg="${msgObj.id}"]`);
    if (el) soloPlay(el);
    scrollBottom();
  } catch (e) {
    if (e?.name !== "AbortError") {
      msgObj.ttsError = e?.message || String(e);
      showToast(`语音回复失败：${msgObj.ttsError}`, "err", 4200);
    }
  } finally {
    msgObj.ttsBusy = false;
  }
}

function stopGeneration() {
  abortCtrl?.abort();
}

function clearChat() {
  abortCtrl?.abort();
  conversation.length = 0;
  messages.value = [];
  for (const u of objectUrls) URL.revokeObjectURL(u);
  objectUrls.clear();
}

function onInputKey(e) {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!busy.value) sendMessage();
  }
}

function downloadAudio(url, name) {
  const a = document.createElement("a");
  a.href = url;
  a.download = name || "reply.wav";
  a.click();
}

function openImage(src) {
  openLightbox(src);
}

onMounted(() => {
  const prefill = new URLSearchParams(window.location.search).get("q");
  if (prefill) {
    input.value = prefill.slice(0, 4000);
    autoResize();
  }
});
onBeforeUnmount(() => {
  abortCtrl?.abort();
  clearInterval(timer);
  if (recorder) {
    recorder.abort();
    recorder = null;
  }
  for (const u of objectUrls) URL.revokeObjectURL(u);
  objectUrls.clear();
});
</script>

<template>
  <section class="omni-view" data-view="chat" data-testid="omni-chat">
    <div class="omni-chat-card card">
      <div class="card-h omni-chat-head">
        <div>
          <h2>多模态对话</h2>
          <p class="omni-sub">文本 · 多图 · 音频（WAV/MP3）· 视频帧 → 流式文本 + 可选 24kHz 语音回复</p>
        </div>
        <div class="btn-row">
          <span class="pill mono">模型 {{ OMNI_MODEL }}</span>
          <button v-if="messages.length" type="button" class="btn sm" @click="clearChat">清空对话</button>
        </div>
      </div>

      <div ref="scrollEl" class="omni-chat-scroll">
        <div v-if="!messages.length" class="omni-empty">
          <div class="omni-hero-orb"><span class="ring"></span><span class="core"><Icon name="spark" :size="28" /></span></div>
          <h3>你好，我是 <span class="grad-text">MiniCPM-o 5.5</span></h3>
          <p class="muted">我能听、能看、能说，也能调用工具。直接输入文字，或用下面的示例体验图片、音频与语音回复。</p>
          <div class="omni-chips">
            <button type="button" class="chip" @click="addSampleImage('shapes')"><Icon name="image" :size="13" /> 示例图 · 几何图形</button>
            <button type="button" class="chip" @click="addSampleImage('note')"><Icon name="file" :size="13" /> 示例图 · 手写便签</button>
            <button type="button" class="chip" :disabled="ttsBusy" @click="addSampleSpeechAudio">
              <Icon :name="ttsBusy ? 'loader' : 'volume'" :size="13" :class="{ 'ico-spin': ttsBusy }" /> 示例语音（TTS 合成后听）
            </button>
            <button type="button" class="chip" @click="addSampleTone"><Icon name="volume" :size="13" /> 示例音调 WAV</button>
            <button type="button" class="chip" @click="talkSample"><Icon name="mic" :size="13" /> 让它语音介绍自己</button>
          </div>
          <div class="omni-hints">
            <span>图像理解</span><span>音频输入</span><span>视频抽帧</span><span>流式输出</span><span>24kHz 语音</span>
          </div>
        </div>

        <div v-if="messages.length" ref="messagesEl" class="omni-messages">
          <div v-for="m in messages" :key="m.id" class="omni-msg" :class="m.role">
            <div class="omni-avatar" aria-hidden="true">{{ m.role === "user" ? "你" : "M" }}</div>
            <div class="omni-msg-body">
              <template v-if="m.role === 'user'">
                <div v-if="m.attachments?.length" class="omni-msg-atts">
                  <template v-for="att in m.attachments" :key="att.id">
                    <div v-if="att.kind === 'image' || att.kind === 'video'" class="omni-msg-att">
                      <img
                        :src="att.kind === 'video' ? att.frames?.[0]?.dataUrl : att.dataUrl"
                        :alt="att.name"
                        @click="openImage(att.kind === 'video' ? att.frames?.[0]?.dataUrl : att.dataUrl)"
                      />
                      <span v-if="att.kind === 'video'" class="att-badge">{{ att.frames?.length || 0 }} 帧</span>
                    </div>
                    <div v-else-if="att.kind === 'audio'" class="omni-msg-att audio">
                      <audio :src="att.dataUrl" controls preload="none" @play="soloPlay($event.target)"></audio>
                      <span class="muted">{{ att.format?.toUpperCase() }} · {{ fmtBytes(att.size) }}</span>
                    </div>
                  </template>
                </div>
                <div v-if="m.text" class="omni-bubble user">{{ m.text }}</div>
              </template>
              <template v-else>
                <div class="omni-bubble assistant" :class="{ error: m.error }">
                  <div v-if="m.reasoning && !m.text" class="omni-reasoning">
                    <span class="muted">思考中… {{ m.streaming ? "（生成中）" : "" }}</span>
                    <pre>{{ m.reasoning.slice(-500) }}</pre>
                  </div>
                  <div v-if="m.text" class="ap-md" v-html="renderMarkdown(m.text)"></div>
                  <div v-else-if="m.streaming" class="omni-typing"><i></i><i></i><i></i></div>
                  <div v-if="m.error" class="omni-error-text">
                    <Icon name="close" :size="13" /> {{ m.error }}
                  </div>
                </div>
                <div v-if="m.ttsBusy" class="omni-audio-slot muted"><Icon name="loader" :size="13" class="ico-spin" /> 正在合成 24kHz 语音回复…</div>
                <div v-else-if="m.audioUrl" class="omni-audio-slot">
                  <audio :data-msg="m.id" :src="m.audioUrl" controls preload="auto" @play="soloPlay($event.target)"></audio>
                  <button type="button" class="btn sm" @click="downloadAudio(m.audioUrl, `minicpmo-reply-${m.id}.${m.audioFormat || 'wav'}`)">
                    <Icon name="download" :size="12" /> 下载语音
                  </button>
                </div>
                <div v-if="m.ttsError" class="omni-audio-slot muted">语音回复失败：{{ m.ttsError }}</div>
                <div class="omni-msg-meta mono">
                  <span>{{ m.model || OMNI_MODEL }}</span>
                  <span v-if="m.elapsed">· {{ m.elapsed.toFixed(1) }}s</span>
                  <span v-if="m.usageText">· {{ m.usageText }}</span>
                  <span v-if="m.stopped">· 已停止</span>
                </div>
              </template>
              <div class="omni-msg-meta mono">{{ m.role === "user" ? "你" : "MiniCPM-o" }} · {{ m.ts || fmtClock() }}</div>
            </div>
          </div>
        </div>
      </div>

      <div class="omni-composer-wrap">
        <div v-if="attachments.length" class="omni-att-list">
          <div v-for="att in attachments" :key="att.id" class="attach-chip">
            <div class="attach-thumb">
              <img v-if="att.kind === 'image'" :src="att.dataUrl" :alt="att.name" />
              <img v-else-if="att.kind === 'video' && att.frames?.[0]" :src="att.frames[0].dataUrl" :alt="att.name" />
              <Icon v-else :name="att.kind === 'audio' ? 'volume' : 'file'" :size="16" />
            </div>
            <div class="attach-meta">
              <strong :title="att.name">{{ att.name }}</strong>
              <span v-if="att.kind === 'video'">{{ att.frames?.length || 0 }} 帧 · {{ (att.duration || 0).toFixed(1) }}s · {{ fmtBytes(att.size) }}</span>
              <span v-else-if="att.kind === 'audio'">{{ (att.format || 'wav').toUpperCase() }} · {{ fmtBytes(att.size) }}</span>
              <span v-else>{{ fmtBytes(att.size) }}</span>
            </div>
            <audio v-if="att.kind === 'audio'" :src="att.dataUrl" controls preload="none" class="attach-audio" @play="soloPlay($event.target)"></audio>
            <button type="button" class="attach-remove" title="移除" aria-label="移除附件" @click="removeAttachment(att.id)">×</button>
          </div>
        </div>

        <div class="omni-composer">
          <textarea
            ref="inputEl"
            v-model="input"
            rows="1"
            placeholder="和 MiniCPM-o 说点什么… 可上传图片 / 音频 / 视频（Enter 发送，Shift+Enter 换行）"
            aria-label="输入消息"
            data-testid="omni-chat-input"
            @input="autoResize"
            @keydown="onInputKey"
          ></textarea>
          <div class="omni-composer-bar">
            <div class="omni-tools">
              <button type="button" class="tool-btn" title="添加图片（可多选，自动压缩到 1280px）" :disabled="busy" @click="imageInput?.click()">
                <Icon name="image" :size="14" /> <span>图片</span>
              </button>
              <button type="button" class="tool-btn" title="添加音频（WAV/MP3）" :disabled="busy" @click="audioInput?.click()">
                <Icon name="volume" :size="14" /> <span>音频</span>
              </button>
              <button type="button" class="tool-btn" title="添加视频（浏览器抽帧 6 帧）" :disabled="busy" @click="videoInput?.click()">
                <Icon name="video" :size="14" /> <span>视频</span>
              </button>
              <button type="button" class="tool-btn" :class="{ recording }" title="录音（16kHz 单声道 WAV）" :disabled="busy || micBusy" @click="toggleMic">
                <Icon :name="recording ? 'stop' : 'mic'" :size="14" />
                <span>{{ recording ? "停止录音" : "录音" }}</span>
              </button>
            </div>
            <div class="omni-composer-right">
              <span class="omni-seed-wrap desktop-only">
                <span class="muted">语音 seed</span>
                <input v-model="voiceSeed" class="omni-mini-input mono" type="text" aria-label="语音 seed" />
              </span>
              <GlassSwitch v-model="voiceReply" label="语音回复" />
              <button
                v-if="busy"
                type="button"
                class="btn danger send-btn"
                data-testid="omni-chat-stop"
                @click="stopGeneration"
              >
                <Icon name="stop" :size="13" /> 停止 <span v-if="busyElapsed" class="mono">{{ busyElapsed.toFixed(1) }}s</span>
              </button>
              <button
                v-else
                type="button"
                class="btn primary send-btn"
                :disabled="!canSend"
                data-testid="omni-chat-send"
                @click="sendMessage"
              >
                <Icon name="send" :size="13" /> 发送
              </button>
            </div>
          </div>
        </div>
        <p class="omni-composer-hint muted">
          图片会先压缩到最长边 1280px；视频在对话里按客户端抽帧（6 帧）发送；服务端自动抽帧 + 音轨请用「视频理解」页。单次请求上限 32MB。
        </p>
        <input ref="imageInput" type="file" accept="image/*" multiple hidden @change="onImagesPicked" />
        <input ref="audioInput" type="file" accept="audio/wav,audio/mpeg,.wav,.mp3" hidden @change="onAudioPicked" />
        <input ref="videoInput" type="file" accept="video/*" hidden @change="onVideoPicked" />
      </div>
    </div>
  </section>
</template>
