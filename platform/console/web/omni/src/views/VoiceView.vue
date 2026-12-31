<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import GlassSelect from "../../../src/components/ui/GlassSelect.vue";
import { renderMarkdown } from "../../../src/utils/markdown";
import { ApiError, AuthError, voiceTurn } from "../api";
import { base64ToBlob, WavRecorder } from "../media";
import { showToast } from "../ui";

const mode = ref("idle"); // idle | listening | thinking | speaking
const transcript = ref([]);
const prompt = ref("请听我这段语音，然后用自然、简短的中文语音回复我。");
const voiceSeed = ref("42");
const speed = ref(1);
const level = ref(0);
const elapsed = ref(0);
const engineInfo = ref("");
const error = ref("");

const seedOptions = [
  { value: "42", label: "默认音色 · seed 42" },
  { value: "7", label: "seed 7" },
  { value: "123", label: "seed 123" },
  { value: "2026", label: "seed 2026" },
  { value: "9527", label: "seed 9527" },
];
const speedLabel = computed(() => Number(speed.value).toFixed(1) + "×");
const modeLabel = computed(
  () => ({ idle: "待机", listening: "正在听…", thinking: "思考中…", speaking: "正在说话…" }[mode.value] || mode.value)
);

let recorder = null;
let abortCtrl = null;
let audioEl = null;
let timer = null;
let startedAt = 0;
let sending = false;
let currentUrl = "";

function setMode(m) {
  mode.value = m;
  if (m !== "listening") clearInterval(timer);
}

function startTimer() {
  clearInterval(timer);
  startedAt = performance.now();
  elapsed.value = 0;
  timer = setInterval(() => {
    elapsed.value = (performance.now() - startedAt) / 1000;
  }, 100);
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

async function startListening() {
  if (mode.value === "thinking" || sending) return;
  try {
    const rec = new WavRecorder({
      sampleRate: 16000,
      silenceMs: 1500,
      maxDurationMs: 30000,
      voiceThreshold: 0.012,
      onLevel: (v) => {
        level.value = Math.min(1, v * 12);
      },
      onSilence: () => {
        if (recorder === rec) finishAndSend();
      },
      onMax: () => {
        if (recorder === rec) finishAndSend();
      },
    });
    await rec.start();
    recorder = rec;
    setMode("listening");
    startTimer();
  } catch (e) {
    showToast(`无法使用麦克风：${e.message || e}（需要 HTTPS 与浏览器麦克风权限）`, "err", 4800);
    setMode("idle");
  }
}

async function finishAndSend() {
  if (sending || !recorder) return;
  sending = true;
  const rec = recorder;
  recorder = null;
  setMode("thinking");
  try {
    const res = await rec.stop();
    if (!res || res.durationSec < 0.35) {
      showToast("录音太短，请再试一次", "info");
      setMode("idle");
      return;
    }
    await sendNativeTurn(res);
  } catch (e) {
    showToast(`录音处理失败：${e.message || e}`, "err");
    setMode("idle");
  } finally {
    sending = false;
  }
}

async function sendNativeTurn(rec) {
  const userTurn = {
    id: `u${Date.now()}`,
    role: "user",
    text: `语音输入 · ${rec.durationSec.toFixed(1)} 秒 · 16kHz WAV`,
    audioUrl: rec.dataUrl,
  };
  transcript.value = [...transcript.value, userTurn];
  abortCtrl = new AbortController();
  const started = performance.now();
  const assistantTurn = { id: `a${Date.now()}`, role: "assistant", text: "", audioUrl: "", loading: true, elapsed: 0 };
  transcript.value = [...transcript.value, assistantTurn];
  const live = transcript.value[transcript.value.length - 1];
  error.value = "";
  try {
    const j = await voiceTurn({
      audioBase64: rec.base64,
      format: "wav",
      prompt: prompt.value.trim(),
      voice: voiceSeed.value,
      speed: Number(speed.value) || 1,
      signal: abortCtrl.signal,
    });
    if (!j.text && !j.audio) throw new Error("模型没有返回内容");
    live.text = j.text || "（仅语音回复）";
    live.loading = false;
    live.elapsed = (performance.now() - started) / 1000;
    live.usage = j.usage || null;
    if (j.audio?.data) {
      const blob = base64ToBlob(j.audio.data, j.audio.mime || "audio/wav");
      const url = URL.createObjectURL(blob);
      live.audioUrl = url;
      live.audioFormat = j.audio.format || "wav";
      await nextTick();
      const el = document.querySelector(`audio[data-turn="${live.id}"]`);
      if (el) {
        audioEl = el;
        el.addEventListener("ended", () => {
          if (audioEl === el) {
            audioEl = null;
            if (mode.value === "speaking") setMode("idle");
          }
        });
        setMode("speaking");
        soloPlay(el).catch(() => setMode("idle"));
      } else {
        setMode("idle");
      }
    } else {
      setMode("idle");
    }
  } catch (e) {
    if (e?.name === "AbortError") {
      live.loading = false;
      live.text = live.text || "已停止";
      live.aborted = true;
      setMode("idle");
    } else {
      live.loading = false;
      live.error = e?.message || String(e);
      if (!(e instanceof AuthError)) showToast(`语音回合失败：${live.error}`, "err", 4800);
      setMode("idle");
    }
  } finally {
    abortCtrl = null;
  }
}

async function toggleTalk() {
  if (sending) return;
  if (mode.value === "idle") {
    await startListening();
    return;
  }
  if (mode.value === "listening") {
    await finishAndSend();
    return;
  }
  if (mode.value === "speaking") {
    // Barge-in: stop playback and listen again
    stopPlayback();
    await startListening();
    return;
  }
  // thinking: allow interrupting request
  if (mode.value === "thinking") {
    abortCtrl?.abort();
    setMode("idle");
  }
}

async function stopButton() {
  if (mode.value === "listening") {
    if (recorder) {
      const rec = recorder;
      recorder = null;
      try {
        await rec.stop();
      } catch {
        /* ignore */
      }
    }
    clearInterval(timer);
    setMode("idle");
    showToast("已取消本次录音", "info");
    return;
  }
  if (mode.value === "thinking") {
    abortCtrl?.abort();
    setMode("idle");
    return;
  }
  if (mode.value === "speaking") stopPlayback();
}

function stopPlayback() {
  if (audioEl) {
    try {
      audioEl.pause();
      audioEl.currentTime = 0;
    } catch {
      /* ignore */
    }
    audioEl = null;
  }
  setMode("idle");
}

function clearAll() {
  if (recorder) {
    recorder.abort();
    recorder = null;
  }
  abortCtrl?.abort();
  stopPlayback();
  transcript.value = [];
  error.value = "";
}

onMounted(() => {
  engineInfo.value = "HTTP 音频回合：录音 16kHz 单声道 WAV → /v1/chat/completions → 24kHz WAV 语音回复";
});
onBeforeUnmount(() => {
  if (recorder) recorder.abort();
  abortCtrl?.abort();
  clearInterval(timer);
});
</script>

<template>
  <section class="omni-view" data-view="voice" data-testid="omni-voice">
    <div class="grid g-2 omni-voice-grid">
      <div class="card omni-voice-stage">
        <div class="card-h">
          <div>
            <h2>语音对话</h2>
            <p class="omni-sub">直接说话，录音编码为 16kHz 单声道 WAV；MiniCPM-o 原生理解并用 24kHz 语音回答。</p>
          </div>
          <span class="pill" :class="mode !== 'idle' ? 'info' : ''">{{ modeLabel }}</span>
        </div>

        <div class="omni-voice-orb-wrap">
          <div class="omni-voice-orb" :class="mode">
            <span class="vo-ring r1"></span><span class="vo-ring r2"></span><span class="vo-ring r3"></span>
            <span class="vo-core"><Icon :name="mode === 'speaking' ? 'volume' : 'mic'" :size="30" /></span>
            <span class="vo-bars" :style="{ opacity: mode === 'listening' ? 0.35 + level * 0.65 : 0.3 }"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></span>
          </div>
          <div class="omni-voice-status">
            <template v-if="mode === 'idle'">点击下方按钮开始说话</template>
            <template v-else-if="mode === 'listening'">正在听… 停顿约 1.5 秒自动发送 <span class="mono">{{ elapsed.toFixed(1) }}s</span></template>
            <template v-else-if="mode === 'thinking'">正在思考… <span class="mono">{{ elapsed.toFixed(1) }}s</span></template>
            <template v-else>正在说话… 点击话筒可打断（barge-in）</template>
          </div>
        </div>

        <div class="omni-voice-controls">
          <button
            type="button"
            class="btn primary omni-talk-btn"
            :class="{ recording: mode === 'listening' }"
            data-testid="omni-voice-talk"
            :disabled="sending && mode === 'thinking'"
            @click="toggleTalk"
          >
            <Icon :name="mode === 'listening' ? 'stop' : 'mic'" :size="16" />
            <span>
              {{ mode === "idle" ? "点击说话" : mode === "listening" ? "说完了 · 发送" : mode === "thinking" ? "思考中（点击可停止）" : "打断并说话" }}
            </span>
          </button>
          <button type="button" class="btn" :disabled="mode === 'idle'" @click="stopButton">停止</button>
          <button type="button" class="btn" :disabled="!transcript.length" @click="clearAll">清空记录</button>
        </div>

        <p class="omni-hint muted">
          当前走 <strong>HTTP 音频回合</strong>（非 WebSocket）：浏览器录音 16kHz WAV → <code>input_audio</code> +
          <code>modalities:["text","audio"]</code> → 文本 + 24kHz WAV 播放。公网入口的
          <code>wss://…/backend</code> 与 <code>/v1/realtime</code> Upgrade 目前不完整（101 缺 Upgrade / Sec-WebSocket-Accept），
          详情见「能力与说明」。
        </p>

        <div v-if="transcript.length" class="omni-voice-transcript">
          <div v-for="t in transcript" :key="t.id" class="v-turn" :class="t.role">
            <span class="v-role">{{ t.role === "user" ? "你" : "MiniCPM-o" }}</span>
            <div class="v-body">
              <div v-if="t.role === 'user'" class="v-text">{{ t.text }}</div>
              <div v-else>
                <div v-if="t.loading" class="omni-typing"><i></i><i></i><i></i></div>
                <div v-else-if="t.text" class="ap-md" v-html="renderMarkdown(t.text)"></div>
                <div v-if="t.error" class="omni-error-text"><Icon name="close" :size="13" /> {{ t.error }}</div>
              </div>
              <audio v-if="t.audioUrl" :data-turn="t.id" :src="t.audioUrl" controls preload="metadata" @play="soloPlay($event.target)"></audio>
              <div v-if="t.elapsed" class="omni-msg-meta mono">
                {{ t.elapsed.toFixed(2) }}s
                <span v-if="t.usage"> · 输入 {{ t.usage.prompt_tokens ?? "-" }} / 输出 {{ t.usage.completion_tokens ?? "-" }}</span>
              </div>
            </div>
          </div>
        </div>
        <div v-else class="muted omni-empty-text">还没有对话。点击「点击说话」并允许麦克风权限；回答播放时再点话筒即可打断并开始下一轮。</div>
      </div>

      <div class="card">
        <div class="card-h"><h2>语音参数</h2></div>
        <div class="field">
          <label>音色（seed）</label>
          <GlassSelect v-model="voiceSeed" :options="seedOptions" size="md" />
        </div>
        <div class="field" style="margin-top:12px">
          <label>语速 <span class="mono">{{ speedLabel }}</span></label>
          <input v-model.number="speed" type="range" min="0.5" max="2" step="0.1" />
        </div>
        <div class="field" style="margin-top:12px">
          <label>给模型的一句提示</label>
          <textarea v-model="prompt" rows="3"></textarea>
        </div>
        <div class="omni-voice-tips">
          <h4>怎么试</h4>
          <ul>
            <li>点击话筒按钮，对麦克风说话（需要 HTTPS 与权限）</li>
            <li>停顿约 1.5 秒自动结束并发送；最长 30 秒</li>
            <li>模型回答播放时可点击「打断并说话」或停止</li>
            <li>录音为 16kHz 单声道 WAV，回复为 24kHz WAV</li>
          </ul>
        </div>
        <div class="omni-hint muted">{{ engineInfo }}</div>
        <div class="btn-row" style="margin-top:12px">
          <a class="btn sm" href="https://ai.ssemarket.cn/skills/minicpmo-computer-use.md" target="_blank" rel="noopener">
            <Icon name="file" :size="13" /> 参考技能文档
          </a>
        </div>
      </div>
    </div>
  </section>
</template>
