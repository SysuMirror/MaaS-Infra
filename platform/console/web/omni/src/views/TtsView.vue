<script setup>
import { computed, onBeforeUnmount, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import GlassSelect from "../../../src/components/ui/GlassSelect.vue";
import { AuthError, requestTts } from "../api";
import { base64ToBlob, fmtBytes, pcm16ToWavBlob } from "../media";
import { showToast } from "../ui";

const text = ref("你好，我是 MiniCPM-o 5.5。我可以边听、边看、边说，还能边思考边行动。");
const seed = ref("42");
const customVoice = ref("");
const format = ref("wav");
const speed = ref(1);
const busy = ref(false);
const error = ref("");
const result = ref(null); // { audioUrl, downloadUrl, downloadName, format, mime, voice, voiceType, elapsed, size, playbackMime }
const playing = ref(false);

let abortCtrl = null;
let objectUrls = [];

const presets = [
  { label: "自我介绍", text: "你好，我是 MiniCPM-o 5.5。我可以边听、边看、边说，还能边思考边行动。" },
  { label: "温柔提醒", text: "今天天气真好，适合出门散步。你已经连续工作了很久，记得休息一下。" },
  { label: "童谣", text: "一二三四五，上山打老虎。老虎没打着，打到小松鼠。" },
];
const seedOptions = [
  { value: "42", label: "默认 · seed 42" },
  { value: "7", label: "seed 7" },
  { value: "123", label: "seed 123" },
  { value: "2026", label: "seed 2026" },
  { value: "9527", label: "seed 9527" },
];
const formatOptions = [
  { value: "wav", label: "WAV（24kHz）" },
  { value: "mp3", label: "MP3" },
  { value: "pcm16", label: "PCM16（24kHz 原始）" },
];
const speedLabel = computed(() => Number(speed.value).toFixed(1) + "×");
const effectiveVoice = computed(() => customVoice.value.trim() || seed.value);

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

function randomSeed() {
  const opts = seedOptions.map((o) => o.value).filter((v) => v !== seed.value);
  seed.value = opts[Math.floor(Math.random() * opts.length)];
  customVoice.value = "";
  showToast(`已切换音色 seed ${seed.value}`, "info", 1600);
}

function clearResultUrls() {
  for (const u of objectUrls) URL.revokeObjectURL(u);
  objectUrls = [];
}

async function generate() {
  if (busy.value) return;
  const t = text.value.trim();
  if (!t) {
    showToast("请先输入要朗读的文本", "info");
    return;
  }
  if (t.length > 4000) {
    showToast("文本过长（上限 4000 字）", "err");
    return;
  }
  busy.value = true;
  error.value = "";
  abortCtrl = new AbortController();
  const started = performance.now();
  try {
    const res = await requestTts({
      text: t,
      voice: effectiveVoice.value,
      speed: Math.min(2, Math.max(0.5, Number(speed.value) || 1)),
      format: format.value,
      signal: abortCtrl.signal,
    });
    const fmt = (res.format || format.value || "wav").toLowerCase();
    const rawBlob = base64ToBlob(res.data, res.mime || "application/octet-stream");
    let playbackBlob = rawBlob;
    let playbackMime = res.mime || "audio/wav";
    let downloadExt = fmt;
    if (fmt === "pcm16") {
      playbackBlob = pcm16ToWavBlob(res.data, 24000);
      playbackMime = "audio/wav";
      downloadExt = "pcm";
    } else if (fmt === "mp3") {
      playbackBlob = new Blob([rawBlob], { type: "audio/mpeg" });
      playbackMime = "audio/mpeg";
    } else {
      playbackBlob = new Blob([rawBlob], { type: "audio/wav" });
      playbackMime = "audio/wav";
    }
    clearResultUrls();
    const rawUrl = URL.createObjectURL(rawBlob);
    const playUrl = fmt === "wav" ? rawUrl : URL.createObjectURL(playbackBlob);
    objectUrls.push(rawUrl, playUrl);
    result.value = {
      audioUrl: playUrl,
      downloadUrl: rawUrl,
      downloadName: `minicpmo-tts-${Date.now()}.${downloadExt}`,
      format: fmt,
      mime: res.mime,
      playbackMime,
      voice: res.voice || effectiveVoice.value,
      voiceType: res.voiceType || "",
      elapsed: (performance.now() - started) / 1000,
      size: rawBlob.size,
      text: res.text || "",
      transcript: res.transcript || "",
      usage: res.usage || null,
    };
    showToast(`语音已生成（${result.value.elapsed.toFixed(2)}s · ${fmt.toUpperCase()}）`, "ok");
  } catch (e) {
    if (e?.name === "AbortError") return;
    error.value = e?.message || String(e);
    if (!(e instanceof AuthError)) showToast(`语音生成失败：${error.value}`, "err", 4600);
  } finally {
    busy.value = false;
    abortCtrl = null;
  }
}

function stopGenerate() {
  abortCtrl?.abort();
}

onBeforeUnmount(() => {
  abortCtrl?.abort();
  clearResultUrls();
});
</script>

<template>
  <section class="omni-view" data-view="tts" data-testid="omni-tts">
    <div class="grid g-2 omni-tts-grid">
      <div class="card">
        <div class="card-h">
          <div>
            <h2>语音工坊</h2>
            <p class="omni-sub">MiniCPM-o 原生 24kHz 语音输出：音色 seed、语速与 WAV / MP3 / PCM16 格式，可播放与下载。</p>
          </div>
          <span class="pill mono">TTS</span>
        </div>

        <div class="field">
          <label>要朗读的文本</label>
          <textarea v-model="text" rows="5" maxlength="4000"></textarea>
        </div>
        <div class="omni-chips" style="margin-top:8px">
          <button v-for="p in presets" :key="p.label" type="button" class="chip" @click="text = p.text">{{ p.label }}</button>
        </div>

        <div class="omni-form-grid" style="margin-top:14px">
          <div class="field">
            <label>音色 seed</label>
            <GlassSelect v-model="seed" :options="seedOptions" size="md" />
          </div>
          <div class="field">
            <label>音频格式</label>
            <GlassSelect v-model="format" :options="formatOptions" size="md" />
          </div>
        </div>
        <div class="field" style="margin-top:12px">
          <label>参考音色 / 自定义 voice（可选，优先级高于 seed）</label>
          <input v-model="customVoice" type="text" placeholder="留空用 seed；可填配置名、参考音频 URL 或 data:audio/wav;base64,…" autocomplete="off" />
        </div>
        <div class="field" style="margin-top:12px">
          <label>语速 <span class="mono">{{ speedLabel }}</span></label>
          <input v-model.number="speed" type="range" min="0.5" max="2" step="0.1" />
        </div>

        <div class="omni-row-between" style="margin-top:14px">
          <button type="button" class="btn sm" @click="randomSeed"><Icon name="spark" :size="13" /> 换个 seed</button>
          <div class="btn-row">
            <button v-if="busy" type="button" class="btn danger" @click="stopGenerate"><Icon name="stop" :size="13" /> 停止</button>
            <button v-else type="button" class="btn primary" :disabled="!text.trim()" data-testid="omni-tts-generate" @click="generate">
              <Icon name="volume" :size="14" /> 生成语音
            </button>
          </div>
        </div>
        <p class="omni-hint muted">
          走同源 <code>POST /v1/chat/completions</code>：<code>modalities:["text","audio"]</code> +
          <code>audio:&#123;format, speed, voice&#125;</code>；返回 <code>message.audio.data</code> base64。
        </p>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>播放与下载</h2>
          <span class="pill" :class="result ? 'ok' : ''">{{ result ? `${result.format.toUpperCase()} · ${result.elapsed.toFixed(2)}s` : "待生成" }}</span>
        </div>

        <div v-if="error" class="omni-error-box"><Icon name="close" :size="14" /> {{ error }}</div>
        <div v-else-if="!result" class="omni-tts-placeholder muted">
          <Icon name="volume" :size="32" />
          <p>点击「生成语音」后，这里会出现播放器与下载按钮。</p>
        </div>
        <template v-else>
          <div class="omni-tts-result">
            <audio
              :src="result.audioUrl"
              controls
              preload="auto"
              @play="playing = true; soloPlay($event.target)"
              @pause="playing = false"
              @ended="playing = false"
            ></audio>
            <div class="omni-tts-wave" :class="{ playing }" aria-hidden="true">
              <i v-for="n in 32" :key="n" :style="{ height: 18 + ((n * 37) % 55) + '%' }"></i>
            </div>
            <div class="btn-row">
              <a class="btn primary sm" :href="result.downloadUrl" :download="result.downloadName">
                <Icon name="download" :size="13" /> 下载 {{ result.format.toUpperCase() }}
              </a>
              <span class="muted mono" style="font-size:11.5px">{{ fmtBytes(result.size) }} · {{ result.playbackMime }}</span>
            </div>
            <div class="omni-tts-meta mono muted">
              <span>音色 {{ result.voice }}<template v-if="result.voiceType">（{{ result.voiceType }}）</template></span>
              <span>语速 {{ speedLabel }}</span>
              <span>文本 {{ text.length }} 字</span>
              <span v-if="result.usage">输入 {{ result.usage.prompt_tokens ?? "-" }} / 输出 {{ result.usage.completion_tokens ?? "-" }}</span>
            </div>
            <div v-if="result.format === 'pcm16'" class="omni-hint muted">
              原始 PCM16（24kHz 单声道 16-bit）供下载；播放器使用自动封装后的 WAV。
            </div>
            <div class="omni-tts-lyrics">{{ text }}</div>
          </div>
        </template>
      </div>
    </div>
  </section>
</template>
