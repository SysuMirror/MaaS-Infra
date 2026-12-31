<script setup>
import { computed, onBeforeUnmount, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import GlassSwitch from "../../../src/components/ui/GlassSwitch.vue";
import GlassSelect from "../../../src/components/ui/GlassSelect.vue";
import { renderMarkdown } from "../../../src/utils/markdown";
import { AuthError, OMNI_MODEL, chatStream, requestTts } from "../api";
import { base64ToBlob, extractFramesFromVideo, fileToDataURL, fmtBytes, generateSampleVideo } from "../media";
import { openLightbox, showToast } from "../ui";

const MAX_VIDEO_BYTES = 40 * 1024 * 1024;
const MAX_NATIVE_BYTES = 16 * 1024 * 1024; // base64 ≈1.33x, gateway body limit 32MB

const videoFile = ref(null);
const videoUrl = ref("");
const videoMeta = ref({ duration: 0, width: 0, height: 0, frames: [] });
const extracting = ref(false);
const generatingSample = ref(false);
const nativeMode = ref(true);
const extractAudio = ref(true);
const fps = ref(1);
const maxFrames = ref(8);
const maxSide = ref(896);
const question = ref("请描述这段视频的内容，并说出画面中发生的变化。");
const analyzing = ref(false);
const ttsOn = ref(false);
const ttsBusy = ref(false);
const resultText = ref("");
const resultMeta = ref("");
const resultMode = ref("");
const error = ref("");
const audioUrl = ref("");
const dragOver = ref(false);
const fileInput = ref(null);
let abortCtrl = null;
let ttsUrl = null;

const fpsOptions = [
  { value: 0.5, label: "0.5 帧/秒" },
  { value: 1, label: "1 帧/秒" },
  { value: 2, label: "2 帧/秒" },
  { value: 4, label: "4 帧/秒" },
];
const frameOptions = [4, 6, 8, 12, 16].map((n) => ({ value: n, label: `${n} 帧` }));
const sideOptions = [512, 640, 896, 1024, 1280].map((n) => ({ value: n, label: `${n}px` }));

const extractFps = computed(() => (nativeMode.value ? fps.value : Math.min(2, Number(fps.value) || 1)));

function revokeVideoUrl() {
  if (videoUrl.value) {
    URL.revokeObjectURL(videoUrl.value);
    videoUrl.value = "";
  }
}

function setVideoFile(file, opts = {}) {
  if (!file) return;
  if (file.size > MAX_VIDEO_BYTES) {
    showToast(`视频超过 ${Math.round(MAX_VIDEO_BYTES / 1048576)}MB，已取消`, "err");
    return;
  }
  if (!String(file.type || "").startsWith("video/") && !/\.(mp4|webm|mov|m4v|mkv)$/i.test(file.name)) {
    showToast("请选择视频文件（MP4 / WebM / MOV）", "err");
    return;
  }
  revokeVideoUrl();
  videoFile.value = file;
  videoUrl.value = URL.createObjectURL(file);
  videoMeta.value = { duration: opts.knownDuration || 0, width: 0, height: 0, frames: [] };
  resultText.value = "";
  resultMeta.value = "";
  resultMode.value = "";
  error.value = "";
  if (audioUrl.value) {
    URL.revokeObjectURL(audioUrl.value);
    audioUrl.value = "";
  }
  return extractAndRender();
}

async function extractAndRender() {
  if (!videoFile.value) return;
  extracting.value = true;
  try {
    const meta = await extractFramesFromVideo(videoFile.value, {
      fps: Number(fps.value) || 1,
      maxFrames: Number(maxFrames.value) || 8,
      maxSide: 896,
      duration: videoMeta.value.duration,
    });
    videoMeta.value = meta;
  } catch (e) {
    showToast(`抽帧失败：${e.message || e}`, "err");
  } finally {
    extracting.value = false;
  }
}

async function onFilePicked(e) {
  const f = e.target.files?.[0];
  e.target.value = "";
  if (f) await setVideoFile(f);
}

async function onDrop(e) {
  dragOver.value = false;
  const f = e.dataTransfer?.files?.[0];
  if (f) await setVideoFile(f);
}

async function makeSample() {
  if (generatingSample.value) return;
  generatingSample.value = true;
  try {
    const file = await generateSampleVideo();
    await setVideoFile(file, { knownDuration: 3.6 });
    showToast("示例视频已生成（3.6 秒）", "ok");
  } catch (e) {
    showToast(`生成示例视频失败：${e.message || e}`, "err");
  } finally {
    generatingSample.value = false;
  }
}

function buildFrameParts(q) {
  const parts = [{ type: "text", text: q }];
  const m = videoMeta.value;
  const ts = m.frames.map((f) => `${f.t.toFixed(1)}s`).join("、");
  parts.push({ type: "text", text: `（以下是从视频「${videoFile.value?.name || "video"}」抽取的 ${m.frames.length} 帧，时间点：${ts}）` });
  for (const f of m.frames) parts.push({ type: "image_url", image_url: { url: f.dataUrl } });
  return parts;
}

async function runAnalysis(useNative) {
  const q = question.value.trim() || "请描述这段视频的内容。";
  let parts;
  const payload = { model: OMNI_MODEL, max_tokens: 700 };
  if (useNative) {
    if (!videoFile.value) throw new Error("请先选择视频");
    if (videoFile.value.size > MAX_NATIVE_BYTES) {
      throw new Error(`服务端视频上传需 ≤ ${MAX_NATIVE_BYTES / 1048576}MB（网关请求上限 32MB），请改用浏览器抽帧`);
    }
    const dataUrl = await fileToDataURL(videoFile.value);
    parts = [
      { type: "text", text: q },
      // Verified format against release k: video_url object + top-level video_options.
      { type: "video_url", video_url: { url: dataUrl } },
    ];
    payload.video_options = {
      fps: Number(fps.value) || 1,
      max_frames: Number(maxFrames.value) || 8,
      max_side: Number(maxSide.value) || 896,
      extract_audio: !!extractAudio.value,
    };
  } else {
    if (!videoMeta.value.frames.length) throw new Error("还没有抽到视频帧，请等待抽帧完成");
    parts = buildFrameParts(q);
  }
  payload.messages = [{ role: "user", content: parts }];
  let partial = "";
  const res = await chatStream(payload, {
    signal: abortCtrl?.signal,
    onDelta: (_d, full) => {
      partial = full;
      resultText.value = full;
    },
  });
  return { text: res.text || partial, model: res.model, usage: res.usage };
}

async function analyze() {
  if (analyzing.value) return;
  if (!videoFile.value) {
    showToast("请先选择一段视频，或点击「生成示例视频」", "info");
    return;
  }
  const wantNative = nativeMode.value;
  analyzing.value = true;
  error.value = "";
  resultText.value = "";
  resultMeta.value = "";
  resultMode.value = "";
  if (audioUrl.value) {
    URL.revokeObjectURL(audioUrl.value);
    audioUrl.value = "";
  }
  abortCtrl = new AbortController();
  const started = performance.now();
  try {
    let res;
    let modeLabel = wantNative ? "服务端抽帧 + 音轨" : "浏览器抽帧";
    try {
      res = await runAnalysis(wantNative);
    } catch (e) {
      if (wantNative && e?.name !== "AbortError" && !(e instanceof AuthError)) {
        showToast(`服务端视频解码失败，改用浏览器抽帧重试：${e.message || e}`, "err", 4600);
        modeLabel = "浏览器抽帧（服务端失败回退）";
        resultText.value = "";
        res = await runAnalysis(false);
      } else {
        throw e;
      }
    }
    if (!res.text.trim()) res.text = "（模型没有返回内容）";
    resultText.value = res.text;
    resultMode.value = modeLabel;
    const elapsed = ((performance.now() - started) / 1000).toFixed(1);
    resultMeta.value = `${res.model || OMNI_MODEL} · ${modeLabel} · ${elapsed}s${res.usage ? ` · 输入 ${res.usage.prompt_tokens ?? "-"} / 输出 ${res.usage.completion_tokens ?? "-"}` : ""}`;
    if (ttsOn.value) {
      ttsBusy.value = true;
      try {
        const tts = await requestTts({ text: res.text, voice: "42", speed: 1, format: "wav", signal: abortCtrl?.signal });
        const blob = base64ToBlob(tts.data, tts.mime || "audio/wav");
        if (ttsUrl) URL.revokeObjectURL(ttsUrl);
        ttsUrl = URL.createObjectURL(blob);
        audioUrl.value = ttsUrl;
      } catch (e) {
        if (e?.name !== "AbortError") showToast(`语音合成失败：${e.message || e}`, "err");
      } finally {
        ttsBusy.value = false;
      }
    }
  } catch (e) {
    if (e?.name === "AbortError") {
      resultMeta.value = "已停止分析";
    } else {
      error.value = e?.message || String(e);
      if (!(e instanceof AuthError)) showToast(`分析失败：${error.value}`, "err", 4600);
    }
  } finally {
    analyzing.value = false;
    abortCtrl = null;
  }
}

function stopAnalyze() {
  abortCtrl?.abort();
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
  el.play().catch(() => {});
}

onBeforeUnmount(() => {
  abortCtrl?.abort();
  revokeVideoUrl();
  if (audioUrl.value) URL.revokeObjectURL(audioUrl.value);
  if (ttsUrl) URL.revokeObjectURL(ttsUrl);
});
</script>

<template>
  <section class="omni-view" data-view="video" data-testid="omni-video">
    <div class="grid g-2 omni-video-grid">
      <div class="card">
        <div class="card-h">
          <div>
            <h2>视频输入</h2>
            <p class="omni-sub">浏览器抽帧作为多张图片，或由 MiniCPM-o 服务端自动抽帧 + 提取首条音轨。</p>
          </div>
          <span class="pill mono">{{ OMNI_MODEL }}</span>
        </div>

        <div
          class="omni-dropzone"
          :class="{ 'has-video': !!videoUrl, dragover: dragOver }"
          @click="fileInput?.click()"
          @dragenter.prevent="dragOver = true"
          @dragover.prevent="dragOver = true"
          @dragleave.prevent="dragOver = false"
          @drop.prevent="onDrop"
        >
          <video v-if="videoUrl" :src="videoUrl" controls muted playsinline class="omni-video-preview" @click.stop></video>
          <div v-else class="omni-drop-inner">
            <Icon name="video" :size="34" />
            <strong>把视频拖到这里，或点击选择</strong>
            <span class="muted">MP4 / WebM / MOV · 客户端抽帧 ≤ 40MB · 服务端上传 ≤ 16MB</span>
          </div>
        </div>
        <button type="button" class="hidden-input-btn" @click="fileInput?.click()"></button>
        <input ref="fileInput" type="file" accept="video/*" hidden @change="onFilePicked" />

        <div class="btn-row" style="margin-top:12px">
          <button type="button" class="btn sm" @click="fileInput?.click()"><Icon name="upload" :size="13" /> 选择视频</button>
          <button type="button" class="btn sm" :disabled="generatingSample" @click="makeSample">
            <Icon :name="generatingSample ? 'loader' : 'spark'" :size="13" :class="{ 'ico-spin': generatingSample }" />
            {{ generatingSample ? "正在录制示例…" : "生成示例视频" }}
          </button>
          <span class="muted mono" style="font-size:11.5px">
            <template v-if="videoFile">
              {{ videoFile.name }} · {{ fmtBytes(videoFile.size) }}
              <template v-if="videoMeta.duration"> · {{ videoMeta.duration.toFixed(1) }}s · {{ videoMeta.width }}×{{ videoMeta.height }}</template>
            </template>
          </span>
        </div>

        <div v-if="extracting" class="omni-loading muted"><Icon name="loader" :size="13" class="ico-spin" /> 正在解码视频并抽帧…</div>
        <div v-else-if="videoMeta.frames.length" class="omni-filmstrip">
          <button v-for="(f, i) in videoMeta.frames" :key="i" type="button" class="frame-item" @click="openLightbox(f.dataUrl)">
            <img :src="f.dataUrl" :alt="`frame ${i + 1}`" />
            <span class="mono">#{{ i + 1 }} · {{ f.t.toFixed(1) }}s</span>
          </button>
        </div>

        <div class="omni-form-grid" style="margin-top:14px">
          <div class="field">
            <label>抽帧频率</label>
            <GlassSelect v-model="fps" :options="fpsOptions" size="sm" @change="extractAndRender" />
          </div>
          <div class="field">
            <label>最多帧数</label>
            <GlassSelect v-model="maxFrames" :options="frameOptions" size="sm" @change="extractAndRender" />
          </div>
          <div class="field">
            <label>服务端 max_side</label>
            <GlassSelect v-model="maxSide" :options="sideOptions" size="sm" />
          </div>
        </div>

        <div class="omni-mode-row">
          <GlassSwitch v-model="nativeMode" label="MiniCPM-o 服务端自动抽帧 + 音轨" />
          <GlassSwitch v-if="nativeMode" v-model="extractAudio" label="提取音轨" />
        </div>
        <p v-if="nativeMode" class="omni-hint muted">
          使用已验证格式 <code>{"type":"video_url","video_url":{"url":"data:video/...base64,..."}}</code> + 顶层
          <code>video_options</code>；服务端解码失败会自动回退到浏览器抽帧。
        </p>

        <div class="field" style="margin-top:12px">
          <label>你的问题</label>
          <textarea v-model="question" rows="2" placeholder="请描述这段视频的内容…"></textarea>
        </div>
        <div class="omni-row-between" style="margin-top:12px">
          <GlassSwitch v-model="ttsOn" label="分析后语音播报" />
          <div class="btn-row">
            <button v-if="analyzing" type="button" class="btn danger" @click="stopAnalyze"><Icon name="stop" :size="13" /> 停止</button>
            <button v-else type="button" class="btn primary" :disabled="analyzing || !videoFile" data-testid="omni-video-analyze" @click="analyze">
              <Icon name="play" :size="13" /> 开始分析
            </button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>分析结果</h2>
          <span class="pill" :class="resultMode ? 'ok' : ''">{{ resultMode || "待分析" }}</span>
        </div>
        <div v-if="error" class="omni-error-box"><Icon name="close" :size="14" /> {{ error }}</div>
        <div v-else-if="resultText" class="ap-md omni-result-text" v-html="renderMarkdown(resultText)"></div>
        <div v-else class="muted omni-empty-text">
          {{ analyzing ? "正在把视频/帧交给模型并流式生成结果…" : "选择一段视频后点击「开始分析」，这里会流式显示模型对视频的描述。" }}
        </div>
        <div v-if="analyzing && resultText" class="omni-loading muted"><Icon name="loader" :size="13" class="ico-spin" /> 生成中…</div>
        <div v-if="ttsBusy" class="omni-audio-slot muted"><Icon name="loader" :size="13" class="ico-spin" /> 正在合成语音…</div>
        <div v-else-if="audioUrl" class="omni-audio-slot">
          <audio :src="audioUrl" controls preload="auto" @play="soloPlay($event.target)"></audio>
          <a class="btn sm" :href="audioUrl" download="minicpmo-video-tts.wav"><Icon name="download" :size="12" /> 下载</a>
        </div>
        <div v-if="resultMeta" class="muted mono" style="font-size:11.5px;margin-top:10px">{{ resultMeta }}</div>
      </div>
    </div>
  </section>
</template>
