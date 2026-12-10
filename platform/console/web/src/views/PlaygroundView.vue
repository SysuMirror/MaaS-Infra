<script setup>
import { computed, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import { fmtMs, showToast, watchJob } from "../stores/console";
import BarBreakdown from "../components/BarBreakdown.vue";

// Playground state
const target = ref("gateway");
const model = ref("qwen3.8-flash");
const prompt = ref("请用两句话说明 PagedAttention 与 KV Cache 的核心作用。");
const systemMsg = ref("");
const maxTokens = ref(256);
const temperature = ref(0.2);
const enableThinking = ref(false);
const synthImage = ref("");
const imageDataUrl = ref("");
const running = ref(false);
const result = ref(null);

// Benchmark viewer state
const benchmarks = ref([]);
const selectedBench = ref("");
const benchPayload = ref(null);
const showRawJson = ref(false);

const presets = [
  { label: "快速逻辑测试", prompt: "17*23 等于多少？只回答数字。", synth: "", think: false, max: 64 },
  { label: "深度思考测试", prompt: "证明根号 2 是无理数，步骤简洁。", synth: "", think: true, max: 512 },
  { label: "512² 视觉冷测", prompt: "图片里背景是什么颜色、中间数字是多少？用一句话回答。", synth: "512", think: false, max: 96 },
  { label: "1024² 视觉冷测", prompt: "图片里背景是什么颜色、中间数字是多少？用一句话回答。", synth: "1024", think: false, max: 96 },
];

function applyPreset(p) {
  prompt.value = p.prompt;
  synthImage.value = p.synth;
  imageDataUrl.value = "";
  enableThinking.value = p.think;
  maxTokens.value = p.max;
}

function onImageFile(e) {
  const f = e.target.files?.[0];
  if (!f) return;
  if (f.size > 8 * 1024 * 1024) {
    showToast("图片不能超过 8 MB");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    imageDataUrl.value = String(reader.result || "");
    synthImage.value = "";
  };
  reader.readAsDataURL(f);
}

function clearImage() {
  imageDataUrl.value = "";
  synthImage.value = "";
}

async function runPlayground() {
  if (!prompt.value.trim()) return showToast("请输入测试提示词");
  running.value = true;
  result.value = null;
  const r = await infraApi.playground({
    target: target.value,
    model: model.value,
    prompt: prompt.value,
    system: systemMsg.value,
    max_tokens: Number(maxTokens.value) || 256,
    temperature: Number(temperature.value) || 0,
    enable_thinking: enableThinking.value,
    image_data_url: imageDataUrl.value,
    synthetic_image: synthImage.value,
  });
  running.value = false;
  result.value = r.data || { ok: false, error: r.error || "请求失败" };
  if (!result.value.ok) showToast("调用失败: " + (result.value.error || ""));
}

async function runDiag(kind) {
  const r = await infraApi.runDiag(kind);
  if (!r.ok) return showToast("启动失败: " + r.error);
  watchJob(r.data.id);
  showToast("已启动任务，可在右下角查看进度");
}

async function loadBenchmarks() {
  const r = await infraApi.benchmarks();
  if (r.ok) {
    benchmarks.value = r.data || [];
    if (benchmarks.value.length && !selectedBench.value) {
      openBench(benchmarks.value[0].name);
    }
  }
}

async function openBench(name) {
  selectedBench.value = name;
  const r = await infraApi.readBenchmark(name);
  if (r.ok) benchPayload.value = r.data?.data ?? r.data;
}

const benchChart = computed(() => {
  const d = benchPayload.value;
  if (!d || typeof d !== "object") return { items: [], unit: "", title: "" };
  if (Array.isArray(d.stages)) {
    return {
      title: "并发总吞吐 (tok/s)",
      unit: " tok/s",
      items: d.stages.map((s) => ({ label: `N=${s.concurrency} (${s.avg_ms}ms)`, count: s.agg_tps || 0 })),
    };
  }
  if (Array.isArray(d.V1_resolution_sweep)) {
    return {
      title: "分辨率冷启动首字延迟 (ms)",
      unit: " ms",
      items: d.V1_resolution_sweep.map((x) => ({
        label: `${x.res || x.label} (${x.cold?.prompt_tokens ?? "-"} tok · 热缓存 ${Math.round(x.warm_cache?.ttft_ms ?? 0)}ms)`,
        count: Math.round(x.cold?.ttft_ms ?? x.cold?.total_ms ?? 0),
      })),
    };
  }
  if (Array.isArray(d.results)) {
    return {
      title: "基准对比",
      unit: "",
      items: d.results.slice(0, 12).map((x, i) => ({
        label: x.name || x.case || x.scenario || `#${i + 1}`,
        count: Math.round(x.agg_tps || x.decode_tps || x.qps || x.p50_ms || x.wall_ms || x.ms || 0),
      })),
    };
  }
  if (d.scenarios && typeof d.scenarios === "object") {
    return {
      title: "场景指标对比",
      unit: "",
      items: Object.entries(d.scenarios).map(([k, v]) => ({
        label: k,
        count: Math.round(v.qps || v.agg_tps || v.avg_ms || v.p50_ms || v.ok || 0),
      })),
    };
  }
  return { items: [], unit: "", title: "" };
});

onMounted(loadBenchmarks);
</script>

<template>
  <div>
    <!-- Top Row: Playground (left) + 1-Click Diagnostics (right) -->
    <div class="grid g-play">
      <!-- Live Text & Vision Playground -->
      <div class="card">
        <div class="card-h">
          <h2>在线推理调试台 (Text & Vision)</h2>
          <div class="btn-row">
            <button v-for="p in presets" :key="p.label" class="btn sm" @click="applyPreset(p)">{{ p.label }}</button>
          </div>
        </div>

        <div class="play-params">
          <div class="field">
            <label>调用路径</label>
            <select v-model="target">
              <option value="gateway">网关 (:8080)</option>
              <option value="direct">直连引擎 (:8093)</option>
            </select>
          </div>
          <div class="field">
            <label>模型别名</label>
            <select v-model="model">
              <option value="qwen3.8-flash">qwen3.8-flash</option>
              <option value="qwen4-35ba3b">qwen4-35ba3b</option>
              <option value="qwen3.8-flash-fast">qwen3.8-flash-fast</option>
            </select>
          </div>
          <div class="field">
            <label>max_tokens</label>
            <input v-model.number="maxTokens" type="number" min="8" max="2048" />
          </div>
          <div class="field">
            <label>温度</label>
            <input v-model.number="temperature" type="number" step="0.1" min="0" max="2" />
          </div>
          <label style="display:inline-flex;align-items:center;gap:5px;font-size:12.5px;height:30px;cursor:pointer;white-space:nowrap">
            <input v-model="enableThinking" type="checkbox" /> 思考模式
          </label>
        </div>

        <div class="field" style="margin-bottom:10px">
          <label>Prompt</label>
          <textarea v-model="prompt" rows="3" placeholder="输入文本或配合图片提问…"></textarea>
        </div>

        <div class="btn-row" style="justify-content:space-between;margin-bottom:12px">
          <div class="btn-row">
            <label class="btn sm" style="cursor:pointer">
              上传图片
              <input type="file" accept="image/*" style="display:none" @change="onImageFile" />
            </label>
            <button class="btn sm" :class="{ 'active-seg': synthImage === '512' }" @click="synthImage = synthImage === '512' ? '' : '512'; imageDataUrl = ''">
              内置 512² 图
            </button>
            <button class="btn sm" :class="{ 'active-seg': synthImage === '1024' }" @click="synthImage = synthImage === '1024' ? '' : '1024'; imageDataUrl = ''">
              内置 1024² 图
            </button>
            <img v-if="imageDataUrl" :src="imageDataUrl" class="img-thumb" alt="preview" />
            <span v-else-if="synthImage" class="pill info">合成 {{ synthImage }}×{{ synthImage }}</span>
            <button v-if="imageDataUrl || synthImage" class="btn sm" @click="clearImage">清除图片</button>
          </div>
          <button class="btn primary" :disabled="running" @click="runPlayground">
            {{ running ? "推理中…" : "发送测试" }}
          </button>
        </div>

        <!-- Result & Live Metrics -->
        <div v-if="result">
          <div v-if="!result.ok" class="err-banner mono">{{ result.error }}</div>
          <template v-else>
            <div class="grid g-4" style="margin-bottom:10px">
              <div class="gm">
                <span>首字延迟 (TTFT)</span>
                <strong class="mono">{{ fmtMs(result.metrics?.ttft_ms) }}</strong>
              </div>
              <div class="gm">
                <span>解码速度</span>
                <strong class="mono c-ok">{{ result.metrics?.decode_tps }} t/s</strong>
              </div>
              <div class="gm">
                <span>总耗时</span>
                <strong class="mono">{{ fmtMs(result.metrics?.total_ms) }}</strong>
              </div>
              <div class="gm">
                <span>Tokens (缓存)</span>
                <strong class="mono">{{ result.metrics?.prompt_tokens }}→{{ result.metrics?.completion_tokens }} ({{ result.metrics?.cache_hit_pct }}%)</strong>
              </div>
            </div>

            <div v-if="result.reasoning" class="play-reason">
              <div style="font-weight:600;margin-bottom:4px;color:var(--purple)">思考过程</div>
              {{ result.reasoning }}
            </div>
            <div class="play-output">{{ result.content || "(空响应)" }}</div>
          </template>
        </div>
      </div>

      <!-- Right: One-Click Diagnostics & Benchmarks -->
      <div class="grid" style="align-content:start">
        <div class="card">
          <div class="card-h"><h2>一键巡检与压测</h2></div>
          <div class="grid g-2">
            <button class="btn ok" @click="runDiag('text_probe')">文本 3 题探活</button>
            <button class="btn" @click="runDiag('vision_probe')">512² 视觉探活</button>
            <button class="btn" @click="runDiag('ecosystem_probe')">7 节点全生态探活</button>
            <button class="btn primary" @click="runDiag('contract')">20/20 契约门禁</button>
            <button class="btn warn" style="grid-column:1 / -1" @click="runDiag('quick_bench')">
              在线并发压测 (N=1 & N=4 · 自动存报告)
            </button>
          </div>
        </div>

        <div class="card">
          <div class="card-h">
            <h2>压测报告库</h2>
            <button class="btn sm" @click="loadBenchmarks">刷新</button>
          </div>
          <div class="table-wrap" style="max-height:240px">
            <table>
              <thead>
                <tr><th>报告文件</th><th>大小</th><th></th></tr>
              </thead>
              <tbody>
                <tr v-if="!benchmarks.length"><td colspan="3" class="muted">暂无压测报告</td></tr>
                <tr
                  v-for="b in benchmarks"
                  :key="b.name"
                  class="clickable"
                  :style="selectedBench === b.name ? 'background:var(--accent-bg)' : ''"
                  @click="openBench(b.name)"
                >
                  <td class="mono">{{ b.name }}</td>
                  <td class="mono muted">{{ b.size_kb != null ? `${b.size_kb} KB` : "-" }}</td>
                  <td><span class="pill" :class="selectedBench === b.name ? 'info' : ''">查看</span></td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

    <!-- Bottom: Structured Benchmark Visualizer -->
    <div v-if="benchPayload" class="card sec-gap">
      <div class="card-h">
        <h2>报告详情 · <span class="mono">{{ selectedBench }}</span></h2>
        <button class="btn sm" @click="showRawJson = !showRawJson">{{ showRawJson ? "可视化视图" : "原始 JSON" }}</button>
      </div>

      <template v-if="!showRawJson && benchChart.items.length">
        <div class="grid g-2">
          <div>
            <div class="muted" style="font-size:12px;margin-bottom:8px">{{ benchChart.title }}</div>
            <BarBreakdown :items="benchChart.items" :unit="benchChart.unit" color="#7c3aed" />
          </div>
          <div class="table-wrap" style="max-height:300px">
            <table v-if="Array.isArray(benchPayload.stages)">
              <thead>
                <tr><th>并发 N</th><th>成功</th><th>墙钟耗时</th><th>均值耗时</th><th>总吞吐</th></tr>
              </thead>
              <tbody>
                <tr v-for="s in benchPayload.stages" :key="s.concurrency">
                  <td class="mono">N={{ s.concurrency }}</td>
                  <td><span class="pill" :class="s.ok === s.total ? 'ok' : 'err'">{{ s.ok }}/{{ s.total }}</span></td>
                  <td class="mono">{{ s.wall_s }}s</td>
                  <td class="mono">{{ s.avg_ms }}ms</td>
                  <td class="mono"><strong>{{ s.agg_tps }} tok/s</strong></td>
                </tr>
              </tbody>
            </table>
            <pre v-else class="logbox" style="max-height:260px">{{ JSON.stringify(benchPayload, null, 2) }}</pre>
          </div>
        </div>
      </template>
      <pre v-else class="logbox" style="max-height:360px">{{ JSON.stringify(benchPayload, null, 2) }}</pre>
    </div>
  </div>
</template>
