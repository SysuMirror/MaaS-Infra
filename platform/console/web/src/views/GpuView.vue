<script setup>
import { computed, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { confirmAction, showToast, store, watchJob } from "../stores/console";
import GpuCard from "../components/GpuCard.vue";
import LineChart from "../components/LineChart.vue";

const gpus = computed(() => store.overview?.gpus || []);
const sparkCard = computed(() => (store.overview?.cluster?.spark?.cards || [])[0] || null);
const series = computed(() => store.timeseries?.series || []);

const selectedGpus = ref([]);
const dryRunMsg = ref("");

watch(
  () => store.overview?.services?.llm?.gpus,
  (val) => {
    if (val && !selectedGpus.value.length) selectedGpus.value = [...val];
  },
  { immediate: true }
);

const utilLines = [
  { label: "GPU 0", get: (p) => p.gpus?.[0]?.u ?? 0, color: "#1a7cf8", fill: "rgba(26,124,248,.10)" },
  { label: "GPU 1", get: (p) => p.gpus?.[1]?.u ?? 0, color: "#0e9f6e", fill: "rgba(14,159,110,.08)" },
  { label: "GPU 2", get: (p) => p.gpus?.[2]?.u ?? 0, color: "#d97706" },
];
const vramLines = [
  { label: "GPU 0", get: (p) => Number(((p.gpus?.[0]?.m || 0) / 1024).toFixed(1)), color: "#1a7cf8" },
  { label: "GPU 1", get: (p) => Number(((p.gpus?.[1]?.m || 0) / 1024).toFixed(1)), color: "#0e9f6e" },
  { label: "GPU 2", get: (p) => Number(((p.gpus?.[2]?.m || 0) / 1024).toFixed(1)), color: "#d97706" },
];
const tempLines = [
  { label: "GPU 0", get: (p) => p.gpus?.[0]?.t ?? 0, color: "#1a7cf8" },
  { label: "GPU 1", get: (p) => p.gpus?.[1]?.t ?? 0, color: "#0e9f6e" },
  { label: "GPU 2", get: (p) => p.gpus?.[2]?.t ?? 0, color: "#d97706" },
];
const powerLines = [
  { label: "GPU 0", get: (p) => p.gpus?.[0]?.w ?? 0, color: "#1a7cf8", fill: "rgba(26,124,248,.08)" },
  { label: "GPU 1", get: (p) => p.gpus?.[1]?.w ?? 0, color: "#0e9f6e", fill: "rgba(14,159,110,.08)" },
  { label: "GPU 2", get: (p) => p.gpus?.[2]?.w ?? 0, color: "#d97706" },
];

function toggleGpu(idx) {
  const s = new Set(selectedGpus.value);
  if (s.has(idx)) s.delete(idx);
  else s.add(idx);
  selectedGpus.value = [...s].sort((a, b) => a - b);
}

async function applyLlm(dryRun) {
  if (!selectedGpus.value.length) return showToast("请至少选 1 张卡");
  if (!dryRun) {
    const ok = await confirmAction("切换 LLM 显卡", `切换至 GPU [${selectedGpus.value.join(", ")}]，自动暂挂 watchdog 并重启 strata-a（约 8~15s）。`);
    if (!ok) return;
  }
  const r = await infraApi.setLlmGpus(selectedGpus.value, dryRun);
  if (!r.ok) return showToast("失败: " + r.error);
  if (dryRun) {
    dryRunMsg.value = "预检: " + JSON.stringify(r.data.result);
    showToast("预检通过");
  } else {
    watchJob(r.data.id);
  }
}

async function applyFace(target) {
  if (!(await confirmAction("切换人脸显卡", `迁移 face-service 至 ${target.toUpperCase()}（约 2s）？`))) return;
  const r = await infraApi.setFaceGpu(target, false);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

async function release(idx) {
  if (!(await confirmAction(`释放 GPU ${idx}`, `迁走本 Pod 在 GPU ${idx} 上的全部服务（人脸切 CPU，LLM 迁至剩余卡）。`, true))) return;
  const r = await infraApi.releaseGpu(idx, "cpu", false);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}
</script>

<template>
  <div>
    <div class="grid g-3">
      <GpuCard v-for="g in gpus" :key="g.index" :gpu="g" />
    </div>

    <div v-if="sparkCard" class="card sec-gap">
      <div class="card-h" style="margin-bottom:4px">
        <h2>远端 · {{ sparkCard.name }}</h2>
        <span class="badge info mono">
          {{ (sparkCard.used_mib / 1024).toFixed(1) }}/{{ (sparkCard.total_mib / 1024).toFixed(0) }}G · {{ sparkCard.temp_c }}°C · {{ sparkCard.power_w }}W
        </span>
      </div>
      <div class="bar">
        <div class="bar-fill" :style="{ width: Math.round((sparkCard.used_mib * 100) / Math.max(1, sparkCard.total_mib)) + '%' }"></div>
      </div>
    </div>

    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>GPU 算力利用率 (%)</h2>
          <div class="chart-legend">
            <span><i style="background:#1a7cf8"></i>GPU 0</span>
            <span><i style="background:#0e9f6e"></i>GPU 1</span>
            <span><i style="background:#d97706"></i>GPU 2</span>
          </div>
        </div>
        <LineChart :series="series" :lines="utilLines" :y-max="100" unit="%" />
      </div>
      <div class="card">
        <div class="card-h">
          <h2>GPU 显存占用 (GiB)</h2>
          <div class="chart-legend">
            <span><i style="background:#1a7cf8"></i>GPU 0</span>
            <span><i style="background:#0e9f6e"></i>GPU 1</span>
            <span><i style="background:#d97706"></i>GPU 2</span>
          </div>
        </div>
        <LineChart :series="series" :lines="vramLines" :y-max="24" unit="G" />
      </div>
      <div class="card">
        <div class="card-h">
          <h2>GPU 温度 (°C)</h2>
          <div class="chart-legend">
            <span><i style="background:#1a7cf8"></i>GPU 0</span>
            <span><i style="background:#0e9f6e"></i>GPU 1</span>
            <span><i style="background:#d97706"></i>GPU 2</span>
          </div>
        </div>
        <LineChart :series="series" :lines="tempLines" :y-max="90" unit="°" />
      </div>
      <div class="card">
        <div class="card-h">
          <h2>GPU 功耗 (W)</h2>
          <div class="chart-legend">
            <span><i style="background:#1a7cf8"></i>GPU 0</span>
            <span><i style="background:#0e9f6e"></i>GPU 1</span>
            <span><i style="background:#d97706"></i>GPU 2</span>
          </div>
        </div>
        <LineChart :series="series" :lines="powerLines" unit="W" />
      </div>
    </div>

    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h"><h2>LLM 卡位分配</h2></div>
        <div class="gpu-checks">
          <label v-for="g in gpus" :key="g.index" class="gpu-chk" :class="{ checked: selectedGpus.includes(g.index) }">
            <input type="checkbox" :checked="selectedGpus.includes(g.index)" @change="toggleGpu(g.index)" />
            GPU {{ g.index }}
          </label>
        </div>
        <div class="actions" style="margin-top:12px">
          <button class="btn btn-xs" @click="selectedGpus = [0, 1]">0+1 默认</button>
          <button class="btn btn-xs" @click="selectedGpus = [0, 2]">0+2</button>
          <button class="btn btn-xs" @click="selectedGpus = [1, 2]">1+2</button>
          <button class="btn btn-xs" @click="selectedGpus = [0]">单卡 0</button>
          <span style="flex:1"></span>
          <button class="btn btn-sm" @click="applyLlm(true)">预检</button>
          <button class="btn btn-primary btn-sm" @click="applyLlm(false)">应用切卡</button>
        </div>
        <div v-if="dryRunMsg" class="muted mono" style="margin-top:8px">{{ dryRunMsg }}</div>
      </div>

      <div class="card">
        <div class="card-h"><h2>人脸卡位与一键腾卡</h2></div>
        <div class="actions" style="margin-bottom:12px">
          <span class="muted">人脸服务：</span>
          <button class="btn btn-sm" @click="applyFace('2')">GPU 2</button>
          <button class="btn btn-sm" @click="applyFace('0')">GPU 0</button>
          <button class="btn btn-sm" @click="applyFace('1')">GPU 1</button>
          <button class="btn btn-warn btn-sm" @click="applyFace('cpu')">纯 CPU</button>
        </div>
        <div class="actions" style="padding-top:12px;border-top:1px solid var(--st-line-soft)">
          <span class="muted">腾空显卡：</span>
          <button class="btn btn-danger btn-sm" @click="release(2)">释放 GPU 2</button>
          <button class="btn btn-danger btn-sm" @click="release(1)">释放 GPU 1</button>
          <button class="btn btn-danger btn-sm" @click="release(0)">释放 GPU 0</button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.gpu-checks { display: flex; gap: 8px; flex-wrap: wrap; }
.gpu-chk { display: inline-flex; align-items: center; gap: 7px; height: 32px; padding: 0 11px; border-radius: 8px; border: 1px solid var(--st-line); background: var(--st-surface); cursor: pointer; font-size: 13px; font-weight: 500; user-select: none; }
.gpu-chk.checked { border-color: var(--st-accent); background: var(--st-accent-tint); color: var(--st-accent-text); }
.gpu-chk input { accent-color: var(--st-accent); margin: 0; }
</style>
