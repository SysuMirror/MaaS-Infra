<script setup>
import { formatFlatKv } from "../utils/formatters";
import { computed, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { confirmAction, showToast, store, watchJob } from "../stores/console";
import GpuCard from "../components/GpuCard.vue";
import LineChart from "../components/LineChart.vue";
import GlassSegmented from "../components/ui/GlassSegmented.vue";

const faceDeviceOptions = [
  { value: "cpu", label: "CPU" },
  { value: "0", label: "GPU 0" },
  { value: "1", label: "GPU 1" },
  { value: "2", label: "GPU 2" },
];

const gpus = computed(() => store.overview?.gpus || []);
const sparkCard = computed(() => (store.overview?.cluster?.spark?.cards || [])[0] || null);
const series = computed(() => store.timeseries?.series || []);

const allProcs = computed(() => {
  const rows = [];
  for (const g of gpus.value) {
    for (const p of g.processes || []) {
      rows.push({ gpu: g.index, ...p });
    }
  }
  return rows.sort((a, b) => (b.mem_mib || 0) - (a.mem_mib || 0));
});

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
const cpuRamLines = [
  { label: "CPU", get: (p) => p.cpu_pct ?? 0, color: "#1a7cf8", fill: "rgba(26,124,248,.10)" },
  { label: "内存", get: (p) => p.ram_pct ?? 0, color: "#0e9f6e" },
];
const netLines = [
  { label: "RX 入向", get: (p) => p.net_rx_kbps ?? 0, color: "#0891b2", fill: "rgba(8,145,178,.10)" },
  { label: "TX 出向", get: (p) => p.net_tx_kbps ?? 0, color: "#7c3aed" },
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
    dryRunMsg.value = "预检通过 · " + (formatFlatKv(r.data.result) || "配置无冲突，可执行切换");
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
  <div data-view="gpu">
    <h1 class="sr-only">显卡与算力监控</h1>
    <!-- 3x 4090D Cards -->
    <section class="grid g-3" aria-label="本机显卡" data-testid="gpu-cards">
      <GpuCard v-for="g in gpus" :key="g.index" :gpu="g" />
    </section>

    <!-- Spark GB10 Card -->
    <section v-if="sparkCard" class="card sec-gap" aria-label="远端算力节点" data-testid="gpu-spark">
      <div class="card-h" style="margin-bottom:4px">
        <h2>远端 · {{ sparkCard.name }}</h2>
        <span class="pill info">
          {{ sparkCard.temp ?? sparkCard.temp_c ?? "-" }}°C · 算力 {{ sparkCard.util ?? sparkCard.util_pct ?? 0 }}% · {{ sparkCard.power != null ? Math.round(sparkCard.power) + "W" : "-" }} · 进程 {{ (sparkCard.procs || []).length }}
        </span>
      </div>
      <div class="bar-label">
        <span>显存 / 统一内存</span>
        <span class="mono">{{ (sparkCard.used_mib / 1024).toFixed(1) }} / {{ (sparkCard.total_mib / 1024).toFixed(0) }} GiB</span>
      </div>
      <div class="bar">
        <i :style="{ width: Math.min(100, (sparkCard.used_mib * 100) / Math.max(1, sparkCard.total_mib)).toFixed(1) + '%', background: '#7c3aed' }"></i>
      </div>
    </section>

    <!-- 4 GPU Charts (Interactive Hover) -->
    <section class="grid g-2 sec-gap" aria-label="显卡时序曲线" data-testid="gpu-charts">
      <div class="card">
        <div class="card-h"><h2>GPU 算力利用率</h2></div>
        <LineChart :series="series" :lines="utilLines" :y-max="100" unit="%" />
      </div>
      <div class="card">
        <div class="card-h"><h2>显存占用</h2></div>
        <LineChart :series="series" :lines="vramLines" :y-max="24" unit="G" />
      </div>
      <div class="card">
        <div class="card-h"><h2>GPU 温度</h2></div>
        <LineChart :series="series" :lines="tempLines" :y-max="95" unit="°C" />
      </div>
      <div class="card">
        <div class="card-h"><h2>GPU 功耗</h2></div>
        <LineChart :series="series" :lines="powerLines" :y-max="450" unit="W" />
      </div>
    </section>

    <!-- Host CPU/RAM & Network I/O -->
    <section class="grid g-2 sec-gap" aria-label="宿主机指标" data-testid="host-charts">
      <div class="card">
        <div class="card-h"><h2>主机 CPU 与内存</h2></div>
        <LineChart :series="series" :lines="cpuRamLines" :y-max="100" unit="%" :height="155" />
      </div>
      <div class="card">
        <div class="card-h"><h2>主机网络吞吐</h2></div>
        <LineChart :series="series" :lines="netLines" unit=" KB/s" :height="155" />
      </div>
    </section>

    <!-- Live GPU Compute Processes (Admin sees full PID/cmd table; guests see clean per-GPU summary) -->
    <div v-if="store.isAdmin" class="card sec-gap">
      <div class="card-h">
        <h2>显卡实时进程</h2>
        <span class="pill">{{ allProcs.length }} 个计算进程</span>
      </div>
      <div style="overflow:auto">
        <table>
          <thead>
            <tr><th>显卡</th><th>PID</th><th>归属</th><th>进程 / 命令</th><th>显存占用</th></tr>
          </thead>
          <tbody>
            <tr v-if="!allProcs.length"><td colspan="5" class="muted">当前无 GPU 计算进程</td></tr>
            <tr v-for="(p, i) in allProcs" :key="`${p.gpu}-${p.pid}-${i}`">
              <td><span class="pill info">GPU {{ p.gpu }}</span></td>
              <td class="mono">{{ p.pid }}</td>
              <td>
                <span class="pill" :class="p.scope === 'local' ? 'ok' : 'warn'">
                  {{ p.scope === "local" ? "本 Pod" : "邻 Pod / 宿主机" }}
                </span>
              </td>
              <td class="mono">{{ p.name }}</td>
              <td class="mono"><strong>{{ (p.mem_mib / 1024).toFixed(2) }} GiB</strong> <span class="muted">({{ p.mem_mib }} MiB)</span></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- GPU Scheduler (Admin Only) -->
    <div v-if="store.isAdmin" class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>LLM 显卡分配</h2>
          <span class="pill info">当前 [{{ (store.overview?.services?.llm?.gpus || []).join(", ") }}]</span>
        </div>
        <div class="gpu-pick" style="margin-bottom:12px">
          <button
            v-for="idx in [0, 1, 2]"
            :key="idx"
            type="button"
            class="gpu-opt"
            :aria-pressed="selectedGpus.includes(idx)"
            :class="{ on: selectedGpus.includes(idx) }"
            @click="toggleGpu(idx)"
          >
            GPU {{ idx }}
          </button>
        </div>
        <div class="btn-row">
          <button class="btn primary" @click="applyLlm(false)">应用切卡</button>
          <button class="btn" @click="applyLlm(true)">预检</button>
        </div>
        <div v-if="dryRunMsg" class="mono muted" style="font-size:12px;margin-top:8px">{{ dryRunMsg }}</div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>人脸设备 & 一键释放</h2>
          <span class="pill">人脸 {{ (store.overview?.services?.face?.target || "cpu").toUpperCase() }}</span>
        </div>
        <div style="margin-bottom:14px">
          <GlassSegmented
            size="md"
            :model-value="store.overview?.services?.face?.target || 'cpu'"
            :options="faceDeviceOptions"
            @change="applyFace"
          />
        </div>
        <div class="btn-row">
          <button class="btn danger sm" @click="release(0)">释放 GPU 0</button>
          <button class="btn danger sm" @click="release(1)">释放 GPU 1</button>
          <button class="btn danger sm" @click="release(2)">释放 GPU 2</button>
        </div>
      </div>
    </div>
  </div>
</template>
