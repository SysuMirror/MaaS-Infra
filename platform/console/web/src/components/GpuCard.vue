<script setup>
import { computed } from "vue";

const props = defineProps({
  gpu: { type: Object, required: true },
});

const pct = computed(() => props.gpu.mem_pct ?? Math.round((props.gpu.mem_used_mib * 100) / Math.max(1, props.gpu.mem_total_mib)));
const tone = computed(() => (pct.value > 94 ? "bad" : pct.value > 80 ? "warn" : "ok"));
const totGib = computed(() => Math.max(1, props.gpu.mem_total_mib / 1024));
const shortName = computed(() => String(props.gpu.name || "").replace("NVIDIA GeForce ", ""));
</script>

<template>
  <div class="card">
    <div class="card-h" style="margin-bottom:4px">
      <h2>GPU {{ gpu.index }} · {{ shortName }}</h2>
      <span class="badge mono" :class="tone">
        {{ (gpu.mem_used_mib / 1024).toFixed(1) }}/{{ (gpu.mem_total_mib / 1024).toFixed(0) }}G ({{ pct }}%)
      </span>
    </div>

    <template v-if="gpu.vram_segments?.length">
      <div class="stack-bar">
        <div v-for="s in gpu.vram_segments" :key="s.label" class="stack-seg"
             :style="{ width: Math.min(100, (s.gib / totGib) * 100).toFixed(1) + '%', background: s.color }"
             :title="`${s.label}: ${s.gib} GiB`"></div>
      </div>
      <div class="legend">
        <span v-for="s in gpu.vram_segments" :key="s.label">
          <i :style="{ background: s.color }"></i>{{ s.label }} {{ s.gib }}G
        </span>
      </div>
    </template>
    <div v-else class="bar">
      <div class="bar-fill" :class="tone" :style="{ width: pct + '%' }"></div>
    </div>

    <div class="kv" style="margin-top:8px">
      <span class="kv-k">算力 / 显存带宽</span>
      <span class="kv-v mono">{{ gpu.util_pct ?? 0 }}% · {{ gpu.mem_util_pct ?? 0 }}%</span>
    </div>
    <div class="kv">
      <span class="kv-k">温度 / 风扇 / 功耗</span>
      <span class="kv-v mono">{{ gpu.temp_c ?? "-" }}°C · {{ gpu.fan_pct ?? "-" }}% · {{ gpu.power_w ?? "-" }}/{{ gpu.power_limit_w ?? 425 }}W</span>
    </div>
    <div class="kv">
      <span class="kv-k">主频 SM / Mem</span>
      <span class="kv-v mono">{{ gpu.clock_sm_mhz ?? "-" }} / {{ gpu.clock_mem_mhz ?? "-" }} MHz ({{ gpu.pstate || "-" }})</span>
    </div>

    <div class="owners">
      <span v-for="o in gpu.pod_owners || []" :key="o" class="badge" :class="o.includes('other') || o.includes('shared') ? 'warn' : 'ok'">{{ o }}</span>
      <span v-if="!(gpu.pod_owners || []).length" class="badge">空闲</span>
    </div>

    <details v-if="gpu.processes?.length" style="margin-top:8px">
      <summary class="muted" style="cursor:pointer">显存进程 ({{ gpu.processes.length }})</summary>
      <div style="margin-top:4px">
        <div v-for="p in gpu.processes" :key="p.pid" class="kv">
          <span class="kv-k mono">PID {{ p.pid }}</span>
          <span class="kv-v mono">{{ p.mem_mib }} MiB</span>
        </div>
      </div>
    </details>
  </div>
</template>

<style scoped>
.stack-bar { display: flex; height: 10px; border-radius: 999px; overflow: hidden; background: var(--st-surface-2); margin: 8px 0 6px; }
.stack-seg { height: 100%; }
.legend { display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; color: var(--st-ink-muted); }
.legend i { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
.owners { margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap; }
</style>
