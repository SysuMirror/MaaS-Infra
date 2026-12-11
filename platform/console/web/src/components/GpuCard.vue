<script setup>
import { computed } from "vue";

const props = defineProps({
  gpu: { type: Object, required: true },
});

const tempClass = computed(() => {
  const t = props.gpu.temp_c || 0;
  return t >= 80 ? "err" : t >= 70 ? "warn" : "ok";
});

const owners = computed(() => props.gpu.pod_owners || props.gpu.owners || []);

const memPct = computed(() =>
  ((props.gpu.mem_used_mib || 0) * 100) / Math.max(1, props.gpu.mem_total_mib || 1)
);

const memColor = computed(() =>
  memPct.value > 92 ? "var(--err)" : memPct.value > 80 ? "var(--warn)" : "var(--accent)"
);

const segments = computed(() => {
  const raw = props.gpu.vram_segments || [];
  const totalGib = Math.max(1, (props.gpu.mem_total_mib || 24564) / 1024);
  return raw.map((seg) => {
    const gib = seg.gib != null ? Number(seg.gib) : Number(seg.mib || 0) / 1024;
    const pct = seg.pct != null ? Number(seg.pct) : (gib * 100) / totalGib;
    return {
      label: seg.label,
      gib: Number.isFinite(gib) ? gib : 0,
      pct: Math.max(0.5, Math.min(100, Number.isFinite(pct) ? pct : 0)),
      color: seg.color || "var(--accent)",
    };
  });
});

const procs = computed(() => props.gpu.processes || []);
</script>

<template>
  <div class="card">
    <div class="card-h">
      <h2>GPU {{ gpu.index }} · {{ (gpu.name || "").replace("NVIDIA GeForce ", "") }}</h2>
      <div class="btn-row">
        <span class="pill" :class="owners.length ? 'info' : ''">{{ owners.join(" + ") || "空闲" }}</span>
        <span class="pill" :class="tempClass">{{ gpu.temp_c ?? "-" }}°C</span>
      </div>
    </div>

    <div class="gpu-kpis">
      <div class="gm">
        <span>算力</span>
        <strong class="mono">{{ gpu.util_pct ?? 0 }}%</strong>
      </div>
      <div class="gm">
        <span>功耗</span>
        <strong class="mono">{{ gpu.power_w != null ? Math.round(gpu.power_w) : "-" }}W</strong>
      </div>
      <div class="gm">
        <span>风扇 / P</span>
        <strong class="mono">{{ gpu.fan_pct ?? "-" }}% · {{ gpu.pstate || "-" }}</strong>
      </div>
    </div>

    <div class="bar-label">
      <span>显存</span>
      <span class="mono">
        {{ ((gpu.mem_used_mib || 0) / 1024).toFixed(1) }} / {{ ((gpu.mem_total_mib || 0) / 1024).toFixed(1) }} GiB ({{ gpu.mem_pct }}%)
      </span>
    </div>

    <div v-if="segments.length" class="seg-bar">
      <div
        v-for="(seg, idx) in segments"
        :key="idx"
        :style="{ width: seg.pct.toFixed(2) + '%', background: seg.color }"
        :title="`${seg.label}: ${seg.gib.toFixed(2)} GiB`"
      ></div>
    </div>
    <div v-else class="bar">
      <i :style="{ width: Math.min(100, memPct).toFixed(1) + '%', background: memColor }"></i>
    </div>

    <div v-if="segments.length" class="seg-leg">
      <span v-for="(seg, idx) in segments" :key="idx">
        <i :style="{ background: seg.color }"></i>{{ seg.label }} {{ seg.gib.toFixed(1) }}G
      </span>
    </div>

    <div class="gpu-hw-foot mono">
      <span>SM {{ gpu.clock_sm_mhz ?? "-" }}MHz</span>
      <span>MEM {{ gpu.clock_mem_mhz ?? "-" }}MHz</span>
      <span v-if="gpu.pcie_gen">PCIe Gen{{ gpu.pcie_gen }}×{{ gpu.pcie_width }}</span>
      <span>进程 {{ procs.length }}</span>
    </div>
  </div>
</template>
