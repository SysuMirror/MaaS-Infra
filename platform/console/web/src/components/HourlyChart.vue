<script setup>
import { computed, ref } from "vue";
import { fmtMs, fmtNum } from "../stores/console";

const props = defineProps({
  hourly: { type: Array, default: () => [] },
  height: { type: Number, default: 170 },
});

const W = 560;
const pL = 38;
const pR = 10;
const pT = 14;
const pB = 24;
const hoverIdx = ref(-1);

const chart = computed(() => {
  const rows = props.hourly || [];
  if (!rows.length) return null;
  const cW = W - pL - pR;
  const cH = props.height - pT - pB;
  const maxR = Math.max(1, ...rows.map((h) => h.requests || 0));
  const bw = cW / rows.length;
  const step = rows.length > 16 ? 4 : rows.length > 8 ? 2 : 1;
  const bars = rows.map((h, i) => {
    const bh = ((h.requests || 0) / maxR) * cH;
    const eh = ((h.errors || 0) / maxR) * cH;
    const x = pL + i * bw + Math.max(1, bw * 0.14);
    const w = Math.max(3, bw * 0.72);
    const label = h.label || (h.hour && h.hour.length > 5 ? h.hour.slice(11, 16) : h.hour || "");
    return {
      x,
      w,
      y: pT + cH - bh,
      h: Math.max(1, bh),
      ey: pT + cH - eh,
      eh,
      label,
      showLabel: i % step === 0 || i === rows.length - 1,
      raw: h,
      cxPct: ((x + w / 2) / W) * 100,
    };
  });
  return { cH, maxR, bars };
});

const hovered = computed(() => {
  if (!chart.value || hoverIdx.value < 0) return null;
  return chart.value.bars[hoverIdx.value] || null;
});

const chartSummary = computed(() => {
  const c = chart.value;
  if (!c) return "时段趋势：暂无数据";
  const totalReqs = c.bars.reduce((s, b) => s + Number(b.raw.requests || 0), 0);
  const totalErrs = c.bars.reduce((s, b) => s + Number(b.raw.errors || 0), 0);
  return `共 ${c.bars.length} 个时段，累计请求 ${fmtNum(totalReqs)}，错误 ${fmtNum(totalErrs)}，单时段峰值 ${fmtNum(c.maxR)}`;
});
</script>

<template>
  <div class="chart-wrap" :data-chart-summary="chartSummary">
    <div v-if="!chart" class="chart-empty" role="status">暂无数据</div>
    <div v-else class="svg-host" @mouseleave="hoverIdx = -1">
      <svg :viewBox="`0 0 ${W} ${height}`" width="100%" :height="height" style="display:block;overflow:visible" role="img" :aria-label="chartSummary">
        <line :x1="pL" :x2="W - pR" :y1="pT" :y2="pT" stroke="var(--border)" stroke-dasharray="2,3" />
        <line :x1="pL" :x2="W - pR" :y1="pT + chart.cH / 2" :y2="pT + chart.cH / 2" stroke="var(--border)" stroke-dasharray="2,3" />
        <line :x1="pL" :x2="W - pR" :y1="pT + chart.cH" :y2="pT + chart.cH" stroke="var(--border)" />
        <text :x="pL - 5" :y="pT + 4" text-anchor="end" font-size="10" fill="var(--text-subtle)">{{ chart.maxR }}</text>
        <text :x="pL - 5" :y="pT + chart.cH / 2 + 4" text-anchor="end" font-size="10" fill="var(--text-subtle)">{{ Math.round(chart.maxR / 2) }}</text>
        <text :x="pL - 5" :y="pT + chart.cH + 3" text-anchor="end" font-size="10" fill="var(--text-subtle)">0</text>

        <g v-for="(b, i) in chart.bars" :key="i" @mouseenter="hoverIdx = i" @click="hoverIdx = hoverIdx === i ? -1 : i" style="cursor:pointer">
          <rect :x="b.x - 2" :y="pT" :width="b.w + 4" :height="chart.cH" :fill="hoverIdx === i ? 'var(--accent-bg)' : 'transparent'" rx="2" />
          <rect :x="b.x" :y="b.y" :width="b.w" :height="b.h" rx="2" :fill="hoverIdx === i ? 'var(--accent)' : 'rgba(26,124,248,.76)'" />
          <rect v-if="b.eh > 0" :x="b.x" :y="b.ey" :width="b.w" :height="Math.max(2, b.eh)" rx="1" fill="var(--err)" />
          <text v-if="b.showLabel" :x="b.x + b.w / 2" :y="height - 5" text-anchor="middle" font-size="10" fill="var(--text-subtle)">{{ b.label }}</text>
        </g>
      </svg>

      <div
        v-if="hovered"
        class="chart-tip"
        :style="{ left: hovered.cxPct > 65 ? 'auto' : Math.min(80, hovered.cxPct + 2) + '%', right: hovered.cxPct > 65 ? (100 - hovered.cxPct + 2) + '%' : 'auto' }"
      >
        <div class="tip-time">{{ hovered.label }}</div>
        <div class="tip-row"><span class="leg-dot" style="background:var(--accent)"></span><span>请求数</span><b class="mono">{{ hovered.raw.requests || 0 }}</b></div>
        <div class="tip-row"><span class="leg-dot" style="background:#0891b2"></span><span>Tokens</span><b class="mono">{{ fmtNum(hovered.raw.tokens || 0) }}</b></div>
        <div v-if="hovered.raw.avg_ttft_ms != null" class="tip-row"><span class="leg-dot" style="background:#7c3aed"></span><span>均值 TTFT</span><b class="mono">{{ fmtMs(hovered.raw.avg_ttft_ms) }}</b></div>
        <div v-if="hovered.raw.avg_decode_tps != null" class="tip-row"><span class="leg-dot" style="background:#0e9f6e"></span><span>均值解码</span><b class="mono">{{ hovered.raw.avg_decode_tps }} t/s</b></div>
        <div v-if="hovered.raw.errors" class="tip-row"><span class="leg-dot" style="background:var(--err)"></span><span>错误</span><b class="mono" style="color:var(--err)">{{ hovered.raw.errors }}</b></div>
      </div>
    </div>
  </div>
</template>
