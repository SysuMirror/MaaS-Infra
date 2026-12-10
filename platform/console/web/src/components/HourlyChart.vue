<script setup>
import { computed } from "vue";
import { fmtNum } from "../stores/console";

const props = defineProps({
  hourly: { type: Array, default: () => [] },
});

const W = 560;
const H = 175;
const padL = 34;
const padR = 36;
const padT = 12;
const padB = 22;
const cw = W - padL - padR;
const ch = H - padT - padB;

const maxReq = computed(() => Math.max(10, ...props.hourly.map((h) => h.requests || 0)));
const maxTok = computed(() => Math.max(50, ...props.hourly.map((h) => h.avg_tok_s || 0)));

const bars = computed(() => {
  const n = props.hourly.length;
  if (!n) return [];
  const bw = cw / n;
  return props.hourly.map((h, i) => {
    const bh = ((h.requests || 0) / maxReq.value) * ch;
    return {
      ...h,
      i,
      x: padL + i * bw + 2,
      cx: padL + i * bw + bw / 2,
      w: Math.max(3, bw - 4),
      y: padT + ch - bh,
      h: bh,
      showLabel: i % 4 === 0 || i === n - 1,
      tip: `${h.hour} · ${h.requests} 请求 · ${fmtNum(h.tokens)} tok · Decode ${h.avg_tok_s} t/s · TTFT ${h.avg_ttft_ms}ms · 错误 ${h.errors}`,
    };
  });
});

const tokLine = computed(() =>
  bars.value
    .filter((b) => b.avg_tok_s > 0)
    .map((b) => `${b.cx.toFixed(1)},${(padT + ch * (1 - b.avg_tok_s / maxTok.value)).toFixed(1)}`)
    .join(" ")
);
</script>

<template>
  <div v-if="!hourly.length" class="muted">暂无数据</div>
  <svg v-else class="chart-svg" :viewBox="`0 0 ${W} ${H}`">
    <g v-for="t in [0, 0.5, 1]" :key="t">
      <line :x1="padL" :y1="padT + ch * (1 - t)" :x2="W - padR" :y2="padT + ch * (1 - t)" stroke="var(--st-line-soft)" />
      <text :x="padL - 5" :y="padT + ch * (1 - t) + 3.5" text-anchor="end" font-size="10" fill="var(--st-ink-muted)" font-family="var(--st-font-mono)">
        {{ Math.round(maxReq * t) }}
      </text>
      <text :x="W - padR + 5" :y="padT + ch * (1 - t) + 3.5" text-anchor="start" font-size="10" fill="#0e9f6e" font-family="var(--st-font-mono)">
        {{ Math.round(maxTok * t) }}
      </text>
    </g>

    <g v-for="b in bars" :key="b.i">
      <rect :x="b.x" :y="b.y" :width="b.w" :height="b.h" rx="2" fill="rgba(26,124,248,.38)">
        <title>{{ b.tip }}</title>
      </rect>
      <text v-if="b.showLabel" :x="b.cx" :y="H - 5" text-anchor="middle" font-size="10" fill="var(--st-ink-muted)" font-family="var(--st-font-mono)">
        {{ b.hour }}
      </text>
    </g>

    <polyline v-if="tokLine" :points="tokLine" fill="none" stroke="#0e9f6e" stroke-width="2" stroke-linejoin="round" />
  </svg>
</template>

<style scoped>
.chart-svg { width: 100%; height: 175px; display: block; }
</style>
