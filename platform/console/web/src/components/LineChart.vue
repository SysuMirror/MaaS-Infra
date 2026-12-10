<script setup>
import { computed } from "vue";

const props = defineProps({
  series: { type: Array, default: () => [] },
  lines: { type: Array, default: () => [] }, // [{ label, get(pt), color, fill?, axis?: 'left'|'right', dashed? }]
  yMax: { type: Number, default: null },
  unit: { type: String, default: "" },
  dualAxis: { type: Boolean, default: false },
});

const W = 560;
const H = 165;
const padL = 42;
const padT = 10;
const padB = 22;

const padR = computed(() => (props.dualAxis ? 36 : 14));
const cw = computed(() => W - padL - padR.value);
const ch = H - padT - padB;

const leftLines = computed(() => props.lines.filter((l) => l.axis !== "right"));
const rightLines = computed(() => props.lines.filter((l) => l.axis === "right"));

const yMaxLeft = computed(() => {
  if (props.yMax !== null) return props.yMax;
  let m = 10;
  for (const ln of leftLines.value) {
    for (const pt of props.series) m = Math.max(m, Number(ln.get(pt) || 0));
  }
  return Math.ceil((m * 1.15) / 10) * 10 || 10;
});

const yMaxRight = computed(() => {
  let m = 4;
  for (const ln of rightLines.value) {
    for (const pt of props.series) m = Math.max(m, Number(ln.get(pt) || 0));
  }
  return Math.ceil(m * 1.25) || 4;
});

const xTicks = computed(() => {
  const n = props.series.length;
  if (!n) return [];
  const idxs = [0, Math.floor(n / 2), n - 1].filter((v, i, a) => v >= 0 && a.indexOf(v) === i);
  return idxs.map((i) => ({
    x: padL + (n > 1 ? (i / (n - 1)) * cw.value : cw.value / 2),
    label: props.series[i]?.label || "",
  }));
});

const plotted = computed(() => {
  const n = props.series.length;
  if (!n) return [];
  return props.lines.map((ln) => {
    const ymax = ln.axis === "right" ? yMaxRight.value : yMaxLeft.value;
    const pts = props.series.map((pt, i) => {
      const x = padL + (n > 1 ? (i / (n - 1)) * cw.value : cw.value / 2);
      const val = Math.max(0, Number(ln.get(pt) || 0));
      const y = padT + ch * (1 - Math.min(1, val / ymax));
      return { x, y, val, t: pt.label || "" };
    });
    const str = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    return {
      ...ln,
      pts,
      str,
      area: ln.fill ? `${padL},${padT + ch} ${str} ${padL + cw.value},${padT + ch}` : "",
      last: pts[pts.length - 1],
    };
  });
});
</script>

<template>
  <div v-if="!series.length" class="muted">采集中...</div>
  <svg v-else class="chart-svg" :viewBox="`0 0 ${W} ${H}`">
    <g v-for="t in [0, 0.5, 1]" :key="t">
      <line :x1="padL" :y1="padT + ch * (1 - t)" :x2="W - padR" :y2="padT + ch * (1 - t)" stroke="var(--st-line-soft)" />
      <text :x="padL - 6" :y="padT + ch * (1 - t) + 3.5" text-anchor="end" font-size="10"
            :fill="dualAxis && leftLines[0] ? leftLines[0].color : 'var(--st-ink-muted)'" font-family="var(--st-font-mono)">
        {{ Math.round(yMaxLeft * t) }}{{ unit }}
      </text>
      <text v-if="dualAxis && rightLines[0]" :x="W - padR + 6" :y="padT + ch * (1 - t) + 3.5" text-anchor="start" font-size="10"
            :fill="rightLines[0].color" font-family="var(--st-font-mono)">
        {{ Math.round(yMaxRight * t) }}
      </text>
    </g>

    <text v-for="xt in xTicks" :key="xt.label + xt.x" :x="xt.x" :y="H - 5" text-anchor="middle"
          font-size="10" fill="var(--st-ink-muted)" font-family="var(--st-font-mono)">
      {{ xt.label }}
    </text>

    <g v-for="(ln, idx) in plotted" :key="idx">
      <polygon v-if="ln.area" :points="ln.area" :fill="ln.fill" />
      <polyline :points="ln.str" fill="none" :stroke="ln.color" stroke-width="2"
                :stroke-dasharray="ln.dashed ? '4 3' : undefined" stroke-linejoin="round" stroke-linecap="round" />
      <circle v-if="ln.last" :cx="ln.last.x" :cy="ln.last.y" r="3.2" :fill="ln.color">
        <title>{{ ln.last.t }} · {{ ln.label }}: {{ ln.last.val }}{{ ln.axis === 'right' ? '' : unit }}</title>
      </circle>
    </g>
  </svg>
</template>

<style scoped>
.chart-svg { width: 100%; height: 165px; display: block; }
</style>
