<script setup>
import { computed, ref } from "vue";

const props = defineProps({
  series: { type: Array, default: () => [] },
  lines: { type: Array, required: true },
  height: { type: Number, default: 176 },
  yMax: { type: Number, default: null },
  unit: { type: String, default: "" },
  dualAxis: { type: Boolean, default: false },
});

const W = 560;
const pL = 44;
const pT = 14;
const pB = 24;
const pR = computed(() => (props.dualAxis ? 44 : 12));
const cW = computed(() => W - pL - pR.value);
const cH = computed(() => props.height - pT - pB);

const hoverIdx = ref(-1);

const computedChart = computed(() => {
  const s = props.series || [];
  if (!s.length) return null;
  const n = s.length;
  const xAt = (i) => pL + (n === 1 ? cW.value / 2 : (i / (n - 1)) * cW.value);

  const lLines = props.lines.filter((l) => l.axis !== "right");
  const rLines = props.lines.filter((l) => l.axis === "right");

  let mL = props.yMax || 0;
  if (!props.yMax) {
    for (const l of lLines) {
      for (const p of s) {
        const v = l.get(p);
        if (v != null && v > mL) mL = v;
      }
    }
    mL = mL <= 0 ? 10 : Math.ceil(mL * 1.18);
  }
  let mR = 0;
  if (props.dualAxis && rLines.length) {
    for (const l of rLines) {
      for (const p of s) {
        const v = l.get(p);
        if (v != null && v > mR) mR = v;
      }
    }
    mR = mR <= 0 ? 10 : Math.ceil(mR * 1.18);
  }

  const yL = (v) => pT + cH.value - (Math.max(0, Math.min(mL, v || 0)) / mL) * cH.value;
  const yR = (v) => pT + cH.value - (Math.max(0, Math.min(mR || 1, v || 0)) / (mR || 1)) * cH.value;

  const grid = [0, 0.25, 0.5, 0.75, 1].map((fr) => ({
    y: pT + cH.value * (1 - fr),
    valL: Math.round(mL * fr),
    valR: props.dualAxis && rLines.length ? Math.round(mR * fr) : null,
  }));

  const paths = props.lines.map((l) => {
    const yFn = l.axis === "right" ? yR : yL;
    const pts = s.map((p, i) => [xAt(i), yFn(l.get(p))]);
    const stroke = pts.map((pt, i) => `${i ? "L" : "M"}${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join(" ");
    const area = l.fill
      ? `${stroke} L${pts[pts.length - 1][0].toFixed(1)},${pT + cH.value} L${pts[0][0].toFixed(1)},${pT + cH.value} Z`
      : "";
    const lastVal = l.get(s[n - 1]);
    return { ...l, pts, stroke, area, lastVal };
  });

  const xLabels = [0, Math.floor((n - 1) / 2), n - 1]
    .filter((v, i, a) => a.indexOf(v) === i)
    .map((idx) => ({ x: xAt(idx), text: s[idx].label || "" }));

  return { n, mL, mR, grid, paths, xLabels, xAt };
});

const hoverInfo = computed(() => {
  const c = computedChart.value;
  if (!c || hoverIdx.value < 0 || hoverIdx.value >= c.n) return null;
  const i = hoverIdx.value;
  const pt = props.series[i];
  const x = c.xAt(i);
  const items = c.paths.map((p) => ({
    label: p.label,
    color: p.color,
    unit: p.unit ?? props.unit,
    val: p.get(pt),
    y: p.pts[i]?.[1] ?? pT,
  }));
  return { x, xPct: (x / W) * 100, label: pt.label || `#${i}`, items };
});

function updateFromClientX(clientX, el) {
  const c = computedChart.value;
  if (!c) return;
  const rect = el.getBoundingClientRect();
  const relX = ((clientX - rect.left) / rect.width) * W;
  const frac = Math.max(0, Math.min(1, (relX - pL) / Math.max(1, cW.value)));
  hoverIdx.value = Math.round(frac * (c.n - 1));
}

function onMove(e) {
  updateFromClientX(e.clientX, e.currentTarget);
}

function onTouch(e) {
  const t = e.touches?.[0];
  if (t) updateFromClientX(t.clientX, e.currentTarget);
}

const chartSummary = computed(() => {
  const c = computedChart.value;
  if (!c) return "时序图表：采集中";
  const latest = c.paths.map((p) => `${p.label} ${p.lastVal ?? "-"}${p.unit ?? props.unit}`).join("，");
  return `时序趋势（${c.n} 个采样点），最新值：${latest}`;
});
</script>

<template>
  <div class="chart-wrap" :data-chart-summary="chartSummary">
    <div v-if="!computedChart" class="chart-empty" role="status">采集中…</div>
    <template v-else>
      <div
        class="svg-host"
        @mousemove="onMove"
        @mouseleave="hoverIdx = -1"
        @touchstart.passive="onTouch"
        @touchmove.passive="onTouch"
        @touchend="hoverIdx = -1"
      >
        <svg :viewBox="`0 0 ${W} ${height}`" width="100%" :height="height" style="display:block;overflow:visible" role="img" :aria-label="chartSummary">
          <g v-for="(g, i) in computedChart.grid" :key="i">
            <line :x1="pL" :x2="W - pR" :y1="g.y" :y2="g.y" stroke="var(--border)" stroke-dasharray="2,3" />
            <text :x="pL - 6" :y="g.y + 3" text-anchor="end" font-size="10" fill="var(--text-subtle)">{{ g.valL }}</text>
            <text v-if="g.valR !== null" :x="W - pR + 6" :y="g.y + 3" text-anchor="start" font-size="10" fill="var(--text-subtle)">{{ g.valR }}</text>
          </g>
          <g v-for="(p, i) in computedChart.paths" :key="i">
            <path v-if="p.area" :d="p.area" :fill="p.fill" />
            <path :d="p.stroke" fill="none" :stroke="p.color" stroke-width="1.8" stroke-linejoin="round" :stroke-dasharray="p.dash || null" />
          </g>
          <g v-if="hoverInfo">
            <line :x1="hoverInfo.x" :x2="hoverInfo.x" :y1="pT" :y2="pT + cH" stroke="var(--text-muted)" stroke-width="1" stroke-dasharray="3,2" />
            <circle
              v-for="(it, idx) in hoverInfo.items"
              :key="idx"
              :cx="hoverInfo.x"
              :cy="it.y"
              r="3.8"
              :fill="it.color"
              stroke="var(--surface)"
              stroke-width="1.5"
            />
          </g>
          <text v-for="(xl, i) in computedChart.xLabels" :key="i" :x="xl.x" :y="height - 5" text-anchor="middle" font-size="10" fill="var(--text-subtle)">{{ xl.text }}</text>
        </svg>

        <div
          v-if="hoverInfo"
          class="chart-tip"
          :style="{ left: hoverInfo.xPct > 65 ? 'auto' : Math.min(82, hoverInfo.xPct + 2) + '%', right: hoverInfo.xPct > 65 ? (100 - hoverInfo.xPct + 2) + '%' : 'auto' }"
        >
          <div class="tip-time">{{ hoverInfo.label }}</div>
          <div v-for="(it, idx) in hoverInfo.items" :key="idx" class="tip-row">
            <span class="leg-dot" :style="{ background: it.color }"></span>
            <span>{{ it.label }}</span>
            <b class="mono">{{ it.val ?? "-" }}{{ it.unit }}</b>
          </div>
        </div>
      </div>

      <div class="chart-legend">
        <span v-for="(p, i) in computedChart.paths" :key="i" class="leg-item">
          <span class="leg-dot" :style="{ background: p.color }"></span>
          {{ p.label }}
          <strong class="mono" style="color:var(--text)">{{ p.lastVal ?? "-" }}{{ p.unit ?? unit }}</strong>
        </span>
      </div>
    </template>
  </div>
</template>
