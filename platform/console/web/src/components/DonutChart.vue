<script setup>
import { computed } from "vue";
import { fmtNum } from "../stores/console";

const props = defineProps({
  items: { type: Array, default: () => [] },
  centerLabel: { type: String, default: "总计" },
  centerValue: { type: [String, Number], default: null },
  size: { type: Number, default: 128 },
  valueKey: { type: String, default: "count" },
  unit: { type: String, default: "" },
});

const COLORS = ["#1a7cf8", "#0e9f6e", "#7c3aed", "#d97706", "#0891b2", "#dc2626", "#64748b"];
const R = 44;
const C = 2 * Math.PI * R;

const slices = computed(() => {
  const arr = (props.items || []).filter((x) => Number(x[props.valueKey] || 0) > 0);
  const total = arr.reduce((s, x) => s + Number(x[props.valueKey] || 0), 0);
  if (!total) return { total: 0, segs: [] };
  let acc = 0;
  const segs = arr.map((x, i) => {
    const val = Number(x[props.valueKey] || 0);
    const frac = val / total;
    const len = frac * C;
    const offset = -acc * C;
    acc += frac;
    return {
      label: x.label,
      val,
      pct: (frac * 100).toFixed(1),
      color: x.color || COLORS[i % COLORS.length],
      dash: `${Math.max(0.5, len - 1.2)} ${C}`,
      offset,
    };
  });
  return { total, segs };
});

const chartSummary = computed(() => {
  if (!slices.value.segs.length) return `${props.centerLabel}：暂无数据`;
  const parts = slices.value.segs.slice(0, 6).map((s) => `${s.label} ${s.pct}% (${fmtNum(s.val)}${props.unit})`);
  return `${props.centerLabel} 总计 ${props.centerValue ?? fmtNum(slices.value.total)}：${parts.join("，")}`;
});
</script>

<template>
  <div class="donut-box" :data-chart-summary="chartSummary">
    <svg :width="size" :height="size" viewBox="0 0 120 120" style="flex-shrink:0" role="img" :aria-label="chartSummary">
      <circle cx="60" cy="60" :r="R" fill="none" stroke="var(--surface-2)" stroke-width="14" />
      <g transform="rotate(-90 60 60)">
        <circle
          v-for="(s, i) in slices.segs"
          :key="i"
          cx="60"
          cy="60"
          :r="R"
          fill="none"
          :stroke="s.color"
          stroke-width="14"
          :stroke-dasharray="s.dash"
          :stroke-dashoffset="s.offset"
        />
      </g>
      <text x="60" y="57" text-anchor="middle" font-size="16" font-weight="700" fill="var(--text)">
        {{ centerValue ?? fmtNum(slices.total) }}
      </text>
      <text x="60" y="73" text-anchor="middle" font-size="10" fill="var(--text-subtle)">{{ centerLabel }}</text>
    </svg>
    <div class="donut-leg">
      <div v-if="!slices.segs.length" class="muted" style="font-size:12px">暂无数据</div>
      <div v-for="(s, i) in slices.segs.slice(0, 6)" :key="i" class="donut-leg-row">
        <span class="leg-dot" :style="{ background: s.color }"></span>
        <span class="donut-name mono">{{ s.label }}</span>
        <span class="mono muted">{{ fmtNum(s.val) }}{{ unit }}</span>
        <strong class="mono">{{ s.pct }}%</strong>
      </div>
    </div>
  </div>
</template>
