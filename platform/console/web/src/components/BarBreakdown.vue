<script setup>
import { computed } from "vue";
import { fmtNum } from "../stores/console";

const props = defineProps({
  items: { type: Array, default: () => [] },
  color: { type: String, default: "var(--accent)" },
  palette: { type: Array, default: null },
  valueKey: { type: String, default: "count" },
  unit: { type: String, default: "" },
});

const defaultPalette = ["#1a7cf8", "#0e9f6e", "#7c3aed", "#d97706", "#0891b2", "#dc2626"];

const rows = computed(() => {
  const arr = props.items || [];
  const total = arr.reduce((s, x) => s + Number(x[props.valueKey] || 0), 0) || 1;
  const maxVal = Math.max(1, ...arr.map((x) => Number(x[props.valueKey] || 0)));
  return arr.map((x, i) => {
    const val = Number(x[props.valueKey] || 0);
    const barColor = props.palette ? props.palette[i % props.palette.length] : (x.color || props.color);
    return {
      ...x,
      val,
      pct: Math.round((val * 1000) / total) / 10,
      widthPct: Math.max(val > 0 ? 2 : 0, Math.round((val * 100) / maxVal)),
      barColor,
    };
  });
});
</script>

<template>
  <div class="bar-bd" role="list">
    <div v-if="!rows.length" class="muted" style="font-size:12px;padding:12px 0;text-align:center">暂无数据</div>
    <div v-for="(r, i) in rows" :key="i" class="bd-row" role="listitem" :data-label="r.label" :data-value="r.val" :data-pct="r.pct">
      <div class="bd-top">
        <span class="bd-label mono">{{ r.label }}</span>
        <span class="bd-meta mono">
          <strong>{{ fmtNum(r.val) }}{{ unit }}</strong>
          <span class="muted">({{ r.pct }}%)</span>
        </span>
      </div>
      <div class="bd-track">
        <div class="bd-fill" :style="{ width: r.widthPct + '%', background: r.barColor }"></div>
      </div>
    </div>
  </div>
</template>
