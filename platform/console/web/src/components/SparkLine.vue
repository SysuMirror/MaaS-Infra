<script setup>
import { computed } from "vue";

const props = defineProps({
  values: { type: Array, default: () => [] },
  color: { type: String, default: "#1a7cf8" },
  fill: { type: String, default: "rgba(26,124,248,.12)" },
});

const W = 160;
const H = 26;

const geom = computed(() => {
  const vals = props.values.length >= 2 ? props.values : [0, 0];
  const max = Math.max(1, ...vals);
  const min = Math.min(0, ...vals);
  const span = Math.max(1e-6, max - min);
  const pts = vals.map((v, i) => {
    const x = (i / (vals.length - 1)) * W;
    const y = H - 3 - ((v - min) / span) * (H - 6);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  return {
    line: pts.join(" "),
    area: `0,${H} ${pts.join(" ")} ${W},${H}`,
  };
});
</script>

<template>
  <svg class="spark-svg" :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none">
    <polygon :points="geom.area" :fill="fill" />
    <polyline :points="geom.line" fill="none" :stroke="color" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" />
  </svg>
</template>

<style scoped>
.spark-svg { width: 100%; height: 26px; margin-top: 6px; display: block; }
</style>
