<script setup>
import { computed } from "vue";
import { navigate } from "../stores/console";

const props = defineProps({
  overview: { type: Object, required: true },
});

const cOk = "#0e9f6e";
const cWarn = "#e39b0b";
const cBad = "#e0283f";
const cBlue = "#1a7cf8";

const m = computed(() => {
  const d = props.overview;
  const gpus = d.gpus || [];
  const g0 = gpus[0] || {};
  const g1 = gpus[1] || {};
  const g2 = gpus[2] || {};
  const svcs = d.cluster?.services || [];
  const nb = svcs.filter((s) => s.group === "邻居 pod");
  const sp = svcs.filter((s) => s.group === "Spark");
  const nbUp = nb.filter((s) => s.up).length;
  const spUp = sp.filter((s) => s.up).length;
  const llmOk = !!d.services?.llm?.healthy;
  const faceOk = !!d.services?.face?.healthy;
  const busy = (d.llm_live?.concurrency?.slots || []).some((s) => s && s.busy) || (g0.util_pct || 0) > 5;
  const spCard = d.cluster?.spark?.cards?.[0];

  return {
    busy,
    llmOk,
    faceOk,
    nbColor: nbUp === nb.length ? cOk : cWarn,
    spColor: spUp === sp.length ? cOk : cWarn,
    nodes: [
      { x: 12, y: 87, w: 154, h: 68, title: "Nginx HTTPS", l1: "ai.ssemarket.cn", l2: "公网入口", color: cBlue, tab: "overview" },
      {
        x: 222, y: 83, w: 200, h: 76, title: "Gateway :8080",
        l1: `连接 ${d.gateway?.connections?.active ?? 0}/256 · ${d.live_point?.gw_rps ?? 0} RPS`,
        l2: `缓存 ${d.gateway?.static_cache?.hits ?? 0} · MinIO ${d.gateway?.infer_store?.minio_ok ? "OK" : "ERR"}`,
        color: d.governance?.maintenance?.enabled ? cWarn : cOk, tab: "governance",
      },
      {
        x: 488, y: 16, w: 210, h: 68, title: "Strata LLM :8093",
        l1: `Qwen4-35B · ${d.services?.llm?.release || "-"}`,
        l2: "8槽 · KV 2.88M · Vision CPU",
        color: llmOk ? cOk : cBad, tab: "infer",
      },
      {
        x: 488, y: 96, w: 210, h: 68, title: "Face :8095",
        l1: "SCRFD + ArcFace + Liveness",
        l2: `GPU ${d.services?.face?.gpu ?? "2"}`,
        color: faceOk ? cOk : cBad, tab: "gpu",
      },
      {
        x: 488, y: 174, w: 210, h: 62, title: "邻居 Pod",
        l1: `在线 ${nbUp}/${nb.length}`,
        l2: "rerank / embed / tts",
        color: nbUp === nb.length ? cOk : cWarn, tab: "services",
      },
      {
        x: 758, y: 10, w: 195, h: 64, title: "GPU 0 · 4090 D",
        l1: `L0-19 · ${(g0.mem_used_mib / 1024 || 0).toFixed(1)}/${(g0.mem_total_mib / 1024 || 24).toFixed(0)}G`,
        l2: `算力 ${g0.util_pct ?? 0}% · ${g0.temp_c ?? "-"}°C · ${g0.power_w ?? "-"}W`,
        color: (g0.mem_pct || 0) > 94 ? cWarn : cOk, tab: "gpu",
      },
      {
        x: 758, y: 84, w: 195, h: 64, title: "GPU 1 · 4090 D",
        l1: `L20-39+MTP · ${(g1.mem_used_mib / 1024 || 0).toFixed(1)}/${(g1.mem_total_mib / 1024 || 24).toFixed(0)}G`,
        l2: `算力 ${g1.util_pct ?? 0}% · ${g1.temp_c ?? "-"}°C · ${g1.power_w ?? "-"}W`,
        color: (g1.mem_pct || 0) > 95 ? cWarn : cOk, tab: "gpu",
      },
      {
        x: 758, y: 158, w: 195, h: 74, title: "GPU 2 · 共享卡",
        l1: `Face+邻Pod · ${(g2.mem_used_mib / 1024 || 0).toFixed(1)}/${(g2.mem_total_mib / 1024 || 24).toFixed(0)}G`,
        l2: `算力 ${g2.util_pct ?? 0}% · ${g2.temp_c ?? "-"}°C`,
        color: cBlue, tab: "gpu",
      },
      {
        x: 972, y: 84, w: 136, h: 148, title: "Spark GB10",
        l1: `在线 ${spUp}/${sp.length}`,
        l2: spCard ? `${(spCard.used_mib / 1024).toFixed(0)}/120G` : "离线",
        color: spUp === sp.length ? cOk : cWarn, tab: "services",
      },
    ],
  };
});

function curve(x1, y1, x2, y2) {
  const mx = (x1 + x2) / 2;
  return `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`;
}
</script>

<template>
  <div class="topo-wrap">
    <svg class="topo-svg" viewBox="0 0 1120 242">
      <path :d="curve(166, 121, 222, 121)" fill="none" :stroke="cBlue" stroke-width="1.8" class="flow-anim" opacity="0.8" />
      <path :d="curve(422, 105, 488, 54)" fill="none" :stroke="m.llmOk ? cOk : cBad" stroke-width="1.8" :class="{ 'flow-anim': m.busy }" opacity="0.8" />
      <path :d="curve(422, 121, 488, 130)" fill="none" :stroke="m.faceOk ? cOk : cBad" stroke-width="1.8" opacity="0.8" />
      <path :d="curve(422, 137, 488, 206)" fill="none" :stroke="m.nbColor" stroke-width="1.8" opacity="0.8" />
      <path :d="curve(698, 40, 758, 40)" fill="none" :stroke="cOk" stroke-width="1.8" :class="{ 'flow-anim': m.busy }" opacity="0.8" />
      <path :d="curve(698, 68, 758, 114)" fill="none" :stroke="cOk" stroke-width="1.8" :class="{ 'flow-anim': m.busy }" opacity="0.8" />
      <path :d="curve(698, 130, 758, 194)" fill="none" :stroke="m.faceOk ? cOk : cWarn" stroke-width="1.8" opacity="0.8" />

      <g v-for="n in m.nodes" :key="n.title" class="topo-node" @click="navigate(n.tab)">
        <rect :x="n.x" :y="n.y" :width="n.w" :height="n.h" rx="10" fill="var(--st-surface)" :stroke="n.color" stroke-width="1.5" />
        <circle :cx="n.x + 14" :cy="n.y + 18" r="4.2" :fill="n.color" />
        <text :x="n.x + 25" :y="n.y + 22" font-size="12.5" font-weight="650" fill="var(--st-ink)">{{ n.title }}</text>
        <text :x="n.x + 12" :y="n.y + 42" font-size="11" fill="var(--st-ink-soft)" font-family="var(--st-font-mono)">{{ n.l1 }}</text>
        <text :x="n.x + 12" :y="n.y + 58" font-size="10.5" fill="var(--st-ink-muted)" font-family="var(--st-font-mono)">{{ n.l2 }}</text>
      </g>
    </svg>
  </div>
</template>

<style scoped>
.topo-wrap { width: 100%; overflow-x: auto; }
.topo-svg { width: 100%; min-width: 820px; height: 242px; display: block; }
.topo-node { cursor: pointer; transition: opacity .15s; }
.topo-node:hover { opacity: .86; }
@keyframes flowDash { to { stroke-dashoffset: -24; } }
.flow-anim { stroke-dasharray: 6 6; animation: flowDash 1.2s linear infinite; }
</style>
