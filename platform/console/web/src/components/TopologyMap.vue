<script setup>
import { computed } from "vue";
import { navigate } from "../stores/console";

const props = defineProps({
  overview: { type: Object, default: () => ({}) },
});

const nodes = computed(() => {
  const d = props.overview || {};
  const gpus = d.gpus || [];
  const llm = d.llm_live || {};
  const face = d.face_live || {};
  const sp = (d.cluster?.spark?.cards || [])[0];
  const llmUp = !!llm.reachable && llm.loaded !== false;
  const faceUp = !!face.reachable;
  const gwConns = d.gateway?.connections?.active ?? 0;
  const busySlots = (llm.concurrency?.slots || []).filter((s) => s && s.busy).length;
  const g0 = gpus[0] || {};
  const g1 = gpus[1] || {};
  const g2 = gpus[2] || {};
  const g2Color = (g2.mem_used_mib || 0) > 1000 ? "#d97706" : "#64748b";
  return { llmUp, faceUp, gwConns, busySlots, g0, g1, g2, g2Color, sp, llm, face, d };
});
</script>

<template>
  <div class="topo-scroll">
  <svg viewBox="0 0 880 230" width="100%" class="topo-svg" style="display:block;max-height:230px">
    <defs>
      <marker id="arr-topo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0,1 L9,5 L0,9 z" fill="var(--text-subtle)" />
      </marker>
    </defs>

    <!-- Edges -->
    <path d="M135,112 L205,112" stroke="var(--text-subtle)" stroke-width="1.5" marker-end="url(#arr-topo)" />
    <path d="M355,98 C395,98 405,60 445,60" fill="none" stroke="var(--accent)" stroke-width="2" marker-end="url(#arr-topo)" />
    <path d="M355,118 C395,118 405,152 445,152" fill="none" stroke="#0891b2" stroke-width="1.6" marker-end="url(#arr-topo)" />
    <path d="M355,128 C395,180 410,202 655,202" fill="none" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="4,3" marker-end="url(#arr-topo)" />
    <path d="M595,48 L655,34" stroke="#0e9f6e" stroke-width="1.5" marker-end="url(#arr-topo)" />
    <path d="M595,72 L655,86" stroke="#0e9f6e" stroke-width="1.5" marker-end="url(#arr-topo)" />
    <path d="M595,152 L655,140" stroke="#0891b2" stroke-width="1.5" marker-end="url(#arr-topo)" />

    <!-- Ingress (clickable -> infer) -->
    <g class="topo-node" @click="navigate('infer')">
      <rect x="14" y="84" width="120" height="56" rx="10" fill="var(--surface-2)" stroke="var(--border-strong)" />
      <text x="74" y="106" text-anchor="middle" font-size="12" font-weight="600" fill="var(--text)">外部流量</text>
      <text x="74" y="125" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">{{ nodes.d.live_point?.gw_rps ?? 0 }} RPS</text>
    </g>

    <!-- Gateway (clickable -> governance) -->
    <g class="topo-node" @click="navigate('governance')">
      <rect x="208" y="76" width="146" height="72" rx="10" fill="var(--accent-bg)" stroke="var(--accent)" stroke-width="1.5" />
      <text x="281" y="99" text-anchor="middle" font-size="12.5" font-weight="600" fill="var(--text)">网关 :8080</text>
      <text x="281" y="117" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">连接 {{ nodes.gwConns }} / 256</text>
      <text x="281" y="134" text-anchor="middle" font-size="10" fill="var(--accent)">{{ nodes.d.governance?.maintenance_mode ? "维护模式" : "正常放行" }}</text>
    </g>

    <!-- strata-a (clickable -> playground) -->
    <g class="topo-node" @click="navigate('playground')">
      <rect x="448" y="24" width="146" height="72" rx="10" fill="var(--surface)" :stroke="nodes.llmUp ? '#0e9f6e' : '#dc2626'" stroke-width="1.5" />
      <text x="521" y="46" text-anchor="middle" font-size="12" font-weight="600" fill="var(--text)">strata-a :8093</text>
      <text x="521" y="64" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">槽 {{ nodes.busySlots }}/{{ nodes.llm.concurrency?.serving ?? 8 }} · {{ (nodes.llm.last_timings?.predicted_per_second || 0).toFixed(0) }} t/s</text>
      <text x="521" y="82" text-anchor="middle" font-size="10" :fill="nodes.llmUp ? '#0e9f6e' : '#dc2626'">{{ nodes.llmUp ? "运行中" : "离线" }}</text>
    </g>

    <!-- face-service (clickable -> services) -->
    <g class="topo-node" @click="navigate('services')">
      <rect x="448" y="118" width="146" height="66" rx="10" fill="var(--surface)" :stroke="nodes.faceUp ? '#0891b2' : '#dc2626'" stroke-width="1.5" />
      <text x="521" y="140" text-anchor="middle" font-size="12" font-weight="600" fill="var(--text)">face :8095</text>
      <text x="521" y="158" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">{{ (nodes.d.services?.face?.target || "cpu").toUpperCase() }}</text>
      <text x="521" y="174" text-anchor="middle" font-size="10" :fill="nodes.faceUp ? '#0891b2' : '#dc2626'">{{ nodes.faceUp ? "正常" : "异常" }}</text>
    </g>

    <!-- GPU 0, 1, 2 (clickable -> gpu) -->
    <g class="topo-node" @click="navigate('gpu')">
      <rect x="658" y="12" width="208" height="44" rx="8" fill="var(--surface-2)" stroke="#0e9f6e" />
      <text x="670" y="31" font-size="11.5" font-weight="600" fill="var(--text)">GPU 0 · 4090D</text>
      <text x="854" y="31" text-anchor="end" font-size="11" fill="var(--text-muted)">{{ nodes.g0.util_pct ?? 0 }}% · {{ nodes.g0.temp_c ?? "-" }}°C</text>
      <text x="670" y="47" font-size="10" fill="var(--text-subtle)">{{ ((nodes.g0.mem_used_mib || 0) / 1024).toFixed(1) }}/{{ ((nodes.g0.mem_total_mib || 0) / 1024).toFixed(0) }}G · {{ (nodes.g0.pod_owners || nodes.g0.owners || []).join(",") || "空闲" }}</text>
    </g>

    <g class="topo-node" @click="navigate('gpu')">
      <rect x="658" y="64" width="208" height="44" rx="8" fill="var(--surface-2)" stroke="#0e9f6e" />
      <text x="670" y="83" font-size="11.5" font-weight="600" fill="var(--text)">GPU 1 · 4090D</text>
      <text x="854" y="83" text-anchor="end" font-size="11" fill="var(--text-muted)">{{ nodes.g1.util_pct ?? 0 }}% · {{ nodes.g1.temp_c ?? "-" }}°C</text>
      <text x="670" y="99" font-size="10" fill="var(--text-subtle)">{{ ((nodes.g1.mem_used_mib || 0) / 1024).toFixed(1) }}/{{ ((nodes.g1.mem_total_mib || 0) / 1024).toFixed(0) }}G · {{ (nodes.g1.pod_owners || nodes.g1.owners || []).join(",") || "空闲" }}</text>
    </g>

    <g class="topo-node" @click="navigate('gpu')">
      <rect x="658" y="116" width="208" height="44" rx="8" fill="var(--surface-2)" :stroke="nodes.g2Color" />
      <text x="670" y="135" font-size="11.5" font-weight="600" fill="var(--text)">GPU 2 · 4090D</text>
      <text x="854" y="135" text-anchor="end" font-size="11" fill="var(--text-muted)">{{ nodes.g2.util_pct ?? 0 }}% · {{ nodes.g2.temp_c ?? "-" }}°C</text>
      <text x="670" y="151" font-size="10" fill="var(--text-subtle)">{{ ((nodes.g2.mem_used_mib || 0) / 1024).toFixed(1) }}/{{ ((nodes.g2.mem_total_mib || 0) / 1024).toFixed(0) }}G · 进程 {{ (nodes.g2.processes || []).length }}</text>
    </g>

    <g class="topo-node" @click="navigate('services')">
      <rect x="658" y="172" width="208" height="44" rx="8" fill="var(--surface-2)" stroke="#7c3aed" stroke-dasharray="3,2" />
      <text x="670" y="191" font-size="11.5" font-weight="600" fill="var(--text)">远端 · Spark GB10</text>
      <text x="854" y="191" text-anchor="end" font-size="11" fill="var(--text-muted)">{{ nodes.sp ? `${nodes.sp.util ?? nodes.sp.util_pct ?? 0}% · ${nodes.sp.temp ?? nodes.sp.temp_c ?? "-"}°C` : "离线" }}</text>
      <text x="670" y="207" font-size="10" fill="var(--text-subtle)">{{ nodes.sp ? `${(nodes.sp.used_mib / 1024).toFixed(1)}/${(nodes.sp.total_mib / 1024).toFixed(0)} GiB` : "不可达" }}</text>
    </g>
  </svg>
  </div>
</template>
