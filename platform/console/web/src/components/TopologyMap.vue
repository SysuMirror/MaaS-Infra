<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { navigate, store } from "../stores/console";
import Icon from "./ui/Icon.vue";

const props = defineProps({
  overview: { type: Object, default: () => ({}) },
});

const wrapRef = ref(null);
const svgSize = ref({ w: 1000, h: 320 });
const edges = ref([]);
let ro = null;

const info = computed(() => {
  const d = props.overview || {};
  const gpus = d.gpus || [];
  const llm = d.llm_live || {};
  const face = d.face_live || {};
  const sp = (d.cluster?.spark?.cards || [])[0] || null;
  const llmUp = !!llm.reachable && llm.loaded !== false;
  const faceUp = !!face.reachable;
  const gwConns = d.gateway?.connections?.active ?? 0;
  const gwMax = d.gateway?.connections?.max ?? 256;
  const busySlots = (llm.concurrency?.slots || []).filter((s) => s && s.busy).length;
  const totalSlots = llm.concurrency?.serving ?? 8;
  const llmGpus = Array.isArray(d.services?.llm?.gpus) ? d.services.llm.gpus.map(Number) : [0, 1];
  const faceTarget = String(d.services?.face?.target || "cpu").toLowerCase();
  const faceGpuIdx = /^[0-9]+$/.test(faceTarget) ? Number(faceTarget) : null;
  const rps = Number(d.live_point?.gw_rps ?? 0);
  const tps = Number(llm.last_timings?.predicted_per_second || 0);
  const maint = !!d.governance?.maintenance_mode;
  return {
    gpus,
    sp,
    llmUp,
    faceUp,
    gwConns,
    gwMax,
    busySlots,
    totalSlots,
    llmGpus,
    faceTarget,
    faceGpuIdx,
    rps,
    tps,
    maint,
  };
});

function gpuOwnerLabel(g) {
  const owners = g.pod_owners || g.owners || [];
  if (owners.length) {
    return owners
      .join(" · ")
      .replace("external/other-pod", `邻 Pod · ${(g.processes || []).length} 进程`);
  }
  const pc = (g.processes || []).length;
  return pc > 0 ? `${pc} 进程` : "空闲可用";
}

function gpuTone(g) {
  const idx = Number(g.index);
  if (info.value.llmGpus.includes(idx)) return "teal";
  if (info.value.faceGpuIdx === idx) return "cyan";
  if ((g.mem_used_mib || 0) > 1000) return "amber";
  return "muted";
}

function computeEdges() {
  const root = wrapRef.value;
  if (!root || window.innerWidth <= 820) {
    edges.value = [];
    return;
  }
  const rr = root.getBoundingClientRect();
  svgSize.value = { w: Math.max(1, Math.round(rr.width)), h: Math.max(1, Math.round(rr.height)) };

  const anchor = (id, side) => {
    const el = root.querySelector(`[data-topo="${id}"]`);
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return {
      x: (side === "right" ? r.right : r.left) - rr.left,
      y: r.top + r.height / 2 - rr.top,
    };
  };

  const makeCurve = (fromId, toId, tone, dashed = false, animated = true) => {
    const a = anchor(fromId, "right");
    const b = anchor(toId, "left");
    if (!a || !b) return null;
    const dx = Math.max(36, (b.x - a.x) * 0.5);
    const d = `M ${a.x.toFixed(1)} ${a.y.toFixed(1)} C ${(a.x + dx).toFixed(1)} ${a.y.toFixed(1)}, ${(b.x - dx).toFixed(1)} ${b.y.toFixed(1)}, ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
    return { id: `${fromId}->${toId}`, d, tone, dashed, animated };
  };

  const list = [];
  const push = (e) => e && list.push(e);
  push(makeCurve("ingress", "gateway", "slate", false, true));
  push(makeCurve("gateway", "strata", info.value.llmUp ? "teal" : "err", false, info.value.llmUp));
  push(makeCurve("gateway", "face", info.value.faceUp ? "cyan" : "err", false, info.value.faceUp));
  if (info.value.sp) {
    push(makeCurve("gateway", "spark", "purple", true, true));
  }
  for (const idx of info.value.llmGpus) {
    push(makeCurve("strata", `gpu-${idx}`, "teal", false, info.value.llmUp));
  }
  if (info.value.faceGpuIdx !== null) {
    push(makeCurve("face", `gpu-${info.value.faceGpuIdx}`, "cyan", false, info.value.faceUp));
  }
  edges.value = list;
}

watch(
  () => [info.value.gpus.length, !!info.value.sp, info.value.llmGpus.join(","), info.value.faceTarget],
  async () => {
    await nextTick();
    requestAnimationFrame(computeEdges);
  }
);

onMounted(() => {
  nextTick(() => requestAnimationFrame(computeEdges));
  if (typeof ResizeObserver !== "undefined" && wrapRef.value) {
    ro = new ResizeObserver(() => computeEdges());
    ro.observe(wrapRef.value);
  }
  window.addEventListener("resize", computeEdges);
});

onUnmounted(() => {
  ro?.disconnect();
  window.removeEventListener("resize", computeEdges);
});
</script>

<template>
  <div ref="wrapRef" class="topo-canvas">
    <!-- Animated Bezier Flow Layer (Desktop) -->
    <svg
      v-if="edges.length"
      class="topo-edges"
      :width="svgSize.w"
      :height="svgSize.h"
      :viewBox="`0 0 ${svgSize.w} ${svgSize.h}`"
      aria-hidden="true"
    >
      <g v-for="e in edges" :key="e.id">
        <path class="topo-line-base" :class="[`t-${e.tone}`, { dashed: e.dashed }]" :d="e.d" />
        <path v-if="e.animated" class="topo-line-flow" :class="`t-${e.tone}`" :d="e.d" />
      </g>
    </svg>

    <div class="topo-cols">
      <!-- Column 1: Ingress -->
      <div class="topo-col">
        <div class="topo-col-lbl">入口</div>
        <button type="button" data-topo="ingress" class="topo-card" @click="navigate('infer')">
          <div class="tc-head">
            <span class="tc-ico slate"><Icon name="globe" :size="15" /></span>
            <div class="tc-titles">
              <strong>外部流量</strong>
              <span class="mono muted">HTTPS · OpenAI API</span>
            </div>
          </div>
          <div class="tc-metric mono">
            <strong>{{ info.rps.toFixed(1) }}</strong>
            <span class="muted">RPS</span>
          </div>
        </button>
      </div>

      <!-- Column 2: API Gateway -->
      <div class="topo-col">
        <div class="topo-col-lbl">网关路由</div>
        <button
          type="button"
          data-topo="gateway"
          data-testid="topo-gateway"
          :data-status="info.maint ? 'maintenance' : 'ok'"
          :aria-label="`API 网关 rag-proxy，状态 ${info.maint ? '维护' : '放行'}，并发连接 ${info.gwConns}/${info.gwMax}`"
          class="topo-card tone-teal"
          @click="store.isAdmin ? navigate('governance') : navigate('services')"
        >
          <div class="tc-head">
            <span class="tc-ico teal"><Icon name="shield" :size="15" /></span>
            <div class="tc-titles">
              <strong>API 网关</strong>
              <span class="mono muted">{{ store.isAdmin ? "rag-proxy :8080" : "rag-proxy" }}</span>
            </div>
            <span class="pill" :class="info.maint ? 'warn' : 'ok'">
              {{ info.maint ? "维护" : "放行" }}
            </span>
          </div>
          <div class="tc-bar-wrap">
            <div class="tc-bar-meta mono">
              <span>并发连接</span>
              <strong>{{ info.gwConns }} / {{ info.gwMax }}</strong>
            </div>
            <div class="bar">
              <i :style="{ width: Math.min(100, Math.max(4, (info.gwConns * 100) / Math.max(1, info.gwMax))) + '%', background: 'var(--accent)' }"></i>
            </div>
          </div>
        </button>
      </div>

      <!-- Column 3: Inference Engines -->
      <div class="topo-col">
        <div class="topo-col-lbl">推理引擎</div>
        <button type="button" data-topo="strata" data-testid="topo-strata" :data-status="info.llmUp ? 'ok' : 'err'" :aria-label="`LLM 主引擎 strata-a，状态 ${info.llmUp ? '运行' : '离线'}，解码 ${info.tps.toFixed(0)} t/s，槽位 ${info.busySlots}/${info.totalSlots}`" class="topo-card" :class="info.llmUp ? 'tone-teal' : 'tone-err'" @click="navigate('infer')">
          <div class="tc-head">
            <span class="tc-ico" :class="info.llmUp ? 'teal' : 'err'"><Icon name="spark" :size="15" /></span>
            <div class="tc-titles">
              <strong>LLM 主引擎</strong>
              <span class="mono muted">{{ store.isAdmin ? "strata-a :8093" : "strata-a" }}</span>
            </div>
            <span class="pill" :class="info.llmUp ? 'ok' : 'err'">{{ info.llmUp ? "运行" : "离线" }}</span>
          </div>
          <div class="tc-pills mono">
            <span class="tc-chip"><strong>{{ info.tps.toFixed(0) }}</strong> t/s</span>
            <span class="tc-chip">槽 {{ info.busySlots }}/{{ info.totalSlots }}</span>
          </div>
        </button>

        <button type="button" data-topo="face" data-testid="topo-face" :data-status="info.faceUp ? 'ok' : 'err'" :aria-label="`人脸服务 face，状态 ${info.faceUp ? '正常' : '异常'}`" class="topo-card" :class="info.faceUp ? 'tone-cyan' : 'tone-err'" @click="navigate('services')">
          <div class="tc-head">
            <span class="tc-ico" :class="info.faceUp ? 'cyan' : 'err'"><Icon name="scan" :size="15" /></span>
            <div class="tc-titles">
              <strong>人脸服务</strong>
              <span class="mono muted">{{ store.isAdmin ? "face :8095" : "face" }}</span>
            </div>
            <span class="pill" :class="info.faceUp ? 'info' : 'err'">{{ info.faceUp ? "正常" : "异常" }}</span>
          </div>
          <div class="tc-pills mono">
            <span class="tc-chip">{{ info.faceTarget === "cpu" ? "CPU 本地推理" : `GPU ${info.faceTarget}` }}</span>
          </div>
        </button>
      </div>

      <!-- Column 4: Compute Hardware -->
      <div class="topo-col topo-col-hw">
        <div class="topo-col-lbl">算力节点</div>
        <button
          v-for="g in info.gpus"
          :key="g.index"
          type="button"
          :data-topo="`gpu-${g.index}`"
          :data-testid="`topo-gpu-${g.index}`"
          :aria-label="`GPU ${g.index} 4090D，算力 ${g.util_pct ?? 0}%，温度 ${g.temp_c ?? '-'}°C，显存 ${((g.mem_used_mib || 0) / 1024).toFixed(1)}/${((g.mem_total_mib || 0) / 1024).toFixed(0)}G`"
          class="topo-card topo-hw"
          :class="`tone-${gpuTone(g)}`"
          @click="navigate('gpu')"
        >
          <div class="tc-hw-top">
            <span class="tc-ico sm" :class="gpuTone(g)"><Icon name="cpu" :size="13" /></span>
            <strong class="tc-hw-name">GPU {{ g.index }} · 4090D</strong>
            <span class="tc-hw-stat mono muted">{{ g.util_pct ?? 0 }}% · {{ g.temp_c ?? "-" }}°C</span>
          </div>
          <div class="bar tc-hw-bar">
            <i
              :style="{
                width: Math.min(100, g.mem_pct || 0) + '%',
                background: (g.mem_pct || 0) > 92 ? 'var(--err)' : gpuTone(g) === 'amber' ? 'var(--warn)' : 'linear-gradient(90deg, var(--accent), var(--accent-2))',
              }"
            ></i>
          </div>
          <div class="tc-hw-foot mono">
            <span>{{ ((g.mem_used_mib || 0) / 1024).toFixed(1) }}/{{ ((g.mem_total_mib || 0) / 1024).toFixed(0) }}G</span>
            <span class="tc-hw-owner" :title="gpuOwnerLabel(g)">{{ gpuOwnerLabel(g) }}</span>
          </div>
        </button>

        <button
          v-if="info.sp"
          type="button"
          data-topo="spark"
          class="topo-card topo-hw tone-purple"
          @click="navigate('gpu')"
        >
          <div class="tc-hw-top">
            <span class="tc-ico sm purple"><Icon name="server" :size="13" /></span>
            <strong class="tc-hw-name">远端 · Spark GB10</strong>
            <span class="tc-hw-stat mono muted">{{ info.sp.util ?? info.sp.util_pct ?? 0 }}% · {{ info.sp.temp ?? info.sp.temp_c ?? "-" }}°C</span>
          </div>
          <div class="bar tc-hw-bar">
            <i
              :style="{
                width: Math.min(100, ((info.sp.used_mib || 0) * 100) / Math.max(1, info.sp.total_mib || 122880)) + '%',
                background: 'var(--purple)',
              }"
            ></i>
          </div>
          <div class="tc-hw-foot mono">
            <span>{{ ((info.sp.used_mib || 0) / 1024).toFixed(1) }}/{{ ((info.sp.total_mib || 122880) / 1024).toFixed(0) }} GiB</span>
            <span class="tc-hw-owner">统一内存 · 跨节点</span>
          </div>
        </button>
      </div>
    </div>
  </div>
</template>
