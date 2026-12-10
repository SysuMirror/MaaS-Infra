<script setup>
import { computed } from "vue";
import { fmtMs, fmtNum, navigate, openRequestDrawer, store } from "../stores/console";
import SparkLine from "../components/SparkLine.vue";
import LineChart from "../components/LineChart.vue";
import HourlyChart from "../components/HourlyChart.vue";
import TopologyMap from "../components/TopologyMap.vue";

const ov = computed(() => store.overview || {});
const ts = computed(() => store.timeseries || {});
const series = computed(() => ts.value.series || []);
const alerts = computed(() => ov.value.alert_summary?.alerts || []);
const hasCrit = computed(() => alerts.value.some((a) => a.severity === "critical"));

const tabMap = { cluster: "services", gov: "governance" };

const kpis = computed(() => {
  const d = ov.value;
  const s = series.value;
  const a24 = ts.value.analytics?.last_24h || {};
  const llm = d.llm_live || {};
  const lt = llm.last_timings || {};
  const conc = llm.concurrency || {};
  const mtpPct = (lt.draft_n || 0) > 0 ? `${((lt.draft_n_accepted * 100) / lt.draft_n).toFixed(1)}%` : "-";
  const kvIn = conc.kv_inflight_tokens || 0;
  const kvBud = conc.kv_budget_tokens || 2880000;
  const busySlots = (conc.slots || []).filter((x) => x && x.busy).length;
  const locUsed = (d.gpus || []).reduce((a, g) => a + (g.mem_used_mib || 0), 0) / 1024;
  const locTot = (d.gpus || []).reduce((a, g) => a + (g.mem_total_mib || 0), 0) / 1024;
  const sp = (d.cluster?.spark?.cards || [])[0];

  return [
    {
      label: "解码速度", badge: `MTP ${mtpPct}`, cls: "info",
      val: `${(lt.predicted_per_second || 0).toFixed(1)}`, unit: "t/s",
      fL: `Prefill ${(lt.prompt_per_second || 0).toFixed(0)} t/s`, fR: `${llm.activity?.requests ?? 0} 次`,
      vals: s.map((p) => p.decode_tok_s || 0), color: "#7c3aed", fill: "rgba(124,58,237,.12)",
      to: "infer",
    },
    {
      label: "并发槽与 KV", badge: `排队 ${conc.kv_queued ?? 0}`, cls: (conc.kv_queued || 0) > 0 ? "warn" : "ok",
      val: `${busySlots}/${conc.serving ?? 8}`, unit: "槽",
      fL: `KV ${((kvIn * 100) / Math.max(1, kvBud)).toFixed(1)}%`, fR: "上限 2.88M",
      vals: s.map((p) => p.kv_pct || 0), color: "#0e9f6e", fill: "rgba(14,159,110,.12)",
      to: "infer",
    },
    {
      label: "24h 请求", badge: `${a24.success_rate_pct ?? 100}%`, cls: "ok",
      val: fmtNum(a24.requests || 0), unit: "",
      fL: `首字 ${a24.avg_ttft_ms ?? "-"}ms`, fR: `累计 ${fmtNum(ts.value.analytics?.all_time_requests || 0)}`,
      vals: (ts.value.analytics?.hourly || []).map((h) => h.requests || 0), color: "#1a7cf8", fill: "rgba(26,124,248,.12)",
      to: "infer",
    },
    {
      label: "24h Tokens", badge: `缓存 ${a24.prefix_hit_pct ?? 0}%`, cls: "ok",
      val: fmtNum(a24.total_tokens || 0), unit: "",
      fL: `入 ${fmtNum(a24.prompt_tokens || 0)}`, fR: `出 ${fmtNum(a24.completion_tokens || 0)}`,
      vals: (ts.value.analytics?.hourly || []).map((h) => h.tokens || 0), color: "#0891b2", fill: "rgba(8,145,178,.12)",
      to: "infer",
    },
    {
      label: "本机显存", badge: "3×4090D", cls: "info",
      val: `${locUsed.toFixed(1)}/${locTot.toFixed(0)}`, unit: "G",
      fL: sp ? `GB10 ${(sp.used_mib / 1024).toFixed(0)}/${(sp.total_mib / 1024).toFixed(0)}G` : "GB10 -", fR: "",
      vals: s.map((p) => (p.gpus?.[0]?.u || 0) + (p.gpus?.[1]?.u || 0)), color: "#d97706", fill: "rgba(217,119,6,.12)",
      to: "gpu",
    },
    {
      label: "网关与主机", badge: `${d.live_point?.gw_rps ?? 0} RPS`, cls: "ok",
      val: `${d.host?.ram?.pct ?? 0}%`, unit: "RAM",
      fL: `CPU ${d.live_point?.cpu_pct ?? 0}%`, fR: `连接 ${d.gateway?.connections?.active ?? 0}/${d.gateway?.connections?.max ?? 256}`,
      vals: s.map((p) => p.cpu_pct || 0), color: "#1a7cf8", fill: "rgba(26,124,248,.12)",
      to: "governance",
    },
  ];
});

const hostLines = [
  { label: "CPU", get: (p) => p.cpu_pct ?? 0, color: "#1a7cf8", fill: "rgba(26,124,248,.10)", unit: "%" },
  { label: "内存", get: (p) => p.ram_pct ?? 0, color: "#0e9f6e", unit: "%" },
  { label: "网关连接", get: (p) => p.gw_active_conns ?? 0, color: "#7c3aed", axis: "right", unit: "" },
];

const recentRows = computed(() => {
  const inf = (ov.value.cluster?.in_flight || []).map((r) => ({ ...r, _live: true }));
  const rec = (ov.value.cluster?.recent || []).slice(0, 15);
  return [...inf, ...rec];
});

function rowTime(r) {
  if (r.iso) return String(r.iso).slice(11, 19);
  if (r.ts) return new Date(r.ts * 1000).toTimeString().slice(0, 8);
  if (r.started_at) return new Date(r.started_at * 1000).toTimeString().slice(0, 8);
  return "-";
}
</script>

<template>
  <div>
    <!-- Alert Strip -->
    <div class="alert-strip" :class="!alerts.length ? 'ok' : hasCrit ? 'critical' : 'warn'">
      <template v-if="!alerts.length">
        <span class="dot ok"></span>
        <b style="font-size:13px;color:var(--ok-text)">系统正常 · 0 告警</b>
      </template>
      <template v-else>
        <span class="dot" :class="hasCrit ? 'err' : 'warn'"></span>
        <b style="font-size:13px" :style="{ color: hasCrit ? 'var(--err-text)' : 'var(--warn-text)' }">{{ alerts.length }} 条告警</b>
        <span
          v-for="(a, i) in alerts"
          :key="i"
          class="alert-chip"
          :class="a.severity"
          @click="navigate(tabMap[a.tab] || a.tab || 'overview')"
        >
          {{ a.title }} · {{ a.detail }}
        </span>
      </template>
      <span class="spacer"></span>
      <button class="btn sm primary" @click="navigate('playground')">在线调试</button>
      <button class="btn sm" @click="navigate('gpu')">切卡 / 释放</button>
    </div>

    <!-- 6 KPI Cards -->
    <div class="grid g-6">
      <div v-for="(k, i) in kpis" :key="i" class="kpi" style="cursor:pointer" @click="navigate(k.to)">
        <div class="kpi-top">
          <span>{{ k.label }}</span>
          <span class="pill" :class="k.cls">{{ k.badge }}</span>
        </div>
        <div class="kpi-val">{{ k.val }}<small v-if="k.unit">{{ k.unit }}</small></div>
        <SparkLine :values="k.vals" :color="k.color" :fill="k.fill" />
        <div class="kpi-foot">
          <span>{{ k.fL }}</span>
          <span>{{ k.fR }}</span>
        </div>
      </div>
    </div>

    <!-- Interactive Topology + Live Host Curve -->
    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>实时链路拓扑</h2>
          <span class="pill">点击节点可钻取</span>
        </div>
        <TopologyMap :overview="ov" />
      </div>

      <div class="card">
        <div class="card-h">
          <h2>主机负载与网关连接（近 6 分钟）</h2>
          <span class="mono muted" style="font-size:11.5px">
            RX {{ ov.live_point?.net_rx_kbps ?? 0 }} / TX {{ ov.live_point?.net_tx_kbps ?? 0 }} KB/s
          </span>
        </div>
        <LineChart :series="series" :lines="hostLines" :height="190" :y-max="100" unit="%" :dual-axis="true" />
      </div>
    </div>

    <!-- 24h Traffic + Recent Requests -->
    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>24h 请求分布</h2>
          <button class="btn sm" @click="navigate('infer')">深度分析 →</button>
        </div>
        <HourlyChart :hourly="ts.analytics?.hourly || []" :height="175" />
      </div>

      <div class="card">
        <div class="card-h">
          <h2>最近推理请求</h2>
          <button class="btn sm" @click="navigate('infer')">全部 57 万条 →</button>
        </div>
        <div style="overflow:auto;max-height:225px">
          <table>
            <thead>
              <tr><th>时间</th><th>模型</th><th>Tokens</th><th>首字 / 速度</th><th>状态</th></tr>
            </thead>
            <tbody>
              <tr v-if="!recentRows.length"><td colspan="5" class="muted">暂无推理记录</td></tr>
              <tr
                v-for="(r, i) in recentRows"
                :key="r.id || i"
                class="clickable"
                @click="r.id && openRequestDrawer(r.id)"
              >
                <td class="mono">{{ rowTime(r) }}</td>
                <td class="mono">{{ r.model || "-" }}</td>
                <td class="mono">{{ r.prompt_tokens ?? "-" }} → {{ r.completion_tokens ?? "-" }}</td>
                <td class="mono">{{ fmtMs(r.ttft_ms) }} / {{ r.decode_tok_s ? r.decode_tok_s.toFixed(0) + "t/s" : "-" }}</td>
                <td>
                  <span v-if="r._live" class="pill info">进行中</span>
                  <span v-else-if="r.http_status >= 400 || r.state === 'error'" class="pill err">{{ r.http_status || "ERR" }}</span>
                  <span v-else class="pill ok">{{ r.http_status || "OK" }}</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</template>
