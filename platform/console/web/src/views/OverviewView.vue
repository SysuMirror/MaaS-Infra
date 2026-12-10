<script setup>
import { computed } from "vue";
import { fmtNum, navigate, store } from "../stores/console";
import SparkLine from "../components/SparkLine.vue";
import HourlyChart from "../components/HourlyChart.vue";
import TopologyMap from "../components/TopologyMap.vue";

const ov = computed(() => store.overview || {});
const ts = computed(() => store.timeseries || {});
const alerts = computed(() => ov.value.alert_summary?.alerts || []);
const hasCrit = computed(() => alerts.value.some((a) => a.severity === "critical"));

const tabMap = { cluster: "services", gov: "governance" };

const kpis = computed(() => {
  const d = ov.value;
  const s = ts.value.series || [];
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
    },
    {
      label: "并发槽与 KV", badge: `排队 ${conc.kv_queued ?? 0}`, cls: (conc.kv_queued || 0) > 0 ? "warn" : "ok",
      val: `${busySlots}/${conc.serving ?? 8}`, unit: "槽",
      fL: `KV ${((kvIn * 100) / Math.max(1, kvBud)).toFixed(1)}%`, fR: "上限 2.88M",
      vals: s.map((p) => p.kv_pct || 0), color: "#0e9f6e", fill: "rgba(14,159,110,.12)",
    },
    {
      label: "24h 请求", badge: `${a24.success_rate_pct ?? 100}%`, cls: "ok",
      val: fmtNum(a24.requests || 0), unit: "",
      fL: `首字 ${a24.avg_ttft_ms ?? "-"}ms`, fR: `累计 ${fmtNum(ts.value.analytics?.all_time_requests || 0)}`,
      vals: (ts.value.analytics?.hourly || []).map((h) => h.requests || 0), color: "#1a7cf8", fill: "rgba(26,124,248,.12)",
    },
    {
      label: "24h Tokens", badge: `缓存 ${a24.prefix_hit_pct ?? 0}%`, cls: "ok",
      val: fmtNum(a24.total_tokens || 0), unit: "",
      fL: `入 ${fmtNum(a24.prompt_tokens || 0)}`, fR: `出 ${fmtNum(a24.completion_tokens || 0)}`,
      vals: (ts.value.analytics?.hourly || []).map((h) => h.tokens || 0), color: "#0891b2", fill: "rgba(8,145,178,.12)",
    },
    {
      label: "本机显存", badge: "3×4090D", cls: "info",
      val: `${locUsed.toFixed(1)}/${locTot.toFixed(0)}`, unit: "G",
      fL: sp ? `GB10 ${(sp.used_mib / 1024).toFixed(0)}/${(sp.total_mib / 1024).toFixed(0)}G` : "GB10 -", fR: "",
      vals: s.map((p) => (p.gpus?.[0]?.u || 0) + (p.gpus?.[1]?.u || 0)), color: "#d97706", fill: "rgba(217,119,6,.12)",
    },
    {
      label: "网关与内存", badge: `${d.live_point?.gw_rps ?? 0} RPS`, cls: "ok",
      val: `${d.host?.ram?.pct ?? 0}%`, unit: "",
      fL: `连接 ${d.gateway?.connections?.active ?? 0}/${d.gateway?.connections?.max ?? 256}`, fR: `FD ${d.host?.fds?.open ?? 0}`,
      vals: s.map((p) => p.gw_active_conns || 0), color: "#1a7cf8", fill: "rgba(26,124,248,.12)",
    },
  ];
});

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
        <b :style="{ fontSize: '12.5px', color: hasCrit ? 'var(--st-danger-text)' : 'var(--st-warn-text)' }">{{ alerts.length }} 条告警</b>
        <span v-for="a in alerts" :key="a.code" class="alert-pill" @click="navigate(tabMap[a.tab] || a.tab || 'governance')">
          <span class="dot" :class="a.severity === 'critical' ? 'bad' : 'warn'"></span>
          <b>{{ a.title }}</b>
          <span class="muted">{{ a.detail }}</span>
        </span>
      </template>
    </div>

    <!-- 6 Hero KPI Cards -->
    <div class="grid g-6">
      <div v-for="c in kpis" :key="c.label" class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">{{ c.label }}</span>
          <span class="badge" :class="c.cls">{{ c.badge }}</span>
        </div>
        <div class="kpi-val">{{ c.val }} <span v-if="c.unit" style="font-size:12px;font-weight:500">{{ c.unit }}</span></div>
        <div class="kpi-foot"><span class="mono">{{ c.fL }}</span><span class="mono">{{ c.fR }}</span></div>
        <SparkLine :values="c.vals" :color="c.color" :fill="c.fill" />
      </div>
    </div>

    <!-- Topology -->
    <div class="card sec-gap">
      <div class="card-h">
        <h2>服务链路拓扑</h2>
        <div class="chart-legend">
          <span><i style="background:var(--ok);height:8px;width:8px;border-radius:50%"></i>正常</span>
          <span><i style="background:var(--st-warn);height:8px;width:8px;border-radius:50%"></i>告警</span>
          <span><i style="background:var(--st-danger);height:8px;width:8px;border-radius:50%"></i>离线</span>
        </div>
      </div>
      <TopologyMap v-if="store.overview" :overview="store.overview" />
    </div>

    <!-- 24h Trend + Recent Requests -->
    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>24 小时请求量与平均速度</h2>
          <div class="chart-legend">
            <span><i style="background:rgba(26,124,248,.45);height:8px"></i>请求数/时</span>
            <span><i style="background:#0e9f6e"></i>平均 tok/s</span>
          </div>
        </div>
        <HourlyChart :hourly="ts.analytics?.hourly || []" />
      </div>

      <div class="card">
        <div class="card-h">
          <h2>最近推理记录</h2>
          <span class="badge">在途 {{ (ov.cluster?.in_flight || []).length }}</span>
        </div>
        <div class="tbl-wrap" style="max-height:190px;overflow:auto">
          <table>
            <thead><tr><th>时间</th><th>模型</th><th>输入 / 缓存</th><th>输出</th><th>首字 / 速度</th><th>状态</th></tr></thead>
            <tbody>
              <tr v-for="(r, i) in recentRows" :key="r.id || i" :title="r.error || r.path || ''">
                <td class="mono muted">{{ rowTime(r) }}</td>
                <td class="mono">{{ String(r.model || "-").slice(0, 18) }}</td>
                <td class="mono">
                  {{ r.prompt_tokens ?? r.est_tokens ?? "-" }}
                  <span v-if="r.cached_tokens" style="color:var(--ok-text)">({{ r.cached_tokens }})</span>
                </td>
                <td class="mono">{{ r.completion_tokens ?? "-" }}</td>
                <td class="mono">
                  {{ r.ttft_ms != null ? `${Math.round(r.ttft_ms)}ms` : r.ttft_s != null ? `${Math.round(r.ttft_s * 1000)}ms` : "-" }}
                  /
                  {{ r.decode_tok_s ? `${Number(r.decode_tok_s).toFixed(0)} t/s` : r.tok_s ? `${Number(r.tok_s).toFixed(0)} t/s` : "-" }}
                </td>
                <td>
                  <span v-if="r._live" class="badge info">运行中</span>
                  <span v-else-if="r.status >= 200 && r.status < 300" class="badge ok">200</span>
                  <span v-else class="badge bad">{{ r.status || "ERR" }}</span>
                </td>
              </tr>
              <tr v-if="!recentRows.length"><td colspan="6" class="muted">暂无记录</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.alert-strip { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; padding: 9px 14px; border-radius: 10px; margin-bottom: 14px; border: 1px solid var(--st-line); background: var(--st-surface); }
.alert-strip.ok { border-color: rgba(14, 159, 110, .28); background: var(--ok-tint); }
.alert-strip.warn { border-color: rgba(227, 155, 11, .42); background: var(--st-warn-tint); }
.alert-strip.critical { border-color: rgba(224, 40, 63, .48); background: var(--st-danger-tint); }
.alert-pill { display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 7px; background: var(--st-surface); border: 1px solid var(--st-line); font-size: 12px; cursor: pointer; }
.alert-pill:hover { border-color: var(--st-accent); }
</style>
