<script setup>
// 监控视图 = 原有的单引擎仪表盘（状态卡、八张指标卡、上下文占用、最近请求、MCP）
//            + 新的并发区块（代理侧 /concurrency：各通道状态与全部在途请求）。
// 自动适配：只有一条通道时按单路显示（无聚合条、无切换）；两条及以上时同时提供「聚合 / 分路」。
import { computed, ref, watch } from "vue";
import { useI18n } from "vue-i18n";
import { app, concHistory } from "../store.js";
import { store, fmt, gb, kfmt, ctxfmt } from "../api.js";
import Icon from "../components/Icon.vue";
import SparkLine from "../components/SparkLine.vue";
import LineChart from "../components/LineChart.vue";
import Pager from "../components/Pager.vue";

const { t } = useI18n();

const m = computed(() => app.metrics || {});
const live = computed(() => m.value.live || {});
const hw = computed(() => m.value.hardware || {});
const st = computed(() => m.value.hardware_static || {});
const eng = computed(() => m.value.engine || {});
const h = computed(() => m.value.history || {});
const requests = computed(() => m.value.requests || []);
const last = computed(() => requests.value[0]);

// ---------------------------------------------------------------- 并发（代理侧）
const conc = computed(() => app.concurrency);
const lanes = computed(() => (conc.value ? conc.value.lanes || [] : []));
const multi = computed(() => lanes.value.length > 1);
const agg = computed(() => (conc.value ? conc.value.aggregate || {} : {}));
const proxyInfo = computed(() => (conc.value ? conc.value.proxy || {} : {}));

const metricsLaneLabel = computed(() => {
  const u = proxyInfo.value.metrics_lane;
  const l = lanes.value.find((x) => x.url === u);
  return l ? l.label : "";
});

const LANE_BADGE = { generating: ["st-badge--generating", "mon.badge.generating"],
                     reading: ["st-badge--reading", "mon.badge.reading"],
                     queued: ["st-badge--queued", "mon.badge.queued"], idle: ["", "mon.badge.idle"] };
function laneBadge(l) { return !l.up ? "st-badge--error" : (LANE_BADGE[(l.live || {}).state] || LANE_BADGE.idle)[0]; }
function laneStateText(l) {
  if (!l.up) return t("conc.lane.offline");
  return t((LANE_BADGE[(l.live || {}).state] || LANE_BADGE.idle)[1]);
}
const vramText = (l) => {
  const g = l.gpu || {};
  return g.total_mib == null ? "–" : `${fmt(g.used_mib / 1024, 1)} / ${fmt(g.total_mib / 1024, 0)} GB`;
};
const uptime = (s) => {
  if (s == null) return "–";
  const d = Math.floor(s / 86400), hh = Math.floor((s % 86400) / 3600), mm = Math.floor((s % 3600) / 60);
  return d ? `${d}d ${hh}h` : hh ? `${hh}h ${mm}m` : `${mm}m`;
};

const STATE_KEY = { queued: "conc.state.queued", forwarding: "conc.state.forwarding", streaming: "conc.state.streaming",
                    completed: "conc.state.completed", error: "conc.state.error", disconnected: "conc.state.disconnected" };
const STATE_BADGE = { queued: "st-badge--queued", forwarding: "st-badge--reading", streaming: "st-badge--generating",
                      completed: "", error: "st-badge--error", disconnected: "st-badge--queued" };
// 在途（实时）在前，已结束（新→旧）在后；分路视图里按通道聚拢
const rows = computed(() => {
  const c = conc.value;
  if (!c) return [];
  const liveRows = (c.in_flight || []).map((e) => ({ ...e, isLive: true }));
  const doneRows = (c.recent || []).slice(-20).reverse().map((e) => ({ ...e, isLive: false }));
  // 在途在前，其余按开始时间新→旧（原来还有一套「按通道聚拢」的排序，
  // 那个是配合通道卡的；现在通道靠颜色区分，同一张表里混着看更自然）
  return [...liveRows, ...doneRows].slice(0, 60);
});

// ---------------------------------------------------------------- 多路趋势（折线图）
//
// 通道身份与配色「跟着通道走，不跟着排名走」：先出现的通道固定占住第一个色位。
// 某条通道掉线时，剩下的线**不会**重新着色 —— 否则一眼看过去像是换了条通道。
const LANE_COLORS = ["var(--st-chart-1)", "var(--st-chart-2)", "var(--st-chart-3)", "var(--st-chart-4)"];
const laneColor = (i) => LANE_COLORS[i] || "var(--st-ink-muted)";

const laneList = computed(() => {
  const seen = new Map();
  for (const s of concHistory) for (const l of s.lanes) if (!seen.has(l.url)) seen.set(l.url, l.label);
  if (!seen.size) for (const l of lanes.value) seen.set(l.url, l.label);      // 还没采到样，先用当前值垫上
  return [...seen].map(([url, label], i) => ({ url, label, color: laneColor(i) }));
});

const chartTimes = computed(() => concHistory.map((s) => s.t));
const hasChartData = computed(() => concHistory.length > 1);
/** 窗口跨度：按首尾采样点的真实时间差算，别用「点数 × 2 秒」估 —— 轮询会漂 */
const chartSpan = computed(() => {
  if (concHistory.length < 2) return "";
  const secs = Math.round((concHistory[concHistory.length - 1].t - concHistory[0].t) / 1000);
  return secs < 90 ? `${secs} s` : `${(secs / 60).toFixed(1)} min`;
});

/** 把「每帧取通道的某个字段」写成一个序列集合 */
function seriesOf(pick) {
  return computed(() => laneList.value.map((l) => ({
    key: l.url, label: l.label, color: l.color,
    values: concHistory.map((s) => {
      const row = s.lanes.find((x) => x.url === l.url);
      return row ? pick(row) : null;          // 那一刻这条通道没上报 → null；线会断开而不是掉到 0
    }),
  })));
}
const speedSeries = seriesOf((r) => r.tok_s);
const inflightSeries = seriesOf((r) => r.in_flight);
const liveLaneOf = (url) => lanes.value.find((x) => x.url === url) || {};
const speedNow = (l) => {
  const x = liveLaneOf(l.url).live || {};
  return x.tok_s == null ? "–" : fmt(x.tok_s, 1);
};

// ---------------------------------------------------------------- 分页
const PAGE = 8;
const concPage = ref(1);
const concSlice = computed(() => rows.value.slice((concPage.value - 1) * PAGE, concPage.value * PAGE));

const REQ_PER = 10;
const reqPage = ref(1);
const reqSlice = computed(() => requests.value.slice((reqPage.value - 1) * REQ_PER, reqPage.value * REQ_PER));

// 数据变短了（下线的请求被淘汰、或换了通道）就把页码夹回最后一页，别停在空白的第 5 页上
const clamp = (page, total, per) => {
  const last = Math.max(1, Math.ceil(total / per));
  if (page.value > last) page.value = last;
};
watch(() => rows.value.length, (n) => clamp(concPage, n, PAGE));
watch(() => requests.value.length, (n) => clamp(reqPage, n, REQ_PER));

const clock = (x) => new Date(x * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const secs = (x) => (x == null ? "–" : `${Number(x).toFixed(1)} s`);

// ---------------------------------------------------------------- 状态卡
const stateOn = computed(() => (live.value.queued > 0 ? "queued" : live.value.state));
const stateTone = computed(() => (live.value.state === "reading" ? "info" : ""));
const statePct = computed(() => {
  if (live.value.state === "reading") return live.value.prompt_total ? (100 * live.value.prompt_read) / live.value.prompt_total : 0;
  if (live.value.state === "generating") return live.value.max_tokens ? Math.min(100, (100 * live.value.generated) / live.value.max_tokens) : 0;
  return 0;
});
const stateLabel = computed(() => {
  if (live.value.state === "reading") return t("mon.reading");
  if (live.value.state === "generating") return live.value.phase ? live.value.phase[0].toUpperCase() + live.value.phase.slice(1) : t("mon.generating");
  return t("mon.waiting");
});
const stateDetail = computed(() => {
  const l = live.value;
  if (l.state === "reading") {
    return l.prompt_total ? `${fmt(l.prompt_read)} / ${fmt(l.prompt_total)} tokens · ${fmt(statePct.value)}%` : `${fmt(l.prompt_tokens)} tokens`;
  }
  if (l.state === "generating") return `${fmt(l.generated)} tokens · ${fmt(l.tok_s, 1)} tok/s`;
  if (last.value) return t("mon.last", { n: fmt(last.value.output_tokens), rate: last.value.decode_tok_s ? `，${fmt(last.value.decode_tok_s, 1)} tok/s` : "" });
  return "";
});

// ---------------------------------------------------------------- 八张指标卡
const multiGpu = computed(() => (hw.value.gpus || []).length > 1);
const perGpu = (f) => (hw.value.gpus || []).map((g) => `GPU ${g.index} ${f(g)}`).join(" · ");
const cards = computed(() => {
  const w = hw.value, s = st.value, e = eng.value;
  const decoding = live.value.state === "generating";
  const speed = decoding ? live.value.tok_s : last.value ? last.value.decode_tok_s : null;
  const prefill = live.value.state !== "idle" ? live.value.prefill_tok_s_mean
    : last.value && last.value.prompt_ms > 0 ? Math.max(0, last.value.prompt_tokens - (last.value.reused || 0)) / (last.value.prompt_ms / 1000) : null;
  const gen = w.gpu_pcie_gen_max || w.gpu_pcie_gen;
  return [
    { key: "speed", label: t("metric.speed"), icon: "gauge", value: speed == null ? null : fmt(speed, 1), unit: "t/s",
      sub: decoding ? t("sub.decode.now") : last.value ? t("sub.decode.last") : t("sub.decode"),
      series: h.value.tok_s, dual: { value: prefill == null ? null : fmt(prefill), unit: "t/s",
        sub: live.value.state === "reading" ? t("sub.prefill.now") : decoding ? t("sub.prefill.this") : last.value ? t("sub.prefill.last") : t("sub.prefill"),
        series: h.value.prefill_tok_s_mean } },
    { key: "gpu", label: t("metric.gpu"), icon: "gpu", value: w.gpu_util == null ? null : fmt(w.gpu_util), unit: "%",
      sub: multiGpu.value ? perGpu((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) : s.gpu_name || "",
      series: h.value.gpu_util, max: 100 },
    { key: "vram", label: t("metric.vram"), icon: "layers", value: w.gpu_mem_used == null ? null : gb(w.gpu_mem_used),
      unit: w.gpu_mem_total ? `/ ${gb(w.gpu_mem_total, 0)} GB` : "GB",
      sub: multiGpu.value ? perGpu((g) => (g.mem_used == null ? "–" : `${gb(g.mem_used)} GB`))
                          : e.expert_slots ? t("sub.experts.cached", { n: fmt(e.expert_slots) }) : "",
      series: h.value.gpu_mem_used, max: w.gpu_mem_total },
    { key: "temp", label: t("metric.temp"), icon: "thermometer", value: w.gpu_temp == null ? null : fmt(w.gpu_temp), unit: "°C",
      sub: multiGpu.value ? perGpu((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)) : "",
      series: h.value.gpu_temp, max: 90, tone: "warn" },
    { key: "power", label: t("metric.power"), icon: "bolt", value: w.gpu_power == null ? null : fmt(w.gpu_power), unit: "W",
      sub: w.gpu_power_limit ? t("sub.gpu.of", { n: fmt(w.gpu_power_limit) }) : "", series: h.value.gpu_power, max: w.gpu_power_limit },
    { key: "pcie", label: t("metric.pcie"), icon: "link", value: gen ? `Gen${gen}` : null, unit: w.gpu_pcie_width ? `x${w.gpu_pcie_width}` : "",
      sub: w.gpu_pcie_rx_mb == null ? "" : `to GPU ${fmt(w.gpu_pcie_rx_mb, w.gpu_pcie_rx_mb < 10 ? 1 : 0)} MB/s` +
        (w.gpu_pcie_gen && gen && w.gpu_pcie_gen < gen ? ` · idle Gen${w.gpu_pcie_gen}` : ""),
      series: h.value.gpu_pcie_rx_mb, tone: "info" },
    { key: "cpu", label: t("metric.cpu"), icon: "cpu", value: w.cpu == null ? null : fmt(w.cpu), unit: "%",
      sub: s.threads ? (s.cores ? t("sub.cores", { cores: s.cores, threads: s.threads }) : t("sub.threads", { n: s.threads })) : "",
      series: h.value.cpu, max: 100 },
    w.disk_read_mb == null
      ? { key: "disk", label: t("metric.disk"), icon: "disk", value: null, unit: "",
          sub: s.psutil ? "" : t("sub.needs.psutil"), series: h.value.disk_read_mb, tone: "info" }
      : (() => {
          const big = w.disk_read_mb >= 1000;
          return { key: "disk", label: t("metric.disk"), icon: "disk",
                   value: big ? fmt(w.disk_read_mb / 1024, 2) : fmt(w.disk_read_mb, w.disk_read_mb < 10 ? 1 : 0),
                   unit: big ? "GB/s" : "MB/s",
                   sub: w.disk_write_mb == null ? "" : t("sub.disk.write", { n: fmt(w.disk_write_mb, 1) }),
                   series: h.value.disk_read_mb, tone: "info" };
        })(),
  ];
});

// ---------------------------------------------------------------- 上下文占用
const ctx = computed(() => eng.value.max_context || 0);
const ctxUsed = computed(() => {
  if (live.value.state !== "idle") return (live.value.prompt_tokens || 0) + (live.value.generated || 0);
  if (last.value) return (last.value.prompt_tokens || 0) + (last.value.output_tokens || 0);
  return 0;
});
const ctxFrac = computed(() => (ctx.value ? Math.min(1, ctxUsed.value / ctx.value) : 0));
const expertBytes = computed(() => (eng.value.expert_cache_mib || 0) * 1048576);
const ramPct = computed(() => (hw.value.ram_total ? (100 * hw.value.ram_used) / hw.value.ram_total : 0));
const tempPct = computed(() => (hw.value.gpu_temp == null ? 0 : Math.min(100, hw.value.gpu_temp)));

// ---------------------------------------------------------------- 请求表（引擎自己的那份；有并发数据时用代理那份）
// 引擎自己的请求表：和并发表一样分页。原先是用「显示全部」按钮一刀切，
// 条数一多就变成一堵墙；现在保留那个按钮（它决定向引擎要多少条），显示交给分页。
const kept = computed(() => (m.value.requests_kept == null ? requests.value.length : m.value.requests_kept));
const FINISH = { stop: ["", "req.badge.done"], length: ["", "req.badge.maxtokens"], cancel: ["st-badge--queued", "req.badge.stopped"],
                 disconnect: ["st-badge--queued", "req.badge.closed"], error: ["st-badge--error", "req.badge.error"] };
const finishOf = (f) => FINISH[f] || ["", null];
const hitOf = (r) => (r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%`);
const reqTime = (r) => new Date(r.time * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const totalsText = computed(() => {
  const tt = m.value.totals;
  if (!tt || !tt.requests) return "";
  const since = new Date(tt.since * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" });
  const read = tt.prompt_tokens - tt.reused;
  const pSpeed = tt.prompt_ms > 0 && read > 0 ? ` at ${fmt(read / (tt.prompt_ms / 1000))} tok/s` : "";
  const oSpeed = tt.decode_ms > 0 && tt.output_tokens > 0 ? ` at ${fmt(tt.output_tokens / (tt.decode_ms / 1000), 1)} tok/s` : "";
  return t("req.since", { since, requests: fmt(tt.requests), read: fmt(read), pSpeed, reused: fmt(tt.reused), out: fmt(tt.output_tokens), oSpeed });
});

// ---------------------------------------------------------------- MCP
const mcpServers = computed(() => app.mcp.servers || []);
const MCP_STATE = { ready: ["st-badge--generating", "mcp.state.ready"], starting: ["st-badge--reading", "mcp.state.starting"],
                    failed: ["st-badge--error", "mcp.state.failed"], stopped: ["st-badge--queued", "mcp.state.stopped"],
                    idle: ["", "mcp.state.idle"] };
const mcpReady = computed(() => mcpServers.value.filter((s) => s.status === "ready" || s.status === "stopped"));
</script>

<template>
  <section class="view view--monitor">
    <div class="monitor">
      <!-- ===================== 并发（代理侧） ===================== -->
      <template v-if="conc">
        <!-- 多路：汇总数字 + 各通道状态 + 两张趋势图（速度 / 在途）。
             这里原来是「每条通道一张卡」，换成了折线图 —— 卡只能告诉你此刻的瞬时值，
             趋势（谁在掉、什么时候掉的）得看线。通道的身份在下面的图例行里，一眼对得上颜色。 -->
        <div class="st-card conc-head">
          <div>
            <span class="card-title">{{ t("conc.title") }}</span>
            <span class="muted small conc-head__sub">{{ t("conc.sub") }}</span>
          </div>
          <span class="st-badge" :class="agg.lanes_up === agg.lanes ? 'st-badge--generating' : 'st-badge--queued'">
            {{ t("conc.lanes.up", { up: agg.lanes_up, all: agg.lanes }) }}</span>
        </div>

        <div class="st-card conc-sum">
          <div class="conc-nums">
            <div><span>{{ t("conc.inflight") }}</span><b>{{ agg.in_flight || 0 }}</b></div>
            <div><span>{{ t("mon.badge.generating") }}</span><b>{{ agg.generating || 0 }}</b></div>
            <div><span>{{ t("conc.agg.speed") }}</span><b>{{ fmt(agg.tok_s, 1) }}</b></div>
            <div><span>{{ t("conc.th.out") }}</span><b>{{ kfmt(agg.est_tokens_out || 0) }}</b></div>
          </div>
        </div>

        <!-- 图例（同时也是通道状态行）：色块 = 折线颜色，右边是此刻的模型/槽位/GPU/显存 -->
        <ul class="lane-key">
          <li v-for="l in laneList" :key="l.url" class="lane-key__row">
            <span class="lane-key__swatch" :style="{ background: l.color }"></span>
            <span class="lane-key__name">{{ l.label }}</span>
            <span class="st-badge" :class="laneBadge(liveLaneOf(l.url))">{{ laneStateText(liveLaneOf(l.url)) }}</span>
            <span class="lane-key__model muted small">{{ liveLaneOf(l.url).model || "–" }}</span>
            <span class="lane-key__spacer"></span>
            <span class="lane-key__now">{{ t("conc.th.speed") }} <b>{{ speedNow(l) }}</b></span>
            <span class="lane-key__meta muted small">
              {{ t("conc.lane.slots") }} {{ liveLaneOf(l.url).in_flight || 0 }}/{{ liveLaneOf(l.url).serving_slots == null ? "–" : liveLaneOf(l.url).serving_slots }}
              · GPU {{ (liveLaneOf(l.url).gpu || {}).util_pct == null ? "–" : fmt((liveLaneOf(l.url).gpu || {}).util_pct) }}%
              · {{ vramText(liveLaneOf(l.url)) }}
              · {{ uptime(liveLaneOf(l.url).uptime_s) }}</span>
          </li>
        </ul>

        <div class="conc-charts">
          <div class="st-card chart-card">
            <div class="req-head"><span class="card-title">{{ t("conc.chart.speed") }}</span>
              <span class="muted small">{{ t("conc.chart.window", { span: chartSpan }) }}</span></div>
            <LineChart v-if="hasChartData" :series="speedSeries" :times="chartTimes" unit=" t/s" :height="136" />
            <p v-else class="muted small chart-card__wait">{{ t("conc.chart.wait") }}</p>
          </div>
          <div class="st-card chart-card">
            <div class="req-head"><span class="card-title">{{ t("conc.chart.inflight") }}</span>
              <span class="muted small">{{ t("conc.lane.slots") }}</span></div>
            <LineChart v-if="hasChartData" :series="inflightSeries" :times="chartTimes" :height="136"
                       :format="(v) => fmt(v)" />
            <p v-else class="muted small chart-card__wait">{{ t("conc.chart.wait") }}</p>
          </div>
        </div>

        <!-- 在途 + 最近结束（分页） -->
        <div class="st-card conc-req">
          <div class="req-head">
            <span class="card-title">{{ t("conc.inflight") }}</span>
            <span class="muted small">{{ t("conc.est") }} · {{ agg.in_flight || 0 }} {{ t("conc.th.inflight") }}<template
              v-if="(conc.recent || []).length"> · {{ t("conc.recent") }} {{ (conc.recent || []).length }}</template></span>
          </div>
          <div class="table-wrap">
            <table class="st-table">
              <thead><tr>
                <th>{{ t("conc.th.time") }}</th><th v-if="multi">{{ t("conc.th.lane") }}</th>
                <th>{{ t("conc.th.state") }}</th><th>{{ t("conc.th.model") }}</th>
                <th class="num">{{ t("conc.th.elapsed") }}</th><th class="num">{{ t("conc.th.ttft") }}</th>
                <th class="num">{{ t("conc.th.out") }}</th><th class="num">{{ t("conc.th.speed") }}</th>
              </tr></thead>
              <tbody>
                <tr v-if="!concSlice.length"><td :colspan="multi ? 8 : 7" class="muted">{{ t("conc.none") }}</td></tr>
                <tr v-for="(r, i) in concSlice" :key="`${r.id}-${i}`">
                  <td>{{ clock(r.started_at) }}</td>
                  <td v-if="multi">{{ r.lane_label }}</td>
                  <td><span class="st-badge" :class="STATE_BADGE[r.state] || ''">{{ STATE_KEY[r.state] ? t(STATE_KEY[r.state]) : r.state }}</span></td>
                  <td class="muted small">{{ r.model || "–" }}</td>
                  <td class="num">{{ secs(r.elapsed_s) }}</td>
                  <td class="num">{{ r.ttft_s == null ? "–" : secs(r.ttft_s) }}</td>
                  <td class="num">{{ r.est_tokens ? kfmt(r.est_tokens) : "–" }}</td>
                  <td class="num">{{ fmt(r.tok_s, 1) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <Pager :page="concPage" :per-page="PAGE" :total="rows.length" @update:page="concPage = $event" />
        </div>

        <!-- 网关自身的状态 -->
        <div class="st-card conc-proxy">
          <div class="req-head"><span class="card-title">{{ t("conc.proxy") }}</span>
            <span class="muted small">{{ t("conc.proxy.uptime") }} {{ uptime(proxyInfo.uptime_s) }}</span></div>
          <div class="conc-nums conc-nums--proxy">
            <div><span>{{ t("conc.proxy.sessions") }}</span><b>{{ proxyInfo.sessions == null ? "–" : fmt(proxyInfo.sessions) }}</b></div>
            <div><span>{{ t("conc.proxy.embed") }}</span><b>{{ proxyInfo.embed_cache == null ? "–" : fmt(proxyInfo.embed_cache) }}</b></div>
            <div><span>{{ t("conc.proxy.queue") }}</span><b>{{ proxyInfo.embed_queue == null ? "–" : fmt(proxyInfo.embed_queue) }}</b></div>
            <div><span>{{ t("conc.ctr.passthrough") }}</span><b>{{ fmt((proxyInfo.counters || {}).passthrough) }}</b></div>
            <div><span>{{ t("conc.ctr.assembled") }}</span><b>{{ fmt((proxyInfo.counters || {}).assembled) }}</b></div>
            <div><span>{{ t("conc.ctr.degraded") }}</span><b>{{ fmt((proxyInfo.counters || {}).degraded) }}</b></div>
            <div><span>{{ t("conc.ctr.rebuilds") }}</span><b>{{ fmt((proxyInfo.counters || {}).block_rebuilds) }}</b></div>
            <div><span>{{ t("conc.ctr.retries") }}</span><b>{{ fmt((proxyInfo.counters || {}).overfit_retries) }}</b></div>
          </div>
        </div>
      </template>

      <!-- ===================== 单引擎仪表盘（原样保留） ===================== -->
      <div class="st-card state-card">
        <div class="state-card__head">
          <span class="card-title">{{ t("mon.model.state") }}<template v-if="metricsLaneLabel">
            <span class="muted small"> · {{ metricsLaneLabel }}</span></template></span>
          <span class="badges">
            <span class="st-badge" :class="{ on: stateOn === 'idle' }" data-s="idle">{{ t("mon.badge.idle") }}</span>
            <span class="st-badge st-badge--reading" :class="{ on: stateOn === 'reading' }" data-s="reading">{{ t("mon.badge.reading") }}</span>
            <span class="st-badge st-badge--generating" :class="{ on: stateOn === 'generating' }" data-s="generating">{{ t("mon.badge.generating") }}</span>
            <span class="st-badge st-badge--queued" :class="{ on: stateOn === 'queued' }" data-s="queued">{{ t("mon.badge.queued") }}</span>
            <span class="st-badge st-badge--error" :class="{ on: stateOn === 'error' }" data-s="error">{{ t("mon.badge.error") }}</span>
          </span>
        </div>
        <div class="state-card__row"><span>{{ stateLabel }}</span><span class="muted">{{ stateDetail }}</span></div>
        <div class="st-progress" :data-tone="stateTone || null"><div class="st-progress__bar" :style="{ width: statePct + '%' }"></div></div>
      </div>

      <div class="metrics">
        <div v-for="c in cards" :key="c.key" class="st-card metric-card">
          <div class="st-metric">
            <span class="st-metric__label"><Icon :name="c.icon" cls="st-icon st-icon--sm" />{{ c.label }}</span>
            <template v-if="c.dual">
              <div class="speed-values">
                <div><span class="st-metric__value">{{ c.value == null ? "–" : c.value }}</span>
                  <span class="st-metric__sub">{{ c.sub }}</span></div>
                <div class="speed-prefill"><span class="st-metric__value">{{ c.dual.value == null ? "–" : c.dual.value }}</span>
                  <span class="st-metric__sub">{{ c.dual.sub }}</span></div>
              </div>
            </template>
            <template v-else>
              <span class="st-metric__value">{{ c.value == null ? "–" : c.value }}<small v-if="c.unit">{{ c.unit }}</small></span>
              <span class="st-metric__sub">{{ c.sub }}</span>
            </template>
            <SparkLine :values="c.series" :max="c.max || 0" :tone="c.tone || ''" />
          </div>
        </div>
      </div>

      <div class="monitor-row">
        <div class="st-card ctx-card">
          <span class="card-title">{{ t("ctx.title") }}</span>
          <div class="ctx-gauge">
            <svg class="st-gauge" viewBox="0 0 120 120" aria-hidden="true">
              <circle class="st-gauge__track" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round"
                      stroke-dasharray="235.6 314.2" transform="rotate(135 60 60)" />
              <circle class="st-gauge__fill" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round"
                      :stroke-dasharray="`${(235.6 * ctxFrac).toFixed(1)} 314.2`" :style="{ opacity: 235.6 * ctxFrac >= 3 ? 1 : 0 }"
                      transform="rotate(135 60 60)" />
            </svg>
            <div class="ctx-gauge__label"><span class="ctx-gauge__pct">{{ Math.round(ctxFrac * 100) }}%</span>
              <span class="muted">{{ ctx ? `${kfmt(ctxUsed)} / ${ctxfmt(ctx)}` : "–" }}</span></div>
          </div>
          <div class="bar-row"><span>{{ t("ctx.experts") }}</span>
            <span class="muted">{{ eng.expert_slots ? `${fmt(eng.expert_slots)} · ${gb(expertBytes)} GB` : "–" }}</span></div>
          <div class="st-progress"><div class="st-progress__bar"
            :style="{ width: hw.gpu_mem_total ? Math.min(100, (100 * expertBytes) / hw.gpu_mem_total) + '%' : '0%' }"></div></div>
          <div class="bar-row"><span>{{ t("ctx.ram") }}</span>
            <span class="muted">{{ hw.ram_total ? `${gb(hw.ram_used)} / ${gb(hw.ram_total, 0)} GB` : "–" }}</span></div>
          <div class="st-progress" :data-tone="ramPct > 92 ? 'danger' : null"><div class="st-progress__bar" :style="{ width: ramPct + '%' }"></div></div>
          <div class="bar-row"><span>{{ t("ctx.temp") }}</span>
            <span class="muted">{{ hw.gpu_temp == null ? "–" : `${fmt(hw.gpu_temp)} °C` }}</span></div>
          <div class="st-progress" data-tone="warn"><div class="st-progress__bar" :style="{ width: tempPct + '%' }"></div></div>
        </div>

        <!-- 有并发数据时请求表在上面（跨两条通道）；没有时保留引擎自己这张 -->
        <div v-if="!conc" class="st-card req-card">
          <div class="req-head"><span class="card-title">{{ t("req.title") }}</span>
            <button v-if="kept > 12" class="st-btn st-btn--secondary" @click="app.reqShowAll = !app.reqShowAll">
              {{ app.reqShowAll ? t("req.showfewer") : t("common.loadmore", { n: kept }) }}</button></div>
          <div class="table-wrap" :class="{ all: app.reqShowAll }">
            <table class="st-table">
              <thead><tr><th>{{ t("req.th.time") }}</th><th>{{ t("req.th.status") }}</th><th class="num">{{ t("req.th.prompt") }}</th>
                <th class="num">{{ t("req.th.reused") }}</th><th class="num">{{ t("req.th.output") }}</th>
                <th class="num">{{ t("req.th.speed") }}</th><th class="num" :title="t('req.hit.title')">{{ t("req.th.hit") }}</th>
                <th class="num">{{ t("req.th.duration") }}</th></tr></thead>
              <tbody>
                <tr v-if="!reqSlice.length"><td colspan="8" class="muted">{{ t("req.none") }}</td></tr>
                <tr v-for="(r, i) in reqSlice" :key="i">
                  <td>{{ reqTime(r) }}</td>
                  <td><span class="st-badge" :class="finishOf(r.finish)[0]">{{ finishOf(r.finish)[1] ? t(finishOf(r.finish)[1]) : r.finish }}</span>
                    <span v-if="r.projection != null" class="st-badge" :class="{ 'st-badge--reading': r.projection }"
                          :title="r.projection ? t('req.esp.on') : t('req.esp.off')">{{ r.projection ? t("req.esp") : t("req.stock") }}</span></td>
                  <td class="num">{{ fmt(r.prompt_tokens) }}</td>
                  <td class="num">{{ fmt(r.reused) }}</td>
                  <td class="num">{{ fmt(r.output_tokens) }}</td>
                  <td class="num">{{ fmt(r.decode_tok_s, 1) }}</td>
                  <td class="num">{{ hitOf(r) }}</td>
                  <td class="num">{{ fmt(r.duration_s, 1) }} s</td>
                </tr>
              </tbody>
            </table>
          </div>
          <Pager :page="reqPage" :per-page="REQ_PER" :total="requests.length" @update:page="reqPage = $event" />
          <p class="muted req-totals">{{ totalsText }}</p>
        </div>
      </div>

      <div v-if="mcpServers.length" class="st-card mcp-card">
        <div class="req-head"><span class="card-title">{{ t("mcp.title") }}</span>
          <span class="muted small">{{ t("mcp.connected", { tools: fmt(app.mcp.tools), ready: mcpReady.length, all: mcpServers.length }) }}</span></div>
        <div class="mcp-list">
          <div v-for="s in mcpServers" :key="s.name" class="mcp-server">
            <div class="mcp-server__head">
              <span class="st-badge" :class="(MCP_STATE[s.status] || ['', ''])[0]">{{ MCP_STATE[s.status] ? t(MCP_STATE[s.status][1]) : s.status }}</span>
              <strong>{{ s.name }}</strong>
              <span class="muted small">{{ s.transport }} · {{ t("mcp.tools", { n: fmt(s.tools.length) }) }}<template
                v-if="s.info && s.info.name"> · {{ s.info.name }}<template v-if="s.info.version"> {{ s.info.version }}</template></template></span>
            </div>
            <div v-if="s.error" class="msg-error">{{ s.error }}</div>
            <div v-if="s.tools.length" class="mcp-server__tools">
              <span v-for="tool in s.tools" :key="tool.tool" class="chip" :title="tool.description || ''">{{ tool.tool }}</span>
            </div>
          </div>
        </div>
        <p class="muted small mcp-note">{{ t("mcp.note") }}</p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.conc-head { display: flex; align-items: center; justify-content: space-between; gap: var(--st-s-4); }
.conc-head__sub { margin-left: var(--st-s-3); }
.conc-nums { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--st-s-3); margin: var(--st-s-3) 0; }
.conc-nums > div { background: var(--st-bg); border-radius: 8px; padding: 7px 10px; }
.conc-nums span { display: block; font-size: var(--st-fs-xs); color: var(--st-ink-muted); }
.conc-nums b { font-weight: 500; font-variant-numeric: tabular-nums; }
.conc-nums--proxy { grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); }
.conc-sum { padding-bottom: var(--st-s-2); }
.conc-sum .conc-nums { margin-bottom: 0; }

/* 通道图例：一行一条通道，色块与折线颜色一一对应。
   它同时承担「图例」和「通道状态」两个职责 —— 折线图右侧不重复标名字，省得挤在一起。 */
.lane-key { list-style: none; margin: 0; padding: 0; }
.lane-key__row { display: flex; align-items: center; gap: var(--st-s-3); padding: 7px 0;
                 border-bottom: 1px solid var(--st-line-soft); }
.lane-key__row:last-child { border-bottom: 0; }
.lane-key__swatch { flex: none; width: 12px; height: 3px; border-radius: 2px; }
.lane-key__name { min-width: 56px; font-size: var(--st-fs-sm); font-weight: var(--st-fw-medium); color: var(--st-ink); }
.lane-key__model { flex: 0 1 220px; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.lane-key__spacer { flex: 1; }
.lane-key__now { font-size: var(--st-fs-xs); color: var(--st-ink-muted); white-space: nowrap; }
.lane-key__now b { color: var(--st-ink); font-variant-numeric: tabular-nums; }
.lane-key__meta { white-space: nowrap; font-variant-numeric: tabular-nums; }

/* 两张趋势图并排：速度和在途是两套量纲，各自一根 y 轴 —— 绝不叠成双轴 */
.conc-charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: var(--st-s-4); }
.chart-card__wait { margin: var(--st-s-6) 0; text-align: center; }
@media (max-width: 900px) {
  /* 槽位占用 / GPU 利用率是这条通道「忙不忙」的关键数字，**不藏**，让它换行排到第二行去。
     （原来在这里直接 display:none 掉，手机上就只剩一个速率了。） */
  .lane-key__row { flex-wrap: wrap; row-gap: 2px; }
  .lane-key__model { flex-basis: 120px; }
}
/* 手机上：四格汇总数字改两列（390px 下四格每格只剩 80px，数字都挤在一起）；
   通道图例那一行也让它换行排，别把模型名压没。 */
@media (max-width: 720px) {
  .conc-nums { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .lane-key__row { flex-wrap: wrap; row-gap: 2px; }
  .lane-key__model { flex: 1 1 100%; order: 9; padding-left: 22px; }
  .lane-key__spacer { display: none; }
}
</style>
