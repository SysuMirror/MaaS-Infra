<script setup>
import { computed } from "vue";
import { fmtNum, store } from "../stores/console";
import LineChart from "../components/LineChart.vue";

const gw = computed(() => store.overview?.gateway || {});
const llm = computed(() => store.overview?.llm_live || {});
const conc = computed(() => llm.value.concurrency || {});
const lt = computed(() => llm.value.last_timings || {});
const series = computed(() => store.timeseries?.series || []);
const models = computed(() => store.timeseries?.analytics?.models || []);

const kvIn = computed(() => conc.value.kv_inflight_tokens ?? 0);
const kvBud = computed(() => conc.value.kv_budget_tokens ?? 2880000);
const kvPct = computed(() => Math.min(100, Math.round((kvIn.value * 100) / Math.max(1, kvBud.value))));
const kvTone = computed(() => (kvPct.value > 85 ? "bad" : kvPct.value > 60 ? "warn" : "ok"));

const kpis = computed(() => {
  const cnt = gw.value.counters || {};
  const conn = gw.value.connections || {};
  const sc = gw.value.static_cache || {};
  return [
    { k: "活跃连接", v: `${conn.active ?? 0} / ${conn.max ?? 256}`, f: `拒绝 ${conn.rejected ?? 0}` },
    { k: "累计请求", v: `${cnt.requests ?? 0}`, f: `断流 ${cnt.client_disconnects ?? 0} · 降级 ${cnt.degraded ?? 0}` },
    { k: "限流 429/503/413", v: `${cnt.rate_limited_429 ?? 0}/${cnt.inflight_503_rejects ?? 0}/${cnt.body_413_rejects ?? 0}`, f: `长文队满 ${cnt.long_queue_rejects ?? 0}` },
    { k: "静态缓存", v: `${sc.hits ?? 0} hits`, f: `${((sc.bytes || 0) / 1048576).toFixed(1)} MB` },
  ];
});

const tpLines = [
  { label: "Decode tok/s", get: (p) => p.decode_tok_s ?? 0, color: "#7c3aed", fill: "rgba(124,58,237,.10)", axis: "left" },
  { label: "活跃连接", get: (p) => p.gw_active_conns ?? 0, color: "#0891b2", axis: "right", dashed: true },
];
</script>

<template>
  <div>
    <div class="grid g-4">
      <div v-for="c in kpis" :key="c.k" class="kpi">
        <div class="kpi-label">{{ c.k }}</div>
        <div class="kpi-val">{{ c.v }}</div>
        <div class="kpi-foot mono">{{ c.f }}</div>
      </div>
    </div>

    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>Strata 批槽与 Host KV 配额</h2>
          <span class="badge" :class="llm.vision?.available ? 'ok' : 'warn'">
            {{ llm.vision?.available ? "Vision 在线" : "Vision 离线" }}
          </span>
        </div>
        <div class="muted mono">
          KV {{ kvIn.toLocaleString() }} / {{ kvBud.toLocaleString() }} tok ({{ kvPct }}%) · 排队 {{ conc.kv_queued ?? 0 }} · 等锁 {{ conc.waiting ?? 0 }}
        </div>
        <div class="bar"><div class="bar-fill" :class="kvTone" :style="{ width: kvPct + '%' }"></div></div>

        <div class="slot-grid" style="margin-top:10px">
          <div v-for="s in conc.slots || []" :key="s.id" class="slot-tile" :class="{ busy: s.busy || s.is_processing }">
            <div class="slot-top">
              <span>Slot {{ s.id }}</span>
              <span class="badge" :class="s.busy || s.is_processing ? 'ok' : ''">{{ s.busy || s.is_processing ? "运行中" : "空闲" }}</span>
            </div>
            <div class="slot-meta mono">{{ s.busy || s.is_processing ? `${s.elapsed_s ?? "-"}s` : "就绪" }}</div>
          </div>
        </div>

        <div v-if="lt.predicted_per_second" class="muted mono" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--st-line-soft)">
          最近完成：Prefill {{ lt.prompt_n }} tok ({{ (lt.prompt_per_second || 0).toFixed(0) }} t/s) · Decode {{ lt.predicted_n }} tok ({{ (lt.predicted_per_second || 0).toFixed(1) }} t/s) · MTP {{ lt.draft_n_accepted }}/{{ lt.draft_n }}
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>实时解码速度与活跃连接</h2>
          <div class="chart-legend">
            <span><i style="background:#7c3aed"></i>Decode t/s (左)</span>
            <span><i style="background:#0891b2"></i>活跃连接 (右)</span>
          </div>
        </div>
        <LineChart :series="series" :lines="tpLines" dual-axis />

        <div style="margin-top:14px">
          <div class="card-h" style="margin-bottom:8px"><h2>24h 模型分布</h2></div>
          <div class="tbl-wrap">
            <table>
              <thead><tr><th>模型</th><th>请求数</th><th>Tokens</th><th>平均速度</th></tr></thead>
              <tbody>
                <tr v-for="m in models" :key="m.model">
                  <td class="mono"><b>{{ m.model }}</b></td>
                  <td class="mono">{{ m.requests }}</td>
                  <td class="mono">{{ fmtNum(m.tokens) }}</td>
                  <td class="mono">{{ m.avg_tok_s ? `${m.avg_tok_s} t/s` : "-" }}</td>
                </tr>
                <tr v-if="!models.length"><td colspan="4" class="muted">暂无数据</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.slot-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
@media (max-width: 760px) { .slot-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.slot-tile { padding: 10px 12px; border-radius: 9px; border: 1px solid var(--st-line-soft); background: var(--st-bg); }
.slot-tile.busy { border-color: rgba(14, 159, 110, .45); background: var(--ok-tint); }
.slot-top { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; font-weight: 600; }
.slot-meta { font-size: 11.5px; color: var(--st-ink-muted); margin-top: 4px; }
</style>
