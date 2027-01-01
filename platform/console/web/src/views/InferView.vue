<script setup>
import { computed, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import { fmtMs, fmtNum, openRequestDrawer, store } from "../stores/console";
import LineChart from "../components/LineChart.vue";
import HourlyChart from "../components/HourlyChart.vue";
import BarBreakdown from "../components/BarBreakdown.vue";
import DonutChart from "../components/DonutChart.vue";
import GlassSelect from "../components/ui/GlassSelect.vue";
import GlassInput from "../components/ui/GlassInput.vue";
import GlassSwitch from "../components/ui/GlassSwitch.vue";
import GlassSegmented from "../components/ui/GlassSegmented.vue";
import { renderMarkdown } from "../utils/markdown";

const rangeOptions = [
  { value: "1h", label: "1h" },
  { value: "6h", label: "6h" },
  { value: "24h", label: "24h" },
  { value: "7d", label: "7d" },
];

const range = ref("24h");
const analytics = ref(null);
const loadingAnalytics = ref(false);

const reqQ = ref("");
const reqModel = ref("");
const reqErrorsOnly = ref(false);
const reqOffset = ref(0);
const reqLimit = 30;
const reqData = ref({ total: 0, items: [], models: [] });
const loadingReqs = ref(false);
const benchmarks = ref([]);
const selectedBench = ref("");
const benchPayload = ref(null);
const showRawBench = ref(false);

const series = computed(() => store.timeseries?.series || []);
const conc = computed(() => store.overview?.llm_live?.concurrency || {});
const slots = computed(() => conc.value.slots || []);
const summary = computed(() => analytics.value?.summary || {});

const modelOptions = computed(() => [
  { value: "", label: "全部模型" },
  ...(reqData.value.models || []).map((m) => ({ value: m, label: m })),
]);

const benchOptions = computed(() =>
  (benchmarks.value || []).map((b) => ({ value: b.name, label: `${b.name} (${b.size_kb} KB)` }))
);

const perfLines = [
  { label: "解码 t/s", get: (p) => p.decode_tok_s || 0, color: "#7c3aed", fill: "rgba(124,58,237,.10)", unit: " t/s" },
  { label: "KV %", get: (p) => p.kv_pct || 0, color: "#0e9f6e", axis: "right", unit: "%" },
  { label: "并发", get: (p) => p.llm_inflight || 0, color: "#1a7cf8", axis: "right", dash: "4,3", unit: "" },
];

async function loadAnalytics(rng = range.value) {
  range.value = rng;
  loadingAnalytics.value = true;
  const r = await infraApi.inferAnalytics(rng);
  loadingAnalytics.value = false;
  if (r.ok) analytics.value = r.data;
}

async function loadRequests(resetPage = false) {
  if (resetPage) reqOffset.value = 0;
  loadingReqs.value = true;
  const r = await infraApi.inferRequests({
    q: reqQ.value.trim(),
    model: reqModel.value,
    errors_only: reqErrorsOnly.value,
    limit: reqLimit,
    offset: reqOffset.value,
  });
  loadingReqs.value = false;
  if (r.ok) reqData.value = r.data;
}

function nextPage() {
  if (reqOffset.value + reqLimit < reqData.value.total) {
    reqOffset.value += reqLimit;
    loadRequests(false);
  }
}

function prevPage() {
  if (reqOffset.value > 0) {
    reqOffset.value = Math.max(0, reqOffset.value - reqLimit);
    loadRequests(false);
  }
}

async function loadBenchmarks() {
  const r = await infraApi.benchmarks();
  if (r.ok) {
    benchmarks.value = r.data || [];
    if (benchmarks.value.length && !selectedBench.value) openBench(benchmarks.value[0].name);
  }
}

async function openBench(name) {
  selectedBench.value = name;
  const r = await infraApi.readBenchmark(name);
  if (r.ok) benchPayload.value = r.data?.data ?? r.data;
}

const benchChart = computed(() => {
  const d = benchPayload.value;
  if (!d || typeof d !== "object") return { items: [], unit: "", title: "" };
  if (Array.isArray(d.stages)) {
    return {
      title: "并发总吞吐 (tok/s)",
      unit: " tok/s",
      items: d.stages.map((s) => ({ label: `N=${s.concurrency} (${s.avg_ms}ms)`, count: s.agg_tps || 0 })),
    };
  }
  if (Array.isArray(d.V1_resolution_sweep)) {
    return {
      title: "分辨率冷启动首字延迟 (ms)",
      unit: " ms",
      items: d.V1_resolution_sweep.map((x) => ({
        label: `${x.res || x.label} (${x.cold?.prompt_tokens ?? "-"} tok · 热缓存 ${Math.round(x.warm_cache?.ttft_ms ?? 0)}ms)`,
        count: Math.round(x.cold?.ttft_ms ?? x.cold?.total_ms ?? 0),
      })),
    };
  }
  return { items: [], unit: "", title: "" };
});

onMounted(() => {
  loadAnalytics("24h");
  loadRequests(true);
  loadBenchmarks();
});
</script>

<template>
  <div data-view="infer" :data-loading="String(loadingAnalytics || loadingReqs)" :aria-busy="loadingAnalytics || loadingReqs">
    <h1 class="sr-only">推理延迟与请求分析</h1>
    <!-- Range Header & Percentile Strip -->
    <section class="card" aria-label="推理延迟与吞吐统计" data-testid="infer-summary">
      <div class="card-h">
        <h2>推理延迟与吞吐统计</h2>
        <div class="btn-row">
          <GlassSegmented aria-label="统计时间窗口" data-testid="infer-range" :model-value="range" :options="rangeOptions" @change="loadAnalytics" />
          <button type="button" class="btn sm" data-testid="infer-refresh" :disabled="loadingAnalytics" @click="loadAnalytics(range)">刷新</button>
        </div>
      </div>

      <div class="grid g-6">
        <div class="gm">
          <span>请求数 / 成功率</span>
          <strong class="mono">{{ fmtNum(summary.requests) }} <small class="c-ok">{{ summary.success_rate_pct ?? "-" }}%</small></strong>
        </div>
        <div class="gm">
          <span>TTFT P50 / P95</span>
          <strong class="mono">{{ fmtMs(summary.p50_ttft_ms) }} / {{ fmtMs(summary.p95_ttft_ms) }}</strong>
        </div>
        <div class="gm">
          <span>TTFT P99</span>
          <strong class="mono">{{ fmtMs(summary.p99_ttft_ms) }}</strong>
        </div>
        <div class="gm">
          <span>解码 P50 / P95</span>
          <strong class="mono">{{ summary.p50_decode_tps ?? "-" }} / {{ summary.p95_decode_tps ?? "-" }} <small>t/s</small></strong>
        </div>
        <div class="gm">
          <span>KV 前缀缓存命中</span>
          <strong class="mono">{{ summary.prefix_hit_pct ?? 0 }}%</strong>
        </div>
        <div class="gm">
          <span>思考 / 工具 / RAG</span>
          <strong class="mono">{{ fmtNum(summary.reasoning_requests) }} / {{ fmtNum(summary.tool_call_requests) }} / {{ fmtNum(summary.rag_requests) }}</strong>
        </div>
      </div>
    </section>

    <!-- Trend + Real-time Speed -->
    <section class="grid g-2 sec-gap" aria-label="请求与性能趋势" data-testid="infer-trends">
      <div class="card">
        <div class="card-h">
          <h2>{{ range }} 请求与错误趋势</h2>
          <span class="mono muted" style="font-size:12px">总 Tokens {{ fmtNum(summary.total_tokens) }}</span>
        </div>
        <HourlyChart :hourly="analytics?.buckets || []" :height="180" />
      </div>

      <div class="card">
        <div class="card-h"><h2>实时解码速度 & KV 占用（近 6 分钟）</h2></div>
        <LineChart :series="series" :lines="perfLines" :height="180" :dual-axis="true" />
      </div>
    </section>

    <!-- Histograms & Donuts -->
    <section class="grid g-4 sec-gap" aria-label="延迟与状态分布" data-testid="infer-distributions">
      <div class="card">
        <div class="card-h"><h2>首字延迟分布 (TTFT)</h2></div>
        <BarBreakdown :items="analytics?.ttft_hist || []" color="#1a7cf8" />
      </div>
      <div class="card">
        <div class="card-h"><h2>解码速度分布 (tok/s)</h2></div>
        <BarBreakdown :items="analytics?.decode_hist || []" color="#0e9f6e" />
      </div>
      <div class="card">
        <div class="card-h"><h2>结束原因占比</h2></div>
        <DonutChart :items="analytics?.by_finish || []" center-label="请求" />
      </div>
      <div class="card">
        <div class="card-h"><h2>HTTP 状态码</h2></div>
        <DonutChart :items="analytics?.by_status || []" center-label="状态" />
      </div>
    </section>

    <!-- Live 8-Slot Matrix + Model Table -->
    <section class="grid g-2 sec-gap" aria-label="并发槽与按模型统计" data-testid="infer-slots-models">
      <div class="card">
        <div class="card-h">
          <h2>实时并发槽</h2>
          <span class="pill info">
            KV {{ fmtNum(conc.kv_inflight_tokens) }} / {{ fmtNum(conc.kv_budget_tokens || 2880000) }} · 排队 {{ conc.kv_queued ?? 0 }}
          </span>
        </div>
        <div class="slots">
          <div v-for="i in 8" :key="i" class="slot" :class="{ busy: slots[i - 1]?.busy }">
            <b>#{{ i - 1 }}</b>
            <small>{{ slots[i - 1]?.busy ? (slots[i - 1].elapsed_s ? `${slots[i - 1].elapsed_s.toFixed(1)}s` : "运行") : "空闲" }}</small>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-h"><h2>按模型统计（{{ range }}）</h2></div>
        <div style="overflow:auto;max-height:190px">
          <table>
            <thead>
              <tr><th>模型</th><th>请求</th><th>Tokens</th><th>均值 TTFT</th><th>均值解码</th><th>错误</th></tr>
            </thead>
            <tbody>
              <tr v-if="!(analytics?.by_model || []).length"><td colspan="6" class="muted">暂无数据</td></tr>
              <tr v-for="m in analytics?.by_model || []" :key="m.label">
                <td class="mono">{{ m.label }}</td>
                <td class="mono">{{ fmtNum(m.count) }}</td>
                <td class="mono">{{ fmtNum(m.tokens) }}</td>
                <td class="mono">{{ fmtMs(m.avg_ttft_ms) }}</td>
                <td class="mono">{{ m.avg_decode_tps ? m.avg_decode_tps + " t/s" : "-" }}</td>
                <td><span class="pill" :class="m.errors ? 'err' : 'ok'">{{ m.errors }}</span></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- Full Searchable Request Explorer -->
    <section class="card sec-gap" aria-label="推理请求浏览器" data-testid="infer-requests">
      <div class="card-h">
        <h2>推理请求浏览器</h2>
        <div class="btn-row">
          <GlassInput
            v-if="store.isAdmin"
            v-model="reqQ"
            size="sm"
            search
            clearable
            width="210px"
            placeholder="搜 ID / 会话 / 错误 / UA…"
            @enter="loadRequests(true)"
            @clear="loadRequests(true)"
          />
          <GlassSelect
            v-model="reqModel"
            size="sm"
            min-width="148px"
            aria-label="筛选推理模型"
            data-testid="infer-model-select"
            :options="modelOptions"
            @change="loadRequests(true)"
          />
          <GlassSwitch v-model="reqErrorsOnly" danger label="仅看异常" data-testid="infer-errors-only" @change="loadRequests(true)" />
          <button type="button" class="btn sm primary" data-testid="infer-query-btn" :disabled="loadingReqs" @click="loadRequests(true)">查询</button>
        </div>
      </div>

      <div style="overflow:auto;max-height:460px">
        <table>
          <thead style="position:sticky;top:0;z-index:2;background:var(--surface)">
            <tr>
              <th>时间</th><th>模型</th><th>输入 → 输出</th><th>缓存</th><th>TTFT</th><th>总耗时</th><th>解码</th><th>结束</th><th>状态</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="!reqData.items?.length"><td colspan="9" class="muted">无匹配记录</td></tr>
            <tr
              v-for="(r, idx) in reqData.items || []"
              :key="r.id || idx"
              :class="{ clickable: store.isAdmin }"
              @click="store.isAdmin && r.id && openRequestDrawer(r.id)"
            >
              <td class="mono">{{ String(r.iso || "").slice(5, 19) }}</td>
              <td class="mono">{{ r.model || "-" }}</td>
              <td class="mono">{{ fmtNum(r.prompt_tokens) }} → {{ fmtNum(r.completion_tokens) }}</td>
              <td class="mono muted">{{ r.prompt_tokens ? Math.min(100, Math.round(((r.cached_tokens || 0) * 100) / r.prompt_tokens)) + "%" : "-" }}</td>
              <td class="mono">{{ fmtMs(r.ttft_ms) }}</td>
              <td class="mono">{{ fmtMs(r.total_ms) }}</td>
              <td class="mono">{{ r.decode_tok_s ? r.decode_tok_s.toFixed(1) + " t/s" : "-" }}</td>
              <td class="mono muted">{{ r.finish_reason || "-" }}</td>
              <td>
                <span class="pill" :class="r.http_status >= 400 || r.state === 'error' ? 'err' : 'ok'">
                  {{ r.http_status ?? r.state }}
                </span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div class="btn-row" style="justify-content:space-between;margin-top:10px">
        <span class="muted mono" style="font-size:12px">
          共 {{ fmtNum(reqData.total) }} 条 · 第 {{ reqOffset + 1 }}–{{ Math.min(reqOffset + reqLimit, reqData.total) }} 条{{ store.isAdmin ? "（点击任意行查看 54 字段详情）" : "" }}
        </span>
        <div class="btn-row">
          <button type="button" class="btn sm" data-testid="infer-prev-page" :disabled="reqOffset <= 0" @click="prevPage">上一页</button>
          <button type="button" class="btn sm" data-testid="infer-next-page" :disabled="reqOffset + reqLimit >= reqData.total" @click="nextPage">下一页</button>
        </div>
      </div>
    </section>

    <!-- Historical Benchmark Reports -->
    <section v-if="benchmarks.length" class="card sec-gap" aria-label="历史压测报告" data-testid="infer-benchmarks">
      <div class="card-h">
        <h2>历史压测报告</h2>
        <div class="btn-row">
          <GlassSelect
            size="sm"
            mono
            min-width="240px"
            aria-label="选择压测报告"
            data-testid="infer-bench-select"
            :model-value="selectedBench"
            :options="benchOptions"
            @change="openBench"
          />
          <button type="button" class="btn sm" :aria-pressed="showRawBench" @click="showRawBench = !showRawBench">{{ showRawBench ? "图表视图" : "原始 JSON" }}</button>
        </div>
      </div>
      <template v-if="!showRawBench && benchPayload?.report_markdown">
        <div class="ap-md bench-report" style="max-height:640px;overflow:auto;padding:4px 2px" v-html="renderMarkdown(benchPayload.report_markdown)"></div>
      </template>
      <template v-else-if="!showRawBench && benchChart.items.length">
        <div class="muted" style="font-size:12px;margin-bottom:8px">{{ benchChart.title }}</div>
        <BarBreakdown :items="benchChart.items" :unit="benchChart.unit" color="#7c6ae6" />
      </template>
      <pre v-else-if="benchPayload" class="logbox" style="max-height:320px">{{ JSON.stringify(benchPayload, null, 2) }}</pre>
    </section>
  </div>
</template>
