<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import GlassSelect from "../components/ui/GlassSelect.vue";
import GlassDatePicker from "../components/ui/GlassDatePicker.vue";
import DonutChart from "../components/DonutChart.vue";

const loading = ref(false);
const ledger = ref(null);
const baselinePeriods = ref([]);
const filters = ref({ period: "", from: "", to: "", model: "" });
const trendMetric = ref("completion_tokens"); // completion_tokens | total_tokens | requests
const hoverIdx = ref(-1);
const showInfo = ref(false);
const showAllModels = ref(false);
const infoWrapEl = ref(null);
const infoPopEl = ref(null);
const infoPopStyle = ref({});

const periodOptions = computed(() => [
  { value: "", label: "全部时期" },
  ...((ledger.value?.periods || []).map((p) => ({ value: p.id, label: p.label }))),
]);
const modelOptions = computed(() => [
  { value: "", label: "全部模型" },
  ...((ledger.value?.filters?.models || []).map((m) => ({ value: m, label: m }))),
]);

const grand = computed(() => ledger.value?.grand_total || {});
const summary = computed(() => ledger.value?.summary || {});
const activeFilter = computed(() => !!ledger.value?.filters?.active);
const stats = computed(() => (activeFilter.value ? summary.value : grand.value));

const periods = computed(() => ledger.value?.periods || []);
const catalogPeriods = computed(() => {
  // Keep full period stats visible in the period switcher when filtering by a single period (so users can jump across periods freely)
  const f = filters.value;
  if (baselinePeriods.value.length && f.period && !f.from && !f.to && !f.model) {
    return baselinePeriods.value;
  }
  return periods.value;
});
const primaryPeriods = computed(() => catalogPeriods.value.filter((p) => p.kind === "primary"));
const specialPeriods = computed(() => catalogPeriods.value.filter((p) => p.kind === "special"));
const ledgerMinDate = computed(() => (ledger.value?.coverage?.ledger_start || "").slice(0, 10));
const todayDateStr = computed(() => {
  const n = new Date();
  return `${n.getFullYear()}-${String(n.getMonth() + 1).padStart(2, "0")}-${String(n.getDate()).padStart(2, "0")}`;
});
const byModel = computed(() => ledger.value?.by_model || []);
const visibleModels = computed(() => (showAllModels.value ? byModel.value : byModel.value.slice(0, 5)));
const daily = computed(() => ledger.value?.daily || []);

const filteredSharePct = computed(() => {
  if (!activeFilter.value) return null;
  const g = Number(grand.value.completion_tokens || 0);
  const s = Number(summary.value.completion_tokens || 0);
  return g > 0 ? ((s / g) * 100).toFixed(1) : "0.0";
});

const composition = computed(() => {
  const st = stats.value || {};
  const prompt = Math.max(0, Number(st.prompt_tokens || 0));
  const cached = Math.min(prompt, Math.max(0, Number(st.cached_tokens || 0)));
  const fresh = Math.max(0, prompt - cached);
  const output = Math.max(0, Number(st.completion_tokens || 0));
  const total = Math.max(1, cached + fresh + output);
  return {
    cached,
    fresh,
    output,
    cachedPct: (cached / total) * 100,
    freshPct: (fresh / total) * 100,
    outputPct: Math.max(output > 0 ? 1.8 : 0, (output / total) * 100),
    cacheHitPct: st.prefix_hit_pct ?? (prompt > 0 ? (cached / prompt) * 100 : null),
  };
});

const periodDonut = computed(() => {
  const raw = periods.value.filter((p) => (p.stats?.completion_tokens || 0) > 0);
  const tot = raw.reduce((s, p) => s + Number(p.stats?.completion_tokens || 0), 0) || 1;
  const nameCount = {};
  for (const p of raw) {
    const nm = p.model || p.label;
    nameCount[nm] = (nameCount[nm] || 0) + 1;
  }
  return raw
    .filter((p) => (Number(p.stats?.completion_tokens || 0) / tot) >= 0.002)
    .map((p) => {
      const nm = p.model || p.label;
      const qShort = (p.quant || "").split(/[\s/]/)[0];
      return {
        id: p.id,
        label: nameCount[nm] > 1 && qShort ? `${nm} · ${qShort}` : nm,
        count: p.stats.completion_tokens,
        color: p.color,
      };
    });
});

const maxPeriodOut = computed(() =>
  Math.max(1, ...catalogPeriods.value.map((p) => Number(p.stats?.completion_tokens || 0)))
);

const dailyChart = computed(() => {
  const rows = daily.value;
  if (!rows.length) return null;
  const metric = trendMetric.value;
  const W = 680, H = 196, pL = 44, pR = 10, pT = 14, pB = 26;
  const cW = W - pL - pR;
  const cH = H - pT - pB;
  const vals = rows.map((r) => {
    if (metric === "total_tokens") return Number(r.prompt_tokens || 0) + Number(r.completion_tokens || 0);
    if (metric === "requests") return Number(r.requests || 0);
    return Number(r.completion_tokens || 0);
  });
  const maxV = Math.max(1, ...vals);
  const bw = cW / rows.length;
  const step = Math.max(1, Math.ceil(rows.length / 8));
  const bars = rows.map((r, i) => {
    const v = vals[i];
    const h = v > 0 ? Math.max(2.5, (v / maxV) * cH) : 0;
    const pad = Math.min(3, Math.max(0.6, bw * 0.16));
    const x = pL + i * bw + pad;
    const w = Math.max(2, bw - pad * 2);
    return {
      idx: i,
      x,
      w,
      cx: x + w / 2,
      y: pT + cH - h,
      h,
      v,
      raw: r,
      showLabel: (i % step === 0 && (rows.length - 1 - i) >= Math.max(3, Math.ceil(step * 0.6))) || i === rows.length - 1,
      label: (r.date || "").slice(5),
    };
  });
  return { W, H, pL, pR, pT, cH, maxV, bars };
});

const hoveredBar = computed(() => {
  const dc = dailyChart.value;
  if (!dc || hoverIdx.value < 0 || hoverIdx.value >= dc.bars.length) return null;
  return dc.bars[hoverIdx.value];
});

const coverageShort = computed(() => {
  const s = ledger.value?.coverage?.ledger_start;
  return s ? `${s.slice(5, 10)} ~ 至今` : "全站累计";
});

function fmtTok(n) {
  const v = Number(n || 0);
  if (v >= 1e12) return (v / 1e12).toFixed(2) + "T";
  if (v >= 1e9) return (v / 1e9).toFixed(2) + "B";
  if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return String(Math.round(v));
}

function fmtInt(n) {
  return Number(n || 0).toLocaleString("en-US");
}

function fmtPct(v) {
  return v == null ? "-" : Number(v).toFixed(1) + "%";
}

function fmtLatency(ms) {
  if (ms == null) return "-";
  const v = Number(ms);
  if (v >= 1000) return (v / 1000).toFixed(1) + "s";
  return Math.round(v) + "ms";
}

function fmtRangeShort(p) {
  const st = p.stats || {};
  if (p.id === "other") return "零散通道";
  const hasReal = Number(st.requests || 0) > 0;
  const rawA = (hasReal && st.first_at && !String(st.first_at).startsWith("1970-")) ? st.first_at : (p.start || "");
  const rawB = p.end
    ? ((hasReal && st.last_at && !String(st.last_at).startsWith("1970-")) ? st.last_at : p.end)
    : "";
  const a = rawA.slice(5, 10) || "-";
  const b = p.end ? (rawB.slice(5, 10) || "-") : "至今";
  return `${a} ~ ${b}`;
}

function normalizeParams(raw) {
  return {
    period: raw.period || "",
    from: raw.from || "",
    to: raw.to || "",
    model: raw.model || "",
  };
}

function findPeriodMeta(id) {
  if (!id) return null;
  const list = baselinePeriods.value.length ? baselinePeriods.value : periods.value;
  return list.find((p) => p.id === id) || null;
}

function periodOverlapsDates(p, fromDate, toDate) {
  if (!p) return true;
  const pStart = (p.start || "").slice(0, 10);
  const pEnd = p.end ? p.end.slice(0, 10) : todayDateStr.value;
  if (fromDate && pEnd && fromDate > pEnd) return false;
  if (toDate && pStart && toDate < pStart) return false;
  return true;
}

async function load(raw = filters.value) {
  loading.value = true;
  const params = normalizeParams(raw);
  const r = await infraApi.tokens(params);
  loading.value = false;
  if (r.ok) {
    ledger.value = r.data;
    if (!params.period && !params.from && !params.to && !params.model && Array.isArray(r.data?.periods)) {
      baselinePeriods.value = r.data.periods;
    }
  } else if (ledger.value) {
    ledger.value.error = r.error || "查询失败";
  }
}

function onPeriodChange() {
  const pm = findPeriodMeta(filters.value.period);
  if (pm && !periodOverlapsDates(pm, filters.value.from, filters.value.to)) {
    filters.value = { ...filters.value, from: "", to: "" };
  }
  load(filters.value);
}

function onDateChange() {
  // If picked date falls outside the currently selected model period, auto-clear period so user never hits an empty intersection
  const pm = findPeriodMeta(filters.value.period);
  if (pm && !periodOverlapsDates(pm, filters.value.from, filters.value.to)) {
    filters.value = { ...filters.value, period: "" };
  }
  load(filters.value);
}

function onSelectFilter() {
  load(filters.value);
}

function reset() {
  filters.value = { period: "", from: "", to: "", model: "" };
  load(filters.value);
}

function togglePeriod(id) {
  const next = filters.value.period === id ? "" : (id || "");
  const pm = findPeriodMeta(next);
  const keepDates = !pm || periodOverlapsDates(pm, filters.value.from, filters.value.to);
  filters.value = {
    ...filters.value,
    period: next,
    from: keepDates ? filters.value.from : "",
    to: keepDates ? filters.value.to : "",
  };
  load(filters.value);
}

function positionInfoPop() {
  const el = infoWrapEl.value;
  if (!el) return;
  const r = el.getBoundingClientRect();
  const popW = Math.min(420, window.innerWidth - 16);
  const left = Math.max(8, Math.min(r.left, window.innerWidth - popW - 8));
  infoPopStyle.value = {
    position: "fixed",
    left: `${left}px`,
    top: `${r.bottom + 8}px`,
    width: `${popW}px`,
  };
}

async function toggleInfo() {
  showInfo.value = !showInfo.value;
  if (showInfo.value) {
    await nextTick();
    positionInfoPop();
  }
}

function onDocClick(e) {
  if (!showInfo.value) return;
  if (infoWrapEl.value?.contains(e.target)) return;
  if (infoPopEl.value?.contains(e.target)) return;
  showInfo.value = false;
}

function onKey(e) {
  if (e.key === "Escape" && showInfo.value) showInfo.value = false;
}

function onScrollResize() {
  if (showInfo.value) positionInfoPop();
}

onMounted(() => {
  load(filters.value);
  document.addEventListener("click", onDocClick);
  window.addEventListener("keydown", onKey);
  window.addEventListener("resize", onScrollResize);
  window.addEventListener("scroll", onScrollResize, true);
});

onBeforeUnmount(() => {
  document.removeEventListener("click", onDocClick);
  window.removeEventListener("keydown", onKey);
  window.removeEventListener("resize", onScrollResize);
  window.removeEventListener("scroll", onScrollResize, true);
});
</script>

<template>
  <div class="tk-page" data-view="tokens" :data-loading="String(loading)" :aria-busy="loading">
    <!-- Unified Responsive Toolbar -->
    <section class="tk-toolbar card" aria-label="Token 账本筛选" data-testid="tokens-toolbar">
      <div class="tk-tb-left">
        <h1 class="tk-tb-title">Token 账本</h1>
        <span class="tk-range-pill mono" data-testid="tokens-coverage">{{ coverageShort }}</span>
        <div ref="infoWrapEl" class="tk-info-wrap">
          <button
            type="button"
            class="tk-info-btn"
            :class="{ active: showInfo }"
            title="查看数据口径与计算说明"
            aria-label="数据口径说明"
            aria-haspopup="dialog"
            :aria-expanded="showInfo"
            data-testid="tokens-info-btn"
            @click.stop="toggleInfo"
          >
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="10" /><line x1="12" y1="16" x2="12" y2="12" /><line x1="12" y1="8" x2="12.01" y2="8" />
            </svg>
            <span>口径</span>
          </button>
          <Teleport to="body">
            <Transition name="g-cal-fade">
              <div v-if="showInfo" ref="infoPopEl" class="tk-info-pop-portal" :style="infoPopStyle" role="dialog" aria-label="统计口径说明">
                <div class="tk-info-head">统计口径</div>
                <div class="tk-info-kv">
                  <span><b>覆盖</b> {{ (ledger?.coverage?.ledger_start || "-").slice(0, 16) }} ~ 至今</span>
                  <span><b>输出</b> completion_tokens（生成）</span>
                  <span><b>输入</b> prompt_tokens（含缓存）· <b>缓存</b> 为输入子集</span>
                  <span><b>请求</b> 成功 {{ fmtInt(grand.completed) }} · 错误 {{ fmtInt(grand.errors) }} · 断开 {{ fmtInt(grand.disconnected) }}</span>
                </div>
                <ul class="tk-info-list">
                  <li>本页所有数字均为<strong>全站累计消耗</strong>（历史所有请求求和），不是当前对话的上下文占用；当前上下文 token 见运维助手输入框右下角「上下文 xK / 131K」。</li>
                  <li>仅统计经推理网关处理的模型请求，按引擎实测 usage 累计（错误/断开未返回 usage 的请求按 0 计入）。</li>
                  <li>缓存命中为输入的严格子集（单条 cached_tokens 超过 prompt_tokens 时按输入值封顶，命中率不会超过 100%）。</li>
                  <li>模型部署时期按实际后端切换时间分段，与请求侧 model 别名独立统计。</li>
                  <li v-if="ledger?.outlier && ledger.outlier.completion_tokens > 40000">
                    历史峰值单请求：{{ ledger.outlier.at }} · 输出 {{ fmtInt(ledger.outlier.completion_tokens) }} tok（{{ Math.round((ledger.outlier.total_ms || 0) / 1000) }}s）
                  </li>
                </ul>
              </div>
            </Transition>
          </Teleport>
        </div>
      </div>

      <div class="tk-tb-filters" role="group" aria-label="筛选条件">
        <GlassSelect v-model="filters.period" size="sm" min-width="175px" aria-label="部署时期" data-testid="tokens-period-select" :options="periodOptions" @update:model-value="onPeriodChange" />
        <GlassSelect v-model="filters.model" size="sm" min-width="148px" aria-label="请求模型" data-testid="tokens-model-select" :options="modelOptions" @update:model-value="onSelectFilter" />
        <GlassDatePicker v-model="filters.from" size="sm" width="134px" placeholder="起始日期" aria-label="起始日期" data-testid="tokens-from-date" :min="ledgerMinDate" :max="filters.to || todayDateStr" @change="onDateChange" />
        <GlassDatePicker v-model="filters.to" size="sm" width="134px" placeholder="结束日期" aria-label="结束日期" data-testid="tokens-to-date" :min="filters.from || ledgerMinDate" :max="todayDateStr" @change="onDateChange" />
      </div>

      <div class="tk-tb-actions">
        <button v-if="activeFilter" type="button" class="btn sm" data-testid="tokens-reset" :disabled="loading" @click="reset">重置</button>
        <button type="button" class="btn sm" data-testid="tokens-refresh" :disabled="loading" @click="load(filters)">{{ loading ? "…" : "刷新" }}</button>
      </div>
    </section>

    <!-- Bento Row 1: Hero Summary (5fr) + Interactive Daily Trend (7fr) -->
    <div class="tk-bento-top sec-gap">
      <section class="card tk-hero" aria-label="累计输出概览" data-testid="tokens-hero" :data-output-tokens="stats.completion_tokens || 0" :data-total-tokens="stats.total_tokens || 0" :data-requests="stats.requests || 0">
        <div class="tk-hero-head">
          <span class="tk-eyebrow">{{ activeFilter ? "当前筛选 · 累计生成输出" : "全站累计生成输出" }}</span>
          <span v-if="activeFilter && filteredSharePct != null" class="pill info mono">占全站 {{ filteredSharePct }}%</span>
        </div>

        <div class="tk-hero-val-row">
          <strong class="tk-hero-num mono" data-metric="completion_tokens" :data-value="stats.completion_tokens || 0" :title="fmtInt(stats.completion_tokens)">{{ fmtTok(stats.completion_tokens) }}</strong>
          <span class="tk-hero-unit">tokens · 累计非当前上下文</span>
        </div>

        <div class="tk-hero-sub">
          <span>总处理 <b class="mono" :title="fmtInt(stats.total_tokens)">{{ fmtTok(stats.total_tokens) }}</b></span>
          <span class="tk-dot-sep">·</span>
          <span>KV 缓存命中 <b class="mono tk-good">{{ fmtPct(composition.cacheHitPct) }}</b></span>
        </div>

        <!-- Visual Token Composition Bar -->
        <div class="tk-comp">
          <div class="tk-comp-bar" role="img" aria-label="Token 构成比例">
            <span class="tk-seg cached" :style="{ width: composition.cachedPct + '%' }" :title="'缓存命中 ' + fmtInt(composition.cached)"></span>
            <span class="tk-seg fresh" :style="{ width: composition.freshPct + '%' }" :title="'新增输入 ' + fmtInt(composition.fresh)"></span>
            <span class="tk-seg output" :style="{ width: composition.outputPct + '%' }" :title="'生成输出 ' + fmtInt(composition.output)"></span>
          </div>
          <div class="tk-comp-leg">
            <span><i class="tk-sw cached"></i>缓存 {{ fmtTok(composition.cached) }}</span>
            <span><i class="tk-sw fresh"></i>新增输入 {{ fmtTok(composition.fresh) }}</span>
            <span><i class="tk-sw output"></i>输出 {{ fmtTok(composition.output) }}</span>
          </div>
        </div>

        <!-- Clean 4-stat Footer Strip -->
        <div class="tk-hero-foot">
          <div class="tk-stat">
            <span>请求数</span>
            <strong class="mono">{{ fmtTok(stats.requests) }}</strong>
          </div>
          <div class="tk-stat">
            <span>完成率</span>
            <strong class="mono">{{ fmtPct(stats.success_rate_pct) }}</strong>
          </div>
          <div class="tk-stat">
            <span>均 TTFT</span>
            <strong class="mono">{{ fmtLatency(summary.avg_ttft_ms) }}</strong>
          </div>
          <div class="tk-stat">
            <span>均解码</span>
            <strong class="mono">{{ summary.avg_decode_tps != null ? summary.avg_decode_tps + " t/s" : "-" }}</strong>
          </div>
        </div>
      </section>

      <section class="card tk-trend">
        <div class="card-h" style="margin-bottom:10px">
          <div class="tk-trend-title">
            <h2>每日趋势</h2>
            <span v-if="dailyChart" class="muted mono" style="font-size:11.5px">{{ daily.length }} 天 · 峰值 {{ fmtTok(dailyChart.maxV) }}</span>
          </div>
          <div class="tk-seg-tabs" role="tablist" aria-label="每日趋势指标">
            <button type="button" role="tab" :aria-selected="trendMetric === 'completion_tokens'" :class="{ active: trendMetric === 'completion_tokens' }" @click="trendMetric = 'completion_tokens'">输出</button>
            <button type="button" role="tab" :aria-selected="trendMetric === 'total_tokens'" :class="{ active: trendMetric === 'total_tokens' }" @click="trendMetric = 'total_tokens'">总计</button>
            <button type="button" role="tab" :aria-selected="trendMetric === 'requests'" :class="{ active: trendMetric === 'requests' }" @click="trendMetric = 'requests'">请求</button>
          </div>
        </div>

        <div v-if="!dailyChart" class="tk-empty muted">暂无每日数据</div>
        <div v-else class="tk-chart-wrap" @mouseleave="hoverIdx = -1">
          <svg :viewBox="`0 0 ${dailyChart.W} ${dailyChart.H}`" width="100%" :height="dailyChart.H" style="display:block;overflow:visible">
            <line :x1="dailyChart.pL" :x2="dailyChart.W - dailyChart.pR" :y1="dailyChart.pT" :y2="dailyChart.pT" stroke="var(--border)" stroke-dasharray="2,3" />
            <line :x1="dailyChart.pL" :x2="dailyChart.W - dailyChart.pR" :y1="dailyChart.pT + dailyChart.cH / 2" :y2="dailyChart.pT + dailyChart.cH / 2" stroke="var(--border)" stroke-dasharray="2,3" />
            <line :x1="dailyChart.pL" :x2="dailyChart.W - dailyChart.pR" :y1="dailyChart.pT + dailyChart.cH" :y2="dailyChart.pT + dailyChart.cH" stroke="var(--border)" />
            <text :x="dailyChart.pL - 7" :y="dailyChart.pT + 4" text-anchor="end" font-size="10" fill="var(--text-subtle)">{{ fmtTok(dailyChart.maxV) }}</text>
            <text :x="dailyChart.pL - 7" :y="dailyChart.pT + dailyChart.cH / 2 + 4" text-anchor="end" font-size="10" fill="var(--text-subtle)">{{ fmtTok(dailyChart.maxV / 2) }}</text>
            <text :x="dailyChart.pL - 7" :y="dailyChart.pT + dailyChart.cH + 4" text-anchor="end" font-size="10" fill="var(--text-subtle)">0</text>
            <g v-for="b in dailyChart.bars" :key="b.idx" @mouseenter="hoverIdx = b.idx">
              <rect :x="b.x - 1" :y="dailyChart.pT" :width="b.w + 2" :height="dailyChart.cH" fill="transparent" style="cursor:pointer" />
              <rect
                :x="b.x"
                :y="b.y"
                :width="b.w"
                :height="Math.max(1.5, b.h)"
                rx="2.5"
                :fill="hoverIdx === b.idx ? '#0e9f6e' : 'rgba(26,124,248,0.68)'"
                style="transition:fill .12s ease"
              />
              <text v-if="b.showLabel" :x="b.cx" :y="dailyChart.H - 6" text-anchor="middle" font-size="10" fill="var(--text-subtle)">{{ b.label }}</text>
            </g>
          </svg>

          <div
            v-if="hoveredBar"
            class="tk-tooltip"
            :style="{
              left: Math.min(82, Math.max(18, (hoveredBar.cx / dailyChart.W) * 100)) + '%',
            }"
          >
            <div class="tk-tt-date mono">{{ hoveredBar.raw.date }}</div>
            <div class="tk-tt-grid">
              <span>输出</span><b class="mono">{{ fmtTok(hoveredBar.raw.completion_tokens) }}</b>
              <span>输入</span><b class="mono">{{ fmtTok(hoveredBar.raw.prompt_tokens) }}</b>
              <span>请求</span><b class="mono">{{ fmtInt(hoveredBar.raw.requests) }}</b>
            </div>
          </div>
        </div>
      </section>
    </div>

    <!-- Bento Row 2: Left Stack (Donut + Top Aliases, 5fr) + Right Period List (7fr) -->
    <div class="tk-bento-mid sec-gap">
      <div class="tk-left-stack">
        <section class="card">
          <div class="card-h">
            <h2>时期输出占比</h2>
            <span class="muted" style="font-size:12px">{{ activeFilter ? "当前筛选" : "全站" }}</span>
          </div>
          <DonutChart :items="periodDonut" center-label="输出 Tok" :center-value="fmtTok(stats.completion_tokens)" :size="132" />
        </section>

        <section class="card">
          <div class="card-h">
            <h2>请求模型别名</h2>
            <button
              v-if="byModel.length > 5"
              type="button"
              class="btn sm"
              @click="showAllModels = !showAllModels"
            >
              {{ showAllModels ? "收起" : `全部 ${byModel.length}` }}
            </button>
          </div>
          <div v-if="!byModel.length" class="tk-empty muted">暂无数据</div>
          <div v-else class="tk-alias-list">
            <div v-for="m in visibleModels" :key="m.model" class="tk-alias-row">
              <span class="tk-alias-name mono" :title="m.model">{{ m.model }}</span>
              <div class="tk-alias-bar">
                <span :style="{ width: Math.max(2, Number(m.share_of_total_pct || 0)) + '%' }"></span>
              </div>
              <span class="tk-alias-val mono" :title="'总计 ' + fmtTok(m.total_tokens) + ' · 请求 ' + fmtTok(m.requests)">{{ fmtTok(m.completion_tokens) }}</span>
              <strong class="tk-alias-pct mono">{{ fmtPct(m.share_of_total_pct) }}</strong>
            </div>
          </div>
        </section>
      </div>

      <section class="card">
        <div class="card-h">
          <h2>模型部署时期</h2>
          <span class="muted" style="font-size:12px">点击筛选对应时期</span>
        </div>

        <div class="tk-period-list">
          <button
            v-for="p in primaryPeriods"
            :key="p.id"
            type="button"
            class="tk-period-row"
            :class="{ active: filters.period === p.id }"
            :title="[p.hardware, p.note].filter(Boolean).join(' · ')"
            @click="togglePeriod(p.id)"
          >
            <div class="tk-pr-main">
              <div class="tk-pr-top">
                <span class="dot" :style="{ background: p.color }"></span>
                <b class="mono tk-pr-name">{{ p.model }}</b>
                <span v-if="p.quant" class="tk-pr-tag mono">{{ p.quant }}</span>
                <span class="tk-pr-range mono">{{ fmtRangeShort(p) }}</span>
              </div>
              <div class="tk-pr-bar-track">
                <span class="tk-pr-bar-fill" :style="{ width: Math.max(2, ((p.stats?.completion_tokens || 0) / maxPeriodOut) * 100) + '%', background: p.color }"></span>
              </div>
            </div>
            <div class="tk-pr-nums">
              <div class="tk-pr-num">
                <strong class="mono">{{ fmtTok(p.stats?.completion_tokens) }}</strong>
                <span>输出</span>
              </div>
              <div class="tk-pr-num">
                <b class="mono">{{ fmtTok(p.stats?.total_tokens) }}</b>
                <span>总计</span>
              </div>
              <div class="tk-pr-num">
                <b class="mono">{{ fmtTok(p.stats?.requests) }}</b>
                <span>{{ fmtPct(p.stats?.success_rate_pct) }}</span>
              </div>
              <div class="tk-pr-num hide-sm">
                <b class="mono">{{ (Number(p.stats?.requests || 0) > 0 && p.stats?.avg_decode_tps != null) ? p.stats.avg_decode_tps + " t/s" : "-" }}</b>
                <span>解码</span>
              </div>
            </div>
          </button>

          <template v-if="specialPeriods.length">
            <div class="tk-period-div">其他 / 特殊通道</div>
            <button
              v-for="p in specialPeriods"
              :key="p.id"
              type="button"
              class="tk-period-row subtle"
              :class="{ active: filters.period === p.id }"
              :title="[p.hardware, p.note].filter(Boolean).join(' · ')"
              @click="togglePeriod(p.id)"
            >
              <div class="tk-pr-main">
                <div class="tk-pr-top">
                  <span class="dot" :style="{ background: p.color }"></span>
                  <b class="mono tk-pr-name">{{ p.model }}</b>
                  <span class="tk-pr-range mono">{{ fmtRangeShort(p) }}</span>
                </div>
              </div>
              <div class="tk-pr-nums">
                <div class="tk-pr-num"><strong class="mono">{{ fmtTok(p.stats?.completion_tokens) }}</strong><span>输出</span></div>
                <div class="tk-pr-num"><b class="mono">{{ fmtTok(p.stats?.total_tokens) }}</b><span>总计</span></div>
                <div class="tk-pr-num"><b class="mono">{{ fmtTok(p.stats?.requests) }}</b><span>{{ fmtPct(p.stats?.success_rate_pct) }}</span></div>
                <div class="tk-pr-num hide-sm"><b class="mono">{{ (Number(p.stats?.requests || 0) > 0 && p.stats?.avg_decode_tps != null) ? p.stats.avg_decode_tps + " t/s" : "-" }}</b><span>解码</span></div>
              </div>
            </button>
          </template>
        </div>
      </section>
    </div>

  </div>
</template>

<style scoped>
.tk-page { display: flex; flex-direction: column; }

/* Responsive Glass Toolbar */
.tk-toolbar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px 12px;
  padding: 12px 16px;
}
.tk-tb-left { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; margin-right: auto; min-width: 0; }
.tk-tb-title { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; white-space: nowrap; }
.tk-range-pill {
  font-size: 11.5px;
  color: var(--text-muted);
  background: var(--surface-2);
  padding: 3px 9px;
  border-radius: 999px;
  white-space: nowrap;
}
.tk-tb-filters { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
.tk-tb-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }

/* Info Popover (hides verbose engineering notes cleanly) */
.tk-info-wrap { position: relative; }
.tk-info-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  height: 26px;
  padding: 0 9px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: transparent;
  color: var(--text-muted);
  font-size: 12px;
  cursor: pointer;
  transition: background .15s ease, color .15s ease;
}
.tk-info-btn:hover, .tk-info-btn.active { background: var(--surface-2); color: var(--text); }


/* Asymmetric Bento Grids */
.tk-bento-top,
.tk-bento-mid {
  display: grid;
  grid-template-columns: minmax(0, 5fr) minmax(0, 7fr);
  gap: 16px;
  align-items: start;
}
.tk-left-stack { display: flex; flex-direction: column; gap: 16px; }

/* Hero Summary Card */
.tk-hero { display: flex; flex-direction: column; justify-content: space-between; gap: 14px; }
.tk-hero-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.tk-eyebrow { font-size: 12.5px; font-weight: 600; color: var(--text-muted); }
.tk-hero-val-row { display: flex; align-items: baseline; gap: 8px; margin-top: 2px; }
.tk-hero-num { font-size: 38px; font-weight: 800; line-height: 1.05; letter-spacing: -0.025em; color: var(--text); }
.tk-hero-unit { font-size: 13px; color: var(--text-subtle); font-weight: 500; }
.tk-hero-sub { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 13px; color: var(--text-muted); }
.tk-hero-sub b { color: var(--text); font-weight: 600; }
.tk-good { color: #0e9f6e !important; }
.tk-dot-sep { opacity: 0.45; }

/* 3-Segment Composition Bar */
.tk-comp { display: flex; flex-direction: column; gap: 7px; }
.tk-comp-bar {
  display: flex;
  height: 8px;
  border-radius: 999px;
  overflow: hidden;
  background: var(--surface-2);
  gap: 2px;
}
.tk-seg { display: block; height: 100%; border-radius: 999px; transition: width .35s ease; }
.tk-seg.cached, .tk-sw.cached { background: #0e9f6e; }
.tk-seg.fresh, .tk-sw.fresh { background: #1a7cf8; }
.tk-seg.output, .tk-sw.output { background: #7c3aed; }
.tk-comp-leg { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11.5px; color: var(--text-muted); }
.tk-comp-leg span { display: inline-flex; align-items: center; gap: 5px; }
.tk-sw { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

/* Hero 4-Stat Footer */
.tk-hero-foot {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
}
.tk-stat { display: flex; flex-direction: column; gap: 3px; }
.tk-stat span { font-size: 11px; color: var(--text-subtle); }
.tk-stat strong { font-size: 14px; font-weight: 700; color: var(--text); }

/* Interactive Daily Trend */
.tk-trend { display: flex; flex-direction: column; justify-content: space-between; }
.tk-trend-title { display: flex; align-items: baseline; gap: 10px; }
.tk-trend-title h2 { margin: 0; }
.tk-seg-tabs {
  display: inline-flex;
  padding: 2px;
  border-radius: 999px;
  background: var(--surface-2);
  border: 1px solid var(--border);
}
.tk-seg-tabs button {
  border: 0;
  background: transparent;
  color: var(--text-muted);
  font-size: 11.5px;
  font-weight: 500;
  padding: 3px 10px;
  border-radius: 999px;
  cursor: pointer;
  transition: background .15s ease, color .15s ease;
}
.tk-seg-tabs button.active {
  background: var(--surface);
  color: var(--text);
  font-weight: 600;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
}
.tk-chart-wrap { position: relative; width: 100%; }
.tk-tooltip {
  position: absolute;
  top: 4px;
  transform: translateX(-50%);
  pointer-events: none;
  padding: 8px 11px;
  border-radius: 10px;
  background: var(--surface);
  backdrop-filter: blur(12px);
  border: 1px solid var(--border);
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
  font-size: 11.5px;
  white-space: nowrap;
}
.tk-tt-date { font-weight: 700; color: var(--text); margin-bottom: 4px; }
.tk-tt-grid { display: grid; grid-template-columns: auto auto; gap: 2px 10px; color: var(--text-muted); }
.tk-tt-grid b { color: var(--text); text-align: right; }

/* Clean Scannable Period List */
.tk-period-list { display: flex; flex-direction: column; gap: 6px; }
.tk-period-div {
  font-size: 11px;
  color: var(--text-subtle);
  padding: 6px 4px 2px;
  border-top: 1px dashed var(--border);
  margin-top: 4px;
}
.tk-period-row {
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 10px 12px;
  border-radius: 12px;
  border: 1px solid transparent;
  background: var(--surface-2);
  color: inherit;
  text-align: left;
  cursor: pointer;
  transition: background .15s ease, border-color .15s ease, transform .15s ease;
}
.tk-period-row:hover { border-color: var(--border); transform: translateY(-1px); }
.tk-period-row.active {
  background: var(--accent-bg, rgba(14, 159, 110, 0.08));
  border-color: var(--accent, #0e9f6e);
}
.tk-period-row.subtle { opacity: 0.85; padding: 8px 12px; }
.tk-pr-main { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; }
.tk-pr-top { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
.tk-pr-name { font-size: 13px; color: var(--text); }
.tk-pr-tag {
  font-size: 10.5px;
  padding: 1px 6px;
  border-radius: 6px;
  background: var(--surface);
  color: var(--text-muted);
  border: 1px solid var(--border);
}
.tk-pr-range { font-size: 11px; color: var(--text-subtle); }
.tk-pr-bar-track { height: 4px; border-radius: 999px; background: var(--surface); overflow: hidden; max-width: 240px; }
.tk-pr-bar-fill { display: block; height: 100%; border-radius: 999px; opacity: 0.82; }
.tk-pr-nums { display: flex; align-items: center; gap: 16px; flex-shrink: 0; }
.tk-pr-num { display: flex; flex-direction: column; align-items: flex-end; min-width: 56px; line-height: 1.25; }
.tk-pr-num strong { font-size: 13.5px; color: var(--text); }
.tk-pr-num b { font-size: 12.5px; font-weight: 600; color: var(--text); }
.tk-pr-num span { font-size: 10.5px; color: var(--text-subtle); }

/* Compact Alias Progress List */
.tk-alias-list { display: flex; flex-direction: column; gap: 8px; }
.tk-alias-row {
  display: grid;
  grid-template-columns: minmax(105px, 150px) minmax(56px, 1fr) 68px 46px;
  align-items: center;
  gap: 12px;
  font-size: 12.5px;
}
.tk-alias-name { color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-weight: 500; }
.tk-alias-bar { height: 6px; border-radius: 999px; background: var(--surface-2); overflow: hidden; }
.tk-alias-bar span { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #1a7cf8, #0e9f6e); }
.tk-alias-val { text-align: right; color: var(--text-muted); font-size: 12px; }
.tk-alias-val small { font-size: 10.5px; color: var(--text-subtle); }
.tk-alias-pct { text-align: right; font-size: 12px; color: var(--text); }
.tk-empty { font-size: 12.5px; padding: 28px 12px; text-align: center; }

@media (max-width: 980px) {
  .tk-bento-top, .tk-bento-mid { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .tk-hero-num { font-size: 30px; }
  .tk-hero-foot { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .tk-period-row { flex-direction: column; align-items: stretch; gap: 8px; }
  .tk-pr-nums { justify-content: space-between; gap: 8px; }
  .tk-pr-num { align-items: flex-start; min-width: 0; }
  .hide-sm { display: none !important; }
  .tk-alias-row { grid-template-columns: minmax(95px, 130px) minmax(44px, 1fr) 62px 44px; gap: 8px; }
  .tk-toolbar {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-areas: "head actions" "filters filters";
    align-items: center;
    gap: 10px 8px;
    padding: 12px 14px;
  }
  .tk-tb-left { grid-area: head; margin-right: 0; gap: 6px; }
  .tk-tb-title { font-size: 15px; }
  .tk-tb-actions { grid-area: actions; justify-self: end; }
  .tk-tb-filters {
    grid-area: filters;
    width: 100%;
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  .tk-tb-filters > :deep(.g-select) {
    width: 100%;
    min-width: 0;
  }
}
</style>

<style>
.tk-info-pop-portal {
  z-index: 2100;
  padding: 14px 16px;
  border-radius: 16px;
  background: var(--glass-strong, var(--surface));
  backdrop-filter: blur(22px) saturate(160%);
  -webkit-backdrop-filter: blur(22px) saturate(160%);
  border: 1px solid var(--border-strong, var(--border));
  box-shadow: 0 16px 42px rgba(15, 23, 42, 0.18);
  font-size: 12px;
  line-height: 1.65;
  color: var(--text-muted);
}
.tk-info-pop-portal .tk-info-head { font-weight: 700; color: var(--text); margin-bottom: 6px; font-size: 12.5px; }
.tk-info-pop-portal .tk-info-p { margin: 0 0 8px; }
.tk-info-pop-portal .tk-info-kv {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 8px 10px;
  border-radius: 10px;
  background: var(--surface-2);
  font-size: 11.5px;
}
.tk-info-pop-portal .tk-info-kv b { color: var(--text); font-weight: 600; }
.tk-info-pop-portal .tk-info-list { margin: 8px 0 0; padding-left: 16px; font-size: 11.5px; }
.tk-info-pop-portal .tk-info-list li { margin-bottom: 3px; }
</style>
