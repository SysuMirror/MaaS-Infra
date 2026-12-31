<script setup>
import { computed, onMounted, onUnmounted, reactive, ref } from "vue";
import { infraApi } from "../api/client";
import { showToast, store } from "../stores/console";
import GlassInput from "../components/ui/GlassInput.vue";
import GlassSelect from "../components/ui/GlassSelect.vue";

const meta = ref(null);
const presets = ref([]);
const selectedId = ref("concurrent_prompt");
const cfg = reactive({});
const runs = ref([]);
const currentRun = ref(null);
const loadingHistory = ref(false);
const starting = ref(false);
let pollTimer = null;

const currentPreset = computed(
  () => presets.value.find((p) => p.id === selectedId.value) || presets.value[0] || null
);
const fields = computed(() => meta.value?.fields || {});
const limits = computed(() => meta.value?.limits || {});

const visibleFields = computed(() => {
  const p = currentPreset.value;
  if (!p) return [];
  return (p.fields || []).filter((f) => {
    if (f === "custom_prompt") return cfg.prompt_preset === "custom";
    return true;
  });
});

const estimatedText = computed(() => {
  const p = currentPreset.value;
  if (!p) return "";
  const rounds = Math.max(1, Number(cfg.rounds) || 1);
  if (p.id === "claude_procs") {
    const n = Math.max(1, Number(cfg.processes) || 1);
    return `${n} 个 Claude 进程 × ${rounds} 轮 = ${n * rounds} 个子进程`;
  }
  const n = Math.max(1, Number(cfg.concurrency) || 1);
  const sizeLabel = {
    short: "短 prompt（~50 tok）",
    medium: "中 prompt（~4K tok）",
    long: "长 prompt（~32K tok）",
  }[cfg.prompt_size || "short"] || "";
  return `${n} 路并发 × ${rounds} 轮 = ${n * rounds} 个请求${p.id === "concurrent_tool" ? "（Tool Call）" : p.id === "concurrent_mixed" ? "（Prompt/Tool 混合）" : sizeLabel ? ` · ${sizeLabel}` : ""}`;
});

const targetPills = computed(() => {
  const t = meta.value?.targets || {};
  const out = [];
  if (t.gateway) out.push(`网关 ${t.gateway.url.replace(/^https?:\/\//, "")}`);
  if (t.direct) out.push(`直连 ${t.direct.url.replace(/^https?:\/\//, "")}`);
  return out;
});

const claudeAvailable = computed(() => meta.value?.claude?.available !== false);

function applyDefaults(preset) {
  if (!preset) return;
  for (const k of Object.keys(cfg)) delete cfg[k];
  Object.assign(cfg, JSON.parse(JSON.stringify(preset.defaults || {})));
  if (!("custom_prompt" in cfg)) cfg.custom_prompt = "";
}

function selectPreset(id) {
  if (selectedId.value === id) return;
  selectedId.value = id;
  applyDefaults(currentPreset.value);
}

function fieldDef(name) {
  return fields.value[name] || { label: name, type: "text" };
}

function fieldUnit(name) {
  const u = fieldDef(name).unit;
  if (name === "timeout_s") return u || "s";
  return u || "";
}

function fieldOptions(name) {
  return fieldDef(name).options || [];
}

function fmtTtft(s) {
  if (s === null || s === undefined || Number.isNaN(Number(s))) return "—";
  const v = Number(s);
  if (v >= 10) return `${v.toFixed(2)} s`;
  return `${Math.round(v * 1000)} ms`;
}

function fmtSpeed(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return `${Number(v).toFixed(1)} tok/s`;
}

function fmtDur(ms) {
  if (ms === null || ms === undefined) return "—";
  const s = Number(ms) / 1000;
  if (s >= 60) return `${Math.floor(s / 60)}m ${(s % 60).toFixed(1)}s`;
  if (s >= 10) return `${s.toFixed(1)} s`;
  return `${s.toFixed(2)} s`;
}

function fmtWall(s) {
  if (s === null || s === undefined) return "—";
  const v = Number(s);
  return v >= 10 ? `${v.toFixed(2)} s` : `${v.toFixed(3)} s`;
}

function fmtNum(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toLocaleString("en-US");
}

function statusLabel(state) {
  return {
    queued: "排队中",
    running: "运行中",
    succeeded: "完成",
    failed: "失败",
    cancelled: "已取消",
  }[state] || state || "未知";
}

function statusClass(state) {
  if (state === "succeeded") return "ok";
  if (state === "failed") return "err";
  if (state === "running" || state === "queued") return "info";
  return "warn";
}

function configSummary(run) {
  const c = run?.config || {};
  if (run?.preset_id === "claude_procs") {
    return `${c.processes || 1} 进程 × ${c.rounds || 1} 轮 · ${c.prompt_preset || "explain"} · ${c.tools === "none" ? "无工具" : "只读工具"}`;
  }
  const parts = [`并发 ${c.concurrency || 1} × ${c.rounds || 1} 轮`];
  if (c.prompt_size) parts.push(c.prompt_size === "short" ? "短" : c.prompt_size === "medium" ? "4K" : "32K");
  if (c.max_tokens) parts.push(`${c.max_tokens} tok`);
  if (c.target) parts.push(c.target === "direct" ? "直连" : "网关");
  return parts.join(" · ");
}

function progressPct(run) {
  const total = run?.progress?.total || run?.summary?.total || 0;
  const done = run?.progress?.completed || 0;
  return total ? Math.min(100, Math.round((done / total) * 100)) : 0;
}

function itemResult(item) {
  if (item.error) return item.error;
  if (item.needle !== undefined && item.needle_pass !== null) {
    return item.needle_pass ? `needle ✓ ${item.needle}` : `needle ✗ ${item.needle}`;
  }
  if (item.tool_calls?.length) {
    const t = item.tool_calls[0];
    const ok = item.tool_ok ? "✓" : "✗";
    return `${ok} tool ${t.name || "?"}${t.arguments ? ` ${t.arguments}` : ""}`;
  }
  if (item.sample) return item.sample;
  return item.ok ? "ok" : "—";
}

function itemKindLabel(k) {
  return { prompt: "Prompt", tool: "Tool", long: "Long", claude: "Claude", cancelled: "取消" }[k] || k || "Prompt";
}

const summary = computed(() => currentRun.value?.summary || null);
const isActive = computed(() => ["queued", "running"].includes(currentRun.value?.state));

async function loadMeta() {
  const r = await infraApi.testPresets();
  if (!r.ok) {
    showToast("加载测试预设失败: " + (r.error || ""));
    return;
  }
  meta.value = r.data;
  presets.value = r.data?.presets || [];
  if (presets.value.length) {
    if (!presets.value.some((p) => p.id === selectedId.value)) selectedId.value = presets.value[0].id;
    applyDefaults(currentPreset.value);
  }
}

async function loadHistory(selectFirst = false) {
  loadingHistory.value = true;
  const r = await infraApi.testRuns(20);
  loadingHistory.value = false;
  if (r.ok) {
    runs.value = r.data || [];
    if (selectFirst && !currentRun.value && runs.value.length) {
      await selectRun(runs.value[0].id);
    }
  }
}

async function startRun() {
  if (starting.value || !currentPreset.value) return;
  starting.value = true;
  const payload = {
    preset_id: selectedId.value,
    config: JSON.parse(JSON.stringify(cfg)),
  };
  const r = await infraApi.testStart(payload);
  starting.value = false;
  if (!r.ok) {
    showToast("启动失败: " + (r.error || ""));
    return;
  }
  currentRun.value = r.data;
  schedulePoll();
  showToast("测试已启动");
  loadHistory(false);
}

async function selectRun(id) {
  clearPoll();
  const r = await infraApi.testRun(id);
  if (!r.ok) {
    showToast("读取测试结果失败: " + (r.error || ""));
    return;
  }
  currentRun.value = r.data;
  schedulePoll();
}

async function cancelRun() {
  if (!currentRun.value || !isActive.value) return;
  const r = await infraApi.testCancel(currentRun.value.id);
  if (!r.ok) {
    showToast("取消失败: " + (r.error || ""));
    return;
  }
  currentRun.value = r.data;
  showToast("已发送取消请求");
  schedulePoll();
}

function clearPoll() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

async function pollCurrent() {
  if (!currentRun.value) return;
  const id = currentRun.value.id;
  const r = await infraApi.testRun(id);
  if (!r.ok || !r.data) return;
  currentRun.value = r.data;
  const idx = runs.value.findIndex((x) => x.id === id);
  if (idx >= 0) {
    const old = runs.value[idx];
    runs.value.splice(idx, 1, {
      ...old,
      state: r.data.state,
      summary: r.data.summary,
      duration_ms: r.data.duration_ms,
      finished_at: r.data.finished_at,
      progress: r.data.progress,
      error: r.data.error,
    });
  }
  if (!isActive.value) {
    clearPoll();
    loadHistory(false);
  }
}

function schedulePoll() {
  clearPoll();
  if (isActive.value) {
    pollTimer = setInterval(pollCurrent, 700);
  }
}

onMounted(async () => {
  await loadMeta();
  await loadHistory(true);
});

onUnmounted(clearPoll);
</script>

<template>
  <div>
    <!-- Header -->
    <div class="card test-hero">
      <div class="test-hero-main">
        <div>
          <h2>性能测试台 <span class="test-sub">Test Lab</span></h2>
          <p class="muted test-lead">
            选择预设并在当前生产链路上发起流式压测：并发 Prompt、并发 Tool Call、混合、长上下文，以及同时启动多个
            <span class="mono">claude -p</span> 进程测试。所有结果都会显示 <strong>TTFT</strong> 与 <strong>decode speed</strong>，并自动存档到本机历史。
          </p>
        </div>
        <div class="test-hero-pills">
          <span v-for="p in targetPills" :key="p" class="pill info mono">{{ p }}</span>
          <span class="pill mono">engine {{ store.overview?.llm_live?.engine_version || "—" }}</span>
          <span class="pill" :class="claudeAvailable ? 'ok' : 'warn'">
            claude {{ claudeAvailable ? "可用" : "未找到" }}
          </span>
        </div>
      </div>
    </div>

    <!-- Preset picker -->
    <div class="card sec-gap">
      <div class="card-h">
        <h2>预设</h2>
        <span class="pill">选中后可在下方调整并发 / 轮数 / 输出上限</span>
      </div>
      <div v-if="presets.length" class="preset-grid">
        <button
          v-for="p in presets"
          :key="p.id"
          type="button"
          class="preset-card"
          :class="[`accent-${p.accent || 'blue'}`, { active: selectedId === p.id }]"
          @click="selectPreset(p.id)"
        >
          <div class="preset-top">
            <span class="pill">{{ p.tag }}</span>
            <span v-if="selectedId === p.id" class="preset-check">✓</span>
          </div>
          <strong>{{ p.name }}</strong>
          <span class="preset-desc">{{ p.subtitle }}</span>
          <span class="preset-default mono">
            {{ p.id === "claude_procs" ? `${p.defaults.processes} 进程` : `${p.defaults.concurrency} 并发` }}
            <template v-if="p.defaults.prompt_size"> · {{ p.defaults.prompt_size }}</template>
            <template v-if="p.defaults.max_tokens"> · {{ p.defaults.max_tokens }} tok</template>
          </span>
        </button>
      </div>
      <div v-else class="muted">加载预设中…</div>
    </div>

    <!-- Config + live result -->
    <div class="grid g-2 sec-gap test-main-grid">
      <!-- Config -->
      <div class="card">
        <div class="card-h">
          <h2>{{ currentPreset?.name || "测试配置" }}</h2>
          <span class="pill info">{{ estimatedText }}</span>
        </div>

        <div v-if="currentPreset" class="test-form">
          <div v-for="f in visibleFields" :key="f" class="field" :class="{ 'field-wide': f === 'custom_prompt' }">
            <label>{{ fieldDef(f).label || f }}</label>
            <GlassInput
              v-if="fieldDef(f).type === 'number'"
              v-model="cfg[f]"
              type="number"
              mono
              :suffix="fieldUnit(f)"
            />
            <GlassSelect
              v-else-if="fieldDef(f).type === 'select'"
              v-model="cfg[f]"
              :options="fieldOptions(f)"
            />
            <GlassInput
              v-else
              v-model="cfg[f]"
              :placeholder="fieldDef(f).placeholder || ''"
              @enter="startRun"
            />
          </div>
        </div>

        <div v-if="currentPreset?.id === 'claude_procs'" class="test-note">
          每个 Claude 子进程使用独立临时 <span class="mono">HOME</span> 运行 <span class="mono">claude -p --output-format stream-json --include-partial-messages</span>，
          强制指向本地网关 <span class="mono">{{ meta?.targets?.gateway?.url }}</span>（不会读取个人外部 API 配置），进程结束自动清理。
          <span v-if="!claudeAvailable" class="c-err">当前未找到 claude CLI。</span>
        </div>
        <div v-else-if="cfg.prompt_size === 'long' || selectedId === 'concurrent_long'" class="test-note warn-note">
          长上下文模式会同时发起多路 32K prompt（prefill 较重）；请先用 1–2 路确认负载，默认 2 路 / 64 输出 token。
        </div>

        <div class="btn-row test-actions">
          <button class="btn primary" :disabled="starting || !currentPreset" @click="startRun">
            {{ starting ? "启动中…" : "开始测试" }}
          </button>
          <button v-if="isActive" class="btn danger" @click="cancelRun">取消当前测试</button>
          <span class="muted test-limit-hint">
            上限：并发 ≤ {{ limits.max_concurrency || 16 }}，轮数 ≤ {{ limits.max_rounds || 5 }}，同时最多 {{ limits.max_active_runs || 4 }} 个任务
          </span>
        </div>
      </div>

      <!-- Current result KPIs -->
      <div class="card">
        <div class="card-h">
          <h2>当前结果</h2>
          <div class="btn-row">
            <span v-if="currentRun" class="pill" :class="statusClass(currentRun.state)">{{ statusLabel(currentRun.state) }}</span>
            <button v-if="currentRun" class="btn sm" @click="selectRun(currentRun.id)">刷新</button>
          </div>
        </div>

        <div v-if="!currentRun" class="test-empty muted">
          还没有选中的测试。选择上方预设并点击「开始测试」，或者从下方历史记录打开一次结果。
        </div>
        <template v-else>
          <div class="test-run-meta">
            <div>
              <strong>{{ currentRun.preset_name }}</strong>
              <span class="muted mono"> · {{ currentRun.id }}</span>
            </div>
            <div class="muted mono test-run-cfg">{{ configSummary(currentRun) }}</div>
          </div>

          <div v-if="isActive" class="test-progress">
            <div class="bar-label">
              <span>{{ currentRun.state === "queued" ? "排队中…" : "运行中…" }} {{ currentRun.progress?.completed || 0 }} / {{ currentRun.progress?.total || 0 }}</span>
              <span class="mono">{{ progressPct(currentRun) }}%</span>
            </div>
            <div class="bar"><i :style="{ width: progressPct(currentRun) + '%', background: 'var(--accent)' }"></i></div>
          </div>

          <div class="grid g-3 test-kpis">
            <div class="gm test-kpi">
              <span>TTFT P50</span>
              <strong class="mono">{{ fmtTtft(summary?.ttft_s?.p50) }}</strong>
            </div>
            <div class="gm test-kpi">
              <span>TTFT P95</span>
              <strong class="mono">{{ fmtTtft(summary?.ttft_s?.p95) }}</strong>
            </div>
            <div class="gm test-kpi">
              <span>Decode 速度 P50</span>
              <strong class="mono c-ok">{{ fmtSpeed(summary?.speed_tok_s?.p50) }}</strong>
            </div>
            <div class="gm test-kpi">
              <span>Decode 速度 P95</span>
              <strong class="mono">{{ fmtSpeed(summary?.speed_tok_s?.p95) }}</strong>
            </div>
            <div class="gm test-kpi">
              <span>聚合吞吐</span>
              <strong class="mono">{{ summary?.aggregate_tok_s != null ? `${Number(summary.aggregate_tok_s).toFixed(1)} tok/s` : "—" }}</strong>
            </div>
            <div class="gm test-kpi">
              <span>成功 / 总请求</span>
              <strong class="mono">
                <span :class="summary?.errors ? 'c-warn' : 'c-ok'">{{ summary?.ok ?? 0 }}</span> / {{ summary?.total ?? currentRun.progress?.total ?? 0 }}
              </strong>
            </div>
          </div>

          <div v-if="summary" class="test-mini-stats mono muted">
            <span>TTFT min/avg/max: {{ fmtTtft(summary.ttft_s?.min) }} / {{ fmtTtft(summary.ttft_s?.avg) }} / {{ fmtTtft(summary.ttft_s?.max) }}</span>
            <span>Speed min/avg/max: {{ fmtSpeed(summary.speed_tok_s?.min) }} / {{ fmtSpeed(summary.speed_tok_s?.avg) }} / {{ fmtSpeed(summary.speed_tok_s?.max) }}</span>
            <span>Wall {{ fmtWall(summary.wall_s) }} · In {{ fmtNum(summary.total_prompt_tokens) }} tok · Out {{ fmtNum(summary.total_completion_tokens) }} tok · Duration {{ fmtDur(currentRun.duration_ms) }}</span>
          </div>
          <div v-if="currentRun.error" class="err-banner" style="margin-top:10px">{{ currentRun.error }}</div>
          <div class="test-footnote muted">
            <template v-if="currentRun.preset_id === 'claude_procs'">
              TTFT = 进程启动（spawn）到首个流式 delta；速度 = output_tokens / 首个到最后一个 delta；聚合吞吐 = 总输出 token / 总墙钟时间。
              子进程使用隔离临时 HOME 与本地网关，避免读取个人设置。
            </template>
            <template v-else>
              TTFT = 发起请求到首个流式 token（content / reasoning / tool_calls）；速度 = completion_tokens / (wall − TTFT)。
              工具预设会校验是否返回预期 tool_calls；长上下文预设会校验 needle 命中。
            </template>
          </div>
        </template>
      </div>
    </div>

    <!-- Per-request details -->
    <div v-if="currentRun" class="card sec-gap">
      <div class="card-h">
        <h2>逐请求明细 <span class="pill mono">{{ currentRun.items?.length || 0 }} 项</span></h2>
        <span class="muted mono">{{ configSummary(currentRun) }}</span>
      </div>
      <div class="table-wrap">
        <table class="test-table">
          <thead>
            <tr>
              <th>#</th>
              <th>类型</th>
              <th>状态</th>
              <th>TTFT</th>
              <th>速度</th>
              <th>耗时</th>
              <th>Tokens (in / out)</th>
              <th>结果 / 错误</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="!currentRun.items?.length">
              <td colspan="8" class="muted">等待请求结果…</td>
            </tr>
            <tr v-for="it in currentRun.items || []" :key="it.idx">
              <td class="mono">{{ it.idx + 1 }}</td>
              <td><span class="pill">{{ itemKindLabel(it.kind) }}</span></td>
              <td>
                <span class="pill" :class="it.ok ? 'ok' : 'err'">{{ it.ok ? "OK" : "ERR" }}</span>
              </td>
              <td class="mono"><strong>{{ fmtTtft(it.ttft_s) }}</strong></td>
              <td class="mono c-ok"><strong>{{ fmtSpeed(it.speed_tok_s) }}</strong></td>
              <td class="mono">{{ fmtWall(it.wall_s) }}</td>
              <td class="mono">{{ fmtNum(it.prompt_tokens) }} / {{ fmtNum(it.completion_tokens) }}</td>
              <td class="test-result-cell" :class="{ 'c-err': !it.ok }">{{ itemResult(it) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <details v-if="currentRun.logs?.length" class="test-logs">
        <summary>运行日志 ({{ currentRun.logs.length }})</summary>
        <pre class="logbox" style="margin-top:8px;max-height:220px">{{ currentRun.logs.join("\n") }}</pre>
      </details>
    </div>

    <!-- History -->
    <div class="card sec-gap">
      <div class="card-h">
        <h2>测试历史</h2>
        <div class="btn-row">
          <span class="pill mono">{{ runs.length }} 条</span>
          <button class="btn sm" :disabled="loadingHistory" @click="loadHistory(false)">刷新历史</button>
        </div>
      </div>
      <div class="table-wrap">
        <table class="test-table">
          <thead>
            <tr>
              <th>时间</th>
              <th>预设</th>
              <th>配置</th>
              <th>状态</th>
              <th>TTFT P50 / P95</th>
              <th>速度 P50</th>
              <th>聚合 tok/s</th>
              <th>成功</th>
              <th>耗时</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="!runs.length">
              <td colspan="9" class="muted">还没有测试记录</td>
            </tr>
            <tr
              v-for="r in runs"
              :key="r.id"
              class="clickable"
              :class="{ 'row-selected': currentRun?.id === r.id }"
              @click="selectRun(r.id)"
            >
              <td class="mono muted">{{ (r.created_at || "").replace("T", " ").slice(0, 19) }}</td>
              <td><strong>{{ r.preset_name }}</strong></td>
              <td class="mono test-cfg-cell">{{ configSummary(r) }}</td>
              <td><span class="pill" :class="statusClass(r.state)">{{ statusLabel(r.state) }}</span></td>
              <td class="mono">{{ fmtTtft(r.summary?.ttft_s?.p50) }} / {{ fmtTtft(r.summary?.ttft_s?.p95) }}</td>
              <td class="mono c-ok">{{ fmtSpeed(r.summary?.speed_tok_s?.p50) }}</td>
              <td class="mono">{{ r.summary?.aggregate_tok_s != null ? Number(r.summary.aggregate_tok_s).toFixed(1) : "—" }}</td>
              <td class="mono">{{ r.summary ? `${r.summary.ok}/${r.summary.total}` : "—" }}</td>
              <td class="mono">{{ fmtDur(r.duration_ms) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>

<style scoped>
.test-hero { padding: 18px 20px; }
.test-hero-main { display: flex; justify-content: space-between; gap: 18px; flex-wrap: wrap; align-items: flex-start; }
.test-hero h2 { margin: 0 0 6px; font-size: 16px; }
.test-sub { font-size: 12px; font-weight: 500; color: var(--text-muted); margin-left: 6px; }
.test-lead { margin: 0; font-size: 12.5px; max-width: 820px; line-height: 1.65; }
.test-hero-pills { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; justify-content: flex-end; }

.preset-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; }
.preset-card {
  position: relative; display: flex; flex-direction: column; gap: 6px; text-align: left;
  padding: 12px 13px; border-radius: 18px; border: 1px solid var(--border);
  background: var(--surface-2); cursor: pointer; min-height: 122px;
  transition: transform .16s, border-color .16s, background .16s;
}
.preset-card:hover { transform: translateY(-2px); background: var(--surface-hover); }
.preset-card.active { border-color: var(--accent); background: var(--accent-bg); box-shadow: 0 0 0 2px rgba(30, 168, 150, 0.12); }
.preset-card::before { content: ""; position: absolute; left: 0; top: 12px; bottom: 12px; width: 3px; border-radius: 3px; background: var(--accent-2); opacity: .75; }
.preset-card.accent-purple::before { background: var(--purple); }
.preset-card.accent-teal::before { background: var(--accent); }
.preset-card.accent-amber::before { background: var(--warn); }
.preset-card.accent-orange::before { background: #e07a3f; }
.preset-card strong { font-size: 13.5px; }
.preset-desc { font-size: 11.5px; color: var(--text-muted); line-height: 1.5; flex: 1; }
.preset-default { font-size: 11px; color: var(--text-subtle); }
.preset-top { display: flex; align-items: center; justify-content: space-between; }
.preset-check { color: var(--accent); font-weight: 700; }

.test-main-grid { align-items: stretch; }
.test-form { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.test-form .field-wide { grid-column: 1 / -1; }
.test-actions { margin-top: 14px; }
.test-limit-hint { font-size: 11.5px; }
.test-note { margin-top: 12px; font-size: 11.5px; color: var(--text-muted); background: var(--surface-2); padding: 9px 11px; border-radius: 12px; line-height: 1.65; }
.warn-note { color: var(--warn-text); background: var(--warn-bg); }

.test-empty { padding: 26px 8px; text-align: center; font-size: 12.5px; }
.test-run-meta { display: flex; flex-direction: column; gap: 3px; margin-bottom: 12px; }
.test-run-cfg { font-size: 11.5px; }
.test-progress { margin-bottom: 13px; }
.test-kpis { gap: 9px; margin-bottom: 12px; }
.test-kpi { background: var(--surface-2); border: 1px solid var(--border-subtle-line); }
.test-kpi span { font-size: 11px; }
.test-kpi strong { font-size: 16px; letter-spacing: -0.02em; }
.test-mini-stats { display: flex; flex-direction: column; gap: 4px; font-size: 11px; margin-top: 6px; }
.test-footnote { font-size: 11px; line-height: 1.6; margin-top: 10px; }

.test-result-cell { max-width: 360px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.test-table td { vertical-align: top; }
.test-table tr.row-selected td { background: var(--accent-bg); }
.test-cfg-cell { max-width: 260px; white-space: normal; color: var(--text-muted); font-size: 11.5px; }
.test-logs { margin-top: 12px; }
.test-logs summary { cursor: pointer; font-size: 12px; color: var(--text-muted); }

@media (max-width: 820px) {
  .test-form { grid-template-columns: 1fr; }
  .test-hero-pills { justify-content: flex-start; }
  .preset-grid { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 480px) {
  .preset-grid { grid-template-columns: 1fr; }
}
</style>
