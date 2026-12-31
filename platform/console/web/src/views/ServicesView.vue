<script setup>
import { computed, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import { confirmAction, jumpToLog, showToast, store, watchJob } from "../stores/console";

const releases = ref(null);
const routing = ref(null);
const loadingRoute = ref(false);
const showAllReleases = ref(false);

const procs = computed(() => {
  const sup = store.overview?.supervisor;
  if (!sup) return [];
  const raw = Array.isArray(sup.processes)
    ? sup.processes
    : Object.entries(sup)
        .filter(([, v]) => v && typeof v === "object" && "state" in v)
        .map(([name, v]) => ({ name, state: v.state, detail: v.info || v.detail || "-" }));
  const rank = (s) => (s === "RUNNING" ? 0 : s === "FATAL" || s === "BACKOFF" ? 1 : 2);
  return [...raw].sort((a, b) => rank(a.state) - rank(b.state) || a.name.localeCompare(b.name));
});

const runningCount = computed(() => procs.value.filter((p) => p.state === "RUNNING").length);
const inactiveCount = computed(() => procs.value.length - runningCount.value);

const releaseList = computed(() => releases.value?.releases || releases.value?.versions || []);
const currentRelease = computed(() =>
  releaseList.value.find((v) => v.is_current || v.active) || releaseList.value[0] || null
);
const standbyReleases = computed(() =>
  releaseList.value.filter((v) => v !== currentRelease.value)
);

const groupedRoutes = computed(() => {
  const routes = routing.value?.model_routes || {};
  const map = new Map();
  for (const [model, upstream] of Object.entries(routes)) {
    const key = String(upstream || "默认上游");
    if (!map.has(key)) map.set(key, []);
    map.get(key).push(model);
  }
  return Array.from(map.entries()).map(([upstream, models]) => ({ upstream, models }));
});

const svcLogMap = {
  "strata-a": "strata-llm",
  "strata-b": "strata-server-out",
  "rag-proxy": "rag-proxy-out",
  "face-service": "face-service",
  "health-watchdog": "health-watchdog",
  "infra-agent": "infra-agent-out",
  "tts-tunnel": "tts-tunnel-err",
};

function fmtProcDetail(detail) {
  const s = String(detail || "-").trim();
  if (store.isAdmin) return s;
  // Strip raw PID for non-admin guests while keeping clean uptime info
  const cleaned = s.replace(/^pid\s+\d+\s*,\s*/i, "");
  if (/^uptime\s+/i.test(cleaned)) {
    return "运行 " + cleaned.replace(/^uptime\s+/i, "").replace("days,", "天").replace("day,", "天");
  }
  if (/^not started$/i.test(cleaned)) return "未启动";
  return cleaned || "-";
}

function stateLabel(st) {
  if (st === "RUNNING") return "运行中";
  if (st === "STOPPED") return "已停止";
  if (st === "EXITED") return "已退出";
  if (st === "FATAL") return "异常";
  return st || "-";
}

async function loadReleases() {
  const r = await infraApi.releases();
  if (r.ok) releases.value = r.data;
}

async function loadRouting() {
  loadingRoute.value = true;
  const r = await infraApi.routing();
  loadingRoute.value = false;
  if (r.ok) routing.value = r.data;
}

async function doSvc(name, action) {
  if (!(await confirmAction(`${action} ${name}`, `确认对 ${name} 执行 ${action}？`, action === "stop"))) return;
  const r = await infraApi.serviceAction(name, action);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

async function doLlmPower(action) {
  const label = action === "unload" ? "卸载模型释放显存" : "重新加载模型";
  if (!(await confirmAction(label, `确认向 strata-a 发送 ${action}？`, action === "unload"))) return;
  const r = await infraApi.llmPower(action);
  if (!r.ok) return showToast("失败: " + r.error);
  showToast(r.data?.ok ? "操作完成" : "失败: " + (r.data?.error || r.data?.message || "请查看任务中心日志"));
}

async function doSwitchRel(version) {
  if (!(await confirmAction(`切换版本 ${version}`, `自动暂挂 watchdog、更新 current 软链并重启 strata-a？`))) return;
  const r = await infraApi.switchRelease(version, false);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

const diagLabels = {
  text_probe: "文本 3 题探活",
  vision_probe: "512² 视觉探活",
  ecosystem_probe: "7 节点探活",
  contract: "20/20 契约门禁",
  quick_bench: "并发压测 N=1/4",
};

async function runDiag(kind) {
  const r = await infraApi.runDiag(kind);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id, { label: diagLabels[kind] || kind });
}

onMounted(() => {
  loadReleases();
  loadRouting();
});
</script>

<template>
  <div class="sv-page" data-view="services">
    <h1 class="sr-only">服务与节点状态</h1>
    <!-- Bento Fleet Grid -->
    <section class="card" aria-label="核心服务" data-testid="services-fleet">
      <div class="card-h">
        <div class="sv-head-l">
          <h2>核心服务</h2>
          <span class="pill ok mono">{{ runningCount }} 运行</span>
          <span v-if="inactiveCount" class="pill mono">{{ inactiveCount }} 待机</span>
        </div>
        <div v-if="store.isAdmin" class="btn-row">
          <button class="btn sm warn" @click="doLlmPower('unload')">Unload 显存</button>
          <button class="btn sm ok" @click="doLlmPower('load')">Load 模型</button>
        </div>
      </div>

      <div v-if="!procs.length" class="muted" style="font-size:12.5px;padding:16px 0">暂无服务信息</div>
      <div v-else class="sv-grid" role="list">
        <div
          v-for="p in procs"
          :key="p.name"
          role="listitem"
          :data-service="p.name"
          :data-status="p.state"
          class="sv-tile"
          :class="{
            running: p.state === 'RUNNING',
            fatal: p.state === 'FATAL',
            idle: p.state !== 'RUNNING' && p.state !== 'FATAL',
          }"
        >
          <div class="sv-tile-top">
            <span class="sv-dot" :class="p.state === 'RUNNING' ? 'ok' : p.state === 'FATAL' ? 'err' : 'muted'"></span>
            <strong class="sv-name mono">{{ p.name }}</strong>
            <span class="sv-st">{{ stateLabel(p.state) }}</span>
          </div>
          <div class="sv-detail mono">{{ fmtProcDetail(p.detail) }}</div>
          <div v-if="store.isAdmin" class="sv-acts">
            <button type="button" class="btn sm" :aria-label="`重启 ${p.name}`" :data-testid="`svc-restart-${p.name}`" @click="doSvc(p.name, 'restart')">重启</button>
            <button type="button" class="btn sm" :aria-label="`启动 ${p.name}`" :data-testid="`svc-start-${p.name}`" @click="doSvc(p.name, 'start')">启动</button>
            <button type="button" class="btn sm danger" :aria-label="`停止 ${p.name}`" :data-testid="`svc-stop-${p.name}`" @click="doSvc(p.name, 'stop')">停止</button>
            <button v-if="svcLogMap[p.name]" type="button" class="btn sm" :aria-label="`查看 ${p.name} 日志`" @click="jumpToLog(svcLogMap[p.name])">日志</button>
          </div>
        </div>
      </div>
    </section>

    <!-- Bento Row 2: Downstream Probes (7fr) + Routing & Active Release Stack (5fr) -->
    <div class="sv-bento sec-gap">
      <section class="card">
        <div class="card-h">
          <h2>下游与跨节点探活</h2>
          <button class="btn sm" :disabled="loadingRoute" @click="loadRouting">
            {{ loadingRoute ? "探测中…" : "重新探测" }}
          </button>
        </div>
        <div v-if="!(routing?.endpoints || []).length" class="muted" style="font-size:12.5px;padding:16px 0">加载中…</div>
        <div v-else class="sv-ep-grid">
          <div v-for="ep in routing?.endpoints || []" :key="ep.id" class="sv-ep-tile">
            <div class="sv-ep-top">
              <span class="sv-dot" :class="ep.ok ? 'ok' : 'err'"></span>
              <strong class="sv-ep-name">{{ ep.name }}</strong>
              <span class="sv-kind mono">{{ ep.kind }}</span>
            </div>
            <div class="sv-ep-foot mono">
              <span class="pill" :class="ep.ok ? 'ok' : 'err'">
                {{ ep.ok ? `HTTP ${ep.code}` : (ep.code ? `HTTP ${ep.code}` : "离线") }}
              </span>
              <span class="muted">{{ ep.ms != null ? ep.ms + "ms" : "-" }}</span>
            </div>
          </div>
        </div>
      </section>

      <div class="sv-side-stack">
        <!-- Grouped Model Routes -->
        <section class="card">
          <div class="card-h">
            <h2>网关模型路由</h2>
            <div class="btn-row">
              <span class="pill" :class="routing?.flags?.least_load_routing ? 'ok' : ''">
                {{ routing?.flags?.least_load_routing ? "最小负载" : "静态路由" }}
              </span>
              <span v-if="routing?.flags?.thinking_budget_guard" class="pill info">思考守卫</span>
            </div>
          </div>
          <div v-if="!groupedRoutes.length" class="muted" style="font-size:12.5px">暂无路由</div>
          <div v-else class="sv-route-groups">
            <div v-for="g in groupedRoutes" :key="g.upstream" class="sv-rg">
              <div class="sv-rg-up muted">{{ g.upstream }}</div>
              <div class="sv-rg-chips">
                <span v-for="m in g.models" :key="m" class="sv-model-chip mono">{{ m }}</span>
              </div>
            </div>
          </div>
        </section>

        <!-- Active Engine Release Card (Historical builds folded cleanly!) -->
        <section class="card">
          <div class="card-h">
            <h2>引擎运行版本</h2>
            <button
              v-if="standbyReleases.length"
              type="button"
              class="btn sm"
              :aria-expanded="showAllReleases"
              data-testid="toggle-releases"
              @click="showAllReleases = !showAllReleases"
            >
              {{ showAllReleases ? "收起历史" : `历史版本 (${standbyReleases.length})` }}
            </button>
          </div>
          <div v-if="currentRelease" class="sv-rel-active">
            <div class="sv-rel-row">
              <span class="sv-dot ok"></span>
              <strong class="mono sv-rel-name">{{ currentRelease.name || currentRelease.version }}</strong>
              <span class="pill ok">当前</span>
            </div>
            <div class="sv-rel-meta mono">
              <span v-if="currentRelease.build?.version">{{ currentRelease.build.version }}</span>
              <span v-if="currentRelease.build?.built_at">· {{ String(currentRelease.build.built_at).slice(0, 16).replace("T", " ") }}</span>
            </div>
            <div class="sv-rel-tags">
              <span v-if="currentRelease.has_strata" class="pill ok">strata</span>
              <span v-if="currentRelease.has_vision" class="pill info">vision</span>
            </div>
          </div>
          <div v-else class="muted" style="font-size:12.5px">暂无版本信息</div>
        </section>
      </div>
    </div>

    <!-- One-Click Ops Diagnostics (Admin Only) -->
    <section v-if="store.isAdmin" class="card sec-gap">
      <div class="card-h">
        <h2>一键运维巡检</h2>
        <div class="btn-row">
          <button class="btn sm ok" @click="runDiag('text_probe')">文本 3 题探活</button>
          <button class="btn sm" @click="runDiag('vision_probe')">512² 视觉探活</button>
          <button class="btn sm" @click="runDiag('ecosystem_probe')">7 节点探活</button>
          <button class="btn sm primary" @click="runDiag('contract')">20/20 契约门禁</button>
          <button class="btn sm warn" @click="runDiag('quick_bench')">并发压测 (N=1/4)</button>
        </div>
      </div>
    </section>

    <!-- Collapsible Standby Release List -->
    <section v-if="showAllReleases && standbyReleases.length" class="card sec-gap">
      <div class="card-h">
        <h2>历史待机版本</h2>
        <span class="muted mono" style="font-size:12px">{{ standbyReleases.length }} 个版本</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>版本目录</th>
              <th>构建版本</th>
              <th>组件</th>
              <th>构建时间</th>
              <th v-if="store.isAdmin">操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="v in standbyReleases" :key="v.name || v.version">
              <td class="mono"><strong>{{ v.name || v.version }}</strong></td>
              <td class="mono muted">
                {{ v.build?.version || "-" }}
                <span v-if="store.isAdmin && v.build?.git_sha">({{ v.build.git_sha.slice(0, 8) }})</span>
              </td>
              <td>
                <div class="btn-row">
                  <span v-if="v.has_strata" class="pill ok">strata</span>
                  <span v-if="v.has_vision" class="pill info">vision</span>
                </div>
              </td>
              <td class="mono muted">{{ (v.build?.built_at || "").slice(0, 16).replace("T", " ") || "-" }}</td>
              <td v-if="store.isAdmin">
                <button class="btn sm primary" @click="doSwitchRel(v.name || v.version)">切换</button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>

<style scoped>
.sv-page { display: flex; flex-direction: column; }
.sv-head-l { display: flex; align-items: center; gap: 8px; }
.sv-head-l h2 { margin: 0; }

/* Fleet Status Bento Grid */
.sv-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
  gap: 10px;
}
.sv-tile {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 12px 14px;
  border-radius: 13px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  transition: border-color .15s ease, transform .15s ease;
}
.sv-tile:hover { border-color: var(--border-strong, var(--border)); transform: translateY(-1px); }
.sv-tile.idle { opacity: 0.68; }
.sv-tile-top { display: flex; align-items: center; gap: 8px; }
.sv-name { font-size: 13px; color: var(--text); flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sv-st { font-size: 11px; color: var(--text-muted); flex-shrink: 0; }
.sv-detail { font-size: 11.5px; color: var(--text-subtle); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sv-acts { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 4px; padding-top: 7px; border-top: 1px solid var(--border); }

.sv-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.sv-dot.ok { background: #0e9f6e; box-shadow: 0 0 0 3px rgba(14, 159, 110, 0.16); }
.sv-dot.err { background: #dc2626; box-shadow: 0 0 0 3px rgba(220, 38, 38, 0.14); }
.sv-dot.muted { background: var(--text-subtle); opacity: 0.55; }

/* Row 2 Bento */
.sv-bento {
  display: grid;
  grid-template-columns: minmax(0, 7fr) minmax(0, 5fr);
  gap: 16px;
  align-items: start;
}
.sv-side-stack { display: flex; flex-direction: column; gap: 16px; }

/* Downstream Probe Tiles */
.sv-ep-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}
.sv-ep-tile {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10px;
  padding: 12px 14px;
  border-radius: 13px;
  background: var(--surface-2);
  border: 1px solid var(--border);
}
.sv-ep-top { display: flex; align-items: center; gap: 7px; }
.sv-ep-name { font-size: 13px; color: var(--text); flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sv-kind { font-size: 10.5px; color: var(--text-subtle); background: var(--surface); padding: 1px 6px; border-radius: 6px; border: 1px solid var(--border); }
.sv-ep-foot { display: flex; align-items: center; justify-content: space-between; font-size: 11.5px; }

/* Grouped Routes */
.sv-route-groups { display: flex; flex-direction: column; gap: 10px; }
.sv-rg { display: flex; flex-direction: column; gap: 7px; }
.sv-rg-up { font-size: 11.5px; font-weight: 600; }
.sv-rg-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.sv-model-chip {
  font-size: 12px;
  font-weight: 600;
  color: var(--text);
  padding: 4px 10px;
  border-radius: 999px;
  background: var(--surface-2);
  border: 1px solid var(--border);
}

/* Active Release Card */
.sv-rel-active { display: flex; flex-direction: column; gap: 7px; }
.sv-rel-row { display: flex; align-items: center; gap: 8px; }
.sv-rel-name { font-size: 13.5px; color: var(--text); flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sv-rel-meta { font-size: 11.5px; color: var(--text-muted); }
.sv-rel-tags { display: flex; gap: 6px; margin-top: 2px; }

@media (max-width: 960px) {
  .sv-bento { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .sv-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .sv-tile { padding: 10px 11px; }
  .sv-name { font-size: 12px; }
  .sv-ep-grid { grid-template-columns: 1fr; }
}
</style>
