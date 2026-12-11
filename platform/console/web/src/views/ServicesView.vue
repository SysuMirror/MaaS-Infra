<script setup>
import { computed, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import { confirmAction, jumpToLog, showToast, store, watchJob } from "../stores/console";

const releases = ref(null);
const routing = ref(null);
const loadingRoute = ref(false);

const procs = computed(() => {
  const sup = store.overview?.supervisor;
  if (!sup) return [];
  if (Array.isArray(sup.processes)) return sup.processes;
  return Object.entries(sup)
    .filter(([, v]) => v && typeof v === "object" && "state" in v)
    .map(([name, v]) => ({ name, state: v.state, detail: v.info || v.detail || "-" }));
});

const releaseList = computed(() => releases.value?.releases || releases.value?.versions || []);

const svcLogMap = {
  "strata-a": "strata-llm",
  "strata-b": "strata-server-out",
  "rag-proxy": "rag-proxy-out",
  "face-service": "face-service",
  "health-watchdog": "health-watchdog",
  "infra-agent": "infra-agent-out",
  "tts-tunnel": "tts-tunnel-err",
};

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
  <div>
    <!-- Process Control Table -->
    <div class="card">
      <div class="card-h">
        <h2>进程管理 (Supervisord)</h2>
        <div v-if="store.isAdmin" class="btn-row">
          <button class="btn sm warn" @click="doLlmPower('unload')">Unload 显存</button>
          <button class="btn sm ok" @click="doLlmPower('load')">Load 模型</button>
        </div>
        <span v-else class="pill">只读监控</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>进程</th><th>状态</th><th>详情</th><th v-if="store.isAdmin">操作</th></tr>
          </thead>
          <tbody>
            <tr v-if="!procs.length"><td colspan="4" class="muted">暂无进程信息</td></tr>
            <tr v-for="p in procs" :key="p.name">
              <td class="mono"><strong>{{ p.name }}</strong></td>
              <td>
                <span class="pill" :class="p.state === 'RUNNING' ? 'ok' : p.state === 'FATAL' ? 'err' : 'warn'">
                  {{ p.state }}
                </span>
              </td>
              <td class="mono muted">{{ p.detail || "-" }}</td>
              <td v-if="store.isAdmin">
                <div class="btn-row">
                  <button class="btn sm" @click="doSvc(p.name, 'restart')">重启</button>
                  <button class="btn sm" @click="doSvc(p.name, 'start')">启动</button>
                  <button class="btn sm danger" @click="doSvc(p.name, 'stop')">停止</button>
                  <button
                    v-if="svcLogMap[p.name]"
                    class="btn sm"
                    @click="jumpToLog(svcLogMap[p.name])"
                  >
                    日志
                  </button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Gateway Routing & Downstream Endpoints -->
    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>下游与跨节点探测</h2>
          <button class="btn sm" :disabled="loadingRoute" @click="loadRouting">
            {{ loadingRoute ? "探测中…" : "重新探测" }}
          </button>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>服务节点</th><th>类型</th><th>状态</th><th>延迟</th></tr>
            </thead>
            <tbody>
              <tr v-if="!(routing?.endpoints || []).length"><td colspan="4" class="muted">加载中…</td></tr>
              <tr v-for="ep in routing?.endpoints || []" :key="ep.id">
                <td><strong>{{ ep.name }}</strong></td>
                <td><span class="pill">{{ ep.kind }}</span></td>
                <td>
                  <span class="pill" :class="ep.ok ? 'ok' : 'err'">
                    {{ ep.ok ? `HTTP ${ep.code}` : (ep.code ? `HTTP ${ep.code}` : "离线") }}
                  </span>
                </td>
                <td class="mono">{{ ep.ms != null ? ep.ms + "ms" : "-" }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>网关模型路由表</h2>
          <div class="btn-row">
            <span class="pill" :class="routing?.flags?.least_load_routing ? 'ok' : ''">
              {{ routing?.flags?.least_load_routing ? "最小负载路由" : "静态路由" }}
            </span>
            <span class="pill" :class="routing?.flags?.thinking_budget_guard ? 'info' : ''">
              {{ routing?.flags?.thinking_budget_guard ? "思考预算守卫" : "无守卫" }}
            </span>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>对外模型名</th><th>上游地址</th></tr>
            </thead>
            <tbody>
              <tr v-for="(up, m) in routing?.model_routes || {}" :key="m">
                <td class="mono"><strong>{{ m }}</strong></td>
                <td class="mono muted">{{ up }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- One-Click Ops Diagnostics (Admin Only) -->
    <div v-if="store.isAdmin" class="card sec-gap">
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
    </div>

    <!-- Immutable Release Switcher -->
    <div class="card sec-gap">
      <div class="card-h">
        <h2>引擎版本切换</h2>
        <span class="pill info mono">当前 {{ releases?.current || "-" }}</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>版本目录</th><th>构建版本 / SHA</th><th>组件</th><th>构建时间</th><th>状态</th><th v-if="store.isAdmin">操作</th></tr>
          </thead>
          <tbody>
            <tr v-if="!releaseList.length"><td colspan="6" class="muted">暂无可用版本</td></tr>
            <tr v-for="v in releaseList" :key="v.name || v.version">
              <td class="mono"><strong>{{ v.name || v.version }}</strong></td>
              <td class="mono muted">
                {{ v.build?.version || "-" }}
                <span v-if="v.build?.git_sha">({{ v.build.git_sha.slice(0, 8) }})</span>
              </td>
              <td>
                <div class="btn-row">
                  <span v-if="v.has_strata" class="pill ok">strata</span>
                  <span v-if="v.has_vision" class="pill info">vision</span>
                </div>
              </td>
              <td class="mono muted">{{ (v.build?.built_at || "").slice(0, 19).replace("T", " ") || "-" }}</td>
              <td><span class="pill" :class="(v.is_current || v.active) ? 'ok' : ''">{{ (v.is_current || v.active) ? "当前" : "待机" }}</span></td>
              <td v-if="store.isAdmin">
                <button v-if="!(v.is_current || v.active)" class="btn sm primary" @click="doSwitchRel(v.name || v.version)">切换</button>
                <span v-else class="muted">-</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>
