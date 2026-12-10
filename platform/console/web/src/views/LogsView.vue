<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { store } from "../stores/console";

const sources = [
  { id: "strata-llm", label: "strata-llm (主引擎日志)" },
  { id: "strata-server-out", label: "strata-server stdout" },
  { id: "strata-server-err", label: "strata-server stderr" },
  { id: "rag-proxy-out", label: "rag-proxy stdout" },
  { id: "rag-proxy-err", label: "rag-proxy stderr" },
  { id: "face-service", label: "face-service stdout" },
  { id: "face-service-err", label: "face-service stderr" },
  { id: "health-watchdog", label: "health-watchdog" },
  { id: "tts-tunnel-err", label: "tts-tunnel stderr" },
  { id: "supervisord", label: "supervisord" },
  { id: "audit", label: "控制台审计日志" },
];

const source = ref("strata-llm");
const lines = ref(200);
const query = ref("");
const autoFollow = ref(false);
const logLines = ref([]);
const logMeta = ref("");
const logEl = ref(null);
const auditRows = ref([]);
const auditFilter = ref("");
let followTimer = null;

const downloadUrl = computed(() => infraApi.logDownloadUrl(source.value, lines.value, query.value));

const filteredAudit = computed(() => {
  const kw = auditFilter.value.trim().toLowerCase();
  if (!kw) return auditRows.value;
  return auditRows.value.filter(
    (a) =>
      (a.action || "").toLowerCase().includes(kw) ||
      (a.actor || "").toLowerCase().includes(kw) ||
      (a.detail || "").toLowerCase().includes(kw)
  );
});

function lineClass(txt) {
  const s = String(txt || "");
  const cls = [];
  if (/\b(error|exception|traceback|fatal|critical|failed)\b|HTTP\s+50\d/i.test(s)) cls.push("lv-err");
  else if (/\b(warn|warning|timeout|retry)\b|HTTP\s+(429|503)/i.test(s)) cls.push("lv-warn");
  else if (/\[PASS\]|started|ready/i.test(s)) cls.push("lv-ok");
  if (query.value.trim() && s.toLowerCase().includes(query.value.trim().toLowerCase())) cls.push("lv-hit");
  return cls.join(" ");
}

async function loadLog() {
  const r = await infraApi.logs(source.value, lines.value, query.value);
  if (!r.ok) {
    logLines.value = ["错误: " + r.error];
    return;
  }
  const d = r.data;
  const arr = (d.lines || []).length ? d.lines : ["(空)"];
  logLines.value = arr;
  logMeta.value = `${d.path || ""} · ${d.lines ? d.lines.length : 0} 行${d.size_bytes ? ` · ${(d.size_bytes / 1024).toFixed(1)} KB` : ""}`;
  if (autoFollow.value) {
    await nextTick();
    if (logEl.value) logEl.value.scrollTop = logEl.value.scrollHeight;
  }
}

async function loadAudit() {
  const r = await infraApi.audit(60);
  if (r.ok) auditRows.value = r.data || [];
}

watch(autoFollow, (on) => {
  clearInterval(followTimer);
  if (on) {
    loadLog();
    followTimer = setInterval(loadLog, 3000);
  }
});

watch(
  () => store.logTargetSource,
  (target) => {
    if (target && sources.some((s) => s.id === target)) {
      source.value = target;
      store.logTargetSource = "";
      loadLog();
    }
  },
  { immediate: true }
);

onMounted(() => {
  if (store.logTargetSource && sources.some((s) => s.id === store.logTargetSource)) {
    source.value = store.logTargetSource;
    store.logTargetSource = "";
  }
  loadLog();
  loadAudit();
});

onUnmounted(() => {
  clearInterval(followTimer);
});
</script>

<template>
  <div>
    <div class="card">
      <div class="card-h">
        <h2>实时日志查看</h2>
        <div class="btn-row">
          <select v-model="source" @change="loadLog">
            <option v-for="s in sources" :key="s.id" :value="s.id">{{ s.label }}</option>
          </select>
          <select v-model.number="lines" @change="loadLog">
            <option :value="100">100 行</option>
            <option :value="200">200 行</option>
            <option :value="500">500 行</option>
            <option :value="1000">1000 行</option>
          </select>
          <input v-model="query" type="text" placeholder="关键词过滤…" style="width:160px" @keydown.enter="loadLog" />
          <button class="btn sm primary" @click="loadLog">刷新</button>
          <button class="btn sm" :class="{ 'active-seg': autoFollow }" @click="autoFollow = !autoFollow">
            {{ autoFollow ? "跟随中 (3s)" : "自动跟随" }}
          </button>
          <a class="btn sm" :href="downloadUrl" target="_blank">下载</a>
        </div>
      </div>
      <div class="mono muted" style="font-size:11.5px;margin-bottom:8px">{{ logMeta }}</div>
      <div ref="logEl" class="logbox">
        <div v-for="(ln, idx) in logLines" :key="idx" class="log-line" :class="lineClass(ln)">{{ ln }}</div>
      </div>
    </div>

    <div class="card sec-gap">
      <div class="card-h">
        <h2>操作审计记录</h2>
        <div class="btn-row">
          <input v-model="auditFilter" type="text" placeholder="筛选动作 / 操作人…" style="width:170px" />
          <button class="btn sm" @click="loadAudit">刷新</button>
        </div>
      </div>
      <div style="overflow:auto;max-height:320px">
        <table>
          <thead>
            <tr><th>时间</th><th>操作人</th><th>动作</th><th>状态</th><th>详情</th></tr>
          </thead>
          <tbody>
            <tr v-if="!filteredAudit.length"><td colspan="5" class="muted">暂无审计记录</td></tr>
            <tr v-for="(a, i) in filteredAudit" :key="i">
              <td class="mono">{{ (a.ts || "").slice(0, 19).replace("T", " ") }}</td>
              <td class="mono">{{ a.actor || "-" }}</td>
              <td class="mono"><strong>{{ a.action }}</strong></td>
              <td><span class="pill" :class="a.ok ? 'ok' : 'err'">{{ a.ok ? "成功" : "失败" }}</span></td>
              <td class="mono muted">{{ a.detail || JSON.stringify(a.params || {}) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>
