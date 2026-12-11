<script setup>
import { formatFlatKv } from "../utils/formatters";
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { store } from "../stores/console";
import GlassSelect from "../components/ui/GlassSelect.vue";
import GlassInput from "../components/ui/GlassInput.vue";
import GlassSwitch from "../components/ui/GlassSwitch.vue";

const sourceOptions = [
  { value: "strata-llm", label: "strata-llm (主引擎日志)" },
  { value: "strata-server-out", label: "strata-server stdout" },
  { value: "strata-server-err", label: "strata-server stderr" },
  { value: "rag-proxy-out", label: "rag-proxy stdout" },
  { value: "rag-proxy-err", label: "rag-proxy stderr" },
  { value: "face-service", label: "face-service stdout" },
  { value: "face-service-err", label: "face-service stderr" },
  { value: "health-watchdog", label: "health-watchdog" },
  { value: "infra-agent-out", label: "infra-agent stdout" },
  { value: "infra-agent-err", label: "infra-agent stderr" },
  { value: "tts-tunnel-err", label: "tts-tunnel stderr" },
  { value: "supervisord", label: "supervisord" },
  { value: "audit", label: "控制台审计日志" },
];

const lineOptions = [
  { value: 100, label: "100 行" },
  { value: 200, label: "200 行" },
  { value: 500, label: "500 行" },
  { value: 1000, label: "1000 行" },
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
    if (target && sourceOptions.some((s) => s.value === target)) {
      source.value = target;
      store.logTargetSource = "";
      loadLog();
    }
  },
  { immediate: true }
);

onMounted(() => {
  if (store.logTargetSource && sourceOptions.some((s) => s.value === store.logTargetSource)) {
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
          <GlassSelect v-model="source" size="sm" min-width="195px" :options="sourceOptions" @change="loadLog" />
          <GlassSelect v-model="lines" size="sm" min-width="88px" :options="lineOptions" @change="loadLog" />
          <GlassInput
            v-model="query"
            size="sm"
            search
            clearable
            width="180px"
            placeholder="关键词过滤…"
            @enter="loadLog"
            @clear="loadLog"
          />
          <button class="btn sm primary" @click="loadLog">刷新</button>
          <GlassSwitch v-model="autoFollow" label="自动跟随" />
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
          <GlassInput v-model="auditFilter" size="sm" search clearable width="200px" placeholder="筛选动作 / 操作人…" />
          <button class="btn sm" @click="loadAudit">刷新</button>
        </div>
      </div>
      <div class="table-wrap" style="max-height:320px">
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
              <td class="mono muted">{{ a.detail || formatFlatKv(a.params) || "-" }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>
