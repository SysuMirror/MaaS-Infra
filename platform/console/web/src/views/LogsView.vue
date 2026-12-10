<script setup>
import { nextTick, onMounted, onUnmounted, ref } from "vue";
import { infraApi } from "../api/client";
import { showToast, watchJob } from "../stores/console";

const LOG_OPTIONS = [
  ["strata-llm", "LLM 引擎 (qwen4-iq3-2gpu.log)"],
  ["strata-server-out", "LLM 包装层 stdout"],
  ["strata-server-err", "LLM 包装层 stderr"],
  ["rag-proxy-out", "网关 stdout"],
  ["rag-proxy-err", "网关 stderr"],
  ["face-service", "人脸 stdout"],
  ["face-service-err", "人脸 stderr"],
  ["health-watchdog", "看门狗日志"],
  ["tts-tunnel-err", "TTS 隧道 stderr"],
  ["supervisord", "Supervisord"],
  ["audit", "操作审计"],
];

const source = ref("strata-llm");
const lineCount = ref(200);
const query = ref("");
const autoTail = ref(false);
const logMeta = ref("-");
const logLines = ref([]);
const logBox = ref(null);

const benchmarks = ref([]);
const selectedBench = ref("");
const benchJson = ref("选择一份报告查看...");
const audits = ref([]);
let tailTimer = null;

function lineColor(ln) {
  const low = ln.toLowerCase();
  if (low.includes("error") || low.includes("traceback") || low.includes("fatal") || low.includes("fail")) return "#fca5a5";
  if (low.includes("warn")) return "#fcd34d";
  if (low.includes("[pass]") || low.includes("success") || low.includes("ready")) return "#86efac";
  return "";
}

async function loadLogs() {
  const r = await infraApi.logs(source.value, lineCount.value, query.value.trim());
  if (!r.ok) return;
  const d = r.data;
  logMeta.value = `${d.path} · ${(d.size_bytes / 1048576).toFixed(2)} MB · ${String(d.mtime || "-").replace("T", " ").slice(0, 19)} · ${d.matched ?? 0} 行${d.truncated_window ? " (末尾1MB)" : ""}`;
  logLines.value = d.lines || [];
  await nextTick();
  if (logBox.value) logBox.value.scrollTop = logBox.value.scrollHeight;
}

function downloadLog() {
  window.open(infraApi.logDownloadUrl(source.value, lineCount.value, query.value.trim()), "_blank");
}

async function loadBenchmarks() {
  const r = await infraApi.benchmarks();
  if (r.ok) benchmarks.value = r.data || [];
}

async function readBench() {
  if (!selectedBench.value) return;
  const r = await infraApi.readBenchmark(selectedBench.value);
  benchJson.value = r.ok ? JSON.stringify(r.data.data, null, 2) : "错误: " + r.error;
}

async function loadAudit() {
  const r = await infraApi.audit(40);
  if (r.ok) audits.value = r.data || [];
}

async function runDiag(kind) {
  const r = await infraApi.runDiag(kind);
  if (!r.ok) return showToast("启动失败: " + r.error);
  watchJob(r.data.id);
}

onMounted(() => {
  loadLogs();
  loadBenchmarks();
  loadAudit();
  tailTimer = setInterval(() => {
    if (autoTail.value) loadLogs();
  }, 3000);
});

onUnmounted(() => clearInterval(tailTimer));
</script>

<template>
  <div>
    <div class="card">
      <div class="card-h">
        <h2>实时日志</h2>
        <div class="actions">
          <select v-model="source" @change="loadLogs">
            <option v-for="[k, lbl] in LOG_OPTIONS" :key="k" :value="k">{{ lbl }}</option>
          </select>
          <select v-model.number="lineCount" @change="loadLogs">
            <option :value="100">100 行</option>
            <option :value="200">200 行</option>
            <option :value="500">500 行</option>
            <option :value="1000">1000 行</option>
          </select>
          <input v-model="query" type="text" placeholder="筛选关键词..." style="width:150px" @keydown.enter="loadLogs" />
          <label class="tail-chk"><input v-model="autoTail" type="checkbox" /> 自动刷新</label>
          <button class="btn btn-sm" @click="loadLogs">刷新</button>
          <button class="btn btn-sm" @click="downloadLog">下载</button>
        </div>
      </div>
      <div class="muted mono" style="margin-bottom:8px">{{ logMeta }}</div>
      <div ref="logBox" class="term">
        <div v-if="!logLines.length">(空)</div>
        <div v-for="(ln, i) in logLines" :key="i" :style="{ color: lineColor(ln) }">
          <span class="lno">{{ i + 1 }}</span>{{ ln }}
        </div>
      </div>
    </div>

    <div class="card sec-gap">
      <div class="card-h" style="margin-bottom:0">
        <h2>在线自检探针</h2>
        <div class="actions">
          <button class="btn btn-primary btn-sm" @click="runDiag('contract')">20 项契约检查</button>
          <button class="btn btn-sm" @click="runDiag('text_probe')">纯文本 temp=0 探针</button>
          <button class="btn btn-sm" @click="runDiag('vision_probe')">视觉 512² 探针</button>
        </div>
      </div>
    </div>

    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>压测报告</h2>
          <button class="btn btn-sm" @click="loadBenchmarks">刷新</button>
        </div>
        <div style="margin-bottom:10px">
          <select v-model="selectedBench" style="width:100%" @change="readBench">
            <option value="">选择报告...</option>
            <option v-for="b in benchmarks" :key="b.name" :value="b.name">{{ b.name }} ({{ b.size_kb }} KB)</option>
          </select>
        </div>
        <pre class="term" style="max-height:280px">{{ benchJson }}</pre>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>操作审计</h2>
          <button class="btn btn-sm" @click="loadAudit">刷新</button>
        </div>
        <div class="tbl-wrap" style="max-height:320px;overflow:auto">
          <table>
            <thead><tr><th>时间</th><th>动作</th><th>操作人</th><th>状态</th><th>详情</th></tr></thead>
            <tbody>
              <tr v-for="(a, i) in audits" :key="i">
                <td class="mono muted">{{ String(a.ts || "").replace("T", " ").slice(0, 19) }}</td>
                <td class="mono"><b>{{ a.action }}</b></td>
                <td class="mono muted">{{ a.actor || "-" }}</td>
                <td><span class="badge" :class="a.ok ? 'ok' : 'bad'">{{ a.ok ? "OK" : "FAIL" }}</span></td>
                <td class="mono muted">{{ a.detail || JSON.stringify(a.params || {}) }}</td>
              </tr>
              <tr v-if="!audits.length"><td colspan="5" class="muted">暂无记录</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.tail-chk { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: var(--st-ink-muted); cursor: pointer; }
.tail-chk input { accent-color: var(--st-accent); }
.lno { color: #64748b; user-select: none; display: inline-block; width: 38px; }
</style>
