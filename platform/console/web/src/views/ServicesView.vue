<script setup>
import { computed, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import { confirmAction, showToast, store, watchJob } from "../stores/console";

const releases = ref([]);
const pluginsRaw = ref("加载中...");

const ALLOWED = new Set(["strata-a", "face-service", "health-watchdog", "tts-tunnel", "rag-proxy"]);

const supEntries = computed(() => Object.entries(store.overview?.supervisor || {}));
const clusterRows = computed(() => {
  const svcs = store.overview?.cluster?.services || [];
  const minio = store.overview?.gateway?.infer_store || {};
  return [
    ...svcs.map((s) => ({
      name: `${s.id} (${s.label})`,
      group: s.group,
      up: !!s.up,
      lat: s.latency_ms != null ? `${s.latency_ms.toFixed(1)} ms` : "-",
      note: s.up ? s.health?.model || s.health?.data?.model?.model || "OK" : s.error || "离线",
    })),
    {
      name: `MinIO (${minio.bucket || "qwen-3.8-flash"})`,
      group: "存储",
      up: !!minio.minio_ok,
      lat: "-",
      note: `已传 ${minio.segments_uploaded ?? 0}/${minio.segments_total ?? 0} · 待传 ${minio.pending_upload ?? 0}`,
    },
  ];
});

async function loadReleases() {
  const r = await infraApi.releases();
  if (!r.ok) return;
  releases.value = r.data.releases || [];
  pluginsRaw.value = r.data.plugins?.raw || "-";
}

async function svcAction(name, action) {
  if (!(await confirmAction(`${action} ${name}`, `确认对 ${name} 执行 ${action}？`, action === "stop"))) return;
  const r = await infraApi.serviceAction(name, action);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

async function llmPower(action) {
  if (!(await confirmAction(`LLM ${action}`, action === "unload" ? "卸载模型释放显存。" : "重新加载模型。", action === "unload"))) return;
  const r = await infraApi.llmPower(action);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

async function switchRel(ver) {
  if (!(await confirmAction("切换引擎版本", `切换 releases/current 至 ${ver} 并重启 strata-a？`))) return;
  const r = await infraApi.switchRelease(ver, false);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

onMounted(loadReleases);
</script>

<template>
  <div>
    <div class="card">
      <div class="card-h">
        <h2>本机托管进程（Supervisord）</h2>
        <div class="actions">
          <button class="btn btn-warn btn-sm" @click="llmPower('unload')">卸载 LLM 显存</button>
          <button class="btn btn-primary btn-sm" @click="llmPower('load')">加载 LLM</button>
        </div>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>服务</th><th>状态</th><th>进程信息</th><th>操作</th></tr></thead>
          <tbody>
            <tr v-for="[name, st] in supEntries" :key="name">
              <td class="mono"><b>{{ name }}</b></td>
              <td>
                <span class="badge" :class="st.state === 'RUNNING' ? 'ok' : st.state === 'STOPPED' || st.state === 'EXITED' ? 'warn' : 'bad'">{{ st.state }}</span>
              </td>
              <td class="mono muted">{{ st.info }}</td>
              <td>
                <div v-if="ALLOWED.has(name)" class="actions">
                  <button class="btn btn-xs" @click="svcAction(name, 'restart')">重启</button>
                  <button v-if="st.state === 'RUNNING'" class="btn btn-danger btn-xs" @click="svcAction(name, 'stop')">停止</button>
                  <button v-else class="btn btn-primary btn-xs" @click="svcAction(name, 'start')">启动</button>
                </div>
                <span v-else class="muted">-</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card sec-gap">
      <div class="card-h"><h2>外部与集群节点</h2></div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>节点</th><th>分组</th><th>状态</th><th>延迟</th><th>详情</th></tr></thead>
          <tbody>
            <tr v-for="r in clusterRows" :key="r.name">
              <td class="mono"><b>{{ r.name }}</b></td>
              <td><span class="badge">{{ r.group }}</span></td>
              <td><span class="badge" :class="r.up ? 'ok' : 'bad'">{{ r.up ? "在线" : "离线" }}</span></td>
              <td class="mono">{{ r.lat }}</td>
              <td class="muted mono" style="max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" :title="r.note">{{ r.note }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>引擎版本（releases/）</h2>
          <button class="btn btn-sm" @click="loadReleases">刷新</button>
        </div>
        <div v-for="rel in releases" :key="rel.name" class="rel-item" :class="{ current: rel.is_current }">
          <div class="card-h" style="margin-bottom:4px">
            <div class="mono" style="display:flex;align-items:center;gap:8px">
              <b>{{ rel.name }}</b>
              <span v-if="rel.is_current" class="badge ok">当前</span>
            </div>
            <button v-if="!rel.is_current" class="btn btn-primary btn-xs" @click="switchRel(rel.name)">切换</button>
          </div>
          <div class="muted mono">{{ String(rel.build?.git_sha || "-").slice(0, 12) }} · {{ rel.build?.built_at || "-" }}</div>
          <div class="muted" style="margin-top:3px">{{ rel.build?.notes || "" }}</div>
        </div>
      </div>

      <div class="card">
        <div class="card-h"><h2>CUDA 插件算子</h2></div>
        <pre class="term" style="max-height:280px">{{ pluginsRaw }}</pre>
      </div>
    </div>
  </div>
</template>

<style scoped>
.rel-item { padding: 12px 14px; border-radius: 10px; border: 1px solid var(--st-line); background: var(--st-bg); margin-bottom: 10px; }
.rel-item:last-child { margin-bottom: 0; }
.rel-item.current { border-color: var(--ok); background: var(--st-surface); }
</style>
