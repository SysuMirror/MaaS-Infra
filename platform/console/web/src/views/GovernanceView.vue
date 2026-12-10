<script setup>
import { computed, onMounted, reactive, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { confirmAction, refreshOverview, showToast, store } from "../stores/console";

const maintMsg = ref("系统维护升级中，请稍后重试");
const limits = reactive({ max_inflight_per_client: 48, long_ctx_tokens: 8192, long_ctx_max_queue: 8, long_ctx_max_wait_s: 90 });
const thresholds = reactive({});
const storage = ref(null);
const envSpec = ref({});
const envValues = reactive({});
const envDiff = ref("");
const admins = ref([]);
const newSub = ref("");
const newName = ref("");

const maintEnabled = computed(() => !!store.overview?.governance?.maintenance?.enabled);
const alertRules = computed(() => store.overview?.alert_summary?.rules || []);

const TH_LABELS = {
  gpu_vram_warn_pct: "显存告警(%)",
  gpu_temp_warn_c: "温度(°C)",
  ram_warn_pct: "内存(%)",
  fd_warn_pct: "FD(%)",
  conn_warn_pct: "连接(%)",
  kv_warn_pct: "KV(%)",
};

let initGov = false;
watch(
  () => store.overview,
  (ov) => {
    if (!ov || initGov) return;
    initGov = true;
    const g = ov.governance || {};
    if (g.maintenance?.message) maintMsg.value = g.maintenance.message;
    if (g.limits) Object.assign(limits, g.limits);
    if (ov.alert_summary?.thresholds) Object.assign(thresholds, ov.alert_summary.thresholds);
  },
  { immediate: true }
);

const maxDirMb = computed(() => Math.max(100, ...((storage.value?.directories || []).map((x) => x.size_mb))));

async function loadStorage(force = false) {
  const r = await infraApi.storage(force);
  if (r.ok) storage.value = r.data;
}

async function loadConfig() {
  const r = await infraApi.config();
  if (!r.ok) return;
  envSpec.value = r.data.editable_env_keys || {};
  const env = r.data.llm?.env || {};
  for (const k of Object.keys(envSpec.value)) envValues[k] = String(env[k] ?? "");
}

async function loadAdmins() {
  const r = await infraApi.admins();
  if (r.ok) admins.value = r.data || [];
}

async function toggleMaint() {
  const next = !maintEnabled.value;
  if (!(await confirmAction(next ? "开启维护模式" : "恢复服务", next ? `新推理请求将返回 503（"${maintMsg.value}"），在途请求不受影响。` : "恢复正常接流。", next))) return;
  const r = await infraApi.updateGatewayGov({ maintenance_enabled: next, maintenance_message: maintMsg.value });
  if (!r.ok) return showToast("失败: " + r.error);
  showToast(next ? "维护模式已开启" : "已恢复接流");
  refreshOverview();
}

async function saveLimits() {
  const r = await infraApi.updateGatewayGov({ ...limits });
  if (!r.ok) return showToast("失败: " + r.error);
  showToast("网关限流阈值已即时生效");
  refreshOverview();
}

async function saveThresholds() {
  const payload = {};
  for (const k of Object.keys(TH_LABELS)) payload[k] = Number(thresholds[k]);
  const r = await infraApi.saveAlertThresholds(payload);
  if (!r.ok) return showToast("失败: " + r.error);
  showToast("告警阈值已保存");
  refreshOverview();
}

async function cleanup(target) {
  const msg = target === "vision_stale_dirs" ? "删除历史空 /tmp/strata-vision-* 目录（不影响在线缓存）" : "清理多余旧配置备份（保留最新 10 份）";
  if (!(await confirmAction("确认清理", msg))) return;
  const r = await infraApi.cleanup(target);
  if (!r.ok) return showToast("失败: " + r.error);
  showToast("清理完成");
  loadStorage(true);
}

async function saveEnv(dryRun) {
  if (!dryRun && !(await confirmAction("保存配置", "写入 qwen4-iq3-2gpu.json，重启 strata-a 后生效。"))) return;
  const r = await infraApi.updateEnv({ ...envValues }, dryRun);
  if (!r.ok) { envDiff.value = "错误: " + r.error; return; }
  const diff = r.data.diff || [];
  envDiff.value = diff.length ? `${dryRun ? "[Diff]" : "[已保存]"} ${JSON.stringify(diff)}` : "无变更";
  showToast(diff.length ? (dryRun ? "已生成 Diff" : "已保存") : "无变更");
}

async function addAdmin() {
  if (!newSub.value.trim()) return showToast("请输入集市 ID");
  const r = await infraApi.addAdmin(newSub.value.trim(), newName.value.trim());
  if (!r.ok) return showToast("失败: " + r.error);
  newSub.value = "";
  newName.value = "";
  showToast("已添加");
  loadAdmins();
}

async function removeAdmin(sub) {
  if (!(await confirmAction("移除管理员", `将 ID=${sub} 移出白名单？`, true))) return;
  const r = await infraApi.removeAdmin(sub);
  if (!r.ok) return showToast("失败: " + r.error);
  showToast("已移除");
  loadAdmins();
}

onMounted(() => {
  loadStorage(false);
  loadConfig();
  loadAdmins();
});
</script>

<template>
  <div>
    <div class="grid g-2">
      <div class="card">
        <div class="card-h"><h2>网关限流与维护开关</h2></div>
        <div class="switch-row" :class="{ active: maintEnabled }" style="margin-bottom:12px">
          <div style="font-weight:600;font-size:13.5px">{{ maintEnabled ? "维护模式：已开启（拦截新推理）" : "维护模式：已关闭" }}</div>
          <button class="btn btn-sm" :class="maintEnabled ? 'btn-primary' : 'btn-danger'" @click="toggleMaint">
            {{ maintEnabled ? "关闭维护模式" : "开启维护模式" }}
          </button>
        </div>
        <div class="field"><label>维护返回文案</label><input v-model="maintMsg" type="text" /></div>
        <div class="grid g-2">
          <div class="field"><label>单户并发上限 (429)</label><input v-model.number="limits.max_inflight_per_client" type="number" min="0" max="512" /></div>
          <div class="field"><label>长文本阈值 (tok)</label><input v-model.number="limits.long_ctx_tokens" type="number" min="1024" max="500000" /></div>
          <div class="field"><label>长文本排队上限</label><input v-model.number="limits.long_ctx_max_queue" type="number" min="0" max="64" /></div>
          <div class="field"><label>长文本等待超时 (s)</label><input v-model.number="limits.long_ctx_max_wait_s" type="number" min="5" max="600" /></div>
        </div>
        <button class="btn btn-primary btn-sm" @click="saveLimits">热更新</button>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>告警规则与阈值</h2>
          <button class="btn btn-primary btn-sm" @click="saveThresholds">保存阈值</button>
        </div>
        <div class="tbl-wrap" style="margin-bottom:10px">
          <table>
            <thead><tr><th>规则</th><th>当前</th><th>阈值</th><th>状态</th></tr></thead>
            <tbody>
              <tr v-for="r in alertRules" :key="r.code">
                <td><b>{{ r.name }}</b></td>
                <td class="mono">{{ r.current }}</td>
                <td class="mono muted">{{ r.threshold }}</td>
                <td><span class="badge" :class="r.state === 'ok' ? 'ok' : r.state === 'critical' ? 'bad' : 'warn'">{{ r.state.toUpperCase() }}</span></td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="grid g-3">
          <div v-for="(lbl, k) in TH_LABELS" :key="k" class="field" style="margin-bottom:4px">
            <label>{{ lbl }}</label>
            <input v-model.number="thresholds[k]" type="number" />
          </div>
        </div>
      </div>
    </div>

    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>磁盘与缓存清理</h2>
          <div class="actions">
            <button class="btn btn-xs" @click="loadStorage(true)">重扫</button>
            <button class="btn btn-warn btn-xs" @click="cleanup('vision_stale_dirs')">清 Vision 空目录</button>
            <button class="btn btn-xs" @click="cleanup('old_backups')">清旧备份</button>
          </div>
        </div>
        <div v-if="storage" class="muted mono" style="margin-bottom:10px">
          主盘 {{ storage.home_disk.used_gib }}/{{ storage.home_disk.total_gib }}G ({{ storage.home_disk.pct }}%) ·
          /tmp {{ storage.tmp_disk.used_gib }}/{{ storage.tmp_disk.total_gib }}G ·
          Vision 空目录 {{ storage.vision_tmp.stale_empty_dirs }} / 缓存 {{ storage.vision_tmp.cache_mb }}MB
        </div>
        <div v-for="d in storage?.directories || []" :key="d.key" style="margin-bottom:8px">
          <div class="kv" style="border:none;padding:0">
            <span class="mono"><b>{{ d.key }}/</b> <span class="muted">{{ d.desc }}</span></span>
            <span class="mono">{{ d.size_mb >= 1024 ? `${(d.size_mb / 1024).toFixed(1)}G` : `${d.size_mb}M` }}</span>
          </div>
          <div class="bar" style="margin:3px 0">
            <div class="bar-fill" :style="{ width: Math.min(100, Math.round((d.size_mb * 100) / maxDirMb)) + '%' }"></div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>Strata 参数（白名单）</h2>
          <div class="actions">
            <button class="btn btn-xs" @click="saveEnv(true)">Diff</button>
            <button class="btn btn-primary btn-xs" @click="saveEnv(false)">保存</button>
          </div>
        </div>
        <div class="grid g-2">
          <div v-for="(spec, k) in envSpec" :key="k" class="field" style="margin-bottom:4px">
            <label class="mono">{{ k }}</label>
            <select v-if="Array.isArray(spec)" v-model="envValues[k]">
              <option v-for="o in spec" :key="o" :value="o">{{ o }}</option>
            </select>
            <input v-else v-model="envValues[k]" type="text" />
          </div>
        </div>
        <div v-if="envDiff" class="muted mono" style="margin-top:6px">{{ envDiff }}</div>
      </div>
    </div>

    <div class="card sec-gap">
      <div class="card-h">
        <h2>管理员白名单（SSO）</h2>
        <div class="actions">
          <input v-model="newSub" type="text" placeholder="集市 ID" style="width:120px" />
          <input v-model="newName" type="text" placeholder="名称" style="width:120px" />
          <button class="btn btn-primary btn-sm" @click="addAdmin">添加</button>
        </div>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>集市 ID</th><th>名称</th><th>添加方式</th><th>时间</th><th>操作</th></tr></thead>
          <tbody>
            <tr v-for="a in admins" :key="a.sub">
              <td class="mono"><b>{{ a.sub }}</b></td>
              <td>{{ a.name || "-" }}</td>
              <td class="mono muted">{{ a.added_by || "-" }}</td>
              <td class="mono muted">{{ String(a.added_at || "").replace("T", " ").slice(0, 16) }}</td>
              <td><button class="btn btn-danger btn-xs" @click="removeAdmin(a.sub)">移除</button></td>
            </tr>
            <tr v-if="!admins.length"><td colspan="5" class="muted">暂无白名单账号</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>

<style scoped>
.switch-row { display: flex; align-items: center; justify-content: space-between; gap: 14px; padding: 12px 14px; border-radius: 10px; border: 1px solid var(--st-line); background: var(--st-bg); }
.switch-row.active { border-color: var(--st-danger); background: var(--st-danger-tint); }
</style>
