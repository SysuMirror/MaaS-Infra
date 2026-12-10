<script setup>
import { computed, onMounted, reactive, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { confirmAction, refreshOverview, showToast, store } from "../stores/console";
import DonutChart from "../components/DonutChart.vue";
import GlassInput from "../components/ui/GlassInput.vue";
import GlassSelect from "../components/ui/GlassSelect.vue";

const storage = ref(null);
const config = ref(null);
const admins = ref([]);
const newAdminSub = ref("");
const newAdminName = ref("");
const envDiff = ref("");

const gov = reactive({
  maintenance_mode: false,
  maintenance_message: "",
  max_inflight: 64,
  max_inflight_per_client: 48,
  long_ctx_max: 2,
  long_ctx_max_queue: 8,
  long_ctx_max_wait_s: 90,
});

const thresh = reactive({});
const envVals = reactive({});

const threshMeta = [
  { key: "gpu_temp_warn_c", label: "GPU 温度告警", unit: "°C" },
  { key: "gpu_temp_crit_c", label: "GPU 温度严重", unit: "°C" },
  { key: "gpu_vram_warn_pct", label: "显存告警", unit: "%" },
  { key: "gpu_vram_crit_pct", label: "显存严重", unit: "%" },
  { key: "kv_warn_pct", label: "KV 缓存告警", unit: "%" },
  { key: "ram_warn_pct", label: "内存告警", unit: "%" },
  { key: "ram_crit_pct", label: "内存严重", unit: "%" },
  { key: "fd_warn_pct", label: "FD 句柄告警", unit: "%" },
  { key: "conn_warn_pct", label: "网关连接告警", unit: "%" },
];

const editableEnvEntries = computed(() => {
  const m = config.value?.editable_env_keys || {};
  return Object.entries(m).map(([key, allowed]) => ({
    key,
    options: Array.isArray(allowed)
      ? [{ value: "", label: "(未设置)" }, ...allowed.map((opt) => ({ value: String(opt), label: String(opt) }))]
      : null,
  }));
});

const storageDonut = computed(() =>
  (storage.value?.directories || []).map((d) => ({
    label: d.desc || d.label || d.key,
    count: Math.round(((d.size_mb ?? d.mb ?? 0) / 1024) * 10) / 10,
  }))
);

const homeDisk = computed(() => storage.value?.home_disk || {});
const visionTmpMb = computed(() => storage.value?.vision_tmp?.size_mb ?? storage.value?.vision_tmp?.mb ?? 0);

watch(
  () => store.overview?.governance,
  (g) => {
    if (!g) return;
    gov.maintenance_mode = !!g.maintenance_mode;
    gov.maintenance_message = g.maintenance_message || "";
    gov.max_inflight = g.max_inflight ?? 64;
    gov.max_inflight_per_client = g.max_inflight_per_client ?? 48;
    gov.long_ctx_max = g.long_ctx_max ?? 2;
    gov.long_ctx_max_queue = g.long_ctx_max_queue ?? 8;
    gov.long_ctx_max_wait_s = g.long_ctx_max_wait_s ?? 90;
  },
  { immediate: true }
);

watch(
  () => store.overview?.alert_summary?.thresholds,
  (t) => {
    if (t && !Object.keys(thresh).length) Object.assign(thresh, t);
  },
  { immediate: true }
);

async function loadAll() {
  infraApi.config().then((cf) => {
    if (cf.ok) {
      config.value = cf.data;
      const curEnv = cf.data.llm?.env || cf.data.llm_env || {};
      for (const k of Object.keys(cf.data.editable_env_keys || {})) {
        envVals[k] = curEnv[k] ?? "";
      }
    }
  });
  infraApi.admins().then((ad) => {
    if (ad.ok) {
      admins.value = Array.isArray(ad.data) ? ad.data : (ad.data?.admins || []);
    }
  });
  infraApi.storage(false).then((st) => {
    if (st.ok) storage.value = st.data;
  });
}

async function saveGov() {
  const r = await infraApi.updateGatewayGov({ ...gov });
  if (!r.ok) return showToast("保存失败: " + r.error);
  showToast("网关治理已热生效");
  refreshOverview();
}

async function toggleMaint() {
  const next = !gov.maintenance_mode;
  if (next && !(await confirmAction("开启维护模式", "开启后外部 /v1/* 请求将直接返回 503，/infra 控制台不受影响。", true))) return;
  gov.maintenance_mode = next;
  await saveGov();
}

async function runClean(target, label) {
  if (!(await confirmAction("执行清理", `确认清理 ${label}？`, true))) return;
  const r = await infraApi.cleanup(target);
  if (!r.ok) return showToast("失败: " + r.error);
  showToast(`已释放 ${r.data.freed_mb} MB（${r.data.removed} 项）`);
  const st = await infraApi.storage(true);
  if (st.ok) storage.value = st.data;
}

async function saveThresh() {
  const r = await infraApi.saveAlertThresholds({ ...thresh });
  if (!r.ok) return showToast("失败: " + r.error);
  showToast("告警阈值已更新");
  refreshOverview();
}

async function saveEnv(dryRun) {
  if (!dryRun && !(await confirmAction("应用环境变量", "将写入 strata-a 环境变量配置（需重启 strata-a 生效）。"))) return;
  const clean = {};
  for (const [k, v] of Object.entries(envVals)) {
    if (String(v).trim() !== "") clean[k] = String(v).trim();
  }
  const r = await infraApi.updateEnv(clean, dryRun);
  if (!r.ok) return showToast("失败: " + r.error);
  envDiff.value = (r.data.diff || []).join("\n") || "(无变更)";
  showToast(dryRun ? "已生成变更预览" : "配置已保存");
}

async function addAdmin() {
  const sub = newAdminSub.value.trim();
  if (!sub) return showToast("请输入用户 ID");
  const r = await infraApi.addAdmin(sub, newAdminName.value.trim());
  if (!r.ok) return showToast("失败: " + r.error);
  newAdminSub.value = "";
  newAdminName.value = "";
  showToast("已添加管理员");
  const ad = await infraApi.admins();
  if (ad.ok) admins.value = Array.isArray(ad.data) ? ad.data : (ad.data?.admins || []);
}

async function delAdmin(sub) {
  if (!(await confirmAction("移除管理员", `确认移除用户 ID ${sub} 的控制台免密权限？`, true))) return;
  const r = await infraApi.removeAdmin(sub);
  if (!r.ok) return showToast("失败: " + r.error);
  showToast("已移除");
  const ad = await infraApi.admins();
  if (ad.ok) admins.value = Array.isArray(ad.data) ? ad.data : (ad.data?.admins || []);
}

onMounted(loadAll);
</script>

<template>
  <div>
    <!-- Gateway Governance & Storage -->
    <div class="grid g-2">
      <div class="card">
        <div class="card-h">
          <h2>网关流控与维护模式</h2>
          <span class="pill" :class="gov.maintenance_mode ? 'err' : 'ok'">
            {{ gov.maintenance_mode ? "维护中 (503)" : "正常放行" }}
          </span>
        </div>
        <div class="grid g-3" style="margin-bottom:14px">
          <div class="field"><label>全局并发上限</label><GlassInput v-model="gov.max_inflight" type="number" mono suffix="路" /></div>
          <div class="field"><label>单客户并发上限</label><GlassInput v-model="gov.max_inflight_per_client" type="number" mono suffix="路" /></div>
          <div class="field"><label>长文本并发</label><GlassInput v-model="gov.long_ctx_max" type="number" mono suffix="路" /></div>
          <div class="field"><label>长文本排队上限</label><GlassInput v-model="gov.long_ctx_max_queue" type="number" mono suffix="个" /></div>
          <div class="field"><label>排队超时</label><GlassInput v-model="gov.long_ctx_max_wait_s" type="number" mono suffix="s" /></div>
          <div class="field"><label>维护提示语</label><GlassInput v-model="gov.maintenance_message" placeholder="可选提示文案…" /></div>
        </div>
        <div class="btn-row">
          <button class="btn primary" @click="saveGov">热更新参数</button>
          <button class="btn" :class="gov.maintenance_mode ? 'ok' : 'danger'" @click="toggleMaint">
            {{ gov.maintenance_mode ? "恢复放行" : "开启维护模式" }}
          </button>
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>存储占用与清理</h2>
          <span class="pill mono" :class="(homeDisk.pct || 0) > 85 ? 'err' : ''">
            {{ homeDisk.used_gib ?? "-" }} / {{ homeDisk.total_gib ?? "-" }} GiB ({{ homeDisk.pct ?? 0 }}%)
          </span>
        </div>
        <div style="margin-bottom:14px">
          <DonutChart
            :items="storageDonut"
            center-label="目录 GB"
            unit=" GB"
            :size="122"
          />
        </div>
        <div class="btn-row">
          <button class="btn sm" @click="runClean('vision_tmp', '视觉临时文件')">清视觉临时 ({{ visionTmpMb }} MB)</button>
          <button class="btn sm" @click="runClean('old_logs', '7 天前归档日志')">清 7 天前日志</button>
          <button class="btn sm" @click="runClean('pycache', 'Python 字节码缓存')">清 pycache</button>
        </div>
      </div>
    </div>

    <!-- Alert Thresholds & Env -->
    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h"><h2>告警阈值配置</h2></div>
        <div class="grid g-3" style="margin-bottom:14px">
          <div v-for="m in threshMeta" :key="m.key" class="field">
            <label>{{ m.label }}</label>
            <GlassInput v-model="thresh[m.key]" type="number" mono :suffix="m.unit" />
          </div>
        </div>
        <button class="btn primary" @click="saveThresh">保存阈值</button>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>引擎环境变量（白名单）</h2>
          <span class="pill">{{ editableEnvEntries.length }} 项可调</span>
        </div>
        <div class="grid g-2" style="margin-bottom:14px;max-height:265px;overflow:auto;padding-right:4px">
          <div v-for="item in editableEnvEntries" :key="item.key" class="field">
            <label class="mono" style="font-size:11px">{{ item.key }}</label>
            <GlassSelect
              v-if="item.options"
              v-model="envVals[item.key]"
              mono
              :options="item.options"
            />
            <GlassInput v-else v-model="envVals[item.key]" mono placeholder="(未设置)" />
          </div>
        </div>
        <div class="btn-row">
          <button class="btn" @click="saveEnv(true)">预览变更</button>
          <button class="btn primary" @click="saveEnv(false)">保存生效</button>
        </div>
        <pre v-if="envDiff" class="logbox" style="margin-top:10px;max-height:130px">{{ envDiff }}</pre>
      </div>
    </div>

    <!-- SSO Admin Whitelist -->
    <div class="card sec-gap">
      <div class="card-h">
        <h2>管理员 SSO 白名单</h2>
        <span class="pill ok">{{ admins.length }} 位管理员</span>
      </div>
      <div class="form-row" style="margin-bottom:14px">
        <GlassInput v-model="newAdminSub" width="200px" mono placeholder="主站用户 ID (sub)" />
        <GlassInput v-model="newAdminName" width="200px" placeholder="备注姓名" @enter="addAdmin" />
        <button class="btn primary" @click="addAdmin">添加</button>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>用户 ID</th><th>名称</th><th>添加人</th><th>时间</th><th></th></tr>
          </thead>
          <tbody>
            <tr v-if="!admins.length"><td colspan="5" class="muted">暂无绑定账号</td></tr>
            <tr v-for="a in admins" :key="a.sub">
              <td class="mono"><strong>{{ a.sub }}</strong></td>
              <td>{{ a.name || "-" }}</td>
              <td class="mono muted">{{ a.added_by || "-" }}</td>
              <td class="mono muted">{{ (a.added_at || "").slice(0, 19).replace("T", " ") }}</td>
              <td><button class="btn sm danger" @click="delAdmin(a.sub)">移除</button></td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>
