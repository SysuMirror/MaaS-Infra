<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { jumpToLog, navigate, refreshAll, showToast, store, toggleAgentCenter, toggleTheme, watchJob } from "../stores/console";

const q = ref("");
const inputRef = ref(null);
const activeIdx = ref(0);

const actions = [
  { group: "导航", label: "全模态体验 · MiniCPM-o 5.5 对话/视频/语音/Computer Use", run: () => { window.location.href = "/omni"; } },
  { group: "导航", label: "总览 · 集群状态与告警", run: () => navigate("overview") },
  { group: "导航", label: "显卡 · GPU 监控、进程与切卡", run: () => navigate("gpu") },
  { group: "导航", label: "推理 · 延迟分位与 57 万请求浏览器", run: () => navigate("infer") },
  { group: "导航", label: "Token · 全站 Token 账本与各时期模型统计", run: () => navigate("tokens") },
  { group: "导航", label: "测试 · 并发 Prompt/Tool 与多 Claude 进程压测", admin: true, run: () => navigate("test") },
  { group: "导航", label: "服务 · 进程控制、路由表与巡检", run: () => navigate("services") },
  { group: "导航", label: "治理 · 流控维护、清理、告警与白名单", admin: true, run: () => navigate("governance") },
  { group: "导航", label: "日志 · 13 路实时日志与审计", admin: true, run: () => navigate("logs") },
  { group: "快捷操作", label: "打开运维Agent (⌘J)", admin: true, run: () => toggleAgentCenter(true) },
  { group: "快捷操作", label: "运行 20/20 契约门禁测试", admin: true, run: () => runDiag("contract") },
  { group: "快捷操作", label: "运行全生态 7 节点探活", admin: true, run: () => runDiag("ecosystem_probe") },
  { group: "快捷操作", label: "运行文本 3 题探活", admin: true, run: () => runDiag("text_probe") },
  { group: "快捷操作", label: "运行 512² 视觉探活", admin: true, run: () => runDiag("vision_probe") },
  { group: "快捷操作", label: "查看 LLM 引擎日志 (strata-llm)", admin: true, run: () => jumpToLog("strata-llm") },
  { group: "快捷操作", label: "查看网关错误日志 (rag-proxy-err)", admin: true, run: () => jumpToLog("rag-proxy-err") },
  { group: "快捷操作", label: "查看人脸服务日志 (face-service)", admin: true, run: () => jumpToLog("face-service") },
  { group: "系统", label: "立即刷新全部实时指标", run: () => { refreshAll(); showToast("已刷新"); } },
  { group: "系统", label: "切换浅色 / 深色主题", run: () => toggleTheme() },
];

async function runDiag(kind) {
  const r = await infraApi.runDiag(kind);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

const filtered = computed(() => {
  const base = store.isAdmin ? actions : actions.filter((a) => !a.admin);
  const kw = q.value.trim().toLowerCase();
  if (!kw) return base;
  return base.filter((a) => a.label.toLowerCase().includes(kw) || a.group.toLowerCase().includes(kw));
});

watch(
  () => store.cmdOpen,
  async (open) => {
    if (open) {
      q.value = "";
      activeIdx.value = 0;
      await nextTick();
      inputRef.value?.focus();
    }
  }
);

function exec(item) {
  store.cmdOpen = false;
  item.run();
}

function onKey(e) {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    store.cmdOpen = !store.cmdOpen;
    return;
  }
  if (!store.cmdOpen) return;
  if (e.key === "Escape") store.cmdOpen = false;
  else if (e.key === "ArrowDown") {
    e.preventDefault();
    activeIdx.value = (activeIdx.value + 1) % Math.max(1, filtered.value.length);
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    activeIdx.value = (activeIdx.value - 1 + Math.max(1, filtered.value.length)) % Math.max(1, filtered.value.length);
  } else if (e.key === "Enter" && filtered.value[activeIdx.value]) {
    e.preventDefault();
    exec(filtered.value[activeIdx.value]);
  }
}

onMounted(() => window.addEventListener("keydown", onKey));
onUnmounted(() => window.removeEventListener("keydown", onKey));
</script>

<template>
  <Transition name="modal-spring">
  <div v-if="store.cmdOpen" class="modal-mask" @click.self="store.cmdOpen = false">
    <div class="cmd-box">
      <input
        ref="inputRef"
        v-model="q"
        type="text"
        class="cmd-input"
        placeholder="搜索页面、日志、探活或快捷操作… (Esc 关闭)"
      />
      <div class="cmd-list">
        <div v-if="!filtered.length" class="muted" style="padding:16px;text-align:center;font-size:12.5px">无匹配命令</div>
        <button
          v-for="(item, idx) in filtered"
          :key="item.label"
          class="cmd-item"
          :class="{ active: idx === activeIdx }"
          @mouseenter="activeIdx = idx"
          @click="exec(item)"
        >
          <span class="pill" style="font-size:10.5px">{{ item.group }}</span>
          <span>{{ item.label }}</span>
        </button>
      </div>
    </div>
  </div>
  </Transition>
</template>
