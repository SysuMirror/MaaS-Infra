<script setup>
import { computed, onMounted, ref } from "vue";
import {
  bootAuth,
  logout,
  navigate,
  refreshAll,
  PUBLIC_ROUTES,
  ROUTES,
  setRefreshInterval,
  showToast,
  store,
  toggleTheme,
} from "./stores/console";
import LoginView from "./views/LoginView.vue";
import OverviewView from "./views/OverviewView.vue";
import GpuView from "./views/GpuView.vue";
import InferView from "./views/InferView.vue";
import ServicesView from "./views/ServicesView.vue";
import GovernanceView from "./views/GovernanceView.vue";
import LogsView from "./views/LogsView.vue";
import ConfirmModal from "./components/ConfirmModal.vue";
import JobDrawer from "./components/JobDrawer.vue";
import OpsAgentDock from "./components/OpsAgentDock.vue";
import AgentOverlay from "./components/AgentOverlay.vue";
import RequestDrawer from "./components/RequestDrawer.vue";
import CommandPalette from "./components/CommandPalette.vue";
import GlassSelect from "./components/ui/GlassSelect.vue";
import Icon from "./components/ui/Icon.vue";

const refreshOptions = [
  { value: 3000, label: "3s 刷新" },
  { value: 5000, label: "5s 刷新" },
  { value: 15000, label: "15s 刷新" },
  { value: 0, label: "已暂停" },
];

const mobileMenuOpen = ref(false);

const viewMap = {
  overview: OverviewView,
  gpu: GpuView,
  infer: InferView,
  services: ServicesView,
  governance: GovernanceView,
  logs: LogsView,
};

const iconPaths = {
  overview: "M3 13h8V3H3v10zm0 8h8v-6H3v6zm10 0h8V11h-8v10zm0-18v6h8V3h-8z",
  gpu: "M4 6h16v12H4V6zm3 3v6h10V9H7zm2 2h2v2H9v-2zm4 0h2v2h-2v-2z",
  infer: "M3 17l6-6 4 4 8-8v5h2V3h-9v2h5l-6 6-4-4-7 7 1 3z",
  services: "M4 6h16v4H4V6zm0 8h16v4H4v-4zm2 1.5v1h2v-1H6zm0-8v1h2v-1H6z",
  governance: "M12 2L4 5v6.09c0 5.05 3.41 9.76 8 10.91 4.59-1.15 8-5.86 8-10.91V5l-8-3z",
  logs: "M4 5h16v2H4V5zm0 4h16v2H4V9zm0 4h12v2H4v-2zm0 4h9v2H4v-2z",
};

const visibleRoutes = computed(() => (store.isAdmin ? ROUTES : ROUTES.filter((r) => PUBLIC_ROUTES.has(r.id))));
const activeComponent = computed(() => viewMap[store.route] || OverviewView);
const isHub = computed(() => store.route === "overview");

const statusInfo = computed(() => {
  const d = store.overview;
  if (!d) return { cls: "warn", text: "连接中…" };
  const alerts = d.alert_summary?.alerts || [];
  const hasCrit = alerts.some((a) => a.severity === "critical");
  const llmUp = !!d.llm_live?.reachable && d.llm_live?.loaded !== false;
  if (hasCrit) return { cls: "err", text: `${alerts.length} 告警` };
  if (alerts.length) return { cls: "warn", text: `${alerts.length} 告警` };
  return { cls: llmUp ? "ok" : "warn", text: llmUp ? "运行中" : "未加载" };
});

const actorLabel = computed(() => {
  const me = store.me;
  if (!me) return "";
  return me.sso_user?.name || me.actor || "";
});

function onIntervalChange(val) {
  setRefreshInterval(Number(val));
}

async function onManualRefresh() {
  await refreshAll();
  showToast("已刷新");
}

onMounted(() => {
  bootAuth();
});
</script>

<template>
  <div class="ambient-canvas" aria-hidden="true"></div>

  <div v-if="store.booted" class="app-root">
    <!-- Floating Capsule Topbar: hidden on Desktop Hub (left floating glass card takes over), visible on sub-pages & mobile -->
    <div class="topbar-wrap" :class="{ 'mobile-only': isHub }">
      <header class="topbar">
        <div class="brand" @click="navigate('overview')">
          <img :src="'/web/logo.svg'" alt="" @error="$event.target.style.display = 'none'" />
          <span class="brand-full">SysuMirror</span>
          <span class="brand-short">Infra</span>
        </div>

        <nav class="nav desktop-only">
          <button
            v-for="r in visibleRoutes"
            :key="r.id"
            class="nav-btn"
            :class="{ active: store.route === r.id }"
            @click="navigate(r.id)"
          >
            {{ r.label }}
          </button>
        </nav>

        <div class="spacer"></div>

        <div class="top-right">
          <button class="btn sm cmd-trigger desktop-only" title="快捷命令 (⌘K)" @click="store.cmdOpen = true">
            <Icon name="search" :size="14" />
            <kbd>⌘K</kbd>
          </button>
          <div class="status-chip">
            <span class="dot" :class="statusInfo.cls"></span>
            <span>{{ statusInfo.text }}</span>
          </div>
          <GlassSelect
            class="desktop-only"
            size="sm"
            min-width="88px"
            :model-value="store.refreshMs"
            :options="refreshOptions"
            @change="onIntervalChange"
          />
          <button class="btn icon-btn" title="立即刷新" aria-label="立即刷新" @click="onManualRefresh">
            <Icon name="refresh" :size="15" />
          </button>
          <button
            class="btn icon-btn desktop-only"
            :title="store.theme === 'dark' ? '切换浅色主题' : '切换深色主题'"
            aria-label="切换主题"
            @click="toggleTheme"
          >
            <Icon :name="store.theme === 'dark' ? 'sun' : 'moon'" :size="15" />
          </button>
          <a class="btn icon-btn desktop-only" href="/#chat" title="返回主站" aria-label="返回主站">
            <Icon name="home" :size="15" />
          </a>
          <button v-if="store.isAdmin" class="btn icon-btn desktop-only" title="退出管理员" aria-label="退出管理员" @click="logout">
            <Icon name="logout" :size="15" />
          </button>
          <button v-else class="btn sm primary desktop-only" title="登录管理员解锁运维控制" @click="store.loginModalOpen = true">
            <Icon name="lock" :size="13" />
            <span>管理员</span>
          </button>
          <button class="btn icon-btn mobile-only" title="更多" aria-label="更多" @click="mobileMenuOpen = !mobileMenuOpen">
            <Icon name="more" :size="16" />
          </button>
        </div>
      </header>
    </div>

    <!-- Mobile utility popover -->
    <div v-if="mobileMenuOpen" class="mobile-menu-mask" @click="mobileMenuOpen = false">
      <div class="mobile-menu" @click.stop>
        <div v-if="actorLabel" class="mm-user">当前账号：<strong>{{ actorLabel }}</strong></div>
        <div class="mm-row">
          <span>刷新频率</span>
          <GlassSelect
            size="sm"
            min-width="96px"
            :model-value="store.refreshMs"
            :options="refreshOptions"
            @change="onIntervalChange"
          />
        </div>
        <div class="mm-actions">
          <button class="btn sm" @click="toggleTheme(); mobileMenuOpen = false">
            切换{{ store.theme === "dark" ? "浅色" : "深色" }}
          </button>
          <button class="btn sm" @click="store.cmdOpen = true; mobileMenuOpen = false">快捷命令</button>
          <a class="btn sm" href="/#chat">返回主站</a>
          <button v-if="store.isAdmin" class="btn sm danger" @click="mobileMenuOpen = false; logout()">退出管理员</button>
          <button v-else class="btn sm primary" @click="mobileMenuOpen = false; store.loginModalOpen = true">管理员登录</button>
        </div>
      </div>
    </div>

    <main class="shell" :class="{ 'hub-mode': isHub }">
      <Transition name="view-spring" mode="out-in">
        <component :is="activeComponent" :key="store.route" />
      </Transition>
    </main>

    <!-- Mobile floating frosted bottom tab bar -->
    <nav class="mobile-tabbar mobile-only" aria-label="移动端导航">
      <button
        v-for="r in visibleRoutes"
        :key="r.id"
        class="mtab"
        :class="{ active: store.route === r.id }"
        @click="navigate(r.id)"
      >
        <svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor" aria-hidden="true">
          <path :d="iconPaths[r.id]" />
        </svg>
        <span>{{ r.label }}</span>
      </button>
    </nav>

    <ConfirmModal />
    <JobDrawer v-if="store.isAdmin" />
    <OpsAgentDock />
    <AgentOverlay />
    <RequestDrawer v-if="store.isAdmin" />
    <CommandPalette />
    <Transition name="modal-spring">
      <LoginView v-if="store.loginModalOpen" />
    </Transition>
    <Transition name="toast-spring">
      <div v-if="store.toastMsg" class="toast">{{ store.toastMsg }}</div>
    </Transition>
  </div>
</template>
