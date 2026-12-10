<script setup>
import { computed, onMounted } from "vue";
import {
  bootAuth,
  logout,
  navigate,
  refreshAll,
  ROUTES,
  setRefreshInterval,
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

const VIEW_MAP = {
  overview: OverviewView,
  gpu: GpuView,
  infer: InferView,
  services: ServicesView,
  governance: GovernanceView,
  logs: LogsView,
};

const activeView = computed(() => VIEW_MAP[store.route] || OverviewView);
const activeTitle = computed(() => ROUTES.find((r) => r.id === store.route)?.label || "总览");
const alerts = computed(() => store.overview?.alert_summary?.alerts || []);
const healthClass = computed(() => (alerts.value.some((a) => a.severity === "critical") ? "bad" : alerts.value.length ? "warn" : "ok"));
const userLabel = computed(() => store.me?.sso_user?.name || store.me?.actor || "Admin");
const ram = computed(() => store.overview?.host?.ram || {});
const fds = computed(() => store.overview?.host?.fds || {});

onMounted(bootAuth);
</script>

<template>
  <LoginView v-if="store.booted && !store.authenticated" />

  <div v-else-if="store.authenticated" class="shell">
    <aside class="sidebar">
      <div class="brand">
        <img :src="'/web/logo.svg'" alt="" @error="$event.target.style.display = 'none'" />
        <span class="brand-name">SysuMirror</span>
      </div>

      <nav class="nav">
        <button v-for="r in ROUTES" :key="r.id" class="nav-item" :class="{ active: store.route === r.id }" @click="navigate(r.id)">
          <svg v-if="r.id === 'overview'" viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>
          <svg v-else-if="r.id === 'gpu'" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>
          <svg v-else-if="r.id === 'infer'" viewBox="0 0 24 24"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
          <svg v-else-if="r.id === 'services'" viewBox="0 0 24 24"><rect x="2" y="3" width="20" height="7" rx="2"/><rect x="2" y="14" width="20" height="7" rx="2"/><circle cx="6" cy="6.5" r=".8"/><circle cx="6" cy="17.5" r=".8"/></svg>
          <svg v-else-if="r.id === 'governance'" viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
          <svg v-else viewBox="0 0 24 24"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>
          <span>{{ r.label }}</span>
          <span v-if="r.id === 'overview' && alerts.length" class="nav-badge">{{ alerts.length }}</span>
        </button>
      </nav>

      <div class="sidebar-foot">
        <div class="sidebar-link" style="cursor:default;color:var(--st-ink);font-weight:500">
          <span class="dot ok"></span>
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{{ userLabel }}</span>
        </div>
        <a class="sidebar-link" href="/">
          <svg viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></svg>
          <span>返回对话页</span>
        </a>
        <button class="sidebar-link" @click="toggleTheme">
          <svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
          <span>{{ store.theme === "dark" ? "浅色主题" : "深色主题" }}</span>
        </button>
        <button class="sidebar-link" @click="logout">
          <svg viewBox="0 0 24 24"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>
          <span>退出</span>
        </button>
      </div>
    </aside>

    <div class="content-col">
      <header class="topbar">
        <div class="topbar-left">
          <span class="dot" :class="healthClass"></span>
          <h1 class="page-title">{{ activeTitle }}</h1>
          <span class="badge info mono">{{ store.overview?.services?.llm?.release || "-" }}</span>
          <span v-if="store.overview?.governance?.maintenance?.enabled" class="badge bad">维护模式</span>
        </div>
        <div class="topbar-right">
          <span class="stat-chip num">内存 <b>{{ ram.used_gib ?? "-" }}/{{ ram.total_gib ?? "-" }}G</b></span>
          <span class="stat-chip num">FD <b>{{ fds.open ?? 0 }}/{{ fds.soft ?? 1024 }}</b></span>
          <span class="stat-chip num">CPU <b>{{ store.overview?.host?.cpu_pct ?? 0 }}%</b></span>
          <div class="seg">
            <button :class="{ active: store.refreshMs === 3000 }" @click="setRefreshInterval(3000)">3s</button>
            <button :class="{ active: store.refreshMs === 5000 }" @click="setRefreshInterval(5000)">5s</button>
            <button :class="{ active: store.refreshMs === 0 }" @click="setRefreshInterval(0)">暂停</button>
          </div>
          <button class="btn btn-sm" @click="refreshAll">刷新</button>
        </div>
      </header>

      <main class="main">
        <JobDrawer />
        <component :is="activeView" />
      </main>
    </div>
  </div>

  <ConfirmModal />
  <div v-if="store.toastMsg" class="toast">{{ store.toastMsg }}</div>
</template>
