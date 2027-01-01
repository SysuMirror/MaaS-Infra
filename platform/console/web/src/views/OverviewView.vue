<script setup>
import Icon from "../components/ui/Icon.vue";
import { computed, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import {
  fmtMs,
  fmtNum,
  logout,
  navigate,
  openRequestDrawer,
  refreshAll,
  PUBLIC_ROUTES,
  ROUTES,
  showToast,
  store,
  toggleTheme,
  watchJob,
} from "../stores/console";
import TopologyMap from "../components/TopologyMap.vue";
import { routeIconPath } from "../utils/icons";

const visibleRoutes = computed(() => (store.isAdmin ? ROUTES : ROUTES.filter((r) => PUBLIC_ROUTES.has(r.id))));
const ov = computed(() => store.overview || {});
const ts = computed(() => store.timeseries || {});
const alerts = computed(() => ov.value.alert_summary?.alerts || []);
const hasCrit = computed(() => alerts.value.some((a) => a.severity === "critical"));
const routing = ref(null);

const tabMap = { cluster: "services", gov: "governance" };

const gpus = computed(() => ov.value.gpus || []);
const sparkCard = computed(() => (ov.value.cluster?.spark?.cards || [])[0] || null);
const llm = computed(() => ov.value.llm_live || {});
const lt = computed(() => llm.value.last_timings || {});
const conc = computed(() => llm.value.concurrency || {});
const slots = computed(() => conc.value.slots || []);
const busySlots = computed(() => slots.value.filter((x) => x && x.busy).length);
const a24 = computed(() => ts.value.analytics?.last_24h || {});
const hourly = computed(() => ts.value.analytics?.hourly || []);
const llmUp = computed(() => !!llm.value.reachable && llm.value.loaded !== false);

const mtpPct = computed(() =>
  (lt.value.draft_n || 0) > 0 ? `${((lt.value.draft_n_accepted * 100) / lt.value.draft_n).toFixed(1)}%` : "-"
);

const supList = computed(() => {
  const sup = ov.value.supervisor;
  if (!sup || typeof sup !== "object") return [];
  return Object.entries(sup)
    .filter(([, v]) => v && typeof v === "object" && "state" in v)
    .map(([name, v]) => ({ name, state: v.state }));
});
const supRunning = computed(() => supList.value.filter((p) => p.state === "RUNNING").length);

const miniBars = computed(() => {
  const arr = hourly.value.slice(-14);
  const mx = Math.max(1, ...arr.map((h) => h.requests || 0));
  return arr.map((h) => ({
    h: Math.max(10, Math.round(((h.requests || 0) * 100) / mx)),
    err: (h.errors || 0) > 0,
    tip: `${h.hour || ""}: ${h.requests || 0}`,
  }));
});

const recentRows = computed(() => {
  const inf = (ov.value.cluster?.in_flight || []).map((r) => ({ ...r, _live: true }));
  const rec = (ov.value.cluster?.recent || []).slice(0, 4);
  return [...inf, ...rec].slice(0, 4);
});

const nowDateStr = computed(() => {
  const d = new Date();
  const wk = ["周日", "周一", "周二", "周三", "周四", "周五", "周六"][d.getDay()];
  return `${d.getFullYear()}/${String(d.getMonth() + 1).padStart(2, "0")}/${String(d.getDate()).padStart(2, "0")} ${wk}`;
});

function rowTime(r) {
  if (r.iso) return String(r.iso).slice(11, 19);
  if (r.ts) return new Date(r.ts * 1000).toTimeString().slice(0, 8);
  return "-";
}

async function quickProbe() {
  const r = await infraApi.runDiag("text_probe");
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id, { label: "文本 3 题探活" });
}

onMounted(async () => {
  const rt = await infraApi.routing();
  if (rt.ok) routing.value = rt.data;
});
</script>

<template>
  <div>
    <!-- Soft Frosted Alert Banner (when alerts exist) -->
    <div v-if="alerts.length" class="alert-strip">
      <span class="dot" :class="hasCrit ? 'err' : 'warn'"></span>
      <b style="font-size:12.5px" :style="{ color: hasCrit ? 'var(--err-text)' : 'var(--warn-text)' }">
        {{ alerts.length }} 项提示
      </b>
      <span
        v-for="(a, i) in alerts"
        :key="i"
        class="alert-chip"
        :class="a.severity"
        @click="navigate(tabMap[a.tab] || a.tab || 'overview')"
      >
        {{ a.title }} · {{ a.detail }}
      </span>
    </div>

    <!-- Organic 3-Column Floating Squircle Spatial Hub -->
    <section class="spatial-hub" aria-label="系统总览面板" data-view="overview" data-testid="overview-hub">
      <!-- LEFT COLUMN: Floating Vertical Nav Card + Latest Requests -->
      <div class="sp-col sp-col-left">
        <aside class="squircle">
          <div class="nav-card-head">
            <div class="nav-card-logo">
              <img :src="'/web/logo.svg'" alt="" @error="$event.target.style.display = 'none'" />
            </div>
            <div>
              <span class="nav-card-title">Mirror</span>
              <span class="nav-card-sub">Infra</span>
            </div>
          </div>

          <div class="nav-group-label">CONSOLE</div>
          <nav class="vnav-list" aria-label="总览侧边导航">
            <button
              v-for="r in visibleRoutes"
              :key="r.id"
              type="button"
              class="vnav-item"
              :class="{ active: store.route === r.id }"
              :aria-current="store.route === r.id ? 'page' : undefined"
              :data-testid="`hub-nav-${r.id}`"
              @click="navigate(r.id)"
            >
              <svg viewBox="0 0 24 24" width="17" height="17" fill="currentColor" aria-hidden="true">
                <path :d="routeIconPath(r.id)" />
              </svg>
              <span>{{ r.label }}</span>
            </button>
          </nav>

          <div class="vnav-list" style="margin-top:10px">
            <a href="/omni" class="vnav-item" title="MiniCPM-o 5.5 全模态体验页" data-testid="hub-nav-omni">
              <svg viewBox="0 0 24 24" width="17" height="17" fill="currentColor" aria-hidden="true">
                <path :d="routeIconPath('omni')" />
              </svg>
              <span>全模态体验</span>
            </a>
          </div>

          <div class="vnav-foot">
            <button
              class="btn icon-btn"
              :title="store.theme === 'dark' ? '切换浅色主题' : '切换深色主题'"
              aria-label="切换主题"
              @click="toggleTheme"
            >
              <Icon :name="store.theme === 'dark' ? 'sun' : 'moon'" :size="15" />
            </button>
            <a class="btn icon-btn" href="/#chat" title="返回主站" aria-label="返回主站">
              <Icon name="home" :size="15" />
            </a>
            <button v-if="store.isAdmin" class="btn icon-btn" title="退出管理员" aria-label="退出管理员" @click="logout">
              <Icon name="logout" :size="15" />
            </button>
            <button v-else class="btn icon-btn" title="管理员登录" aria-label="管理员登录" @click="store.loginModalOpen = true">
              <Icon name="lock" :size="15" />
            </button>
          </div>
        </aside>

        <!-- Latest Inference Requests Mini Squircle -->
        <article class="squircle">
          <div class="sp-title-row">
            <h3>最近推理</h3>
            <button class="btn sm" @click="navigate('infer')">全部</button>
          </div>
          <div class="req-mini-list">
            <div v-if="!recentRows.length" class="muted" style="font-size:12px">暂无记录</div>
            <div
              v-for="(r, i) in recentRows"
              :key="r.id || i"
              class="req-mini-row"
              @click="store.isAdmin && r.id && openRequestDrawer(r.id)"
            >
              <div style="min-width:0">
                <div class="mono" style="font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">
                  {{ r.model || "-" }}
                </div>
                <div class="mono muted" style="font-size:11px">
                  {{ rowTime(r) }} · {{ fmtMs(r.ttft_ms) }}
                </div>
              </div>
              <span class="pill" :class="r.http_status >= 400 || r.state === 'error' ? 'err' : 'ok'">
                {{ r.decode_tok_s ? `${Math.round(r.decode_tok_s)}t/s` : (r.http_status || "OK") }}
              </span>
            </div>
          </div>
        </article>
      </div>

      <!-- CENTER COLUMN: GPU Cluster + ★ Center Logo Hero ★ + Floating Icon Dock + 24h Traffic -->
      <div class="sp-col sp-col-center">
        <!-- Top Center: GPU Cluster Glass Card -->
        <article class="squircle clickable-card" role="button" tabindex="0" aria-label="查看显卡集群详情" data-testid="hub-gpu-card" @click="navigate('gpu')" @keydown.enter.prevent="navigate('gpu')">
          <div class="sp-title-row">
            <h3>显卡集群</h3>
            <span class="pill info mono">3×4090D{{ sparkCard ? " + GB10" : "" }}</span>
          </div>
          <div class="tg-list">
            <div v-for="g in gpus" :key="g.index" class="tg-row">
              <span class="mono tg-id">G{{ g.index }}</span>
              <div class="bar" style="flex:1">
                <i
                  :style="{
                    width: Math.min(100, g.mem_pct || 0) + '%',
                    background: (g.mem_pct || 0) > 92 ? 'var(--err)' : (g.mem_pct || 0) > 75 ? 'linear-gradient(90deg, var(--accent), var(--accent-2))' : 'var(--ok)',
                  }"
                ></i>
              </div>
              <span class="mono tg-val">{{ ((g.mem_used_mib || 0) / 1024).toFixed(1) }}G</span>
              <span class="mono tg-tmp">{{ g.temp_c ?? "-" }}°</span>
            </div>
            <div v-if="sparkCard" class="tg-row">
              <span class="mono tg-id" style="color:var(--purple)">SP</span>
              <div class="bar" style="flex:1">
                <i :style="{ width: Math.min(100, (sparkCard.used_mib * 100) / Math.max(1, sparkCard.total_mib)) + '%', background: 'var(--purple)' }"></i>
              </div>
              <span class="mono tg-val">{{ (sparkCard.used_mib / 1024).toFixed(0) }}G</span>
              <span class="mono tg-tmp">{{ sparkCard.temp ?? "-" }}°</span>
            </div>
          </div>
        </article>

        <!-- ★ CENTER HERO IDENTITY SQUIRCLE ★ -->
        <article class="squircle hero-squircle">
          <div class="hero-medallion">
            <img :src="'/web/logo.svg'" alt="Mirror" @error="$event.target.style.display = 'none'" />
          </div>
          <h1 class="hero-greeting">
            Mirror <span>Infra</span>
          </h1>
          <div class="hero-sub">
            <span class="dot" :class="!llmUp ? 'err' : hasCrit ? 'err' : alerts.length ? 'warn' : 'ok'"></span>
            <span>{{ !llmUp ? "主引擎未加载" : alerts.length ? `运行中 · ${alerts.length} 项提示` : "集群运行正常" }}</span>
          </div>
          <div class="hero-stats mono">
            <span>累计 {{ fmtNum(ts.analytics?.all_time_requests || 0) }} 请求</span>
            <span>·</span>
            <span>MTP {{ mtpPct }}</span>
            <span>·</span>
            <span>{{ ov.services?.llm?.gpus?.length || 2 }} GPU 在线</span>
          </div>
        </article>

        <!-- Floating Squircle Quick Action Icon Dock -->
        <div class="icon-dock">
          <button class="dock-tile accent-tile" title="推理分析与请求浏览器" @click="navigate('infer')">
            <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor"><path d="M3 17l6-6 4 4 8-8v5h2V3h-9v2h5l-6 6-4-4-7 7 1 3z" /></svg>
          </button>
          <button class="dock-tile" title="显卡与切卡调度" @click="navigate('gpu')">
            <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor"><path d="M4 6h16v12H4V6zm3 3v6h10V9H7z" /></svg>
          </button>
          <button class="dock-tile" title="快捷命令 (⌘K)" @click="store.cmdOpen = true">
            <svg viewBox="0 0 24 24" width="19" height="19" fill="currentColor"><path d="M15.5 14h-.79l-.28-.27A6.47 6.47 0 0016 9.5 6.5 6.5 0 109.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z" /></svg>
          </button>
          <button v-if="store.isAdmin" class="dock-tile" title="实时日志" @click="navigate('logs')">
            <svg viewBox="0 0 24 24" width="19" height="19" fill="currentColor"><path d="M4 5h16v2H4V5zm0 4h16v2H4V9zm0 4h12v2H4v-2zm0 4h9v2H4v-2z" /></svg>
          </button>
          <button v-else class="dock-tile" title="服务与拓扑" @click="navigate('services')">
            <svg viewBox="0 0 24 24" width="19" height="19" fill="currentColor"><path d="M4 6h16v4H4V6zm0 8h16v4H4v-4zm2 1.5v1h2v-1H6zm0-8v1h2v-1H6z" /></svg>
          </button>
          <button class="dock-tile" title="刷新实时指标" @click="refreshAll(); showToast('已刷新')">
            <svg viewBox="0 0 24 24" width="19" height="19" fill="currentColor"><path d="M17.65 6.35A7.958 7.958 0 0012 4c-4.42 0-7.99 3.58-7.99 8s3.57 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08A5.99 5.99 0 0112 18c-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35z" /></svg>
          </button>
        </div>

        <!-- Bottom Center: 24h Traffic & Cache Squircle -->
        <article class="squircle clickable-card" role="button" tabindex="0" aria-label="查看 24 小时推理与缓存详情" data-testid="hub-infer-card" @click="navigate('infer')" @keydown.enter.prevent="navigate('infer')">
          <div class="sp-title-row">
            <h3>24h 推理与缓存</h3>
            <span class="pill ok mono">{{ a24.success_rate_pct ?? 100 }}%</span>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:baseline">
            <div>
              <strong class="mono" style="font-size:24px">{{ fmtNum(a24.requests || 0) }}</strong>
              <span class="muted" style="font-size:12px;margin-left:5px">次请求</span>
            </div>
            <div class="mono muted" style="font-size:12.5px">
              {{ fmtNum(a24.total_tokens || 0) }} Tok · 缓存 {{ a24.prefix_hit_pct ?? 0 }}%
            </div>
          </div>
          <div class="mini-bars">
            <span
              v-for="(b, idx) in miniBars"
              :key="idx"
              class="mb-col"
              :class="{ err: b.err }"
              :style="{ height: b.h + '%' }"
              :title="b.tip"
            ></span>
          </div>
        </article>
      </div>

      <!-- RIGHT COLUMN: CTA Row + Inset LCD Speed Bezel + Services Matrix + Gateway Capsule -->
      <div class="sp-col sp-col-right">
        <div class="cta-row">
          <button v-if="store.isAdmin" class="btn primary" style="height:38px;padding:0 18px;border-radius:14px" @click="navigate('services')">
            服务与巡检
          </button>
          <button v-else class="btn primary" style="height:38px;padding:0 18px;border-radius:14px" @click="store.loginModalOpen = true">
            <Icon name="lock" :size="14" />
            <span>管理员登录</span>
          </button>
          <span class="muted mono" style="font-size:12px">{{ nowDateStr }}</span>
        </div>

        <!-- Retro-Modern Inset LCD Speed Bezel -->
        <article class="squircle lcd-card clickable-card" role="button" tabindex="0" aria-label="查看实时解码速度详情" data-testid="hub-speed-card" @click="navigate('infer')" @keydown.enter.prevent="navigate('infer')">
          <div class="lcd-inner">
            <div class="lcd-digits">
              {{ (lt.predicted_per_second || 0).toFixed(1) }}<small>t/s</small>
            </div>
            <div class="lcd-sub mono">
              <span>槽 {{ busySlots }}/{{ conc.serving ?? 8 }}</span>
              <span>·</span>
              <span>Prefill {{ (lt.prompt_per_second || 0).toFixed(0) }} t/s</span>
            </div>
          </div>
        </article>

        <!-- Services & Cross-Node Matrix -->
        <article class="squircle clickable-card" role="button" tabindex="0" aria-label="查看服务与节点详情" data-testid="hub-services-card" @click="navigate('services')" @keydown.enter.prevent="navigate('services')">
          <div class="sp-title-row">
            <h3>服务与节点</h3>
            <span class="pill ok mono">{{ supRunning }}/{{ supList.length }} 运行</span>
          </div>
          <div class="node-matrix">
            <div v-for="ep in (routing?.endpoints || []).slice(0, 6)" :key="ep.id" class="nm-cell">
              <span class="dot" :class="ep.ok ? 'ok' : 'err'"></span>
              <b>{{ ep.id }}</b>
              <span class="mono muted" style="margin-left:auto;font-size:11px">
                {{ ep.ok && ep.ms != null ? Math.round(ep.ms) + "ms" : "离线" }}
              </span>
            </div>
          </div>
        </article>

        <!-- Sleek Music-Player-Style Host & Gateway Status Capsule -->
        <article class="squircle capsule-bar">
          <div class="cap-info" :style="{ cursor: store.isAdmin ? 'pointer' : 'default' }" @click="store.isAdmin && navigate('governance')">
            <div class="cap-title">
              {{ ov.governance?.maintenance_mode ? "网关维护中" : "网关正常" }} · CPU {{ ov.live_point?.cpu_pct ?? 0 }}% · RAM {{ ov.host?.ram?.pct ?? 0 }}%
            </div>
            <div class="cap-track">
              <i :style="{ width: Math.min(100, ov.host?.ram?.pct || 0) + '%' }"></i>
            </div>
          </div>
          <button v-if="store.isAdmin" class="cap-play" title="一键运行文本探活" @click="quickProbe">
            <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M8 5v14l11-7L8 5z" /></svg>
          </button>
        </article>
      </div>
    </section>

    <!-- Spacious Interactive Topology Card Underneath -->
    <div style="max-width:1180px;margin:24px auto 0">
      <div class="squircle">
        <div class="sp-title-row">
          <h3>实时链路拓扑</h3>
          <span class="pill">点击任意节点进入详情</span>
        </div>
        <TopologyMap :overview="ov" />
      </div>
    </div>
  </div>
</template>
