<script setup>
import { computed, onMounted, onUnmounted, ref } from "vue";
import Icon from "../../src/components/ui/Icon.vue";
import GlassInput from "../../src/components/ui/GlassInput.vue";
import {
  auth,
  authSummary,
  authSignedIn,
  closeAuthModal,
  openAuthModal,
  readStoredToken,
  refreshAuth,
  writeStoredToken,
} from "./auth";
import { closeLightbox, lightboxState, showToast, toastState } from "./ui";
import ChatView from "./views/ChatView.vue";
import VideoView from "./views/VideoView.vue";
import VoiceView from "./views/VoiceView.vue";
import TtsView from "./views/TtsView.vue";
import ComputerUseView from "./views/ComputerUseView.vue";
import DuplexComputerView from "./views/DuplexComputerView.vue";
import InfoView from "./views/InfoView.vue";

const TABS = [
  { id: "chat", label: "多模态对话", icon: "chat" },
  { id: "video", label: "视频理解", icon: "video" },
  { id: "voice", label: "语音对话", icon: "mic" },
  { id: "tts", label: "语音工坊", icon: "volume" },
  { id: "computer", label: "Computer Use", icon: "scan" },
  { id: "duplexcu", label: "全双工 Computer Use", icon: "spark" },
  { id: "info", label: "能力与说明", icon: "info" },
];
const VALID = new Set(TABS.map((t) => t.id));
const VIEWS = { chat: ChatView, video: VideoView, voice: VoiceView, tts: TtsView, computer: ComputerUseView, duplexcu: DuplexComputerView, info: InfoView };

function parseHash() {
  const h = (window.location.hash || "").replace(/^#\/?/, "").split("?")[0];
  return VALID.has(h) ? h : "chat";
}

const tab = ref(parseHash());
const theme = ref(document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light");
const tokenInput = ref(readStoredToken());
const activeComponent = computed(() => VIEWS[tab.value] || ChatView);

function selectTab(id) {
  if (!VALID.has(id)) return;
  tab.value = id;
  if (window.location.hash !== `#/${id}`) {
    try {
      history.replaceState(null, "", `#/${id}`);
    } catch {
      /* ignore */
    }
  }
}

function onHashChange() {
  tab.value = parseHash();
}

function toggleTheme() {
  const next = theme.value === "dark" ? "light" : "dark";
  theme.value = next;
  if (next === "dark") document.documentElement.setAttribute("data-theme", "dark");
  else document.documentElement.removeAttribute("data-theme");
  try {
    localStorage.setItem("sse_infra_theme", next);
  } catch {
    /* ignore */
  }
}

function saveToken() {
  writeStoredToken(tokenInput.value);
  auth.reason = "";
  closeAuthModal();
  showToast(tokenInput.value.trim() ? "API Token 已保存到本浏览器（localStorage）" : "已清除 API Token", "ok");
}

function clearToken() {
  tokenInput.value = "";
  writeStoredToken("");
  showToast("已清除 API Token");
}

async function recheckAuth() {
  await refreshAuth();
  tokenInput.value = readStoredToken();
  showToast(authSignedIn() ? "登录状态已刷新" : "当前未登录", authSignedIn() ? "ok" : "info");
}

onMounted(() => {
  window.addEventListener("hashchange", onHashChange);
  refreshAuth();
});
onUnmounted(() => window.removeEventListener("hashchange", onHashChange));
</script>

<template>
  <div class="ambient-canvas" aria-hidden="true"></div>
  <div class="app-root omni-app">
    <div class="topbar-wrap">
      <header class="topbar omni-topbar">
        <a class="brand" href="/infra" title="返回 Infra 控制台" aria-label="返回 Infra 控制台">
          <img :src="'/web/logo.svg'" alt="" @error="$event.target.style.display = 'none'" />
          <span class="brand-full">Mirror</span>
          <span class="brand-short">Omni</span>
        </a>
        <nav class="omni-tabs" aria-label="全模态体验导航">
          <button
            v-for="t in TABS"
            :key="t.id"
            type="button"
            class="nav-btn"
            :class="{ active: tab === t.id }"
            :data-testid="`omni-tab-${t.id}`"
            @click="selectTab(t.id)"
          >
            <Icon :name="t.icon" :size="14" />
            <span>{{ t.label }}</span>
          </button>
        </nav>
        <div class="spacer"></div>
        <div class="top-right">
          <button
            type="button"
            class="btn sm auth-chip"
            :class="{ ok: authSignedIn() }"
            data-testid="omni-auth-btn"
            :title="authSignedIn() ? '切换/设置 API Token' : '登录或设置 API Token'"
            @click="openAuthModal(auth.reason)"
          >
            <span class="dot" :class="authSignedIn() ? 'ok' : 'warn'"></span>
            <span class="auth-chip-txt">{{ authSummary() }}</span>
          </button>
          <button type="button" class="btn icon-btn" title="切换主题" aria-label="切换主题" @click="toggleTheme">
            <Icon :name="theme === 'dark' ? 'sun' : 'moon'" :size="15" />
          </button>
          <a class="btn sm desktop-only" href="/infra" title="Infra 控制台">
            <Icon name="activity" :size="13" />
            <span>Infra</span>
          </a>
          <a class="btn icon-btn desktop-only" href="/" title="返回主站" aria-label="返回主站">
            <Icon name="home" :size="15" />
          </a>
        </div>
      </header>
    </div>

    <main class="shell omni-shell">
      <div v-if="!auth.loaded" class="card omni-auth-banner">
        <Icon name="loader" :size="14" class="ico-spin" />
        <span class="muted">正在检查登录状态…</span>
      </div>
      <div v-else-if="!authSignedIn()" class="card omni-auth-banner" data-testid="omni-auth-banner">
        <Icon name="lock" :size="15" />
        <div class="omni-auth-banner-txt">
          <strong>尚未登录</strong>
          <span class="muted">体验对话/语音/TTS/Computer Use 需要软工集市登录，或填写 API Token（与主站共用，仅保存在本浏览器）。</span>
        </div>
        <div class="btn-row">
          <a class="btn sm primary" href="/auth/login?next=/omni">软工集市登录</a>
          <button type="button" class="btn sm" @click="openAuthModal()">填写 API Token</button>
        </div>
      </div>

      <Transition name="view-spring" mode="out-in">
        <component :is="activeComponent" :key="tab" />
      </Transition>
    </main>

    <!-- Auth / API token modal -->
    <div v-if="auth.modalOpen" class="modal-mask" @click.self="closeAuthModal">
      <div class="card omni-modal" role="dialog" aria-modal="true" aria-label="登录或设置 API Token" data-testid="omni-auth-modal">
        <div class="card-h" style="margin-bottom:8px">
          <h2>登录 / 访问凭据</h2>
          <button class="btn icon-btn" aria-label="关闭" @click="closeAuthModal"><Icon name="close" :size="14" /></button>
        </div>
        <p v-if="auth.reason" class="omni-auth-reason">{{ auth.reason }}</p>
        <p class="muted" style="font-size:12.5px;margin:0 0 12px">
          已通过软工集市登录时<strong>无需填写 Token</strong>：同源请求会自动携带 HttpOnly 会话 Cookie，由网关校验并代持服务端密钥，页面代码不接触 key。
        </p>
        <div class="omni-auth-actions">
          <a class="btn primary" href="/auth/login?next=/omni">
            <Icon name="globe" :size="14" />
            <span>{{ auth.ssoUser ? "切换软工集市账号" : "使用软工集市账号登录（OAuth）" }}</span>
          </a>
          <button type="button" class="btn sm" @click="recheckAuth">刷新登录状态</button>
        </div>
        <div class="omni-auth-sep"><span>高级备用 · API Token（仅脚本/未登录时使用，登录用户无需填写）</span></div>
        <div class="field">
          <label>API Token（可选，与主站设置页共用 localStorage `strata.apikey`）</label>
          <GlassInput
            v-model="tokenInput"
            type="password"
            placeholder="登录用户留空即可；仅未登录脚本/调试时填写"
            mono
            @enter="saveToken"
          />
        </div>
        <div class="btn-row" style="margin-top:12px;justify-content:space-between">
          <button type="button" class="btn sm danger" :disabled="!tokenInput" @click="clearToken">清除已保存 Token</button>
          <div class="btn-row">
            <button type="button" class="btn sm" @click="closeAuthModal">取消</button>
            <button type="button" class="btn sm primary" @click="saveToken">保存并应用</button>
          </div>
        </div>
        <p class="muted" style="font-size:11.5px;margin:12px 0 0">
          当前状态：<strong>{{ authSummary() }}</strong>。也可以在主站首页「关于 → 设置 → API key」填写，两边共用同一份浏览器本地存储。
        </p>
      </div>
    </div>

    <Transition name="modal-spring">
      <div v-if="lightboxState.open" class="omni-lightbox" role="dialog" aria-label="图片预览" @click="closeLightbox">
        <img :src="lightboxState.src" alt="预览" />
      </div>
    </Transition>

    <Transition name="toast-spring">
      <div v-if="toastState.visible" class="toast" :class="`toast-${toastState.kind}`">{{ toastState.msg }}</div>
    </Transition>
  </div>
</template>
