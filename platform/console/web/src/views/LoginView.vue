<script setup>
import { onMounted, onUnmounted, ref } from "vue";
import { infraApi } from "../api/client";
import { bootAuth, store } from "../stores/console";
import GlassInput from "../components/ui/GlassInput.vue";
import GlassSwitch from "../components/ui/GlassSwitch.vue";
import Icon from "../components/ui/Icon.vue";

const token = ref("");
const bindSso = ref(true);
const errMsg = ref("");
const submitting = ref(false);

async function onSubmit() {
  const t = token.value.trim();
  if (!t) {
    errMsg.value = "请输入管理员 Token";
    return;
  }
  submitting.value = true;
  errMsg.value = "";
  const r = await infraApi.login(t, !!(store.me?.sso_user && bindSso.value));
  submitting.value = false;
  if (!r.ok) {
    errMsg.value = r.error || "验证失败，请检查 Token";
    return;
  }
  token.value = "";
  store.loginModalOpen = false;
  await bootAuth();
}

function onKey(e) {
  if (e.key === "Escape") store.loginModalOpen = false;
}
onMounted(() => window.addEventListener("keydown", onKey));
onUnmounted(() => window.removeEventListener("keydown", onKey));
</script>

<template>
  <div class="modal-mask login-modal-mask" @click.self="store.loginModalOpen = false">
    <div class="login-modal-card" role="dialog" aria-modal="true" aria-label="管理员登录">
      <!-- Clean aligned header -->
      <header class="lm-head">
        <div class="lm-brand">
          <span class="lm-logo-box">
            <img :src="'/web/logo.svg'" alt="" @error="$event.target.style.display = 'none'" />
          </span>
          <div>
            <h2 class="lm-title">管理员登录</h2>
            <p class="lm-sub">解锁显卡调度、实时日志与运维Agent</p>
          </div>
        </div>
        <button
          type="button"
          class="btn icon-btn"
          title="返回只读浏览 (Esc)"
          aria-label="关闭"
          @click="store.loginModalOpen = false"
        >
          <Icon name="close" :size="15" />
        </button>
      </header>

      <!-- Primary: Unified SSO Login -->
      <div class="lm-sso">
        <template v-if="store.me?.sso_user">
          <div class="lm-sso-user">
            <span>当前主站账号：<strong>{{ store.me.sso_user.name }}</strong></span>
            <span class="mono muted">ID {{ store.me.sso_user.id }}</span>
          </div>
          <p class="lm-hint">该账号暂未加入管理员白名单，验证一次 Token 即可永久绑定免密登录。</p>
        </template>
        <template v-else>
          <a class="btn primary lm-btn-main" href="/auth/login?next=/infra">
            <Icon name="lock" :size="15" />
            <span>使用 ssemarket.cn 账号登录</span>
          </a>
          <p class="lm-hint">白名单管理员可直接免密进入完整运维模式</p>
        </template>
      </div>

      <!-- Subtle Divider -->
      <div class="lm-divider">
        <span>或使用管理员 Token</span>
      </div>

      <!-- Secondary: Emergency / First-time Token Form -->
      <form class="lm-form" @submit.prevent="onSubmit">
        <GlassInput
          v-model="token"
          type="password"
          mono
          placeholder="输入管理员 Token（首次绑定或应急登录）"
          @enter="onSubmit"
        />

        <div v-if="store.me?.sso_user" style="margin-top:2px">
          <GlassSwitch v-model="bindSso" label="绑定当前主站账号为管理员（后续免密）" />
        </div>

        <button
          class="btn lm-btn-sec"
          :class="{ primary: token.trim().length > 0 }"
          type="submit"
          :disabled="submitting"
        >
          {{ submitting ? "验证中…" : store.me?.sso_user ? "验证并绑定" : "Token 登录" }}
        </button>

        <div v-if="errMsg" class="lm-err">{{ errMsg }}</div>
      </form>
    </div>
  </div>
</template>
