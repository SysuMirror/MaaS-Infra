<script setup>
import { computed, ref } from "vue";
import { infraApi } from "../api/client";
import { bootAuth, showToast, store } from "../stores/console";

const token = ref("");
const bindSso = ref(true);
const busy = ref(false);
const err = ref("");

const sso = computed(() => store.me?.sso_user || null);

async function submit() {
  err.value = "";
  if (!token.value.trim()) {
    err.value = "请输入 Admin Token";
    return;
  }
  busy.value = true;
  try {
    const r = await infraApi.login(token.value.trim(), !!sso.value && bindSso.value);
    if (!r.ok) {
      err.value = r.error || "Token 无效";
      return;
    }
    token.value = "";
    await bootAuth();
    if (r.bound_sso) showToast("已绑定当前集市账号，下次免密直进");
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <div class="login-wrap">
    <div class="login-card">
      <div class="login-logo">
        <img :src="'/web/logo.svg'" alt="" @error="$event.target.style.display = 'none'" />
        <span>SysuMirror Infra</span>
      </div>
      <h1>管理员登录</h1>

      <div v-if="!sso" style="margin-bottom:16px">
        <a class="btn btn-primary" style="width:100%;height:38px" href="/auth/login?next=/infra">使用软工集市账号登录</a>
        <div class="divider"><span>或使用 Admin Token</span></div>
      </div>

      <div v-else class="sso-box">
        <img v-if="sso.avatar" :src="sso.avatar" alt="" class="avatar" />
        <div>
          <div style="font-weight:600;font-size:13.5px">{{ sso.name || `用户 ${sso.id}` }}</div>
          <div class="muted mono">ID: {{ sso.id }}</div>
        </div>
        <span class="badge warn" style="margin-left:auto">待绑定</span>
      </div>

      <form @submit.prevent="submit">
        <div class="field">
          <label for="tokenInput">Admin Token</label>
          <input id="tokenInput" v-model="token" type="password" placeholder="sse_infra_..." autocomplete="current-password" />
        </div>
        <label v-if="sso" class="bind-row">
          <input v-model="bindSso" type="checkbox" />
          <span>绑定当前软工集市账号为管理员</span>
        </label>
        <button type="submit" class="btn btn-primary" style="width:100%;height:38px" :disabled="busy">登录</button>
        <div class="err-text">{{ err }}</div>
      </form>
    </div>
  </div>
</template>

<style scoped>
.login-wrap { min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 24px; }
.login-card { width: 100%; max-width: 392px; background: var(--st-surface); border: 1px solid var(--st-line); border-radius: 16px; padding: 28px; box-shadow: var(--st-sh-pop); }
.login-logo { display: flex; align-items: center; gap: 10px; margin-bottom: 16px; }
.login-logo img { width: 26px; height: 26px; }
.login-logo span { font-weight: 700; font-size: 15.5px; }
h1 { margin: 0 0 14px; font-size: 18px; font-weight: 700; }
.divider { display: flex; align-items: center; gap: 10px; margin: 14px 0 10px; color: var(--st-ink-muted); font-size: 12px; }
.divider::before, .divider::after { content: ""; flex: 1; height: 1px; background: var(--st-line-soft); }
.sso-box { display: flex; align-items: center; gap: 10px; margin-bottom: 14px; padding: 12px; border-radius: 10px; background: var(--st-bg); border: 1px solid var(--st-line); }
.avatar { width: 32px; height: 32px; border-radius: 50%; object-fit: cover; }
.bind-row { display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--st-ink-soft); margin-bottom: 12px; cursor: pointer; }
.bind-row input { accent-color: var(--st-accent); }
.err-text { min-height: 18px; margin-top: 8px; font-size: 12px; color: var(--st-danger-text); }
</style>
