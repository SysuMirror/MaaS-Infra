<script setup>
import { ref } from "vue";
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
    errMsg.value = r.error || "验证失败";
    return;
  }
  token.value = "";
  store.loginModalOpen = false;
  await bootAuth();
}
</script>

<template>
  <div class="modal-mask login-modal-mask" @click.self="store.loginModalOpen = false">
    <div class="login-card login-modal-card">
      <button type="button" class="btn icon-btn login-close" title="返回只读浏览" @click="store.loginModalOpen = false"><Icon name="close" :size="15" /></button>
      <div class="login-logo">
        <img :src="'/web/logo.svg'" alt="" @error="$event.target.style.display = 'none'" />
        <span>SysuMirror · Infra 控制台</span>
      </div>

      <div class="sso-box">
        <template v-if="store.me?.sso_user">
          <div>
            已登录主站账号：<strong>{{ store.me.sso_user.name }}</strong>
            <span class="mono muted">(ID: {{ store.me.sso_user.id }})</span>
          </div>
          <div class="muted" style="margin-top:4px">
            尚未在管理员白名单中。输入一次管理员 Token 即可永久绑定免密登录。
          </div>
        </template>
        <template v-else>
          <div style="margin-bottom:10px">使用主站统一账号登录（白名单管理员自动免密）：</div>
          <a class="btn primary" href="/auth/login?next=/infra" style="width:100%;height:36px">
            使用 ssemarket.cn 账号登录
          </a>
        </template>
      </div>

      <form @submit.prevent="onSubmit">
        <div class="field" style="margin-bottom:12px">
          <label>管理员 Token（首次绑定或应急登录）</label>
          <GlassInput
            v-model="token"
            type="password"
            mono
            placeholder="输入 admin token"
            @enter="onSubmit"
          />
        </div>

        <div v-if="store.me?.sso_user" style="margin-bottom:14px">
          <GlassSwitch v-model="bindSso" label="绑定当前主站账号为管理员（后续免密）" />
        </div>

        <button class="btn primary" type="submit" :disabled="submitting" style="width:100%;height:36px">
          {{ submitting ? "验证中…" : store.me?.sso_user ? "验证并绑定" : "Token 登录" }}
        </button>

        <div v-if="errMsg" style="color:var(--err-text);font-size:12px;margin-top:8px">{{ errMsg }}</div>
      </form>
    </div>
  </div>
</template>
