<script setup>
// 接入页：展示随仓库维护的 MiniCPM-o 5.5 SKILL.md（构建时由 Vite 内嵌），并提供复制/下载/安装到工作空间。
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import { markdown } from "../markdown.js";
import { copyText, toast, apiKey } from "../api.js";
import { saveSkill } from "../hub.js";
import { auth, openLogin } from "../auth.js";
import Icon from "../components/Icon.vue";

const { t } = useI18n();
const skillMd = __SKILL_MINICPMO_MD__;
const html = computed(() => markdown(skillMd || "", { doc: true }));
const base = computed(() => location.origin);
const openaiBase = computed(() => `${base.value}/v1`);
const wsBase = computed(() => `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}`);

async function installSkill() {
  if (!auth.user && !apiKey()) {
    toast("warn", t("skill.need.login"), "", 4000);
    openLogin();
    return;
  }
  try {
    await saveSkill("minicpmo-computer-use", skillMd || "");
    toast("success", t("skill.installed"), "minicpmo-computer-use", 4000);
  } catch (e) {
    toast("error", t("skill.install.fail"), String(e.message || e), 6000);
  }
}

function downloadSkill() {
  const blob = new Blob([skillMd || ""], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "minicpmo-computer-use.SKILL.md";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
</script>

<template>
  <section class="view view--skill">
    <div class="skill-page">
      <header class="st-card skill-head">
        <div class="skill-head__main">
          <span class="card-title">{{ t("skill.title") }}</span>
          <p class="muted skill-sub">{{ t("skill.sub") }}</p>
          <p class="muted small skill-source">{{ t("skill.source") }}</p>
          <p class="skill-note">{{ t("skill.deploy.note") }}</p>
        </div>
        <div class="skill-actions">
          <button class="st-btn st-btn--primary" type="button" @click="copyText(skillMd || '')">
            <Icon name="copy" />{{ t("skill.copy") }}
          </button>
          <button class="st-btn st-btn--secondary" type="button" @click="downloadSkill">
            <Icon name="download" />{{ t("skill.download") }}
          </button>
          <button class="st-btn st-btn--secondary" type="button" @click="installSkill">
            <Icon name="link" />{{ t("skill.install") }}
          </button>
        </div>
      </header>

      <div class="st-card skill-api">
        <span class="card-title">{{ t("skill.api.title") }}</span>
        <dl class="facts">
          <dt>{{ t("skill.api.openai") }}</dt>
          <dd><code>{{ openaiBase }}</code>
            <button class="st-btn st-btn--icon" :aria-label="t('common.copy')" @click="copyText(openaiBase)"><Icon name="copy" /></button></dd>
          <dt>{{ t("skill.api.ws") }}</dt>
          <dd><code>{{ wsBase }}/backend · {{ wsBase }}/v1/realtime</code>
            <button class="st-btn st-btn--icon" :aria-label="t('common.copy')" @click="copyText(wsBase + '/backend')"><Icon name="copy" /></button></dd>
        </dl>
        <p class="muted small skill-hint">{{ t("skill.hint") }}</p>
      </div>

      <article class="st-card skill-doc"><div v-html="html"></div></article>
    </div>
  </section>
</template>

<style scoped>
.view--skill { overflow-y: auto; }
.skill-page { width: 100%; max-width: 1040px; margin: 0 auto; padding: var(--st-s-6) var(--st-s-6) var(--st-s-8);
              display: flex; flex-direction: column; gap: var(--st-s-5); }
.skill-head { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: var(--st-s-4); }
.skill-head__main { min-width: 240px; flex: 1; display: flex; flex-direction: column; gap: 6px; }
.skill-sub { margin: 0; font-size: var(--st-fs-md); }
.skill-source { margin: 0; }
.skill-actions { display: flex; flex-wrap: wrap; gap: var(--st-s-2); }
.skill-api { display: flex; flex-direction: column; gap: var(--st-s-3); }
.skill-hint { margin: 0; }
.skill-note { margin: 4px 0 0; padding: 8px 12px; border-radius: var(--st-r-md); background: var(--st-warn-tint, var(--st-surface-2)); color: var(--st-ink-soft); font-size: var(--st-fs-sm); line-height: 1.55; border: 1px solid var(--st-line-soft); }
.skill-doc { overflow: hidden; }
.skill-doc :deep(h1) { font-size: 1.55em; line-height: 1.3; margin: 0 0 14px; }
.skill-doc :deep(h2) { font-size: 1.25em; line-height: 1.35; margin: 24px 0 10px; padding-top: 12px; border-top: 1px solid var(--st-line-soft); }
.skill-doc :deep(h3) { font-size: 1.08em; margin: 18px 0 8px; }
.skill-doc :deep(p) { margin: 0 0 10px; color: var(--st-ink-soft); line-height: 1.65; }
.skill-doc :deep(ul), .skill-doc :deep(ol) { margin: 0 0 12px; padding-left: 22px; color: var(--st-ink-soft); }
.skill-doc :deep(li) { margin: 4px 0; line-height: 1.6; }
.skill-doc :deep(blockquote) { margin: 0 0 12px; padding: 8px 12px; border-left: 3px solid var(--st-accent); background: var(--st-surface-2); color: var(--st-ink-muted); }
.skill-doc :deep(code.inline) { font: 400 0.9em var(--st-font-mono); background: var(--st-surface-2); padding: 1px 5px; border-radius: 5px; }
.skill-doc :deep(.st-code) { margin: 10px 0 14px; }
.skill-doc :deep(table) { display: block; width: 100%; overflow-x: auto; border-collapse: collapse; margin: 10px 0 14px; font-size: var(--st-fs-sm); }
.skill-doc :deep(th), .skill-doc :deep(td) { border: 1px solid var(--st-line); padding: 6px 10px; text-align: left; vertical-align: top; }
.skill-doc :deep(th) { background: var(--st-surface-2); font-weight: 600; }
.skill-doc :deep(hr) { border: 0; border-top: 1px solid var(--st-line-soft); margin: 20px 0; }
@media (max-width: 720px) {
  .skill-page { padding: var(--st-s-4); gap: var(--st-s-4); }
  .skill-actions { width: 100%; }
  .skill-actions .st-btn { flex: 1 1 auto; }
}
</style>
