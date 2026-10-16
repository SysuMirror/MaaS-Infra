<script setup>
// 一条消息：用户气泡，或模型回答（思考折叠块 + 正文 + 交错其中的工具调用块）。
// 与原 app.js 的 msgEl/updateAssistant/answerHtml 等价，只是改由响应式渲染。
import { ref, computed, watch } from "vue";
import { useI18n } from "vue-i18n";
import { fmt, copyText } from "../api.js";
import { markdown } from "../markdown.js";
import Icon from "./Icon.vue";
import ToolCall from "./ToolCall.vue";

const props = defineProps({
  m: { type: Object, required: true },
  i: { type: Number, required: true },
  streaming: { type: Boolean, default: false },
  showThinking: { type: Boolean, default: true },
});

const { t } = useI18n();
const thinkOpen = ref(false);
const touched = ref(false);          // 用户自己点开过：之后不再自动开合
let auto = false;                    // 本次开合是我们做的，不是用户点的

const timeStr = (x) => new Date(x).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const thinkingNow = computed(() => props.streaming && !props.m.text);

// 正文：文本段与工具块按模型调用的位置交错（工具块的原地位置记在 t.at）
const segments = computed(() => {
  const m = props.m;
  if (!m.tools || !m.tools.length) return [{ type: "text", html: markdown(m.text || "") }];
  const out = [];
  let pos = 0;
  m.tools.forEach((tool, k) => {
    const at = Math.min(Math.max(tool.at || 0, pos), m.text.length);
    if (at > pos) out.push({ type: "text", html: markdown(m.text.slice(pos, at)) });
    pos = at;
    out.push({ type: "tool", tool, k });
  });
  out.push({ type: "text", html: markdown(m.text.slice(pos)) });
  return out;
});

const thinkTitle = computed(() => (thinkingNow.value ? t("chat.thinking.now")
  : props.m.thinkSecs != null ? t("chat.thought.for", { n: fmt(props.m.thinkSecs, 1) }) : t("chat.thoughts")));
const metaText = computed(() => props.m.meta || (props.streaming ? "" : props.m.stopped ? t("chat.stopped") : ""));

// 流式思考时按偏好自动展开，答案一开始就自动收起 —— 用户自己动过之后不再自动
watch(() => [thinkingNow.value, props.m.reasoning, props.showThinking], () => {
  if (!props.m.reasoning) return;
  if (thinkingNow.value && props.showThinking && !touched.value && !thinkOpen.value) { auto = true; thinkOpen.value = true; }
  if (!thinkingNow.value && thinkOpen.value && !touched.value) { auto = true; thinkOpen.value = false; }
});

function onThinkToggle() {
  if (auto) { auto = false; return; }          // 我们自己开合的，不算用户操作
  touched.value = true;
}
</script>

<template>
  <div class="st-msg" :class="`st-msg--${m.role}`" :data-i="i">
    <template v-if="m.role === 'user'">
      <div v-if="m.files && m.files.length" class="msg-images">
        <span v-for="(f, k) in m.files" :key="`f${k}`" class="chip"><Icon name="attach" cls="st-icon st-icon--sm" />{{ f.name }}</span>
      </div>
      <div v-if="m.images && m.images.length" class="msg-images">
        <template v-for="(im, k) in m.images" :key="`i${k}`">
          <img v-if="im.url" :src="im.url" :alt="im.name || 'image'">
          <span v-else class="chip"><Icon name="image" cls="st-icon st-icon--sm" />{{ im.name || "image" }}</span>
        </template>
      </div>
      <div class="st-bubble">{{ m.text }}</div>
      <div class="st-msg__meta">{{ t("chat.you") }} · {{ timeStr(m.time) }}</div>
    </template>

    <template v-else>
      <details v-if="m.reasoning" class="st-collapse think" :open="thinkOpen" @toggle="onThinkToggle">
        <summary>
          <Icon name="thinking" cls="st-icon st-icon--sm" />
          <span class="think-title">{{ thinkTitle }}</span>
          <Icon name="chevron" cls="st-icon st-icon--sm st-chev" />
        </summary>
        <div v-if="thinkOpen || thinkingNow" class="st-collapse__body thinking">{{ m.reasoning }}</div>
      </details>
      <div class="st-bubble" :class="{ cursor: streaming && (m.text || (m.tools && m.tools.length)) }">
        <div v-if="m.error" class="msg-error">{{ m.error }}</div>
        <template v-else-if="!m.text && streaming && !(m.tools && m.tools.length)">
          <span v-if="m.reasoning" class="muted cursor">{{ t("chat.writing") }}</span>
          <span v-else class="cursor"></span>
        </template>
        <template v-else>
          <template v-for="(seg, k) in segments" :key="k">
            <ToolCall v-if="seg.type === 'tool'" :tool="seg.tool" :k="seg.k" />
            <span v-else v-html="seg.html"></span>
          </template>
        </template>
      </div>
      <div class="st-msg__meta">
        <span class="meta-text">{{ metaText }}</span>
        <button v-show="!streaming && m.text" class="st-btn st-btn--icon" :aria-label="t('chat.copy.answer')"
                :title="t('chat.copy')" @click="copyText(m.text)"><Icon name="copy" /></button>
      </div>
    </template>
  </div>
</template>
