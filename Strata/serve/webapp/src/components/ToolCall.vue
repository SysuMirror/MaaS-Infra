<script setup>
// 一次 MCP 工具调用：紧凑的一块（名字、状态、一行预览），展开后是参数与模型读到的结果。
// 结果可能有两万字符，所以正文只在展开时构建 —— 与原 app.js 的 toolHtml 等价。
import { ref, computed } from "vue";
import { useI18n } from "vue-i18n";
import { fmt } from "../api.js";
import Icon from "./Icon.vue";

const props = defineProps({ tool: { type: Object, required: true }, k: { type: Number, required: true } });
const { t } = useI18n();
const open = ref(false);

const STATE = {
  writing: ["st-badge--reading", "tool.writing"], running: ["st-badge--generating", "tool.running"],
  done: ["", "tool.done"], error: ["st-badge--error", "tool.error"], skipped: ["st-badge--queued", "tool.skipped"],
};
const cls = computed(() => (STATE[props.tool.state] || ["", props.tool.state])[0]);
const stateText = computed(() => {
  const k = (STATE[props.tool.state] || [null, null])[1];
  return k ? t(k) : props.tool.state;
});
const args = computed(() => (props.tool.arguments == null ? "" : JSON.stringify(props.tool.arguments, null, 2)));
const preview = computed(() => (props.tool.result != null ? props.tool.result : args.value.replace(/\s+/g, " ")));
const label = computed(() => (props.tool.ok ? t("tool.result") : t("tool.error.out")));
const copyText = computed(() => {
  const a = args.value;
  const r = props.tool.result;
  return r == null ? a : `${a}\n\n---\n${r}`;
});
defineExpose({ copyText });

function toggle(e) { e.preventDefault(); open.value = !open.value; }
</script>

<template>
  <details class="st-collapse tool-call" :data-tool="k" :data-state="tool.state" :open="open">
    <summary @click="toggle">
      <Icon name="tool" cls="st-icon st-icon--sm" />
      <span class="tool-call__name" :title="tool.name || ''">{{ tool.tool || tool.name || "tool" }}</span>
      <span v-if="tool.server" class="muted small">{{ tool.server }}</span>
      <span class="tool-call__preview muted">{{ preview.slice(0, 200) }}</span>
      <span class="st-badge" :class="cls">{{ stateText }}</span>
      <span v-if="tool.ms != null && tool.state !== 'skipped'" class="muted small">{{ fmt(tool.ms / 1000, 1) }} s</span>
      <Icon name="chevron" cls="st-icon st-icon--sm st-chev" />
    </summary>
    <div v-if="open" class="st-collapse__body">
      <div class="tool-call__label">{{ t("tool.arguments") }}</div>
      <pre class="tool-call__pre">{{ args || t("tool.being.written") }}</pre>
      <template v-if="tool.result != null">
        <div class="tool-call__label">
          {{ label }}<template v-if="tool.chars"> · {{ t("tool.chars", { n: fmt(tool.chars) }) }}</template><template
            v-if="tool.truncated">{{ t("tool.cut") }}</template>
        </div>
        <pre class="tool-call__pre">{{ tool.result }}</pre>
      </template>
    </div>
  </details>
</template>
