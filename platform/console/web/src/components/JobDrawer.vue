<script setup>
import { computed, nextTick, ref, watch } from "vue";
import { store } from "../stores/console";

const logEl = ref(null);
const job = computed(() => store.activeJob);
const tone = computed(() => (job.value?.state === "succeeded" ? "ok" : job.value?.state === "failed" ? "bad" : "warn"));

watch(
  () => job.value?.logs?.length,
  async () => {
    await nextTick();
    if (logEl.value) logEl.value.scrollTop = logEl.value.scrollHeight;
  }
);
</script>

<template>
  <div v-if="job && !store.jobHidden" class="job-card">
    <div class="card-h" style="margin-bottom:8px">
      <div style="display:flex;align-items:center;gap:8px">
        <b>{{ job.label }}</b>
        <span class="badge" :class="tone">
          {{ job.state }}<template v-if="job.duration_ms != null"> · {{ (job.duration_ms / 1000).toFixed(1) }}s</template>
        </span>
      </div>
      <button class="btn btn-ghost btn-xs" @click="store.jobHidden = true">收起</button>
    </div>
    <pre ref="logEl" class="term" style="max-height:160px">{{ (job.logs || []).join("\n") || "等待输出..." }}</pre>
  </div>
</template>

<style scoped>
.job-card { margin-bottom: 14px; border: 1px solid var(--st-accent); border-radius: 12px; background: var(--st-surface); padding: 12px 16px; box-shadow: var(--st-sh-card); }
</style>
