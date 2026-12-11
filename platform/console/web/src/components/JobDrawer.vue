<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { showToast, store, toggleJobCenter } from "../stores/console";
import Icon from "./ui/Icon.vue";

const orbRef = ref(null);
const flyRef = ref(null);
const logEl = ref(null);
const catching = ref(false);
const rippleKey = ref(0);

const jobs = computed(() => store.jobs || []);
const runningCount = computed(() => jobs.value.filter((j) => j.state === "running").length);
const latestJob = computed(() => store.activeJob || jobs.value[0] || null);

const selectedJob = computed(() => {
  if (store.selectedJobId) {
    const hit = jobs.value.find((j) => j.id === store.selectedJobId);
    if (hit) return hit;
  }
  return latestJob.value;
});

const orbStatus = computed(() => {
  if (runningCount.value > 0) return "running";
  if (latestJob.value?.state === "failed") return "failed";
  if (latestJob.value?.state === "succeeded") return "succeeded";
  return "idle";
});

function shortLabel(j) {
  return String(j?.label || j?.kind || "任务").replace(/^Diagnostic:\s*/i, "");
}

function lineClass(ln) {
  const s = String(ln || "");
  if (/\[FAIL\]|error|failed|exception|traceback/i.test(s)) return "lv-err";
  if (/\[PASS\]|succeeded|healthy=True|Saved report/i.test(s)) return "lv-ok";
  if (/warn|---/i.test(s)) return "lv-warn";
  return "";
}

function triggerCatchBounce() {
  catching.value = false;
  rippleKey.value += 1;
  requestAnimationFrame(() => {
    catching.value = true;
    setTimeout(() => {
      catching.value = false;
    }, 560);
  });
}

// Parabolic macOS Genie-toss flight from clicked button into bottom-right Task Orb
watch(
  () => store.flyingTask,
  async (ft) => {
    if (!ft) return;
    await nextTick();
    const el = flyRef.value;
    const orb = orbRef.value;
    if (!el || !orb) {
      store.flyingTask = null;
      return;
    }
    const target = orb.getBoundingClientRect();
    const toX = target.left + target.width / 2;
    const toY = target.top + target.height / 2;
    const dx = toX - ft.fromX;
    const dy = toY - ft.fromY;
    // Parabolic lift apex above the midpoint
    const midX = dx * 0.48;
    const midY = Math.min(dy * 0.25, -48) - 36;

    const anim = el.animate(
      [
        { transform: "translate(-50%, -50%) translate(0px, 0px) scale(1)", opacity: 0.98 },
        { transform: `translate(-50%, -50%) translate(${midX * 0.55}px, ${midY}px) scale(1.04) rotate(-4deg)`, opacity: 1, offset: 0.35 },
        { transform: `translate(-50%, -50%) translate(${dx * 0.86}px, ${dy * 0.72}px) scale(0.56) rotate(6deg)`, opacity: 0.92, offset: 0.78 },
        { transform: `translate(-50%, -50%) translate(${dx}px, ${dy}px) scale(0.18) rotate(10deg)`, opacity: 0.15 },
      ],
      { duration: 540, easing: "cubic-bezier(0.32, 0.08, 0.24, 1)", fill: "forwards" }
    );
    anim.onfinish = () => {
      store.flyingTask = null;
      triggerCatchBounce();
    };
  }
);

watch(
  () => store.bubbleCatchSeq,
  () => triggerCatchBounce()
);

watch(
  () => selectedJob.value?.logs?.length,
  async () => {
    await nextTick();
    if (logEl.value) logEl.value.scrollTop = logEl.value.scrollHeight;
  }
);

async function selectJob(j) {
  store.selectedJobId = j.id;
  const r = await infraApi.job(j.id);
  if (r.ok && r.data) {
    const idx = store.jobs.findIndex((x) => x.id === j.id);
    if (idx >= 0) store.jobs.splice(idx, 1, r.data);
  }
}

async function copyLogs() {
  const txt = (selectedJob.value?.logs || []).join("\n");
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    showToast("已复制任务日志");
  } catch {
    showToast("复制失败");
  }
}

function onDocClick(e) {
  if (!store.jobOpen) return;
  const dock = document.getElementById("job-dock-root");
  if (dock && dock.contains(e.target)) return;
  toggleJobCenter(false);
}

function onKey(e) {
  if (e.key === "Escape" && store.jobOpen) toggleJobCenter(false);
}

onMounted(() => {
  window.addEventListener("mousedown", onDocClick);
  window.addEventListener("keydown", onKey);
});
onUnmounted(() => {
  window.removeEventListener("mousedown", onDocClick);
  window.removeEventListener("keydown", onKey);
});
</script>

<template>
  <!-- Flying Task Pill (macOS Genie Toss) -->
  <Teleport to="body">
    <div
      v-if="store.flyingTask"
      ref="flyRef"
      class="job-fly-pill"
      :style="{ left: `${store.flyingTask.fromX}px`, top: `${store.flyingTask.fromY}px` }"
    >
      <span class="dot ok"></span>
      <span>{{ store.flyingTask.label }}</span>
    </div>
  </Teleport>

  <!-- Bottom-Right Floating Task Dock -->
  <div id="job-dock-root" class="job-dock">
    <!-- Genie Spring Expanded Task Center Popover -->
    <Transition name="genie-spring">
      <section v-if="store.jobOpen" class="job-popover" aria-label="任务中心">
        <header class="jp-head">
          <div style="display:flex;align-items:center;gap:8px">
            <strong>任务中心</strong>
            <span class="pill" :class="runningCount > 0 ? 'info' : 'ok'">
              {{ runningCount > 0 ? `${runningCount} 运行中` : `${jobs.length} 条记录` }}
            </span>
          </div>
          <div class="btn-row">
            <button v-if="selectedJob?.logs?.length" class="btn icon-btn" title="复制任务日志" aria-label="复制任务日志" @click="copyLogs">
              <Icon name="copy" :size="14" />
            </button>
            <button class="btn icon-btn" title="收起 (Esc)" aria-label="收起" @click="toggleJobCenter(false)">
              <Icon name="close" :size="15" />
            </button>
          </div>
        </header>

        <div v-if="!jobs.length" class="jp-empty muted">
          暂无后台任务。触发探活、切卡、启停或切版时，任务会自动投递到这里。
        </div>

        <template v-else>
          <!-- Job Pills Strip -->
          <div class="jp-tabs">
            <button
              v-for="j in jobs.slice(0, 10)"
              :key="j.id"
              type="button"
              class="jp-tab"
              :class="{ active: selectedJob?.id === j.id }"
              @click="selectJob(j)"
            >
              <span
                class="dot"
                :class="j.state === 'running' ? 'warn' : j.state === 'succeeded' ? 'ok' : 'err'"
              ></span>
              <span class="jp-tab-lbl">{{ shortLabel(j) }}</span>
            </button>
          </div>

          <!-- Selected Job Details + Live Terminal -->
          <div v-if="selectedJob" class="jp-body">
            <div class="jp-meta">
              <span class="mono" style="font-weight:600">{{ selectedJob.label || selectedJob.kind }}</span>
              <span
                class="pill"
                :class="selectedJob.state === 'succeeded' ? 'ok' : selectedJob.state === 'failed' ? 'err' : 'warn'"
              >
                {{ selectedJob.state }}
                <template v-if="selectedJob.duration_ms != null">
                  · {{ (selectedJob.duration_ms / 1000).toFixed(1) }}s
                </template>
              </span>
            </div>
            <div ref="logEl" class="logbox jp-log">
              <div
                v-for="(ln, idx) in (selectedJob.logs && selectedJob.logs.length ? selectedJob.logs : ['等待任务输出…'])"
                :key="idx"
                class="log-line"
                :class="lineClass(ln)"
              >
                {{ ln }}
              </div>
            </div>
          </div>
        </template>
      </section>
    </Transition>

    <!-- Non-intrusive Whisper Pill next to Orb -->
    <Transition name="whisper-spring">
      <button
        v-if="!store.jobOpen && store.whisperMsg"
        type="button"
        class="job-whisper"
        @click="toggleJobCenter(true)"
      >
        <span class="dot" :class="orbStatus === 'running' ? 'warn' : orbStatus === 'failed' ? 'err' : 'ok'"></span>
        <span>{{ store.whisperMsg }}</span>
      </button>
    </Transition>

    <!-- Floating Frosted Glass Task Bubble (Orb) -->
    <button
      ref="orbRef"
      type="button"
      class="job-orb"
      :class="[`st-${orbStatus}`, { open: store.jobOpen, catching }]"
      title="后台任务中心"
      @click="toggleJobCenter()"
    >
      <span v-if="rippleKey" :key="rippleKey" class="orb-ripple"></span>

      <!-- Spinning SVG Progress Arc when running -->
      <svg v-if="orbStatus === 'running'" class="orb-spin" viewBox="0 0 44 44" width="44" height="44" fill="none">
        <circle cx="22" cy="22" r="19" stroke="var(--accent-bg)" stroke-width="2.5" />
        <path d="M22 3 A19 19 0 0 1 41 22" stroke="var(--accent)" stroke-width="2.8" stroke-linecap="round" />
      </svg>

      <!-- Center Icon -->
      <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <template v-if="store.jobOpen">
          <path d="M6 15l6-6 6 6" />
        </template>
        <template v-else-if="orbStatus === 'failed'">
          <circle cx="12" cy="12" r="9" />
          <path d="M12 8v4m0 4h.01" />
        </template>
        <template v-else-if="orbStatus === 'succeeded'">
          <path d="M20 7L10 17l-5-5" />
        </template>
        <template v-else>
          <path d="M4 6h16M4 12h16M4 18h10" />
        </template>
      </svg>

      <!-- Unread / Running Count Badge -->
      <span v-if="runningCount > 0 || store.unreadDone > 0" class="orb-badge mono">
        {{ runningCount > 0 ? runningCount : store.unreadDone }}
      </span>
    </button>
  </div>
</template>
