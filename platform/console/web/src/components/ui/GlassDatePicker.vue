<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";

defineOptions({ inheritAttrs: false });

const props = defineProps({
  modelValue: { type: String, default: "" }, // YYYY-MM-DD
  placeholder: { type: String, default: "选择日期" },
  size: { type: String, default: "sm" }, // sm | md
  width: { type: String, default: "142px" },
  min: { type: String, default: "" },
  max: { type: String, default: "" },
  ariaLabel: { type: String, default: "" },
});

const emit = defineEmits(["update:modelValue", "change"]);

const open = ref(false);
const triggerRef = ref(null);
const popRef = ref(null);
const popStyle = ref({});

const WEEKDAYS = ["日", "一", "二", "三", "四", "五", "六"];

function parseIso(s) {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(s || "").trim());
  if (!m) return null;
  const y = Number(m[1]), mo = Number(m[2]) - 1, d = Number(m[3]);
  const dt = new Date(y, mo, d);
  if (dt.getFullYear() !== y || dt.getMonth() !== mo || dt.getDate() !== d) return null;
  return dt;
}

function fmtIso(y, mo, d) {
  return `${y}-${String(mo + 1).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
}

const todayIso = computed(() => {
  const n = new Date();
  return fmtIso(n.getFullYear(), n.getMonth(), n.getDate());
});

const initDate = parseIso(props.modelValue) || new Date();
const viewYear = ref(initDate.getFullYear());
const viewMonth = ref(initDate.getMonth()); // 0..11

watch(() => props.modelValue, (v) => {
  const dt = parseIso(v);
  if (dt) {
    viewYear.value = dt.getFullYear();
    viewMonth.value = dt.getMonth();
  }
});

const cells = computed(() => {
  const y = viewYear.value;
  const m = viewMonth.value;
  const firstDow = new Date(y, m, 1).getDay();
  const daysInCur = new Date(y, m + 1, 0).getDate();
  const daysInPrev = new Date(y, m, 0).getDate();
  const list = [];

  for (let i = firstDow - 1; i >= 0; i--) {
    const d = daysInPrev - i;
    const py = m === 0 ? y - 1 : y;
    const pm = m === 0 ? 11 : m - 1;
    const iso = fmtIso(py, pm, d);
    list.push({ day: d, iso, muted: true, disabled: isDisabled(iso) });
  }
  for (let d = 1; d <= daysInCur; d++) {
    const iso = fmtIso(y, m, d);
    list.push({ day: d, iso, muted: false, disabled: isDisabled(iso) });
  }
  const rem = 42 - list.length;
  for (let d = 1; d <= rem; d++) {
    const ny = m === 11 ? y + 1 : y;
    const nm = m === 11 ? 0 : m + 1;
    const iso = fmtIso(ny, nm, d);
    list.push({ day: d, iso, muted: true, disabled: isDisabled(iso) });
  }
  return list;
});

function isDisabled(iso) {
  if (props.min && iso < props.min) return true;
  if (props.max && iso > props.max) return true;
  return false;
}

function shiftMonth(delta) {
  let m = viewMonth.value + delta;
  let y = viewYear.value;
  while (m < 0) { m += 12; y -= 1; }
  while (m > 11) { m -= 12; y += 1; }
  viewYear.value = y;
  viewMonth.value = m;
}

function positionPop() {
  const el = triggerRef.value;
  if (!el) return;
  const r = el.getBoundingClientRect();
  const popW = 264;
  const popH = 312;
  const spaceBelow = window.innerHeight - r.bottom;
  const openUp = spaceBelow < popH && r.top > popH;
  const left = Math.max(8, Math.min(r.right - popW, window.innerWidth - popW - 8));
  popStyle.value = {
    position: "fixed",
    left: `${Math.max(8, r.left + popW <= window.innerWidth - 8 ? r.left : left)}px`,
    top: openUp ? "auto" : `${r.bottom + 6}px`,
    bottom: openUp ? `${window.innerHeight - r.top + 6}px` : "auto",
  };
}

async function toggle() {
  open.value = !open.value;
  if (open.value) {
    const dt = parseIso(props.modelValue) || new Date();
    viewYear.value = dt.getFullYear();
    viewMonth.value = dt.getMonth();
    await nextTick();
    positionPop();
  }
}

function pick(iso) {
  if (isDisabled(iso)) return;
  emit("update:modelValue", iso);
  emit("change", iso);
  open.value = false;
}

function clear() {
  emit("update:modelValue", "");
  emit("change", "");
  open.value = false;
}

function pickToday() {
  if (!isDisabled(todayIso.value)) pick(todayIso.value);
}

function onDocDown(e) {
  if (!open.value) return;
  if (triggerRef.value?.contains(e.target)) return;
  if (popRef.value?.contains(e.target)) return;
  open.value = false;
}

function onKey(e) {
  if (e.key === "Escape" && open.value) open.value = false;
}

function onScrollResize() {
  if (open.value) positionPop();
}

onMounted(() => {
  window.addEventListener("mousedown", onDocDown);
  window.addEventListener("keydown", onKey);
  window.addEventListener("resize", onScrollResize);
  window.addEventListener("scroll", onScrollResize, true);
});
onUnmounted(() => {
  window.removeEventListener("mousedown", onDocDown);
  window.removeEventListener("keydown", onKey);
  window.removeEventListener("resize", onScrollResize);
  window.removeEventListener("scroll", onScrollResize, true);
});
</script>

<template>
  <button
    ref="triggerRef"
    v-bind="$attrs"
    type="button"
    class="g-select g-date-btn"
    :class="[`sz-${size}`, { open, filled: !!modelValue }]"
    :style="width ? { '--g-min-w': width } : null"
    aria-haspopup="dialog"
    :aria-expanded="open"
    :aria-label="ariaLabel || placeholder"
    :data-value="modelValue || ''"
    @click="toggle"
  >
    <svg class="g-date-ico" viewBox="0 0 24 24" width="13.5" height="13.5" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <rect x="3" y="4" width="18" height="18" rx="3" />
      <line x1="16" y1="2" x2="16" y2="6" />
      <line x1="8" y1="2" x2="8" y2="6" />
      <line x1="3" y1="10" x2="21" y2="10" />
    </svg>
    <span class="g-date-txt mono" :class="{ muted: !modelValue }">{{ modelValue || placeholder }}</span>
    <span
      v-if="modelValue"
      class="g-date-x"
      role="button"
      title="清除日期"
      @click.stop="clear"
    >×</span>
  </button>

  <Teleport to="body">
    <Transition name="g-cal-fade">
      <div v-if="open" ref="popRef" class="g-cal-pop" :style="popStyle" role="dialog" aria-label="选择日期">
        <div class="g-cal-head">
          <button type="button" class="g-cal-nav" title="上一年" aria-label="上一年" @click="shiftMonth(-12)">«</button>
          <button type="button" class="g-cal-nav" title="上个月" aria-label="上个月" @click="shiftMonth(-1)">‹</button>
          <span class="g-cal-title mono">{{ viewYear }}年 {{ String(viewMonth + 1).padStart(2, '0') }}月</span>
          <button type="button" class="g-cal-nav" title="下个月" aria-label="下个月" @click="shiftMonth(1)">›</button>
          <button type="button" class="g-cal-nav" title="下一年" aria-label="下一年" @click="shiftMonth(12)">»</button>
        </div>

        <div class="g-cal-wk">
          <span v-for="w in WEEKDAYS" :key="w">{{ w }}</span>
        </div>

        <div class="g-cal-grid">
          <button
            v-for="c in cells"
            :key="c.iso"
            type="button"
            class="g-cal-day mono"
            :aria-label="c.iso"
            :aria-pressed="c.iso === modelValue"
            :data-date="c.iso"
            :class="{
              muted: c.muted,
              today: c.iso === todayIso,
              selected: c.iso === modelValue,
            }"
            :disabled="c.disabled"
            @click="pick(c.iso)"
          >
            {{ c.day }}
          </button>
        </div>

        <div class="g-cal-foot">
          <button type="button" class="g-cal-act" @click="clear">清除</button>
          <button type="button" class="g-cal-act primary" @click="pickToday">今天</button>
        </div>
      </div>
    </Transition>
  </Teleport>
</template>

<style scoped>
.g-date-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  justify-content: flex-start;
  padding-right: 10px;
}
.g-date-ico { color: var(--text-subtle); flex-shrink: 0; }
.g-date-txt { font-size: 12.5px; flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; text-align: left; white-space: nowrap; }
.g-date-x {
  width: 16px;
  height: 16px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 13px;
  line-height: 1;
  color: var(--text-subtle);
  transition: background .14s ease, color .14s ease;
}
.g-date-x:hover { background: var(--surface-2); color: var(--text); }
</style>

<style>
.g-cal-pop {
  z-index: 2100;
  width: 264px;
  padding: 12px;
  border-radius: 16px;
  background: var(--glass-strong, var(--surface));
  backdrop-filter: blur(22px) saturate(160%);
  -webkit-backdrop-filter: blur(22px) saturate(160%);
  border: 1px solid var(--border-strong, var(--border));
  box-shadow: 0 16px 40px rgba(15, 23, 42, 0.16);
  color: var(--text);
  user-select: none;
}
.g-cal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  margin-bottom: 8px;
}
.g-cal-title {
  flex: 1;
  text-align: center;
  font-size: 13px;
  font-weight: 700;
  color: var(--text);
}
.g-cal-nav {
  width: 26px;
  height: 26px;
  border-radius: 8px;
  border: 0;
  background: transparent;
  color: var(--text-muted);
  font-size: 15px;
  line-height: 1;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background .14s ease, color .14s ease;
}
.g-cal-nav:hover { background: var(--surface-2); color: var(--text); }
.g-cal-wk {
  display: grid;
  grid-template-columns: repeat(7, 1fr);
  margin-bottom: 4px;
  text-align: center;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-subtle);
}
.g-cal-grid {
  display: grid;
  grid-template-columns: repeat(7, 1fr);
  gap: 2px;
}
.g-cal-day {
  height: 30px;
  border: 0;
  border-radius: 9px;
  background: transparent;
  color: var(--text);
  font-size: 12px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  transition: background .12s ease, color .12s ease, transform .12s ease;
}
.g-cal-day:hover:not(:disabled) { background: var(--surface-2); }
.g-cal-day.muted { color: var(--text-subtle); opacity: 0.45; }
.g-cal-day.today {
  box-shadow: inset 0 0 0 1.5px var(--accent, #0e9f6e);
  font-weight: 700;
  color: var(--accent, #0e9f6e);
}
.g-cal-day.selected {
  background: var(--accent, #0e9f6e) !important;
  color: #fff !important;
  box-shadow: none;
  font-weight: 700;
}
.g-cal-day:disabled { opacity: 0.25; cursor: not-allowed; }
.g-cal-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--border);
}
.g-cal-act {
  border: 0;
  background: transparent;
  padding: 4px 10px;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 500;
  color: var(--text-muted);
  cursor: pointer;
  transition: background .14s ease, color .14s ease;
}
.g-cal-act:hover { background: var(--surface-2); color: var(--text); }
.g-cal-act.primary { color: var(--accent, #0e9f6e); font-weight: 600; }
.g-cal-fade-enter-active, .g-cal-fade-leave-active {
  transition: opacity .16s ease, transform .18s cubic-bezier(.22, 1, .36, 1);
}
.g-cal-fade-enter-from, .g-cal-fade-leave-to { opacity: 0; transform: translateY(-4px) scale(0.98); }
</style>
