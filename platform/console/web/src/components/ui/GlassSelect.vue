<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref } from "vue";

defineOptions({ inheritAttrs: false });

let uidCounter = 0;

const props = defineProps({
  modelValue: { type: [String, Number], default: "" },
  options: { type: Array, default: () => [] },
  placeholder: { type: String, default: "请选择" },
  size: { type: String, default: "md" }, // md | sm
  mono: { type: Boolean, default: false },
  minWidth: { type: String, default: "" },
  ariaLabel: { type: String, default: "" },
});

const emit = defineEmits(["update:modelValue", "change"]);

const menuId = `g-select-menu-${++uidCounter}`;
const open = ref(false);
const triggerRef = ref(null);
const menuRef = ref(null);
const menuStyle = ref({});

const normalized = computed(() =>
  (props.options || []).map((o) =>
    typeof o === "object" && o !== null
      ? { value: o.value, label: o.label ?? String(o.value) }
      : { value: o, label: String(o) }
  )
);

const activeIndex = computed(() =>
  normalized.value.findIndex((o) => String(o.value) === String(props.modelValue))
);

const activeLabel = computed(() => {
  const hit = normalized.value[activeIndex.value];
  return hit ? hit.label : props.placeholder;
});

function positionMenu() {
  const el = triggerRef.value;
  if (!el) return;
  const r = el.getBoundingClientRect();
  const spaceBelow = window.innerHeight - r.bottom;
  const estH = Math.min(260, normalized.value.length * 36 + 16);
  const openUp = spaceBelow < estH && r.top > estH;
  const minW = Math.min(Math.max(r.width, 140), window.innerWidth - 16);
  menuStyle.value = {
    position: "fixed",
    left: `${Math.max(8, Math.min(r.left, window.innerWidth - minW - 8))}px`,
    top: openUp ? "auto" : `${r.bottom + 6}px`,
    bottom: openUp ? `${window.innerHeight - r.top + 6}px` : "auto",
    minWidth: `${minW}px`,
    maxWidth: `${Math.min(340, window.innerWidth - 16)}px`,
  };
}

async function toggle() {
  open.value = !open.value;
  if (open.value) {
    await nextTick();
    positionMenu();
  }
}

function pick(opt) {
  emit("update:modelValue", opt.value);
  emit("change", opt.value);
  open.value = false;
  triggerRef.value?.focus();
}

function onTriggerKey(e) {
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    if (!normalized.value.length) return;
    if (!open.value) {
      toggle();
      return;
    }
    const dir = e.key === "ArrowDown" ? 1 : -1;
    const next = (activeIndex.value + dir + normalized.value.length) % normalized.value.length;
    pick(normalized.value[next]);
  } else if (e.key === "Escape" && open.value) {
    open.value = false;
  }
}

function onDocClick(e) {
  if (!open.value) return;
  if (triggerRef.value?.contains(e.target)) return;
  if (menuRef.value?.contains(e.target)) return;
  open.value = false;
}

function onKey(e) {
  if (e.key === "Escape" && open.value) open.value = false;
}

function onScrollResize() {
  if (open.value) positionMenu();
}

onMounted(() => {
  window.addEventListener("mousedown", onDocClick);
  window.addEventListener("keydown", onKey);
  window.addEventListener("resize", onScrollResize);
  window.addEventListener("scroll", onScrollResize, true);
});
onUnmounted(() => {
  window.removeEventListener("mousedown", onDocClick);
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
    role="combobox"
    aria-haspopup="listbox"
    :aria-expanded="open"
    :aria-controls="menuId"
    :aria-label="ariaLabel || placeholder"
    :data-value="String(modelValue ?? '')"
    class="g-select"
    :class="[`sz-${size}`, { open, mono }]"
    :style="minWidth ? { '--g-min-w': minWidth } : null"
    @click="toggle"
    @keydown="onTriggerKey"
  >
    <span class="g-select-val">{{ activeLabel }}</span>
    <svg class="g-select-chev" viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M5.5 7.5L10 12l4.5-4.5" />
    </svg>
  </button>

  <Teleport to="body">
    <Transition name="pop-spring">
      <div
        v-if="open"
        :id="menuId"
        ref="menuRef"
        role="listbox"
        :aria-label="ariaLabel || placeholder"
        class="g-select-menu"
        :style="menuStyle"
      >
        <button
          v-for="opt in normalized"
          :key="String(opt.value)"
          type="button"
          role="option"
          :aria-selected="String(opt.value) === String(modelValue)"
          :data-value="String(opt.value)"
          class="g-select-opt"
          :class="{ active: String(opt.value) === String(modelValue), mono }"
          @click="pick(opt)"
        >
          <span class="g-opt-lbl">{{ opt.label }}</span>
          <svg v-if="String(opt.value) === String(modelValue)" viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M4.5 10.5l3.5 3.5 7.5-8" />
          </svg>
        </button>
      </div>
    </Transition>
  </Teleport>
</template>
