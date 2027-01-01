<script setup>
const props = defineProps({
  modelValue: { type: [String, Number], default: "" },
  type: { type: String, default: "text" },
  placeholder: { type: String, default: "" },
  size: { type: String, default: "md" }, // md | sm
  search: { type: Boolean, default: false },
  clearable: { type: Boolean, default: false },
  suffix: { type: String, default: "" },
  mono: { type: Boolean, default: false },
  width: { type: String, default: "" },
  ariaLabel: { type: String, default: "" },
});

const emit = defineEmits(["update:modelValue", "enter", "clear"]);

function onInput(e) {
  const val = e.target.value;
  if (props.type === "number") {
    emit("update:modelValue", val === "" ? "" : Number(val));
  } else {
    emit("update:modelValue", val);
  }
}

function clear() {
  emit("update:modelValue", "");
  emit("clear");
}
</script>

<template>
  <div class="g-input-wrap" :class="[`sz-${size}`, { mono }]" :style="width ? { width } : null">
    <svg v-if="search" class="g-input-ico" viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
      <circle cx="9" cy="9" r="5.5" />
      <path d="M13.5 13.5L17 17" />
    </svg>
    <input
      class="g-input"
      :type="type"
      :value="modelValue"
      :placeholder="placeholder"
      :aria-label="ariaLabel || placeholder || '输入框'"
      @input="onInput"
      @keydown.enter="$emit('enter')"
    />
    <button
      v-if="clearable && String(modelValue ?? '').length > 0"
      type="button"
      class="g-input-clear"
      title="清除"
      aria-label="清除输入"
      @click="clear"
    >
      ×
    </button>
    <span v-if="suffix" class="g-input-sfx mono">{{ suffix }}</span>
  </div>
</template>
