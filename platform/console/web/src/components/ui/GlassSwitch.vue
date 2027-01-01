<script setup>
defineProps({
  modelValue: { type: Boolean, default: false },
  label: { type: String, default: "" },
  danger: { type: Boolean, default: false },
  ariaLabel: { type: String, default: "" },
});

const emit = defineEmits(["update:modelValue", "change"]);

function toggle(cur) {
  emit("update:modelValue", !cur);
  emit("change", !cur);
}
</script>

<template>
  <button
    type="button"
    role="switch"
    :aria-checked="modelValue"
    :aria-label="label || ariaLabel || '开关'"
    class="g-switch-wrap"
    @click="toggle(modelValue)"
  >
    <span class="g-switch" :class="{ on: modelValue, danger }">
      <i class="g-switch-thumb"></i>
    </span>
    <span v-if="label" class="g-switch-lbl">{{ label }}</span>
  </button>
</template>
