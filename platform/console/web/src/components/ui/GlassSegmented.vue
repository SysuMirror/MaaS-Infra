<script setup>
import { computed } from "vue";

const props = defineProps({
  modelValue: { type: [String, Number], required: true },
  options: { type: Array, default: () => [] },
  size: { type: String, default: "sm" },
  ariaLabel: { type: String, default: "切换选项" },
});

const emit = defineEmits(["update:modelValue", "change"]);

const items = computed(() =>
  (props.options || []).map((o) =>
    typeof o === "object" && o !== null ? o : { value: o, label: String(o) }
  )
);

function pick(v) {
  emit("update:modelValue", v);
  emit("change", v);
}
</script>

<template>
  <div class="g-seg" :class="`sz-${size}`" role="radiogroup" :aria-label="ariaLabel">
    <button
      v-for="it in items"
      :key="String(it.value)"
      type="button"
      role="radio"
      :aria-checked="String(it.value) === String(modelValue)"
      :data-value="String(it.value)"
      class="g-seg-btn"
      :class="{ active: String(it.value) === String(modelValue) }"
      @click="pick(it.value)"
    >
      {{ it.label }}
    </button>
  </div>
</template>
