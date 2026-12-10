<script setup>
import { computed } from "vue";

const props = defineProps({
  modelValue: { type: [String, Number], required: true },
  options: { type: Array, default: () => [] },
  size: { type: String, default: "sm" },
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
  <div class="g-seg" :class="`sz-${size}`">
    <button
      v-for="it in items"
      :key="String(it.value)"
      type="button"
      class="g-seg-btn"
      :class="{ active: String(it.value) === String(modelValue) }"
      @click="pick(it.value)"
    >
      {{ it.label }}
    </button>
  </div>
</template>
