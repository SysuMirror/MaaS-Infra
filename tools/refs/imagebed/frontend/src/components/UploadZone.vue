<script setup lang="ts">
import { ref } from 'vue'

const props = defineProps<{ uploading?: boolean }>()
const emit = defineEmits<{ (e: 'files', files: File[]): void }>()

const inputRef = ref<HTMLInputElement>()
const dragging = ref(false)

function onPick() {
  inputRef.value?.click()
}

function onInput(e: Event) {
  const target = e.target as HTMLInputElement
  if (target.files && target.files.length) {
    emit('files', Array.from(target.files))
    target.value = ''
  }
}

function onDrop(e: DragEvent) {
  dragging.value = false
  if (e.dataTransfer?.files?.length) {
    emit('files', Array.from(e.dataTransfer.files))
  }
}
</script>

<template>
  <div
    class="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed border-slate-300 bg-white py-10 transition"
    :class="dragging ? 'border-indigo-500 bg-indigo-50' : 'hover:border-indigo-400 hover:bg-indigo-50/40'"
    @click="onPick"
    @dragover.prevent="dragging = true"
    @dragleave.prevent="dragging = false"
    @drop.prevent="onDrop"
  >
    <div class="text-3xl">{{ props.uploading ? '⏳' : '📤' }}</div>
    <div class="text-sm font-medium text-slate-700">
      {{ props.uploading ? '上传中…' : '点击或拖拽图片到此处上传' }}
    </div>
    <div class="text-xs text-slate-400">支持 png / jpg / gif / webp / bmp / svg，单文件 ≤ 20MB</div>
    <input ref="inputRef" type="file" accept="image/*" multiple class="hidden" @change="onInput" />
  </div>
</template>
