<script setup lang="ts">
import { computed, ref } from 'vue'
import type { ImageItem } from '../api/image'
import { formatBytes, dimension, copyText } from '../utils/format'
import { pushToast } from '../composables/toast'
import { auth } from '../store/auth'

const props = defineProps<{ image: ImageItem }>()
const emit = defineEmits<{
  (e: 'delete', id: number): void
  (e: 'toggle', image: ImageItem): void
}>()

const copied = ref('')

// 私有图直链需鉴权：<img> 不会带 Authorization 头，故对私有图追加 ?token= 会话令牌，
// 保证本人在管理页能看到缩略图、复制出的链接也可直接访问。
function signed(url: string): string {
  if (!url || props.image.visibility !== 'private') return url
  const sep = url.includes('?') ? '&' : '?'
  return `${url}${sep}token=${encodeURIComponent(auth.token)}`
}

const displayUrl = computed(() => signed(props.image.url))
const displayThumb = computed(() => signed(props.image.thumb_url || props.image.url))
const markdown = computed(() => `![${props.image.original_name}](${displayUrl.value})`)
const html = computed(() => `<img src="${displayUrl.value}" alt="${props.image.original_name}" />`)

async function copy(kind: string, text: string) {
  const ok = await copyText(text)
  if (ok) {
    copied.value = kind
    pushToast('已复制到剪贴板', 'success')
    setTimeout(() => (copied.value = ''), 1500)
  } else {
    pushToast('复制失败', 'error')
  }
}
</script>

<template>
  <div
    class="group overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm transition hover:shadow-md"
  >
    <a :href="displayUrl" target="_blank" rel="noopener" class="block aspect-square bg-slate-100">
      <img
        :src="displayThumb"
        :alt="image.original_name"
        loading="lazy"
        class="h-full w-full object-cover"
      />
    </a>

    <div class="p-3">
      <div class="flex items-start justify-between gap-2">
        <div class="min-w-0">
          <div class="truncate text-sm font-medium text-slate-800" :title="image.original_name">
            {{ image.original_name }}
          </div>
          <div class="mt-0.5 text-xs text-slate-400">
            {{ formatBytes(image.size) }}
            <template v-if="dimension(image.width, image.height)">
              · {{ dimension(image.width, image.height) }}
            </template>
          </div>
        </div>
        <span
          class="shrink-0 rounded px-1.5 py-0.5 text-xs"
          :class="
            image.visibility === 'public'
              ? 'bg-emerald-50 text-emerald-600'
              : 'bg-amber-50 text-amber-600'
          "
        >
          {{ image.visibility === 'public' ? '公开' : '私有' }}
        </span>
      </div>

      <div class="mt-2 grid grid-cols-2 gap-1.5 text-xs">
        <button
          class="rounded-md bg-slate-100 py-1.5 text-slate-600 transition hover:bg-slate-200"
          @click="copy('url', displayUrl)"
        >
          {{ copied === 'url' ? '已复制' : '复制链接' }}
        </button>
        <button
          class="rounded-md bg-slate-100 py-1.5 text-slate-600 transition hover:bg-slate-200"
          @click="copy('md', markdown)"
        >
          {{ copied === 'md' ? '已复制' : 'Markdown' }}
        </button>
        <button
          class="rounded-md bg-slate-100 py-1.5 text-slate-600 transition hover:bg-slate-200"
          @click="copy('html', html)"
        >
          {{ copied === 'html' ? '已复制' : 'HTML' }}
        </button>
        <button
          class="rounded-md bg-slate-100 py-1.5 text-slate-600 transition hover:bg-slate-200"
          @click="emit('toggle', image)"
        >
          {{ image.visibility === 'public' ? '设为私有' : '设为公开' }}
        </button>
      </div>

      <button
        class="mt-2 w-full rounded-md bg-rose-50 py-1.5 text-xs text-rose-500 transition hover:bg-rose-100"
        @click="emit('delete', image.id)"
      >
        删除
      </button>
    </div>
  </div>
</template>
