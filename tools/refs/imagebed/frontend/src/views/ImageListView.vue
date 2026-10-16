<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import {
  listImages,
  uploadImages,
  updateImage,
  deleteImage,
  type ImageItem,
} from '../api/image'
import { pushToast } from '../composables/toast'
import UploadZone from '../components/UploadZone.vue'
import ImageCard from '../components/ImageCard.vue'

const images = ref<ImageItem[]>([])
const total = ref(0)
const page = ref(1)
const pageSize = 24
const keyword = ref('')
const visibility = ref('')
const loading = ref(false)
const uploading = ref(false)

const totalPages = computed(() => Math.max(1, Math.ceil(total.value / pageSize)))

async function load() {
  loading.value = true
  try {
    const res = await listImages({
      page: page.value,
      page_size: pageSize,
      keyword: keyword.value || undefined,
      visibility: visibility.value || undefined,
    })
    images.value = res.list
    total.value = res.total
  } catch (e: any) {
    pushToast(e.message || '加载失败', 'error')
  } finally {
    loading.value = false
  }
}

async function onFiles(files: File[]) {
  const imgs = files.filter(
    (f) => f.type.startsWith('image/') || /\.(png|jpe?g|gif|webp|bmp|svg)$/i.test(f.name),
  )
  if (imgs.length === 0) {
    pushToast('请选择图片文件', 'error')
    return
  }
  uploading.value = true
  try {
    const res = await uploadImages(imgs)
    pushToast(`成功上传 ${res.length} 张图片`, 'success')
    page.value = 1
    await load()
  } catch (e: any) {
    pushToast(e.message || '上传失败', 'error')
  } finally {
    uploading.value = false
  }
}

async function onToggle(img: ImageItem) {
  const next = img.visibility === 'public' ? 'private' : 'public'
  try {
    await updateImage(img.id, next)
    img.visibility = next
    pushToast(next === 'public' ? '已设为公开' : '已设为私有', 'success')
  } catch (e: any) {
    pushToast(e.message || '操作失败', 'error')
  }
}

async function onDelete(id: number) {
  if (!window.confirm('确定删除这张图片吗？此操作不可恢复。')) return
  try {
    await deleteImage(id)
    pushToast('已删除', 'success')
    await load()
  } catch (e: any) {
    pushToast(e.message || '删除失败', 'error')
  }
}

function search() {
  page.value = 1
  load()
}

onMounted(load)
</script>

<template>
  <div>
    <UploadZone :uploading="uploading" @files="onFiles" />

    <div class="mt-5 flex flex-wrap items-center gap-3">
      <input
        v-model="keyword"
        @keyup.enter="search"
        placeholder="搜索文件名…"
        class="min-w-[200px] flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm outline-none transition focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
      />
      <select
        v-model="visibility"
        @change="search"
        class="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
      >
        <option value="">全部可见性</option>
        <option value="public">公开</option>
        <option value="private">私有</option>
      </select>
      <button
        class="rounded-lg bg-indigo-600 px-4 py-2 text-sm text-white transition hover:bg-indigo-700"
        @click="search"
      >
        搜索
      </button>
    </div>

    <div class="mt-3 text-sm text-slate-500">共 {{ total }} 张图片</div>

    <div v-if="loading" class="py-20 text-center text-slate-400">加载中…</div>
    <div v-else-if="images.length === 0" class="py-20 text-center text-slate-400">
      还没有图片，先上传一张吧
    </div>
    <div
      v-else
      class="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5"
    >
      <ImageCard
        v-for="img in images"
        :key="img.id"
        :image="img"
        @toggle="onToggle"
        @delete="onDelete"
      />
    </div>

    <div v-if="totalPages > 1" class="mt-6 flex items-center justify-center gap-3 text-sm">
      <button
        :disabled="page <= 1"
        class="rounded-lg border border-slate-300 px-3 py-1.5 disabled:opacity-40"
        @click="page--; load()"
      >
        上一页
      </button>
      <span class="text-slate-600">第 {{ page }} / {{ totalPages }} 页</span>
      <button
        :disabled="page >= totalPages"
        class="rounded-lg border border-slate-300 px-3 py-1.5 disabled:opacity-40"
        @click="page++; load()"
      >
        下一页
      </button>
    </div>
  </div>
</template>
