<script setup>
import { store, resolveModal } from "../stores/console";
</script>

<template>
  <div v-if="store.modal.open" class="modal-bg" @click.self="resolveModal(false)">
    <div class="modal">
      <h3>{{ store.modal.title }}</h3>
      <p>{{ store.modal.body }}</p>
      <div class="modal-foot">
        <button class="btn btn-sm" @click="resolveModal(false)">取消</button>
        <button class="btn btn-sm" :class="store.modal.danger ? 'btn-danger' : 'btn-primary'" @click="resolveModal(true)">确认</button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.modal-bg { position: fixed; inset: 0; z-index: 50; background: rgba(15, 23, 42, .45); backdrop-filter: blur(2px); display: flex; align-items: center; justify-content: center; padding: 20px; }
.modal { width: 100%; max-width: 440px; background: var(--st-surface); border: 1px solid var(--st-line); border-radius: 14px; padding: 22px 24px; box-shadow: var(--st-sh-pop); }
.modal h3 { margin: 0 0 8px; font-size: 16px; }
.modal p { margin: 0 0 18px; font-size: 13px; color: var(--st-ink-soft); white-space: pre-line; }
.modal-foot { display: flex; justify-content: flex-end; gap: 8px; }
</style>
