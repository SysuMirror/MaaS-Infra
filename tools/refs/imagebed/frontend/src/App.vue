<script setup lang="ts">
import { computed } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { auth, clearAuth } from './store/auth'
import Toast from './components/Toast.vue'

const route = useRoute()
const router = useRouter()

const logoUrl = import.meta.env.BASE_URL + 'logo.png'
const showNav = computed(() => route.name !== 'login')

function logout() {
  clearAuth()
  router.push('/login')
}
</script>

<template>
  <div class="min-h-screen bg-slate-50">
    <Toast />

    <header
      v-if="showNav"
      class="sticky top-0 z-40 border-b border-slate-200 bg-white/80 backdrop-blur"
    >
      <div class="mx-auto flex h-14 max-w-6xl items-center gap-6 px-4">
        <router-link to="/" class="flex items-center gap-2 text-lg font-semibold text-slate-800">
          <img :src="logoUrl" alt="图床" class="h-6 w-6 object-contain" />
          <span>图床</span>
        </router-link>

        <nav class="flex items-center gap-1 text-sm">
          <router-link
            to="/"
            class="rounded-lg px-3 py-1.5 transition"
            :class="
              route.name === 'images'
                ? 'bg-indigo-50 font-medium text-indigo-600'
                : 'text-slate-600 hover:bg-slate-100'
            "
          >
            图片
          </router-link>
          <router-link
            to="/tokens"
            class="rounded-lg px-3 py-1.5 transition"
            :class="
              route.name === 'tokens'
                ? 'bg-indigo-50 font-medium text-indigo-600'
                : 'text-slate-600 hover:bg-slate-100'
            "
          >
            Token
          </router-link>
        </nav>

        <div class="ml-auto flex items-center gap-3">
          <span class="text-sm text-slate-600">{{ auth.user?.name }}</span>
          <button
            class="rounded-lg border border-slate-200 px-3 py-1.5 text-sm text-slate-600 transition hover:bg-slate-100"
            @click="logout"
          >
            退出
          </button>
        </div>
      </div>
    </header>

    <main class="mx-auto max-w-6xl px-4 py-6">
      <router-view />
    </main>
  </div>
</template>
