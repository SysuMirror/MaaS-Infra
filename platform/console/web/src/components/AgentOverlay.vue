<script setup>
import { computed } from "vue";
import { browserAgent, userTakeover } from "../composables/useBrowserAgent";

const isConfirm = computed(() => browserAgent.mood === "confirm");

const focusStyle = computed(() => {
  const h = browserAgent.highlight;
  return {
    transform: `translate3d(${h.left}px, ${h.top}px, 0)`,
    width: `${h.width}px`,
    height: `${h.height}px`,
  };
});

const notePlacement = computed(() => {
  const h = browserAgent.highlight;
  return h.top > 92 ? "above" : "below";
});

const cursorStyle = computed(() => ({
  transform: `translate3d(${browserAgent.cursor.x}px, ${browserAgent.cursor.y}px, 0)`,
}));

const rippleStyle = computed(() => ({
  left: `${browserAgent.ripple.x}px`,
  top: `${browserAgent.ripple.y}px`,
}));
</script>

<template>
  <Teleport to="body">
    <div class="agent-overlay-root" :class="{ active: browserAgent.active, confirm: isConfirm }" aria-live="polite">
      <!-- 1. Refined Viewport Edge Aura (GPU-composited, pointer-events: none) -->
      <Transition name="ba-fade">
        <div v-if="browserAgent.active" class="ba-aura" :class="{ confirm: isConfirm }" aria-hidden="true">
          <div class="ba-aura-ring"></div>
          <div class="ba-aura-glow"></div>
        </div>
      </Transition>

      <!-- 2. Floating Top Takeover Capsule (Only interactive element in overlay) -->
      <Transition name="ba-pill-spring">
        <div v-if="browserAgent.active" class="ba-pill-wrap">
          <div class="ba-pill" :class="{ confirm: isConfirm }">
            <span class="ba-pill-indicator" :class="{ confirm: isConfirm }">
              <svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M4.5 3.5l11 6.2-5 1.3-2.2 4.8-3.8-12.3z" />
              </svg>
            </span>
            <span class="ba-pill-title">运维Agent 接管中</span>
            <span class="ba-pill-sep" aria-hidden="true">·</span>
            <span class="ba-pill-status">{{ browserAgent.statusText }}</span>
            <span v-if="browserAgent.stepCount > 0" class="ba-pill-step">#{{ browserAgent.stepCount }}</span>
            <button type="button" class="ba-takeover-btn" @click="userTakeover">
              <span>接管</span>
              <kbd>Esc</kbd>
            </button>
          </div>
        </div>
      </Transition>

      <!-- 3. Target Element Focus Halo + Optional Guided-Tour Annotation -->
      <div
          v-if="browserAgent.active && browserAgent.highlight.visible"
          class="ba-focus"
          :class="[`risk-${browserAgent.highlight.risk}`]"
          :style="focusStyle"
          aria-hidden="true"
        >
          <div
            v-if="browserAgent.highlight.note"
            class="ba-focus-note"
            :class="[notePlacement, `risk-${browserAgent.highlight.risk}`]"
          >
            <span class="ba-note-dot"></span>
            <span>{{ browserAgent.highlight.note }}</span>
          </div>
        </div>

      <!-- 4. Click Ripple Wave -->
      <div
        v-if="browserAgent.active && browserAgent.ripple.seq > 0"
        :key="browserAgent.ripple.seq"
        class="ba-ripple"
        :class="{ confirm: isConfirm }"
        :style="rippleStyle"
        aria-hidden="true"
      ></div>

      <!-- 5. Simulated Bézier Cursor + Frosted Tag -->
      <Transition name="ba-fade">
        <div
          v-if="browserAgent.active && browserAgent.cursor.visible"
          class="ba-cursor"
          :class="{ clicking: browserAgent.cursor.clicking, typing: browserAgent.cursor.typing, confirm: isConfirm }"
          :style="cursorStyle"
          aria-hidden="true"
        >
          <svg class="ba-cursor-svg" viewBox="0 0 28 28" width="24" height="24" fill="none">
            <path
              d="M5.5 3.8L22.2 12.6C23.1 13.1 22.9 14.4 21.9 14.7L14.5 16.5L11.2 23.2C10.7 24.1 9.4 23.9 9.1 22.9L4.3 5.2C4.1 4.3 4.8 3.4 5.5 3.8Z"
              class="ba-cursor-fill"
              stroke="white"
              stroke-width="1.75"
              stroke-linejoin="round"
            />
          </svg>
          <span class="ba-cursor-tag" :class="{ confirm: isConfirm }">
            {{ browserAgent.cursor.typing ? "输入中…" : isConfirm ? "待确认" : "运维Agent" }}
          </span>
        </div>
      </Transition>
    </div>
  </Teleport>
</template>

<style>
.agent-overlay-root {
  position: fixed;
  inset: 0;
  z-index: 9800;
  pointer-events: none;
  overflow: hidden;
}

/* 1. Viewport Edge Aura — refined soft inner glow, zero plastic neon */
.ba-aura {
  position: fixed;
  inset: 0;
  pointer-events: none;
  --ba-c1: rgba(45, 168, 152, 0.52);
  --ba-c2: rgba(91, 124, 250, 0.50);
  --ba-c3: rgba(139, 92, 246, 0.42);
  --ba-soft: rgba(78, 148, 224, 0.22);
}

.ba-aura.confirm {
  --ba-c1: rgba(245, 158, 11, 0.62);
  --ba-c2: rgba(234, 88, 12, 0.52);
  --ba-c3: rgba(251, 191, 36, 0.56);
  --ba-soft: rgba(245, 158, 11, 0.24);
}

.ba-aura-glow {
  position: absolute;
  inset: 0;
  box-shadow:
    inset 0 0 28px 2px var(--ba-soft),
    inset 0 0 72px -8px var(--ba-soft);
  animation: ba-breathe 3.4s ease-in-out infinite;
}

.ba-aura-ring {
  position: absolute;
  inset: 0;
  padding: 2.5px;
  background: linear-gradient(120deg, var(--ba-c1), var(--ba-c2), var(--ba-c3), var(--ba-c1));
  background-size: 240% 240%;
  animation: ba-flow 4.8s ease-in-out infinite;
  -webkit-mask:
    linear-gradient(#fff 0 0) content-box,
    linear-gradient(#fff 0 0);
  -webkit-mask-composite: xor;
  mask-composite: exclude;
  opacity: 0.86;
}

@keyframes ba-flow {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

@keyframes ba-breathe {
  0%, 100% { opacity: 0.72; }
  50% { opacity: 1; }
}

/* 2. Floating Top Control Capsule */
.ba-pill-wrap {
  position: fixed;
  top: 14px;
  left: 50%;
  transform: translateX(-50%);
  pointer-events: auto;
  max-width: calc(100vw - 24px);
}

.ba-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 8px 6px 10px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.84);
  border: 1px solid rgba(91, 124, 250, 0.28);
  box-shadow:
    0 10px 30px -6px rgba(15, 23, 42, 0.16),
    0 0 0 1px rgba(255, 255, 255, 0.6) inset;
  backdrop-filter: blur(20px) saturate(165%);
  -webkit-backdrop-filter: blur(20px) saturate(165%);
  color: #0f172a;
  font-size: 12.5px;
  line-height: 1.2;
}

[data-theme="dark"] .ba-pill {
  background: rgba(18, 22, 32, 0.86);
  border-color: rgba(99, 146, 255, 0.34);
  box-shadow:
    0 12px 32px -6px rgba(0, 0, 0, 0.52),
    0 0 0 1px rgba(255, 255, 255, 0.06) inset;
  color: #e6ecf5;
}

.ba-pill.confirm {
  border-color: rgba(245, 158, 11, 0.5);
}

.ba-pill-indicator {
  width: 24px;
  height: 24px;
  border-radius: 999px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: linear-gradient(135deg, rgba(45, 168, 152, 0.16), rgba(91, 124, 250, 0.2));
  color: #2563eb;
  flex-shrink: 0;
}

[data-theme="dark"] .ba-pill-indicator {
  color: #7dd3fc;
}

.ba-pill-indicator.confirm {
  background: rgba(245, 158, 11, 0.18);
  color: #d97706;
}

.ba-pill-title {
  font-weight: 600;
  white-space: nowrap;
}

.ba-pill-sep {
  opacity: 0.38;
}

.ba-pill-status {
  max-width: 280px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  opacity: 0.84;
}

.ba-pill-step {
  font-size: 11px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  padding: 2px 6px;
  border-radius: 999px;
  background: rgba(100, 116, 139, 0.12);
  opacity: 0.78;
}

.ba-takeover-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid rgba(15, 23, 42, 0.12);
  background: rgba(15, 23, 42, 0.06);
  color: inherit;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: transform 0.18s cubic-bezier(0.22, 1.4, 0.36, 1), background 0.16s ease;
  white-space: nowrap;
}

[data-theme="dark"] .ba-takeover-btn {
  border-color: rgba(255, 255, 255, 0.14);
  background: rgba(255, 255, 255, 0.08);
}

.ba-takeover-btn:hover {
  background: rgba(239, 68, 68, 0.14);
  border-color: rgba(239, 68, 68, 0.35);
  color: #dc2626;
  transform: scale(1.03);
}

[data-theme="dark"] .ba-takeover-btn:hover {
  color: #fca5a5;
}

.ba-takeover-btn:active {
  transform: scale(0.96);
}

.ba-takeover-btn kbd {
  font-size: 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  padding: 1px 4px;
  border-radius: 4px;
  background: rgba(100, 116, 139, 0.16);
  opacity: 0.78;
}

/* 3. Target Focus Halo + Callout */
.ba-focus {
  position: fixed;
  top: 0;
  left: 0;
  border-radius: 12px;
  border: 1.5px solid rgba(59, 130, 246, 0.72);
  background: rgba(59, 130, 246, 0.06);
  box-shadow:
    0 0 0 4px rgba(59, 130, 246, 0.14),
    0 8px 24px -8px rgba(37, 99, 235, 0.25);
  transition:
    transform 0.24s cubic-bezier(0.22, 1.18, 0.36, 1),
    width 0.24s cubic-bezier(0.22, 1.18, 0.36, 1),
    height 0.24s cubic-bezier(0.22, 1.18, 0.36, 1),
    border-color 0.2s ease;
}

.ba-focus.risk-high {
  border-color: rgba(245, 158, 11, 0.88);
  background: rgba(245, 158, 11, 0.08);
  box-shadow:
    0 0 0 5px rgba(245, 158, 11, 0.18),
    0 8px 24px -8px rgba(217, 119, 6, 0.3);
}

.ba-focus-note {
  position: absolute;
  left: 0;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  max-width: min(320px, 82vw);
  padding: 6px 11px;
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.9);
  color: #f8fafc;
  font-size: 12px;
  line-height: 1.35;
  font-weight: 500;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.24);
  backdrop-filter: blur(12px);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.ba-focus-note.above {
  bottom: calc(100% + 8px);
}

.ba-focus-note.below {
  top: calc(100% + 8px);
}

.ba-focus-note.risk-high {
  background: rgba(146, 64, 14, 0.94);
  color: #fef3c7;
}

.ba-note-dot {
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: #38bdf8;
  flex-shrink: 0;
}

.ba-focus-note.risk-high .ba-note-dot {
  background: #fbbf24;
}

/* 4. Click Ripple */
.ba-ripple {
  position: fixed;
  width: 14px;
  height: 14px;
  margin-left: -7px;
  margin-top: -7px;
  border-radius: 999px;
  border: 2px solid rgba(59, 130, 246, 0.78);
  background: rgba(59, 130, 246, 0.16);
  animation: ba-ripple-out 0.46s cubic-bezier(0.16, 1, 0.3, 1) forwards;
}

.ba-ripple.confirm {
  border-color: rgba(245, 158, 11, 0.85);
  background: rgba(245, 158, 11, 0.18);
}

@keyframes ba-ripple-out {
  0% { transform: scale(0.6); opacity: 0.95; }
  100% { transform: scale(3.4); opacity: 0; }
}

/* 5. Simulated Cursor */
.ba-cursor {
  position: fixed;
  top: 0;
  left: 0;
  will-change: transform;
  filter: drop-shadow(0 5px 10px rgba(15, 23, 42, 0.26));
}

.ba-cursor-svg {
  display: block;
  transform-origin: 4px 4px;
  transition: transform 0.14s cubic-bezier(0.22, 1.5, 0.36, 1);
}

.ba-cursor.clicking .ba-cursor-svg {
  transform: scale(0.84) rotate(-5deg);
}

.ba-cursor-fill {
  fill: #2563eb;
}

.ba-cursor.confirm .ba-cursor-fill {
  fill: #d97706;
}

.ba-cursor-tag {
  position: absolute;
  left: 18px;
  top: 18px;
  padding: 2px 8px;
  border-radius: 999px;
  background: #1d4ed8;
  color: #ffffff;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.01em;
  white-space: nowrap;
  box-shadow: 0 4px 12px rgba(37, 99, 235, 0.32);
}

.ba-cursor-tag.confirm {
  background: #b45309;
  box-shadow: 0 4px 12px rgba(217, 119, 6, 0.34);
}

/* Transitions */
.ba-fade-enter-active,
.ba-fade-leave-active {
  transition: opacity 0.28s ease;
}
.ba-fade-enter-from,
.ba-fade-leave-to {
  opacity: 0;
}

.ba-pill-spring-enter-active {
  transition: transform 0.34s cubic-bezier(0.22, 1.32, 0.36, 1), opacity 0.22s ease;
}
.ba-pill-spring-leave-active {
  transition: transform 0.2s ease, opacity 0.18s ease;
}
.ba-pill-spring-enter-from,
.ba-pill-spring-leave-to {
  opacity: 0;
  transform: translate(-50%, -14px) scale(0.95);
}

.ba-focus {
  animation: ba-focus-in 0.2s cubic-bezier(0.22, 1.15, 0.36, 1) both;
}

@keyframes ba-focus-in {
  0% { opacity: 0.25; }
  100% { opacity: 1; }
}

[data-theme="dark"] .ba-focus {
  border-color: rgba(96, 165, 250, 0.88);
  background: rgba(59, 130, 246, 0.10);
  box-shadow:
    0 0 0 4px rgba(59, 130, 246, 0.22),
    0 12px 32px -8px rgba(37, 99, 235, 0.42);
}

[data-theme="dark"] .ba-focus-note {
  background: rgba(15, 23, 42, 0.94);
  border: 1px solid rgba(96, 165, 250, 0.36);
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.48);
}

@media (max-width: 640px) {
  .ba-pill-title,
  .ba-pill-sep,
  .ba-pill-step,
  .ba-takeover-btn kbd {
    display: none;
  }
  .ba-pill-status {
    max-width: 56vw;
  }
}
</style>
