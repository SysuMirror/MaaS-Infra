<script setup>
import { computed } from "vue";
import { browserAgent, userTakeover } from "../composables/useBrowserAgent";

const isConfirm = computed(() => browserAgent.mood === "confirm");

const pillLabel = computed(() => {
  if (isConfirm.value) return "等待管理员确认操作";
  return "运维Agent 正在操作页面";
});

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
      <!-- 1. Multi-hue Soft Diffused Viewport Edge Aura (Sky Blue / Cyan / Lavender / Warm Gold) -->
      <Transition name="ba-fade">
        <div v-if="browserAgent.active" class="ba-aura" :class="{ confirm: isConfirm }" aria-hidden="true">
          <div class="ba-aura-edge ba-aura-top"></div>
          <div class="ba-aura-edge ba-aura-bottom"></div>
          <div class="ba-aura-edge ba-aura-left"></div>
          <div class="ba-aura-edge ba-aura-right"></div>
          <div class="ba-aura-rim"></div>
        </div>
      </Transition>

      <!-- 2. Minimal Dark Translucent Takeover Pill -->
      <Transition name="ba-pill-spring">
        <div v-if="browserAgent.active" class="ba-pill-wrap">
          <div class="ba-pill" :class="{ confirm: isConfirm }">
            <span class="ba-pill-star" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="19" height="19" fill="none">
                <defs>
                  <linearGradient id="baStarMain" x1="3" y1="2" x2="21" y2="22" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stop-color="#FDE68A" />
                    <stop offset="35%" stop-color="#67E8F9" />
                    <stop offset="70%" stop-color="#38BDF8" />
                    <stop offset="100%" stop-color="#2563EB" />
                  </linearGradient>
                  <linearGradient id="baStarWarm" x1="2" y1="2" x2="22" y2="22" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stop-color="#FEF08A" />
                    <stop offset="55%" stop-color="#F59E0B" />
                    <stop offset="100%" stop-color="#EA580C" />
                  </linearGradient>
                </defs>
                <path
                  d="M11.6 2.2C12.1 7.6 15.8 10.6 21.8 11.4C15.9 12.6 13.1 15.5 12.4 21.8C11.2 16.0 8.2 13.0 2.2 12.2C8.0 11.1 10.6 8.1 11.6 2.2Z"
                  :fill="isConfirm ? 'url(#baStarWarm)' : 'url(#baStarMain)'"
                />
              </svg>
            </span>
            <span class="ba-pill-text">{{ pillLabel }}</span>
            <button
              type="button"
              class="ba-stop-btn"
              title="点击或按 Esc 停止并接管"
              @click="userTakeover"
            >
              停止
            </button>
          </div>
        </div>
      </Transition>

      <!-- 3. Soft Luminous Element Focus Halo + Dark Frosted Callout -->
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

      <!-- 5. Iridescent Gradient Pointer + Compact Sky-Blue Rounded Badge -->
      <Transition name="ba-fade">
        <div
          v-if="browserAgent.active && browserAgent.cursor.visible"
          class="ba-cursor"
          :class="{ clicking: browserAgent.cursor.clicking, typing: browserAgent.cursor.typing, confirm: isConfirm }"
          :style="cursorStyle"
          aria-hidden="true"
        >
          <svg class="ba-cursor-svg" viewBox="0 0 26 26" width="22" height="22" fill="none">
            <defs>
              <linearGradient id="baCursorGrad" x1="4" y1="3" x2="19" y2="22" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stop-color="#0284C7" />
                <stop offset="48%" stop-color="#38BDF8" />
                <stop offset="78%" stop-color="#7DD3FC" />
                <stop offset="100%" stop-color="#FBBF24" />
              </linearGradient>
              <linearGradient id="baCursorWarn" x1="4" y1="3" x2="19" y2="22" gradientUnits="userSpaceOnUse">
                <stop offset="0%" stop-color="#F59E0B" />
                <stop offset="100%" stop-color="#EA580C" />
              </linearGradient>
            </defs>
            <path
              d="M4.4 2.8L20.6 11.9C21.4 12.35 21.2 13.55 20.3 13.75L13.5 15.25L10.35 21.45C9.9 22.3 8.65 22.1 8.4 21.15L3.35 4.05C3.15 3.3 3.75 2.45 4.4 2.8Z"
              :fill="isConfirm ? 'url(#baCursorWarn)' : 'url(#baCursorGrad)'"
              stroke="rgba(255,255,255,0.68)"
              stroke-width="1.1"
              stroke-linejoin="round"
            />
          </svg>
          <span class="ba-cursor-tag" :class="{ confirm: isConfirm }">
            {{ browserAgent.cursor.typing ? "输入中" : isConfirm ? "待确认" : "运维Agent" }}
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

/* 1. Multi-hue Soft Diffused Viewport Edge Aura */
.ba-aura {
  position: fixed;
  inset: 0;
  pointer-events: none;
  animation: ba-aura-breathe 5.4s ease-in-out infinite;
}

.ba-aura-edge {
  position: absolute;
  pointer-events: none;
  will-change: opacity, transform;
}

.ba-aura-top {
  top: -22px;
  left: -24px;
  right: -24px;
  height: 46px;
  background: linear-gradient(90deg, rgba(56, 189, 248, 0.72) 0%, rgba(96, 165, 250, 0.56) 44%, rgba(129, 140, 248, 0.48) 76%, rgba(56, 189, 248, 0.68) 100%);
  filter: blur(26px);
  opacity: 0.72;
}

.ba-aura-bottom {
  bottom: -24px;
  left: -24px;
  right: -24px;
  height: 52px;
  background: linear-gradient(90deg, rgba(251, 191, 36, 0.78) 0%, rgba(245, 158, 11, 0.58) 28%, rgba(253, 224, 71, 0.46) 56%, rgba(56, 189, 248, 0.56) 84%, rgba(96, 165, 250, 0.68) 100%);
  filter: blur(28px);
  opacity: 0.68;
}

.ba-aura-left {
  top: -20px;
  bottom: -20px;
  left: -22px;
  width: 44px;
  background: linear-gradient(180deg, rgba(56, 189, 248, 0.74) 0%, rgba(125, 211, 252, 0.52) 36%, rgba(253, 230, 138, 0.56) 72%, rgba(245, 158, 11, 0.78) 100%);
  filter: blur(26px);
  opacity: 0.68;
}

.ba-aura-right {
  top: -20px;
  bottom: -20px;
  right: -22px;
  width: 44px;
  background: linear-gradient(180deg, rgba(96, 165, 250, 0.68) 0%, rgba(56, 189, 248, 0.56) 48%, rgba(129, 140, 248, 0.54) 78%, rgba(56, 189, 248, 0.68) 100%);
  filter: blur(26px);
  opacity: 0.64;
}

.ba-aura-rim {
  position: absolute;
  inset: 0;
  padding: 2px;
  background: linear-gradient(
    135deg,
    rgba(56, 189, 248, 0.85) 0%,
    rgba(125, 211, 252, 0.72) 26%,
    rgba(129, 140, 248, 0.65) 52%,
    rgba(251, 191, 36, 0.78) 78%,
    rgba(56, 189, 248, 0.85) 100%
  );
  background-size: 220% 220%;
  animation: ba-rim-flow 6.5s ease-in-out infinite;
  -webkit-mask:
    linear-gradient(#fff 0 0) content-box,
    linear-gradient(#fff 0 0);
  -webkit-mask-composite: xor;
  mask-composite: exclude;
  opacity: 0.76;
}

/* Warm amber confirmation mood */
.ba-aura.confirm .ba-aura-top,
.ba-aura.confirm .ba-aura-bottom,
.ba-aura.confirm .ba-aura-left,
.ba-aura.confirm .ba-aura-right {
  background: linear-gradient(135deg, rgba(251, 191, 36, 0.78), rgba(245, 158, 11, 0.62), rgba(234, 88, 12, 0.68));
}
.ba-aura.confirm .ba-aura-rim {
  background: linear-gradient(135deg, rgba(251, 191, 36, 0.9), rgba(245, 158, 11, 0.85), rgba(234, 88, 12, 0.88));
}

[data-theme="dark"] .ba-aura-top,
[data-theme="dark"] .ba-aura-bottom,
[data-theme="dark"] .ba-aura-left,
[data-theme="dark"] .ba-aura-right {
  opacity: 0.78;
}

@keyframes ba-rim-flow {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

@keyframes ba-aura-breathe {
  0%, 100% { opacity: 0.84; }
  50% { opacity: 1; }
}

/* 2. Minimal Dark Translucent Takeover Pill */
.ba-pill-wrap {
  position: fixed;
  top: 12px;
  left: 50%;
  transform: translateX(-50%);
  pointer-events: auto;
  max-width: calc(100vw - 24px);
}

.ba-pill {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  padding: 8px 12px 8px 13px;
  border-radius: 14px;
  background: rgba(38, 40, 44, 0.86);
  backdrop-filter: blur(22px) saturate(160%);
  -webkit-backdrop-filter: blur(22px) saturate(160%);
  border: 1px solid rgba(255, 255, 255, 0.11);
  box-shadow:
    0 12px 30px -8px rgba(0, 0, 0, 0.36),
    0 0 0 0.5px rgba(255, 255, 255, 0.06) inset;
  color: rgba(255, 255, 255, 0.94);
  font-size: 13px;
  line-height: 1.25;
}

.ba-pill.confirm {
  border-color: rgba(251, 191, 36, 0.45);
}

.ba-pill-star {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  filter: drop-shadow(0 0 6px rgba(56, 189, 248, 0.48));
  animation: ba-star-pulse 2.8s ease-in-out infinite;
}

@keyframes ba-star-pulse {
  0%, 100% { transform: scale(1) rotate(0deg); }
  50% { transform: scale(1.08) rotate(8deg); }
}

.ba-pill-text {
  font-weight: 500;
  letter-spacing: 0.01em;
  white-space: nowrap;
}

.ba-stop-btn {
  margin-left: 8px;
  padding: 3px 9px;
  border-radius: 8px;
  border: none;
  background: transparent;
  color: rgba(255, 255, 255, 0.92);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  transition: background 0.16s ease, color 0.16s ease, transform 0.12s ease;
}

.ba-stop-btn:hover {
  background: rgba(255, 255, 255, 0.14);
  color: #ffffff;
}

.ba-stop-btn:active {
  transform: scale(0.95);
}

/* 3. Target Focus Halo + Dark Frosted Callout */
.ba-focus {
  position: fixed;
  top: 0;
  left: 0;
  border-radius: 14px;
  border: 1.5px solid rgba(56, 189, 248, 0.78);
  background: rgba(56, 189, 248, 0.055);
  box-shadow:
    0 0 0 4px rgba(56, 189, 248, 0.14),
    0 10px 26px -8px rgba(14, 165, 233, 0.24);
  transition:
    transform 0.24s cubic-bezier(0.22, 1.18, 0.36, 1),
    width 0.24s cubic-bezier(0.22, 1.18, 0.36, 1),
    height 0.24s cubic-bezier(0.22, 1.18, 0.36, 1),
    border-color 0.2s ease;
  animation: ba-focus-in 0.2s cubic-bezier(0.22, 1.15, 0.36, 1) both;
}

@keyframes ba-focus-in {
  0% { opacity: 0.35; }
  100% { opacity: 1; }
}

[data-theme="dark"] .ba-focus {
  border-color: rgba(125, 211, 252, 0.85);
  background: rgba(56, 189, 248, 0.09);
  box-shadow:
    0 0 0 4px rgba(56, 189, 248, 0.20),
    0 12px 32px -8px rgba(14, 165, 233, 0.38);
}

.ba-focus.risk-high {
  border-color: rgba(251, 191, 36, 0.88);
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
  background: rgba(36, 38, 42, 0.88);
  border: 1px solid rgba(255, 255, 255, 0.11);
  color: rgba(255, 255, 255, 0.94);
  font-size: 12px;
  line-height: 1.35;
  font-weight: 500;
  box-shadow: 0 10px 26px rgba(0, 0, 0, 0.26);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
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
  background: rgba(120, 53, 15, 0.92);
  border-color: rgba(251, 191, 36, 0.34);
  color: #fef3c7;
}

.ba-note-dot {
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: linear-gradient(135deg, #38bdf8, #fbbf24);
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
  border: 2px solid rgba(56, 189, 248, 0.88);
  background: rgba(56, 189, 248, 0.22);
  animation: ba-ripple-out 0.52s cubic-bezier(0.16, 1, 0.3, 1) forwards;
}

.ba-ripple.confirm {
  border-color: rgba(245, 158, 11, 0.9);
  background: rgba(245, 158, 11, 0.22);
}

@keyframes ba-ripple-out {
  0% { transform: scale(0.5); opacity: 0.95; }
  100% { transform: scale(3.4); opacity: 0; }
}

/* 5. Iridescent Gradient Pointer + Sky-Blue Rounded Badge */
.ba-cursor {
  position: fixed;
  top: 0;
  left: 0;
  will-change: transform;
  pointer-events: none;
}

.ba-cursor-svg {
  display: block;
  filter: drop-shadow(0 3px 7px rgba(14, 165, 233, 0.34));
  transform-origin: 4px 3px;
  transition: transform 0.14s cubic-bezier(0.22, 1.4, 0.36, 1);
}

.ba-cursor.clicking .ba-cursor-svg {
  transform: scale(0.84) translate(1px, 1px);
}

.ba-cursor-tag {
  position: absolute;
  left: 16px;
  top: 19px;
  padding: 4px 10px;
  border-radius: 8px;
  background: linear-gradient(135deg, #2599f8 0%, #0ea5e9 100%);
  color: #ffffff;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.25;
  letter-spacing: 0.015em;
  white-space: nowrap;
  box-shadow:
    0 6px 16px -3px rgba(14, 165, 233, 0.44),
    0 0 0 1px rgba(255, 255, 255, 0.18) inset;
}

.ba-cursor-tag.confirm {
  background: linear-gradient(135deg, #f59e0b 0%, #ea580c 100%);
  box-shadow: 0 6px 16px -3px rgba(234, 88, 12, 0.44);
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
  transition: transform 0.32s cubic-bezier(0.22, 1.32, 0.36, 1), opacity 0.2s ease;
}
.ba-pill-spring-leave-active {
  transition: transform 0.18s ease, opacity 0.16s ease;
}
.ba-pill-spring-enter-from,
.ba-pill-spring-leave-to {
  opacity: 0;
  transform: translate(-50%, -12px) scale(0.95);
}

@media (max-width: 640px) {
  .ba-pill {
    padding: 7px 10px 7px 11px;
    font-size: 12.5px;
    gap: 7px;
  }
  .ba-stop-btn {
    margin-left: 4px;
    font-size: 12.5px;
  }
}
</style>
