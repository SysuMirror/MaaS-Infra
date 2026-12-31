<script setup>
import { computed } from "vue";
import { browserAgent, setDockDodge, userTakeover } from "../composables/useBrowserAgent";

const isConfirm = computed(() => browserAgent.mood === "confirm");

const pillLabel = computed(() => {
  if (isConfirm.value) return browserAgent.statusText || "等待管理员确认操作";
  return browserAgent.statusText || "运维Agent 正在操作页面";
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
  return h.top > 110 ? "above" : "below";
});

const noteAlign = computed(() => {
  if (typeof window === "undefined") return "align-left";
  const h = browserAgent.highlight;
  return h.left + 320 > window.innerWidth - 16 ? "align-right" : "align-left";
});

const cursorStyle = computed(() => ({
  transform: `translate3d(${browserAgent.cursor.x}px, ${browserAgent.cursor.y}px, 0)`,
}));

const cursorFlipLeft = computed(() => {
  if (typeof window === "undefined") return false;
  return browserAgent.cursor.x > window.innerWidth - 126;
});

const cursorFlipUp = computed(() => {
  if (typeof window === "undefined") return false;
  return browserAgent.cursor.y > window.innerHeight - 68;
});

const rippleStyle = computed(() => ({
  left: `${browserAgent.ripple.x}px`,
  top: `${browserAgent.ripple.y}px`,
}));
</script>

<template>
  <Teleport to="body">
    <div class="agent-overlay-root" :class="{ active: browserAgent.active, confirm: isConfirm }" aria-live="polite">
      <!-- 1. Living Fluid Conic-Gradient Viewport Edge Aurora (GPU-composited 360° flow) -->
      <Transition name="ba-fade">
        <div v-if="browserAgent.active" class="ba-aura" :class="{ confirm: isConfirm }" aria-hidden="true">
          <div class="ba-aura-wash"></div>
          <div class="ba-aura-rim"></div>
        </div>
      </Transition>

      <!-- 2. Responsive Floating Dark Frosted Takeover Pill (never overflows on 320px-390px mobile) -->
      <Transition name="ba-pill-spring">
        <div v-if="browserAgent.active" class="ba-pill-wrap">
          <div class="ba-pill" :class="{ confirm: isConfirm }">
            <span class="ba-pill-star" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="none">
                <defs>
                  <linearGradient id="baStarMain" x1="3" y1="2" x2="21" y2="22" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stop-color="#FDE68A" />
                    <stop offset="35%" stop-color="#67E8F9" />
                    <stop offset="70%" stop-color="#38BDF8" />
                    <stop offset="100%" stop-color="#818CF8" />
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
            <span class="ba-pill-text" :title="pillLabel">{{ pillLabel }}</span>
            <div class="ba-pill-acts">
              <button
                v-if="browserAgent.dockDodge && !isConfirm"
                type="button"
                class="ba-peek-btn"
                title="恢复展开对话面板"
                @click="setDockDodge(false)"
              >
                对话
              </button>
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
          :class="[notePlacement, noteAlign, `risk-${browserAgent.highlight.risk}`]"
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

      <!-- 5. Iridescent Gradient Pointer + Edge-Aware Rounded Badge -->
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
                <stop offset="78%" stop-color="#818CF8" />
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
              stroke="rgba(255,255,255,0.72)"
              stroke-width="1.1"
              stroke-linejoin="round"
            />
          </svg>
          <span
            class="ba-cursor-tag"
            :class="{ confirm: isConfirm, 'flip-left': cursorFlipLeft, 'flip-up': cursorFlipUp }"
          >
            {{ browserAgent.cursor.typing ? "输入中" : isConfirm ? "待确认" : "运维Agent" }}
          </span>
        </div>
      </Transition>
    </div>
  </Teleport>
</template>

<style>
@property --ba-angle {
  syntax: "<angle>";
  initial-value: 0deg;
  inherits: false;
}

@property --ba-angle-rev {
  syntax: "<angle>";
  initial-value: 180deg;
  inherits: false;
}

.agent-overlay-root {
  position: fixed;
  inset: 0;
  z-index: 9800;
  pointer-events: none;
  overflow: hidden;
}

/* 1. Ethereal Feathered Liquid-Light Edge Aura (harmonized with frosted mint/sky glass) */
.ba-aura {
  position: fixed;
  inset: 0;
  pointer-events: none;
}

/* Soft, feathered ambient light washing inward from all 4 edges (zero hard inner line, zero RGB neon) */
.ba-aura-wash {
  position: absolute;
  inset: 0;
  background: conic-gradient(
    from var(--ba-angle),
    rgba(56, 189, 248, 0.42) 0%,
    rgba(45, 212, 191, 0.36) 24%,
    rgba(129, 140, 248, 0.34) 48%,
    rgba(125, 211, 252, 0.38) 72%,
    rgba(56, 189, 248, 0.42) 100%
  );
  -webkit-mask-image:
    linear-gradient(to bottom, #000 0%, rgba(0, 0, 0, 0.25) 3.5%, transparent 10%, transparent 90%, rgba(0, 0, 0, 0.25) 96.5%, #000 100%),
    linear-gradient(to right, #000 0%, rgba(0, 0, 0, 0.25) 4%, transparent 11%, transparent 89%, rgba(0, 0, 0, 0.25) 96%, #000 100%);
  -webkit-mask-composite: source-over;
  mask-image:
    linear-gradient(to bottom, #000 0%, rgba(0, 0, 0, 0.25) 3.5%, transparent 10%, transparent 90%, rgba(0, 0, 0, 0.25) 96.5%, #000 100%),
    linear-gradient(to right, #000 0%, rgba(0, 0, 0, 0.25) 4%, transparent 11%, transparent 89%, rgba(0, 0, 0, 0.25) 96%, #000 100%);
  mask-composite: add;
  opacity: 0.82;
  animation:
    ba-spin 7.5s linear infinite,
    ba-glow-breathe 4.6s ease-in-out infinite;
}

/* Whisper-thin 1.5px silky luminous hairline drifting gently along the screen border */
.ba-aura-rim {
  position: absolute;
  inset: 0;
  padding: 1.5px;
  background: conic-gradient(
    from var(--ba-angle),
    rgba(56, 189, 248, 0.72) 0%,
    rgba(45, 212, 191, 0.65) 26%,
    rgba(129, 140, 248, 0.58) 54%,
    rgba(186, 230, 253, 0.78) 78%,
    rgba(56, 189, 248, 0.72) 100%
  );
  -webkit-mask:
    linear-gradient(#fff 0 0) content-box,
    linear-gradient(#fff 0 0);
  -webkit-mask-composite: xor;
  mask-composite: exclude;
  opacity: 0.68;
  animation: ba-spin 7.5s linear infinite;
}

/* Warm amber confirmation mood (subtle, restrained gold-amber light) */
.ba-aura.confirm .ba-aura-wash {
  background: conic-gradient(
    from var(--ba-angle),
    rgba(251, 191, 36, 0.42) 0%,
    rgba(245, 158, 11, 0.34) 36%,
    rgba(253, 224, 71, 0.38) 68%,
    rgba(251, 191, 36, 0.42) 100%
  );
  animation:
    ba-spin 5s linear infinite,
    ba-glow-breathe 2.8s ease-in-out infinite;
}
.ba-aura.confirm .ba-aura-rim {
  background: conic-gradient(
    from var(--ba-angle),
    rgba(251, 191, 36, 0.82) 0%,
    rgba(245, 158, 11, 0.72) 45%,
    rgba(254, 240, 138, 0.86) 75%,
    rgba(251, 191, 36, 0.82) 100%
  );
  animation: ba-spin 5s linear infinite;
}

[data-theme="dark"] .ba-aura-wash { opacity: 0.92; }
[data-theme="dark"] .ba-aura-rim { opacity: 0.78; }

@keyframes ba-spin {
  to { --ba-angle: 360deg; }
}

@keyframes ba-glow-breathe {
  0%, 100% { opacity: 0.68; }
  50% { opacity: 0.96; }
}

@media (prefers-reduced-motion: reduce) {
  .ba-aura-wash, .ba-aura-rim, .ba-pill-star { animation: none; }
}

/* 2. Responsive Floating Dark Translucent Takeover Pill */
.ba-pill-wrap {
  position: fixed;
  top: max(10px, env(safe-area-inset-top));
  left: 12px;
  right: 12px;
  display: flex;
  justify-content: center;
  pointer-events: none;
}

.ba-pill {
  pointer-events: auto;
  display: flex;
  align-items: center;
  gap: 8px;
  max-width: min(500px, 100%);
  width: fit-content;
  min-width: 0;
  padding: 7px 9px 7px 12px;
  border-radius: 999px;
  background: rgba(24, 28, 34, 0.86);
  backdrop-filter: blur(22px) saturate(170%);
  -webkit-backdrop-filter: blur(22px) saturate(170%);
  border: 1px solid rgba(255, 255, 255, 0.13);
  box-shadow:
    0 12px 30px -8px rgba(0, 0, 0, 0.36),
    0 0 0 0.5px rgba(255, 255, 255, 0.06) inset;
  color: rgba(255, 255, 255, 0.95);
  font-size: 13px;
  line-height: 1.25;
  overflow: hidden;
}

.ba-pill.confirm {
  border-color: rgba(251, 191, 36, 0.5);
  box-shadow:
    0 12px 30px -8px rgba(180, 83, 9, 0.42),
    0 0 0 0.5px rgba(251, 191, 36, 0.18) inset;
}

.ba-pill-star {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  filter: drop-shadow(0 0 7px rgba(56, 189, 248, 0.55));
  animation: ba-star-pulse 2.4s ease-in-out infinite;
}

@keyframes ba-star-pulse {
  0%, 100% { transform: scale(1) rotate(0deg); }
  50% { transform: scale(1.12) rotate(12deg); }
}

.ba-pill-text {
  flex: 1 1 auto;
  min-width: 0;
  font-weight: 500;
  letter-spacing: 0.01em;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.ba-pill-acts {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  flex-shrink: 0;
  margin-left: 2px;
}

.ba-peek-btn {
  padding: 4px 9px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: rgba(255, 255, 255, 0.09);
  color: rgba(255, 255, 255, 0.92);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  flex-shrink: 0;
  transition: background 0.16s ease, transform 0.12s ease;
}
.ba-peek-btn:hover { background: rgba(255, 255, 255, 0.18); }
.ba-peek-btn:active { transform: scale(0.95); }

.ba-stop-btn {
  padding: 4px 10px;
  border-radius: 999px;
  border: none;
  background: rgba(255, 255, 255, 0.14);
  color: #ffffff;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  flex-shrink: 0;
  transition: background 0.16s ease, transform 0.12s ease;
}
.ba-stop-btn:hover { background: rgba(239, 68, 68, 0.85); }
.ba-stop-btn:active { transform: scale(0.95); }

/* 3. Target Focus Halo + Dark Frosted Callout */
.ba-focus {
  position: fixed;
  top: 0;
  left: 0;
  border-radius: 14px;
  border: 1.5px solid rgba(56, 189, 248, 0.82);
  background: rgba(56, 189, 248, 0.06);
  box-shadow:
    0 0 0 4px rgba(56, 189, 248, 0.15),
    0 10px 26px -8px rgba(14, 165, 233, 0.26);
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
  border-color: rgba(125, 211, 252, 0.88);
  background: rgba(56, 189, 248, 0.1);
  box-shadow:
    0 0 0 4px rgba(56, 189, 248, 0.22),
    0 12px 32px -8px rgba(14, 165, 233, 0.38);
}

.ba-focus.risk-high {
  border-color: rgba(251, 191, 36, 0.9);
  background: rgba(245, 158, 11, 0.09);
  box-shadow:
    0 0 0 5px rgba(245, 158, 11, 0.2),
    0 8px 24px -8px rgba(217, 119, 6, 0.32);
}

.ba-focus-note {
  position: absolute;
  left: 0;
  display: inline-flex;
  align-items: flex-start;
  gap: 6px;
  width: max-content;
  max-width: min(350px, 84vw);
  padding: 7px 12px;
  border-radius: 11px;
  background: rgba(24, 28, 34, 0.9);
  border: 1px solid rgba(255, 255, 255, 0.12);
  color: rgba(255, 255, 255, 0.95);
  font-size: 12px;
  line-height: 1.45;
  font-weight: 500;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  white-space: normal;
  word-break: break-word;
}
.ba-focus-note.align-right { left: auto; right: 0; }
.ba-focus-note.above { bottom: calc(100% + 8px); }
.ba-focus-note.below { top: calc(100% + 8px); }
.ba-focus-note.risk-high {
  background: rgba(120, 53, 15, 0.94);
  border-color: rgba(251, 191, 36, 0.38);
  color: #fef3c7;
}

.ba-note-dot {
  width: 6px;
  height: 6px;
  margin-top: 5px;
  border-radius: 999px;
  background: linear-gradient(135deg, #38bdf8, #fbbf24);
  flex-shrink: 0;
}
.ba-focus-note.risk-high .ba-note-dot { background: #fbbf24; }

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

/* 5. Iridescent Gradient Pointer + Edge-Aware Badge */
.ba-cursor {
  position: fixed;
  top: 0;
  left: 0;
  will-change: transform;
  pointer-events: none;
}

.ba-cursor-svg {
  display: block;
  filter: drop-shadow(0 3px 7px rgba(14, 165, 233, 0.36));
  transform-origin: 4px 3px;
  transition: transform 0.14s cubic-bezier(0.22, 1.4, 0.36, 1);
}
.ba-cursor.clicking .ba-cursor-svg { transform: scale(0.84) translate(1px, 1px); }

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
  transition: left 0.15s ease, right 0.15s ease, top 0.15s ease;
}
.ba-cursor-tag.flip-left {
  left: auto;
  right: 12px;
}
.ba-cursor-tag.flip-up {
  top: -26px;
}
.ba-cursor-tag.confirm {
  background: linear-gradient(135deg, #f59e0b 0%, #ea580c 100%);
  box-shadow: 0 6px 16px -3px rgba(234, 88, 12, 0.44);
}

/* Transitions */
.ba-fade-enter-active, .ba-fade-leave-active { transition: opacity 0.28s ease; }
.ba-fade-enter-from, .ba-fade-leave-to { opacity: 0; }

.ba-pill-spring-enter-active { transition: transform 0.32s cubic-bezier(0.22, 1.32, 0.36, 1), opacity 0.2s ease; }
.ba-pill-spring-leave-active { transition: transform 0.18s ease, opacity 0.16s ease; }
.ba-pill-spring-enter-from, .ba-pill-spring-leave-to { opacity: 0; transform: translateY(-12px) scale(0.95); }

@media (max-width: 640px) {
  .ba-pill-wrap { left: 10px; right: 10px; }
  .ba-pill {
    width: 100%;
    padding: 6px 8px 6px 10px;
    font-size: 12px;
    gap: 6px;
  }
  .ba-peek-btn, .ba-stop-btn {
    padding: 3px 8px;
    font-size: 11.5px;
  }
}
</style>
