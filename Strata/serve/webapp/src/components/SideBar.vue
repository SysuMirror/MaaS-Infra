<script setup>
// 对话页的会话栏：新建 + 按日期分组的历史。
//
// 只管会话 —— 视图切换留在页头的横向标签页里（和原版一致），这里不再放导航。
// 视觉上只用原版设计系统里已有的东西：.st-btn 的圆角与描边、--st-* 令牌、原版图标 sprite。
// 会话条目就是「一行字 + hover 才出现的删除按钮」，和原版表格行一样克制。
import { computed } from "vue";
import { useI18n } from "vue-i18n";
import Icon from "./Icon.vue";
import { toast } from "../api.js";
import { app, setSide, toggleSide, isNarrow } from "../store.js";
import { activeChat, chats, cloud, deleteChat, grouped, newChat, openChat, pullCloud, restoreChat, saveActive } from "../chats.js";

const { t } = useI18n();

const groups = computed(() => grouped());
const title = (c) => c.title || t("chat.untitled");

function onNew() {
  saveActive();                       // 先把当前会话的最后状态落盘
  newChat();
  if (isNarrow()) setSide(false);     // 手机上开完新会话就把抽屉收走，别挡着输入框
}

function onOpen(c) {
  if (c.id === chats.activeId) { if (isNarrow()) setSide(false); return; }
  saveActive();
  openChat(c.id);
  if (isNarrow()) setSide(false);
}

function onDelete(c) {
  const gone = deleteChat(c.id);
  if (!gone) return;
  toast("info", t("chat.deleted"), t("chat.deleted.sub"), 6000,
        { label: t("toast.undo"), run: () => restoreChat(gone) });
}
</script>

<template>
  <aside class="side" :data-rail="app.side ? null : '1'" :aria-label="t('chat.history')">
    <!-- 收起后只剩一条窄轨 + 展开按钮。放在会话栏自己身上，而不是页头 ——
         页头里一旦有「只在这页出现」的元素，切标签时整条页头就会横移。 -->
    <button v-if="!app.side" class="side__expand" :title="t('nav.toggle')" :aria-label="t('nav.toggle')"
            @click="toggleSide"><Icon name="chevron" cls="st-icon st-icon--sm" /></button>

    <div class="side__head">
      <button class="st-btn st-btn--secondary side__new" @click="onNew">
        <Icon name="plus" cls="st-icon st-icon--sm" />{{ t("chat.new") }}
      </button>
      <button class="side__collapse" :title="t('nav.toggle')" :aria-label="t('nav.toggle')" @click="toggleSide">
        <Icon name="panel" cls="st-icon st-icon--sm" /></button>
    </div>

    <div class="side__list">
      <template v-for="g in groups" :key="g.key">
        <p class="side__group">{{ t(`chat.group.${g.label}`) }}</p>
        <div v-for="c in g.items" :key="c.id" class="side__conv"
             :data-active="c.id === chats.activeId ? '1' : null"
             role="button" tabindex="0" @click="onOpen(c)" @keydown.enter="onOpen(c)">
          <span class="side__conv-title">{{ title(c) }}</span>
          <button class="side__conv-del" :title="t('common.remove')" :aria-label="t('common.remove')"
                  @click.stop="onDelete(c)">
            <Icon name="trash" cls="st-icon st-icon--sm" />
          </button>
        </div>
      </template>
      <p v-if="!groups.length" class="side__empty">{{ t("chat.history.empty") }}</p>
    </div>

    <div class="side__foot">
      <span v-if="activeChat && activeChat.messages.length" class="side__count">
        {{ t("chat.turns", { n: activeChat.messages.length }) }}</span>
      <!-- 对话存在哪儿：登录后跟着账号走（换设备也能看到同一批），没登录就只在本机 -->
      <button class="side__cloud" :data-s="cloud.state" :title="t('chat.cloud.hint')"
              @click="pullCloud()">
        <Icon :name="cloud.state === 'on' ? 'check' : cloud.state === 'error' ? 'warning' : 'disk'"
              cls="st-icon st-icon--sm" />
        {{ t(`chat.cloud.${cloud.state}`) }}
      </button>
    </div>
  </aside>
</template>

<style scoped>
.side { flex: none; width: 244px; display: flex; flex-direction: column; background: var(--st-surface);
        border-right: 1px solid var(--st-line); overflow: hidden; transition: width 140ms var(--st-ease); }
/* 窄轨：只留一个展开按钮 */
.side[data-rail] { width: 44px; align-items: center; padding-top: 10px; }
/* 收起时里面的内容一律藏掉。用 CSS 而不是 v-show —— 手机上它是滑出屏幕的抽屉，
   内容得一直渲染着，否则滑出动画期间面板是空的（先空一下再滑走）。 */
.side[data-rail] .side__head,
.side[data-rail] .side__list,
.side[data-rail] .side__foot { display: none; }
.side__expand { width: 30px; height: 30px; display: inline-flex; align-items: center; justify-content: center;
                border: 1px solid var(--st-line); border-radius: 10px; background: transparent;
                color: var(--st-ink-muted); cursor: pointer; }
.side__expand:hover { background: var(--st-surface-2); color: var(--st-ink); }
/* 同步状态：一行小字，颜色区分「在云上 / 只在本机 / 出错」 */
.side__cloud { display: inline-flex; align-items: center; gap: 5px; max-width: 100%; padding: 2px 6px;
               border: 0; border-radius: 6px; background: transparent; cursor: pointer;
               font-size: var(--st-fs-xs); color: var(--st-ink-muted); font-family: var(--st-font); }
.side__cloud:hover { background: var(--st-surface-2); color: var(--st-ink-soft); }
.side__cloud[data-s="on"] { color: var(--st-accent-text); }
.side__cloud[data-s="syncing"] { color: var(--st-ink-soft); }
.side__cloud[data-s="error"] { color: var(--st-danger-text); }
.side__expand .st-icon { transform: rotate(180deg); }   /* chevron 朝下，转成朝右 */

.side__head { flex: none; display: flex; gap: 6px; align-items: center;
              padding: var(--st-s-3) var(--st-s-3) var(--st-s-2); }
.side__new { flex: 1; min-width: 0; height: 38px; font-size: var(--st-fs-sm); }
.side__collapse { flex: none; width: 38px; height: 38px; display: inline-flex; align-items: center;
                  justify-content: center; border: 1px solid var(--st-line); border-radius: var(--st-radius, 10px);
                  background: transparent; color: var(--st-ink-muted); cursor: pointer; }
.side__collapse:hover { background: var(--st-surface-2); color: var(--st-ink); }

.side__list { flex: 1; min-height: 0; overflow-y: auto; padding: 0 var(--st-s-3) var(--st-s-3); }
.side__group { margin: var(--st-s-3) 0 6px; padding: 0 10px; font-size: var(--st-fs-xs); font-weight: 600;
               color: var(--st-ink-muted); }
.side__empty { margin: var(--st-s-3) 0 0; padding: 0 10px; font-size: var(--st-fs-xs); color: var(--st-ink-muted); }

.side__conv { display: flex; align-items: center; gap: 6px; height: 36px; padding: 0 6px 0 10px;
              border-radius: 10px; cursor: pointer; color: var(--st-ink-soft); }
.side__conv:hover { background: var(--st-surface-2); }
.side__conv:focus-visible { outline: 2px solid var(--st-focus); outline-offset: 1px; }
.side__conv[data-active] { background: var(--st-accent-tint); color: var(--st-accent-text); font-weight: var(--st-fw-bold); }
.side__conv-title { flex: 1; min-width: 0; font-size: var(--st-fs-sm); white-space: nowrap; overflow: hidden;
                    text-overflow: ellipsis; }
.side__conv-del { flex: none; width: 24px; height: 24px; display: inline-flex; align-items: center;
                  justify-content: center; border: 0; border-radius: 7px; background: transparent;
                  color: var(--st-ink-muted); cursor: pointer; opacity: 0; transition: opacity var(--st-dur); }
.side__conv:hover .side__conv-del, .side__conv:focus-within .side__conv-del { opacity: 1; }
.side__conv-del:hover { background: var(--st-danger-tint); color: var(--st-danger-text); }

.side__foot { flex: none; display: flex; align-items: center; justify-content: flex-end;
              padding: 10px var(--st-s-4); border-top: 1px solid var(--st-line); min-height: 40px; }
.side__count { font-size: var(--st-fs-xs); color: var(--st-ink-muted); font-variant-numeric: tabular-nums; }

/* 手机上换成覆盖式抽屉：脱离文档流，关着时整块滑到屏幕外。
   244px 的固定栏在 390px 的屏上要占掉六成宽，绝不能让它在文档流里。
   窄轨那套在手机上没意义（又占宽度又不好点），所以展开按钮也一并藏掉 ——
   手机上的开关是正文左上角那个悬浮按钮（见 ChatView）。 */
@media (max-width: 720px) {
  .side { position: fixed; top: 0; bottom: 0; left: 0; z-index: 40; width: min(84vw, 320px);
          padding-top: 0; align-items: stretch; box-shadow: var(--st-sh-pop);
          transform: translateX(-100%); transition: transform 200ms var(--st-ease); }
  .side:not([data-rail]) { transform: none; }
  .side[data-rail] { width: min(84vw, 320px); }
  .side[data-rail] .side__head { display: flex; }
  .side[data-rail] .side__list { display: block; }
  .side[data-rail] .side__foot { display: flex; }
  .side__expand { display: none; }
  .side__conv { height: 44px; }          /* 手指点得着 */
}
@media (prefers-reduced-motion: reduce) {
  .side { transition: none; }
}</style>
