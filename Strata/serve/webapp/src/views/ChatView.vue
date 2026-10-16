<script setup>
// 对话视图：与原 app.js 的 Chat 段等价（流式、思考、MCP 工具调用、附件/拖拽/粘贴、停止、新对话、导出）。
// 会话本身（列表、当前会话、落盘）在 src/chats.js —— 这一页只管当前会话的消息。
import { ref, reactive, computed, watch, nextTick, onMounted, onBeforeUnmount } from "vue";
import { useI18n } from "vue-i18n";
import { store, toast, copyText, headers, fmt, apiKey } from "../api.js";
import { auth, openLogin } from "../auth.js";
import { app, settings, projectionLoaded, setSide } from "../store.js";
import { activeChat, newChat as startNewChat, saveActive } from "../chats.js";
import { loadSuggestions, rotate, startSuggestionLoop, stopSuggestionLoop, suggest } from "../suggestions.js";
import { FILE_SLUG } from "../brand.js";
import Icon from "../components/Icon.vue";
import MessageItem from "../components/MessageItem.vue";

const { t } = useI18n();
const emit = defineEmits(["open-sampling"]);

const chat = activeChat;
const messages = computed(() => (chat.value ? chat.value.messages : []));
const attachments = ref([]);
const busy = ref(null);                 // {controller, msg}
const input = ref("");
const inputEl = ref(null);
const scrollEl = ref(null);
const fileEl = ref(null);
const dragging = ref(false);

const empty = computed(() => messages.value.length === 0);
const streamingFor = (m) => busy.value && busy.value.msg === m;

// 空态的建议问题：池子 + 轮换 + 空闲时让模型自己补几条，都在 src/suggestions.js 里。
// 点一条就照原样发出去。
const SUGGESTIONS = computed(() => suggest.shown);
function useSuggestion(text) {
  input.value = text;
  send();
}

const saveChat = saveActive;

// ---- 滚动
const nearBottom = () => {
  const s = scrollEl.value;
  return s ? s.scrollHeight - s.scrollTop - s.clientHeight < 120 : true;
};
function scrollDown(force) {
  const s = scrollEl.value;
  if (s && (force || nearBottom())) s.scrollTop = s.scrollHeight;
}
const queueScroll = () => nextTick(() => scrollDown(false));

// ---- 请求体组装（与原 apiMessages/assistantMessages/userText/fileBlock 等价）
function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
function assistantMessages(m) {
  const ran = (m.tools || []).filter((x) => x.round != null && x.result != null && x.state !== "skipped");
  if (!ran.length) return m.text ? [{ role: "assistant", content: m.text }] : [];
  const out = [];
  let pos = 0;
  for (const r of [...new Set(ran.map((x) => x.round))]) {
    const calls = ran.filter((x) => x.round === r);
    const at = Math.min(Math.max(pos, calls[0].at || 0), m.text.length);
    out.push({ role: "assistant", content: m.text.slice(pos, at).trim(),
               tool_calls: calls.map((x) => ({ id: x.id, type: "function", function: { name: x.name, arguments: JSON.stringify(x.arguments || {}) } })) });
    for (const x of calls) out.push({ role: "tool", tool_call_id: x.id, content: x.result });
    pos = at;
  }
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({ role: "assistant", content: rest });
  return out;
}
function apiMessages() {
  const out = [];
  for (const m of messages.value) {
    if (m.role === "user") {
      const imgs = (m.images || []).filter((i) => i.url);
      const text = userText(m);
      out.push({ role: "user", content: imgs.length ? [{ type: "text", text },
        ...imgs.map((i) => ({ type: "image_url", image_url: { url: i.url } }))] : text });
    } else if (!m.error) {
      out.push(...assistantMessages(m));
    }
  }
  return out;
}

// ---- 流式里的一个工具事件（chunk 的 strata_mcp 字段）
function onTool(m, x) {
  if (x.event === "limit") { m.limit = x.max_rounds; return; }
  m.tools = m.tools || [];
  let tool = m.tools.find((y) => y.id === x.id);
  if (!tool) { tool = reactive({ id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing" }); m.tools.push(tool); }
  if (x.event === "call") {
    Object.assign(tool, { name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running" });
  } else if (x.event === "result") {
    Object.assign(tool, { result: x.text, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms,
                          state: x.skipped ? "skipped" : x.ok ? "done" : "error" });
  }
}

async function send() {
  const text = input.value.trim();
  if ((!text && !attachments.value.length) || busy.value) return;
  // 对话是对外的唯一门槛：没登录也没 token，就把人带到登录页（监控等页面不受影响）
  if (!auth.user && !apiKey()) {
    // 集市登录是整页跳走再跳回来，光靠「页面不卸载」留不住草稿 —— 落到本地，回来时再填回去
    store.set("draft", text);
    toast("warn", t("toast.nokey"), t("toast.nokey.sub"), 6000);
    openLogin();
    return;
  }
  const user = reactive({ role: "user", text,
                          images: attachments.value.filter((a) => a.kind !== "file").map((a) => reactive({ ...a })),
                          files: attachments.value.filter((a) => a.kind === "file").map((a) => reactive({ ...a })),
                          time: Date.now() });
  messages.value.push(user);
  attachments.value = [];
  input.value = "";
  store.set("draft", "");          // 发出去了，草稿就该清掉
  autosize();
  const m = reactive({ role: "assistant", text: "", reasoning: "", time: Date.now() });
  messages.value.push(m);
  await nextTick();
  scrollDown(true);

  const controller = new AbortController();
  busy.value = { controller, msg: m };

  const body = { model: app.health.model, messages: apiMessages(), stream: true, reasoning_effort: settings.thinking };
  if (settings.temperature > 0) {
    Object.assign(body, { temperature: +settings.temperature, top_p: +settings.top_p, top_k: +settings.top_k });
  } else {
    body.temperature = 0;
  }
  if (settings.seed) body.seed = +settings.seed;
  if (settings.max) body.max_tokens = +settings.max;
  if (projectionLoaded()) body.experimental_speed_projection = !!settings.esp;
  if (settings.mcp !== false && app.mcp.tools > 0) body.strata_mcp = true;

  let firstAt = null, thinkStart = null, usage = null;
  try {
    const r = await fetch("v1/chat/completions", { method: "POST", headers: headers(true),
                                                   body: JSON.stringify(body), signal: controller.signal });
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
      if (r.status === 401) { msg = t("toast.nokey.sub"); openLogin(); }
      throw new Error(msg);
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;          // ": keep-alive" 注释行（长提示词读取期间）
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let j;
        try { j = JSON.parse(data); } catch (e) { continue; }
        if (j.error) throw new Error(j.error.message || "the engine reported an error");
        if (j.usage) usage = j.usage;
        if (j.strata_mcp) onTool(m, j.strata_mcp);
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (!thinkStart) thinkStart = performance.now();
          if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += "\n\n";
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
          if (lastTool && m.text && lastTool.at === m.text.length) m.text += "\n\n";
          m.text += d.content;
        }
        queueScroll();
      }
    }
  } catch (e) {
    if (e.name === "AbortError") m.stopped = true;
    else { m.error = e.message || String(e); toast("error", t("toast.request.failed"), m.error, 6000); }
  }
  if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
  const n = usage ? usage.completion_tokens : null;
  if (n && firstAt) {
    const secs = (performance.now() - firstAt) / 1000;
    m.meta = `${fmt(n)} tokens${secs > 0.25 ? ` · ${fmt(n / secs, 1)} tok/s` : ""}${m.stopped ? ` · ${t("chat.stopped")}` : ""}` +
             (projectionLoaded() ? (settings.esp ? ` · ${t("req.esp.on")}` : ` · ${t("req.esp.off")}`) : "");
  } else if (m.stopped) {
    m.meta = t("chat.stopped");
  }
  for (const tool of m.tools || []) if (tool.state === "writing" || tool.state === "running") { tool.state = "skipped"; tool.ms = null; }
  const ran = (m.tools || []).filter((x) => x.state === "done" || x.state === "error").length;
  if (ran) m.meta = `${m.meta ? `${m.meta} · ` : ""}${ran} tool call${ran > 1 ? "s" : ""}`;
  if (m.limit) m.meta = `${m.meta || ""} · stopped at the limit of ${m.limit} tool rounds (mcp.max_rounds)`;
  busy.value = null;
  saveChat();
  scrollDown(true);
}

function stop() { if (busy.value) busy.value.controller.abort(); }

// 新对话。原版用一个「撤销」toast 兜底；现在会话都留在左侧栏里，不会丢，
// 所以不再需要撤销 —— 想回去点一下就行。
function newChat() {
  if (busy.value) { toast("warn", t("toast.still.writing"), t("toast.still.writing.sub")); return; }
  saveChat();
  startNewChat();
  nextTick(() => inputEl.value?.focus());
}

function exportChat() {
  if (!messages.value.length) { toast("info", t("toast.nothing.save")); return; }
  const tools = (m) => (m.tools || []).filter((x) => x.result != null).map((x) =>
    `<details><summary>Tool ${x.server ? `${x.server} / ` : ""}${x.tool || x.name}${x.ok ? "" : " (error)"}</summary>\n\n` +
    `\`\`\`json\n${JSON.stringify(x.arguments || {}, null, 2)}\n\`\`\`\n\n\`\`\`\n${x.result}\n\`\`\`\n\n</details>\n\n`).join("");
  const md = messages.value.map((m) => m.role === "user" ? `## You\n\n${m.text}\n` :
    `## ${app.health.model}\n\n${m.reasoning ? `<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}${tools(m)}${m.text || m.error || ""}\n`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
  a.download = `${FILE_SLUG}-chat-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// ---- 附件：按钮、拖拽、粘贴图片
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;
const MAX_TEXT_FILE = 512 * 1024;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
function addFiles(files) {
  for (const f of files) {
    if (f.type.startsWith("image/")) {
      if (!app.health.images) { toast("warn", t("toast.images.off"), t("toast.images.off.sub")); continue; }
      if (f.size > 20e6) { toast("warn", t("toast.image.big"), t("toast.image.big.sub", { name: f.name })); continue; }
      const r = new FileReader();
      r.onload = () => { attachments.value.push(reactive({ kind: "image", name: f.name || "pasted image", url: r.result })); };
      r.readAsDataURL(f);
      continue;
    }
    if (!isTextFile(f)) {
      toast("warn", t("toast.not.text"),
            t("toast.not.text.sub", { name: f.name, extra: app.health.images ? t("toast.or.pictures") : "" }));
      continue;
    }
    if (f.size > MAX_TEXT_FILE) { toast("warn", t("toast.file.big"), t("toast.file.big.sub", { name: f.name })); continue; }
    const r = new FileReader();
    r.onload = () => {
      const text = String(r.result);
      if (text.includes("\u0000")) { toast("warn", t("toast.binary"), t("toast.binary.sub", { name: f.name })); return; }
      attachments.value.push(reactive({ kind: "file", name: f.name, text }));
    };
    r.readAsText(f);
  }
}
function onFilePick(e) { addFiles(e.target.files); e.target.value = ""; }
function onDrop(e) {
  dragging.value = false;
  if (!e.dataTransfer || !e.dataTransfer.files.length) return;
  e.preventDefault();
  addFiles(e.dataTransfer.files);
  inputEl.value?.focus();
}
function onDragOver(e) {
  if (![...(e.dataTransfer || {}).types || []].includes("Files")) return;
  e.preventDefault();
  dragging.value = true;
}
function onPaste(e) {
  if (!app.health.images) return;
  const files = [...((e.clipboardData || {}).files || [])].filter((f) => f.type.startsWith("image/"));
  if (files.length) { e.preventDefault(); addFiles(files); }
}

// ---- 输入框
function autosize() {
  const el = inputEl.value;
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, innerHeight * 0.4)}px`;
}
function onKeydown(e) {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
}

// 正文里的代码块复制按钮（事件委托，与原 chat 容器上的处理一致）
function onChatClick(e) {
  const cc = e.target.closest("[data-code-copy]");
  if (cc) copyText(cc.closest(".st-code").querySelector("pre").textContent);
}

defineExpose({ startWith });
function startWith(q) { input.value = q; send(); }

// 换到另一场对话就换一批建议（同一场里不换，免得刚看中的那条被抽走）
watch(() => chat.value && chat.value.id, () => rotate());

onMounted(() => {
  if (!input.value) input.value = store.get("draft", "");   // 上次去登录时留下的草稿
  autosize();
  scrollDown(true);
  loadSuggestions();
  startSuggestionLoop();
  const q = new URLSearchParams(location.search).get("q");     // /?q=... 直接开聊（快捷方式）
  if (q) { history.replaceState(null, "", location.pathname + location.hash); startWith(q); }
});
onBeforeUnmount(() => {
  if (busy.value) busy.value.controller.abort();
  stopSuggestionLoop();
});
</script>

<template>
  <section class="view view--chat" :data-empty="empty ? '1' : null">
    <!-- 手机上才有：会话栏在手机上是抽屉，得有个东西把它叫出来。
         放正文里而不是页头 —— 页头里放「只在这页出现」的元素，切标签时整条页头会横移。 -->
    <button class="chat-menu" :title="t('chat.history')" :aria-label="t('chat.history')" @click="setSide(true)">
      <Icon name="panel" /></button>
    <div ref="scrollEl" class="chat-scroll">
      <div class="chat" @click="onChatClick">
        <div v-if="empty" class="chat-empty">
          <div class="chat-empty__title">{{ t("chat.empty.title") }}</div>
          <div class="chat-empty__sub">{{ app.health.model }} — {{ t("chat.empty.sub") }}</div>
          <div class="chat-suggests">
            <button v-for="s in SUGGESTIONS" :key="s" class="chat-suggest" type="button" @click="useSuggestion(s)">
              <span class="chat-suggest__text">{{ s }}</span>
              <Icon name="arrow" cls="st-icon st-icon--sm chat-suggest__arrow" />
            </button>
            <!-- 第三格之后正好空一格，把「换一批」放这儿，不用另外占一行 -->
            <button class="chat-suggest chat-suggest--more" type="button" @click="rotate()">
              <Icon name="refresh" cls="st-icon st-icon--sm" /><span>{{ t("chat.suggest.refresh") }}</span>
            </button>
          </div>
        </div>
        <MessageItem v-for="(m, i) in messages" :key="m.key || i" :m="m" :i="i"
                     :streaming="!!streamingFor(m)" :show-thinking="settings.show" />
      </div>
    </div>

    <div class="composer-wrap">
      <form class="st-composer" :class="{ dragging }" @submit.prevent="send"
            @dragover="onDragOver" @dragleave="dragging = false" @drop="onDrop">
        <div v-if="attachments.length" class="attachments">
          <span v-for="(a, i) in attachments" :key="i" class="chip">
            <Icon :name="a.kind === 'file' ? 'attach' : 'image'" cls="st-icon st-icon--sm" />{{ a.name }}
            <button type="button" class="st-btn st-btn--icon" :aria-label="t('common.remove')"
                    @click="attachments.splice(i, 1)"><Icon name="trash" /></button>
          </span>
        </div>
        <textarea ref="inputEl" v-model="input" rows="2" :placeholder="t('chat.placeholder')"
                  :aria-label="t('chat.aria.message')" @input="autosize" @keydown="onKeydown" @paste="onPaste"></textarea>
        <div class="st-composer__bar">
          <button type="button" class="st-btn st-btn--icon" :title="t('chat.attach')" :aria-label="t('chat.aria.attach')"
                  @click="fileEl.click()"><Icon name="attach" /></button>
          <input ref="fileEl" type="file" multiple hidden @change="onFilePick">
          <button type="button" class="st-btn st-btn--icon" :title="t('chat.new')" :aria-label="t('chat.aria.new')"
                  @click="newChat"><Icon name="new-chat" /></button>
          <button type="button" class="st-btn st-btn--icon" :title="t('chat.export')" :aria-label="t('chat.aria.export')"
                  @click="exportChat"><Icon name="download" /></button>
          <button type="button" class="st-btn st-btn--icon" :title="t('chat.sampling')" :aria-label="t('chat.sampling')"
                  @click="emit('open-sampling')"><Icon name="settings" /></button>
          <span class="spacer"></span>
          <span class="composer-hint">{{ busy ? "" : t("chat.hint.shift") }}</span>
          <button v-if="busy" type="button" class="st-btn st-btn--secondary" @click="stop">
            <Icon name="stop" cls="st-icon st-icon--sm" />{{ t("chat.stop") }}</button>
          <button type="submit" class="st-btn st-btn--primary st-btn--send" :aria-label="t('chat.aria.send')"
                  :disabled="!!busy"><Icon name="send" /></button>
        </div>
      </form>
    </div>
  </section>
</template>
