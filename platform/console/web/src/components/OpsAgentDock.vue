<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { showToast, store, toggleAgentCenter } from "../stores/console";
import { renderMarkdown } from "../utils/markdown";
import GlassSwitch from "./ui/GlassSwitch.vue";

const sessions = ref([]);
const currentId = ref("");
const items = ref([]);
const pendingConfirms = ref([]);
const inputText = ref("");
const thinkingOn = ref(true);
const streaming = ref(false);
const wide = ref(false);
const showSessions = ref(false);
const bodyEl = ref(null);
let syncTimer = null;

const toolLabels = {
  get_cluster_overview: "集群总览",
  get_gpu_detail: "显卡与进程详情",
  get_infer_analytics: "推理统计分析",
  search_infer_requests: "检索推理记录",
  get_routing_health: "路由与节点探测",
  read_log: "读取实时日志",
  get_storage_status: "磁盘存储状态",
  read_project_file: "读取项目文件",
  run_readonly_cmd: "只读系统诊断",
  run_diagnostic_probe: "在线巡检",
  manage_service: "服务启停控制",
  manage_gpu: "GPU 调度",
};

const quickPrompts = [
  "全面体检当前集群状态、告警和 GPU 利用率",
  "查看 3 张 4090D 的显存占用和具体进程归属",
  "分析近 24h 推理延迟分位（P50/P95/P99）和异常请求",
  "排查当前离线节点并检查相关错误日志",
];

const currentTitle = computed(() => {
  const hit = sessions.value.find((s) => s.id === currentId.value);
  return hit?.title || "Pi 运维 Agent";
});

async function scrollBottom(force = false) {
  await nextTick();
  const el = bodyEl.value;
  if (!el) return;
  const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 140;
  if (force || nearBottom) el.scrollTop = el.scrollHeight;
}

function stopSyncPoll() {
  clearInterval(syncTimer);
  syncTimer = null;
}

function startSyncPoll(sid) {
  stopSyncPoll();
  syncTimer = setInterval(async () => {
    if (!store.agentOpen || currentId.value !== sid) return stopSyncPoll();
    const r = await infraApi.agentGetSession(sid);
    if (r.ok && r.data) {
      items.value = (r.data.items || []).map((it) => ({ ...it, _showThink: false }));
      pendingConfirms.value = r.data.pendingConfirms || [];
      streaming.value = !!r.data.isRunning;
      scrollBottom();
      if (!r.data.isRunning) stopSyncPoll();
    }
  }, 1200);
}

async function loadSessions() {
  const r = await infraApi.agentSessions();
  if (r.ok && Array.isArray(r.data)) {
    sessions.value = r.data;
    if (!currentId.value && r.data.length) {
      await openSession(r.data[0].id);
    }
  }
}

async function openSession(sid) {
  currentId.value = sid;
  showSessions.value = false;
  stopSyncPoll();
  const r = await infraApi.agentGetSession(sid);
  if (r.ok && r.data) {
    items.value = (r.data.items || []).map((it) => ({ ...it, _showThink: false }));
    pendingConfirms.value = r.data.pendingConfirms || [];
    thinkingOn.value = r.data.thinking ?? true;
    streaming.value = !!r.data.isRunning;
    scrollBottom(true);
    if (r.data.isRunning) startSyncPoll(sid);
  }
}

async function copyReply(text) {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    showToast("已复制回答");
  } catch {
    showToast("复制失败");
  }
}

function retryLast(idx) {
  for (let i = idx - 1; i >= 0; i--) {
    if (items.value[i]?.role === "user" && items.value[i].text) {
      sendPrompt(items.value[i].text);
      return;
    }
  }
}

async function createSession() {
  const r = await infraApi.agentCreateSession({ thinking: thinkingOn.value });
  if (r.ok && r.data) {
    currentId.value = r.data.id;
    items.value = [];
    pendingConfirms.value = [];
    showSessions.value = false;
    await loadSessions();
  }
}

async function removeSession(sid) {
  await infraApi.agentDeleteSession(sid);
  if (currentId.value === sid) {
    currentId.value = "";
    items.value = [];
    pendingConfirms.value = [];
  }
  await loadSessions();
}

async function sendPrompt(customText = null) {
  const text = String(customText ?? inputText.value).trim();
  if (!text) return;
  inputText.value = "";

  // If already streaming, steer mid-run!
  if (streaming.value && currentId.value) {
    const r = await infraApi.agentSteer(currentId.value, text);
    if (r.ok) {
      items.value.push({ role: "user", text: `[追加指令] ${text}`, ts: Date.now() });
      scrollBottom();
    }
    return;
  }

  if (!currentId.value) {
    const cr = await infraApi.agentCreateSession({ thinking: thinkingOn.value });
    if (!cr.ok || !cr.data) return showToast("创建 Agent 会话失败");
    currentId.value = cr.data.id;
  }

  items.value.push({ role: "user", text, ts: Date.now() });
  const assistantMsg = {
    role: "assistant",
    thinking: "",
    text: "",
    tools: [],
    error: "",
    _showThink: false,
    _streaming: true,
  };
  items.value.push(assistantMsg);
  const msgIdx = items.value.length - 1;
  streaming.value = true;
  scrollBottom();

  try {
    const res = await fetch(`/api/infra/agent/sessions/${encodeURIComponent(currentId.value)}/chat`, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, thinking: thinkingOn.value }),
    });
    if (!res.ok || !res.body) {
      items.value[msgIdx].error = `HTTP ${res.status}`;
      streaming.value = false;
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    let curEvent = "";

    const handleEvt = (evt, data) => {
      const target = items.value[msgIdx];
      if (!target) return;
      if (evt === "thinking_delta") {
        target.thinking += data.delta || "";
        scrollBottom();
      } else if (evt === "text_delta") {
        target.text += data.delta || "";
        scrollBottom();
      } else if (evt === "tool_start") {
        target.tools.push({
          id: data.tool_call_id,
          name: data.tool_name,
          args: data.args || {},
          done: false,
          isError: false,
          result: "",
          _open: false,
        });
        scrollBottom();
      } else if (evt === "tool_end") {
        const tc = target.tools.find((t) => t.id === data.tool_call_id);
        if (tc) {
          tc.done = true;
          tc.isError = !!data.is_error;
          tc.result = data.preview || "";
        }
        scrollBottom();
      } else if (evt === "confirm_request") {
        pendingConfirms.value.push(data);
        scrollBottom();
      } else if (evt === "confirm_resolved") {
        pendingConfirms.value = pendingConfirms.value.filter((c) => c.confirm_id !== data.confirm_id);
      } else if (evt === "error") {
        target.error = data.message || "执行出错";
      } else if (evt === "done") {
        target._streaming = false;
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const rawLine of lines) {
        const line = rawLine.trimEnd();
        if (line.startsWith("event:")) {
          curEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const payload = line.slice(5).trim();
          if (payload) {
            try {
              handleEvt(curEvent, JSON.parse(payload));
            } catch {}
          }
        }
      }
    }
  } catch (err) {
    items.value[msgIdx].error = String(err?.message || err);
  } finally {
    if (items.value[msgIdx]) items.value[msgIdx]._streaming = false;
    streaming.value = false;
    loadSessions();
    scrollBottom();
  }
}

async function stopRun() {
  if (!currentId.value) return;
  await infraApi.agentAbort(currentId.value);
  streaming.value = false;
  showToast("已中止当前推演");
}

async function respondConfirm(confirmId, approved) {
  if (!currentId.value) return;
  pendingConfirms.value = pendingConfirms.value.filter((c) => c.confirm_id !== confirmId);
  const r = await infraApi.agentConfirm(currentId.value, confirmId, approved);
  if (!r.ok) showToast(r.error || "确认失败");
}

function onInputKey(e) {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    sendPrompt();
  }
}

function onKeyGlobal(e) {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "j") {
    e.preventDefault();
    toggleAgentCenter();
    return;
  }
  if (e.key === "Escape" && store.agentOpen) toggleAgentCenter(false);
}

watch(
  () => store.agentOpen,
  (open) => {
    if (open) {
      loadSessions();
      scrollBottom(true);
    } else {
      stopSyncPoll();
    }
  }
);

onMounted(() => window.addEventListener("keydown", onKeyGlobal));
onUnmounted(() => {
  stopSyncPoll();
  window.removeEventListener("keydown", onKeyGlobal);
});
</script>

<template>
  <div id="agent-dock-root" class="agent-dock">
    <!-- Expanded Frosted Glass Pi Ops Agent Panel -->
    <Transition name="genie-spring">
      <section v-if="store.agentOpen" class="agent-panel" :class="{ wide }" aria-label="运维 Agent">
        <header class="ap-head">
          <div style="display:flex;align-items:center;gap:8px;min-width:0">
            <span class="ap-avatar">✦</span>
            <div style="min-width:0">
              <div class="ap-title">{{ currentTitle }}</div>
              <div class="ap-sub mono">Pi Agent · Qwen4-35B-A3B</div>
            </div>
          </div>
          <div class="btn-row">
            <button class="btn sm" @click="showSessions = !showSessions">
              会话 ({{ sessions.length }})
            </button>
            <button class="btn sm" title="新建会话" @click="createSession">新会话</button>
            <button class="btn sm desktop-only" @click="wide = !wide">{{ wide ? "标准" : "加宽" }}</button>
            <button class="btn sm" @click="toggleAgentCenter(false)">收起</button>
          </div>
        </header>

        <!-- Sessions Drawer Overlay -->
        <div v-if="showSessions" class="ap-sessions">
          <div v-if="!sessions.length" class="muted" style="font-size:12px;padding:12px;text-align:center">暂无历史会话</div>
          <div
            v-for="s in sessions"
            :key="s.id"
            class="ap-sess-row"
            :class="{ active: s.id === currentId }"
            @click="openSession(s.id)"
          >
            <div style="min-width:0;flex:1">
              <div class="ap-sess-title">{{ s.title }}</div>
              <div class="mono muted" style="font-size:10.5px">
                {{ (s.updatedAt || "").slice(5, 16).replace("T", " ") }} · {{ s.messageCount }} 条
              </div>
            </div>
            <button class="btn sm danger" @click.stop="removeSession(s.id)">删</button>
          </div>
        </div>

        <!-- Chat Transcript -->
        <div ref="bodyEl" class="ap-body">
          <div v-if="!items.length" class="ap-welcome">
            <div class="ap-wel-orb">✦</div>
            <h3>SysuMirror 运维 Agent</h3>
            <p class="muted">
              基于 Pi Agent 框架封装，直连自部署 Qwen4，可实时查显卡/日志/57 万推理记录，并在你批准后执行运维操作。
            </p>
            <div class="ap-quick">
              <button
                v-for="q in quickPrompts"
                :key="q"
                type="button"
                class="ap-qbtn"
                @click="sendPrompt(q)"
              >
                {{ q }}
              </button>
            </div>
          </div>

          <div v-for="(m, idx) in items" :key="idx" class="ap-msg" :class="m.role">
            <div v-if="m.role === 'user'" class="ap-bubble-user">{{ m.text }}</div>

            <div v-else class="ap-bubble-ai">
              <!-- Thinking collapsible -->
              <div v-if="m.thinking" class="ap-think">
                <button type="button" class="ap-fold-btn" @click="m._showThink = !m._showThink">
                  <span>{{ m._streaming && !m.text ? "思考中…" : "思考过程" }}</span>
                  <span class="mono muted">{{ m._showThink ? "收起" : `${m.thinking.length} 字` }}</span>
                </button>
                <pre v-if="m._showThink" class="ap-think-body">{{ m.thinking }}</pre>
              </div>

              <!-- Tool Call Cards -->
              <div v-if="m.tools?.length" class="ap-tools">
                <div v-for="t in m.tools" :key="t.id" class="ap-tool-card">
                  <button type="button" class="ap-tool-head" @click="t._open = !t._open">
                    <span class="dot" :class="!t.done ? 'warn' : t.isError ? 'err' : 'ok'"></span>
                    <strong>{{ toolLabels[t.name] || t.name }}</strong>
                    <span class="mono muted" style="font-size:11px;margin-left:auto">
                      {{ !t.done ? "调用中…" : t.isError ? "失败" : "完成" }}
                    </span>
                  </button>
                  <div v-if="t._open" class="ap-tool-detail">
                    <div v-if="Object.keys(t.args || {}).length" class="mono muted" style="font-size:11px;margin-bottom:4px">
                      参数: {{ JSON.stringify(t.args) }}
                    </div>
                    <pre v-if="t.result" class="ap-tool-out">{{ t.result }}</pre>
                  </div>
                </div>
              </div>

              <!-- Markdown Answer -->
              <div v-if="m.text" class="ap-md" v-html="renderMarkdown(m.text)"></div>
              <div v-else-if="m._streaming && !m.thinking && !m.tools?.length" class="muted" style="font-size:12.5px">
                正在响应…
              </div>
              <div v-if="m.error" class="err-banner mono" style="margin-top:6px">
                {{ m.error }}
                <button class="btn sm" style="margin-left:8px" @click="retryLast(idx)">重试</button>
              </div>
              <div v-if="!m._streaming && m.text" style="display:flex;justify-content:flex-end;margin-top:6px">
                <button type="button" class="ap-copy-btn" @click="copyReply(m.text)">复制</button>
              </div>
            </div>
          </div>

          <!-- Human-in-the-Loop Confirmation Cards -->
          <div v-for="c in pendingConfirms" :key="c.confirm_id" class="ap-confirm">
            <div class="ap-cfm-title">需要管理员确认变更</div>
            <div class="ap-cfm-desc">{{ c.summary }}</div>
            <pre class="ap-cfm-args">{{ JSON.stringify(c.args, null, 2) }}</pre>
            <div class="btn-row" style="justify-content:flex-end;margin-top:8px">
              <button class="btn sm" @click="respondConfirm(c.confirm_id, false)">拒绝</button>
              <button class="btn sm primary" @click="respondConfirm(c.confirm_id, true)">批准执行</button>
            </div>
          </div>
        </div>

        <!-- Composer Footer -->
        <footer class="ap-foot">
          <textarea
            v-model="inputText"
            rows="2"
            class="ap-textarea"
            :placeholder="streaming ? '运行中可输入追加纠偏指令，或点击停止…' : '输入运维问题或排查指令… (Enter 发送，Shift+Enter 换行)'"
            @keydown="onInputKey"
          ></textarea>
          <div class="ap-foot-bar">
            <GlassSwitch v-model="thinkingOn" label="思考" />
            <div class="btn-row">
              <button v-if="streaming" class="btn sm danger" @click="stopRun">停止</button>
              <button class="btn sm primary" :disabled="!inputText.trim()" @click="sendPrompt()">
                {{ streaming ? "追加" : "发送" }}
              </button>
            </div>
          </div>
        </footer>
      </section>
    </Transition>

    <!-- Floating Frosted Glass Agent Bubble Orb -->
    <button
      type="button"
      class="agent-orb"
      :class="{ open: store.agentOpen, busy: streaming || pendingConfirms.length > 0 }"
      title="Pi 运维 Agent"
      @click="toggleAgentCenter()"
    >
      <svg v-if="streaming" class="orb-spin" viewBox="0 0 44 44" width="44" height="44" fill="none">
        <circle cx="22" cy="22" r="19" stroke="rgba(255,255,255,0.28)" stroke-width="2.5" />
        <path d="M22 3 A19 19 0 0 1 41 22" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round" />
      </svg>
      <span class="agent-orb-ico">{{ store.agentOpen ? "×" : "✦" }}</span>
      <span v-if="pendingConfirms.length" class="orb-badge" style="background:var(--warn)">!</span>
    </button>
  </div>
</template>
