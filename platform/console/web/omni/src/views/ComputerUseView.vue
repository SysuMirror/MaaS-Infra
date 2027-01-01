<script setup>
import { nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import GlassSelect from "../../../src/components/ui/GlassSelect.vue";
import { AuthError, OMNI_MODEL, chatOnce } from "../api";
import { VirtualDesktop } from "../desktop";
import { sleep } from "../media";
import { openLightbox, showToast } from "../ui";

const canvas = ref(null);
const task = ref("打开备忘录，写下：你好，MiniCPM-o！");
const maxSteps = ref(6);
const running = ref(false);
const statusText = ref("待命");
const statusCls = ref("");
const steps = ref([]);
const stepsEl = ref(null);
let desktop = null;
let abortCtrl = null;
let stopped = false;

const stepOptions = [4, 6, 8, 10, 12].map((n) => ({ value: n, label: `最多 ${n} 步` }));
const presets = [
  { label: "在备忘录写一句话", task: "打开备忘录，写下：你好，MiniCPM-o！" },
  { label: "用计算器算 23×19", task: "打开计算器，计算 23 × 19，并告诉我结果。" },
  { label: "连续操作两个应用", task: "打开备忘录，输入：今天也要好好思考。然后打开计算器计算 12 + 30。" },
];

const AGENT_TOOLS = [
  {
    type: "function",
    function: {
      name: "computer_action",
      description:
        "Perform one mouse/keyboard action on the virtual desktop. Coordinates are in the 960x600 screenshot, origin top-left.",
      parameters: {
        type: "object",
        properties: {
          action: {
            type: "string",
            enum: ["click", "double_click", "type", "key", "scroll", "wait"],
            description: "Action type. Use double_click on desktop icons to open apps.",
          },
          x: { type: "integer", description: "X coordinate in screenshot pixels (0-959)" },
          y: { type: "integer", description: "Y coordinate in screenshot pixels (0-599)" },
          text: { type: "string", description: "Text to type (for action=type)" },
          key: { type: "string", description: "Key name for action=key, e.g. Enter, Backspace, Escape" },
          dx: { type: "integer", description: "Horizontal scroll (action=scroll)" },
          dy: { type: "integer", description: "Vertical scroll (action=scroll)" },
          ms: { type: "integer", description: "Milliseconds to wait (action=wait)" },
        },
        required: ["action"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "task_complete",
      description: "Call this when the user task is fully done, with a short summary of what was achieved.",
      parameters: {
        type: "object",
        properties: {
          summary: { type: "string", description: "Short summary of the completed task, in the user language." },
        },
        required: ["summary"],
      },
    },
  },
];

function agentMessages(t, screenshot, history, uiState) {
  const sys = [
    "你是 MiniCPM-o 5.5 的 computer-use 代理，正在操作一个虚拟桌面（截图尺寸 960×600，左上角为坐标原点）。",
    "桌面左侧有两枚图标（备忘录、计算器），底部任务栏也有对应按钮。双击图标可打开应用。",
    "备忘录打开后，键盘输入的文字会写进备忘录；计算器打开后，点击其按钮可计算。",
    "规则：",
    "1. 每次只调用一个工具，并且只做一个动作；",
    "2. 坐标必须来自最新截图；点击图标用 double_click；",
    "3. 完成后必须调用 task_complete 并给出简短总结；",
    "4. 若工具返回错误，请根据错误调整下一步；",
    "5. 不要解释，直接调用工具。",
  ].join("\n");
  const hist = history.length ? history.map((h, i) => `${i + 1}. ${h.action} → ${h.result}`).join("\n") : "（尚无动作）";
  const userText = [
    `任务：${t}`,
    `当前界面状态摘要：${uiState || "（无）"}`,
    `已执行动作：\n${hist}`,
    "请根据截图选择下一步动作。",
  ].join("\n\n");
  const content = [{ type: "text", text: userText }];
  if (screenshot) content.push({ type: "image_url", image_url: { url: screenshot } });
  return [
    { role: "system", content: sys },
    { role: "user", content },
  ];
}

function describeCall(name, args) {
  if (name === "task_complete") return `task_complete(${JSON.stringify(args?.summary ?? "")})`;
  const a = args || {};
  switch (a.action) {
    case "click":
      return `click(${a.x}, ${a.y})`;
    case "double_click":
      return `double_click(${a.x}, ${a.y})`;
    case "type":
      return `type(${JSON.stringify(a.text ?? "")})`;
    case "key":
      return `key(${JSON.stringify(a.key ?? "")})`;
    case "scroll":
      return `scroll(${a.dx ?? 0}, ${a.dy ?? 0})`;
    case "wait":
      return `wait(${a.ms ?? 300})`;
    default:
      return `${name}(${JSON.stringify(a).slice(0, 120)})`;
  }
}

function setStep(idx, patch) {
  const next = steps.value.slice();
  next[idx] = { ...next[idx], ...patch };
  steps.value = next;
}

function scrollSteps() {
  nextTick(() => {
    if (stepsEl.value) stepsEl.value.scrollTop = stepsEl.value.scrollHeight;
  });
}

function setControls(run) {
  running.value = run;
  if (desktop) {
    desktop.agentBusy = run;
    desktop.draw();
  }
}

function setStatus(text, cls = "") {
  statusText.value = text;
  statusCls.value = cls;
}

function resetDesktop() {
  if (running.value) {
    showToast("请先停止自动操作", "info");
    return;
  }
  desktop?.reset();
  steps.value = [];
  setStatus("待命", "");
}

function applyPreset(p) {
  if (running.value) return;
  task.value = p.task;
}

async function runAgent() {
  if (running.value) return;
  const t = task.value.trim();
  if (!t) {
    showToast("请先输入任务，或点上方预设", "info");
    return;
  }
  const limit = Number(maxSteps.value) || 6;
  stopped = false;
  setControls(true);
  setStatus("运行中…", "");
  steps.value = [];
  const history = [];
  let step = 0;
  let finalSummary = "";
  let outcome = "done";

  try {
    while (!stopped && step < limit) {
      step += 1;
      const screenshot = desktop.screenshot();
      const uiState = desktop.uiState;
      steps.value = [
        ...steps.value,
        { n: step, badge: "请求模型…", text: "正在把当前截图交给模型，等待下一步动作…", result: "", thumb: "", error: false, done: false },
      ];
      const idx = steps.value.length - 1;
      scrollSteps();
      abortCtrl = new AbortController();
      let json;
      try {
        json = await chatOnce(
          {
            model: OMNI_MODEL,
            messages: agentMessages(t, screenshot, history, uiState),
            tools: AGENT_TOOLS,
            tool_choice: "auto",
            temperature: 0.2,
            max_tokens: 300,
          },
          { signal: abortCtrl.signal }
        );
      } finally {
        abortCtrl = null;
      }
      const msg = json?.choices?.[0]?.message || {};
      const text = typeof msg.content === "string" ? msg.content : Array.isArray(msg.content) ? msg.content.map((p) => p.text || "").join("") : "";
      const calls = (msg.tool_calls || []).map((c) => {
        let args = {};
        try {
          args = typeof c.function?.arguments === "string" ? JSON.parse(c.function.arguments) : c.function?.arguments || {};
        } catch {
          args = { __raw: c.function?.arguments };
        }
        return { id: c.id, name: c.function?.name, arguments: args };
      });
      if (stopped) {
        outcome = "stopped";
        break;
      }
      if (!calls.length) {
        const finalText = text || "模型没有给出工具调用。";
        setStep(idx, { badge: "text", text: finalText, thumb: screenshot, done: true });
        finalSummary = finalText;
        outcome = "done";
        break;
      }
      const call = calls[0];
      const args = call.arguments || {};
      const name = call.name || "";
      if (name === "task_complete") {
        finalSummary = args.summary || text || "任务完成";
        setStep(idx, { badge: "task_complete", text: finalSummary, thumb: screenshot, done: true });
        outcome = "done";
        break;
      }
      const desc = describeCall(name, args);
      setStep(idx, {
        badge: name === "computer_action" ? args.action || "computer_action" : name,
        text: text ? `${text}\n→ ${desc}` : `→ ${desc}`,
        thumb: screenshot,
      });
      const exec = await desktop.execute(args);
      history.push({ action: desc, result: exec.ok ? exec.message : `ERROR: ${exec.error}` });
      setStep(idx, {
        result: `结果：${exec.ok ? exec.message : "错误：" + exec.error}`,
        error: !exec.ok,
      });
      await sleep(180);
      setStep(idx, { thumbAfter: desktop.screenshot(), done: true });
      scrollSteps();
      if (step >= limit) outcome = "max";
    }
    if (stopped) outcome = "stopped";
    if (outcome === "done" && finalSummary) {
      setStatus("完成", "ok");
      steps.value = [...steps.value, { n: 0, summary: finalSummary, thumb: "", done: true }];
    } else if (outcome === "stopped") {
      setStatus("已停止", "warn");
    } else if (outcome === "max") {
      setStatus("达到最大步数", "warn");
      showToast(`已执行 ${limit} 步，达到上限。可提高最大步数后重试。`, "info");
    } else {
      setStatus("完成", "ok");
    }
    scrollSteps();
  } catch (e) {
    if (e?.name === "AbortError") {
      setStatus("已停止", "warn");
    } else {
      setStatus("出错", "err");
      steps.value = [
        ...steps.value,
        { n: 0, badge: "ERROR", text: e?.message || String(e), thumb: "", done: true, error: true },
      ];
      if (!(e instanceof AuthError)) showToast(`自动操作失败：${e.message || e}`, "err", 4800);
      scrollSteps();
    }
  } finally {
    abortCtrl = null;
    setControls(false);
  }
}

function stopAgent() {
  if (!running.value) return;
  stopped = true;
  abortCtrl?.abort();
  setStatus("已停止", "warn");
  showToast("已请求停止自动操作", "info");
}

onMounted(() => {
  if (canvas.value) desktop = new VirtualDesktop(canvas.value);
});
onBeforeUnmount(() => {
  stopped = true;
  abortCtrl?.abort();
});
</script>

<template>
  <section class="omni-view" data-view="computer" data-testid="omni-computer">
    <div class="grid omni-agent-layout">
      <div class="card">
        <div class="card-h">
          <div>
            <h2>Computer Use 沙盒</h2>
            <p class="omni-sub">模型只看得到这张 960×600 桌面截图，并通过 <code>computer_action</code> 工具点击、输入、按键；完成后调用 <code>task_complete</code>。</p>
          </div>
          <div class="btn-row">
            <a class="btn sm primary" href="#/duplexcu" title="边说边操作：全双工语音 + Computer Use">
              <Icon name="spark" :size="13" /> 试试全双工（边说边操作）
            </a>
            <span class="pill" :class="statusCls">{{ statusText }}</span>
          </div>
        </div>

        <div class="omni-chips">
          <button v-for="p in presets" :key="p.label" type="button" class="chip" :disabled="running" @click="applyPreset(p)">{{ p.label }}</button>
        </div>

        <div class="omni-canvas-frame">
          <canvas ref="canvas" width="960" height="600" aria-label="虚拟桌面" data-testid="omni-desktop-canvas"></canvas>
        </div>

        <div class="omni-agent-runbar">
          <input v-model="task" type="text" placeholder="输入任务，或点上方预设…" :disabled="running" @keydown.enter="!running && runAgent()" />
          <GlassSelect v-model="maxSteps" :options="stepOptions" size="sm" min-width="120px" />
          <button v-if="running" type="button" class="btn danger" @click="stopAgent"><Icon name="stop" :size="13" /> 停止</button>
          <button v-else type="button" class="btn primary" data-testid="omni-agent-run" @click="runAgent">
            <Icon name="play" :size="13" /> 开始自动操作
          </button>
          <button type="button" class="btn" :disabled="running" @click="resetDesktop">重置桌面</button>
        </div>
        <p class="omni-hint muted">空闲时也可以直接在画布上手动点击体验；自动操作期间画布由模型接管。全部步骤在浏览器内执行，只调用同源 <code>/v1/chat/completions</code>。</p>
      </div>

      <div class="card omni-steps-card">
        <div class="card-h">
          <h2>执行轨迹</h2>
          <span class="muted mono" style="font-size:11.5px">{{ steps.length }} 项</span>
        </div>
        <div ref="stepsEl" class="omni-steps-list">
          <div v-if="!steps.length" class="muted omni-empty-text">
            开始后，这里会逐步显示模型的思考、工具调用和每一步之后的新截图。
          </div>
          <template v-for="(s, i) in steps" :key="i">
            <div v-if="s.summary" class="omni-step-summary">
              <strong><Icon name="check" :size="14" /> 总结</strong>
              <p>{{ s.summary }}</p>
            </div>
            <div v-else class="omni-step-card" :class="{ error: s.error }">
              <div class="step-head">
                <span class="step-no mono">{{ s.badge === "ERROR" ? "ERROR" : `STEP ${s.n}` }}</span>
                <span class="pill mono" :class="s.error ? 'err' : s.done ? 'ok' : 'info'">{{ s.badge }}</span>
              </div>
              <div class="step-text">{{ s.text }}</div>
              <div v-if="s.result" class="step-result">{{ s.result }}</div>
              <div v-if="s.thumb || s.thumbAfter" class="step-thumbs">
                <button v-if="s.thumb" type="button" class="step-thumb" title="操作前截图" @click="openLightbox(s.thumb)">
                  <img :src="s.thumb" alt="操作前桌面截图" />
                  <span>输入截图</span>
                </button>
                <button v-if="s.thumbAfter" type="button" class="step-thumb" title="操作后截图" @click="openLightbox(s.thumbAfter)">
                  <img :src="s.thumbAfter" alt="操作后桌面截图" />
                  <span>执行后</span>
                </button>
              </div>
            </div>
          </template>
        </div>
      </div>
    </div>
  </section>
</template>
