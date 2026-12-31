<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { infraApi } from "../api/client";
import { showToast, store, toggleAgentCenter } from "../stores/console";
import { renderMarkdown } from "../utils/markdown";
import { formatArgChips, formatConfirmMeta, summarizeToolOutput } from "../utils/formatters";
import { browserAgent, executeUiAction, setTakeoverState } from "../composables/useBrowserAgent";
import GlassSwitch from "./ui/GlassSwitch.vue";
import Icon from "./ui/Icon.vue";

const sessions = ref([]);
const currentId = ref("");
const items = ref([]);
const pendingConfirms = ref([]);
const inputText = ref("");
const thinkingOn = ref(true);
const thinkingLevel = ref("low"); // off | low | medium | high
const queuedItems = ref([]);
const showContextPop = ref(false);
const compacting = ref(false);

const THINK_CYCLE = [
  { id: "off", label: "思考: 关" },
  { id: "low", label: "思考: 低" },
  { id: "medium", label: "思考: 中" },
  { id: "high", label: "思考: 高" },
];
const thinkLabel = computed(() => THINK_CYCLE.find((x) => x.id === thinkingLevel.value)?.label || "思考: 低");
function cycleThinkingLevel() {
  const idx = THINK_CYCLE.findIndex((x) => x.id === thinkingLevel.value);
  const next = THINK_CYCLE[(idx + 1) % THINK_CYCLE.length];
  thinkingLevel.value = next.id;
  thinkingOn.value = next.id !== "off";
}
const streaming = ref(false);
const wide = ref(false);
const showSessions = ref(false);
const userScrolledUp = ref(false);
const bodyEl = ref(null);
const inputRef = ref(null);
const nowTick = ref(Date.now());
const sessionMetrics = ref({
  tps: null,
  live: false,
  contextTokens: 0,
  contextWindow: 131072,
  contextPct: 0,
  remainingTokens: 131072,
  inputTokens: 0,
  cacheReadTokens: 0,
  cacheHitPct: null,
  outputTokens: 0,
  tokenSource: "idle",
  estimated: false,
  messageCount: 0,
  activeMessageCount: 0,
  windowLimit: 32,
  windowTrimmed: false,
  breakdown: { system: 0, user: 0, tools: 0, assistant: 0 },
});

const contextBuckets = computed(() => {
  const m = sessionMetrics.value;
  const bd = m.breakdown || { system: 0, user: 0, tools: 0, assistant: 0 };
  const win = Math.max(1, m.contextWindow || 131072);
  const pct = (v) => Number(((v * 100) / win).toFixed(2));
  return [
    { key: "system", label: store.isAdmin ? "系统提示与 22 工具定义" : "系统提示与 15 只读工具", tokens: bd.system || 0, pct: pct(bd.system || 0), color: "#64748b" },
    { key: "user", label: "用户输入与附件", tokens: bd.user || 0, pct: pct(bd.user || 0), color: "#1ea896" },
    { key: "tools", label: "工具调用与返回数据", tokens: bd.tools || 0, pct: pct(bd.tools || 0), color: "#d98a2b" },
    { key: "assistant", label: "思考过程与助手回复", tokens: bd.assistant || 0, pct: pct(bd.assistant || 0), color: "#7c6ae6" },
  ];
});

function fmtTokCompact(n) {
  const v = Number(n || 0);
  if (v >= 1000) return `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)}K`;
  return String(Math.round(v));
}

/** Context occupancy is "当前上下文占用（含系统提示与工具定义）", not cumulative usage. */
const ctxEstimate = computed(() => {
  const src = sessionMetrics.value.tokenSource;
  return src ? src !== "usage" : !!sessionMetrics.value.estimated;
});
const ctxSourceLabel = computed(() => {
  const src = sessionMetrics.value.tokenSource;
  if (src === "usage") return "服务端 usage 实测";
  if (src === "usage_plus_estimate") return "最近一次 usage + 新增消息估算";
  if (src === "estimate") return "按字符估算（尚未收到服务端 usage）";
  return "无对话";
});
const ctxUnderbarTitle = computed(() => {
  const m = sessionMetrics.value;
  if (!(m.contextTokens > 0)) return "上下文窗口 131K（当前无对话；点击查看说明）";
  const usage =
    m.inputTokens || m.cacheReadTokens || m.outputTokens
      ? `输入 ${m.inputTokens || 0} + 缓存命中 ${m.cacheReadTokens || 0} + 输出 ${m.outputTokens || 0}`
      : "尚未收到服务端 usage";
  return `当前上下文占用（含系统提示与工具定义，非累计消耗）\n约占 ${m.contextPct || 0}% · ${ctxSourceLabel.value}\n${usage} / 窗口上限 ${fmtTokCompact(m.contextWindow)}`;
});
const pendingAttachments = ref([]);
const pendingMentions = ref([]);
const mentionOpen = ref(false);
const mentionQuery = ref("");
const mentionIdx = ref(0);
let mentionStartPos = -1;

const MENTION_ITEMS = [
  { id: "gpu-0", label: "@GPU-0", group: "显卡", desc: "本地 RTX 4090D #0", icon: "cpu", hint: "@GPU-0 (查 get_gpu_detail 显卡 0)" },
  { id: "gpu-1", label: "@GPU-1", group: "显卡", desc: "本地 RTX 4090D #1", icon: "cpu", hint: "@GPU-1 (查 get_gpu_detail 显卡 1)" },
  { id: "gpu-2", label: "@GPU-2", group: "显卡", desc: "本地 RTX 4090D #2", icon: "cpu", hint: "@GPU-2 (查 get_gpu_detail 显卡 2)" },
  { id: "spark", label: "@Spark-GB10", group: "显卡", desc: "远端 120G 统一内存节点", icon: "server", hint: "@Spark-GB10 (查 get_gpu_detail Spark)" },
  { id: "svc-strata", label: "@strata-a", group: "服务", desc: "LLM 主推理引擎 :8093", icon: "spark", hint: "@strata-a (LLM 主引擎服务)" },
  { id: "svc-proxy", label: "@rag-proxy", group: "服务", desc: "API 网关 :8080", icon: "shield", hint: "@rag-proxy (API 网关服务)" },
  { id: "svc-face", label: "@face-service", group: "服务", desc: "人脸识别服务 :8095", icon: "scan", hint: "@face-service (人脸服务)" },
  { id: "svc-watchdog", label: "@health-watchdog", group: "服务", desc: "健康巡检守护进程", icon: "activity", hint: "@health-watchdog (巡检守护进程)" },
  { id: "svc-tts", label: "@tts-tunnel", group: "服务", desc: "TTS SSH 隧道", icon: "network", hint: "@tts-tunnel (语音隧道服务)" },
  { id: "log-llm", label: "@log:strata-llm", group: "日志", desc: "主引擎实时推理日志", icon: "terminal", hint: "@log:strata-llm (read_log source=strata-llm)" },
  { id: "log-proxy", label: "@log:rag-proxy-err", group: "日志", desc: "网关异常日志", icon: "terminal", hint: "@log:rag-proxy-err (read_log source=rag-proxy-err)" },
  { id: "log-face", label: "@log:face-service", group: "日志", desc: "人脸服务日志", icon: "terminal", hint: "@log:face-service (read_log source=face-service)" },
  { id: "log-agent", label: "@log:infra-agent-err", group: "日志", desc: "运维Agent 异常日志", icon: "terminal", hint: "@log:infra-agent-err (read_log source=infra-agent-err)" },
  { id: "tool-infer", label: "@推理延迟24h", group: "数据", desc: "近 24h P50/P95/P99 与缓存命中", icon: "chart", hint: "@推理延迟24h (get_infer_analytics 24h)" },
  { id: "tool-errs", label: "@异常请求", group: "数据", desc: "检索近期失败/超时请求", icon: "search", hint: "@异常请求 (search_infer_requests errors_only=true)" },
  { id: "tool-disk", label: "@磁盘存储", group: "数据", desc: "主机盘、/tmp 与视觉缓存占用", icon: "drive", hint: "@磁盘存储 (get_storage_status)" },
  { id: "tool-route", label: "@路由节点", group: "数据", desc: "6 个下游节点在线率与延迟", icon: "network", hint: "@路由节点 (get_routing_health)" },
  { id: "tool-contract", label: "@契约门禁", group: "巡检", desc: "运行 20/20 接口契约检查", icon: "shield", hint: "@契约门禁 (run_diagnostic_probe contract)" },
];

const SLASH_COMMANDS = [
  { cmd: "/tour", label: "/tour", desc: "开启浏览器接管，模拟光标带看巡检 /infra 关键面板", icon: "spark", prompt: "请开启页内浏览器操控模式，用模拟光标带我依次巡检 /infra 的总览、显卡和推理面板，并高亮讲解最关键的实时指标。" },
  { cmd: "/health", label: "/health", desc: "全面体检集群状态、告警与 GPU 利用率", icon: "activity", prompt: "全面体检当前集群状态、告警和 GPU 利用率" },
  { cmd: "/gpu", label: "/gpu", desc: "查看 3 张 4090D 与 Spark 显存及进程归属", icon: "cpu", prompt: "查看 3 张 4090D 和 Spark GB10 的显存占用、温度和具体进程归属" },
  { cmd: "/infer", label: "/infer", desc: "分析近 24h 延迟分位（P50/P95/P99）与缓存命中", icon: "chart", prompt: "分析近 24h 推理延迟分位（P50/P95/P99）、解码吞吐和 KV 缓存命中率" },
  { cmd: "/errors", label: "/errors", desc: "排查近期异常请求与核心错误日志", icon: "terminal", prompt: "排查近期异常推理请求，并扫描 strata-llm 和 rag-proxy-err 关键报错" },
  { cmd: "/probe", label: "/probe", desc: "触发 20/20 接口契约门禁巡检", icon: "shield", prompt: "运行一次 contract（20/20 接口契约门禁）在线巡检并汇报结果" },
  { cmd: "/disk", label: "/disk", desc: "检查主盘、/tmp 与视觉缓存占用情况", icon: "drive", prompt: "检查主机磁盘、/tmp 和视觉缓存占用情况，评估是否需要清理" },
  { cmd: "/search", label: "/search", desc: "联网检索公网技术文档、论文或报错资料", icon: "globe", prompt: "请帮我联网搜索：" },
  { cmd: "/context", label: "/context", desc: "查看当前上下文 Token 占用构成与缓存命中", icon: "chart", action: "context" },
  { cmd: "/compact", label: "/compact", desc: "压缩历史对话释放上下文空间", icon: "shrink", action: "compact" },
  { cmd: "/export", label: "/export", desc: "导出当前排障记录为 Markdown 文件", icon: "file", action: "export" },
  { cmd: "/new", label: "/new", desc: "新建空白运维会话", icon: "plus", action: "new" },
];

const slashOpen = ref(false);
const slashQuery = ref("");
const slashIdx = ref(0);

const ADMIN_ONLY_SLASHES = new Set(["/errors", "/probe"]);
const filteredSlashes = computed(() => {
  const pool = store.isAdmin ? SLASH_COMMANDS : SLASH_COMMANDS.filter((c) => !ADMIN_ONLY_SLASHES.has(c.cmd));
  const kw = slashQuery.value.trim().toLowerCase();
  if (!kw) return pool;
  return pool.filter((c) => c.cmd.includes(kw) || c.desc.toLowerCase().includes(kw));
});

function closeSlash() {
  slashOpen.value = false;
  slashQuery.value = "";
}

function selectSlash(item) {
  if (!item) return;
  inputText.value = "";
  closeSlash();
  nextTick(autoResizeInput);
  if (item.action === "new") {
    startNewDraft();
    return;
  }
  if (item.action === "context") {
    showContextPop.value = true;
    return;
  }
  if (item.action === "compact") {
    runCompact();
    return;
  }
  if (item.action === "export") {
    exportSessionMarkdown();
    return;
  }
  if (item.prompt) sendPrompt(item.prompt);
}

const ctxRingDash = computed(() => {
  const pct = Math.min(100, Math.max(0, Number(sessionMetrics.value.contextPct || 0)));
  const circ = 2 * Math.PI * 5.2;
  return `${((pct / 100) * circ).toFixed(2)} ${circ.toFixed(2)}`;
});

const ADMIN_ONLY_MENTION_GROUPS = new Set(["日志", "巡检"]);
const filteredMentions = computed(() => {
  const pool = store.isAdmin
    ? MENTION_ITEMS
    : MENTION_ITEMS.filter((m) => !ADMIN_ONLY_MENTION_GROUPS.has(m.group) && m.id !== "tool-errs");
  const kw = mentionQuery.value.trim().toLowerCase();
  if (!kw) return pool;
  return pool.filter(
    (m) =>
      m.label.toLowerCase().includes(kw) ||
      m.desc.toLowerCase().includes(kw) ||
      m.group.toLowerCase().includes(kw)
  );
});

function closeMention() {
  mentionOpen.value = false;
  mentionQuery.value = "";
  mentionStartPos = -1;
}

function openMentionMenu() {
  mentionOpen.value = !mentionOpen.value;
  mentionQuery.value = "";
  mentionIdx.value = 0;
  mentionStartPos = -1;
  if (mentionOpen.value) nextTick(() => inputRef.value?.focus());
}

function selectMention(item) {
  if (!item) return;
  if (!pendingMentions.value.some((m) => m.id === item.id)) {
    pendingMentions.value.push(item);
  }
  // Remove the typed `@query` token from textarea if triggered by typing `@`
  if (mentionStartPos >= 0) {
    const el = inputRef.value;
    const caret = el ? el.selectionStart : inputText.value.length;
    const before = inputText.value.slice(0, mentionStartPos);
    const after = inputText.value.slice(caret);
    inputText.value = (before + after).replace(/^\s+/, before ? " " : "");
    nextTick(() => {
      autoResizeInput();
      if (el) {
        const pos = before.length;
        el.focus();
        el.setSelectionRange(pos, pos);
      }
    });
  } else {
    nextTick(() => inputRef.value?.focus());
  }
  closeMention();
}

function removeMention(id) {
  pendingMentions.value = pendingMentions.value.filter((m) => m.id !== id);
}

function onComposerInput() {
  autoResizeInput();
  const el = inputRef.value;
  const val = inputText.value;
  const caret = el ? el.selectionStart : val.length;
  const upToCaret = val.slice(0, caret);

  // Leading `/` triggers Codex-style slash command menu
  const sm = upToCaret.match(/^\/([a-zA-Z0-9_-]{0,16})$/);
  if (sm) {
    closeMention();
    slashOpen.value = true;
    slashQuery.value = sm[1] || "";
    slashIdx.value = 0;
    return;
  } else if (slashOpen.value) {
    closeSlash();
  }

  const m = upToCaret.match(/(?:^|\s)@([^\s@]{0,20})$/);
  if (m) {
    mentionOpen.value = true;
    mentionQuery.value = m[1] || "";
    mentionIdx.value = 0;
    mentionStartPos = upToCaret.lastIndexOf("@");
  } else if (mentionOpen.value && mentionStartPos >= 0) {
    closeMention();
  }
}
const fileInputRef = ref(null);
const dragOver = ref(false);
const lightboxSrc = ref("");
let dragDepth = 0;

const TEXT_EXT_RE = /\.(txt|log|json|ya?ml|md|py|sh|conf|cfg|ini|csv|toml|js|mjs|ts|vue|css|html|xml|sql|env\.example)$/i;

function fmtBytes(n) {
  const v = Number(n || 0);
  if (v >= 1024 * 1024) return `${(v / (1024 * 1024)).toFixed(1)} MB`;
  if (v >= 1024) return `${Math.round(v / 1024)} KB`;
  return `${v} B`;
}

function readImageCompressed(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.onload = () => {
      const dataUrl = String(reader.result || "");
      const img = new Image();
      img.onerror = () => reject(new Error("图片解码失败"));
      img.onload = () => {
        const MAX_DIM = 1280;
        let { width, height } = img;
        if (width > MAX_DIM || height > MAX_DIM) {
          const scale = MAX_DIM / Math.max(width, height);
          width = Math.round(width * scale);
          height = Math.round(height * scale);
        }
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, width, height);
        const outMime = file.type === "image/png" && file.size < 450 * 1024 ? "image/png" : "image/jpeg";
        const compressed = canvas.toDataURL(outMime, 0.86);
        const base64 = compressed.split(",")[1] || "";
        resolve({
          id: `att-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          type: "image",
          name: file.name || "screenshot.png",
          mimeType: outMime,
          data: base64,
          previewUrl: compressed,
          size: Math.round((base64.length * 3) / 4),
        });
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  });
}

async function addFiles(fileList) {
  const list = [...(fileList || [])];
  if (!list.length) return;
  for (const file of list) {
    if (pendingAttachments.value.length >= 4) {
      showToast("单条消息最多附加 4 个图片/文件");
      break;
    }
    if (file.type && /^image\/(png|jpeg|jpg|webp|gif)$/i.test(file.type)) {
      if (file.size > 15 * 1024 * 1024) {
        showToast(`${file.name} 超过 15MB 上限`);
        continue;
      }
      try {
        const item = await readImageCompressed(file);
        pendingAttachments.value.push(item);
      } catch (e) {
        showToast(String(e?.message || "图片处理失败"));
      }
    } else if (
      (file.type && file.type.startsWith("text/")) ||
      file.type === "application/json" ||
      TEXT_EXT_RE.test(file.name || "")
    ) {
      if (file.size > 512 * 1024) {
        showToast(`${file.name} 过大，将截取前 48KB 内容`);
      }
      try {
        const raw = await file.text();
        pendingAttachments.value.push({
          id: `att-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          type: "file",
          name: file.name || "attachment.txt",
          size: file.size,
          text: raw.slice(0, 48000),
        });
      } catch {
        showToast(`读取 ${file.name} 失败`);
      }
    } else {
      showToast(`暂不支持 ${file.name || "该格式"}，支持图片与常见日志/文本/代码文件`);
    }
  }
}

function removeAttachment(id) {
  pendingAttachments.value = pendingAttachments.value.filter((a) => a.id !== id);
}

function triggerFilePick() {
  fileInputRef.value?.click();
}

function onFilePicked(e) {
  addFiles(e.target?.files);
  if (e.target) e.target.value = "";
}

function onPaste(e) {
  const dt = e.clipboardData;
  if (!dt) return;
  const files = [];
  for (const item of dt.items || []) {
    if (item.kind === "file") {
      const f = item.getAsFile();
      if (f) files.push(f);
    }
  }
  if (files.length) {
    e.preventDefault();
    addFiles(files);
  }
}

function onPanelDragEnter(e) {
  if (!e.dataTransfer?.types?.includes("Files")) return;
  dragDepth += 1;
  dragOver.value = true;
}

function onPanelDragOver(e) {
  if (!e.dataTransfer?.types?.includes("Files")) return;
  e.preventDefault();
}

function onPanelDragLeave() {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dragOver.value = false;
}

function onPanelDrop(e) {
  e.preventDefault();
  dragDepth = 0;
  dragOver.value = false;
  if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files);
}

let streamAbort = null; // Aborts ONLY the local browser fetch reader on session switch/unmount
let scrollRaf = 0;
let tickTimer = null;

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
  cleanup_storage: "清理临时存储",
  web_search: "联网搜索",
  web_fetch: "读取网页正文",
  ui_inspect_page: "感知当前页面",
  ui_navigate: "切换控制台页面",
  ui_click: "点击页面控件",
  ui_type: "输入页面内容",
  ui_select: "选择下拉选项",
  ui_highlight: "高亮讲解元素",
  ui_scroll: "滚动页面视图",
};

const toolIcons = {
  get_cluster_overview: "activity",
  get_gpu_detail: "cpu",
  get_infer_analytics: "chart",
  search_infer_requests: "search",
  get_routing_health: "network",
  read_log: "terminal",
  get_storage_status: "drive",
  read_project_file: "file",
  run_readonly_cmd: "terminal",
  run_diagnostic_probe: "shield",
  manage_service: "power",
  manage_gpu: "cpu",
  cleanup_storage: "trash",
  web_search: "globe",
  web_fetch: "globe",
  ui_inspect_page: "scan",
  ui_navigate: "spark",
  ui_click: "spark",
  ui_type: "terminal",
  ui_select: "sliders",
  ui_highlight: "spark",
  ui_scroll: "activity",
};

function toolStateClass(blk) {
  if (!blk.done) return "st-run";
  if (blk.aborted) return "st-muted";
  if (blk.isError && String(blk.result || "").includes("管理员拒绝")) return "st-warn";
  return blk.isError ? "st-err" : "st-ok";
}

const routePrompts = {
  overview: [
    "全面体检当前集群状态、告警和 GPU 利用率",
    "查看 3 张 4090D 的显存占用和具体进程归属",
    "分析近 24h 推理延迟分位（P50/P95/P99）和异常请求",
    "排查当前离线节点并检查相关错误日志",
  ],
  gpu: [
    "详细分析当前 3 张 4090D 与 Spark 的显存构成和进程归属",
    "预检将 LLM 切换为双卡 [0, 1] 或释放 GPU 1 的影响（dry_run）",
    "查看当前显卡温度、功耗、时钟与是否有邻 Pod 抢占",
  ],
  infer: [
    "分析近 24h 推理延迟分位（P50/P95/P99）和 KV 缓存命中率",
    "查一下最近失败/超时的异常推理请求并定位原因",
    "触发一次文本 3 题在线探活检查服务质量",
  ],
  test: [
    "在测试页运行一次并发 Prompt（4 路短 prompt），解读 TTFT 与 decode 速度",
    "测试页同时启动 2 个 Claude 进程，查看进程级 TTFT 和速度",
    "帮我看最近一次并发 Tool 测试的 TTFT、速度与工具调用成功率",
  ],
  services: [
    "检查所有 Supervisord 托管进程和 6 个下游节点的健康状态",
    "运行一次 20/20 接口契约门禁巡检",
    "排查当前离线节点或隧道异常的原因",
  ],
  governance: [
    "检查磁盘、/tmp 与视觉缓存占用，评估是否需要清理",
    "查看当前网关并发、流控配置与告警状态",
    "检查最近的运维审计和系统负载",
  ],
  logs: [
    "扫描 strata-llm 和 rag-proxy-err 最近日志中的报错与异常",
    "查看 health-watchdog 和 tts-tunnel-err 最近日志",
    "检查 infra-agent 自身运行日志是否有异常",
  ],
};

const guestQuickPrompts = [
  "看看当前集群 GPU 显存、温度与在线状态",
  "分析近 24h 推理速度、TTFT 延迟与 KV 缓存命中率",
  "检查各模型路由与下游推理节点的在线延迟",
  "介绍一下 Mirror Strata 引擎的推理加速架构",
];
const quickPrompts = computed(() =>
  store.isAdmin ? (routePrompts[store.route] || routePrompts.overview) : guestQuickPrompts
);

const currentTitle = computed(() => {
  if (!currentId.value) return "Pi 运维 Agent";
  const hit = sessions.value.find((s) => s.id === currentId.value);
  return hit?.title || "新运维会话";
});

const anyRunning = computed(() => streaming.value || sessions.value.some((s) => s.isRunning));
const totalPendingConfirms = computed(
  () => pendingConfirms.value.length || sessions.value.reduce((acc, s) => acc + (s.pendingConfirmCount || 0), 0)
);

function fmtLocalTime(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    return `${mm}-${dd} ${hh}:${mi}`;
  } catch {
    return "";
  }
}

function fmtDur(ms) {
  if (ms == null || ms < 0) return "";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
}

function toolHint(t) {
  const a = t?.args || {};
  if (t.name === "read_log" && a.source) return a.q ? `${a.source} · ${a.q}` : a.source;
  if (t.name === "get_infer_analytics" && a.range) return a.range;
  if (t.name === "search_infer_requests") return a.request_id || (a.errors_only ? "仅异常" : a.q || a.model || "");
  if (t.name === "read_project_file" && a.rel_path) return a.rel_path;
  if (t.name === "run_readonly_cmd" && a.preset) return a.preset;
  if (t.name === "run_diagnostic_probe" && a.kind) return a.kind;
  if (t.name === "manage_service" && a.name) return `${a.action} ${a.name}`;
  if (t.name === "manage_gpu" && a.operation) return `${a.operation}${a.dry_run !== false ? " (预检)" : ""}`;
  if (t.name === "cleanup_storage" && a.target) return a.target;
  return "";
}

function thinkingTail(text) {
  const s = String(text || "").trim().replace(/\s+/g, " ");
  return s.length > 72 ? "…" + s.slice(-72) : s;
}

function extractAnswerText(m) {
  return (m.blocks || [])
    .filter((b) => b.type === "text" && b.text)
    .map((b) => b.text)
    .join("\n\n")
    .trim();
}

function scheduleScroll(force = false) {
  if (!force && userScrolledUp.value) return;
  if (scrollRaf) return;
  scrollRaf = requestAnimationFrame(() => {
    scrollRaf = 0;
    const el = bodyEl.value;
    if (!el) return;
    if (force || !userScrolledUp.value) {
      el.scrollTop = el.scrollHeight;
      if (force) userScrolledUp.value = false;
    }
  });
}

function onBodyScroll() {
  const el = bodyEl.value;
  if (!el) return;
  const dist = el.scrollHeight - el.scrollTop - el.clientHeight;
  userScrolledUp.value = dist > 72;
}

function onBodyClick(e) {
  // Delegated copy handler for Markdown fenced code blocks
  const btn = e.target?.closest?.("[data-copy-code]");
  if (btn) {
    const code = btn.closest(".md-codeblock")?.querySelector("pre code")?.textContent || "";
    if (code) {
      navigator.clipboard
        ?.writeText(code)
        .then(() => {
          const orig = btn.textContent;
          btn.textContent = "已复制";
          setTimeout(() => (btn.textContent = orig), 1400);
        })
        .catch(() => showToast("复制失败"));
    }
  }
}

function autoResizeInput() {
  const el = inputRef.value;
  if (!el) return;
  el.style.height = "auto";
  el.style.height = `${Math.min(130, Math.max(44, el.scrollHeight))}px`;
}

function focusInput() {
  nextTick(() => {
    inputRef.value?.focus();
    autoResizeInput();
  });
}

function detachLocalStream() {
  if (streamAbort) {
    try {
      streamAbort.abort();
    } catch {}
    streamAbort = null;
  }
}

function hydrateItems(rawItems) {
  return (rawItems || []).map((it) => {
    if (it.role !== "assistant") return { ...it };
    return {
      ...it,
      blocks: (it.blocks || []).map((b) => ({
        ...b,
        _open: false,
      })),
    };
  });
}

function findOrCreateActiveAssistant() {
  const last = items.value[items.value.length - 1];
  if (last && last.role === "assistant") return last;
  const fresh = {
    id: `a-${Date.now()}`,
    role: "assistant",
    blocks: [],
    aborted: false,
    error: "",
    streaming: true,
    ts: Date.now(),
  };
  items.value.push(fresh);
  return fresh;
}

function closeOpenBlocks(assistantMsg, markAbortedTools = false) {
  for (const b of assistantMsg.blocks) {
    if (b.streaming) {
      b.streaming = false;
      if (b.startedAt && !b.durationMs) b.durationMs = Date.now() - b.startedAt;
    }
    if (markAbortedTools && b.type === "tool" && !b.done) {
      b.done = true;
      b.aborted = true;
    }
  }
}

function toolStatusLabel(blk) {
  if (!blk.done) return `调用中 ${fmtDur(nowTick.value - (blk.startedAt || nowTick.value))}`;
  if (blk.aborted) return "已中止";
  if (blk.isError && String(blk.result || "").includes("管理员拒绝")) return "已拒绝";
  const base = blk.isError ? "失败" : "完成";
  return blk.durationMs ? `${base} · ${fmtDur(blk.durationMs)}` : base;
}

function toolDotClass(blk) {
  if (!blk.done) return "warn ap-dot-pulse";
  if (blk.aborted) return "muted-dot";
  if (blk.isError && String(blk.result || "").includes("管理员拒绝")) return "warn";
  return blk.isError ? "err" : "ok";
}

async function consumeSseStream(res, sid) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "";
  let curEvent = "";
  let receivedTerminal = false;

  const handleEvt = (evt, data) => {
    // Strict session guard: never mutate UI if user switched to another session!
    if (currentId.value !== sid) return;

    if (evt === "snapshot") {
      items.value = hydrateItems(data.items);
      pendingConfirms.value = data.pendingConfirms || [];
      thinkingLevel.value = data.thinkingLevel || (data.thinking === false ? "off" : "low");
      thinkingOn.value = thinkingLevel.value !== "off";
      queuedItems.value = data.queuedItems || [];
      streaming.value = !!data.isRunning;
      if (data.metrics) sessionMetrics.value = { ...sessionMetrics.value, ...data.metrics };
      scheduleScroll(true);
      return;
    }

    if (evt === "metrics") {
      sessionMetrics.value = { ...sessionMetrics.value, ...data };
      return;
    }

    if (evt === "queue_update") {
      queuedItems.value = Array.isArray(data.items) ? data.items : [];
      return;
    }

    if (evt === "queued_started") {
      const prev = items.value[items.value.length - 1];
      if (prev && prev.role === "assistant") {
        closeOpenBlocks(prev);
        prev.streaming = false;
      }
      items.value.push({
        id: `u-q-${data.ts || Date.now()}`,
        role: "user",
        text: data.text || "",
        mentions: data.mentions || [],
        files: data.files || [],
        images: data.images || [],
        _steer: data.mode === "steer",
        _queued: data.mode === "followup",
        ts: data.ts || Date.now(),
      });
      items.value.push({
        id: `a-q-${Date.now()}`,
        role: "assistant",
        blocks: [],
        aborted: false,
        error: "",
        streaming: true,
        ts: Date.now(),
      });
      scheduleScroll();
      return;
    }

    if (evt === "session") {
      const hit = sessions.value.find((s) => s.id === data.id);
      if (hit && data.title) hit.title = data.title;
      return;
    }

    if (evt === "steer_injected") {
      // Close the previous assistant message cleanly and insert the steer bubble,
      // then subsequent tokens will start a brand-new assistant bubble AFTER it!
      const prev = items.value[items.value.length - 1];
      if (prev && prev.role === "assistant") {
        closeOpenBlocks(prev);
        prev.streaming = false;
      }
      // Avoid duplicating if optimistic bubble already exists with same timestamp/text
      const tail = items.value[items.value.length - 1];
      if (!(tail && tail.role === "user" && tail._steer && tail.text === data.text)) {
        items.value.push({
          id: `u-steer-${data.ts || Date.now()}`,
          role: "user",
          text: data.text,
          _steer: true,
          ts: data.ts || Date.now(),
        });
      }
      items.value.push({
        id: `a-steer-${Date.now()}`,
        role: "assistant",
        blocks: [],
        aborted: false,
        error: "",
        streaming: true,
        ts: Date.now(),
      });
      scheduleScroll();
      return;
    }

    if (evt === "turn_start") {
      const target = findOrCreateActiveAssistant();
      closeOpenBlocks(target);
      target.streaming = true;
      return;
    }

    if (evt === "thinking_delta") {
      const target = findOrCreateActiveAssistant();
      target.streaming = true;
      let last = target.blocks[target.blocks.length - 1];
      if (!last || last.type !== "thinking" || !last.streaming) {
        closeOpenBlocks(target);
        last = { type: "thinking", text: "", streaming: true, startedAt: Date.now(), _open: false };
        target.blocks.push(last);
      }
      last.text += data.delta || "";
      scheduleScroll();
      return;
    }

    if (evt === "text_delta") {
      const target = findOrCreateActiveAssistant();
      target.streaming = true;
      let last = target.blocks[target.blocks.length - 1];
      if (!last || last.type !== "text" || !last.streaming) {
        closeOpenBlocks(target);
        last = { type: "text", text: "", streaming: true, startedAt: Date.now() };
        target.blocks.push(last);
      }
      last.text += data.delta || "";
      scheduleScroll();
      return;
    }

    if (evt === "tool_start") {
      const target = findOrCreateActiveAssistant();
      closeOpenBlocks(target);
      target.streaming = true;
      if (!target.blocks.some((b) => b.type === "tool" && b.id === data.tool_call_id)) {
        target.blocks.push({
          type: "tool",
          id: data.tool_call_id,
          name: data.tool_name,
          args: data.args || {},
          done: false,
          isError: false,
          result: "",
          startedAt: Date.now(),
          _open: false,
        });
      }
      scheduleScroll();
      return;
    }

    if (evt === "tool_end") {
      const target = findOrCreateActiveAssistant();
      const tc = [...target.blocks].reverse().find((b) => b.type === "tool" && b.id === data.tool_call_id);
      if (tc) {
        tc.done = true;
        tc.isError = !!data.is_error;
        tc.result = data.preview || "";
        tc.durationMs = data.duration_ms ?? (tc.startedAt ? Date.now() - tc.startedAt : undefined);
      }
      scheduleScroll();
      return;
    }

    if (evt === "confirm_request") {
      if (!pendingConfirms.value.some((c) => c.confirm_id === data.confirm_id)) {
        pendingConfirms.value.push(data);
      }
      scheduleScroll(true);
      return;
    }

    if (evt === "confirm_resolved") {
      pendingConfirms.value = pendingConfirms.value.filter((c) => c.confirm_id !== data.confirm_id);
      return;
    }

    if (evt === "ui_takeover") {
      setTakeoverState(!!data.active, { sessionId: currentId.value });
      return;
    }

    if (evt === "ui_action") {
      const sid = data.session_id || currentId.value;
      const callId = data.call_id;
      (async () => {
        let result;
        try {
          result = await executeUiAction({ op: data.op, args: data.args || {} }, sid);
        } catch (err) {
          result = { ok: false, error: String(err?.message || err) };
        }
        try {
          await fetch(`/api/infra/agent/sessions/${encodeURIComponent(sid)}/ui-result`, {
            method: "POST",
            credentials: "same-origin",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ call_id: callId, result }),
          });
        } catch {}
      })();
      return;
    }

    if (evt === "aborted") {
      receivedTerminal = true;
      setTakeoverState(false);
      const target = findOrCreateActiveAssistant();
      closeOpenBlocks(target, true);
      target.aborted = true;
      target.streaming = false;
      streaming.value = false;
      return;
    }

    if (evt === "error") {
      receivedTerminal = true;
      setTakeoverState(false);
      const target = findOrCreateActiveAssistant();
      closeOpenBlocks(target);
      target.error = data.message || "执行出错";
      target.streaming = false;
      streaming.value = false;
      return;
    }

    if (evt === "done") {
      receivedTerminal = true;
      setTakeoverState(false);
      const target = items.value[items.value.length - 1];
      if (target && target.role === "assistant") {
        closeOpenBlocks(target);
        target.streaming = false;
      }
      streaming.value = false;
      scheduleScroll();
      return;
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
      if (!line || line.startsWith(":")) continue; // ignore keepalive ping comments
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
  return receivedTerminal;
}

async function attachLiveEvents(sid) {
  detachLocalStream();
  const ctrl = new AbortController();
  streamAbort = ctrl;
  streaming.value = true;
  try {
    const res = await fetch(`/api/infra/agent/sessions/${encodeURIComponent(sid)}/events`, {
      method: "GET",
      credentials: "same-origin",
      signal: ctrl.signal,
    });
    if (!res.ok || !res.body) {
      streaming.value = false;
      return;
    }
    await consumeSseStream(res, sid);
  } catch (err) {
    if (err?.name !== "AbortError" && currentId.value === sid) {
      // Fallback: sync latest transcript
      const r = await infraApi.agentGetSession(sid);
      if (r.ok && r.data && currentId.value === sid) {
        items.value = hydrateItems(r.data.items);
        pendingConfirms.value = r.data.pendingConfirms || [];
        streaming.value = !!r.data.isRunning;
      }
    }
  } finally {
    if (streamAbort === ctrl) streamAbort = null;
    if (currentId.value === sid) {
      streaming.value = false;
      loadSessions(false);
    }
  }
}

async function loadSessions(autoOpenFirst = true) {
  const r = await infraApi.agentSessions();
  if (r.ok && Array.isArray(r.data)) {
    sessions.value = r.data;
    if (autoOpenFirst && !currentId.value && !items.value.length && r.data.length) {
      await openSession(r.data[0].id);
    }
  }
}

async function openSession(sid) {
  detachLocalStream();
  currentId.value = sid;
  showSessions.value = false;
  userScrolledUp.value = false;
  pendingConfirms.value = [];
  streaming.value = false;

  const r = await infraApi.agentGetSession(sid);
  if (currentId.value !== sid) return;
  if (r.ok && r.data) {
    items.value = hydrateItems(r.data.items);
    pendingConfirms.value = r.data.pendingConfirms || [];
    thinkingLevel.value = r.data.thinkingLevel || (r.data.thinking === false ? "off" : "low");
    thinkingOn.value = thinkingLevel.value !== "off";
    queuedItems.value = r.data.queuedItems || [];
    showContextPop.value = false;
    streaming.value = !!r.data.isRunning;
    sessionMetrics.value = r.data.metrics || { tps: null, live: false, contextTokens: 0, contextWindow: 131072, contextPct: 0, inputTokens: 0, cacheReadTokens: 0, outputTokens: 0 };
    await nextTick();
    scheduleScroll(true);
    if (r.data.isRunning) {
      attachLiveEvents(sid);
    }
  }
}

function startNewDraft() {
  // Lazy session creation: clean draft view without writing empty junk files to disk
  detachLocalStream();
  currentId.value = "";
  items.value = [];
  pendingConfirms.value = [];
  pendingMentions.value = [];
  queuedItems.value = [];
  showContextPop.value = false;
  closeMention();
  closeSlash();
  sessionMetrics.value = { tps: null, live: false, contextTokens: 0, contextWindow: 131072, contextPct: 0, inputTokens: 0, cacheReadTokens: 0, outputTokens: 0 };
  streaming.value = false;
  showSessions.value = false;
  userScrolledUp.value = false;
  focusInput();
}

async function removeSession(sid) {
  if (currentId.value === sid) {
    detachLocalStream();
    currentId.value = "";
    items.value = [];
    pendingConfirms.value = [];
    streaming.value = false;
  }
  await infraApi.agentDeleteSession(sid);
  await loadSessions(false);
}

async function copyReply(m) {
  const text = extractAnswerText(m);
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    showToast("已复制回答");
  } catch {
    showToast("复制失败");
  }
}

async function copyText(txt, msg = "已复制") {
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    showToast(msg);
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

async function promoteQueueItem(qid) {
  if (!currentId.value) return;
  const r = await infraApi.agentPromoteQueue(currentId.value, qid);
  if (r.ok && Array.isArray(r.data)) {
    queuedItems.value = r.data;
    showToast("已提升为立即插话");
  }
}

async function removeQueueItem(qid) {
  if (!currentId.value) return;
  const r = await infraApi.agentRemoveQueue(currentId.value, qid);
  if (r.ok && Array.isArray(r.data)) queuedItems.value = r.data;
}

async function clearQueueAll() {
  if (!currentId.value) return;
  const r = await infraApi.agentClearQueue(currentId.value);
  if (r.ok) queuedItems.value = [];
}

async function runCompact() {
  if (!currentId.value) return showToast("当前暂无可压缩的会话");
  if (streaming.value) return showToast("请等待本轮生成完成后再压缩");
  if (compacting.value) return;
  compacting.value = true;
  try {
    const r = await infraApi.agentCompact(currentId.value);
    if (!r.ok || !r.data) {
      showToast(r.error || "压缩失败");
      return;
    }
    const tr = r.data.transcript;
    if (tr) {
      items.value = hydrateItems(tr.items);
      if (tr.metrics) sessionMetrics.value = { ...sessionMetrics.value, ...tr.metrics };
    }
    showToast(`上下文已压缩：${fmtTokCompact(r.data.beforeTokens)} → ${fmtTokCompact(r.data.afterTokens)}（释放 ${r.data.savedPct}%）`);
  } finally {
    compacting.value = false;
  }
}

async function renameSessionPrompt(s) {
  const next = window.prompt("重命名运维会话：", s.title || "");
  if (!next || !next.trim() || next.trim() === s.title) return;
  const r = await infraApi.agentRename(s.id, next.trim());
  if (r.ok) {
    s.title = r.data?.title || next.trim();
    showToast("已重命名");
  } else {
    showToast(r.error || "重命名失败");
  }
}

function exportSessionMarkdown() {
  if (!items.value.length) return showToast("当前会话暂无内容可导出");
  const lines = [`# ${currentTitle.value}`, "", `导出时间: ${new Date().toLocaleString("zh-CN")}`, ""];
  for (const m of items.value) {
    if (m.role === "user") {
      lines.push(store.isAdmin ? "## 管理员" : "## 访客", "", m.text || "(附件)", "");
    } else {
      lines.push(`## 运维Agent`, "");
      for (const b of m.blocks || []) {
        if (b.type === "tool") {
          lines.push(`- 调用工具 \`${b.name}\` (${b.isError ? "失败" : "完成"})`);
        } else if (b.type === "text" && b.text) {
          lines.push("", b.text, "");
        }
      }
    }
  }
  const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `ops-agent-${(currentId.value || "session").slice(0, 16)}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast("已导出 Markdown 排障记录");
}

async function sendPrompt(customText = null, queueMode = "followup") {
  const text = String(customText ?? inputText.value).trim();
  const atts = customText === null ? [...pendingAttachments.value] : [];
  const ments = customText === null ? [...pendingMentions.value] : [];
  if (!text && !atts.length && !ments.length) return;
  if (customText === null) {
    inputText.value = "";
    pendingAttachments.value = [];
    pendingMentions.value = [];
    closeMention();
    nextTick(autoResizeInput);
  }
  const mentionPrefix = ments.length ? `[引用对象: ${ments.map((m) => m.label).join(", ")}]
` : "";
  const effectiveText = text || (ments.length ? `请检查 ${ments.map((m) => m.label).join("、")} 的当前状态并简要总结。` : "");
  const wireMessage = mentionPrefix + effectiveText;
  showSessions.value = false;
  userScrolledUp.value = false;

  const payloadAtts = atts.map((a) =>
    a.type === "image"
      ? { type: "image", name: a.name, mimeType: a.mimeType, data: a.data }
      : { type: "file", name: a.name, size: a.size, text: a.text }
  );

  // While streaming: Queue (followUp by default) or immediate Steer (Alt/Meta+Enter or Steer button)
  if (streaming.value && currentId.value) {
    const sid = currentId.value;
    const r = await infraApi.agentQueue(sid, wireMessage, queueMode, payloadAtts);
    if (!r.ok) {
      showToast(r.error || "加入队列失败");
    } else if (Array.isArray(r.queuedItems)) {
      queuedItems.value = r.queuedItems;
    }
    return;
  }

  const draftTitle =
    effectiveText ||
    (atts[0]?.type === "image" ? `图片: ${atts[0].name || "截图"}` : `附件: ${atts[0]?.name || "文件"}`);

  // Lazy-create session only when actually sending a message
  let sid = currentId.value;
  if (!sid) {
    const cr = await infraApi.agentCreateSession({
      title: draftTitle.slice(0, 24) + (draftTitle.length > 24 ? "…" : ""),
      thinking: thinkingLevel.value !== "off",
      thinkingLevel: thinkingLevel.value,
    });
    if (!cr.ok || !cr.data) return showToast("创建 Agent 会话失败");
    sid = cr.data.id;
    currentId.value = sid;
    sessions.value = [
      {
        id: sid,
        title: cr.data.title || draftTitle.slice(0, 24),
        updatedAt: new Date().toISOString(),
        thinking: thinkingOn.value,
        messageCount: 1,
        isRunning: true,
        pendingConfirmCount: 0,
      },
      ...sessions.value.filter((s) => s.id !== sid),
    ];
  }

  items.value.push({
    id: `u-${Date.now()}`,
    role: "user",
    text: effectiveText,
    mentions: ments.map((m) => m.label),
    images: atts.filter((a) => a.type === "image").map((a) => ({ mimeType: a.mimeType, data: a.data })),
    files: atts.filter((a) => a.type === "file").map((a) => ({ name: a.name })),
    ts: Date.now(),
  });
  const assistantMsg = {
    id: `a-${Date.now()}`,
    role: "assistant",
    blocks: [],
    aborted: false,
    error: "",
    streaming: true,
    ts: Date.now(),
  };
  items.value.push(assistantMsg);
  streaming.value = true;
  scheduleScroll(true);

  detachLocalStream();
  const ctrl = new AbortController();
  streamAbort = ctrl;

  try {
    const res = await fetch(`/api/infra/agent/sessions/${encodeURIComponent(sid)}/chat`, {
      method: "POST",
      credentials: "same-origin",
      signal: ctrl.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: wireMessage,
        attachments: payloadAtts,
        thinking: thinkingLevel.value !== "off",
        thinkingLevel: thinkingLevel.value,
        page_route: store.route,
      }),
    });

    if (!res.ok || !res.body) {
      if (currentId.value === sid) {
        assistantMsg.error = `服务响应异常 (HTTP ${res.status})`;
        assistantMsg.streaming = false;
        streaming.value = false;
      }
      return;
    }

    const terminal = await consumeSseStream(res, sid);

    // If stream ended prematurely (e.g. proxy/network hiccup) without done/aborted, check backend & recover!
    if (!terminal && currentId.value === sid && !ctrl.signal.aborted) {
      const snap = await infraApi.agentGetSession(sid);
      if (snap.ok && snap.data && currentId.value === sid) {
        items.value = hydrateItems(snap.data.items);
        pendingConfirms.value = snap.data.pendingConfirms || [];
        if (snap.data.isRunning) {
          attachLiveEvents(sid);
          return;
        }
      }
    }
  } catch (err) {
    if (err?.name !== "AbortError" && currentId.value === sid) {
      assistantMsg.error = `连接中断: ${String(err?.message || err)}`;
    }
  } finally {
    if (streamAbort === ctrl) streamAbort = null;
    if (currentId.value === sid) {
      for (const it of items.value) {
        if (it.role === "assistant" && it.streaming) {
          closeOpenBlocks(it);
          it.streaming = false;
        }
      }
      streaming.value = false;
      loadSessions(false);
      scheduleScroll();
    }
  }
}

async function stopRun() {
  if (!currentId.value) return;
  const sid = currentId.value;
  await infraApi.agentAbort(sid);
  pendingConfirms.value = [];
  if (currentId.value === sid) {
    const last = items.value[items.value.length - 1];
    if (last && last.role === "assistant" && last.streaming) {
      closeOpenBlocks(last, true);
      last.aborted = true;
      last.streaming = false;
    }
    streaming.value = false;
  }
  showToast("已中止当前推演");
}

async function respondConfirm(confirmId, approved) {
  if (!currentId.value) return;
  pendingConfirms.value = pendingConfirms.value.filter((c) => c.confirm_id !== confirmId);
  const r = await infraApi.agentConfirm(currentId.value, confirmId, approved);
  if (!r.ok) showToast(r.error || "确认失败");
}

function onInputKey(e) {
  if (slashOpen.value && filteredSlashes.value.length) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      slashIdx.value = (slashIdx.value + 1) % filteredSlashes.value.length;
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      slashIdx.value = (slashIdx.value - 1 + filteredSlashes.value.length) % filteredSlashes.value.length;
      return;
    }
    if ((e.key === "Enter" || e.key === "Tab") && !e.isComposing) {
      e.preventDefault();
      selectSlash(filteredSlashes.value[slashIdx.value] || filteredSlashes.value[0]);
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      closeSlash();
      return;
    }
  }
  if (mentionOpen.value && filteredMentions.value.length) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      mentionIdx.value = (mentionIdx.value + 1) % filteredMentions.value.length;
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      mentionIdx.value = (mentionIdx.value - 1 + filteredMentions.value.length) % filteredMentions.value.length;
      return;
    }
    if ((e.key === "Enter" || e.key === "Tab") && !e.isComposing) {
      e.preventDefault();
      selectMention(filteredMentions.value[mentionIdx.value] || filteredMentions.value[0]);
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      closeMention();
      return;
    }
  }
  if (e.key === "Backspace" && !inputText.value && pendingMentions.value.length) {
    pendingMentions.value.pop();
    return;
  }
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    const wantSteer = streaming.value && (e.altKey || e.metaKey || e.ctrlKey);
    sendPrompt(null, wantSteer ? "steer" : "followup");
  }
}

function onKeyGlobal(e) {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "j") {
    e.preventDefault();
    toggleAgentCenter();
    return;
  }
  if (e.key === "Escape") {
    if (browserAgent.active) return;
    if (lightboxSrc.value) { lightboxSrc.value = ""; return; }
    if (showContextPop.value) { showContextPop.value = false; return; }
    if (store.agentOpen) {
      if (showSessions.value) showSessions.value = false;
      else toggleAgentCenter(false);
    }
  }
}

watch(
  () => store.isAdmin,
  async () => {
    startNewDraft();
    sessions.value = [];
    if (store.agentOpen) {
      await loadSessions();
    }
  }
);

watch(
  () => store.agentOpen,
  async (open) => {
    if (open) {
      await loadSessions(true);
      if (currentId.value && !streamAbort) {
        // Refresh active session state in case it progressed while panel was closed
        const r = await infraApi.agentGetSession(currentId.value);
        if (r.ok && r.data && store.agentOpen) {
          items.value = hydrateItems(r.data.items);
          pendingConfirms.value = r.data.pendingConfirms || [];
          streaming.value = !!r.data.isRunning;
          if (r.data.isRunning) attachLiveEvents(currentId.value);
        }
      }
      await nextTick();
      scheduleScroll(true);
      focusInput();
    } else {
      showSessions.value = false;
    }
  }
);

watch(streaming, (isRun) => {
  clearInterval(tickTimer);
  if (isRun) {
    nowTick.value = Date.now();
    tickTimer = setInterval(() => {
      nowTick.value = Date.now();
    }, 250);
  }
});

onMounted(() => window.addEventListener("keydown", onKeyGlobal));
onUnmounted(() => {
  detachLocalStream();
  clearInterval(tickTimer);
  if (scrollRaf) cancelAnimationFrame(scrollRaf);
  window.removeEventListener("keydown", onKeyGlobal);
});
</script>

<template>
  <div id="agent-dock-root" class="agent-dock">
    <!-- Expanded Frosted Glass Pi Ops Agent Panel -->
    <Transition name="agent-genie">
      <section
        v-if="store.agentOpen"
        class="agent-panel"
        :class="{ wide, 'drag-over': dragOver, 'ba-dodged': browserAgent.active && browserAgent.dockDodge && browserAgent.mood !== 'confirm', 'ba-confirm-left': browserAgent.active && browserAgent.mood === 'confirm' && browserAgent.confirmLeft }"
        aria-label="运维 Agent"
        @dragenter="onPanelDragEnter"
        @dragover="onPanelDragOver"
        @dragleave="onPanelDragLeave"
        @drop="onPanelDrop"
      >
        <div v-if="dragOver" class="ap-drop-mask">
          <div class="ap-drop-box">
            <Icon name="paperclip" :size="22" />
            <span>松手添加图片或日志/文本文件</span>
          </div>
        </div>

        <header class="ap-head">
          <div class="ap-head-left">
            <span class="ap-brand-badge" aria-hidden="true">
              <Icon name="bot" :size="16" />
            </span>
            <span class="ap-title" :title="currentTitle">运维Agent</span>
            <span v-if="streaming" class="ap-live-pill">
              <Icon name="loader" :size="11" class="ico-spin" />
              <span>运行中</span>
            </span>
            <span v-if="!store.isAdmin" class="ap-role-pill" title="公开只读体验模式：仅可查公开脱敏指标，无写入权限">只读</span>
          </div>
          <div class="btn-row">
            <button
              class="btn icon-btn has-count"
              :class="{ active: showSessions }"
              :title="`历史会话 (${sessions.length})`"
              aria-label="历史会话"
              @click="showSessions = !showSessions"
            >
              <Icon name="history" :size="14" />
              <span v-if="sessions.length" class="mono" style="font-size:11px">{{ sessions.length }}</span>
            </button>
            <button class="btn icon-btn" title="新建会话" aria-label="新建会话" @click="startNewDraft">
              <Icon name="plus" :size="15" />
            </button>
            <button
              class="btn icon-btn desktop-only"
              :title="wide ? '标准宽度' : '加宽面板'"
              aria-label="切换宽度"
              @click="wide = !wide"
            >
              <Icon :name="wide ? 'shrink' : 'expand'" :size="14" />
            </button>
            <button class="btn icon-btn" title="收起 (Esc)" aria-label="收起" @click="toggleAgentCenter(false)">
              <Icon name="close" :size="15" />
            </button>
          </div>
        </header>

        <!-- Floating History Popover -->
        <div v-if="showSessions" class="ap-sessions-mask" @click="showSessions = false"></div>
        <Transition name="pop-spring">
          <div v-if="showSessions" class="ap-sessions" role="dialog" aria-label="历史对话" @click.stop>
            <div class="ap-sess-head">
              <span class="ap-sess-htitle">
                历史对话
                <span v-if="sessions.length" class="ap-sess-cnt mono">{{ sessions.length }}</span>
              </span>
              <button type="button" class="ap-sess-new" @click="startNewDraft">
                <Icon name="plus" :size="12" />
                <span>新建</span>
              </button>
            </div>
            <div class="ap-sess-list">
              <div v-if="!sessions.length" class="ap-sess-empty muted">
                暂无历史对话
              </div>
              <div
                v-for="s in sessions"
                :key="s.id"
                class="ap-sess-row"
                :class="{ active: s.id === currentId }"
                @click="openSession(s.id)"
              >
                <span class="ap-sess-ico" :class="s.pendingConfirmCount ? 'st-warn' : s.isRunning ? 'st-ok' : ''"><Icon name="chat" :size="13" /></span>
                <div class="ap-sess-meta">
                  <div class="ap-sess-title">{{ s.title }}</div>
                  <div class="ap-sess-sub mono muted">
                    <span>{{ fmtLocalTime(s.updatedAt) }} · {{ s.messageCount }} 轮</span>
                    <span v-if="s.isRunning" class="ap-sess-running">· 运行中</span>
                  </div>
                </div>
                <div class="ap-sess-actions">
                  <button type="button" class="ap-sess-act" title="重命名" aria-label="重命名" @click.stop="renameSessionPrompt(s)"><Icon name="edit" :size="13" /></button>
                  <button type="button" class="ap-sess-act danger" title="删除会话" aria-label="删除会话" @click.stop="removeSession(s.id)"><Icon name="trash" :size="13" /></button>
                </div>
              </div>
            </div>
          </div>
        </Transition>

        <!-- Chat Transcript -->
        <div
          ref="bodyEl"
          class="ap-body"
          @scroll.passive="onBodyScroll"
          @click="onBodyClick"
          @mousedown="showSessions = false"
        >
          <div v-if="!items.length" class="ap-welcome">
            <div class="ap-wel-orb">
              <Icon name="bot" :size="24" />
            </div>
            <h3>Mirror 运维助手</h3>
            <p class="muted">
              {{ store.isAdmin
                ? "支持多模态截图与附件分析，实时读取集群指标与日志并可联动页面可视化巡检，高危变更弹窗确认。"
                : "访客只读模式，支持实时查询公开集群指标、GPU 状态、推理性能与页面可视化导览。" }}
            </p>
            <div class="ap-quick">
              <button
                v-for="q in quickPrompts"
                :key="q"
                type="button"
                class="ap-qbtn"
                @click="sendPrompt(q)"
              >
                <span>{{ q }}</span>
                <span class="ap-qarrow">↗</span>
              </button>
            </div>
          </div>

          <div v-for="(m, idx) in items" :key="m.id || idx" class="ap-msg" :class="m.role">
            <div v-if="m.role === 'user'" class="ap-user-wrap">
              <div v-if="m.images?.length" class="ap-user-imgs">
                <img
                  v-for="(im, iIdx) in m.images"
                  :key="iIdx"
                  :src="`data:${im.mimeType};base64,${im.data}`"
                  alt="上传图片"
                  class="ap-user-img"
                  @click="lightboxSrc = `data:${im.mimeType};base64,${im.data}`"
                />
              </div>
              <div v-if="m.mentions?.length" class="ap-user-files">
                <span v-for="(mt, mIdx) in m.mentions" :key="mIdx" class="ap-user-mention-chip mono">{{ mt }}</span>
              </div>
              <div v-if="m.files?.length" class="ap-user-files">
                <span v-for="(f, fIdx) in m.files" :key="fIdx" class="ap-user-file-chip">
                  <Icon name="file" :size="12" />
                  <span>{{ f.name }}</span>
                </span>
              </div>
              <div v-if="m.text || m._steer" class="ap-bubble-user">
                <span v-if="m._steer" class="ap-steer-pill">追加</span>
                <span>{{ m.text }}</span>
              </div>
            </div>

            <div v-else class="ap-bubble-ai">
              <!-- Chronological Blocks: thinking -> tool -> text -> tool -> text -->
              <template v-for="(blk, bIdx) in m.blocks" :key="blk.id || `${idx}-${bIdx}`">
                <!-- Thinking Block -->
                <div v-if="blk.type === 'thinking'" class="ap-think" :class="{ live: blk.streaming }">
                  <button type="button" class="ap-fold-btn" @click="blk._open = !blk._open">
                    <span class="ap-think-lbl">
                      <span v-if="blk.streaming" class="ap-pulse-dot"></span>
                      <span>
                        {{ blk.streaming ? `思考中 · ${fmtDur(nowTick - (blk.startedAt || nowTick))}` : "已思考" }}
                      </span>
                      <span v-if="!blk.streaming && blk.durationMs" class="mono muted">
                        {{ fmtDur(blk.durationMs) }}
                      </span>
                    </span>
                    <span class="mono muted">{{ blk._open ? "收起 ▾" : `${blk.text.length} 字 ▸` }}</span>
                  </button>
                  <div v-if="blk.streaming && !blk._open" class="ap-think-preview mono">
                    {{ thinkingTail(blk.text) }}
                  </div>
                  <pre v-if="blk._open" class="ap-think-body">{{ blk.text }}</pre>
                </div>

                <!-- Tool Call Card -->
                <div
                  v-else-if="blk.type === 'tool'"
                  class="ap-tool-card"
                  :class="{
                    running: !blk.done,
                    err: blk.isError && !String(blk.result || '').includes('管理员拒绝'),
                  }"
                >
                  <button type="button" class="ap-tool-head" @click="blk._open = !blk._open">
                    <span class="ap-tool-ico" :class="toolStateClass(blk)">
                      <Icon :name="toolIcons[blk.name] || 'wrench'" :size="13" />
                    </span>
                    <strong>{{ toolLabels[blk.name] || blk.name }}</strong>
                    <span v-if="toolHint(blk)" class="ap-tool-hint mono">{{ toolHint(blk) }}</span>
                    <span class="ap-tool-stat mono" :class="toolStateClass(blk)">
                      <Icon v-if="!blk.done" name="loader" :size="12" class="ico-spin" />
                      <Icon v-else-if="!blk.aborted && !blk.isError" name="check" :size="12" />
                      <Icon v-else-if="blk.isError && !String(blk.result || '').includes('管理员拒绝')" name="close" :size="12" />
                      <span>{{ toolStatusLabel(blk) }}</span>
                    </span>
                  </button>
                  <div v-if="blk._open" class="ap-tool-detail">
                    <div v-if="formatArgChips(blk.args).length" class="ap-arg-chips">
                      <span v-for="ch in formatArgChips(blk.args)" :key="ch.label" class="ap-arg-chip">
                        <span class="muted">{{ ch.label }}</span>
                        <strong>{{ ch.value }}</strong>
                      </span>
                    </div>
                    <template v-if="blk.result">
                      <div v-if="!blk._raw && summarizeToolOutput(blk.name, blk.result)" class="ap-tool-kv">
                        <div
                          v-for="(row, rIdx) in summarizeToolOutput(blk.name, blk.result)"
                          :key="rIdx"
                          class="ap-kv-row"
                          :class="{ stack: row.pre }"
                        >
                          <span class="ap-kv-k">{{ row.k }}</span>
                          <pre v-if="row.pre" class="ap-tool-out" style="margin-top:4px">{{ row.v }}</pre>
                          <span v-else class="ap-kv-v">{{ row.v }}</span>
                        </div>
                      </div>
                      <div v-else style="position:relative">
                        <pre class="ap-tool-out">{{ blk.result }}</pre>
                      </div>
                      <div class="ap-tool-foot">
                        <button
                          v-if="summarizeToolOutput(blk.name, blk.result)"
                          type="button"
                          class="ap-copy-btn"
                          @click.stop="blk._raw = !blk._raw"
                        >
                          {{ blk._raw ? "简洁视图" : "原始数据" }}
                        </button>
                        <button
                          type="button"
                          class="ap-copy-btn"
                          @click.stop="copyText(blk.result, '已复制工具输出')"
                        >
                          <Icon name="copy" :size="11" />
                          <span>复制</span>
                        </button>
                      </div>
                    </template>
                  </div>
                </div>

                <!-- Markdown Answer Block -->
                <div
                  v-else-if="blk.type === 'text' && blk.text"
                  class="ap-md"
                  :class="{ 'is-live': blk.streaming }"
                  v-html="renderMarkdown(blk.text)"
                ></div>
              </template>

              <!-- Waiting skeleton before first token/tool arrives -->
              <div v-if="m.streaming && !m.blocks.length" class="ap-waiting">
                <span class="ap-pulse-dot"></span>
                <span>正在连接模型并分析…</span>
              </div>

              <!-- Neutral Aborted Notice -->
              <div v-if="m.aborted" class="ap-aborted-bar">
                <span class="muted">已中止生成</span>
                <button class="btn sm" @click="retryLast(idx)">重新生成</button>
              </div>

              <!-- Error Banner -->
              <div v-if="m.error" class="err-banner mono" style="margin-top:8px">
                <span>{{ m.error }}</span>
                <button class="btn sm" style="margin-left:8px" @click="retryLast(idx)">重试</button>
              </div>

              <!-- Footer Actions -->
              <div v-if="!m.streaming && extractAnswerText(m)" class="ap-msg-foot">
                <button type="button" class="ap-copy-btn" @click="copyReply(m)"><Icon name="copy" :size="12" /><span>复制</span></button>
              </div>
            </div>
          </div>

          <!-- Human-in-the-Loop Confirmation Cards -->
          <div v-for="c in pendingConfirms" :key="c.confirm_id" class="ap-confirm">
            <div class="ap-cfm-head">
              <span class="ap-cfm-badge">{{ formatConfirmMeta(c).badge }}</span>
              <span class="ap-cfm-title">需要管理员确认</span>
            </div>
            <div class="ap-cfm-desc">{{ c.summary }}</div>
            <div class="ap-cfm-kv">
              <div v-for="row in formatConfirmMeta(c).rows" :key="row.label" class="ap-cfm-row">
                <span class="ap-cfm-k">{{ row.label }}</span>
                <span class="ap-cfm-v" :class="{ mono: row.mono }">{{ row.value }}</span>
              </div>
            </div>
            <div v-if="formatConfirmMeta(c).impact" class="ap-cfm-impact">
              {{ formatConfirmMeta(c).impact }}
            </div>
            <div class="btn-row" style="justify-content:flex-end;margin-top:10px">
              <button class="btn sm" @click="respondConfirm(c.confirm_id, false)">拒绝</button>
              <button class="btn sm primary" @click="respondConfirm(c.confirm_id, true)">批准执行</button>
            </div>
          </div>
        </div>

        <!-- Floating Scroll-to-Bottom Pill when user scrolled up -->
        <Transition name="pop-spring">
          <button v-if="userScrolledUp && items.length" type="button" class="ap-jump-bottom" @click="scheduleScroll(true)">
            ↓ 回到底部
          </button>
        </Transition>

        <!-- Authentic Codex App Style Composer & Under-Bar -->
        <footer class="ap-foot">
          <!-- Floating / Slash Command Popover -->
          <Transition name="pop-spring">
            <div v-if="slashOpen" class="ap-mention-pop" role="listbox" aria-label="快捷指令">
              <div class="ap-mp-head">
                <span>快捷运维指令</span>
                <span class="mono muted">↑↓ 选择 · Enter 执行</span>
              </div>
              <div v-if="!filteredSlashes.length" class="muted" style="font-size:12px;padding:12px;text-align:center">
                无匹配指令
              </div>
              <div v-else class="ap-mp-list">
                <button
                  v-for="(sc, sIdx) in filteredSlashes"
                  :key="sc.cmd"
                  type="button"
                  class="ap-mp-item"
                  :class="{ active: sIdx === slashIdx }"
                  @mouseenter="slashIdx = sIdx"
                  @mousedown.prevent="selectSlash(sc)"
                >
                  <span class="ap-mp-ico"><Icon :name="sc.icon" :size="13" /></span>
                  <span class="ap-mp-label mono">{{ sc.label }}</span>
                  <span class="ap-mp-desc">{{ sc.desc }}</span>
                </button>
              </div>
            </div>
          </Transition>

          <!-- Floating @ Mention Autocomplete Popover -->
          <Transition name="pop-spring">
            <div v-if="mentionOpen" class="ap-mention-pop" role="listbox" aria-label="引用集群资源">
              <div class="ap-mp-head">
                <span>引用集群资源</span>
                <span class="mono muted">↑↓ 选择 · Enter 插入</span>
              </div>
              <div v-if="!filteredMentions.length" class="muted" style="font-size:12px;padding:12px;text-align:center">
                无匹配对象
              </div>
              <div v-else class="ap-mp-list">
                <button
                  v-for="(mt, mIdx) in filteredMentions"
                  :key="mt.id"
                  type="button"
                  class="ap-mp-item"
                  :class="{ active: mIdx === mentionIdx }"
                  @mouseenter="mentionIdx = mIdx"
                  @mousedown.prevent="selectMention(mt)"
                >
                  <span class="ap-mp-ico"><Icon :name="mt.icon" :size="13" /></span>
                  <span class="ap-mp-label mono">{{ mt.label }}</span>
                  <span class="ap-mp-desc">{{ mt.desc }}</span>
                  <span class="ap-mp-grp">{{ mt.group }}</span>
                </button>
              </div>
            </div>
          </Transition>

          <input
            ref="fileInputRef"
            type="file"
            multiple
            accept="image/png,image/jpeg,image/webp,image/gif,.log,.txt,.json,.yaml,.yml,.md,.py,.sh,.conf,.ini,.csv,.toml"
            style="display:none"
            @change="onFilePicked"
          />

          <!-- Interactive Context Occupancy Breakdown Popover -->
          <Transition name="pop-spring">
            <div v-if="showContextPop" class="ap-ctx-pop" role="dialog" aria-label="上下文占用构成">
              <div class="ap-mp-head">
                <span>当前上下文占用（非累计）</span>
                <span class="mono">{{ ctxEstimate ? "≈ " : "" }}{{ sessionMetrics.contextPct || 0 }}% · {{ fmtTokCompact(sessionMetrics.contextTokens) }} / {{ fmtTokCompact(sessionMetrics.contextWindow) }}</span>
              </div>
              <div class="ap-ctx-pop-body">
                <!-- Segmented Token Bar -->
                <div class="ap-ctx-segbar">
                  <i
                    v-for="bk in contextBuckets"
                    :key="bk.key"
                    :style="{ width: Math.max(bk.tokens > 0 ? 1.5 : 0, bk.pct) + '%', background: bk.color }"
                    :title="`${bk.label}: ${fmtTokCompact(bk.tokens)} (${bk.pct}%)`"
                  ></i>
                </div>
                <div class="ap-ctx-rows">
                  <div v-for="bk in contextBuckets" :key="bk.key" class="ap-ctx-row">
                    <span class="ap-ctx-dot" :style="{ background: bk.color }"></span>
                    <span class="ap-ctx-lbl">{{ bk.label }}</span>
                    <span class="mono ap-ctx-val">{{ fmtTokCompact(bk.tokens) }}</span>
                    <span class="mono muted ap-ctx-pct">{{ bk.pct.toFixed(1) }}%</span>
                  </div>
                  <div class="ap-ctx-row muted">
                    <span class="ap-ctx-dot" style="background:var(--border-strong)"></span>
                    <span class="ap-ctx-lbl">剩余可用空间</span>
                    <span class="mono ap-ctx-val">{{ fmtTokCompact(sessionMetrics.remainingTokens) }}</span>
                    <span class="mono ap-ctx-pct">{{ (100 - (sessionMetrics.contextPct || 0)).toFixed(1) }}%</span>
                  </div>
                </div>
                <div class="ap-ctx-meta mono">
                  <span>
                    KV 缓存命中:
                    <strong v-if="sessionMetrics.inputTokens || sessionMetrics.cacheReadTokens">{{ sessionMetrics.cacheHitPct != null ? `${sessionMetrics.cacheHitPct}% (${fmtTokCompact(sessionMetrics.cacheReadTokens)})` : "-" }}</strong>
                    <strong v-else>等待服务端 usage</strong>
                  </span>
                  <span>
                    滑窗: {{ sessionMetrics.activeMessageCount || 0 }}/{{ sessionMetrics.windowLimit || 32 }} 条
                  </span>
                </div>
                <div class="ap-ctx-meta mono">
                  <span>数据来源：{{ ctxSourceLabel }}</span>
                </div>
                <div class="ap-ctx-note">
                  上下文占用 = 系统提示与工具定义 + 对话历史（最近一次请求输入 + 输出），表示“下一轮还剩多少窗口”，不是累计消耗；全站累计消耗见 Token 账本页。
                </div>
                <div class="ap-ctx-foot">
                  <button
                    type="button"
                    class="btn sm"
                    :disabled="!items.length"
                    @click="exportSessionMarkdown"
                  >
                    <Icon name="file" :size="12" />
                    <span>导出 MD</span>
                  </button>
                  <button
                    type="button"
                    class="btn sm primary"
                    :disabled="streaming || compacting || items.length < 3"
                    @click="runCompact"
                  >
                    <Icon :name="compacting ? 'loader' : 'shrink'" :size="12" :class="{ 'ico-spin': compacting }" />
                    <span>{{ compacting ? "压缩中…" : "压缩上下文 (/compact)" }}</span>
                  </button>
                </div>
              </div>
            </div>
          </Transition>

          <!-- Codex Queue & Steer Pending Strip -->
          <Transition name="pop-spring">
            <div v-if="queuedItems.length" class="ap-queue-tray">
              <div class="ap-qt-head">
                <span class="mono">待执行队列 ({{ queuedItems.length }})</span>
                <button type="button" class="ap-qt-clear" @click="clearQueueAll">清空</button>
              </div>
              <div v-for="q in queuedItems" :key="q.id" class="ap-qt-row">
                <span class="ap-qt-badge" :class="q.mode">{{ q.mode === "steer" ? "插话" : "排队" }}</span>
                <span class="ap-qt-txt">{{ q.text || "(附件)" }}</span>
                <button
                  v-if="q.mode === 'followup'"
                  type="button"
                  class="ap-qt-act"
                  title="提升为立即插话纠偏 (Steer)"
                  @click="promoteQueueItem(q.id)"
                >
                  插话
                </button>
                <button type="button" class="ap-qt-del" title="撤回" @click="removeQueueItem(q.id)">×</button>
              </div>
            </div>
          </Transition>

          <div class="ap-composer" :class="{ focused: mentionOpen || slashOpen }">
            <!-- Inline Context Chips & Attachments -->
            <div v-if="pendingMentions.length || pendingAttachments.length" class="ap-att-tray">
              <span v-for="mt in pendingMentions" :key="mt.id" class="ap-mention-chip">
                <Icon :name="mt.icon" :size="12" />
                <span class="mono">{{ mt.label }}</span>
                <button type="button" class="ap-chip-x" title="移除" @click="removeMention(mt.id)">×</button>
              </span>
              <div v-for="att in pendingAttachments" :key="att.id" class="ap-att-item" :class="att.type">
                <template v-if="att.type === 'image'">
                  <img :src="att.previewUrl" :alt="att.name" class="ap-att-thumb" @click="lightboxSrc = att.previewUrl" />
                </template>
                <template v-else>
                  <Icon name="file" :size="13" />
                  <span class="ap-att-name">{{ att.name }}</span>
                  <span class="mono muted" style="font-size:10px">{{ fmtBytes(att.size) }}</span>
                </template>
                <button type="button" class="ap-att-del" title="移除" @click="removeAttachment(att.id)">×</button>
              </div>
            </div>

            <!-- Spacious Borderless Input -->
            <textarea
              ref="inputRef"
              v-model="inputText"
              rows="2"
              class="ap-textarea-flat"
              :placeholder="streaming ? '输入消息：Enter 排队，Alt+Enter 立即插话纠偏…' : 'Ask anything… 输入 / 指令、@ 引用资源，或粘贴截图'"
              @input="onComposerInput"
              @keydown="onInputKey"
              @paste="onPaste"
            ></textarea>

            <!-- Quiet Codex In-Box Bottom Row -->
            <div class="ap-composer-bar">
              <div class="ap-cb-left">
                <button
                  type="button"
                  class="ap-cb-ico"
                  title="上传图片或日志/文本文件"
                  aria-label="上传附件"
                  @click="triggerFilePick"
                >
                  <Icon name="plus" :size="15" />
                </button>
                <button
                  type="button"
                  class="ap-cb-ico"
                  :class="{ active: mentionOpen }"
                  title="引用显卡、服务、日志 (@)"
                  aria-label="引用资源"
                  @click="openMentionMenu"
                >
                  <Icon name="at" :size="14" />
                </button>
                <button
                  type="button"
                  class="ap-codex-opt"
                  :class="{ on: thinkingLevel !== 'off' }"
                  title="点击切换思考强度：关 / 低 / 中 / 高"
                  @click="cycleThinkingLevel"
                >
                  <Icon name="brain" :size="13" />
                  <span>{{ thinkLabel }}</span>
                </button>
              </div>

              <div class="ap-cb-right">
                <template v-if="streaming && (inputText.trim() || pendingAttachments.length || pendingMentions.length)">
                  <button
                    type="button"
                    class="ap-stream-act"
                    title="立即插话纠偏 (Alt+Enter)"
                    @click="sendPrompt(null, 'steer')"
                  >
                    插话
                  </button>
                  <button
                    type="button"
                    class="ap-stream-act pri"
                    title="加入排队等待本轮完成后执行 (Enter)"
                    @click="sendPrompt(null, 'followup')"
                  >
                    排队
                  </button>
                </template>
                <button
                  v-else-if="streaming"
                  type="button"
                  class="ap-codex-send stop"
                  title="停止生成"
                  aria-label="停止生成"
                  @click="stopRun"
                >
                  <Icon name="stop" :size="12" />
                </button>
                <button
                  v-else
                  type="button"
                  class="ap-codex-send"
                  :disabled="!inputText.trim() && !pendingAttachments.length && !pendingMentions.length"
                  title="发送 (Enter)"
                  aria-label="发送"
                  @click="sendPrompt(null, 'followup')"
                >
                  <Icon name="arrow-up" :size="16" />
                </button>
              </div>
            </div>
          </div>

          <!-- Iconic Codex Under-Composer Status Strip -->
          <div class="ap-underbar mono">
            <div class="ap-ub-left">
              <button
                v-if="!store.isAdmin"
                type="button"
                class="ap-ub-readonly"
                title="登录"
                @click="store.loginModalOpen = true"
              >
                只读模式
              </button>
            </div>
            <div class="ap-ub-right" :title="ctxUnderbarTitle">
              <span v-if="sessionMetrics.tps" class="ap-ub-tps" :class="{ live: streaming }">
                {{ sessionMetrics.tps.toFixed(0) }} t/s
              </span>
              <button
                type="button"
                class="ap-ub-ctx clickable-ctx"
                :class="{ active: showContextPop }"
                title="点击查看上下文占用构成与一键压缩"
                @click="showContextPop = !showContextPop"
              >
                <svg class="ap-ctx-ring" viewBox="0 0 14 14" width="13" height="13" aria-hidden="true">
                  <circle cx="7" cy="7" r="5.2" fill="none" stroke="currentColor" stroke-opacity="0.18" stroke-width="1.8" />
                  <circle
                    cx="7" cy="7" r="5.2" fill="none"
                    :stroke="sessionMetrics.contextPct > 85 ? 'var(--err)' : sessionMetrics.contextPct > 65 ? 'var(--warn)' : 'currentColor'"
                    stroke-width="1.8"
                    stroke-linecap="round"
                    :stroke-dasharray="ctxRingDash"
                    transform="rotate(-90 7 7)"
                  />
                </svg>
                <span>{{ sessionMetrics.contextTokens > 0 ? `${ctxEstimate ? "≈ " : ""}上下文 ${fmtTokCompact(sessionMetrics.contextTokens)}/${fmtTokCompact(sessionMetrics.contextWindow)}` : "上下文 0/131K" }}</span>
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
      :class="{ open: store.agentOpen, busy: anyRunning || totalPendingConfirms > 0 }"
      title="运维助手 (⌘J)"
      @click="toggleAgentCenter()"
    >
      <svg v-if="anyRunning" class="orb-spin" viewBox="0 0 44 44" width="44" height="44" fill="none">
        <circle cx="22" cy="22" r="19" stroke="rgba(255,255,255,0.28)" stroke-width="2.5" />
        <path d="M22 3 A19 19 0 0 1 41 22" stroke="#ffffff" stroke-width="2.8" stroke-linecap="round" />
      </svg>
      <Icon :name="store.agentOpen ? 'close' : 'bot'" :size="21" />
      <span v-if="totalPendingConfirms > 0" class="orb-badge" style="background:var(--warn)">!</span>
    </button>
    <!-- Image Lightbox Preview -->
    <Teleport to="body">
      <Transition name="modal-spring">
        <div v-if="lightboxSrc" class="ap-lightbox" @click="lightboxSrc = ''">
          <img :src="lightboxSrc" alt="预览大图" @click.stop />
          <button type="button" class="ap-lb-close" title="关闭 (Esc)" @click="lightboxSrc = ''">
            <Icon name="close" :size="18" />
          </button>
        </div>
      </Transition>
    </Teleport>
  </div>
</template>
