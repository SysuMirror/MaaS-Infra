// 全局状态与轮询：标签页/主题/引擎指标/MCP/并发数据。所有视图从这里取数，只有一个轮询器。
import { reactive } from "vue";
import { store, headers, toast } from "./api.js";
import i18n from "./i18n.js";   // 这里不在组件里，只能直接取全局词条
import { auth, openLogin } from "./auth.js";

const t = (k, p) => i18n.global.t(k, p);

export const DEFAULTS = { thinking: "high", temperature: 0.6, top_p: 0.95, top_k: 20, max: "", seed: "",
                         show: true, esp: true, mcp: true };

// 标签页白名单：地址栏 #xxx 只认这几个，别的都退回对话页
const TABS = ["chat", "monitor", "records", "viz", "about"];

/** 左侧导航与页头标题共用这一份定义（侧栏按顺序渲染，页头按当前项取标题）。 */
export const VIEWS = [
  { id: "chat", icon: "chat" },
  { id: "monitor", icon: "activity" },
  { id: "records", icon: "disk" },
  { id: "viz", icon: "cube" },
  { id: "about", icon: "info" },
];

// 界面字体三选一。默认腾讯体（见 public/tokens.css 的 @font-face 与 html[data-font] 规则）。
export const FONTS = ["tencent", "outfit", "system"];

export const app = reactive({
  tab: TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "chat",
  theme: document.documentElement.dataset.theme || "light",
  font: FONTS.includes(document.documentElement.dataset.font) ? document.documentElement.dataset.font : "tencent",
  health: { model: "strata", images: false, max_context: 0 },
  metrics: null,                 // GET /metrics（单台引擎：页面上那八张卡与请求表）
  mcp: { servers: [], tools: 0 },
  concurrency: null,             // GET /concurrency（代理侧：两条通道 + 全部在途请求）
  reqShowAll: false,             // 监控页：请求表显示全部（引擎自己的表，退回模式用）
  concView: store.get("concView", "aggregate"),   // 并发区块：聚合 / 分路
  needKey: false,                // 服务器要 key 而没给
  unreachable: false,            // 连续失败：连不上
  // 会话栏展开 / 收起。手机上**一律从收起开始**，不沿用桌面存下来的偏好 ——
  // 那边它是覆盖式抽屉，而桌面那份偏好很可能是「展开」，一开页就盖住正文。
  side: window.matchMedia("(max-width: 720px)").matches ? false : store.get("side", true),
});

export const settings = reactive({ ...DEFAULTS, ...store.get("sampling", {}) });

export function setTab(name) {
  if (name === "login") { auth.showLogin = true; return; }   // 登录页不进标签页体系
  auth.showLogin = false;
  app.tab = TABS.includes(name) ? name : "chat";
  const hash = app.tab === "chat" ? location.pathname : `#${app.tab}`;
  if (location.hash.slice(1) !== app.tab) history.replaceState(null, "", hash);
  if (app.tab === "monitor") loadMcp();
}

// ---- 主题
export function setTheme(t, save) {
  app.theme = t === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = app.theme;
  if (save) try { localStorage.setItem("strata.theme", app.theme); } catch (e) { /* ignore */ }
}
export const flipTheme = () => setTheme(app.theme === "dark" ? "light" : "dark", true);

// ---- 左侧栏
export function setSide(on) {
  app.side = !!on;
  store.set("side", app.side);
}

export function toggleSide() {
  setSide(!app.side);
}

/** 窄屏（手机）判断。手机上会话栏是覆盖式抽屉，行为跟桌面的窄轨不一样。 */
export const isNarrow = () => window.matchMedia("(max-width: 720px)").matches;

// ---- 界面字体
export function setFont(f) {
  app.font = FONTS.includes(f) ? f : "tencent";
  document.documentElement.dataset.font = app.font;
  store.set("font", app.font);
}
export function applySystemTheme() { setTheme(document.documentElement.dataset.theme || "light", false); }
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
  let saved = null;
  try { saved = localStorage.getItem("strata.theme"); } catch (err) { /* ignore */ }
  if (!saved) setTheme(e.matches ? "dark" : "light", false);
});

// ---- 引擎能力（模型名、是否支持图片）
export async function loadHealth() {
  try {
    app.health = await (await fetch("health")).json();
  } catch (e) {
    setTimeout(loadHealth, 2000);
  }
}

// ---- 引擎指标（八张卡 + 请求表 + 关于页）
// 交给引擎的那条通道由代理按路径哈希决定；代理的 /concurrency 里会给出是哪一条（metrics_lane）。
let metricsFailures = 0, keyWarned = false;
export async function pollMetrics() {
  try {
    const r = await fetch(app.reqShowAll ? "metrics?requests=all" : "metrics", { headers: headers() });
    if (r.status === 401) {
      app.needKey = true;
      // 401 现在有两个来源：没登录，或登录了但服务端没用 key —— 提示要把两条路都说清楚
      if (!keyWarned) {
        keyWarned = true;
        toast("warn", t("toast.nokey"), t("toast.nokey.sub"), 8000,
              { label: t("toast.nokey.go"), run: () => openLogin() });
      }
    } else if (r.ok) {
      app.metrics = await r.json();
      app.needKey = false; app.unreachable = false;
      metricsFailures = 0;
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (e) {
    if (++metricsFailures === 3) {
      app.unreachable = true;
      toast("error", "连不上服务", String(e.message || e), 6000);
    }
  }
}

// ---- 并发数据（代理侧；直连引擎时 404 → 保持 null，页面退回单引擎视图）
export async function pollConcurrency() {
  try {
    const r = await fetch("concurrency", { headers: headers() });
    app.concurrency = r.ok ? await r.json() : null;
  } catch (e) {
    app.concurrency = null;      // 直连引擎、或代理版本较旧：隐藏并发区块
  }
  pushConcSample(app.concurrency);
}

// 并发趋势的滚动窗口。代理只会告诉你「此刻是多少」，折线图要的是「刚才一直是多少」，
// 所以在这边每次轮询都留一个采样点。90 点 × 2 秒 ≈ 3 分钟，够看出趋势又不至于撑爆内存。
export const CONC_WINDOW = 90;
export const concHistory = reactive([]);      // reactive：折线图直接依赖它，别让重渲染靠别的字段带着走

function pushConcSample(c) {
  if (!c || !c.lanes) return;
  concHistory.push({
    t: Date.now(),
    lanes: c.lanes.map((l) => ({
      url: l.url, label: l.label, up: !!l.up,
      tok_s: (l.live || {}).tok_s == null ? null : (l.live || {}).tok_s,
      in_flight: l.in_flight || 0,
      state: (l.live || {}).state || "idle",
    })),
  });
  if (concHistory.length > CONC_WINDOW) concHistory.splice(0, concHistory.length - CONC_WINDOW);
}

// ---- MCP 服务
let mcpRetry = null;
export async function loadMcp() {
  try {
    const r = await fetch("mcp", { headers: headers() });
    if (!r.ok) return;
    app.mcp = await r.json();
  } catch (e) { return; /* 旧版服务器：没有 MCP */ }
  clearTimeout(mcpRetry);
  if ((app.mcp.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}

/** 引擎是否带实验性提速投影（INFO cvec=…）——「关于」与采样抽屉用它决定是否显示该开关。 */
export function projectionLoaded() {
  const c = app.metrics && app.metrics.engine ? app.metrics.engine.cvec : 0;
  return !!c && c !== "0";
}

let started = false;
export function startPolling() {
  if (started) return;
  started = true;
  loadHealth().then(loadMcp);
  pollMetrics().then(pollConcurrency);
  setInterval(pollMetrics, 1000);
  setInterval(pollConcurrency, 2000);
  setInterval(() => { if (app.tab === "monitor") loadMcp(); }, 10000);   // 服务状态变得慢：10 秒
}
