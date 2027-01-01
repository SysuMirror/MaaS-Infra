import { reactive } from "vue";
import { infraApi, setUnauthorizedHandler } from "../api/client";

export const ROUTES = [
  { id: "overview", label: "总览" },
  { id: "gpu", label: "显卡" },
  { id: "infer", label: "推理" },
  { id: "tokens", label: "Token" },
  { id: "test", label: "测试" },
  { id: "services", label: "服务" },
  { id: "governance", label: "治理" },
  { id: "logs", label: "日志" },
];

const VALID_ROUTES = new Set(ROUTES.map((r) => r.id));
export const PUBLIC_ROUTES = new Set(["overview", "gpu", "infer", "tokens", "services"]);

function parseHash() {
  const h = (window.location.hash || "").replace(/^#\/?/, "").split("?")[0];
  return VALID_ROUTES.has(h) ? h : "overview";
}

export const store = reactive({
  booted: false,
  authenticated: false,
  isAdmin: false,
  role: "guest",
  loginModalOpen: false,
  me: null,
  route: parseHash(),
  theme: document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light",
  refreshMs: 3000,
  overview: null,
  timeseries: null,
  activeJob: null,
  jobs: [],
  jobOpen: false,
  agentOpen: false,
  selectedJobId: "",
  unreadDone: 0,
  flyingTask: null,
  bubbleCatchSeq: 0,
  whisperMsg: "",
  toastMsg: "",
  modal: { open: false, title: "", body: "", danger: false },
  requestDrawer: { open: false, loading: false, id: "", data: null, error: "" },
  logTargetSource: "",
  cmdOpen: false,
});

let pollTimer = null;
let jobTimer = null;
let toastTimer = null;
let whisperTimer = null;
let modalResolve = null;
let pollCount = 0;
let lastPointer = { x: window.innerWidth / 2, y: window.innerHeight / 2 };

window.addEventListener(
  "pointerdown",
  (e) => {
    lastPointer = { x: e.clientX, y: e.clientY };
  },
  { passive: true, capture: true }
);

export function navigate(routeId) {
  const target = VALID_ROUTES.has(routeId) ? routeId : "overview";
  if (!store.isAdmin && !PUBLIC_ROUTES.has(target)) {
    store.loginModalOpen = true;
    showToast("该页面仅管理员可用，请先登录");
    return;
  }
  store.route = target;
  if (window.location.hash !== `#/${target}`) {
    window.location.hash = `#/${target}`;
  }
}

export function jumpToLog(source) {
  store.logTargetSource = source;
  navigate("logs");
}

export async function openRequestDrawer(reqId) {
  if (!reqId || !store.isAdmin) return;
  store.requestDrawer.open = true;
  store.requestDrawer.loading = true;
  store.requestDrawer.id = reqId;
  store.requestDrawer.data = null;
  store.requestDrawer.error = "";
  const r = await infraApi.inferRequestDetail(reqId);
  store.requestDrawer.loading = false;
  if (r.ok && r.data) {
    store.requestDrawer.data = r.data;
  } else {
    store.requestDrawer.error = r.error || "未找到该请求记录";
  }
}

export function closeRequestDrawer() {
  store.requestDrawer.open = false;
}

window.addEventListener("hashchange", () => {
  const next = parseHash();
  if (!store.isAdmin && !PUBLIC_ROUTES.has(next)) {
    store.route = "overview";
    window.location.hash = "#/overview";
  } else {
    store.route = next;
  }
});

export function showToast(msg) {
  store.toastMsg = msg;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    store.toastMsg = "";
  }, 3000);
}

export function confirmAction(title, body, danger = false) {
  store.modal = { open: true, title, body, danger };
  return new Promise((res) => {
    modalResolve = res;
  });
}

export function resolveModal(ok) {
  store.modal.open = false;
  if (modalResolve) {
    const fn = modalResolve;
    modalResolve = null;
    fn(ok);
  }
}

export function toggleTheme() {
  const next = store.theme === "dark" ? "light" : "dark";
  store.theme = next;
  if (next === "dark") document.documentElement.setAttribute("data-theme", "dark");
  else document.documentElement.removeAttribute("data-theme");
  localStorage.setItem("sse_infra_theme", next);
}

export async function refreshJobs() {
  const r = await infraApi.jobs();
  if (r.ok && Array.isArray(r.data)) {
    store.jobs = r.data;
    if (!store.selectedJobId && r.data.length) {
      store.selectedJobId = r.data[0].id;
    }
  }
}

export async function refreshOverview() {
  const r = await infraApi.overview();
  if (r.ok) {
    store.overview = r.data;
    if (r.data.active_jobs?.length && !store.activeJob) {
      watchJob(r.data.active_jobs[0].id, { animate: false });
    }
  }
}

export async function refreshTimeseries() {
  const r = await infraApi.timeseries();
  if (r.ok) store.timeseries = r.data;
}

export async function refreshAll() {
  await Promise.all([refreshOverview(), refreshTimeseries()]);
}

export function setRefreshInterval(ms) {
  store.refreshMs = ms;
  clearInterval(pollTimer);
  if (ms > 0 && store.authenticated) {
    pollTimer = setInterval(async () => {
      pollCount++;
      await refreshOverview();
      if (["overview", "gpu", "infer"].includes(store.route) || pollCount % 2 === 0) {
        await refreshTimeseries();
      }
    }, ms);
  }
}

function upsertJob(j) {
  if (!j || !j.id) return;
  const idx = store.jobs.findIndex((x) => x.id === j.id);
  if (idx >= 0) store.jobs.splice(idx, 1, j);
  else store.jobs.unshift(j);
  if (store.jobs.length > 20) store.jobs.length = 20;
}

export function setWhisper(msg, autoClearMs = 0) {
  store.whisperMsg = msg;
  clearTimeout(whisperTimer);
  if (autoClearMs > 0) {
    whisperTimer = setTimeout(() => {
      store.whisperMsg = "";
    }, autoClearMs);
  }
}

export function toggleJobCenter(forceState = null) {
  const next = forceState === null ? !store.jobOpen : !!forceState;
  store.jobOpen = next;
  if (next) {
    store.agentOpen = false;
    store.unreadDone = 0;
    refreshJobs();
  }
}

export function toggleAgentCenter(forceState = null) {
  const next = forceState === null ? !store.agentOpen : !!forceState;
  store.agentOpen = next;
  if (next) {
    store.jobOpen = false;
  }
}

export function watchJob(jobId, opts = {}) {
  const animate = opts.animate !== false;
  store.selectedJobId = jobId;
  clearInterval(jobTimer);

  if (animate) {
    store.flyingTask = {
      id: `${jobId}-${Date.now()}`,
      label: opts.label || "任务已投递",
      fromX: lastPointer.x,
      fromY: lastPointer.y,
    };
  }

  let wasRunning = true;
  const tick = async () => {
    const r = await infraApi.job(jobId);
    if (!r.ok || !r.data) return;
    const j = r.data;
    store.activeJob = j;
    upsertJob(j);
    const shortLabel = (j.label || j.kind || "任务").replace(/^Diagnostic:\s*/i, "");
    if (j.state === "running") {
      setWhisper(`${shortLabel} · 运行中…`, 0);
    } else {
      clearInterval(jobTimer);
      const sec = j.duration_ms != null ? ` ${(j.duration_ms / 1000).toFixed(1)}s` : "";
      setWhisper(j.state === "succeeded" ? `✓ ${shortLabel}${sec}` : `✕ ${shortLabel} 失败`, 4500);
      if (wasRunning && !store.jobOpen) {
        store.unreadDone += 1;
        store.bubbleCatchSeq += 1;
      }
      wasRunning = false;
      refreshAll();
    }
  };
  tick();
  jobTimer = setInterval(tick, 900);
}

export async function bootAuth() {
  setUnauthorizedHandler(() => {
    if (store.isAdmin) {
      store.isAdmin = false;
      store.role = "guest";
      store.agentOpen = false;
      store.jobOpen = false;
    }
  });
  const r = await infraApi.me();
  store.me = r;
  store.isAdmin = !!(r.is_admin ?? r.authenticated);
  store.role = r.role || (store.isAdmin ? "admin" : "guest");
  store.authenticated = true; // Guests enter read-only showcase directly
  if (store.isAdmin) store.loginModalOpen = false;
  if (!store.isAdmin && !PUBLIC_ROUTES.has(store.route)) {
    store.route = "overview";
    window.location.hash = "#/overview";
  }
  store.booted = true;
  const tasks = [refreshAll()];
  if (store.isAdmin) tasks.push(refreshJobs());
  await Promise.all(tasks);
  setRefreshInterval(store.refreshMs);
}

export async function logout() {
  await infraApi.logout();
  store.isAdmin = false;
  store.role = "guest";
  store.agentOpen = false;
  store.jobOpen = false;
  store.me = await infraApi.me();
  if (!PUBLIC_ROUTES.has(store.route)) {
    store.route = "overview";
    window.location.hash = "#/overview";
  }
  await refreshAll();
  showToast("已切换为只读浏览模式");
}

export function fmtNum(n) {
  const v = Number(n || 0);
  if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return String(Math.round(v));
}

export function fmtMs(ms) {
  if (ms == null || Number.isNaN(Number(ms))) return "-";
  const v = Number(ms);
  return v >= 1000 ? `${(v / 1000).toFixed(2)}s` : `${v.toFixed(0)}ms`;
}
