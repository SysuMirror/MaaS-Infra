import { reactive } from "vue";
import { infraApi, setUnauthorizedHandler } from "../api/client";

export const ROUTES = [
  { id: "overview", label: "总览" },
  { id: "gpu", label: "显卡" },
  { id: "infer", label: "推理" },
  { id: "playground", label: "调试" },
  { id: "services", label: "服务" },
  { id: "governance", label: "治理" },
  { id: "logs", label: "日志" },
];

const VALID_ROUTES = new Set(ROUTES.map((r) => r.id));

function parseHash() {
  const h = (window.location.hash || "").replace(/^#\/?/, "").split("?")[0];
  return VALID_ROUTES.has(h) ? h : "overview";
}

export const store = reactive({
  booted: false,
  authenticated: false,
  me: null,
  route: parseHash(),
  theme: document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light",
  refreshMs: 3000,
  overview: null,
  timeseries: null,
  activeJob: null,
  jobHidden: false,
  toastMsg: "",
  modal: { open: false, title: "", body: "", danger: false },
  requestDrawer: { open: false, loading: false, id: "", data: null, error: "" },
  logTargetSource: "",
  cmdOpen: false,
});

let pollTimer = null;
let jobTimer = null;
let toastTimer = null;
let modalResolve = null;
let pollCount = 0;

export function navigate(routeId) {
  const target = VALID_ROUTES.has(routeId) ? routeId : "overview";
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
  if (!reqId) return;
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
  store.route = parseHash();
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

export async function refreshOverview() {
  const r = await infraApi.overview();
  if (r.ok) {
    store.overview = r.data;
    if (r.data.active_jobs?.length && !store.activeJob) {
      watchJob(r.data.active_jobs[0].id);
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

export function watchJob(jobId) {
  store.jobHidden = false;
  clearInterval(jobTimer);
  const tick = async () => {
    const r = await infraApi.job(jobId);
    if (!r.ok) return;
    store.activeJob = r.data;
    if (r.data.state !== "running") {
      clearInterval(jobTimer);
      refreshAll();
    }
  };
  tick();
  jobTimer = setInterval(tick, 1000);
}

export async function bootAuth() {
  setUnauthorizedHandler(() => {
    store.authenticated = false;
    clearInterval(pollTimer);
  });
  const r = await infraApi.me();
  store.me = r;
  store.authenticated = !!r.authenticated;
  store.booted = true;
  if (store.authenticated) {
    await refreshAll();
    setRefreshInterval(store.refreshMs);
  }
}

export async function logout() {
  await infraApi.logout();
  clearInterval(pollTimer);
  store.authenticated = false;
  store.me = await infraApi.me();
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
