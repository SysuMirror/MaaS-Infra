/** Typed HTTP client for /api/infra/* endpoints. */

let onUnauthorized = null;
export function setUnauthorizedHandler(fn) {
  onUnauthorized = fn;
}

async function request(path, opts = {}) {
  const res = await fetch(path, {
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json().catch(() => ({ ok: false, error: "Invalid JSON" }));
  if (res.status === 401 && path !== "/api/infra/login" && onUnauthorized) {
    onUnauthorized();
  }
  return { status: res.status, ...data };
}

export const infraApi = {
  me: () => request("/api/infra/me"),
  login: (token, bind_sso) =>
    request("/api/infra/login", { method: "POST", body: JSON.stringify({ token, bind_sso }) }),
  logout: () => request("/api/infra/logout", { method: "POST", body: "{}" }),
  overview: () => request("/api/infra/overview"),
  timeseries: () => request("/api/infra/timeseries"),
  inferAnalytics: (range = "24h") => request(`/api/infra/infer/analytics?range=${encodeURIComponent(range)}`),
  tokens: ({ period = "", from = "", to = "", model = "" } = {}) => {
    const qs = new URLSearchParams();
    if (period) qs.set("period", period);
    if (from) qs.set("from", from);
    if (to) qs.set("to", to);
    if (model) qs.set("model", model);
    const q = qs.toString();
    return request(`/api/infra/tokens${q ? "?" + q : ""}`);
  },
  inferRequests: ({ q = "", model = "", errors_only = false, limit = 40, offset = 0 } = {}) =>
    request(
      `/api/infra/infer/requests?q=${encodeURIComponent(q)}&model=${encodeURIComponent(model)}&errors_only=${
        errors_only ? "1" : "0"
      }&limit=${limit}&offset=${offset}`
    ),
  inferRequestDetail: (id) => request(`/api/infra/infer/requests/${encodeURIComponent(id)}`),
  routing: () => request("/api/infra/routing"),
  storage: (force = false) => request(`/api/infra/storage?force=${force ? "1" : "0"}`),
  releases: () => request("/api/infra/releases"),
  config: () => request("/api/infra/config"),
  admins: () => request("/api/infra/admins"),
  addAdmin: (sub, name) =>
    request("/api/infra/admins", { method: "POST", body: JSON.stringify({ sub, name }) }),
  removeAdmin: (sub) =>
    request("/api/infra/admins/remove", { method: "POST", body: JSON.stringify({ sub }) }),
  logs: (source, lines, q) =>
    request(`/api/infra/logs?source=${encodeURIComponent(source)}&lines=${lines}&q=${encodeURIComponent(q || "")}`),
  logDownloadUrl: (source, lines, q) =>
    `/api/infra/logs/download?source=${encodeURIComponent(source)}&lines=${lines}&q=${encodeURIComponent(q || "")}`,
  benchmarks: () => request("/api/infra/benchmarks"),
  readBenchmark: (name) => request(`/api/infra/benchmarks/${encodeURIComponent(name)}`),
  audit: (limit = 50) => request(`/api/infra/audit?limit=${limit}`),
  jobs: () => request("/api/infra/jobs"),
  job: (id) => request(`/api/infra/jobs/${encodeURIComponent(id)}`),
  setLlmGpus: (gpus, dry_run = false) =>
    request("/api/infra/gpu/llm", { method: "POST", body: JSON.stringify({ gpus, dry_run }) }),
  setFaceGpu: (gpu, dry_run = false) =>
    request("/api/infra/gpu/face", { method: "POST", body: JSON.stringify({ gpu, dry_run }) }),
  releaseGpu: (gpu, face_fallback = "cpu", dry_run = false) =>
    request("/api/infra/gpu/release", { method: "POST", body: JSON.stringify({ gpu, face_fallback, dry_run }) }),
  serviceAction: (name, action) =>
    request("/api/infra/service", { method: "POST", body: JSON.stringify({ name, action }) }),
  llmPower: (action) => request(`/api/infra/llm/${action}`, { method: "POST", body: "{}" }),
  switchRelease: (version, dry_run = false) =>
    request("/api/infra/release/switch", { method: "POST", body: JSON.stringify({ version, dry_run }) }),
  updateEnv: (updates, dry_run = true) =>
    request("/api/infra/config/env", { method: "POST", body: JSON.stringify({ updates, dry_run }) }),
  updateGatewayGov: (payload) =>
    request("/api/infra/governance/gateway", { method: "POST", body: JSON.stringify(payload) }),
  cleanup: (target) =>
    request("/api/infra/governance/cleanup", { method: "POST", body: JSON.stringify({ target }) }),
  saveAlertThresholds: (thresholds) =>
    request("/api/infra/alerts/thresholds", { method: "POST", body: JSON.stringify({ thresholds }) }),
  runDiag: (kind) => request("/api/infra/diag", { method: "POST", body: JSON.stringify({ kind }) }),
  testPresets: () => request("/api/infra/test/presets"),
  testRuns: (limit = 20) => request(`/api/infra/test/runs?limit=${limit}`),
  testRun: (id) => request(`/api/infra/test/runs/${encodeURIComponent(id)}`),
  testStart: (payload) => request("/api/infra/test/runs", { method: "POST", body: JSON.stringify(payload) }),
  testCancel: (id) =>
    request(`/api/infra/test/runs/${encodeURIComponent(id)}/cancel`, { method: "POST", body: "{}" }),
  agentHealth: () => request("/api/infra/agent/health"),
  agentSessions: () => request("/api/infra/agent/sessions"),
  agentCreateSession: (payload = {}) =>
    request("/api/infra/agent/sessions", { method: "POST", body: JSON.stringify(payload) }),
  agentGetSession: (id) => request(`/api/infra/agent/sessions/${encodeURIComponent(id)}`),
  agentDeleteSession: (id) => request(`/api/infra/agent/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }),
  agentAbort: (id) => request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/abort`, { method: "POST", body: "{}" }),
  agentSteer: (id, message, attachments = []) =>
    request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/steer`, { method: "POST", body: JSON.stringify({ message, attachments }) }),
  agentQueue: (id, message, mode = "followup", attachments = []) =>
    request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/queue`, {
      method: "POST",
      body: JSON.stringify({ message, mode, attachments }),
    }),
  agentPromoteQueue: (id, qid) =>
    request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/queue/promote`, {
      method: "POST",
      body: JSON.stringify({ id: qid }),
    }),
  agentRemoveQueue: (id, qid) =>
    request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/queue/${encodeURIComponent(qid)}`, {
      method: "DELETE",
    }),
  agentClearQueue: (id) =>
    request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/queue/clear`, {
      method: "POST",
      body: "{}",
    }),
  agentCompact: (id) =>
    request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/compact`, {
      method: "POST",
      body: "{}",
    }),
  agentRename: (id, title) =>
    request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/rename`, {
      method: "POST",
      body: JSON.stringify({ title }),
    }),
  agentConfirm: (id, confirm_id, approved) =>
    request(`/api/infra/agent/sessions/${encodeURIComponent(id)}/confirm`, {
      method: "POST",
      body: JSON.stringify({ confirm_id, approved }),
    }),
};
