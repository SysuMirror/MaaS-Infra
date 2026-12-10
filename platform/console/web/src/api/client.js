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
  audit: (limit = 40) => request(`/api/infra/audit?limit=${limit}`),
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
};
