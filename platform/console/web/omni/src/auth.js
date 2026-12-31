/** Shared auth state for the MiniCPM-o Omni Lab (same-origin session cookie + API token). */
import { reactive } from "vue";

// Main site stores its API key in localStorage["strata.apikey"] (JSON string).
const TOKEN_KEY = "strata.apikey";

export const auth = reactive({
  loaded: false,
  checking: false,
  token: "",
  ssoUser: null,
  modalOpen: false,
  reason: "",
});

export function readStoredToken() {
  try {
    const raw = localStorage.getItem(TOKEN_KEY);
    if (!raw) return "";
    try {
      const parsed = JSON.parse(raw);
      return typeof parsed === "string" ? parsed.trim() : "";
    } catch {
      return raw.trim();
    }
  } catch {
    return "";
  }
}

export function writeStoredToken(token) {
  const t = String(token || "").trim();
  auth.token = t;
  try {
    if (t) localStorage.setItem(TOKEN_KEY, JSON.stringify(t));
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage may be unavailable */
  }
}

export async function refreshAuth() {
  auth.token = readStoredToken();
  auth.checking = true;
  try {
    const r = await fetch("/auth/me", { credentials: "same-origin", cache: "no-store" });
    if (r.ok) {
      const j = await r.json().catch(() => ({}));
      auth.ssoUser = j.user || null;
      if (auth.ssoUser) auth.reason = "";
    } else {
      auth.ssoUser = null;
    }
  } catch {
    auth.ssoUser = null;
  } finally {
    auth.loaded = true;
    auth.checking = false;
  }
}

export function onAuthRequired(reason = "") {
  auth.reason = reason || "对话接口需要登录（软工集市账号）或 API Token。";
  auth.modalOpen = true;
}

export function authHeaders() {
  return auth.token ? { Authorization: `Bearer ${auth.token}` } : {};
}

export function openAuthModal(reason = "") {
  auth.reason = reason;
  auth.modalOpen = true;
}

export function closeAuthModal() {
  auth.modalOpen = false;
}

export function authSummary() {
  if (auth.ssoUser?.name) return `已登录 · ${auth.ssoUser.name}`;
  if (auth.token) return "API Token 已设置";
  return "未登录";
}

export function authSignedIn() {
  return !!(auth.ssoUser || auth.token);
}

export function logoutSso() {
  window.location.href = "/auth/logout";
}
