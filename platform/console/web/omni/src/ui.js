import { reactive } from "vue";

export const toastState = reactive({ msg: "", kind: "info", visible: false });
export const lightboxState = reactive({ open: false, src: "" });

let toastTimer = null;
export function showToast(msg, kind = "info", ms = 3200) {
  toastState.msg = String(msg || "");
  toastState.kind = kind;
  toastState.visible = true;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastState.visible = false;
  }, ms);
}

export function openLightbox(src) {
  if (!src) return;
  lightboxState.src = src;
  lightboxState.open = true;
}
export function closeLightbox() {
  lightboxState.open = false;
}

export function fmtMs(ms) {
  if (ms == null || Number.isNaN(Number(ms))) return "-";
  const v = Number(ms);
  return v >= 1000 ? `${(v / 1000).toFixed(2)}s` : `${v.toFixed(0)}ms`;
}

export function fmtNum(n) {
  const v = Number(n || 0);
  if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1) + "K";
  return String(Math.round(v));
}
