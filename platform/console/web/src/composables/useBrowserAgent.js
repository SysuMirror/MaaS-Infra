/**
 * In-page Browser-Use (Semantic DOM Bridge) runtime for /infra Console.
 * Drives the simulated Bézier cursor, viewport takeover aura, element focus ring,
 * smart dock auto-dodge, DOM semantic distiller, Vue-3-safe form/select/datepicker interaction,
 * RBAC guard, and instant Esc handover.
 */
import { nextTick, reactive } from "vue";
import { navigate, PUBLIC_ROUTES, ROUTES, showToast, store } from "../stores/console";

export const browserAgent = reactive({
  active: false,
  mood: "working", // working | confirm | success
  statusText: "运维Agent 正在操作页面…",
  sessionId: "",
  stepCount: 0,
  dockDodge: false, // auto-yields .agent-panel when target is occluded or on mobile
  confirmLeft: false, // shifts confirm panel to left side on desktop when target is on right half
  cursor: {
    visible: false,
    x: typeof window !== "undefined" ? Math.round(window.innerWidth * 0.42) : 480,
    y: typeof window !== "undefined" ? Math.round(window.innerHeight * 0.48) : 360,
    clicking: false,
    typing: false,
  },
  highlight: {
    visible: false,
    top: 0,
    left: 0,
    width: 0,
    height: 0,
    label: "",
    note: "",
    risk: "read",
  },
  ripple: {
    seq: 0,
    x: 0,
    y: 0,
  },
});

const HIGH_RISK_RE = /(重启|停止|释放|清理|删除|退出管理员|切换显卡|切换版本|下线|清空|强杀|restart|stop|release|cleanup|delete)/i;
const WRITE_RISK_RE = /(保存|提交|应用|执行|发布|新建|修改|确认|登录|save|apply|submit)/i;
const READ_FILTER_RE = /(时期|周期|压测|报告|起始|结束|日期|刷新|日志|时间|模型|范围|来源|筛选|过滤|排序|状态|全部|filter|range|source|period|model|bench|date|3s|5s|15s|暂停)/i;
const ROUTE_LABELS = Object.fromEntries(ROUTES.map((r) => [r.id, r.label]));

let refMap = new Map();
let runToken = 0;
let activeHighlightEl = null;
let keyListenerBound = false;

function sleep(ms, token) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => {
      if (token !== undefined && token !== runToken) reject(new Error("ABORTED_BY_USER"));
      else resolve();
    }, ms);
    if (token !== undefined && token !== runToken) {
      clearTimeout(t);
      reject(new Error("ABORTED_BY_USER"));
    }
  });
}

function isInsideExcluded(el) {
  if (!el || !el.closest) return true;
  return !!(
    el.closest("#agent-dock-root") ||
    el.closest(".agent-dock") ||
    el.closest(".agent-panel") ||
    el.closest(".agent-orb") ||
    el.closest(".ap-lightbox") ||
    el.closest(".ops-agent-dock") ||
    el.closest(".ap-panel") ||
    el.closest(".fab-stack") ||
    el.closest(".agent-overlay-root") ||
    el.closest(".toast") ||
    el.closest(".mobile-menu-mask")
  );
}

function isVisible(el) {
  if (!el || !el.isConnected) return false;
  if (el.classList?.contains("sr-only")) return false;
  const style = window.getComputedStyle(el);
  if (style.display === "none" || style.visibility === "hidden" || Number(style.opacity) === 0) return false;
  const r = el.getBoundingClientRect();
  return r.width >= 4 && r.height >= 4;
}

function extractLabel(el) {
  const aria = (el.getAttribute("aria-label") || el.getAttribute("title") || "").trim();
  const placeholder = (el.getAttribute("placeholder") || "").trim();
  const rawText = (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();
  const label = (aria || rawText || placeholder || el.getAttribute("name") || "").slice(0, 64);
  return label;
}

function extractCurrentValue(el, kind) {
  if (kind === "input") return String(el.value ?? "").slice(0, 48);
  if (kind === "datepicker") return String(el.getAttribute("data-value") || "").slice(0, 24);
  if (kind === "select") {
    if (el.tagName.toLowerCase() === "select") {
      return (el.options?.[el.selectedIndex]?.text || el.value || "").trim().slice(0, 48);
    }
    const valNode = el.querySelector(".g-select-val");
    return (valNode?.innerText || el.innerText || "").replace(/\s+/g, " ").trim().slice(0, 48);
  }
  return "";
}

function classifyRisk(el, label, kind) {
  const explicit = el.dataset?.uiRisk;
  if (explicit === "read" || explicit === "write" || explicit === "high") return explicit;
  // Filter reset buttons (e.g. TokensView toolbar reset) are read-only view resets, not destructive ops
  if (el.getAttribute("data-testid") === "tokens-reset") return "read";
  if (el.classList?.contains("danger") || HIGH_RISK_RE.test(label)) return "high";
  if (kind === "datepicker") return "read";
  if (kind === "input") {
    const type = (el.getAttribute("type") || "text").toLowerCase();
    const isSearch =
      type === "search" ||
      /搜索|筛选|过滤|查找|search|filter|关键词|q/i.test(label + " " + (el.getAttribute("placeholder") || ""));
    return isSearch ? "read" : "write";
  }
  if (kind === "select") {
    const curVal = extractCurrentValue(el, kind);
    const isFilter = READ_FILTER_RE.test(label + " " + curVal) || !el.closest(".field");
    return isFilter ? "read" : "write";
  }
  if (WRITE_RISK_RE.test(label)) return "write";
  return "read";
}

function elementKind(el) {
  const tag = el.tagName.toLowerCase();
  if (tag === "input" || tag === "textarea") return "input";
  if (el.classList.contains("g-date-btn")) return "datepicker";
  if (tag === "select" || el.classList.contains("g-select") || el.getAttribute("role") === "combobox") return "select";
  if (
    el.classList.contains("nav-btn") ||
    el.classList.contains("mtab") ||
    el.classList.contains("vnav-item") ||
    el.getAttribute("role") === "tab"
  ) {
    return "tab";
  }
  if (el.getAttribute("role") === "switch") return "switch";
  if (tag === "a") return "link";
  if (tag === "button" || el.getAttribute("role") === "button" || el.getAttribute("role") === "radio") return "button";
  return "section";
}

function getSafeCursorSpawn() {
  if (typeof window === "undefined") return { x: 480, y: 360 };
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const panel = document.querySelector(".agent-panel");
  if (panel && vw > 820) {
    const pr = panel.getBoundingClientRect();
    const safeRight = Math.max(180, pr.left - 48);
    return { x: Math.round(safeRight * 0.55), y: Math.round(vh * 0.42) };
  }
  return { x: Math.round(vw * 0.5), y: Math.round(vh * 0.35) };
}

function updateDockDodgeForRect(rect) {
  if (typeof window === "undefined") return;
  if (browserAgent.mood === "confirm") {
    browserAgent.dockDodge = false;
    return;
  }
  const vw = window.innerWidth;
  if (vw <= 820) {
    // On mobile, .agent-panel covers the viewport; always yield while executing UI steps
    browserAgent.dockDodge = true;
    return;
  }
  const panel = document.querySelector(".agent-panel");
  if (!panel || !rect) {
    browserAgent.dockDodge = false;
    return;
  }
  // Compute un-dodged desktop panel left edge (right: 86px + width)
  const panelWidth = panel.offsetWidth || 490;
  const unDodgedLeft = vw - 86 - panelWidth;
  const unDodgedTop = window.innerHeight - 22 - (panel.offsetHeight || 690);
  const overlapsX = rect.right > unDodgedLeft - 14;
  const overlapsY = rect.bottom > unDodgedTop - 14;
  browserAgent.dockDodge = overlapsX && overlapsY;
}

export function setDockDodge(val) {
  browserAgent.dockDodge = !!val;
}

function syncHighlightRect() {
  if (!browserAgent.highlight.visible || !activeHighlightEl || !activeHighlightEl.isConnected) return;
  const r = activeHighlightEl.getBoundingClientRect();
  browserAgent.highlight.top = Math.max(4, Math.round(r.top - 4));
  browserAgent.highlight.left = Math.max(4, Math.round(r.left - 4));
  browserAgent.highlight.width = Math.round(r.width + 8);
  browserAgent.highlight.height = Math.round(r.height + 8);
}

function setHighlight(el, { label = "", note = "", risk = "read" } = {}) {
  if (!el || !el.isConnected) {
    activeHighlightEl = null;
    browserAgent.highlight.visible = false;
    return;
  }
  activeHighlightEl = el;
  const r = el.getBoundingClientRect();
  browserAgent.highlight.top = Math.max(4, Math.round(r.top - 4));
  browserAgent.highlight.left = Math.max(4, Math.round(r.left - 4));
  browserAgent.highlight.width = Math.round(r.width + 8);
  browserAgent.highlight.height = Math.round(r.height + 8);
  browserAgent.highlight.label = label;
  browserAgent.highlight.note = note;
  browserAgent.highlight.risk = risk;
  browserAgent.highlight.visible = true;
}

export function clearHighlight() {
  activeHighlightEl = null;
  browserAgent.highlight.visible = false;
  if (browserAgent.mood === "confirm") browserAgent.mood = "working";
}

function ensureKeyListener() {
  if (keyListenerBound || typeof window === "undefined") return;
  keyListenerBound = true;
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && browserAgent.active) {
      e.preventDefault();
      userTakeover();
    }
  });
  window.addEventListener("scroll", syncHighlightRect, { passive: true, capture: true });
  window.addEventListener("resize", syncHighlightRect, { passive: true });
}

export function setTakeoverState(active, opts = {}) {
  ensureKeyListener();
  if (active) {
    browserAgent.active = true;
    browserAgent.mood = opts.mood || "working";
    if (opts.sessionId) browserAgent.sessionId = opts.sessionId;
    if (opts.statusText) browserAgent.statusText = opts.statusText;
    if (typeof window !== "undefined" && window.innerWidth <= 820 && browserAgent.mood !== "confirm") {
      browserAgent.dockDodge = true;
    }
    if (!browserAgent.cursor.visible) {
      const sp = getSafeCursorSpawn();
      browserAgent.cursor.x = sp.x;
      browserAgent.cursor.y = sp.y;
      browserAgent.cursor.visible = true;
    }
  } else {
    runToken += 1;
    browserAgent.active = false;
    browserAgent.mood = "working";
    browserAgent.dockDodge = false;
    browserAgent.confirmLeft = false;
    browserAgent.stepCount = 0;
    browserAgent.cursor.visible = false;
    browserAgent.cursor.clicking = false;
    browserAgent.cursor.typing = false;
    clearHighlight();
  }
}

export async function userTakeover() {
  const sid = browserAgent.sessionId;
  setTakeoverState(false);
  showToast("已接管页面控制权");
  if (sid) {
    try {
      await fetch(`/api/infra/agent/sessions/${encodeURIComponent(sid)}/ui-takeover`, {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
    } catch {}
  }
}

async function glideCursorTo(tx, ty, token) {
  const sx = browserAgent.cursor.x;
  const sy = browserAgent.cursor.y;
  const dx = tx - sx;
  const dy = ty - sy;
  const dist = Math.hypot(dx, dy);
  browserAgent.cursor.visible = true;
  if (dist < 6) {
    browserAgent.cursor.x = Math.round(tx);
    browserAgent.cursor.y = Math.round(ty);
    return;
  }
  const duration = Math.min(480, Math.max(220, Math.round(dist * 0.5)));
  const bend = Math.min(56, dist * 0.13) * (dx >= 0 ? -1 : 1);
  const cx = (sx + tx) / 2 - (dy / dist) * bend;
  const cy = (sy + ty) / 2 + (dx / dist) * bend;
  const t0 = performance.now();

  await new Promise((resolve, reject) => {
    const step = (now) => {
      if (token !== runToken) return reject(new Error("ABORTED_BY_USER"));
      const raw = Math.min(1, (now - t0) / duration);
      const p = 1 - Math.pow(1 - raw, 5);
      const u = 1 - p;
      browserAgent.cursor.x = Math.round(u * u * sx + 2 * u * p * cx + p * p * tx);
      browserAgent.cursor.y = Math.round(u * u * sy + 2 * u * p * cy + p * p * ty);
      if (raw < 1) requestAnimationFrame(step);
      else resolve();
    };
    requestAnimationFrame(step);
  });
}

async function focusAndGlideToElement(el, token, { label = "", note = "", risk = "read", hoverOnly = false } = {}) {
  const r0 = el.getBoundingClientRect();
  const inView = r0.top >= 76 && r0.bottom <= window.innerHeight - 64 && r0.left >= 12 && r0.right <= window.innerWidth - 12;
  if (!inView) {
    el.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
    await sleep(320, token);
  }
  const r = el.getBoundingClientRect();
  updateDockDodgeForRect(r);
  const tx = hoverOnly ? Math.min(window.innerWidth - 110, Math.max(24, r.right - 22)) : Math.min(window.innerWidth - 28, r.left + r.width * 0.5);
  const ty = hoverOnly ? Math.min(window.innerHeight - 54, Math.max(24, r.bottom - 16)) : Math.min(window.innerHeight - 28, r.top + r.height * 0.5);
  await glideCursorTo(tx, ty, token);
  setHighlight(el, { label, note, risk });
  return { x: tx, y: ty, rect: r };
}

function triggerClickVisual(x, y) {
  browserAgent.cursor.clicking = true;
  browserAgent.ripple.x = Math.round(x);
  browserAgent.ripple.y = Math.round(y);
  browserAgent.ripple.seq += 1;
  setTimeout(() => {
    browserAgent.cursor.clicking = false;
  }, 190);
}

function setVueInputValue(el, value, dataChar = "") {
  const proto = el.tagName.toLowerCase() === "textarea" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
  if (setter) setter.call(el, value);
  else el.value = value;
  try {
    el.dispatchEvent(new InputEvent("input", { bubbles: true, cancelable: true, data: dataChar, inputType: "insertText" }));
  } catch {
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }
}

async function waitForPageSettled(token, maxMs = 5000) {
  const t0 = performance.now();
  await nextTick();
  await sleep(220, token);
  while (performance.now() - t0 < maxMs) {
    const loadingEl = document.querySelector("main [data-loading='true'], main [aria-busy='true']");
    if (!loadingEl) break;
    await sleep(180, token);
  }
}

/** Distill the live /infra DOM into a compact, high-signal semantic snapshot (~350-750 tokens). */
export function capturePageSnapshot(includeSummary = true) {
  refMap = new Map();
  let seq = 1;
  const lines = [];

  const routeLabel = ROUTE_LABELS[store.route] || store.route;
  const isBusy = !!document.querySelector("main [data-loading='true']");
  lines.push(
    `Page: /infra#/${store.route} (${routeLabel}) | Role: ${store.isAdmin ? "admin" : "guest"} | Theme: ${store.theme}${isBusy ? " | Loading: true" : ""}`
  );

  if (includeSummary && store.overview) {
    const ov = store.overview;
    const gpus = (ov.gpus || [])
      .map((g) => {
        const used = g.mem_used_mib ?? g.memory_used_mib ?? 0;
        const tot = g.mem_total_mib ?? g.memory_total_mib ?? 0;
        const freeG = tot > 0 ? Math.max(0, (tot - used) / 1024).toFixed(1) : "?";
        return `GPU${g.index}:${g.util_pct ?? g.utilization_pct ?? 0}% (${freeG}G free)`;
      })
      .join(", ");
    const llm = ov.llm_live || {};
    const alerts = ov.alert_summary?.alerts || [];
    const kpiParts = [];
    if (gpus) kpiParts.push(gpus);
    if (llm.reachable != null) kpiParts.push(`LLM:${llm.reachable ? "online" : "offline"}`);
    if (alerts.length) kpiParts.push(`Alerts:${alerts.length}`);
    if (kpiParts.length) lines.push(`Summary: ${kpiParts.join(" | ")}`);
  }

  // Distill current view's machine-readable chart summaries & key visible metrics
  if (includeSummary) {
    const dataLines = [];
    const hero = document.querySelector("[data-testid='tokens-hero']");
    if (hero) {
      const txt = (hero.innerText || "").replace(/\s+/g, " ").trim().slice(0, 180);
      if (txt) dataLines.push(`Hero: ${txt}`);
    }
    const charts = [...document.querySelectorAll("main [data-chart-summary]")];
    for (const c of charts.slice(0, 6)) {
      if (isInsideExcluded(c) || !isVisible(c)) continue;
      const card = c.closest(".card, section");
      const title = card ? extractLabel(card.querySelector("h2,h3") || card).slice(0, 28) : "";
      const sum = (c.getAttribute("data-chart-summary") || "").slice(0, 130);
      if (sum) dataLines.push(title ? `${title}: ${sum}` : sum);
    }
    if (dataLines.length) {
      lines.push("PageData:");
      lines.push(dataLines.join("\n"));
    }
  }

  // Interactive controls (strictly excluding OpsAgentDock & overlays!)
  const interactiveSel = [
    "button",
    "a[href]",
    "input",
    "textarea",
    "select",
    "[role=tab]",
    "[role=radio]",
    "[role=button]",
    "[role=switch]",
    "[role=combobox]",
    ".g-select",
    ".g-seg-btn",
    ".g-select-opt",
  ].join(",");

  const seen = new Set();
  const elemLines = [];
  for (const el of document.querySelectorAll(interactiveSel)) {
    if (seq > 64) break;
    if (seen.has(el) || isInsideExcluded(el) || !isVisible(el)) continue;
    if (el.disabled) continue;
    const label = extractLabel(el);
    if (!label) continue;
    seen.add(el);
    const kind = elementKind(el);
    const risk = classifyRisk(el, label, kind);
    const curVal = extractCurrentValue(el, kind);
    const testid = el.getAttribute("data-testid") || "";
    const refId = `e${seq++}`;
    refMap.set(refId, { el, label, kind, risk, curVal, testid });

    const flags = [];
    if (
      el.classList.contains("active") ||
      el.classList.contains("on") ||
      el.getAttribute("aria-current") === "page" ||
      el.getAttribute("aria-selected") === "true" ||
      el.getAttribute("aria-checked") === "true" ||
      el.getAttribute("aria-pressed") === "true"
    ) {
      flags.push("active");
    }
    if (el.getAttribute("aria-expanded") === "true") flags.push("expanded");
    if (curVal && curVal.toLowerCase() !== label.toLowerCase()) flags.push(`val="${curVal}"`);
    if (risk !== "read") flags.push(`risk=${risk}`);
    const flagStr = flags.length ? ` (${flags.join(", ")})` : "";
    elemLines.push(`[${refId}] ${kind} "${label}"${flagStr}`);
  }

  // Sections / cards for highlight & guided tours (deduplicated: prefer whole card/section, never duplicate inner h2!)
  const sectionSel = "main .card, main .squircle, main section[aria-label], main .gpu-card, main .topo-card";
  const secLines = [];
  const seenHeadings = new Set();
  for (const el of document.querySelectorAll(sectionSel)) {
    if (seq > 82 || secLines.length >= 16) break;
    if (seen.has(el) || isInsideExcluded(el) || !isVisible(el)) continue;
    // Skip container sections that just wrap multiple .card children
    if (el.tagName === "SECTION" && !el.classList.contains("card") && !el.classList.contains("squircle") && el.querySelector(".card")) {
      continue;
    }
    const headEl = el.querySelector("h1,h2,h3,.card-title,.panel-title,.kpi-label,.gpu-title,.tk-eyebrow,.tk-tb-title");
    const heading = (headEl ? extractLabel(headEl) : (el.getAttribute("aria-label") || "")).trim();
    if (!heading || heading.length < 2 || seenHeadings.has(heading)) continue;
    seen.add(el);
    seenHeadings.add(heading);
    const refId = `e${seq++}`;
    refMap.set(refId, { el, label: heading, kind: "section", risk: "read", curVal: "", testid: el.getAttribute("data-testid") || "" });
    secLines.push(`[${refId}] section "${heading}"`);
  }

  lines.push("Interactive:");
  lines.push(elemLines.length ? elemLines.join("\n") : "(none)");
  if (secLines.length) {
    lines.push("Sections:");
    lines.push(secLines.join("\n"));
  }
  return lines.join("\n");
}

function resolveTarget(refId, label, { preferSection = false } = {}) {
  const needle = String(label || "").trim().toLowerCase();
  if (refId && refMap.has(refId)) {
    const hit = refMap.get(refId);
    if (hit?.el?.isConnected && isVisible(hit.el)) {
      // Safety check: if caller also provided label and refId drifted to a totally unrelated element, prefer label match
      if (!needle || hit.label.toLowerCase().includes(needle) || needle.includes(hit.label.toLowerCase()) || (hit.curVal || "").toLowerCase().includes(needle)) {
        return { ...hit, refId };
      }
    }
  }
  // Refresh map once if stale
  capturePageSnapshot(false);
  if (refId && refMap.has(refId)) {
    const hit = refMap.get(refId);
    if (hit?.el?.isConnected && isVisible(hit.el)) {
      if (!needle || hit.label.toLowerCase().includes(needle) || needle.includes(hit.label.toLowerCase()) || (hit.curVal || "").toLowerCase().includes(needle)) {
        return { ...hit, refId };
      }
    }
  }
  if (!needle) return null;

  let best = null;
  let bestScore = -1;
  for (const [id, item] of refMap.entries()) {
    const hay = item.label.toLowerCase();
    const valHay = (item.curVal || "").toLowerCase();
    const tidHay = (item.testid || "").toLowerCase();
    let score = 0;
    if (hay === needle || tidHay === needle) score = 100;
    else if (valHay && valHay === needle) score = 85;
    else if (hay.includes(needle)) score = 65;
    else if (valHay && valHay.includes(needle)) score = 55;
    else if (needle.includes(hay) && hay.length >= 2) score = 40;
    if (score === 0) continue;
    if (preferSection && item.kind === "section") score += 20;
    if (!preferSection && item.kind !== "section") score += 15;
    if (score > bestScore) {
      bestScore = score;
      best = { ...item, refId: id };
    }
  }
  return best;
}

async function selectDateOnGlassPicker(el, dateStr, token, label, risk) {
  const targetIso = String(dateStr || "").trim();
  const pt = await focusAndGlideToElement(el, token, { label, risk });
  await sleep(90, token);
  triggerClickVisual(pt.x, pt.y);
  el.click();
  await nextTick();
  await sleep(220, token);

  const pop = document.querySelector(".g-cal-pop");
  if (!pop) return { ok: false, error: "日历弹窗未能打开" };

  if (!targetIso || targetIso === "清除" || targetIso === "clear") {
    const clearBtn = [...pop.querySelectorAll(".g-cal-act")].find((b) => extractLabel(b).includes("清除"));
    if (clearBtn) {
      const pt2 = await focusAndGlideToElement(clearBtn, token, { label: "清除", risk: "read" });
      triggerClickVisual(pt2.x, pt2.y);
      clearBtn.click();
      await waitForPageSettled(token);
      clearHighlight();
      return { ok: true, selected: "", snapshot: capturePageSnapshot(true) };
    }
  }

  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(targetIso);
  if (!m) {
    el.click();
    return { ok: false, error: `日期格式无效「${targetIso}」，请使用 YYYY-MM-DD（例如 2026-12-20）` };
  }
  const wantY = Number(m[1]);
  const wantM = Number(m[2]);

  // Navigate calendar month/year up to 24 steps
  for (let step = 0; step < 24; step++) {
    const dayBtn = pop.querySelector(`.g-cal-day[data-date="${targetIso}"]`);
    if (dayBtn && !dayBtn.disabled && !dayBtn.classList.contains("muted")) {
      const pt2 = await focusAndGlideToElement(dayBtn, token, { label: targetIso, risk: "read" });
      await sleep(90, token);
      triggerClickVisual(pt2.x, pt2.y);
      dayBtn.click();
      await waitForPageSettled(token);
      clearHighlight();
      return { ok: true, selected: targetIso, snapshot: capturePageSnapshot(true) };
    }
    const title = pop.querySelector(".g-cal-title")?.innerText || "";
    const tm = /(\d{4})年\s*(\d{1,2})月/.exec(title);
    if (!tm) break;
    const curTotal = Number(tm[1]) * 12 + Number(tm[2]);
    const wantTotal = wantY * 12 + wantM;
    if (curTotal === wantTotal) break;
    const navLabel = wantTotal < curTotal ? (curTotal - wantTotal >= 12 ? "上一年" : "上个月") : (wantTotal - curTotal >= 12 ? "下一年" : "下个月");
    const navBtn = pop.querySelector(`.g-cal-nav[aria-label="${navLabel}"]`);
    if (!navBtn) break;
    navBtn.click();
    await nextTick();
    await sleep(80, token);
  }

  const fallbackDay = pop.querySelector(`.g-cal-day[data-date="${targetIso}"]`);
  if (fallbackDay && !fallbackDay.disabled) {
    fallbackDay.click();
    await waitForPageSettled(token);
    clearHighlight();
    return { ok: true, selected: targetIso, snapshot: capturePageSnapshot(true) };
  }
  el.click();
  return { ok: false, error: `日期「${targetIso}」超出可选范围或不可选` };
}

export async function executeUiAction(action, sessionId = "") {
  ensureKeyListener();
  const { op, args = {} } = action || {};
  if (op === "clear_highlight") {
    clearHighlight();
    return { ok: true };
  }

  const token = runToken;
  setTakeoverState(true, { sessionId, mood: "working" });
  browserAgent.stepCount += 1;

  try {
    if (op === "inspect") {
      browserAgent.statusText = "正在感知当前页面结构与指标…";
      await sleep(140, token);
      const snapshot = capturePageSnapshot(args.include_summary !== false);
      return { ok: true, route: store.route, snapshot };
    }

    if (op === "navigate") {
      const targetRoute = String(args.route || "overview");
      const targetLabel = ROUTE_LABELS[targetRoute] || targetRoute;
      if (!store.isAdmin && !PUBLIC_ROUTES.has(targetRoute)) {
        return { ok: false, error: `访客模式不可访问「${targetLabel}」页面` };
      }
      browserAgent.statusText = args.reason ? `切到「${targetLabel}」· ${args.reason}` : `正在切换到「${targetLabel}」页面…`;
      const navCandidates = [
        ...document.querySelectorAll(`[data-testid="nav-${targetRoute}"], [data-testid="hub-nav-${targetRoute}"], [data-testid="mob-nav-${targetRoute}"], .nav-btn, .vnav-item, .mtab`),
      ].filter((el) => isVisible(el) && (el.getAttribute("data-testid")?.endsWith(`-${targetRoute}`) || extractLabel(el).includes(targetLabel)));

      if (navCandidates.length) {
        const el = navCandidates[0];
        const pt = await focusAndGlideToElement(el, token, { label: targetLabel, risk: "read" });
        await sleep(90, token);
        triggerClickVisual(pt.x, pt.y);
        el.click();
      } else {
        navigate(targetRoute);
      }
      await waitForPageSettled(token, 5000);
      clearHighlight();
      const snapshot = capturePageSnapshot(true);
      return { ok: true, route: store.route, snapshot };
    }

    if (op === "click") {
      const target = resolveTarget(args.ref_id, args.label);
      if (!target) {
        return { ok: false, error: `未找到目标控件 (${args.ref_id || args.label})，请先调用 ui_inspect_page 刷新元素列表` };
      }
      const { el, label, risk } = target;
      if (!store.isAdmin && risk !== "read") {
        return { ok: false, error: `当前为访客只读模式，禁止点击「${label}」(risk=${risk})` };
      }

      // Two-phase HITL for Admin on high-risk controls
      if (risk === "high" && !args.confirmed) {
        browserAgent.mood = "confirm";
        browserAgent.dockDodge = false;
        const r = el.getBoundingClientRect();
        browserAgent.confirmLeft = window.innerWidth > 1040 && r.right > window.innerWidth - 580;
        browserAgent.statusText = `等待管理员确认「${label}」`;
        await focusAndGlideToElement(el, token, {
          label,
          note: browserAgent.confirmLeft ? "高危操作 · 请在左侧确认面板批准或拒绝" : "高危操作 · 请在右侧确认面板批准或拒绝",
          risk: "high",
          hoverOnly: true,
        });
        return { ok: true, needs_confirm: true, ref_id: target.refId || args.ref_id || "", target_label: label, risk: "high" };
      }

      browserAgent.mood = "working";
      browserAgent.confirmLeft = false;
      browserAgent.statusText = args.reason ? `点击「${label}」· ${args.reason}` : `正在点击「${label}」…`;
      const pt = await focusAndGlideToElement(el, token, { label, risk });
      await sleep(100, token);
      triggerClickVisual(pt.x, pt.y);
      el.click();
      await waitForPageSettled(token, 1800);
      clearHighlight();
      const snapshot = capturePageSnapshot(true);
      return { ok: true, target_label: label, snapshot };
    }

    if (op === "type") {
      const target = resolveTarget(args.ref_id, args.label);
      if (!target) return { ok: false, error: `未找到输入框 (${args.ref_id || args.label})` };
      const { el, label, risk, kind } = target;
      if (!store.isAdmin && risk !== "read") {
        return { ok: false, error: `访客模式禁止编辑配置输入框「${label}」` };
      }
      if (kind === "datepicker") {
        browserAgent.statusText = `正在选择日期「${args.text}」…`;
        return await selectDateOnGlassPicker(el, args.text, token, label, risk);
      }
      const text = String(args.text ?? "");
      browserAgent.statusText = args.reason ? `输入「${label}」· ${args.reason}` : `正在向「${label}」输入内容…`;
      const pt = await focusAndGlideToElement(el, token, { label, risk });
      triggerClickVisual(pt.x, pt.y);
      el.focus();
      browserAgent.cursor.typing = true;
      let cur = args.clear !== false ? "" : String(el.value || "");
      if (args.clear !== false) setVueInputValue(el, "");
      const perChar = Math.min(24, Math.max(6, Math.floor(360 / Math.max(1, text.length))));
      for (const ch of text) {
        cur += ch;
        setVueInputValue(el, cur, ch);
        await sleep(perChar, token);
      }
      el.dispatchEvent(new Event("change", { bubbles: true }));
      if (args.submit) {
        el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
        el.dispatchEvent(new KeyboardEvent("keyup", { key: "Enter", code: "Enter", bubbles: true }));
      }
      browserAgent.cursor.typing = false;
      await waitForPageSettled(token, 1600);
      clearHighlight();
      const snapshot = capturePageSnapshot(true);
      return { ok: true, target_label: label, value: cur, snapshot };
    }

    if (op === "select") {
      const target = resolveTarget(args.ref_id, args.label);
      if (!target) return { ok: false, error: `未找到下拉框 (${args.ref_id || args.label})` };
      const { el, label, risk, kind } = target;
      if (!store.isAdmin && risk !== "read") {
        return { ok: false, error: `访客模式禁止修改配置下拉框「${label}」` };
      }
      if (kind === "datepicker") {
        browserAgent.statusText = `正在选择日期「${args.option}」…`;
        return await selectDateOnGlassPicker(el, args.option, token, label, risk);
      }
      const want = String(args.option || "").trim().toLowerCase();
      browserAgent.statusText = `正在选择「${args.option}」…`;

      if (el.tagName.toLowerCase() === "select") {
        const pt = await focusAndGlideToElement(el, token, { label, risk });
        triggerClickVisual(pt.x, pt.y);
        const opt = [...el.options].find(
          (o) => o.text.trim().toLowerCase() === want || o.text.trim().toLowerCase().includes(want) || o.value.toLowerCase() === want
        );
        if (!opt) return { ok: false, error: `下拉框中未找到选项「${args.option}」` };
        el.value = opt.value;
        el.dispatchEvent(new Event("change", { bubbles: true }));
        await waitForPageSettled(token, 1800);
        clearHighlight();
        return { ok: true, selected: opt.text.trim(), snapshot: capturePageSnapshot(true) };
      }

      // Wait briefly if view data is still loading so async select options are populated
      if (document.querySelector("main [data-loading='true']")) {
        await waitForPageSettled(token, 4000);
      }
      // Custom GlassSelect.vue flow: click trigger -> locate listbox via aria-controls or .g-select-menu -> scroll option into view -> glide & click
      const pt = await focusAndGlideToElement(el, token, { label, risk });
      await sleep(90, token);
      triggerClickVisual(pt.x, pt.y);
      el.click();
      await nextTick();
      await sleep(220, token);

      const menuId = el.getAttribute("aria-controls");
      const menu = (menuId && document.getElementById(menuId)) || document.querySelector(".g-select-menu[role='listbox'], .g-select-menu");
      const opts = menu ? [...menu.querySelectorAll(".g-select-opt, [role='option']")] : [];
      const match =
        opts.find((o) => extractLabel(o).toLowerCase() === want || String(o.getAttribute("data-value") || "").toLowerCase() === want) ||
        opts.find((o) => extractLabel(o).toLowerCase().includes(want) || String(o.getAttribute("data-value") || "").toLowerCase().includes(want));

      if (!match) {
        el.click(); // close dropdown cleanly
        return {
          ok: false,
          error: `下拉菜单中未找到选项「${args.option}」，可选项：${opts.map((o) => extractLabel(o)).slice(0, 20).join(" / ")}`,
        };
      }
      match.scrollIntoView({ block: "nearest" });
      await sleep(80, token);
      const optLabel = extractLabel(match);
      const pt2 = await focusAndGlideToElement(match, token, { label: optLabel, risk });
      await sleep(90, token);
      triggerClickVisual(pt2.x, pt2.y);
      match.click();
      await waitForPageSettled(token, 2000);
      clearHighlight();
      return { ok: true, selected: optLabel, snapshot: capturePageSnapshot(true) };
    }

    if (op === "highlight") {
      const target = resolveTarget(args.ref_id, args.label, { preferSection: true });
      if (!target) return { ok: false, error: `未找到可高亮的元素 (${args.ref_id || args.label})` };
      browserAgent.statusText = args.note ? `高亮讲解：${args.note.slice(0, 28)}` : `正在高亮「${target.label}」`;
      await focusAndGlideToElement(target.el, token, {
        label: target.label,
        note: args.note || target.label,
        risk: "read",
        hoverOnly: true,
      });
      await sleep(600, token);
      return { ok: true, target_label: target.label };
    }

    if (op === "scroll") {
      browserAgent.statusText = "正在滚动浏览页面…";
      if (args.ref_id) {
        const target = resolveTarget(args.ref_id, "");
        if (target?.el) {
          target.el.scrollIntoView({ behavior: "smooth", block: "center" });
          await sleep(380, token);
          syncHighlightRect();
          return { ok: true, snapshot: capturePageSnapshot(true) };
        }
      }
      const dir = args.direction || "down";
      if (dir === "top") window.scrollTo({ top: 0, behavior: "smooth" });
      else if (dir === "bottom") window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" });
      else if (dir === "up") window.scrollBy({ top: -Math.round(window.innerHeight * 0.65), behavior: "smooth" });
      else window.scrollBy({ top: Math.round(window.innerHeight * 0.65), behavior: "smooth" });
      await sleep(380, token);
      syncHighlightRect();
      return { ok: true, snapshot: capturePageSnapshot(true) };
    }

    return { ok: false, error: `不支持的 UI 动作: ${op}` };
  } catch (err) {
    if (String(err?.message || err) === "ABORTED_BY_USER") {
      return { ok: false, abortedByUser: true, error: "用户已接管页面控制权" };
    }
    return { ok: false, error: String(err?.message || err) };
  }
}
