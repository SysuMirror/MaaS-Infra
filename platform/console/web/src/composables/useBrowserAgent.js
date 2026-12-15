/**
 * In-page Browser-Use (Semantic DOM Bridge) runtime for /infra Console.
 * Drives the simulated Bézier cursor, viewport takeover aura, element focus ring,
 * DOM semantic distiller, Vue-3-safe form interaction, RBAC guard, and instant Esc handover.
 */
import { nextTick, reactive } from "vue";
import { navigate, PUBLIC_ROUTES, ROUTES, showToast, store } from "../stores/console";

export const browserAgent = reactive({
  active: false,
  mood: "working", // working | confirm | success
  statusText: "运维Agent 正在接管页面…",
  sessionId: "",
  stepCount: 0,
  cursor: {
    visible: false,
    x: typeof window !== "undefined" ? Math.round(window.innerWidth * 0.72) : 640,
    y: typeof window !== "undefined" ? Math.round(window.innerHeight * 0.78) : 480,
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

const HIGH_RISK_RE = /(重启|停止|释放|清理|删除|退出管理员|切换显卡|切换版本|下线|重置|清空|强杀|restart|stop|release|cleanup|delete)/i;
const WRITE_RISK_RE = /(保存|提交|应用|执行|发布|新建|修改|确认|登录|save|apply|submit)/i;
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
    el.closest(".ops-agent-dock") ||
    el.closest(".ap-panel") ||
    el.closest(".fab-stack") ||
    el.closest(".agent-overlay-root") ||
    el.closest(".toast")
  );
}

function isVisible(el) {
  if (!el || !el.isConnected) return false;
  const style = window.getComputedStyle(el);
  if (style.display === "none" || style.visibility === "hidden" || Number(style.opacity) === 0) return false;
  const r = el.getBoundingClientRect();
  return r.width >= 4 && r.height >= 4;
}

function extractLabel(el) {
  const aria = el.getAttribute("aria-label") || el.getAttribute("title") || "";
  const placeholder = el.getAttribute("placeholder") || "";
  const rawText = (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();
  const label = (aria || rawText || placeholder || el.getAttribute("name") || "").slice(0, 64);
  return label;
}

function classifyRisk(el, label, kind) {
  const explicit = el.dataset?.uiRisk;
  if (explicit === "read" || explicit === "write" || explicit === "high") return explicit;
  if (el.classList?.contains("danger") || HIGH_RISK_RE.test(label)) return "high";
  if (kind === "input") {
    const type = (el.getAttribute("type") || "text").toLowerCase();
    const isSearch =
      type === "search" ||
      /搜索|筛选|过滤|查找|search|filter|关键词|q/i.test(label + " " + (el.getAttribute("placeholder") || ""));
    return isSearch ? "read" : "write";
  }
  if (kind === "select") {
    const isFilter = /刷新|日志|时间|模型|范围|来源|filter|range|source|3s|5s|15s|暂停/i.test(label);
    return isFilter ? "read" : "write";
  }
  if (WRITE_RISK_RE.test(label)) return "write";
  return "read";
}

function elementKind(el) {
  const tag = el.tagName.toLowerCase();
  if (tag === "input" || tag === "textarea") return "input";
  if (tag === "select" || el.classList.contains("g-select")) return "select";
  if (el.classList.contains("nav-btn") || el.classList.contains("mtab") || el.getAttribute("role") === "tab") return "tab";
  if (el.classList.contains("hub-tile")) return "tile";
  if (tag === "a") return "link";
  if (tag === "button" || el.getAttribute("role") === "button" || el.getAttribute("role") === "switch") return "button";
  return "section";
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
    if (!browserAgent.cursor.visible) {
      browserAgent.cursor.x = Math.round(window.innerWidth * 0.78);
      browserAgent.cursor.y = Math.round(window.innerHeight * 0.76);
      browserAgent.cursor.visible = true;
    }
  } else {
    runToken += 1;
    browserAgent.active = false;
    browserAgent.mood = "working";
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
  const duration = Math.min(540, Math.max(260, Math.round(dist * 0.55)));
  // Subtle organic curve control point (human-like arc, not robotic straight line)
  const bend = Math.min(64, dist * 0.14) * (dx >= 0 ? -1 : 1);
  const cx = (sx + tx) / 2 - (dy / dist) * bend;
  const cy = (sy + ty) / 2 + (dx / dist) * bend;
  const t0 = performance.now();

  await new Promise((resolve, reject) => {
    const step = (now) => {
      if (token !== runToken) return reject(new Error("ABORTED_BY_USER"));
      const raw = Math.min(1, (now - t0) / duration);
      // easeOutQuint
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
  const inView = r0.top >= 72 && r0.bottom <= window.innerHeight - 56 && r0.left >= 16 && r0.right <= window.innerWidth - 16;
  if (!inView) {
    el.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
    await sleep(340, token);
  }
  const r = el.getBoundingClientRect();
  const tx = hoverOnly ? Math.min(window.innerWidth - 28, r.right - 14) : r.left + r.width * 0.5;
  const ty = hoverOnly ? Math.min(window.innerHeight - 28, r.bottom - 12) : r.top + r.height * 0.5;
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

/** Distill the live /infra DOM into a compact, high-signal semantic snapshot (~300-600 tokens). */
export function capturePageSnapshot(includeSummary = true) {
  refMap = new Map();
  let seq = 1;
  const lines = [];

  const routeLabel = ROUTE_LABELS[store.route] || store.route;
  lines.push(`Page: /infra#/${store.route} (${routeLabel}) | Role: ${store.isAdmin ? "admin" : "guest"} | Theme: ${store.theme}`);

  if (includeSummary && store.overview) {
    const ov = store.overview;
    const gpus = (ov.gpus || [])
      .map((g) => `GPU${g.index}:${g.utilization_pct ?? g.util_pct ?? 0}% (${Math.round((g.memory_free_mib ?? 0) / 102.4) / 10}G free)`)
      .join(", ");
    const llm = ov.llm_live || {};
    const alerts = ov.alert_summary?.alerts || [];
    const kpiParts = [];
    if (gpus) kpiParts.push(gpus);
    if (llm.reachable != null) kpiParts.push(`LLM:${llm.reachable ? "online" : "offline"}`);
    if (alerts.length) kpiParts.push(`Alerts:${alerts.length}`);
    if (kpiParts.length) lines.push(`Summary: ${kpiParts.join(" | ")}`);
  }

  // Interactive controls
  const interactiveSel = [
    "button",
    "a[href]",
    "input",
    "textarea",
    "select",
    "[role=tab]",
    "[role=button]",
    "[role=switch]",
    ".hub-tile",
    ".g-select",
    ".g-seg-btn",
    ".g-select-opt",
  ].join(",");

  const seen = new Set();
  const elemLines = [];
  for (const el of document.querySelectorAll(interactiveSel)) {
    if (seq > 52) break;
    if (seen.has(el) || isInsideExcluded(el) || !isVisible(el)) continue;
    if (el.disabled) continue;
    const label = extractLabel(el);
    if (!label) continue;
    seen.add(el);
    const kind = elementKind(el);
    const risk = classifyRisk(el, label, kind);
    const refId = `e${seq++}`;
    refMap.set(refId, { el, label, kind, risk });

    const flags = [];
    if (el.classList.contains("active") || el.getAttribute("aria-selected") === "true" || el.getAttribute("aria-pressed") === "true") {
      flags.push("active");
    }
    if (kind === "input" && el.value) flags.push(`value="${String(el.value).slice(0, 32)}"`);
    if (risk !== "read") flags.push(`risk=${risk}`);
    const flagStr = flags.length ? ` (${flags.join(", ")})` : "";
    elemLines.push(`[${refId}] ${kind} "${label}"${flagStr}`);
  }

  // Key cards / section headings for ui_highlight guided tours
  const sectionSel = ".gpu-card, .kpi-card, .card, .panel, h2, h3";
  const secLines = [];
  for (const el of document.querySelectorAll(sectionSel)) {
    if (seq > 66 || secLines.length >= 14) break;
    if (seen.has(el) || isInsideExcluded(el) || !isVisible(el)) continue;
    const heading = el.matches("h2,h3")
      ? extractLabel(el)
      : extractLabel(el.querySelector("h2,h3,.card-title,.panel-title,.kpi-label,.gpu-title") || el);
    if (!heading || heading.length < 2) continue;
    seen.add(el);
    const refId = `e${seq++}`;
    refMap.set(refId, { el, label: heading, kind: "section", risk: "read" });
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
  if (refId && refMap.has(refId)) {
    const hit = refMap.get(refId);
    if (hit?.el?.isConnected && isVisible(hit.el)) return hit;
  }
  // Refresh map once if stale
  capturePageSnapshot(false);
  if (refId && refMap.has(refId)) {
    const hit = refMap.get(refId);
    if (hit?.el?.isConnected && isVisible(hit.el)) return hit;
  }
  const needle = String(label || "").trim().toLowerCase();
  if (!needle) return null;

  let best = null;
  let bestScore = -1;
  for (const [id, item] of refMap.entries()) {
    const hay = item.label.toLowerCase();
    let score = 0;
    if (hay === needle) score = 100;
    else if (hay.includes(needle)) score = 60;
    else if (needle.includes(hay) && hay.length >= 2) score = 40;
    if (score === 0) continue;
    if (preferSection && item.kind === "section") score += 15;
    if (!preferSection && item.kind !== "section") score += 15;
    if (score > bestScore) {
      bestScore = score;
      best = { ...item, refId: id };
    }
  }
  return best;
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
      await sleep(160, token);
      const snapshot = capturePageSnapshot(args.include_summary !== false);
      return { ok: true, route: store.route, snapshot };
    }

    if (op === "navigate") {
      const targetRoute = String(args.route || "overview");
      const targetLabel = ROUTE_LABELS[targetRoute] || targetRoute;
      if (!store.isAdmin && !PUBLIC_ROUTES.has(targetRoute)) {
        return { ok: false, error: `访客模式不可访问「${targetLabel}」页面` };
      }
      browserAgent.statusText = args.reason ? `正在切到「${targetLabel}」· ${args.reason}` : `正在切换到「${targetLabel}」页面…`;
      // Try to physically glide to the nav button or hub tile for visual realism
      const navCandidates = [...document.querySelectorAll(".nav-btn, .mtab, .hub-tile")].filter(
        (el) => isVisible(el) && extractLabel(el).includes(targetLabel)
      );
      if (navCandidates.length) {
        const el = navCandidates[0];
        const pt = await focusAndGlideToElement(el, token, { label: targetLabel, risk: "read" });
        await sleep(110, token);
        triggerClickVisual(pt.x, pt.y);
        el.click();
      } else {
        navigate(targetRoute);
      }
      await nextTick();
      await sleep(420, token);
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
        browserAgent.statusText = `等待管理员确认点击「${label}」…`;
        await focusAndGlideToElement(el, token, {
          label,
          note: "高危操作 · 等待管理员在右侧面板批准",
          risk: "high",
          hoverOnly: true,
        });
        return { ok: true, needs_confirm: true, ref_id: target.refId || args.ref_id || "", target_label: label, risk: "high" };
      }

      browserAgent.mood = "working";
      browserAgent.statusText = args.reason ? `正在点击「${label}」· ${args.reason}` : `正在点击「${label}」…`;
      const pt = await focusAndGlideToElement(el, token, { label, risk });
      await sleep(120, token);
      triggerClickVisual(pt.x, pt.y);
      el.click();
      await nextTick();
      await sleep(380, token);
      clearHighlight();
      const snapshot = capturePageSnapshot(true);
      return { ok: true, target_label: label, snapshot };
    }

    if (op === "type") {
      const target = resolveTarget(args.ref_id, args.label);
      if (!target) return { ok: false, error: `未找到输入框 (${args.ref_id || args.label})` };
      const { el, label, risk } = target;
      if (!store.isAdmin && risk !== "read") {
        return { ok: false, error: `访客模式禁止编辑配置输入框「${label}」` };
      }
      const text = String(args.text ?? "");
      browserAgent.statusText = args.reason ? `正在输入「${label}」· ${args.reason}` : `正在向「${label}」输入内容…`;
      const pt = await focusAndGlideToElement(el, token, { label, risk });
      triggerClickVisual(pt.x, pt.y);
      el.focus();
      browserAgent.cursor.typing = true;
      let cur = args.clear !== false ? "" : String(el.value || "");
      if (args.clear !== false) setVueInputValue(el, "");
      const perChar = Math.min(28, Math.max(8, Math.floor(420 / Math.max(1, text.length))));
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
      await nextTick();
      await sleep(320, token);
      clearHighlight();
      const snapshot = capturePageSnapshot(true);
      return { ok: true, target_label: label, value: cur, snapshot };
    }

    if (op === "select") {
      const target = resolveTarget(args.ref_id, args.label);
      if (!target) return { ok: false, error: `未找到下拉框 (${args.ref_id || args.label})` };
      const { el, label, risk } = target;
      if (!store.isAdmin && risk !== "read") {
        return { ok: false, error: `访客模式禁止修改配置下拉框「${label}」` };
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
        await nextTick();
        await sleep(320, token);
        clearHighlight();
        return { ok: true, selected: opt.text.trim(), snapshot: capturePageSnapshot(true) };
      }

      // Custom GlassSelect.vue flow: click trigger -> locate option in #g-select-portal-active -> glide & click
      const pt = await focusAndGlideToElement(el, token, { label, risk });
      await sleep(100, token);
      triggerClickVisual(pt.x, pt.y);
      el.click();
      await nextTick();
      await sleep(220, token);
      const opts = [...document.querySelectorAll("#g-select-portal-active .g-select-opt")];
      const match = opts.find((o) => {
        const t = extractLabel(o).toLowerCase();
        return t === want || t.includes(want);
      });
      if (!match) {
        el.click(); // close dropdown cleanly
        return { ok: false, error: `下拉菜单中未找到选项「${args.option}」，可选项：${opts.map(extractLabel).join(" / ")}` };
      }
      const optLabel = extractLabel(match);
      const pt2 = await focusAndGlideToElement(match, token, { label: optLabel, risk });
      await sleep(110, token);
      triggerClickVisual(pt2.x, pt2.y);
      match.click();
      await nextTick();
      await sleep(350, token);
      clearHighlight();
      return { ok: true, selected: optLabel, snapshot: capturePageSnapshot(true) };
    }

    if (op === "highlight") {
      const target = resolveTarget(args.ref_id, args.label, { preferSection: true });
      if (!target) return { ok: false, error: `未找到可高亮的元素 (${args.ref_id || args.label})` };
      browserAgent.statusText = args.note ? `正在讲解：${args.note}` : `正在高亮「${target.label}」`;
      await focusAndGlideToElement(target.el, token, {
        label: target.label,
        note: args.note || target.label,
        risk: "read",
        hoverOnly: true,
      });
      await sleep(650, token);
      return { ok: true, target_label: target.label };
    }

    if (op === "scroll") {
      browserAgent.statusText = "正在滚动浏览页面…";
      if (args.ref_id) {
        const target = resolveTarget(args.ref_id, "");
        if (target?.el) {
          target.el.scrollIntoView({ behavior: "smooth", block: "center" });
          await sleep(420, token);
          return { ok: true, snapshot: capturePageSnapshot(true) };
        }
      }
      const dir = args.direction || "down";
      if (dir === "top") window.scrollTo({ top: 0, behavior: "smooth" });
      else if (dir === "bottom") window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "smooth" });
      else if (dir === "up") window.scrollBy({ top: -Math.round(window.innerHeight * 0.65), behavior: "smooth" });
      else window.scrollBy({ top: Math.round(window.innerHeight * 0.65), behavior: "smooth" });
      await sleep(420, token);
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
