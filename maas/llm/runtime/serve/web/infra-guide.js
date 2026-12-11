/**
 * Native-styled /infra guide dialog for SSEStraBed (https://ai.ssemarket.cn/).
 * Strictly reuses --st-* design tokens from /web/tokens.css so it blends seamlessly
 * in both light and dark themes.
 */
(function () {
  if (typeof window === "undefined" || window.location.pathname.startsWith("/infra")) return;

  var STORAGE_KEY = "sysumirror.infra_guide_dismissed_v2";
  var DISMISS_MS = 7 * 24 * 3600 * 1000;

  function isDismissed() {
    try {
      var ts = Number(localStorage.getItem(STORAGE_KEY) || 0);
      return ts > 0 && Date.now() - ts < DISMISS_MS;
    } catch (e) {
      return false;
    }
  }

  function markDismissed() {
    try {
      localStorage.setItem(STORAGE_KEY, String(Date.now()));
    } catch (e) {}
  }

  function injectStyles() {
    if (document.getElementById("sm-infra-guide-css")) return;
    var s = document.createElement("style");
    s.id = "sm-infra-guide-css";
    s.textContent = [
      "#sm-ig-mask {",
      "  position: fixed; inset: 0; z-index: 9999;",
      "  background: rgba(15, 23, 42, 0.28);",
      "  backdrop-filter: blur(4px); -webkit-backdrop-filter: blur(4px);",
      "  display: flex; align-items: center; justify-content: center; padding: 16px;",
      "  opacity: 0; transition: opacity 0.2s var(--st-ease, ease);",
      "}",
      "#sm-ig-mask.show { opacity: 1; }",
      "#sm-ig-dialog {",
      "  width: min(392px, 100%); padding: 22px 22px 20px;",
      "  border-radius: var(--st-r-lg, 20px);",
      "  background: var(--st-surface, #ffffff);",
      "  border: 1px solid var(--st-line, #dee5ee);",
      "  box-shadow: var(--st-sh-pop, 0 10px 40px rgba(15,23,42,.12));",
      "  color: var(--st-ink, #221e1f);",
      "  font-family: var(--st-font, system-ui, -apple-system, sans-serif);",
      "  transform: translateY(10px) scale(0.97);",
      "  transition: transform 0.28s cubic-bezier(0.22, 1.28, 0.36, 1);",
      "}",
      "#sm-ig-mask.show #sm-ig-dialog { transform: translateY(0) scale(1); }",
      ".sm-ig-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; }",
      ".sm-ig-brand { display: flex; align-items: center; gap: 10px; }",
      ".sm-ig-logo {",
      "  width: 32px; height: 32px; border-radius: 10px;",
      "  background: var(--st-accent-tint, #eef4ff);",
      "  display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;",
      "}",
      ".sm-ig-logo img { width: 20px; height: 20px; object-fit: contain; }",
      ".sm-ig-title { margin: 0; font-size: 16px; font-weight: 700; color: var(--st-ink, #221e1f); }",
      ".sm-ig-x {",
      "  width: 28px; height: 28px; border-radius: 999px; border: 0; background: transparent;",
      "  color: var(--st-ink-muted, #6f6f6f); cursor: pointer;",
      "  display: inline-flex; align-items: center; justify-content: center;",
      "  transition: background 0.15s, color 0.15s;",
      "}",
      ".sm-ig-x:hover { background: var(--st-surface-2, #f7f7f7); color: var(--st-ink, #221e1f); }",
      ".sm-ig-body { margin: 12px 0 0; font-size: 13.5px; line-height: 1.6; color: var(--st-ink-muted, #6f6f6f); }",
      ".sm-ig-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }",
      ".sm-ig-tag {",
      "  font-size: 12px; padding: 3px 10px; border-radius: 999px;",
      "  background: var(--st-surface-2, #f7f7f7);",
      "  border: 1px solid var(--st-line-soft, #eeeeee);",
      "  color: var(--st-ink-soft, #303030);",
      "}",
      ".sm-ig-foot { display: flex; align-items: center; justify-content: flex-end; gap: 8px; margin-top: 18px; }",
      ".sm-ig-btn {",
      "  height: 36px; padding: 0 16px; border-radius: 999px; font-size: 13.5px; font-weight: 600;",
      "  font-family: inherit; text-decoration: none; cursor: pointer;",
      "  display: inline-flex; align-items: center; gap: 5px;",
      "  transition: background 0.15s, border-color 0.15s, transform 0.15s;",
      "}",
      ".sm-ig-btn:active { transform: scale(0.97); }",
      ".sm-ig-btn.sec {",
      "  background: var(--st-surface-2, #f7f7f7);",
      "  border: 1px solid var(--st-line, #dee5ee);",
      "  color: var(--st-ink-soft, #303030);",
      "}",
      ".sm-ig-btn.sec:hover { background: var(--st-line-soft, #eeeeee); }",
      ".sm-ig-btn.pri {",
      "  background: var(--st-accent, #1a7cf8);",
      "  border: 1px solid transparent;",
      "  color: var(--st-accent-ink, #ffffff);",
      "}",
      ".sm-ig-btn.pri:hover { background: var(--st-accent-hover, #1060d8); }",
    ].join("\n");
    document.head.appendChild(s);
  }

  function mountModal() {
    if (isDismissed() || document.getElementById("sm-ig-mask")) return;
    injectStyles();

    var mask = document.createElement("div");
    mask.id = "sm-ig-mask";
    mask.innerHTML =
      '<div id="sm-ig-dialog" role="dialog" aria-modal="true" aria-label="Infra 监控台引导">' +
        '<div class="sm-ig-head">' +
          '<div class="sm-ig-brand">' +
            '<span class="sm-ig-logo"><img src="/web/logo.svg" alt="" onerror="this.style.display=\'none\'"></span>' +
            '<h3 class="sm-ig-title">新版 Infra 监控台</h3>' +
          "</div>" +
          '<button type="button" class="sm-ig-x" aria-label="关闭" title="关闭">' +
            '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6L6 18M6 6l12 12"/></svg>' +
          "</button>" +
        "</div>" +
        '<p class="sm-ig-body">显卡集群状态、实时链路拓扑和推理性能监控已独立到 <strong>/infra</strong>，无需登录即可直接查看。</p>' +
        '<div class="sm-ig-tags">' +
          '<span class="sm-ig-tag">显卡与显存</span>' +
          '<span class="sm-ig-tag">实时链路拓扑</span>' +
          '<span class="sm-ig-tag">延迟与吞吐</span>' +
        "</div>" +
        '<div class="sm-ig-foot">' +
          '<button type="button" class="sm-ig-btn sec" data-close="1">留在本页</button>' +
          '<a class="sm-ig-btn pri" href="/infra">' +
            '<span>前往 /infra</span>' +
            '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 17L17 7M9 7h8v8"/></svg>' +
          "</a>" +
        "</div>" +
      "</div>";

    function close() {
      markDismissed();
      mask.classList.remove("show");
      document.removeEventListener("keydown", onKey);
      setTimeout(function () {
        if (mask.parentNode) mask.parentNode.removeChild(mask);
      }, 220);
    }

    function onKey(e) {
      if (e.key === "Escape") close();
    }

    mask.addEventListener("click", function (e) {
      if (e.target === mask) close();
    });
    mask.querySelector(".sm-ig-x").addEventListener("click", close);
    mask.querySelector("[data-close]").addEventListener("click", close);
    mask.querySelector("a.pri").addEventListener("click", markDismissed);
    document.addEventListener("keydown", onKey);

    document.body.appendChild(mask);
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        mask.classList.add("show");
      });
    });
  }

  function schedule() {
    setTimeout(mountModal, 500);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", schedule, { once: true });
  } else {
    schedule();
  }
})();
