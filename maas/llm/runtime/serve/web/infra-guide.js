/**
 * Non-intrusive Frosted Glass Showcase Guide Card on https://ai.ssemarket.cn/
 * Directs visitors to the new public read-only /infra AI Infra console.
 */
(function () {
  if (typeof window === "undefined" || window.location.pathname.startsWith("/infra")) return;

  var STORAGE_KEY = "sysumirror.infra_guide_dismissed_v1";
  var DISMISS_MS = 7 * 24 * 3600 * 1000; // 7 days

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
    var style = document.createElement("style");
    style.id = "sm-infra-guide-css";
    style.textContent = [
      "#sm-infra-guide {",
      "  position: fixed; right: 20px; bottom: 20px; z-index: 9999;",
      "  width: min(356px, calc(100vw - 28px));",
      "  padding: 16px 18px; border-radius: 20px;",
      "  background: rgba(255, 255, 255, 0.88);",
      "  backdrop-filter: blur(24px) saturate(165%); -webkit-backdrop-filter: blur(24px) saturate(165%);",
      "  border: 1px solid rgba(30, 168, 150, 0.22);",
      "  box-shadow: 0 24px 56px -16px rgba(15, 34, 42, 0.26), inset 0 1px 0 rgba(255, 255, 255, 0.92);",
      "  color: #1f3339; font-family: -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Segoe UI', sans-serif;",
      "  opacity: 0; transform: translateY(18px) scale(0.95);",
      "  transition: opacity 0.28s ease, transform 0.42s cubic-bezier(0.34, 1.56, 0.64, 1);",
      "}",
      "#sm-infra-guide.show { opacity: 1; transform: translateY(0) scale(1); }",
      "#sm-infra-guide.hide { opacity: 0; transform: translateY(12px) scale(0.96); pointer-events: none; }",
      "[data-theme='dark'] #sm-infra-guide {",
      "  background: rgba(24, 34, 44, 0.9);",
      "  border-color: rgba(45, 200, 180, 0.26);",
      "  box-shadow: 0 28px 64px -16px rgba(0, 0, 0, 0.72), inset 0 1px 0 rgba(255, 255, 255, 0.1);",
      "  color: #e6f0f2;",
      "}",
      ".sm-ig-top { display: flex; align-items: flex-start; gap: 11px; }",
      ".sm-ig-ico {",
      "  width: 36px; height: 36px; border-radius: 11px; flex-shrink: 0;",
      "  background: rgba(30, 168, 150, 0.12); display: flex; align-items: center; justify-content: center;",
      "}",
      ".sm-ig-ico img { width: 21px; height: 21px; object-fit: contain; }",
      ".sm-ig-head { flex: 1; min-width: 0; }",
      ".sm-ig-badge {",
      "  display: inline-block; font-size: 10.5px; font-weight: 700; padding: 1px 7px; border-radius: 999px;",
      "  background: rgba(30, 168, 150, 0.14); color: #148b7c; margin-bottom: 4px;",
      "}",
      "[data-theme='dark'] .sm-ig-badge { color: #3ed4bf; background: rgba(45, 212, 191, 0.16); }",
      ".sm-ig-title { margin: 0; font-size: 14.5px; font-weight: 700; line-height: 1.3; }",
      ".sm-ig-desc { margin: 6px 0 0; font-size: 12.5px; line-height: 1.55; color: #567078; }",
      "[data-theme='dark'] .sm-ig-desc { color: #9ab2ba; }",
      ".sm-ig-x {",
      "  width: 26px; height: 26px; border-radius: 999px; border: 0; background: transparent;",
      "  color: #7c949c; cursor: pointer; display: inline-flex; align-items: center; justify-content: center;",
      "  flex-shrink: 0; transition: background 0.15s, color 0.15s;",
      "}",
      ".sm-ig-x:hover { background: rgba(128, 150, 160, 0.16); color: inherit; }",
      ".sm-ig-actions { display: flex; align-items: center; justify-content: flex-end; gap: 8px; margin-top: 13px; }",
      ".sm-ig-btn {",
      "  height: 33px; padding: 0 13px; border-radius: 10px; font-size: 12.5px; font-weight: 600;",
      "  text-decoration: none; border: 0; cursor: pointer; display: inline-flex; align-items: center; gap: 5px;",
      "  transition: transform 0.24s cubic-bezier(0.34, 1.56, 0.64, 1), filter 0.15s, background 0.15s;",
      "}",
      ".sm-ig-btn:active { transform: scale(0.95); }",
      ".sm-ig-btn.ghost { background: transparent; color: #6b848c; }",
      ".sm-ig-btn.ghost:hover { background: rgba(128, 150, 160, 0.14); color: inherit; }",
      ".sm-ig-btn.primary {",
      "  background: linear-gradient(135deg, #24b39e, #1a9788); color: #fff;",
      "  box-shadow: 0 8px 18px -8px rgba(26, 151, 136, 0.58);",
      "}",
      ".sm-ig-btn.primary:hover { transform: translateY(-1px); filter: brightness(1.05); }",
      "@media (max-width: 640px) { #sm-infra-guide { right: 14px; left: 14px; width: auto; bottom: 14px; } }",
    ].join("\n");
    document.head.appendChild(style);
  }

  function mountGuide() {
    if (isDismissed() || document.getElementById("sm-infra-guide")) return;
    injectStyles();

    var card = document.createElement("aside");
    card.id = "sm-infra-guide";
    card.setAttribute("role", "dialog");
    card.setAttribute("aria-label", "AI Infra 实时监控台引导");
    card.innerHTML =
      '<div class="sm-ig-top">' +
        '<div class="sm-ig-ico"><img src="/web/logo.svg" alt="" onerror="this.style.display=\'none\'"></div>' +
        '<div class="sm-ig-head">' +
          '<span class="sm-ig-badge">NEW · 公开只读展示</span>' +
          '<h3 class="sm-ig-title">SysuMirror AI Infra 监控台</h3>' +
          '<p class="sm-ig-desc">免登录实时查看 3×4090D + Spark 集群显存、动态链路拓扑、200+ t/s 解码速度与延迟分位。</p>' +
        "</div>" +
        '<button type="button" class="sm-ig-x" aria-label="关闭" title="不再提示">' +
          '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6L6 18M6 6l12 12"/></svg>' +
        "</button>" +
      "</div>" +
      '<div class="sm-ig-actions">' +
        '<button type="button" class="sm-ig-btn ghost" data-dismiss="1">暂不查看</button>' +
        '<a class="sm-ig-btn primary" href="/infra">' +
          '<span>进入 /infra 控制台</span>' +
          '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 5l7 7-7 7"/></svg>' +
        "</a>" +
      "</div>";

    function dismiss() {
      markDismissed();
      card.classList.remove("show");
      card.classList.add("hide");
      setTimeout(function () {
        if (card.parentNode) card.parentNode.removeChild(card);
      }, 280);
    }

    card.querySelector(".sm-ig-x").addEventListener("click", dismiss);
    card.querySelector("[data-dismiss]").addEventListener("click", dismiss);
    card.querySelector("a.primary").addEventListener("click", function () {
      markDismissed();
    });

    document.body.appendChild(card);
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        card.classList.add("show");
      });
    });
  }

  function schedule() {
    setTimeout(mountGuide, 750);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", schedule, { once: true });
  } else {
    schedule();
  }
})();
