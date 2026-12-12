/**
 * XSS-hardened Markdown renderer for SysuMirror AI Search.
 * - Full HTML escaping before formatting (zero raw <script>/<img>/<svg>)
 * - Strict URL allowlist (https://, http://, and DB-bound 302 /api/search/go/<14hex>)
 * - Converts inline numeric citations [1] [2] into clickable 302-tracked superscript pills
 */

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeHref(escapedUrl) {
  const u = String(escapedUrl || "").replace(/&amp;/g, "&").trim();
  if (!u || /[\u0000-\u001f\u007f\s]/.test(u) || u.startsWith("//")) return "";
  if (/^\/api\/(infra\/)?search\/go\/[a-f0-9]{14}(\?q=[^\s"<>]*)?$/.test(u)) return esc(u);
  try {
    const parsed = new URL(u);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return "";
    return esc(parsed.toString());
  } catch {
    return "";
  }
}

function inlineMd(s, sources = []) {
  const raw = String(s ?? "");
  const codes = [];
  let tokenized = raw.replace(/`([^`\n]+)`/g, (_, inner) => {
    const idx = codes.length;
    codes.push(`<code class="sm-code">${esc(inner)}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  let out = esc(tokenized);

  // Neutralize external Markdown images
  out = out.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, url) => {
    const href = safeHref(url);
    const lbl = alt || "外部图片";
    return href ? `<a class="sm-link" href="${href}" target="_blank" rel="noopener noreferrer nofollow ugc">[图片: ${lbl}]</a>` : lbl;
  });

  // Safe Markdown links
  out = out.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    const href = safeHref(url);
    if (!href) return label;
    return `<a class="sm-link" href="${href}" target="_blank" rel="noopener noreferrer nofollow ugc">${label}</a>`;
  });

  // Inline numbered citations [1] [2] -> clickable 302 tracked badges!
  out = out.replace(/\[(\d{1,2})\](?!\()/g, (m, numStr) => {
    const n = Number(numStr);
    const src = Array.isArray(sources) ? sources[n - 1] : null;
    if (!src) return m;
    const href = safeHref(src.redirect_url || src.url || "");
    const title = esc(`${src.source || "来源"} · ${src.title || ""}`);
    if (href) {
      return `<a class="sm-cite" href="${href}" target="_blank" rel="noopener noreferrer nofollow ugc" title="${title}">${n}</a>`;
    }
    return `<span class="sm-cite" title="${title}">${n}</span>`;
  });

  out = out.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
  out = out.replace(/(^|[^\w*])\*([^*\n]+)\*(?=[^\w*]|$)/g, "$1<em>$2</em>");
  out = out.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codes[Number(idx)] || "");
  return out;
}

function isTableLine(trim) {
  if (!trim.includes("|")) return false;
  if (trim.startsWith("|")) return true;
  return trim.split("|").map((x) => x.trim()).filter(Boolean).length >= 2;
}
function isTableSep(trim) {
  return /^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(trim);
}
function parseRow(trim) {
  return trim.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
}

export function renderSearchMarkdown(src, sources = []) {
  if (!src) return "";
  // Hide ---FOLLOWUPS--- marker and everything after it from rendered answer text
  const visible = String(src).split("---FOLLOWUPS---")[0].trimEnd();
  const lines = visible.replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let inCode = false;
  let codeLang = "";
  let codeBuf = [];
  let listType = null;
  let tableBuf = [];

  const flushList = () => {
    if (listType) {
      html.push(`</${listType}>`);
      listType = null;
    }
  };
  const flushCode = () => {
    html.push(`<pre class="sm-pre"><code>${esc(codeBuf.join("\n"))}</code></pre>`);
    codeBuf = [];
    codeLang = "";
  };
  const flushTable = () => {
    if (!tableBuf.length) return;
    const rows = tableBuf.map(parseRow);
    const sep = tableBuf.length >= 2 && isTableSep(tableBuf[1]);
    tableBuf = [];
    if (rows.length < 2 || !sep) {
      for (const r of rows) html.push(`<p class="sm-p">${inlineMd(r.join(" | "), sources)}</p>`);
      return;
    }
    const head = rows[0];
    html.push('<div class="sm-tbl-wrap"><table class="sm-tbl"><thead><tr>');
    for (const h of head) html.push(`<th>${inlineMd(h, sources)}</th>`);
    html.push("</tr></thead><tbody>");
    for (const r of rows.slice(2)) {
      html.push("<tr>");
      for (let i = 0; i < head.length; i++) html.push(`<td>${inlineMd(r[i] ?? "", sources)}</td>`);
      html.push("</tr>");
    }
    html.push("</tbody></table></div>");
  };

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const trim = raw.trim();
    if (trim.startsWith("```")) {
      flushList();
      flushTable();
      if (!inCode) {
        inCode = true;
        codeLang = trim.slice(3).trim();
        codeBuf = [];
      } else {
        inCode = false;
        flushCode();
      }
      continue;
    }
    if (inCode) {
      codeBuf.push(raw);
      continue;
    }
    if (!trim) {
      flushList();
      flushTable();
      continue;
    }
    if (tableBuf.length > 0 && isTableLine(trim)) {
      tableBuf.push(trim);
      continue;
    }
    if (!tableBuf.length && isTableLine(trim) && i + 1 < lines.length && isTableSep(lines[i + 1].trim())) {
      flushList();
      tableBuf.push(trim);
      continue;
    }
    flushTable();

    const hm = trim.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      flushList();
      const lvl = Math.min(5, hm[1].length + 2);
      html.push(`<h${lvl} class="sm-h">${inlineMd(hm[2], sources)}</h${lvl}>`);
      continue;
    }
    const ulm = raw.match(/^\s*[-*•]\s+(.+)$/);
    if (ulm) {
      if (listType !== "ul") {
        flushList();
        listType = "ul";
        html.push('<ul class="sm-list">');
      }
      html.push(`<li>${inlineMd(ulm[1], sources)}</li>`);
      continue;
    }
    const olm = raw.match(/^\s*\d+[.)]\s+(.+)$/);
    if (olm) {
      if (listType !== "ol") {
        flushList();
        listType = "ol";
        html.push('<ol class="sm-list">');
      }
      html.push(`<li>${inlineMd(olm[1], sources)}</li>`);
      continue;
    }
    flushList();
    html.push(`<p class="sm-p">${inlineMd(trim, sources)}</p>`);
  }
  if (inCode) flushCode();
  flushList();
  flushTable();
  return html.join("");
}
