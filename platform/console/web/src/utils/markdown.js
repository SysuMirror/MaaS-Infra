/** Safe lightweight Markdown renderer for Ops Agent responses (zero XSS, handles tables/code/lists). */

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function inlineMd(s) {
  let out = esc(s);
  out = out.replace(/`([^`]+)`/g, '<code class="md-code">$1</code>');
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  return out;
}

export function renderMarkdown(src) {
  if (!src) return "";
  const lines = String(src).replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let inCode = false;
  let codeBuf = [];
  let listType = null; // ul | ol
  let tableBuf = [];

  const flushList = () => {
    if (listType) {
      html.push(`</${listType}>`);
      listType = null;
    }
  };

  const flushTable = () => {
    if (!tableBuf.length) return;
    const rows = tableBuf.map((r) =>
      r
        .trim()
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map((c) => c.trim())
    );
    tableBuf = [];
    if (rows.length < 2) {
      for (const r of rows) html.push(`<p>${inlineMd(r.join(" | "))}</p>`);
      return;
    }
    const header = rows[0];
    const bodyStart = /^[-:\s|]+$/.test(rows[1].join("")) ? 2 : 1;
    html.push('<div class="md-tbl-wrap"><table class="md-tbl"><thead><tr>');
    for (const h of header) html.push(`<th>${inlineMd(h)}</th>`);
    html.push("</tr></thead><tbody>");
    for (const r of rows.slice(bodyStart)) {
      html.push("<tr>");
      for (let i = 0; i < header.length; i++) html.push(`<td>${inlineMd(r[i] ?? "")}</td>`);
      html.push("</tr>");
    }
    html.push("</tbody></table></div>");
  };

  for (const raw of lines) {
    if (raw.trim().startsWith("```")) {
      flushList();
      flushTable();
      if (!inCode) {
        inCode = true;
        codeBuf = [];
      } else {
        inCode = false;
        html.push(`<pre class="md-pre"><code>${esc(codeBuf.join("\n"))}</code></pre>`);
      }
      continue;
    }
    if (inCode) {
      codeBuf.push(raw);
      continue;
    }

    const trim = raw.trim();
    if (!trim) {
      flushList();
      flushTable();
      continue;
    }

    if (/^[-*_]{3,}$/.test(trim)) {
      flushList();
      flushTable();
      html.push('<hr class="md-hr" />');
      continue;
    }

    if (trim.startsWith("|") && trim.endsWith("|")) {
      flushList();
      tableBuf.push(trim);
      continue;
    }
    flushTable();

    const hm = trim.match(/^(#{1,4})\s+(.+)$/);
    if (hm) {
      flushList();
      const lvl = Math.min(4, hm[1].length + 2);
      html.push(`<h${lvl} class="md-h">${inlineMd(hm[2])}</h${lvl}>`);
      continue;
    }

    const ulm = trim.match(/^[-*•]\s+(.+)$/);
    if (ulm) {
      if (listType !== "ul") {
        flushList();
        listType = "ul";
        html.push('<ul class="md-list">');
      }
      html.push(`<li>${inlineMd(ulm[1])}</li>`);
      continue;
    }

    const olm = trim.match(/^\d+\.\s+(.+)$/);
    if (olm) {
      if (listType !== "ol") {
        flushList();
        listType = "ol";
        html.push('<ol class="md-list">');
      }
      html.push(`<li>${inlineMd(olm[1])}</li>`);
      continue;
    }

    flushList();
    html.push(`<p class="md-p">${inlineMd(trim)}</p>`);
  }

  if (inCode) html.push(`<pre class="md-pre"><code>${esc(codeBuf.join("\n"))}</code></pre>`);
  flushList();
  flushTable();
  return html.join("");
}
