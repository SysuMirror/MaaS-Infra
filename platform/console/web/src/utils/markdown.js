/**
 * Safe, rock-solid Markdown renderer for Ops Agent responses.
 * - Zero XSS (strict HTML escaping + safe URL whitelist)
 * - Protects inline code spans before bold/italic/link parsing (never mangles `a*b*c`)
 * - Supports headings, blockquotes, nested lists, loose pipe tables, HR, links,
 *   strikethrough, and fenced code blocks with language badge + copy button.
 */

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function safeHref(url) {
  const u = String(url || "").trim();
  if (/^(https?:\/\/|\/|#)/i.test(u)) return esc(u);
  return "";
}

function inlineMd(s) {
  const raw = String(s ?? "");
  // Step 1: Extract inline code spans into opaque tokens BEFORE escaping/emphasis
  const codes = [];
  let tokenized = raw.replace(/`([^`\n]+)`/g, (_, inner) => {
    const idx = codes.length;
    codes.push(`<code class="md-code">${esc(inner)}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  // Step 2: Escape HTML
  let out = esc(tokenized);

  // Step 3: Safe Markdown links [label](url)
  out = out.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    const href = safeHref(url);
    if (!href) return esc(label);
    return `<a class="md-link" href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  // Step 4: Bold, strikethrough, italic (word-safe italic avoids snake_case mangling)
  out = out.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
  out = out.replace(/(^|[^\w*])\*([^*\n]+)\*(?=[^\w*]|$)/g, "$1<em>$2</em>");

  // Step 5: Restore inline code spans
  out = out.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codes[Number(idx)] || "");
  return out;
}

function isTableLine(trim) {
  if (!trim.includes("|")) return false;
  if (trim.startsWith("|")) return true;
  // Allow loose pipe table lines like "GPU | Mem | Temp"
  const parts = trim.split("|").map((x) => x.trim()).filter(Boolean);
  return parts.length >= 2;
}

function isTableSeparator(trim) {
  return /^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(trim);
}

function parseTableRow(trim) {
  // Split on unescaped pipes (avoid splitting inside inline code)
  const s = trim.replace(/^\|/, "").replace(/\|$/, "");
  const cells = [];
  let cur = "";
  let inCode = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === "`") {
      inCode = !inCode;
      cur += ch;
    } else if (ch === "|" && !inCode) {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

export function renderMarkdown(src) {
  if (!src) return "";
  const lines = String(src).replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let inCode = false;
  let codeLang = "";
  let codeBuf = [];
  let listType = null; // ul | ol
  let quoteBuf = [];
  let tableBuf = [];

  const flushList = () => {
    if (listType) {
      html.push(`</${listType}>`);
      listType = null;
    }
  };

  const flushQuote = () => {
    if (!quoteBuf.length) return;
    html.push(`<blockquote class="md-quote">${quoteBuf.map((q) => `<p class="md-p">${inlineMd(q)}</p>`).join("")}</blockquote>`);
    quoteBuf = [];
  };

  const flushCode = () => {
    const rawCode = codeBuf.join("\n");
    const langTag = codeLang ? `<span class="md-pre-lang">${esc(codeLang)}</span>` : "<span>code</span>";
    html.push(
      `<div class="md-codeblock"><div class="md-pre-bar">${langTag}<button type="button" class="md-copy-code" data-copy-code="1">复制</button></div><pre class="md-pre"><code>${esc(rawCode)}</code></pre></div>`
    );
    codeBuf = [];
    codeLang = "";
  };

  const flushTable = () => {
    if (!tableBuf.length) return;
    const rows = tableBuf.map(parseTableRow);
    const secondIsSep = tableBuf.length >= 2 && isTableSeparator(tableBuf[1]);
    tableBuf = [];
    if (rows.length < 2 || !secondIsSep) {
      for (const r of rows) html.push(`<p class="md-p">${inlineMd(r.join(" | "))}</p>`);
      return;
    }
    const header = rows[0];
    html.push('<div class="md-tbl-wrap"><table class="md-tbl"><thead><tr>');
    for (const h of header) html.push(`<th>${inlineMd(h)}</th>`);
    html.push("</tr></thead><tbody>");
    for (const r of rows.slice(2)) {
      html.push("<tr>");
      for (let i = 0; i < header.length; i++) html.push(`<td>${inlineMd(r[i] ?? "")}</td>`);
      html.push("</tr>");
    }
    html.push("</tbody></table></div>");
  };

  for (let idx = 0; idx < lines.length; idx++) {
    const raw = lines[idx];
    const trim = raw.trim();

    if (trim.startsWith("```")) {
      flushList();
      flushQuote();
      flushTable();
      if (!inCode) {
        inCode = true;
        codeLang = trim.slice(3).trim().split(/\s+/)[0] || "";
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
      flushQuote();
      flushTable();
      continue;
    }

    if (/^[-*_]{3,}$/.test(trim)) {
      flushList();
      flushQuote();
      flushTable();
      html.push('<hr class="md-hr" />');
      continue;
    }

    // Blockquote
    const qm = trim.match(/^>\s?(.*)$/);
    if (qm) {
      flushList();
      flushTable();
      quoteBuf.push(qm[1]);
      continue;
    }
    flushQuote();

    // Pipe table detection (only start a table if current line has pipe AND next line is separator, or already inside table)
    if (tableBuf.length > 0 && isTableLine(trim)) {
      tableBuf.push(trim);
      continue;
    }
    if (tableBuf.length === 0 && isTableLine(trim) && idx + 1 < lines.length && isTableSeparator(lines[idx + 1].trim())) {
      flushList();
      tableBuf.push(trim);
      continue;
    }
    flushTable();

    // Headings (# to #####)
    const hm = trim.match(/^(#{1,5})\s+(.+)$/);
    if (hm) {
      flushList();
      const lvl = Math.min(5, hm[1].length + 2);
      html.push(`<h${lvl} class="md-h">${inlineMd(hm[2])}</h${lvl}>`);
      continue;
    }

    // Unordered list (supports indentation)
    const ulm = raw.match(/^(\s*)[-*•]\s+(.+)$/);
    if (ulm) {
      if (listType !== "ul") {
        flushList();
        listType = "ul";
        html.push('<ul class="md-list">');
      }
      const cls = ulm[1].length >= 2 ? ' class="md-li-sub"' : "";
      html.push(`<li${cls}>${inlineMd(ulm[2])}</li>`);
      continue;
    }

    // Ordered list
    const olm = raw.match(/^(\s*)\d+[.)]\s+(.+)$/);
    if (olm) {
      if (listType !== "ol") {
        flushList();
        listType = "ol";
        html.push('<ol class="md-list">');
      }
      const cls = olm[1].length >= 2 ? ' class="md-li-sub"' : "";
      html.push(`<li${cls}>${inlineMd(olm[2])}</li>`);
      continue;
    }

    flushList();
    html.push(`<p class="md-p">${inlineMd(trim)}</p>`);
  }

  if (inCode) flushCode();
  flushList();
  flushQuote();
  flushTable();
  return html.join("");
}
