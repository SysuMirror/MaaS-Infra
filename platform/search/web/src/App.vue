<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { renderSearchMarkdown } from "./utils/markdown";

const TABS = [
  { id: "ai", label: "AI 概览", apiTab: "all", ai: true },
  { id: "all", label: "全部", apiTab: "all", ai: false },
  { id: "academic", label: "学术", apiTab: "academic", ai: false },
  { id: "code", label: "代码", apiTab: "code", ai: false },
];

const ACADEMIC_DOMAINS = [
  { id: "all", label: "全部科研" },
  { id: "ai_cs", label: "AI / 计算机" },
  { id: "models_data", label: "模型与数据集" },
  { id: "bio_med", label: "生物与医学" },
  { id: "physics_chem", label: "物理与化学" },
  { id: "open_repo", label: "开放仓储" },
  { id: "scholars", label: "学者" },
];

const DEFAULT_CHIPS = [
  { query: "SGLang PagedExperts 架构", tag: "AI" },
  { query: "vLLM 显存优化与部署", tag: "AI" },
  { query: "MCP 协议开发实践", tag: "开发" },
  { query: "Docker 国内镜像加速方案", tag: "实用" },
];

const hotChips = ref([...DEFAULT_CHIPS]);

async function loadHotlist() {
  try {
    const r = await fetch("/api/search/hotlist?limit=4");
    const j = await r.json();
    if (j.ok && Array.isArray(j.data?.items) && j.data.items.length) {
      hotChips.value = j.data.items.slice(0, 4);
    }
  } catch {}
}

const queryInput = ref("");
const activeQuery = ref("");
const activeTab = ref("ai");
const academicDomain = ref("all");
const thinkingOn = ref(false);
const copiedBibUrl = ref("");
const enrichState = ref({}); // url -> { loading, oaPdfUrl, citations, notFound }
const darkTheme = ref(typeof document !== "undefined" && document.documentElement.getAttribute("data-theme") === "dark");

const HISTORY_KEY = "mirror_search_history_v1";

function loadLocalHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr.filter((x) => typeof x === "string" && x.trim()).slice(0, 8) : [];
  } catch {
    return [];
  }
}

const localHistory = ref(typeof window !== "undefined" ? loadLocalHistory() : []);
const results = ref([]);
const highlightTerms = ref([]);
const searching = ref(false);
const loadingMore = ref(false);
const currentPage = ref(1);
const hasMore = ref(false);
const sentinelEl = ref(null);
let io = null;
const errorMsg = ref("");

// Live autocomplete dropdown
const suggestions = ref([]);
const sugOpen = ref(false);
const sugIdx = ref(-1);
let sugTimer = null;

// AI Overview multi-turn conversation
const aiTurns = ref([]);
const followupInput = ref("");
let activeAbort = null;

// Clean AI Streaming Reader modal
const previewDoc = ref(null);
const previewMode = ref("summary"); // summary | raw
let previewAbort = null;

// MCP Integration modal
const mcpOpen = ref(false);
const mcpTab = ref("cursor");
const mcpCopied = ref("");
const mcpEndpoint = computed(() =>
  typeof window !== "undefined" ? `${window.location.origin}/api/search/mcp` : "https://ai.ssemarket.cn/api/search/mcp"
);
const mcpSnippets = computed(() => {
  const ep = mcpEndpoint.value;
  return {
    cursor: JSON.stringify(
      {
        mcpServers: {
          "mirror-search": {
            type: "http",
            url: ep,
          },
        },
      },
      null,
      2
    ),
    cli: `# Claude Code\nclaude mcp add --transport http mirror-search ${ep}\n\n# OpenAI Codex (~/.codex/config.toml)\n[mcp_servers.mirror_search]\nurl = "${ep}"`,
    curl: `curl -sS -X POST "${ep}" \\\n  -H "Content-Type: application/json" \\\n  -H "X-MCP-Client: my-agent/1.0" \\\n  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"web_search","arguments":{"query":"SGLang PagedExperts","count":5}}}'`,
  };
});

async function copyMcp(text, key) {
  try {
    await navigator.clipboard.writeText(text);
    mcpCopied.value = key;
    setTimeout(() => {
      if (mcpCopied.value === key) mcpCopied.value = "";
    }, 1800);
  } catch {}
}

const isLanding = computed(() => !activeQuery.value);
const anyAiStreaming = computed(() => aiTurns.value.some((t) => t.streaming));

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function highlightSnippet(text) {
  let safe = escHtml(text || "");
  const terms = (highlightTerms.value || []).filter((t) => t && t.length >= 2).slice(0, 6);
  if (!terms.length) return safe;
  const pat = terms.map((t) => escHtml(t).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
  try {
    return safe.replace(new RegExp(`(${pat})`, "gi"), '<strong class="sr-kw">$1</strong>');
  } catch {
    return safe;
  }
}

function toggleTheme() {
  darkTheme.value = !darkTheme.value;
  if (darkTheme.value) {
    document.documentElement.setAttribute("data-theme", "dark");
    localStorage.setItem("sse_search_theme", "dark");
  } else {
    document.documentElement.removeAttribute("data-theme");
    localStorage.setItem("sse_search_theme", "light");
  }
}

function saveLocalHistory(q) {
  const clean = String(q || "").trim();
  if (!clean) return;
  const next = [clean, ...localHistory.value.filter((x) => x.toLowerCase() !== clean.toLowerCase())].slice(0, 8);
  localHistory.value = next;
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(next)); } catch {}
}

function removeLocalHistory(q) {
  const next = localHistory.value.filter((x) => x !== q);
  localHistory.value = next;
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(next)); } catch {}
}

function clearLocalHistory() {
  localHistory.value = [];
  try { localStorage.removeItem(HISTORY_KEY); } catch {}
}

function goHome() {
  stopStream();
  activeQuery.value = "";
  queryInput.value = "";
  results.value = [];
  aiTurns.value = [];
  errorMsg.value = "";
  const url = new URL(window.location.href);
  url.searchParams.delete("q");
  url.searchParams.delete("tab");
  window.history.replaceState({}, "", url.pathname);
}

function stopStream() {
  if (activeAbort) {
    try { activeAbort.abort(); } catch {}
    activeAbort = null;
  }
  for (const t of aiTurns.value) t.streaming = false;
}

function fetchSuggestions(val) {
  clearTimeout(sugTimer);
  const v = String(val || "").trim();
  if (v.length < 2) {
    // Only show THIS browser's own localStorage history when input is empty/short (zero cross-user leakage)
    suggestions.value = localHistory.value
      .filter((h) => !v || h.toLowerCase().includes(v.toLowerCase()))
      .slice(0, 6)
      .map((h) => ({ text: h, kind: "local_history" }));
    sugIdx.value = -1;
    return;
  }
  sugTimer = setTimeout(async () => {
    try {
      const r = await fetch(`/api/search/suggest?q=${encodeURIComponent(v)}&limit=6`);
      const j = await r.json();
      if (j.ok && Array.isArray(j.data)) {
        suggestions.value = j.data;
        sugIdx.value = -1;
      }
    } catch {}
  }, 110);
}

function onInputFocus() {
  sugOpen.value = true;
  fetchSuggestions(queryInput.value);
}

function onInputBlur() {
  setTimeout(() => { sugOpen.value = false; }, 160);
}

function onInputKeydown(e) {
  if (!sugOpen.value || !suggestions.value.length) return;
  if (e.key === "ArrowDown") {
    e.preventDefault();
    sugIdx.value = (sugIdx.value + 1) % suggestions.value.length;
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    sugIdx.value = (sugIdx.value - 1 + suggestions.value.length) % suggestions.value.length;
  } else if (e.key === "Escape") {
    sugOpen.value = false;
  } else if (e.key === "Enter" && sugIdx.value >= 0) {
    e.preventDefault();
    const hit = suggestions.value[sugIdx.value];
    sugOpen.value = false;
    if (hit) submitSearch(hit.text);
  }
}

function pickSuggestion(item) {
  sugOpen.value = false;
  if (item?.text) submitSearch(item.text);
}

function syncUrl(q, tab) {
  const url = new URL(window.location.href);
  if (q) url.searchParams.set("q", q);
  else url.searchParams.delete("q");
  if (tab && tab !== "ai") url.searchParams.set("tab", tab);
  else url.searchParams.delete("tab");
  if (tab === "academic" && academicDomain.value && academicDomain.value !== "all") {
    url.searchParams.set("domain", academicDomain.value);
  } else {
    url.searchParams.delete("domain");
  }
  window.history.replaceState({}, "", url.pathname + url.search);
}

async function copyBibtex(item) {
  const key = item.url || item.doc_id;
  let bib = item.academic?.bibtex || "";
  if (!bib && (item.academic?.doi || item.academic?.arxiv_id)) {
    try {
      const r = await fetch("/api/search/academic/enrich", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doi: item.academic?.doi || "", arxiv_id: item.academic?.arxiv_id || "", url: item.url, title: item.title }),
      });
      const j = await r.json();
      if (j.ok && j.data?.bibtex) {
        bib = j.data.bibtex;
        if (item.academic) item.academic.bibtex = bib;
      }
    } catch {}
  }
  if (!bib) return;
  try {
    await navigator.clipboard.writeText(bib);
    copiedBibUrl.value = key;
    setTimeout(() => {
      if (copiedBibUrl.value === key) copiedBibUrl.value = "";
    }, 1800);
  } catch {}
}

async function lookupFreePdf(item) {
  const key = item.url || item.doc_id;
  const cur = enrichState.value[key];
  if (cur?.loading) return;
  if (cur?.oaPdfUrl) {
    window.open(cur.oaPdfUrl, "_blank", "noopener,noreferrer");
    return;
  }
  enrichState.value = { ...enrichState.value, [key]: { loading: true, oaPdfUrl: "", notFound: false } };
  try {
    const r = await fetch("/api/search/academic/enrich", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doi: item.academic?.doi || "",
        arxiv_id: item.academic?.arxiv_id || "",
        url: item.url || "",
        title: item.title || "",
      }),
    });
    const j = await r.json();
    const pdf = j.ok ? (j.data?.oa_pdf_url || "") : "";
    if (j.ok && j.data?.bibtex && item.academic) item.academic.bibtex = j.data.bibtex;
    enrichState.value = {
      ...enrichState.value,
      [key]: { loading: false, oaPdfUrl: pdf, notFound: !pdf },
    };
    if (pdf && item.academic) item.academic.pdf_url = pdf;
  } catch {
    enrichState.value = { ...enrichState.value, [key]: { loading: false, oaPdfUrl: "", notFound: true } };
  }
}

async function selectAcademicDomain(domId) {
  if (academicDomain.value === domId) return;
  academicDomain.value = domId;
  if (activeQuery.value) {
    syncUrl(activeQuery.value, "academic");
    await runClassicSearch(activeQuery.value, "academic", 1);
  }
}

async function runClassicSearch(q, apiTab, page = 1) {
  const isAppend = page > 1;
  if (isAppend) loadingMore.value = true;
  else {
    searching.value = true;
    errorMsg.value = "";
    currentPage.value = 1;
    hasMore.value = false;
  }
  try {
    const excludeUrls = isAppend ? results.value.map((r) => r.url).filter(Boolean) : [];
    const r = await fetch("/api/search/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: q,
        tab: apiTab,
        domain: apiTab === "academic" ? academicDomain.value : "all",
        count: 10,
        page,
        exclude_urls: excludeUrls,
      }),
    });
    const j = await r.json();
    if (!r.ok || !j.ok) {
      if (!isAppend) {
        errorMsg.value = j.error || `请求失败 (${r.status})`;
        results.value = [];
      }
      hasMore.value = false;
      return;
    }
    const incoming = j.data?.results || [];
    if (isAppend) {
      const seen = new Set(results.value.map((x) => x.url));
      const fresh = incoming.filter((x) => !seen.has(x.url));
      results.value = [...results.value, ...fresh];
      currentPage.value = page;
      hasMore.value = Boolean(j.data?.has_more) && fresh.length > 0 && page < 5;
    } else {
      results.value = incoming;
      highlightTerms.value = j.data?.highlight_terms || [];
      currentPage.value = 1;
      hasMore.value = Boolean(j.data?.has_more) && incoming.length > 0;
    }
  } catch (e) {
    if (!isAppend) errorMsg.value = String(e?.message || e);
    hasMore.value = false;
  } finally {
    searching.value = false;
    loadingMore.value = false;
  }
}

async function loadMore() {
  if (!activeQuery.value || !hasMore.value || loadingMore.value || searching.value) return;
  const tabObj = TABS.find((t) => t.id === activeTab.value) || TABS[0];
  await runClassicSearch(activeQuery.value, tabObj.apiTab, currentPage.value + 1);
}

function setupObserver() {
  if (io) {
    io.disconnect();
    io = null;
  }
  if (!sentinelEl.value || typeof IntersectionObserver === "undefined") return;
  io = new IntersectionObserver(
    (entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        loadMore();
      }
    },
    { rootMargin: "220px 0px" }
  );
  io.observe(sentinelEl.value);
}

watch(sentinelEl, () => nextTick(setupObserver));
onBeforeUnmount(() => { if (io) io.disconnect(); });

async function streamAiTurn(q, apiTab, isFollowup = false) {
  stopStream();
  errorMsg.value = "";
  const turn = ref({
    id: `t-${Date.now()}`,
    q,
    stage: "正在搜索相关资料…",
    thinking: "",
    showThink: false,
    answer: "",
    sources: [],
    followups: [],
    streaming: true,
    error: "",
  }).value;

  if (!isFollowup) aiTurns.value = [turn];
  else aiTurns.value.push(turn);

  const history = [];
  if (isFollowup) {
    for (const prev of aiTurns.value.slice(0, -1)) {
      history.push({ role: "user", content: prev.q });
      if (prev.answer) history.push({ role: "assistant", content: prev.answer.split("---FOLLOWUPS---")[0].slice(0, 1800) });
    }
  }

  const ctrl = new AbortController();
  activeAbort = ctrl;
  searching.value = !isFollowup;

  try {
    const res = await fetch("/api/search/ai", {
      method: "POST",
      signal: ctrl.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, tab: apiTab, thinking: thinkingOn.value, history }),
    });
    if (!res.ok || !res.body) {
      const errJ = await res.json().catch(() => ({}));
      turn.error = errJ.error || `请求失败 (${res.status})`;
      turn.streaming = false;
      searching.value = false;
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const blk of parts) {
        let evName = "message";
        const dataLines = [];
        for (const ln of blk.split("\n")) {
          if (ln.startsWith("event:")) evName = ln.slice(6).trim();
          else if (ln.startsWith("data:")) dataLines.push(ln.slice(5).trim());
        }
        if (!dataLines.length) continue;
        let d;
        try { d = JSON.parse(dataLines.join("\n")); } catch { continue; }
        if (evName === "stage") {
          turn.stage = d.label || "";
        } else if (evName === "sources") {
          turn.sources = d.results || [];
          if (!isFollowup) {
            results.value = turn.sources;
            highlightTerms.value = d.meta?.highlight_terms || activeQuery.value.split(/\s+/).filter((x) => x.length >= 2);
            currentPage.value = 1;
            hasMore.value = turn.sources.length > 0;
            searching.value = false;
            nextTick(setupObserver);
          }
        } else if (evName === "thinking") {
          turn.thinking += d.delta || "";
        } else if (evName === "delta") {
          turn.stage = "";
          turn.answer += d.delta || "";
        } else if (evName === "followups") {
          turn.followups = d.items || [];
        } else if (evName === "error") {
          turn.error = d.message || "生成失败";
        }
      }
    }
  } catch (e) {
    if (e?.name !== "AbortError") turn.error = String(e?.message || e);
  } finally {
    turn.streaming = false;
    searching.value = false;
    if (activeAbort === ctrl) activeAbort = null;
  }
}

async function submitSearch(customQ = null, customTab = null) {
  const q = String(customQ ?? queryInput.value).trim();
  if (!q) return;
  sugOpen.value = false;
  saveLocalHistory(q);
  queryInput.value = q;
  activeQuery.value = q;
  if (customTab) activeTab.value = customTab;
  const tabObj = TABS.find((t) => t.id === activeTab.value) || TABS[0];
  syncUrl(q, tabObj.id);
  previewDoc.value = null;

  if (tabObj.ai) {
    await streamAiTurn(q, tabObj.apiTab, false);
  } else {
    stopStream();
    aiTurns.value = [];
    await runClassicSearch(q, tabObj.apiTab);
  }
}

async function switchTab(tabId) {
  if (activeTab.value === tabId) return;
  activeTab.value = tabId;
  if (activeQuery.value) await submitSearch(activeQuery.value, tabId);
}

async function submitFollowup(customText = null) {
  const q = String(customText ?? followupInput.value).trim();
  if (!q || anyAiStreaming.value) return;
  followupInput.value = "";
  const tabObj = TABS.find((t) => t.id === activeTab.value) || TABS[0];
  await streamAiTurn(q, tabObj.apiTab, true);
  await nextTick();
}

function closeReader() {
  if (previewAbort) {
    try { previewAbort.abort(); } catch {}
    previewAbort = null;
  }
  previewDoc.value = null;
}

async function openReader(item) {
  if (!item?.url) return;
  closeReader();
  previewMode.value = "summary";
  const doc = ref({
    title: item.title,
    siteName: item.site_name,
    displayPath: item.display_path,
    faviconUrl: item.favicon_url,
    redirectUrl: item.redirect_url || item.url,
    stage: "正在安全访问目标网页并校验正文…",
    summary: "",
    rawText: "",
    unavailableReason: "",
    fallbackSnippet: item.snippet || "",
    streaming: true,
    error: "",
  }).value;
  previewDoc.value = doc;

  const ctrl = new AbortController();
  previewAbort = ctrl;
  try {
    const res = await fetch("/api/search/summarize", {
      method: "POST",
      signal: ctrl.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: item.url, query: activeQuery.value || "", snippet: item.snippet || "" }),
    });
    if (!res.ok || !res.body) {
      const errJ = await res.json().catch(() => ({}));
      doc.error = errJ.error || `无法读取该页面 (${res.status})`;
      doc.streaming = false;
      doc.stage = "";
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const blk of parts) {
        let evName = "message";
        const dataLines = [];
        for (const ln of blk.split("\n")) {
          if (ln.startsWith("event:")) evName = ln.slice(6).trim();
          else if (ln.startsWith("data:")) dataLines.push(ln.slice(5).trim());
        }
        if (!dataLines.length) continue;
        let d;
        try { d = JSON.parse(dataLines.join("\n")); } catch { continue; }
        if (evName === "stage") {
          doc.stage = d.label || "";
        } else if (evName === "meta") {
          if (d.title) doc.title = d.title;
          doc.rawText = d.raw_text || "";
        } else if (evName === "delta") {
          doc.stage = "";
          doc.summary += d.delta || "";
        } else if (evName === "unavailable") {
          doc.stage = "";
          doc.unavailableReason = d.reason || "该页面受站点访问限制，暂无法直接速览。";
          if (d.snippet) doc.fallbackSnippet = d.snippet;
        } else if (evName === "error") {
          doc.error = d.message || "速览失败";
        }
      }
    }
  } catch (e) {
    if (e?.name !== "AbortError") doc.error = String(e?.message || e);
  } finally {
    doc.streaming = false;
    doc.stage = "";
    if (previewAbort === ctrl) previewAbort = null;
  }
}

onMounted(() => {
  loadHotlist();
  const params = new URLSearchParams(window.location.search);
  const q = params.get("q");
  const tab = params.get("tab");
  const dom = params.get("domain");
  if (tab && TABS.some((t) => t.id === tab)) activeTab.value = tab;
  if (dom && ACADEMIC_DOMAINS.some((d) => d.id === dom)) academicDomain.value = dom;
  if (q && q.trim()) submitSearch(q.trim(), activeTab.value);
});
</script>

<template>
  <div class="sr-app" :class="{ landing: isLanding }">
    <!-- Minimal Header -->
    <header class="sr-header" :class="{ sticky: !isLanding }">
      <div class="sr-header-inner">
        <div class="sr-header-left">
          <button type="button" class="sr-brand" @click="goHome">
            <img :src="'/web/logo.svg'" alt="Mirror" class="sr-logo" />
            <span class="sr-wordmark">Mirror</span>
          </button>

          <!-- Sculpted Omnibox in Results Mode -->
          <div v-if="!isLanding" class="sr-omni-wrap compact">
            <form class="sr-omnibox compact" @submit.prevent="submitSearch()">
              <svg class="sr-search-ico" viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2">
                <circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" />
              </svg>
              <input
                v-model="queryInput"
                type="text"
                class="sr-input"
                placeholder="搜索任何内容…"
                autocomplete="off"
                @focus="onInputFocus"
                @blur="onInputBlur"
                @input="fetchSuggestions(queryInput)"
                @keydown="onInputKeydown"
              />
              <button v-if="queryInput" type="button" class="sr-clear" aria-label="清空" @click="queryInput = ''">×</button>
              <button type="submit" class="sr-submit" aria-label="搜索">
                <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.2">
                  <path d="M5 12h14M13 6l6 6-6 6" />
                </svg>
              </button>
            </form>
            <div v-if="sugOpen && suggestions.length" class="sr-sug-pop">
              <button
                v-for="(sg, sgi) in suggestions"
                :key="sg.text"
                type="button"
                class="sr-sug-row"
                :class="{ active: sgi === sugIdx }"
                @mousedown.prevent="pickSuggestion(sg)"
              >
                <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" class="sr-sug-ico">
                  <circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" />
                </svg>
                <span class="sr-sug-txt">{{ sg.text }}</span>
              </button>
            </div>
          </div>
        </div>

        <nav class="sr-nav">
          <button type="button" class="sr-mcp-btn" title="通过 MCP 协议接入搜索中台" @click="mcpOpen = true">
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22v-5" /><path d="M9 8V2" /><path d="M15 8V2" /><path d="M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z" />
            </svg>
            <span>MCP</span>
          </button>
          <button type="button" class="sr-theme-btn" :title="darkTheme ? '浅色外观' : '深色外观'" @click="toggleTheme">
            <svg v-if="darkTheme" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.9">
              <circle cx="12" cy="12" r="4" /><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41" />
            </svg>
            <svg v-else viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.9">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
            </svg>
          </button>
        </nav>
      </div>

      <!-- Google-Clean Horizontal Tabs -->
      <div v-if="!isLanding" class="sr-tabs-bar">
        <div class="sr-tabs-inner">
          <button
            v-for="t in TABS"
            :key="t.id"
            type="button"
            class="sr-tab"
            :class="{ active: activeTab === t.id, ai: t.ai }"
            @click="switchTab(t.id)"
          >
            <svg v-if="t.ai" viewBox="0 0 24 24" width="13" height="13" fill="currentColor">
              <path d="M12 2l2.3 6.9L21 12l-6.7 2.4L12 22l-2.3-7.6L3 12l6.7-3.1z" />
            </svg>
            <span>{{ t.label }}</span>
          </button>
          <button
            v-if="activeTab === 'ai'"
            type="button"
            class="sr-think-toggle"
            :class="{ on: thinkingOn }"
            @click="thinkingOn = !thinkingOn"
          >
            深度思考
          </button>
        </div>
        <div v-if="activeTab === 'academic'" class="sr-acad-domains">
          <button
            v-for="d in ACADEMIC_DOMAINS"
            :key="d.id"
            type="button"
            class="sr-acad-dom"
            :class="{ active: academicDomain === d.id }"
            @click="selectAcademicDomain(d.id)"
          >
            {{ d.label }}
          </button>
        </div>
      </div>
    </header>

    <!-- ================= SERENE MINIMALIST LANDING ================= -->
    <main v-if="isLanding" class="sr-hero">
      <div class="sr-hero-logo-wrap">
        <img :src="'/web/logo.svg'" alt="Mirror" class="sr-hero-logo" />
        <h1 class="sr-hero-title">Mirror <span class="sr-hero-accent">Search</span></h1>
      </div>

      <div class="sr-omni-wrap hero-wrap">
        <form class="sr-omnibox hero-box" @submit.prevent="submitSearch()">
          <svg class="sr-search-ico" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" />
          </svg>
          <input
            v-model="queryInput"
            type="text"
            class="sr-input"
            placeholder="搜索网页、论文、代码，或向 AI 提问…"
            autofocus
            autocomplete="off"
            @focus="onInputFocus"
            @blur="onInputBlur"
            @input="fetchSuggestions(queryInput)"
            @keydown="onInputKeydown"
          />
          <button v-if="queryInput" type="button" class="sr-clear" aria-label="清空" @click="queryInput = ''">×</button>
          <button
            type="button"
            class="sr-ai-switch"
            :class="{ on: activeTab === 'academic' }"
            title="切换科研学术检索模式"
            @click="activeTab = activeTab === 'academic' ? 'ai' : 'academic'"
          >
            <span>学术</span>
          </button>
          <button
            type="button"
            class="sr-ai-switch"
            :class="{ on: activeTab === 'ai' }"
            title="切换 AI 概览模式"
            @click="activeTab = activeTab === 'ai' ? 'all' : 'ai'"
          >
            <svg viewBox="0 0 24 24" width="13" height="13" fill="currentColor">
              <path d="M12 2l2.3 6.9L21 12l-6.7 2.4L12 22l-2.3-7.6L3 12l6.7-3.1z" />
            </svg>
            <span>AI</span>
          </button>
          <button type="submit" class="sr-submit lg" :disabled="!queryInput.trim()" aria-label="搜索">
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2">
              <path d="M5 12h14M13 6l6 6-6 6" />
            </svg>
          </button>
        </form>

        <div v-if="sugOpen && suggestions.length" class="sr-sug-pop hero">
          <button
            v-for="(sg, sgi) in suggestions"
            :key="sg.text"
            type="button"
            class="sr-sug-row"
            :class="{ active: sgi === sugIdx }"
            @mousedown.prevent="pickSuggestion(sg)"
          >
            <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" class="sr-sug-ico">
              <circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" />
            </svg>
            <span class="sr-sug-txt">{{ sg.text }}</span>
          </button>
        </div>
      </div>

      <!-- Curated, Compliance-Audited & Ranked Hotlist Recommendations (Clean Text Only, No Tag Clutter) -->
      <div class="sr-hero-chips">
        <button
          v-for="c in hotChips"
          :key="c.query"
          type="button"
          class="sr-chip"
          @click="submitSearch(c.query)"
        >
          {{ c.query }}
        </button>
      </div>

      <!-- Per-Browser Local Search History (Strictly Private to This Browser's localStorage) -->
      <div v-if="localHistory.length" class="sr-trending">
        <span class="sr-trend-lbl">最近搜索</span>
        <span v-for="hq in localHistory.slice(0, 5)" :key="hq" class="sr-hist-pill">
          <button type="button" class="sr-hist-go" @click="submitSearch(hq)">{{ hq.slice(0, 22) }}</button>
          <button type="button" class="sr-hist-del" aria-label="删除" @click.stop="removeLocalHistory(hq)">×</button>
        </span>
        <button type="button" class="sr-hist-clear" @click="clearLocalHistory">清空</button>
      </div>
    </main>

    <!-- ================= CLEAN GOOGLE-STANDARD RESULTS VIEW ================= -->
    <main v-else class="sr-serp">
      <div v-if="errorMsg" class="sr-alert">{{ errorMsg }}</div>

      <!-- Luminous AI Overview Card -->
      <section v-if="activeTab === 'ai' && aiTurns.length" class="sr-ai-card">
        <div class="sr-ai-head">
          <div class="sr-ai-title">
            <span class="sr-ai-gem">
              <svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor">
                <path d="M12 2l2.3 6.9L21 12l-6.7 2.4L12 22l-2.3-7.6L3 12l6.7-3.1z" />
              </svg>
            </span>
            <span>AI 概览</span>
          </div>
          <button v-if="anyAiStreaming" type="button" class="sr-stop-btn" @click="stopStream">停止生成</button>
        </div>

        <div v-for="(turn, idx) in aiTurns" :key="turn.id" class="sr-ai-turn" :class="{ followup: idx > 0 }">
          <div v-if="idx > 0" class="sr-ai-fq">{{ turn.q }}</div>

          <!-- Source Cards with Real Site Favicons -->
          <div v-if="turn.sources.length" class="sr-sources-strip">
            <a
              v-for="(src, sIdx) in turn.sources.slice(0, 6)"
              :key="src.doc_id || src.url"
              :href="src.redirect_url || src.url"
              target="_blank"
              rel="noopener noreferrer nofollow ugc"
              class="sr-src-card"
            >
              <div class="sr-src-head">
                <img :src="src.favicon_url" :alt="src.site_name" class="sr-src-fav" width="16" height="16" />
                <span class="sr-src-site">{{ src.site_name }}</span>
                <span class="sr-src-idx">{{ sIdx + 1 }}</span>
              </div>
              <div class="sr-src-title">{{ src.title }}</div>
            </a>
          </div>

          <div v-if="turn.stage && turn.streaming" class="sr-stage">
            <span class="sr-dot-pulse"></span>
            <span>{{ turn.stage }}</span>
          </div>

          <div v-if="turn.thinking" class="sr-think-fold">
            <button type="button" class="sr-think-btn" @click="turn.showThink = !turn.showThink">
              <span>{{ turn.streaming && !turn.answer ? "正在思考…" : "思考过程" }}</span>
              <span>{{ turn.showThink ? "▾" : "▸" }}</span>
            </button>
            <pre v-if="turn.showThink" class="sr-think-body">{{ turn.thinking }}</pre>
          </div>

          <div v-if="turn.error" class="sr-alert">{{ turn.error }}</div>

          <div
            v-if="turn.answer"
            class="sr-md"
            v-html="renderSearchMarkdown(turn.answer, turn.sources)"
          ></div>
        </div>

        <!-- Multi-Turn Follow-up Strip -->
        <div v-if="!anyAiStreaming" class="sr-followup-area">
          <div v-if="aiTurns[aiTurns.length - 1]?.followups?.length" class="sr-fu-chips">
            <button
              v-for="fq in aiTurns[aiTurns.length - 1].followups"
              :key="fq"
              type="button"
              class="sr-fu-chip"
              @click="submitFollowup(fq)"
            >
              <span>{{ fq }}</span>
              <span class="sr-fu-arr">→</span>
            </button>
          </div>
          <form class="sr-fu-form" @submit.prevent="submitFollowup()">
            <input
              v-model="followupInput"
              type="text"
              class="sr-fu-input"
              placeholder="继续追问…"
              autocomplete="off"
            />
            <button type="submit" class="sr-submit sm" :disabled="!followupInput.trim()" aria-label="发送追问">
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.2">
                <path d="M5 12h14M13 6l6 6-6 6" />
              </svg>
            </button>
          </form>
        </div>
      </section>

      <!-- Loading Skeleton -->
      <div v-if="searching && !results.length" class="sr-skel-list">
        <div v-for="n in 4" :key="n" class="sr-skel">
          <div class="sr-sk-line sm"></div>
          <div class="sr-sk-line lg"></div>
          <div class="sr-sk-line md"></div>
        </div>
      </div>

      <!-- Authentic Standard Search Engine Results (Google/Bing/Baidu SERP Anatomy) -->
      <section v-else class="sr-results">
        <div v-if="!results.length && !searching" class="sr-empty">
          没有找到相关结果，试试调整关键词。
        </div>

        <article v-for="item in results" :key="item.doc_id || item.url" class="sr-item">
          <!-- Row 1: Real Target Favicon + Site Name + Clean Breadcrumb -->
          <div class="sr-item-cite">
            <span class="sr-fav-ring">
              <img :src="item.favicon_url" :alt="item.site_name" class="sr-fav-img" width="18" height="18" loading="lazy" />
            </span>
            <div class="sr-cite-meta">
              <span class="sr-site-name">{{ item.site_name }}</span>
              <span class="sr-breadcrumb">{{ item.display_path }}</span>
            </div>
            <button type="button" class="sr-read-btn" @click="openReader(item)">速览</button>
          </div>

          <!-- Row 2: Classic Prominent Title -->
          <h3 class="sr-item-title">
            <a
              v-if="item.redirect_url || (!item.is_local_doc && String(item.url || '').startsWith('http'))"
              :href="item.redirect_url || item.url"
              target="_blank"
              rel="noopener noreferrer nofollow ugc"
            >
              {{ item.title }}
            </a>
            <button v-else type="button" class="sr-doc-link" @click="openReader(item)">
              {{ item.title }}
            </button>
          </h3>

          <!-- Row 3: Clean Snippet with Subtle Bold Keywords -->
          <p class="sr-item-snip">
            <span v-if="item.published" class="sr-date">{{ item.published.slice(0, 10) }} — </span>
            <span v-html="highlightSnippet(item.snippet)"></span>
          </p>

          <!-- Row 4: Structured Scholarly Metadata & Actions (Only on Academic / Model / Dataset Hits) -->
          <div v-if="item.academic" class="sr-acad-bar">
            <span v-if="item.academic.venue" class="sr-acad-pill venue">{{ item.academic.venue }}</span>
            <span v-if="item.academic.year" class="sr-acad-meta">{{ item.academic.year }}</span>
            <span v-if="item.academic.authors?.length" class="sr-acad-meta authors">
              {{ item.academic.authors.slice(0, 2).join(", ") }}{{ item.academic.authors.length > 2 ? " et al." : "" }}
            </span>
            <span v-if="typeof item.academic.citations === 'number'" class="sr-acad-meta">
              被引 {{ item.academic.citations.toLocaleString() }}
            </span>
            <span class="sr-acad-actions">
              <a
                v-if="item.academic.pdf_url"
                :href="item.academic.pdf_url"
                target="_blank"
                rel="noopener noreferrer nofollow ugc"
                class="sr-acad-btn"
              >
                PDF ↗
              </a>
              <button
                v-else-if="item.academic.doi"
                type="button"
                class="sr-acad-btn"
                :disabled="enrichState[item.url || item.doc_id]?.loading"
                @click="lookupFreePdf(item)"
              >
                {{
                  enrichState[item.url || item.doc_id]?.loading
                    ? "查找中…"
                    : enrichState[item.url || item.doc_id]?.notFound
                      ? "暂无免费 OA"
                      : "找免费 PDF"
                }}
              </button>
              <a
                v-if="item.academic.code_url"
                :href="item.academic.code_url"
                target="_blank"
                rel="noopener noreferrer nofollow ugc"
                class="sr-acad-btn"
              >
                代码 ↗
              </a>
              <button
                v-if="item.academic.bibtex || item.academic.doi || item.academic.arxiv_id"
                type="button"
                class="sr-acad-btn"
                @click="copyBibtex(item)"
              >
                {{ copiedBibUrl === (item.url || item.doc_id) ? "已复制 ✓" : "BibTeX" }}
              </button>
            </span>
          </div>
        </article>

        <!-- Automatic Infinite-Scroll Pagination Sentinel + Manual Load More -->
        <div v-if="results.length" ref="sentinelEl" class="sr-pager">
          <div v-if="loadingMore" class="sr-stage">
            <span class="sr-dot-pulse"></span>
            <span>正在加载更多结果…</span>
          </div>
          <button v-else-if="hasMore" type="button" class="sr-more-btn" @click="loadMore">
            加载更多结果
          </button>
          <span v-else class="sr-end-cap">已显示全部相关结果</span>
        </div>
      </section>
    </main>

    <!-- MCP Integration Modal -->
    <div v-if="mcpOpen" class="sr-modal-mask" @click.self="mcpOpen = false">
      <div class="sr-mcp-modal" role="dialog" aria-label="MCP 搜索接入">
        <div class="sr-mcp-head">
          <div class="sr-mcp-title-row">
            <span class="sr-mcp-ico">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 22v-5" /><path d="M9 8V2" /><path d="M15 8V2" /><path d="M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z" />
              </svg>
            </span>
            <div>
              <div class="sr-mcp-title">MCP 搜索接入</div>
              <div class="sr-mcp-sub">标准 MCP Streamable HTTP · JSON-RPC 2.0，供外部 Agent 快速接入检索能力</div>
            </div>
          </div>
          <button type="button" class="sr-theme-btn" aria-label="关闭" @click="mcpOpen = false">×</button>
        </div>

        <div class="sr-mcp-body">
          <div class="sr-mcp-sec-lbl">服务地址</div>
          <div class="sr-mcp-ep-row">
            <code class="sr-mcp-ep">{{ mcpEndpoint }}</code>
            <button type="button" class="sr-mcp-copy" @click="copyMcp(mcpEndpoint, 'ep')">
              {{ mcpCopied === "ep" ? "已复制" : "复制" }}
            </button>
          </div>

          <div class="sr-mcp-tabs">
            <button type="button" class="sr-mcp-tab" :class="{ active: mcpTab === 'cursor' }" @click="mcpTab = 'cursor'">
              Cursor / Windsurf
            </button>
            <button type="button" class="sr-mcp-tab" :class="{ active: mcpTab === 'cli' }" @click="mcpTab = 'cli'">
              Claude Code / Codex
            </button>
            <button type="button" class="sr-mcp-tab" :class="{ active: mcpTab === 'curl' }" @click="mcpTab = 'curl'">
              cURL 测试
            </button>
          </div>

          <div class="sr-mcp-code-wrap">
            <button type="button" class="sr-mcp-copy float" @click="copyMcp(mcpSnippets[mcpTab], 'code')">
              {{ mcpCopied === "code" ? "已复制" : "复制配置" }}
            </button>
            <pre class="sr-mcp-code"><code>{{ mcpSnippets[mcpTab] }}</code></pre>
          </div>

          <div class="sr-mcp-sec-lbl" style="margin-top:16px">可用工具</div>
          <div class="sr-mcp-tools">
            <div class="sr-mcp-tool">
              <code>web_search</code>
              <span>中英文网页检索，支持翻页与 <code>site:</code> / <code>"短语"</code> / <code>-排除</code> 语法</span>
            </div>
            <div class="sr-mcp-tool">
              <code>academic_search</code>
              <span>20 个官方科研库聚合检索（论文 / 模型 / 数据集 / 蛋白 / 化学 / 物理 / 学者）</span>
            </div>
            <div class="sr-mcp-tool">
              <code>paper_enrich</code>
              <span>按 DOI / arXiv ID 查免费 OA PDF（Unpaywall）、引文（OpenCitations）与 BibTeX</span>
            </div>
            <div class="sr-mcp-tool">
              <code>web_fetch</code>
              <span>零 JS 安全抓取公开网页纯文本正文</span>
            </div>
            <div class="sr-mcp-tool">
              <code>search_suggest</code>
              <span>获取实时搜索联想建议</span>
            </div>
          </div>

          <div class="sr-mcp-foot">
            所有 MCP 请求将自动归档留痕，单 IP 限流 60 次/分钟。
          </div>
        </div>
      </div>
    </div>

    <!-- Clean AI Streaming Reader Drawer -->
    <div v-if="previewDoc" class="sr-modal-mask" @click.self="closeReader">
      <div class="sr-reader" role="dialog" aria-label="网页 AI 速览">
        <div class="sr-reader-head">
          <img :src="previewDoc.faviconUrl" :alt="previewDoc.siteName" class="sr-fav-img" width="20" height="20" />
          <div style="min-width:0;flex:1">
            <div class="sr-reader-title">{{ previewDoc.title }}</div>
            <div class="sr-reader-sub">{{ previewDoc.siteName }} · {{ previewDoc.displayPath }}</div>
          </div>
          <div class="sr-reader-actions">
            <div v-if="previewDoc.rawText" class="sr-reader-seg">
              <button type="button" :class="{ active: previewMode === 'summary' }" @click="previewMode = 'summary'">AI 速览</button>
              <button type="button" :class="{ active: previewMode === 'raw' }" @click="previewMode = 'raw'">纯文本</button>
            </div>
            <a
              v-if="previewDoc.redirectUrl"
              :href="previewDoc.redirectUrl"
              target="_blank"
              rel="noopener noreferrer nofollow ugc"
              class="sr-reader-ext"
            >
              原网页 ↗
            </a>
            <button type="button" class="sr-theme-btn" aria-label="关闭" @click="closeReader">×</button>
          </div>
        </div>
        <div class="sr-reader-body">
          <div v-if="previewDoc.stage" class="sr-stage" style="margin-bottom:10px">
            <span class="sr-dot-pulse"></span>
            <span>{{ previewDoc.stage }}</span>
          </div>
          <div v-if="previewDoc.unavailableReason" class="sr-unavail-box">
            <div class="sr-unavail-head">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="10" /><line x1="12" y1="8" x2="12" y2="12" /><line x1="12" y1="16" x2="12.01" y2="16" />
              </svg>
              <span>暂无法直接速览此页面</span>
            </div>
            <p class="sr-unavail-reason">{{ previewDoc.unavailableReason }}</p>
            <div v-if="previewDoc.fallbackSnippet" class="sr-unavail-snip">
              <div class="sr-unavail-snip-lbl">已知检索摘要</div>
              <p>{{ previewDoc.fallbackSnippet }}</p>
            </div>
            <a
              v-if="previewDoc.redirectUrl"
              :href="previewDoc.redirectUrl"
              target="_blank"
              rel="noopener noreferrer nofollow ugc"
              class="sr-unavail-cta"
            >
              直接打开原网页查看 ↗
            </a>
          </div>
          <div v-else-if="previewDoc.error" class="sr-alert">{{ previewDoc.error }}</div>
          <div
            v-else-if="previewMode === 'summary' && previewDoc.summary"
            class="sr-md"
            v-html="renderSearchMarkdown(previewDoc.summary, [])"
          ></div>
          <pre v-else-if="previewMode === 'raw'" class="sr-reader-text">{{ previewDoc.rawText }}</pre>
        </div>
      </div>
    </div>
  </div>
</template>
