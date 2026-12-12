<script setup>
import { computed, nextTick, onMounted, ref } from "vue";
import { renderSearchMarkdown } from "./utils/markdown";

const TABS = [
  { id: "ai", label: "AI 模式", apiTab: "all", ai: true },
  { id: "all", label: "全部", apiTab: "all", ai: false },
  { id: "academic", label: "学术论文", apiTab: "academic", ai: false },
  { id: "code", label: "源码与排障", apiTab: "code", ai: false },
  { id: "local", label: "本地知识库", apiTab: "local", ai: false },
];

const QUICK_CHIPS = [
  "SGLang PagedExperts 原理与架构",
  "Fate 跨层门控 MoE 论文",
  "vLLM CUDA OOM 排查与 KV Cache 优化",
  "Strata Paged KV Cache 本地文档",
];

const PROVIDER_LABELS = {
  local_index: "本地库",
  bing_rss: "Bing",
  so360: "360",
  github_repo: "GitHub",
  github_issue: "Issues",
  arxiv: "arXiv",
  openalex: "OpenAlex",
  npm_mirror: "npm",
  searxng: "SearXNG",
  tavily: "Tavily",
};

const CACHE_LABELS = {
  l1_query_cache: "L1 缓存直出",
  local_fts: "本地 FTS5 索引",
  local_fts_fastpath: "本地库高分直出",
  coalesced: "并发合并命中",
  miss: "多源并发 RRF 融合",
};

const queryInput = ref("");
const activeQuery = ref("");
const activeTab = ref("ai");
const thinkingOn = ref(false);
const darkTheme = ref(typeof document !== "undefined" && document.documentElement.getAttribute("data-theme") === "dark");

const stats = ref(null);
const results = ref([]);
const searchMeta = ref(null);
const searching = ref(false);
const errorMsg = ref("");

// AI Mode multi-turn thread (Google AI Mode / Baidu AI Search)
const aiTurns = ref([]); // [{ id, q, stage, thinking, showThink, answer, sources, followups, streaming, tps, elapsedMs, error }]
const followupInput = ref("");
let activeAbort = null;

// Plain-text safe reader drawer
const previewDoc = ref(null);
const previewLoading = ref(false);

const isLanding = computed(() => !activeQuery.value);
const anyAiStreaming = computed(() => aiTurns.value.some((t) => t.streaming));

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
  loadStats();
}

function stopStream() {
  if (activeAbort) {
    try { activeAbort.abort(); } catch {}
    activeAbort = null;
  }
  for (const t of aiTurns.value) t.streaming = false;
}

async function loadStats() {
  try {
    const r = await fetch("/api/search/stats");
    const j = await r.json();
    if (j.ok) stats.value = j.data;
  } catch {}
}

function syncUrl(q, tab) {
  const url = new URL(window.location.href);
  if (q) url.searchParams.set("q", q);
  else url.searchParams.delete("q");
  if (tab && tab !== "ai") url.searchParams.set("tab", tab);
  else url.searchParams.delete("tab");
  window.history.replaceState({}, "", url.pathname + url.search);
}

async function runClassicSearch(q, apiTab) {
  searching.value = true;
  errorMsg.value = "";
  try {
    const r = await fetch("/api/search/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, tab: apiTab, count: 10 }),
    });
    const j = await r.json();
    if (!r.ok || !j.ok) {
      errorMsg.value = j.error || `HTTP ${r.status}`;
      results.value = [];
      return;
    }
    results.value = j.data?.results || [];
    searchMeta.value = {
      intent: j.data?.intent,
      cache_hit: j.data?.cache_hit,
      providers_used: j.data?.providers_used || [],
      elapsed_ms: j.data?.elapsed_ms ?? 0,
      count: results.value.length,
    };
  } catch (e) {
    errorMsg.value = String(e?.message || e);
  } finally {
    searching.value = false;
  }
}

async function streamAiTurn(q, apiTab, isFollowup = false) {
  stopStream();
  errorMsg.value = "";
  const turn = ref({
    id: `t-${Date.now()}`,
    q,
    stage: "正在检索本地 FTS5 知识库与多引擎源…",
    thinking: "",
    showThink: false,
    answer: "",
    sources: [],
    followups: [],
    streaming: true,
    tps: null,
    elapsedMs: null,
    error: "",
  }).value;

  if (!isFollowup) {
    aiTurns.value = [turn];
  } else {
    aiTurns.value.push(turn);
  }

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
      body: JSON.stringify({
        query: q,
        tab: apiTab,
        thinking: thinkingOn.value,
        history,
      }),
    });
    if (!res.ok || !res.body) {
      const errJ = await res.json().catch(() => ({}));
      turn.error = errJ.error || `请求失败 (HTTP ${res.status})`;
      turn.streaming = false;
      searching.value = false;
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let curEvent = "message";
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
        curEvent = evName;
        let d;
        try {
          d = JSON.parse(dataLines.join("\n"));
        } catch {
          continue;
        }
        if (curEvent === "stage") {
          turn.stage = d.label || "";
        } else if (curEvent === "sources") {
          turn.sources = d.results || [];
          if (!isFollowup) {
            results.value = turn.sources;
            searchMeta.value = {
              ...(d.meta || {}),
              count: turn.sources.length,
            };
            searching.value = false;
          }
        } else if (curEvent === "thinking") {
          turn.thinking += d.delta || "";
        } else if (curEvent === "delta") {
          turn.stage = "";
          turn.answer += d.delta || "";
        } else if (curEvent === "followups") {
          turn.followups = d.items || [];
        } else if (curEvent === "error") {
          turn.error = d.message || "生成失败";
        } else if (curEvent === "done") {
          turn.tps = d.tps || null;
          turn.elapsedMs = d.elapsed_ms || null;
        }
      }
    }
  } catch (e) {
    if (e?.name !== "AbortError") {
      turn.error = String(e?.message || e);
    }
  } finally {
    turn.streaming = false;
    searching.value = false;
    if (activeAbort === ctrl) activeAbort = null;
    loadStats();
  }
}

async function submitSearch(customQ = null, customTab = null) {
  const q = String(customQ ?? queryInput.value).trim();
  if (!q) return;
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
    loadStats();
  }
}

async function switchTab(tabId) {
  if (activeTab.value === tabId) return;
  activeTab.value = tabId;
  if (activeQuery.value) {
    await submitSearch(activeQuery.value, tabId);
  }
}

async function submitFollowup(customText = null) {
  const q = String(customText ?? followupInput.value).trim();
  if (!q || anyAiStreaming.value) return;
  followupInput.value = "";
  const tabObj = TABS.find((t) => t.id === activeTab.value) || TABS[0];
  await streamAiTurn(q, tabObj.apiTab, true);
  await nextTick();
}

async function openReader(item) {
  if (!item?.url) return;
  previewLoading.value = true;
  previewDoc.value = { title: item.title, url: item.url, redirect_url: item.redirect_url, host: item.source, text: "", error: "" };
  try {
    const r = await fetch("/api/search/fetch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: item.url, max_chars: 5000 }),
    });
    const j = await r.json();
    if (!r.ok || !j.ok) {
      previewDoc.value.error = j.error || `HTTP ${r.status}`;
    } else {
      previewDoc.value = {
        ...previewDoc.value,
        title: j.data?.title || item.title,
        text: j.data?.text || "",
        chars: j.data?.chars || 0,
        cacheHit: j.data?.cache_hit || "miss",
      };
    }
  } catch (e) {
    previewDoc.value.error = String(e?.message || e);
  } finally {
    previewLoading.value = false;
  }
}

function hostInitial(host) {
  const s = String(host || "W").replace(/^www\./, "");
  return (s[0] || "W").toUpperCase();
}

function onClickExternal(item) {
  // Optimistically bump UI click counter so user sees instant feedback
  if (item && typeof item.clicks === "number") {
    item.clicks += 1;
  }
  setTimeout(loadStats, 900);
}

onMounted(() => {
  loadStats();
  const params = new URLSearchParams(window.location.search);
  const q = params.get("q");
  const tab = params.get("tab");
  if (tab && TABS.some((t) => t.id === tab)) activeTab.value = tab;
  if (q && q.trim()) {
    submitSearch(q.trim(), activeTab.value);
  }
});
</script>

<template>
  <div class="search-app" :class="{ landing: isLanding }">
    <!-- Top Header -->
    <header class="s-header" :class="{ sticky: !isLanding }">
      <div class="s-header-inner">
        <div class="s-header-left">
          <button type="button" class="s-brand" @click="goHome">
            <img :src="'/web/logo.svg'" alt="SysuMirror" class="s-logo" />
            <span class="s-brand-name">SysuMirror <span class="s-brand-sub">Search</span></span>
          </button>

          <!-- Compact Search Omnibox in Results Mode -->
          <form v-if="!isLanding" class="s-omnibox compact" @submit.prevent="submitSearch()">
            <svg class="s-ico-search" viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" />
            </svg>
            <input
              v-model="queryInput"
              type="text"
              class="s-input"
              placeholder="搜索技术文档、论文、报错或直接提问…"
              autocomplete="off"
            />
            <button v-if="queryInput" type="button" class="s-clear" title="清空" @click="queryInput = ''">×</button>
            <button
              type="button"
              class="s-think-chip"
              :class="{ on: thinkingOn }"
              title="开启/关闭 Qwen4 深度思考"
              @click="thinkingOn = !thinkingOn"
            >
              思考
            </button>
            <button type="submit" class="s-go-btn" title="搜索" aria-label="搜索">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.4">
                <path d="M12 19V5M5 12l7-7 7 7" />
              </svg>
            </button>
          </form>
        </div>

        <nav class="s-nav">
          <a href="/" class="s-nav-link">主站对话</a>
          <a href="/infra" class="s-nav-link">Infra 控制台</a>
          <button type="button" class="s-ico-btn" :title="darkTheme ? '切换浅色' : '切换深色'" @click="toggleTheme">
            <svg v-if="darkTheme" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="4" /><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41" />
            </svg>
            <svg v-else viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
            </svg>
          </button>
        </nav>
      </div>

      <!-- Google/Baidu Style Horizontal Mode Tabs -->
      <div v-if="!isLanding" class="s-tabs-bar">
        <div class="s-tabs-inner">
          <button
            v-for="t in TABS"
            :key="t.id"
            type="button"
            class="s-tab"
            :class="{ active: activeTab === t.id, ai: t.ai }"
            @click="switchTab(t.id)"
          >
            <svg v-if="t.ai" viewBox="0 0 24 24" width="14" height="14" fill="currentColor">
              <path d="M12 2l2.4 7.2L22 12l-7.6 2.8L12 22l-2.4-7.2L2 12l7.6-2.8z" />
            </svg>
            <span>{{ t.label }}</span>
          </button>
        </div>
      </div>
    </header>

    <!-- ================= LANDING HERO ================= -->
    <main v-if="isLanding" class="s-hero">
      <div class="s-hero-brand">
        <img :src="'/web/logo.svg'" alt="SysuMirror" class="s-hero-logo" />
        <h1>SysuMirror <span>Search</span></h1>
        <p class="s-hero-sub">本地 FTS5 知识沉淀 + 多引擎并发 RRF 融合 + 自部署 Qwen4 实时解答</p>
      </div>

      <form class="s-omnibox hero-box" @submit.prevent="submitSearch()">
        <svg class="s-ico-search" viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="2">
          <circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" />
        </svg>
        <input
          v-model="queryInput"
          type="text"
          class="s-input"
          placeholder="问任何技术、论文或工程问题，AI 实时检索并附可溯源引用…"
          autofocus
          autocomplete="off"
        />
        <button v-if="queryInput" type="button" class="s-clear" @click="queryInput = ''">×</button>
        <button
          type="button"
          class="s-think-chip"
          :class="{ on: thinkingOn }"
          title="开启 Qwen4 深度思考"
          @click="thinkingOn = !thinkingOn"
        >
          深度思考
        </button>
        <button type="submit" class="s-go-btn lg" :disabled="!queryInput.trim()" aria-label="开始搜索">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.4">
            <path d="M12 19V5M5 12l7-7 7 7" />
          </svg>
        </button>
      </form>

      <!-- Mode Pills on Hero -->
      <div class="s-hero-modes">
        <button
          v-for="t in TABS"
          :key="t.id"
          type="button"
          class="s-mode-pill"
          :class="{ active: activeTab === t.id }"
          @click="activeTab = t.id"
        >
          <svg v-if="t.ai" viewBox="0 0 24 24" width="13" height="13" fill="currentColor">
            <path d="M12 2l2.4 7.2L22 12l-7.6 2.8L12 22l-2.4-7.2L2 12l7.6-2.8z" />
          </svg>
          <span>{{ t.label }}</span>
        </button>
      </div>

      <!-- Quick Example Queries -->
      <div class="s-hero-chips">
        <button v-for="c in QUICK_CHIPS" :key="c" type="button" class="s-chip" @click="submitSearch(c)">
          <span>{{ c }}</span>
        </button>
      </div>

      <!-- Live Self-Built Search Engine Status Strip -->
      <div v-if="stats" class="s-hero-stats mono">
        <span>本地库 <strong>{{ stats.index?.total_indexed_docs ?? 0 }}</strong> 篇</span>
        <span class="dot">·</span>
        <span>在线源 <strong>{{ (stats.providers || []).filter((p) => p.circuit !== 'open').length }}</strong> 路</span>
        <span class="dot">·</span>
        <span>302 外链点击 <strong>{{ stats.index?.total_outbound_clicks ?? 0 }}</strong> 次</span>
        <span class="dot">·</span>
        <span>零外部 JS / 严格 CSP</span>
      </div>

      <!-- Trending Clicked Docs (if any) -->
      <div v-if="stats?.index?.top_clicked_docs?.length" class="s-hero-hot">
        <span class="s-hot-lbl">热门访问</span>
        <a
          v-for="d in stats.index.top_clicked_docs.slice(0, 4)"
          :key="d.doc_id"
          :href="d.redirect_url"
          target="_blank"
          rel="noopener noreferrer nofollow ugc"
          class="s-hot-pill"
        >
          <span>{{ d.title.slice(0, 26) }}</span>
          <span class="mono s-hot-cnt">{{ d.clicks }}</span>
        </a>
      </div>
    </main>

    <!-- ================= RESULTS VIEW ================= -->
    <main v-else class="s-results-layout">
      <div class="s-main-col">
        <div v-if="errorMsg" class="s-alert">{{ errorMsg }}</div>

        <!-- Google AI Mode / Baidu AI Search Card -->
        <section v-if="activeTab === 'ai' && aiTurns.length" class="s-ai-card">
          <div class="s-ai-head">
            <div class="s-ai-brand">
              <span class="s-ai-spark">
                <svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor">
                  <path d="M12 2l2.4 7.2L22 12l-7.6 2.8L12 22l-2.4-7.2L2 12l7.6-2.8z" />
                </svg>
              </span>
              <strong>AI 综合解答</strong>
              <span class="s-pill-muted">Qwen4-35B</span>
            </div>
            <div class="s-ai-meta mono">
              <span v-if="searchMeta?.cache_hit" class="s-pill-ok">{{ CACHE_LABELS[searchMeta.cache_hit] || searchMeta.cache_hit }}</span>
              <span v-if="aiTurns[aiTurns.length - 1]?.tps">{{ aiTurns[aiTurns.length - 1].tps }} t/s</span>
              <button v-if="anyAiStreaming" type="button" class="s-stop-btn" @click="stopStream">停止</button>
            </div>
          </div>

          <div v-for="(turn, idx) in aiTurns" :key="turn.id" class="s-ai-turn" :class="{ followup: idx > 0 }">
            <div v-if="idx > 0" class="s-ai-fq">{{ turn.q }}</div>

            <!-- Horizontal Citation Cards -->
            <div v-if="turn.sources.length" class="s-cite-strip">
              <a
                v-for="(src, sIdx) in turn.sources.slice(0, 6)"
                :key="src.doc_id || src.url"
                :href="src.redirect_url || src.url"
                target="_blank"
                rel="noopener noreferrer nofollow ugc"
                class="s-cite-card"
                @click="onClickExternal(src)"
              >
                <div class="s-cc-top">
                  <span class="s-cc-num mono">{{ sIdx + 1 }}</span>
                  <span class="s-cc-host">{{ src.source }}</span>
                  <span v-if="src.clicks > 0" class="s-cc-clk mono">{{ src.clicks }}</span>
                </div>
                <div class="s-cc-title">{{ src.title }}</div>
              </a>
            </div>

            <!-- Live Stage Indicator -->
            <div v-if="turn.stage && turn.streaming" class="s-ai-stage">
              <span class="s-spinner"></span>
              <span>{{ turn.stage }}</span>
            </div>

            <!-- Collapsible Thinking Trace -->
            <div v-if="turn.thinking" class="s-think-fold">
              <button type="button" class="s-think-btn" @click="turn.showThink = !turn.showThink">
                <span>{{ turn.streaming && !turn.answer ? "深度思考中…" : "查看思考过程" }}</span>
                <span class="mono">{{ turn.thinking.length }} 字 {{ turn.showThink ? "▾" : "▸" }}</span>
              </button>
              <pre v-if="turn.showThink" class="s-think-body">{{ turn.thinking }}</pre>
            </div>

            <div v-if="turn.error" class="s-alert">{{ turn.error }}</div>

            <!-- Streaming Markdown Answer with Clickable [1] [2] 302 Citations -->
            <div
              v-if="turn.answer"
              class="s-md"
              :class="{ live: turn.streaming }"
              v-html="renderSearchMarkdown(turn.answer, turn.sources)"
            ></div>
          </div>

          <!-- Multi-turn Follow-up Chips + Inline Input (Google AI Mode signature!) -->
          <div v-if="!anyAiStreaming" class="s-followup-box">
            <div v-if="aiTurns[aiTurns.length - 1]?.followups?.length" class="s-fu-chips">
              <button
                v-for="fq in aiTurns[aiTurns.length - 1].followups"
                :key="fq"
                type="button"
                class="s-fu-chip"
                @click="submitFollowup(fq)"
              >
                <span>{{ fq }}</span>
                <span class="s-fu-arr">→</span>
              </button>
            </div>
            <form class="s-fu-form" @submit.prevent="submitFollowup()">
              <input
                v-model="followupInput"
                type="text"
                class="s-fu-input"
                placeholder="针对以上检索结果继续追问…"
                autocomplete="off"
              />
              <button type="submit" class="s-go-btn sm" :disabled="!followupInput.trim()" aria-label="追问">
                <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.4">
                  <path d="M12 19V5M5 12l7-7 7 7" />
                </svg>
              </button>
            </form>
          </div>
        </section>

        <!-- Search Meta Strip -->
        <div v-if="searchMeta" class="s-res-meta mono">
          <span>找到 {{ results.length }} 条结果</span>
          <span v-if="searchMeta.elapsed_ms != null">· {{ searchMeta.elapsed_ms }}ms</span>
          <span v-if="searchMeta.providers_used?.length">
            · 源: {{ searchMeta.providers_used.map((p) => PROVIDER_LABELS[p] || p).join(" + ") }}
          </span>
          <span v-if="searchMeta.cache_hit && searchMeta.cache_hit !== 'miss'">
            · {{ CACHE_LABELS[searchMeta.cache_hit] || searchMeta.cache_hit }}
          </span>
        </div>

        <!-- Loading Skeleton -->
        <div v-if="searching && !results.length" class="s-skel-list">
          <div v-for="n in 4" :key="n" class="s-skel"></div>
        </div>

        <!-- Organic Ranked Results List (All Links Go Through DB-Bound 302 Click Tracking!) -->
        <div v-else class="s-res-list">
          <div v-if="!results.length && !searching" class="s-empty">
            暂无匹配结果，试试换一组关键词或切换到「全部」标签。
          </div>

          <article v-for="(item, idx) in results" :key="item.doc_id || item.url" class="s-res-item">
            <div class="s-ri-top">
              <span class="s-ri-av">{{ hostInitial(item.source) }}</span>
              <span class="s-ri-host">{{ item.source }}</span>
              <span
                v-for="p in (item.providers || [item.provider]).filter(Boolean)"
                :key="p"
                class="s-ri-badge"
                :class="{ local: p === 'local_index' }"
              >
                {{ PROVIDER_LABELS[p] || p }}
              </span>
              <span v-if="item.clicks > 0" class="s-ri-clicks mono" title="经由站内 302 跳转累计访问，并参与点击加权排序">
                {{ item.clicks }} 次访问
              </span>
            </div>

            <h3 class="s-ri-title">
              <a
                v-if="item.redirect_url || String(item.url || '').startsWith('http')"
                :href="item.redirect_url || item.url"
                target="_blank"
                rel="noopener noreferrer nofollow ugc"
                @click="onClickExternal(item)"
              >
                <span class="s-ri-idx mono">[{{ idx + 1 }}]</span>
                {{ item.title }}
              </a>
              <button v-else type="button" class="s-ri-doc-btn" @click="openReader(item)">
                <span class="s-ri-idx mono">[{{ idx + 1 }}]</span>
                {{ item.title }}
              </button>
            </h3>

            <p class="s-ri-snip">{{ item.snippet }}</p>

            <div class="s-ri-foot">
              <span class="s-ri-url mono">{{ item.url }}</span>
              <button type="button" class="s-ri-read" @click="openReader(item)">速读纯文本</button>
            </div>
          </article>
        </div>
      </div>

      <!-- Right Side Rail (Desktop) -->
      <aside class="s-side-col">
        <div class="s-side-card">
          <div class="s-sc-h">
            <strong>混合搜索中台状态</strong>
            <a href="/infra#services" class="s-sc-link">详情 →</a>
          </div>
          <div v-if="stats" class="s-sc-grid mono">
            <div>
              <span class="s-sc-l">本地索引</span>
              <strong>{{ stats.index?.total_indexed_docs ?? 0 }}</strong>
            </div>
            <div>
              <span class="s-sc-l">缓存命中</span>
              <strong>{{ stats.runtime?.query_cache_hit_pct ?? 0 }}%</strong>
            </div>
            <div>
              <span class="s-sc-l">302 点击</span>
              <strong>{{ stats.index?.total_outbound_clicks ?? 0 }}</strong>
            </div>
          </div>
          <div v-if="stats?.providers?.length" class="s-sc-provs">
            <div v-for="p in stats.providers" :key="p.name" class="s-sc-prow">
              <span class="s-sc-dot" :class="p.circuit === 'closed' ? 'ok' : 'err'"></span>
              <span class="s-sc-pname">{{ p.label }}</span>
              <span class="mono s-sc-ms">{{ p.ewma_ms ? `${Math.round(p.ewma_ms)}ms` : "-" }}</span>
            </div>
          </div>
        </div>

        <div v-if="stats?.index?.top_clicked_docs?.length" class="s-side-card">
          <div class="s-sc-h">
            <strong>热门点击排行</strong>
            <span class="mono s-sc-sub">点击加权前移</span>
          </div>
          <div class="s-top-list">
            <a
              v-for="c in stats.index.top_clicked_docs.slice(0, 6)"
              :key="c.doc_id"
              :href="c.redirect_url"
              target="_blank"
              rel="noopener noreferrer nofollow ugc"
              class="s-top-row"
            >
              <span class="s-top-t">{{ c.title }}</span>
              <span class="mono s-top-c">{{ c.clicks }}</span>
            </a>
          </div>
        </div>
      </aside>
    </main>

    <!-- Safe Zero-JS Plain-Text Reader Drawer -->
    <div v-if="previewDoc" class="s-modal-mask" @click.self="previewDoc = null">
      <div class="s-reader-modal" role="dialog" aria-label="安全纯文本速读">
        <div class="s-rm-head">
          <div style="min-width:0;flex:1">
            <div class="s-rm-title">{{ previewDoc.title }}</div>
            <div class="s-rm-sub mono">
              {{ previewDoc.host }} · 零 JS 纯文本安全提取
              <span v-if="previewDoc.cacheHit && previewDoc.cacheHit !== 'miss'"> · {{ previewDoc.cacheHit }}</span>
            </div>
          </div>
          <a
            v-if="previewDoc.redirect_url"
            :href="previewDoc.redirect_url"
            target="_blank"
            rel="noopener noreferrer nofollow ugc"
            class="s-rm-open"
          >
            打开原网页 ↗
          </a>
          <button type="button" class="s-ico-btn" @click="previewDoc = null">×</button>
        </div>
        <div class="s-rm-body">
          <div v-if="previewLoading" class="s-ai-stage"><span class="s-spinner"></span> 正在安全抓取并剥离脚本…</div>
          <div v-else-if="previewDoc.error" class="s-alert">{{ previewDoc.error }}</div>
          <pre v-else class="s-rm-text">{{ previewDoc.text }}</pre>
        </div>
      </div>
    </div>
  </div>
</template>
