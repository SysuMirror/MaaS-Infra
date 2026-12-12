# SysuMirror Hybrid Search Engine (`platform/search/`)

Standalone hybrid search mid-platform powering `https://ai.ssemarket.cn/search`, `/infra` Ops Agent, and `apps/tools/web_tools.py`.

## Architecture
- `store.py`: 3-tier SQLite FTS5 + BM25 storage (`L1 query_cache`, `L2 pages`, `L3 docs_fts` with CJK bigram + ASCII tokenization, `search_clicks` affinity log, `search_queries` autocomplete index, dynamic matched-term excerpting).
- `query_planner.py`: Search operator parser (`site:`, `"phrase"`, `-exclude`, `after:`, `before:`), intent classifier, conversational filler cleaner for strict APIs, and domain authority priors.
- `providers.py`: 11 pluggable search providers with independent token-bucket rate limiters, circuit breakers, EWMA latency telemetry, and global/direct network tagging (`bing_rss`, `so360`, `github_repo`, `github_issue`, `arxiv`, `openalex`, `npm_mirror`, `wikipedia`, `hackernews`, `stackoverflow`, `huggingface`, plus optional `searxng` / `tavily`).
- `plugins.py`: Extensible local plugin loader (`platform/search/plugins_local/*.py` — **gitignored and never pushed to GitHub**).
- `engine.py`: Hybrid-first search coordinator with Stale-While-Revalidate (SWR), in-flight coalescing, RRF + log-dampened click-boost ranking, background enrichment of clicked pages, and closed-whitelist 302 click tracking.
- `safety.py`: Strict SSRF guard (IPv4/IPv6/CGNAT/metadata + manual redirect check), zero-JS HTML stripping, SafeSearch strict + compliance guardrails.
- `routes.py` & `web/`: Vue 3 + Vite AI Search portal (`https://ai.ssemarket.cn/search`) with streaming Qwen4 AI Mode, clickable 302 citations, follow-up threads, live autocomplete, and strict CSP (`script-src 'self'`).

## Local Private Plugins (Never Pushed to GitHub)
Drop any `*.py` file into `platform/search/plugins_local/` implementing `register(api)`:
- `api.register_transport(fn)` — route global providers through a local outbound proxy while keeping domestic providers direct (see `plugins_local.example.py`).
- `api.register_provider(provider)` — add custom internal/commercial search engines.
- `api.register_query_rewriter(fn)` — rewrite/expand `QueryPlan`.
- `api.register_reranker(fn)` — custom post-RRF reranking.
