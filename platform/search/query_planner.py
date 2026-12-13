"""Search Query Planner: Operator Parsing, Fuzzy Intent Normalization, Routing & Relevance Verification."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Search operators: site:example.com, -exclude, "exact phrase", after:2024, before:2026
_SITE_RE = re.compile(r"\bsite:([a-zA-Z0-9.-]+)", re.I)
_AFTER_RE = re.compile(r"\bafter:(\d{4})\b", re.I)
_BEFORE_RE = re.compile(r"\bbefore:(\d{4})\b", re.I)
_PHRASE_RE = re.compile(r'"([^"]{2,80})"')
_NEG_RE = re.compile(r"(?:^|\s)-([a-zA-Z0-9_\u4e00-\u9fff]{2,32})")

# Conversational Chinese/English filler words stripped when building sharp keyword queries or computing relevance
_FILLER_RE = re.compile(
    r"(请帮我|帮我|帮忙|请问|能不能|可以吗|有没有|有什么|什么叫|什么是|是什么|怎么办|怎么弄|怎么搞|怎么做|"
    r"怎么把|怎么|如何把|如何解决|怎么解决|怎么排查|如何|为什么会|为什么|为啥|求推荐|推荐一下|介绍一下|"
    r"讲一下|解释一下|搜索一下|搜一下|查一下|查询一下|了解一下|对比一下|有什么区别|哪里有|在哪儿|在哪里|在哪|"
    r"比较好|更好|的地方|地方|一下|的话|这个|那个|就是|最近|请问一下|"
    r"please\s+|search\s+for\s+|what\s+is\s+|how\s+to\s+fix\s+|how\s+to\s+|explain\s+|best\s+way\s+to\s+)",
    re.I,
)

# Phrases that indicate a conversational / vague / fuzzy natural-language question
_FUZZY_NL_RE = re.compile(
    r"(怎么办|怎么|如何|为什么|为啥|有什么|有没有|哪[里儿个]|推荐|比较|想找|买什么|吃啥|吃什么|去哪|玩什么|"
    r"报错|连不上|打不开|不够|跑不动|崩了|卡顿|慢|太慢|区别|好不好|值不值得|怎么样|怎么选|如何选|求|帮我|"
    r"\?|\？)",
    re.I,
)

# Phrases where user explicitly asks for word/term definition
_DICT_INTENT_RE = re.compile(r"(什么意思|的意思|解释|定义|词语|成语|拼音|读音|含义)", re.I)

# Stop-words excluded from relevance coverage checks so matching "怎么"/"如何"/"推荐" doesn't fake relevance
_STOP_WORDS = frozenset({
    "怎么", "如何", "什么", "什么叫", "为什么", "为啥", "怎么办", "有没有", "有什么",
    "推荐", "一下", "请问", "帮我", "哪里", "在哪", "地方", "比较", "可以", "能够",
    "最近", "现在", "今天", "这个", "那个", "免费", "在线", "解决", "方法", "技巧",
    "问题", "原因", "情况", "显示", "出现", "一直", "总是", "不能", "无法", "如何把",
    "怎么把", "转成", "变成",
    "the", "and", "for", "with", "how", "what", "why", "when", "where", "which",
    "best", "free", "online", "fix", "error", "issue", "guide", "tutorial", "to", "in", "of", "on", "is", "are",
})

# Generic noise pages that search engines return when they truncate a query to its first 1-2 characters
_GENERIC_TRAP_RE = re.compile(
    r"(（汉语词语）_百度百科|（汉语汉字）_百度百科|汉典|方言代表性词语|的意思与解释|"
    r"（周末）_百度百科|到底是指星期几|Baidu\s*-\s*百度一下|^百度地图$|"
    r"（中国[^）]{0,20}地级市）_百度百科|市人民政府门户网站|"
    r"笔记本电脑报价及图片大全|京东商城|华硕商城|戴尔官方网站|联想_lenovo笔记本电脑)",
    re.I,
)

ACADEMIC_RE = re.compile(
    r"(arxiv|paper|论文|综述|survey|benchmark|transformer|attention|moe|mixture.of.experts|"
    r"speculative|kv.?cache|paged.?attention|paged.?experts|flash.?attention|quantiz|distill|diffusion|"
    r"openreview|iclr|icml|neurips|cvpr|iccv|eccv|acl|emnlp|osdi|sosp|mlsys|doi|bibtex|preprint|"
    r"顶会|期刊|文献|引文|学术|zenodo|crossref|doaj|papers\.cool|10\.\d{4,9}/\S+|\b\d{4}\.\d{4,5}(?:v\d+)?\b)",
    re.I,
)
BIO_MED_RE = re.compile(
    r"(alphafold|protein|pdb|pubmed|biorxiv|medrxiv|crispr|mrna|genome|clinical|cancer|oncology|cell|"
    r"蛋白质|蛋白结构|基因|临床|药物|医学|生命科学|生物信息)",
    re.I,
)
PHYSICS_CHEM_RE = re.compile(
    r"(dark.?matter|higgs|quantum.?field|hep-?th|hep-?ph|cern|inspire|lhc|pubchem|compound|molecule|smiles|aspirin|catalyst|"
    r"高能物理|量子场论|天体物理|暗物质|粒子物理|化合物|分子式|化学式)",
    re.I,
)
SCHOLAR_RE = re.compile(r"(orcid|学者主页|教授论文|作者发表)", re.I)
CODE_DEBUG_RE = re.compile(
    r"(github|issue|repo|pr\b|commit|error|exception|traceback|segfault|oom|cuda|nccl|triton|"
    r"sglang|vllm|llama\.cpp|pytorch|docker|k8s|kubernetes|nginx|supervisord|linux|python|rust|golang|redis|mysql|sqlite|"
    r"报错|崩溃|源码|仓库|stackoverflow|端口占用|镜像拉取|部署|编译|显存|内核|接口)",
    re.I,
)
CAREER_RE = re.compile(
    r"(面经|面试|实习|秋招|春招|校招|笔试|八股|牛客|nowcoder|offer|薪资|内推|简历|"
    r"一面|二面|三面|hr面|算法岗|后端岗|前端岗|测开|开发岗|暑期实习|日常实习)",
    re.I,
)
MODEL_HUB_RE = re.compile(
    r"(huggingface|hf-mirror|gguf|safetensors|checkpoint|qwen|deepseek|llama-?3|mistral|modelscope|魔搭|ollama|数据集|dataset|gsm8k|mmlu|openml)",
    re.I,
)
PACKAGE_RE = re.compile(r"(npm|node_modules|package\.json|vite|vue|pi-agent|typescript|pnpm|yarn)", re.I)
REALTIME_RE = re.compile(r"(最新|今天|今日|刚刚|本周|天气|上映|热映|2026|2027|latest|release|changelog|news|版本发布)", re.I)

# Authoritative domain priors (bounded transparent RRF boost)
AUTHORITATIVE_DOMAINS: dict[str, float] = {
    "arxiv.org": 0.0040,
    "github.com": 0.0038,
    "huggingface.co": 0.0032,
    "hf-mirror.com": 0.0036,
    "modelscope.cn": 0.0034,
    "openreview.net": 0.0038,
    "doi.org": 0.0034,
    "pubmed.ncbi.nlm.nih.gov": 0.0038,
    "pmc.ncbi.nlm.nih.gov": 0.0036,
    "zenodo.org": 0.0032,
    "inspirehep.net": 0.0035,
    "www.rcsb.org": 0.0035,
    "pubchem.ncbi.nlm.nih.gov": 0.0034,
    "hal.science": 0.0030,
    "doaj.org": 0.0030,
    "papers.cool": 0.0032,
    "orcid.org": 0.0030,
    "osf.io": 0.0028,
    "www.openml.org": 0.0028,
    "pytorch.org": 0.0032,
    "docs.nvidia.com": 0.0035,
    "developer.nvidia.com": 0.0032,
    "docs.vllm.ai": 0.0035,
    "sglang.io": 0.0038,
    "docs.sglang.ai": 0.0038,
    "docs.sglang.com.cn": 0.0036,
    "stackoverflow.com": 0.0035,
    "wikipedia.org": 0.0030,
    "zh.wikipedia.org": 0.0030,
    "en.wikipedia.org": 0.0030,
    "docs.python.org": 0.0035,
    "developer.mozilla.org": 0.0035,
    "juejin.cn": 0.0028,
    "nowcoder.com": 0.0028,
    "www.nowcoder.com": 0.0028,
    "zhihu.com": 0.0022,
    "zhuanlan.zhihu.com": 0.0026,
    "cnblogs.com": 0.0020,
    "runoob.com": 0.0018,
    "douban.com": 0.0022,
    "movie.douban.com": 0.0026,
    "news.ycombinator.com": 0.0022,
}

LOW_SIGNAL_DOMAINS = (
    "jb51.net",
    "51cto.com",
    "itpub.net",
    "ranks.hao.360.com",
    "image.so.com",
    "wenku.so.com",
)


@dataclass
class QueryPlan:
    raw_query: str
    clean_query: str
    api_query: str
    intent: str
    is_realtime: bool
    has_cjk: bool = False
    is_fuzzy_nl: bool = False
    site_filter: str = ""
    after_year: int = 0
    before_year: int = 0
    phrases: list[str] = field(default_factory=list)
    excludes: list[str] = field(default_factory=list)
    providers: list[str] = field(default_factory=list)
    highlight_terms: list[str] = field(default_factory=list)
    content_terms: list[str] = field(default_factory=list)
    rewrite_query: str = ""


def domain_quality_prior(host: str) -> float:
    h = (host or "").lower().strip()
    if not h:
        return 0.0
    if h in AUTHORITATIVE_DOMAINS:
        return AUTHORITATIVE_DOMAINS[h]
    for dom, boost in AUTHORITATIVE_DOMAINS.items():
        if h.endswith("." + dom):
            return boost * 0.85
    if any(h == bad or h.endswith("." + bad) for bad in LOW_SIGNAL_DOMAINS):
        return -0.0030
    return 0.0


def extract_content_terms(clean_query: str, phrases: list[str]) -> tuple[list[str], list[str]]:
    """Return (content_terms_for_relevance, highlight_terms_for_ui) stripping conversational stop-words."""
    # Remove conversational filler first so "怎么把pdf转成word免费" yields ["pdf", "word"] instead of ["怎么把"]
    stripped = _FILLER_RE.sub(" ", clean_query)
    stripped = re.sub(r"[，。？！、；：()（）\[\]【】\"'“”‘’]+", " ", stripped)

    highlights: list[str] = []
    seen_h: set[str] = set()

    def _add_h(tok: str) -> None:
        t = tok.strip()
        tl = t.lower()
        if len(t) >= 2 and tl not in seen_h and tl not in _STOP_WORDS:
            seen_h.add(tl)
            highlights.append(t)

    for p in phrases:
        _add_h(p)

    # Extract ASCII terms and CJK chunks
    content: list[str] = []
    seen_c: set[str] = set()

    def _add_c(tok: str) -> None:
        tl = tok.strip().lower()
        if len(tl) >= 2 and tl not in seen_c and tl not in _STOP_WORDS:
            seen_c.add(tl)
            content.append(tl)

    for m in re.finditer(r"[a-zA-Z0-9][a-zA-Z0-9_+.-]{1,}|[\u4e00-\u9fff]{2,}", stripped):
        chunk = m.group(0)
        if chunk[0] >= "\u4e00":
            # Split long unsegmented Chinese runs into overlapping 2-char bigrams for accurate partial matching
            if len(chunk) <= 4:
                _add_h(chunk)
                _add_c(chunk)
                if len(chunk) >= 3:
                    for i in range(len(chunk) - 1):
                        _add_c(chunk[i : i + 2])
            else:
                # Emit 2-char chunks for UI highlights (non-overlapping pairs) and sliding bigrams for relevance
                for i in range(0, len(chunk) - 1, 2):
                    _add_h(chunk[i : i + 2])
                for i in range(len(chunk) - 1):
                    _add_c(chunk[i : i + 2])
        else:
            _add_h(chunk)
            _add_c(chunk)

    # Fallback if everything was stripped as stop-words
    if not content:
        for m in re.finditer(r"[a-zA-Z0-9]{2,}|[\u4e00-\u9fff]{2,4}", clean_query):
            _add_c(m.group(0))
            _add_h(m.group(0))
    return content[:16], highlights[:8]


def plan_query(raw_query: str) -> QueryPlan:
    """Parse operators, detect fuzzy NL intent, extract sharp content terms, and choose provider fan-out."""
    q = (raw_query or "").strip()
    site = ""
    m_site = _SITE_RE.search(q)
    if m_site:
        site = m_site.group(1).lower().strip(".")
        q = _SITE_RE.sub(" ", q)

    after_year = 0
    m_after = _AFTER_RE.search(q)
    if m_after:
        after_year = int(m_after.group(1))
        q = _AFTER_RE.sub(" ", q)

    before_year = 0
    m_before = _BEFORE_RE.search(q)
    if m_before:
        before_year = int(m_before.group(1))
        q = _BEFORE_RE.sub(" ", q)

    phrases = [m.group(1).strip() for m in _PHRASE_RE.finditer(q) if m.group(1).strip()]
    excludes = [m.group(1).strip().lower() for m in _NEG_RE.finditer(q) if m.group(1).strip()]
    q_wo_neg = _NEG_RE.sub(" ", q)
    clean_query = re.sub(r"\s+", " ", q_wo_neg).strip() or raw_query.strip()

    # Build sharp keyword query for strict structured APIs (arXiv, GitHub, Juejin, StackOverflow, HF)
    api_q = _FILLER_RE.sub(" ", clean_query)
    api_q = re.sub(r"[，。？！、；：()（）]+", " ", api_q)
    api_q = re.sub(r"\s+", " ", api_q).strip() or clean_query

    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in clean_query)
    is_rt = bool(REALTIME_RE.search(raw_query))
    is_fuzzy = (
        not site
        and not phrases
        and len(clean_query) >= 6
        and bool(_FUZZY_NL_RE.search(clean_query))
    )

    content_terms, highlight_terms = extract_content_terms(clean_query, phrases)

    # Determine intent & preferred provider fan-out (prioritize working high-accuracy engines!)
    if site:
        if "arxiv.org" in site:
            intent, provs = "academic", ["arxiv", "so360", "bing_rss"]
        elif "github.com" in site:
            intent, provs = "code_debug", ["github_repo", "github_issue", "so360", "bing_rss"]
        elif "juejin.cn" in site:
            intent, provs = "code_debug", ["juejin", "so360"]
        elif "nowcoder.com" in site:
            intent, provs = "career", ["nowcoder", "so360"]
        elif "wikipedia.org" in site:
            intent, provs = "encyclopedia", ["wikipedia", "so360", "bing_rss"]
        elif "stackoverflow.com" in site:
            intent, provs = "code_debug", ["stackoverflow", "so360", "bing_rss"]
        else:
            intent, provs = "site_scoped", ["so360", "bing_rss"]
    elif CAREER_RE.search(clean_query):
        intent, provs = "career", ["nowcoder", "so360", "juejin", "bing_rss"]
    elif PACKAGE_RE.search(clean_query):
        intent, provs = "package", ["npm_mirror", "so360", "juejin", "github_repo"]
    elif SCHOLAR_RE.search(clean_query):
        intent, provs = "academic", ["orcid", "openalex", "openreview", "arxiv", "so360"]
    elif BIO_MED_RE.search(clean_query):
        intent, provs = "academic", ["pubmed", "rcsb_pdb", "crossref", "arxiv", "so360"]
    elif PHYSICS_CHEM_RE.search(clean_query):
        intent, provs = "academic", ["inspirehep", "pubchem", "arxiv", "crossref", "so360"]
    elif MODEL_HUB_RE.search(clean_query):
        intent, provs = "model_hub", ["hf_models", "modelscope", "hf_datasets", "github_repo", "so360"]
    elif CODE_DEBUG_RE.search(clean_query) and ACADEMIC_RE.search(clean_query):
        intent, provs = "tech_research", ["hf_papers", "openreview", "arxiv", "github_repo", "so360"]
    elif CODE_DEBUG_RE.search(clean_query):
        intent, provs = "code_debug", ["so360", "juejin", "github_issue", "github_repo", "bing_rss", "stackoverflow"]
    elif ACADEMIC_RE.search(clean_query):
        intent, provs = "academic", ["openreview", "hf_papers", "arxiv", "crossref", "openalex"]
    elif has_cjk:
        # Chinese general / local-life / fuzzy queries: 360 mobile is drastically more accurate than Bing CN!
        intent, provs = "general", ["so360", "baike", "bing_rss", "wikipedia"]
    else:
        # Pure English general queries: Bing + 360 + optional global providers
        intent, provs = "general", ["bing_rss", "so360", "wikipedia", "hackernews"]

    return QueryPlan(
        raw_query=raw_query.strip(),
        clean_query=clean_query,
        api_query=api_q,
        intent=intent,
        is_realtime=is_rt,
        has_cjk=has_cjk,
        is_fuzzy_nl=is_fuzzy,
        site_filter=site,
        after_year=after_year,
        before_year=before_year,
        phrases=phrases,
        excludes=excludes,
        providers=provs,
        highlight_terms=highlight_terms,
        content_terms=content_terms,
    )


def score_result_relevance(item: dict[str, Any], plan: QueryPlan) -> tuple[float, bool]:
    """Verify genuine lexical/entity relevance of a candidate result.

    Returns (multiplier, should_drop):
    - Kills truncated-query garbage (e.g. Bing returning '怎么（汉语词语）_百度百科' for '怎么把pdf转成word免费',
      or '中山市人民政府' for '中山大学珠海校区食堂推荐', or '笔记本电脑报价' for '电脑连不上wifi显示无internet').
    - Rewards strong title & multi-term coverage.
    """
    title = (item.get("title") or "").strip()
    snippet = (item.get("snippet") or "").strip()
    url = (item.get("url") or "").strip()
    title_l = title.lower()
    body_l = (snippet + " " + url).lower()
    full_l = title_l + " " + body_l

    # 1. Kill dictionary / homepage / shopping traps unless user explicitly asked for word definition
    if not _DICT_INTENT_RE.search(plan.raw_query):
        if _GENERIC_TRAP_RE.search(title):
            return 0.01, True

    # 2. Enforce exact quoted phrases
    for p in plan.phrases:
        if p.lower() not in full_l:
            return 0.15, False

    terms = list(plan.content_terms)
    # Include extra terms from LLM rewrite if present
    if plan.rewrite_query:
        extra, _ = extract_content_terms(plan.rewrite_query, [])
        for t in extra:
            if t not in terms:
                terms.append(t)
    if not terms:
        return 1.0, False

    # Separate ASCII/alphanumeric anchor terms (e.g. pdf, word, wifi, internet, docker, qwen3) — these are high-signal!
    ascii_anchors = [t for t in plan.content_terms if t.isascii() and len(t) >= 2]
    cjk_terms = [t for t in plan.content_terms if not t.isascii()]

    title_hits = 0
    full_hits = 0
    for t in plan.content_terms:
        if t in title_l:
            title_hits += 1
            full_hits += 1
        elif t in body_l:
            full_hits += 1

    # Also check bonus hits from rewrite keywords (helps fuzzy NL queries like "显卡爆了" -> "显存不足 OOM")
    rewrite_hits = 0
    if plan.rewrite_query:
        rw_terms, _ = extract_content_terms(plan.rewrite_query, [])
        for t in rw_terms:
            if t not in plan.content_terms and t in full_l:
                rewrite_hits += 1

    base_n = max(1, len(plan.content_terms))
    coverage = full_hits / base_n
    title_cov = title_hits / base_n

    # Structured academic/scholarly providers return authoritative cross-lingual results (e.g., Chinese query -> English paper)
    is_academic_hit = isinstance(item.get("academic"), dict)

    # High-signal ASCII anchor check: if query mentions specific tech/format words (e.g. "pdf" + "word", or "wifi" + "internet"),
    # a page that matches ZERO of those anchors (like "笔记本电脑报价" or "怎么（汉语词语）") is pure garbage!
    if ascii_anchors:
        ascii_matched = sum(1 for a in ascii_anchors if a in full_l)
        if ascii_matched == 0 and rewrite_hits < 2:
            if is_academic_hit and (item.get("academic") or {}).get("kind") in ("structure", "compound", "scholar"):
                return 0.65, False
            return 0.05, True

    # Long CJK multi-concept query check (e.g., "中山大学珠海校区食堂推荐" has >= 4 CJK bigrams):
    # If a page only matches 1 bigram (like "中山" in "中山市人民政府"), drop it!
    if len(cjk_terms) >= 4 and full_hits <= 1 and rewrite_hits < 2:
        if is_academic_hit:
            return 0.65, False
        return 0.06, True

    # Zero-match garbage gate
    if full_hits == 0 and rewrite_hits == 0:
        if is_academic_hit:
            return 0.60, False
        return 0.04, True

    # Compute smooth relevance multiplier in [0.35, 1.90]
    mult = 0.45 + 0.95 * coverage + 0.50 * title_cov + min(0.30, 0.12 * rewrite_hits)
    # Extra penalty for Bing CN when it only hits <= 1 term on a multi-term Chinese query
    if item.get("provider") == "bing_rss" and plan.has_cjk and len(plan.content_terms) >= 3 and full_hits <= 1 and rewrite_hits == 0:
        return 0.08, True
    return round(min(1.95, max(0.30, mult)), 3), False


def matches_plan_filters(item: dict, plan: QueryPlan) -> bool:
    """Enforce site:, -exclude, and year filters consistently across local & online results."""
    host = (item.get("source") or "").lower()
    if plan.site_filter and not (host == plan.site_filter or host.endswith("." + plan.site_filter)):
        return False

    hay = ((item.get("title") or "") + " " + (item.get("snippet") or "") + " " + (item.get("url") or "")).lower()
    for neg in plan.excludes:
        if neg in hay:
            return False

    if plan.after_year or plan.before_year:
        pub = str(item.get("published") or "")
        ym = re.search(r"\b(19\d{2}|20\d{2})\b", pub)
        if ym:
            yr = int(ym.group(1))
            if plan.after_year and yr < plan.after_year:
                return False
            if plan.before_year and yr > plan.before_year:
                return False
    return True
