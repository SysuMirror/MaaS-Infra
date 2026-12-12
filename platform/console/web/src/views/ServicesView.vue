<script setup>
import { computed, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import { confirmAction, jumpToLog, showToast, store, watchJob } from "../stores/console";

const releases = ref(null);
const routing = ref(null);
const loadingRoute = ref(false);
const searchStats = ref(null);
const loadingSearch = ref(false);
const searchAudit = ref(null);
const searchHotlist = ref(null);
const refreshingHotlist = ref(false);
const auditChannel = ref('all');
const auditFilter = ref('');
const seedUrl = ref("");
const seeding = ref(false);

async function loadSearchStats() {
  loadingSearch.value = true;
  const r = await infraApi.searchStats();
  loadingSearch.value = false;
  if (r.ok) searchStats.value = r.data;
  if (store.isAdmin) { loadSearchAudit(); loadSearchHotlist(); }
}

async function loadSearchHotlist() {
  if (!store.isAdmin) return;
  const r = await infraApi.searchHotlist();
  if (r.ok) searchHotlist.value = r.data;
}

async function doRefreshHotlist() {
  refreshingHotlist.value = true;
  const r = await infraApi.searchHotlistRefresh();
  refreshingHotlist.value = false;
  if (!r.ok) return showToast("热榜审查刷新失败: " + r.error);
  searchHotlist.value = r.data;
  showToast(`热榜已完成 AI 审查重排：通过 ${r.data?.approved_count ?? 0} 条，拦截 ${r.data?.rejected_count ?? 0} 条`);
}

async function loadSearchAudit() {
  if (!store.isAdmin) return;
  const r = await infraApi.searchAudit(auditChannel.value, auditFilter.value.trim(), 50);
  if (r.ok) searchAudit.value = r.data;
}

function fmtAuditTs(ts) {
  if (!ts) return "-";
  const d = new Date(ts * 1000);
  const p = (n) => String(n).padStart(2, "0");
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

async function doIndexDocs() {
  seeding.value = true;
  const r = await infraApi.searchIndexDocs();
  seeding.value = false;
  if (!r.ok) return showToast("索引失败: " + r.error);
  showToast(`已索引本地文档 ${r.data?.indexed ?? 0} 篇`);
  loadSearchStats();
}

async function doSeedUrl() {
  const u = seedUrl.value.trim();
  if (!u) return;
  seeding.value = true;
  const r = await infraApi.searchIngestUrl(u);
  seeding.value = false;
  if (!r.ok) return showToast("抓取失败: " + r.error);
  seedUrl.value = "";
  showToast(`已入库: ${r.data?.title || r.data?.url}`);
  loadSearchStats();
}

async function doClearSearchCache() {
  const r = await infraApi.searchClearCache();
  if (!r.ok) return showToast("清理失败: " + r.error);
  showToast(`已清空 L1 查询缓存 (${r.data?.cleared ?? 0} 条)`);
  loadSearchStats();
}

const procs = computed(() => {
  const sup = store.overview?.supervisor;
  if (!sup) return [];
  if (Array.isArray(sup.processes)) return sup.processes;
  return Object.entries(sup)
    .filter(([, v]) => v && typeof v === "object" && "state" in v)
    .map(([name, v]) => ({ name, state: v.state, detail: v.info || v.detail || "-" }));
});

const releaseList = computed(() => releases.value?.releases || releases.value?.versions || []);

const svcLogMap = {
  "strata-a": "strata-llm",
  "strata-b": "strata-server-out",
  "rag-proxy": "rag-proxy-out",
  "face-service": "face-service",
  "health-watchdog": "health-watchdog",
  "infra-agent": "infra-agent-out",
  "tts-tunnel": "tts-tunnel-err",
};

async function loadReleases() {
  const r = await infraApi.releases();
  if (r.ok) releases.value = r.data;
}

async function loadRouting() {
  loadingRoute.value = true;
  const r = await infraApi.routing();
  loadingRoute.value = false;
  if (r.ok) routing.value = r.data;
}

async function doSvc(name, action) {
  if (!(await confirmAction(`${action} ${name}`, `确认对 ${name} 执行 ${action}？`, action === "stop"))) return;
  const r = await infraApi.serviceAction(name, action);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

async function doLlmPower(action) {
  const label = action === "unload" ? "卸载模型释放显存" : "重新加载模型";
  if (!(await confirmAction(label, `确认向 strata-a 发送 ${action}？`, action === "unload"))) return;
  const r = await infraApi.llmPower(action);
  if (!r.ok) return showToast("失败: " + r.error);
  showToast(r.data?.ok ? "操作完成" : "失败: " + (r.data?.error || r.data?.message || "请查看任务中心日志"));
}

async function doSwitchRel(version) {
  if (!(await confirmAction(`切换版本 ${version}`, `自动暂挂 watchdog、更新 current 软链并重启 strata-a？`))) return;
  const r = await infraApi.switchRelease(version, false);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
}

const diagLabels = {
  text_probe: "文本 3 题探活",
  vision_probe: "512² 视觉探活",
  ecosystem_probe: "7 节点探活",
  contract: "20/20 契约门禁",
  quick_bench: "并发压测 N=1/4",
};

async function runDiag(kind) {
  const r = await infraApi.runDiag(kind);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id, { label: diagLabels[kind] || kind });
}

onMounted(() => {
  loadReleases();
  loadRouting();
  loadSearchStats();
});
</script>

<template>
  <div>
    <!-- Process Control Table -->
    <div class="card">
      <div class="card-h">
        <h2>进程管理 (Supervisord)</h2>
        <div v-if="store.isAdmin" class="btn-row">
          <button class="btn sm warn" @click="doLlmPower('unload')">Unload 显存</button>
          <button class="btn sm ok" @click="doLlmPower('load')">Load 模型</button>
        </div>
        <span v-else class="pill">只读监控</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>进程</th><th>状态</th><th>详情</th><th v-if="store.isAdmin">操作</th></tr>
          </thead>
          <tbody>
            <tr v-if="!procs.length"><td colspan="4" class="muted">暂无进程信息</td></tr>
            <tr v-for="p in procs" :key="p.name">
              <td class="mono"><strong>{{ p.name }}</strong></td>
              <td>
                <span class="pill" :class="p.state === 'RUNNING' ? 'ok' : p.state === 'FATAL' ? 'err' : 'warn'">
                  {{ p.state }}
                </span>
              </td>
              <td class="mono muted">{{ p.detail || "-" }}</td>
              <td v-if="store.isAdmin">
                <div class="btn-row">
                  <button class="btn sm" @click="doSvc(p.name, 'restart')">重启</button>
                  <button class="btn sm" @click="doSvc(p.name, 'start')">启动</button>
                  <button class="btn sm danger" @click="doSvc(p.name, 'stop')">停止</button>
                  <button
                    v-if="svcLogMap[p.name]"
                    class="btn sm"
                    @click="jumpToLog(svcLogMap[p.name])"
                  >
                    日志
                  </button>
                </div>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Gateway Routing & Downstream Endpoints -->
    <div class="grid g-2 sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>下游与跨节点探测</h2>
          <button class="btn sm" :disabled="loadingRoute" @click="loadRouting">
            {{ loadingRoute ? "探测中…" : "重新探测" }}
          </button>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>服务节点</th><th>类型</th><th>状态</th><th>延迟</th></tr>
            </thead>
            <tbody>
              <tr v-if="!(routing?.endpoints || []).length"><td colspan="4" class="muted">加载中…</td></tr>
              <tr v-for="ep in routing?.endpoints || []" :key="ep.id">
                <td><strong>{{ ep.name }}</strong></td>
                <td><span class="pill">{{ ep.kind }}</span></td>
                <td>
                  <span class="pill" :class="ep.ok ? 'ok' : 'err'">
                    {{ ep.ok ? `HTTP ${ep.code}` : (ep.code ? `HTTP ${ep.code}` : "离线") }}
                  </span>
                </td>
                <td class="mono">{{ ep.ms != null ? ep.ms + "ms" : "-" }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>网关模型路由表</h2>
          <div class="btn-row">
            <span class="pill" :class="routing?.flags?.least_load_routing ? 'ok' : ''">
              {{ routing?.flags?.least_load_routing ? "最小负载路由" : "静态路由" }}
            </span>
            <span class="pill" :class="routing?.flags?.thinking_budget_guard ? 'info' : ''">
              {{ routing?.flags?.thinking_budget_guard ? "思考预算守卫" : "无守卫" }}
            </span>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>对外模型名</th><th>上游地址</th></tr>
            </thead>
            <tbody>
              <tr v-for="(up, m) in routing?.model_routes || {}" :key="m">
                <td class="mono"><strong>{{ m }}</strong></td>
                <td class="mono muted">{{ up }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- One-Click Ops Diagnostics (Admin Only) -->
    <div v-if="store.isAdmin" class="card sec-gap">
      <div class="card-h">
        <h2>一键运维巡检</h2>
        <div class="btn-row">
          <button class="btn sm ok" @click="runDiag('text_probe')">文本 3 题探活</button>
          <button class="btn sm" @click="runDiag('vision_probe')">512² 视觉探活</button>
          <button class="btn sm" @click="runDiag('ecosystem_probe')">7 节点探活</button>
          <button class="btn sm primary" @click="runDiag('contract')">20/20 契约门禁</button>
          <button class="btn sm warn" @click="runDiag('quick_bench')">并发压测 (N=1/4)</button>
        </div>
      </div>
    </div>


    <!-- Standalone Hybrid Search Engine Mid-Platform -->
    <div class="card sec-gap">
      <div class="card-h">
        <h2>自建混合搜索中台</h2>
        <div class="btn-row">
          <span v-if="searchStats" class="pill info mono">
            本地索引 {{ searchStats.index?.total_indexed_docs ?? 0 }} 篇 · 插件 {{ (searchStats.plugins || []).filter((x) => x.ok).length }}
          </span>
          <span v-if="searchStats" class="pill ok mono">
            缓存命中 {{ searchStats.runtime?.query_cache_hit_pct ?? 0 }}%
          </span>
          <button class="btn sm" :disabled="loadingSearch" @click="loadSearchStats">
            {{ loadingSearch ? "刷新中…" : "刷新" }}
          </button>
          <button v-if="store.isAdmin" class="btn sm" @click="doClearSearchCache">清 L1 缓存</button>
        </div>
      </div>

      <div v-if="searchStats" class="search-kpi-grid" style="margin-bottom:12px">
        <div class="sk-card">
          <div class="sk-l">本地 FTS5 文档库</div>
          <div class="sk-v mono">{{ searchStats.index?.total_indexed_docs ?? 0 }}</div>
          <div class="sk-s">完整网页 {{ searchStats.index?.full_pages_cached ?? 0 }} · MCP 调用 {{ searchStats.index?.mcp_calls_total ?? 0 }}</div>
        </div>
        <div class="sk-card">
          <div class="sk-l">L1 查询缓存</div>
          <div class="sk-v mono">{{ searchStats.index?.active_query_cache ?? 0 }}</div>
          <div class="sk-s">累计命中 {{ searchStats.index?.query_cache_hits ?? 0 }} 次</div>
        </div>
        <div class="sk-card">
          <div class="sk-l">网页正文命中</div>
          <div class="sk-v mono">{{ searchStats.runtime?.page_cache_hit_pct ?? 0 }}%</div>
          <div class="sk-s">总抓取 {{ searchStats.runtime?.total_fetches ?? 0 }} · 省出网 {{ searchStats.runtime?.l2_page_hits ?? 0 }} 次</div>
        </div>
        <div class="sk-card">
          <div class="sk-l">302 外链点击统计</div>
          <div class="sk-v mono">{{ searchStats.index?.total_outbound_clicks ?? 0 }}</div>
          <div class="sk-s">在途合并 {{ searchStats.runtime?.coalesced_hits ?? 0 }} · 本地直出 {{ searchStats.runtime?.local_fastpath_hits ?? 0 }}</div>
        </div>
      </div>

      <div v-if="store.isAdmin" class="search-seed-row">
        <input
          v-model="seedUrl"
          type="url"
          class="input mono"
          placeholder="投喂公网技术文档 URL 抓取入库（自动去脚本并写入 FTS5 索引），如 https://www.sglang.io/"
          @keydown.enter.prevent="doSeedUrl"
        />
        <button class="btn sm primary" :disabled="seeding || !seedUrl.trim()" @click="doSeedUrl">
          {{ seeding ? "抓取中…" : "抓入本地库" }}
        </button>
      </div>

      <div class="table-wrap" style="margin-top:10px">
        <table>
          <thead>
            <tr><th>搜索源</th><th>路由分类</th><th>熔断状态</th><th>请求 / 成功 / 失败</th><th>平均耗时</th></tr>
          </thead>
          <tbody>
            <tr v-if="!searchStats?.providers?.length"><td colspan="5" class="muted">加载中…</td></tr>
            <tr v-for="p in searchStats?.providers || []" :key="p.name">
              <td><strong>{{ p.label }}</strong> <span class="mono muted" style="font-size:11px">({{ p.name }})</span></td>
              <td><span class="pill">{{ p.category }}</span></td>
              <td>
                <span class="pill" :class="p.circuit === 'closed' ? 'ok' : p.circuit === 'open' ? 'err' : 'warn'">
                  {{ p.circuit === "closed" ? "正常" : p.circuit === "open" ? `熔断 (${p.cooldown_rem_s}s)` : "半开探测" }}
                </span>
              </td>
              <td class="mono">{{ p.requests }} / {{ p.successes }} / {{ p.failures }}</td>
              <td class="mono muted">{{ p.ewma_ms ? `${p.ewma_ms}ms` : "-" }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div v-if="searchStats?.index?.top_clicked_docs?.length" style="margin-top:12px">
        <div class="muted" style="font-size:11.5px;margin-bottom:6px">热门外链点击排行（经由受控 302 跳转统计）</div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>标题</th><th>目标域名</th><th>跳转 ID</th><th>点击次数</th></tr>
            </thead>
            <tbody>
              <tr v-for="c in searchStats.index.top_clicked_docs" :key="c.doc_id">
                <td>
                  <a :href="c.redirect_url" target="_blank" rel="noopener noreferrer nofollow ugc" class="md-link">{{ c.title }}</a>
                </td>
                <td class="mono muted">{{ c.host }}</td>
                <td class="mono muted">{{ c.doc_id }}</td>
                <td class="mono"><strong>{{ c.clicks }}</strong></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div v-if="store.isAdmin" style="margin-top:16px;padding-top:14px;border-top:1px solid var(--line-soft, #e5e7eb)">
        <div class="card-h" style="margin-bottom:8px;padding:0">
          <h3 style="font-size:13.5px;margin:0">首页推荐热榜（AI 安全审查 & 排序）</h3>
          <div class="btn-row">
            <span v-if="searchHotlist" class="pill info mono">
              存储 {{ searchHotlist.backend || "-" }} · 通过 {{ (searchHotlist.items || []).length }} · 拦截 {{ (searchHotlist.rejected || []).length }}
            </span>
            <button class="btn sm primary" :disabled="refreshingHotlist" @click="doRefreshHotlist">
              {{ refreshingHotlist ? "AI 审查中…" : "立即审查刷新" }}
            </button>
          </div>
        </div>
        <div v-if="searchHotlist?.items?.length" class="btn-row" style="flex-wrap:wrap;gap:6px;margin-bottom:8px">
          <span v-for="(it, idx) in searchHotlist.items" :key="it.query" class="pill ok">
            #{{ idx + 1 }} [{{ it.tag }}] {{ it.query }} ({{ it.score }})
          </span>
        </div>
        <div v-if="searchHotlist?.rejected?.length" class="muted" style="font-size:11.5px">
          最近拦截：{{ searchHotlist.rejected.slice(0, 4).map((x) => `${x.title}（${x.reason}）`).join("；") }}
        </div>
      </div>

      <div v-if="store.isAdmin" style="margin-top:16px;padding-top:14px;border-top:1px solid var(--line-soft, #e5e7eb)">
        <div class="card-h" style="margin-bottom:8px;padding:0">
          <h3 style="font-size:13.5px;margin:0">MCP & 外部检索留痕审计</h3>
          <div class="btn-row">
            <span v-if="searchAudit?.summary" class="pill info mono">
              MCP {{ searchAudit.summary.mcp_calls }} 次 · 独立客户端 {{ searchAudit.summary.unique_clients }} · 总留痕 {{ searchAudit.summary.total_calls }}
            </span>
            <select v-model="auditChannel" class="input" style="height:28px;padding:0 8px;width:auto;font-size:12px" @change="loadSearchAudit">
              <option value="all">全部通道</option>
              <option value="mcp">仅 MCP</option>
              <option value="web">仅 Web</option>
              <option value="infra_agent">仅运维Agent</option>
            </select>
            <input
              v-model="auditFilter"
              class="input"
              style="height:28px;width:170px;font-size:12px"
              placeholder="筛选关键词 / 客户端 / IP"
              @keydown.enter.prevent="loadSearchAudit"
            />
            <button class="btn sm" @click="loadSearchAudit">查询</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>时间</th><th>通道</th><th>客户端 / IP</th><th>工具</th><th>检索词 / 目标 URL</th><th>命中</th><th>耗时</th><th>状态</th></tr>
            </thead>
            <tbody>
              <tr v-if="!searchAudit?.items?.length"><td colspan="8" class="muted">暂无留痕记录</td></tr>
              <tr v-for="row in (searchAudit?.items || []).slice(0, 25)" :key="row.id">
                <td class="mono muted" style="white-space:nowrap">{{ fmtAuditTs(row.ts) }}</td>
                <td><span class="pill" :class="row.channel === 'mcp' ? 'info' : ''">{{ row.channel }}</span></td>
                <td class="mono" style="font-size:11.5px">
                  <div>{{ row.client_name || "-" }}</div>
                  <div class="muted">{{ row.caller_ip || "-" }}</div>
                </td>
                <td class="mono">{{ row.tool_name || row.method }}</td>
                <td style="max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" :title="row.query_text">
                  {{ row.query_text || "-" }}
                </td>
                <td class="mono">{{ row.result_count }}</td>
                <td class="mono muted">{{ row.latency_ms ? `${row.latency_ms}ms` : "-" }}</td>
                <td>
                  <span class="pill" :class="row.status === 'ok' ? 'ok' : row.status === 'blocked' ? 'warn' : 'err'">{{ row.status }}</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- Immutable Release Switcher -->
    <div class="card sec-gap">
      <div class="card-h">
        <h2>引擎版本切换</h2>
        <span class="pill info mono">当前 {{ releases?.current || "-" }}</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>版本目录</th><th>构建版本 / SHA</th><th>组件</th><th>构建时间</th><th>状态</th><th v-if="store.isAdmin">操作</th></tr>
          </thead>
          <tbody>
            <tr v-if="!releaseList.length"><td colspan="6" class="muted">暂无可用版本</td></tr>
            <tr v-for="v in releaseList" :key="v.name || v.version">
              <td class="mono"><strong>{{ v.name || v.version }}</strong></td>
              <td class="mono muted">
                {{ v.build?.version || "-" }}
                <span v-if="v.build?.git_sha">({{ v.build.git_sha.slice(0, 8) }})</span>
              </td>
              <td>
                <div class="btn-row">
                  <span v-if="v.has_strata" class="pill ok">strata</span>
                  <span v-if="v.has_vision" class="pill info">vision</span>
                </div>
              </td>
              <td class="mono muted">{{ (v.build?.built_at || "").slice(0, 19).replace("T", " ") || "-" }}</td>
              <td><span class="pill" :class="(v.is_current || v.active) ? 'ok' : ''">{{ (v.is_current || v.active) ? "当前" : "待机" }}</span></td>
              <td v-if="store.isAdmin">
                <button v-if="!(v.is_current || v.active)" class="btn sm primary" @click="doSwitchRel(v.name || v.version)">切换</button>
                <span v-else class="muted">-</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>
