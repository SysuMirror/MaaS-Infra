<script setup>
import { computed, onMounted, ref } from "vue";
import { infraApi } from "../api/client";
import { fmtMs, fmtNum, navigate, openRequestDrawer, showToast, store, watchJob } from "../stores/console";
import SparkLine from "../components/SparkLine.vue";
import TopologyMap from "../components/TopologyMap.vue";

const ov = computed(() => store.overview || {});
const ts = computed(() => store.timeseries || {});
const series = computed(() => ts.value.series || []);
const alerts = computed(() => ov.value.alert_summary?.alerts || []);
const hasCrit = computed(() => alerts.value.some((a) => a.severity === "critical"));
const routing = ref(null);
const lastLogLine = ref("");

const tabMap = { cluster: "services", gov: "governance" };

const gpus = computed(() => ov.value.gpus || []);
const sparkCard = computed(() => (ov.value.cluster?.spark?.cards || [])[0] || null);
const llm = computed(() => ov.value.llm_live || {});
const lt = computed(() => llm.value.last_timings || {});
const conc = computed(() => llm.value.concurrency || {});
const slots = computed(() => conc.value.slots || []);
const busySlots = computed(() => slots.value.filter((x) => x && x.busy).length);
const a24 = computed(() => ts.value.analytics?.last_24h || {});
const hourly = computed(() => ts.value.analytics?.hourly || []);

const mtpPct = computed(() =>
  (lt.value.draft_n || 0) > 0 ? `${((lt.value.draft_n_accepted * 100) / lt.value.draft_n).toFixed(1)}%` : "-"
);
const kvPct = computed(() => {
  const kvIn = conc.value.kv_inflight_tokens || 0;
  const kvBud = conc.value.kv_budget_tokens || 2880000;
  return ((kvIn * 100) / Math.max(1, kvBud)).toFixed(1);
});

const supList = computed(() => {
  const sup = ov.value.supervisor;
  if (!sup || typeof sup !== "object") return [];
  return Object.entries(sup)
    .filter(([, v]) => v && typeof v === "object" && "state" in v)
    .map(([name, v]) => ({ name, state: v.state }));
});
const supRunning = computed(() => supList.value.filter((p) => p.state === "RUNNING").length);

const miniBars = computed(() => {
  const arr = hourly.value.slice(-14);
  const mx = Math.max(1, ...arr.map((h) => h.requests || 0));
  return arr.map((h) => ({
    h: Math.max(8, Math.round(((h.requests || 0) * 100) / mx)),
    err: (h.errors || 0) > 0,
    tip: `${h.hour || ""}: ${h.requests || 0}`,
  }));
});

const recentRows = computed(() => {
  const inf = (ov.value.cluster?.in_flight || []).map((r) => ({ ...r, _live: true }));
  const rec = (ov.value.cluster?.recent || []).slice(0, 8);
  return [...inf, ...rec];
});

const llmUp = computed(() => !!llm.value.reachable && llm.value.loaded !== false);

function rowTime(r) {
  if (r.iso) return String(r.iso).slice(11, 19);
  if (r.ts) return new Date(r.ts * 1000).toTimeString().slice(0, 8);
  return "-";
}

function onTileMove(e) {
  const el = e.currentTarget;
  const r = el.getBoundingClientRect();
  el.style.setProperty("--mx", `${e.clientX - r.left}px`);
  el.style.setProperty("--my", `${e.clientY - r.top}px`);
}

async function quickDiag(kind) {
  const r = await infraApi.runDiag(kind);
  if (!r.ok) return showToast("失败: " + r.error);
  watchJob(r.data.id);
  showToast("已启动巡检任务");
}

onMounted(async () => {
  const [rt, lg] = await Promise.all([infraApi.routing(), infraApi.logs("strata-llm", 8, "")]);
  if (rt.ok) routing.value = rt.data;
  if (lg.ok && lg.data?.lines?.length) {
    lastLogLine.value = lg.data.lines.slice(-4).join("\n");
  }
});
</script>

<template>
  <div>
    <!-- Compact Alert Banner (only when alerts exist) -->
    <div v-if="alerts.length" class="alert-strip" :class="hasCrit ? 'critical' : 'warn'">
      <span class="dot" :class="hasCrit ? 'err' : 'warn'"></span>
      <b style="font-size:12.5px" :style="{ color: hasCrit ? 'var(--err-text)' : 'var(--warn-text)' }">
        {{ alerts.length }} 条告警
      </b>
      <span
        v-for="(a, i) in alerts"
        :key="i"
        class="alert-chip"
        :class="a.severity"
        @click="navigate(tabMap[a.tab] || a.tab || 'overview')"
      >
        {{ a.title }} · {{ a.detail }}
      </span>
    </div>

    <!-- 3×3 Center-Logo Magnetic Live-Tile Bento Matrix -->
    <section class="bento-hub">
      <!-- NW: GPU Cluster Tile -->
      <article class="live-tile tone-blue" @mousemove="onTileMove" @click="navigate('gpu')">
        <div class="tile-head">
          <span class="tile-tag"><i class="tile-ico">▦</i>显卡集群</span>
          <span class="pill info mono">3×4090D{{ sparkCard ? " + GB10" : "" }}</span>
        </div>
        <div class="tile-gpu-list">
          <div v-for="g in gpus" :key="g.index" class="tg-row">
            <span class="mono tg-id">G{{ g.index }}</span>
            <div class="bar" style="flex:1">
              <i
                :style="{
                  width: Math.min(100, g.mem_pct || 0) + '%',
                  background: (g.mem_pct || 0) > 92 ? 'var(--err)' : (g.mem_pct || 0) > 75 ? 'var(--accent)' : 'var(--ok)',
                }"
              ></i>
            </div>
            <span class="mono tg-val">{{ ((g.mem_used_mib || 0) / 1024).toFixed(1) }}G</span>
            <span class="mono tg-tmp">{{ g.temp_c ?? "-" }}°</span>
          </div>
          <div v-if="sparkCard" class="tg-row">
            <span class="mono tg-id" style="color:var(--purple)">SP</span>
            <div class="bar" style="flex:1">
              <i :style="{ width: Math.min(100, (sparkCard.used_mib * 100) / Math.max(1, sparkCard.total_mib)) + '%', background: 'var(--purple)' }"></i>
            </div>
            <span class="mono tg-val">{{ (sparkCard.used_mib / 1024).toFixed(0) }}G</span>
            <span class="mono tg-tmp">{{ sparkCard.temp ?? "-" }}°</span>
          </div>
        </div>
        <div class="tile-foot">
          <span>切卡 / 释放 / 进程</span>
          <span class="tile-arrow">→</span>
        </div>
      </article>

      <!-- N: Real-time Engine Decode & Slots Tile -->
      <article class="live-tile tone-purple" @mousemove="onTileMove" @click="navigate('infer')">
        <div class="tile-head">
          <span class="tile-tag"><i class="tile-ico">⚡</i>实时解码</span>
          <span class="pill info mono">MTP {{ mtpPct }}</span>
        </div>
        <div class="tile-big mono">
          {{ (lt.predicted_per_second || 0).toFixed(1) }}<small>t/s</small>
        </div>
        <SparkLine :values="series.map((p) => p.decode_tok_s || 0)" color="#7c3aed" fill="rgba(124,58,237,.14)" :height="28" />
        <div class="tile-slots-row">
          <span
            v-for="i in 8"
            :key="i"
            class="slot-led"
            :class="{ on: slots[i - 1]?.busy }"
            :title="`Slot #${i - 1}`"
          ></span>
          <span class="mono muted" style="margin-left:auto;font-size:11px">
            {{ busySlots }}/{{ conc.serving ?? 8 }} 槽 · KV {{ kvPct }}%
          </span>
        </div>
      </article>

      <!-- NE: 24h Traffic & Tokens Tile -->
      <article class="live-tile tone-cyan" @mousemove="onTileMove" @click="navigate('infer')">
        <div class="tile-head">
          <span class="tile-tag"><i class="tile-ico">◔</i>24h 推理</span>
          <span class="pill ok mono">{{ a24.success_rate_pct ?? 100 }}%</span>
        </div>
        <div class="tile-dual">
          <div>
            <div class="tile-big mono">{{ fmtNum(a24.requests || 0) }}</div>
            <span class="muted" style="font-size:11px">请求 · 累计 {{ fmtNum(ts.analytics?.all_time_requests || 0) }}</span>
          </div>
          <div style="text-align:right">
            <div class="tile-mid mono">{{ fmtNum(a24.total_tokens || 0) }}</div>
            <span class="muted" style="font-size:11px">缓存命中 {{ a24.prefix_hit_pct ?? 0 }}%</span>
          </div>
        </div>
        <div class="mini-bars">
          <span
            v-for="(b, idx) in miniBars"
            :key="idx"
            class="mb-col"
            :class="{ err: b.err }"
            :style="{ height: b.h + '%' }"
            :title="b.tip"
          ></span>
        </div>
      </article>

      <!-- W: Services & Cross-Node Routing Tile -->
      <article class="live-tile tone-teal" @mousemove="onTileMove" @click="navigate('services')">
        <div class="tile-head">
          <span class="tile-tag"><i class="tile-ico">◫</i>服务与路由</span>
          <span class="pill ok mono">{{ supRunning }}/{{ supList.length }} 运行</span>
        </div>
        <div class="tile-node-grid">
          <div v-for="ep in (routing?.endpoints || []).slice(0, 6)" :key="ep.id" class="tn-chip">
            <span class="dot" :class="ep.ok ? 'ok' : 'err'"></span>
            <span class="tn-name">{{ ep.id }}</span>
            <span class="mono muted" style="margin-left:auto;font-size:10.5px">{{ ep.ok && ep.ms != null ? Math.round(ep.ms) + "ms" : "离线" }}</span>
          </div>
        </div>
        <div class="tile-foot">
          <span>启停 · 版本 · 路由表</span>
          <span class="tile-arrow">→</span>
        </div>
      </article>

      <!-- ★ CENTER CORE TILE: Logo + Cluster Heartbeat + Quick Actions ★ -->
      <article class="live-tile core-tile" @mousemove="onTileMove">
        <div class="core-ring">
          <img :src="'/web/logo.svg'" alt="SysuMirror" class="core-logo" @error="$event.target.style.display = 'none'" />
        </div>
        <h1 class="core-title">SysuMirror Infra</h1>
        <div class="core-status">
          <span class="dot" :class="!llmUp ? 'err' : hasCrit ? 'err' : alerts.length ? 'warn' : 'ok'"></span>
          <span>{{ !llmUp ? "主引擎未加载" : alerts.length ? `运行中 · ${alerts.length} 告警` : "全链路运行正常" }}</span>
        </div>
        <div class="core-meta mono">
          <span>{{ ov.live_point?.gw_rps ?? 0 }} RPS</span>
          <span>·</span>
          <span>Prefill {{ (lt.prompt_per_second || 0).toFixed(0) }} t/s</span>
          <span>·</span>
          <span>{{ ov.services?.llm?.gpus?.length || 2 }} GPU</span>
        </div>
        <div class="core-actions">
          <button class="btn sm primary" @click.stop="navigate('playground')">在线调试</button>
          <button class="btn sm" @click.stop="navigate('gpu')">切卡调度</button>
          <button class="btn sm" @click.stop="store.cmdOpen = true">⌘K</button>
        </div>
      </article>

      <!-- E: Live Playground & Diagnostics Tile -->
      <article class="live-tile tone-indigo" @mousemove="onTileMove" @click="navigate('playground')">
        <div class="tile-head">
          <span class="tile-tag"><i class="tile-ico">▶</i>调试与压测</span>
          <span class="pill info">Text & Vision</span>
        </div>
        <div class="tile-quick-grid">
          <button class="tq-btn" @click.stop="quickDiag('text_probe')">文本 3 题探活</button>
          <button class="tq-btn" @click.stop="quickDiag('vision_probe')">512² 视觉探活</button>
          <button class="tq-btn" @click.stop="quickDiag('ecosystem_probe')">7 节点探活</button>
          <button class="tq-btn accent" @click.stop="quickDiag('contract')">20/20 契约</button>
        </div>
        <div class="tile-foot">
          <span>进入 Playground & 报告库</span>
          <span class="tile-arrow">→</span>
        </div>
      </article>

      <!-- SW: Gateway Governance & Storage Tile -->
      <article class="live-tile tone-amber" @mousemove="onTileMove" @click="navigate('governance')">
        <div class="tile-head">
          <span class="tile-tag"><i class="tile-ico">◈</i>治理与风控</span>
          <span class="pill" :class="ov.governance?.maintenance_mode ? 'err' : 'ok'">
            {{ ov.governance?.maintenance_mode ? "维护中" : "正常放行" }}
          </span>
        </div>
        <div class="tile-kv-grid">
          <div class="tkv">
            <span>网关连接</span>
            <strong class="mono">{{ ov.gateway?.connections?.active ?? 0 }}/{{ ov.gateway?.connections?.max ?? 256 }}</strong>
          </div>
          <div class="tkv">
            <span>并发上限</span>
            <strong class="mono">{{ ov.governance?.max_inflight ?? 64 }}</strong>
          </div>
          <div class="tkv">
            <span>磁盘占用</span>
            <strong class="mono">{{ ov.host?.disks?.[0]?.pct ?? "-" }}%</strong>
          </div>
          <div class="tkv">
            <span>长文排队</span>
            <strong class="mono">{{ ov.governance?.long_ctx_max_queue ?? 8 }}</strong>
          </div>
        </div>
        <div class="tile-foot">
          <span>流控 · 清理 · 阈值 · 白名单</span>
          <span class="tile-arrow">→</span>
        </div>
      </article>

      <!-- S: Host System Load Tile -->
      <article class="live-tile tone-blue" @mousemove="onTileMove" @click="navigate('gpu')">
        <div class="tile-head">
          <span class="tile-tag"><i class="tile-ico">▤</i>主机负载</span>
          <span class="pill mono">FD {{ ov.host?.fds?.open ?? 0 }}</span>
        </div>
        <div class="tile-dual" style="margin-bottom:4px">
          <div>
            <div class="tile-mid mono">{{ ov.live_point?.cpu_pct ?? 0 }}%</div>
            <span class="muted" style="font-size:11px">CPU · Load {{ ov.host?.loadavg?.[0] ?? "-" }}</span>
          </div>
          <div style="text-align:right">
            <div class="tile-mid mono">{{ ov.host?.ram?.pct ?? 0 }}%</div>
            <span class="muted" style="font-size:11px">内存 {{ ov.host?.ram?.used_gib ?? "-" }}G</span>
          </div>
        </div>
        <SparkLine :values="series.map((p) => p.cpu_pct || 0)" color="#1a7cf8" fill="rgba(26,124,248,.12)" :height="26" />
        <div class="tile-foot mono" style="font-size:11px">
          <span>RX {{ ov.live_point?.net_rx_kbps ?? 0 }} KB/s</span>
          <span>TX {{ ov.live_point?.net_tx_kbps ?? 0 }} KB/s</span>
        </div>
      </article>

      <!-- SE: Real-time Logs & Audit Tile -->
      <article class="live-tile tone-slate" @mousemove="onTileMove" @click="navigate('logs')">
        <div class="tile-head">
          <span class="tile-tag"><i class="tile-ico">≡</i>实时日志</span>
          <span class="pill">11 路日志</span>
        </div>
        <div class="tile-log-preview mono">{{ lastLogLine || "点击进入实时日志与审计记录…" }}</div>
        <div class="tile-foot">
          <span>自动跟随 · 下载 · 审计</span>
          <span class="tile-arrow">→</span>
        </div>
      </article>
    </section>

    <!-- Bottom Dock: Interactive Topology + Clickable Recent Requests -->
    <div class="grid g-dock sec-gap">
      <div class="card">
        <div class="card-h">
          <h2>实时链路拓扑</h2>
          <span class="pill">点击任意节点跳转</span>
        </div>
        <TopologyMap :overview="ov" />
      </div>

      <div class="card">
        <div class="card-h">
          <h2>最近推理请求</h2>
          <button class="btn sm" @click="navigate('infer')">全部 57 万条 →</button>
        </div>
        <div class="table-wrap" style="max-height:230px">
          <table>
            <thead>
              <tr><th>时间</th><th>模型</th><th>首字 / 速度</th><th>状态</th></tr>
            </thead>
            <tbody>
              <tr v-if="!recentRows.length"><td colspan="4" class="muted">暂无推理记录</td></tr>
              <tr
                v-for="(r, i) in recentRows"
                :key="r.id || i"
                class="clickable"
                @click="r.id && openRequestDrawer(r.id)"
              >
                <td class="mono">{{ rowTime(r) }}</td>
                <td class="mono">{{ r.model || "-" }}</td>
                <td class="mono">{{ fmtMs(r.ttft_ms) }} / {{ r.decode_tok_s ? r.decode_tok_s.toFixed(0) + "t/s" : "-" }}</td>
                <td>
                  <span v-if="r._live" class="pill info">进行中</span>
                  <span v-else-if="r.http_status >= 400 || r.state === 'error'" class="pill err">{{ r.http_status || "ERR" }}</span>
                  <span v-else class="pill ok">{{ r.http_status || "OK" }}</span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</template>
