<script setup>
import { computed, onMounted, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import { auth, authSummary, authSignedIn, openAuthModal } from "../auth";
import { fetchEngineStatus } from "../api";

const loading = ref(false);
const data = ref({ health: null, status: null, models: null, error: "" });
const wsResult = ref({ backend: null, realtime: null, probing: false });

const st = computed(() => data.value.status || {});
const ctx = computed(() => st.value.context || {});
const modelName = computed(() => st.value.model || "MiniCPM-o-5.5");
const engineVersion = computed(() => st.value.engine_version || st.value.engine || "—");
const loaded = computed(() => st.value.loaded !== false && !!st.value.reachable);
const limits = computed(() => {
  const c = ctx.value.native || st.value.cache_max_tokens || 131072;
  return c;
});

function fmtContext(n) {
  const v = Number(n || 0);
  if (v >= 1024) return `${(v / 1024).toFixed(0)}K`;
  return String(v);
}

async function refresh() {
  loading.value = true;
  data.value = await fetchEngineStatus();
  loading.value = false;
}

function probeOne(path) {
  return new Promise((resolve) => {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}${path}`;
    let done = false;
    let ws = null;
    const finish = (out) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      try {
        ws?.close();
      } catch {
        /* ignore */
      }
      resolve({ url, ...out });
    };
    const timer = setTimeout(() => finish({ ok: false, reason: "握手/连接超时（4s）" }), 4000);
    try {
      ws = new WebSocket(url);
    } catch (e) {
      finish({ ok: false, reason: String(e?.message || e) });
      return;
    }
    ws.onopen = () => finish({ ok: true, reason: "握手成功（101 Upgrade）" });
    ws.onerror = () => finish({ ok: false, reason: "WebSocket 握手失败（公网入口 Upgrade 可能不完整，常见为 101 缺少 Upgrade / Sec-WebSocket-Accept）" });
    ws.onclose = (ev) => finish({ ok: false, reason: `连接关闭（code=${ev.code}）` });
  });
}

async function probeWs() {
  if (wsResult.value.probing) return;
  wsResult.value = { backend: null, realtime: null, probing: true };
  const [backend, realtime] = await Promise.all([probeOne("/backend"), probeOne("/v1/realtime")]);
  wsResult.value = { backend, realtime, probing: false };
}

const caps = [
  ["多模态文本 / 多轮对话", "支持", "/v1/chat/completions，流式 SSE"],
  ["图片理解（多图）", "支持", "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:...\"}}"],
  ["音频输入（WAV / MP3）", "支持", "{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"<base64>\",\"format\":\"wav\"}}"],
  ["视频理解（客户端抽帧）", "支持", "浏览器抽帧后作为多张 image_url"],
  ["视频理解（服务端抽帧 + 音轨）", "支持", "{\"type\":\"video_url\",\"video_url\":{\"url\":\"data:video/webm;base64,...\"}} + 顶层 video_options"],
  ["24kHz 语音输出 / TTS", "支持", "modalities:[\"text\",\"audio\"] + audio:{format,speed,voice}"],
  ["工具调用 / Computer Use", "支持", "OpenAI tools + tool_calls（computer_action / task_complete）"],
  ["WebSocket 全双工（/backend、/v1/realtime）", "公网入口受限", "当前公网 101 Upgrade 不完整；页面语音走 HTTP 音频回合"],
];

onMounted(refresh);
</script>

<template>
  <section class="omni-view" data-view="info" data-testid="omni-info">
    <div class="grid g-2 omni-info-grid">
      <div class="card">
        <div class="card-h">
          <div>
            <h2>服务状态与鉴权</h2>
            <p class="omni-sub">同源地址 <code>{{ typeof location !== "undefined" ? location.origin : "" }}</code> · OpenAI 兼容入口 <code>/v1/chat/completions</code></p>
          </div>
          <button type="button" class="btn sm" :disabled="loading" @click="refresh">
            <Icon :name="loading ? 'loader' : 'refresh'" :size="13" :class="{ 'ico-spin': loading }" /> 刷新状态
          </button>
        </div>

        <div class="grid g-2" style="gap:10px">
          <div class="gm">
            <span>引擎 / 模型</span>
            <strong class="mono">{{ modelName }}</strong>
          </div>
          <div class="gm">
            <span>状态</span>
            <strong class="mono" :class="loaded ? 'c-ok' : 'c-err'">{{ st.reachable === false ? "不可达" : loaded ? "已加载" : "未加载" }}</strong>
          </div>
          <div class="gm">
            <span>上下文窗口</span>
            <strong class="mono">{{ fmtContext(limits) }} tokens</strong>
          </div>
          <div class="gm">
            <span>引擎版本</span>
            <strong class="mono" style="font-size:11.5px;word-break:break-all">{{ engineVersion }}</strong>
          </div>
          <div class="gm">
            <span>登录状态</span>
            <strong class="mono" :class="authSignedIn() ? 'c-ok' : 'c-warn'">{{ authSummary() }}</strong>
          </div>
          <div class="gm">
            <span>浏览器 Token 存储</span>
            <strong class="mono" style="font-size:11.5px">{{ auth.token ? "strata.apikey 已设置" : (auth.ssoUser ? "未设置（登录无需 Token）" : "无 API Token") }}</strong>
          </div>
        </div>

        <div class="btn-row" style="margin-top:12px">
          <a class="btn sm primary" href="/auth/login?next=/omni"><Icon name="globe" :size="13" /> 软工集市登录</a>
          <button type="button" class="btn sm" @click="openAuthModal('')">设置 API Token</button>
          <a class="btn sm" href="/infra" title="Infra 控制台"><Icon name="activity" :size="13" /> 返回 /infra</a>
        </div>
        <div v-if="data.error" class="omni-error-box" style="margin-top:10px">{{ data.error }}</div>
        <p class="omni-hint muted">
          鉴权：未登录访问 <code>/v1/chat/completions</code> 会返回 401 <code>NOT_LOGGED_IN</code>。
          已通过软工集市登录时<strong>无需填写 Token</strong>：同源请求自动携带 <code>ssecho_session</code> Cookie，由网关校验并代持服务端 API Key，页面代码不接触密钥；浏览器本地 <code>strata.apikey</code> 仅作脚本/高级备用。
        </p>
      </div>

      <div class="card">
        <div class="card-h"><h2>能力与接口</h2></div>
        <div class="omni-table-wrap">
          <table class="omni-cap-table">
            <thead>
              <tr><th>能力</th><th>状态</th><th>接口 / 格式</th></tr>
            </thead>
            <tbody>
              <tr v-for="c in caps" :key="c[0]">
                <td>{{ c[0] }}</td>
                <td><span class="pill" :class="c[1] === '支持' ? 'ok' : 'warn'">{{ c[1] }}</span></td>
                <td class="mono">{{ c[2] }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <h2>HTTP 音频回合 vs WebSocket</h2>
          <span class="pill info">语音对话</span>
        </div>
        <ul class="omni-info-list">
          <li><strong>当前可用（HTTP 音频回合）</strong>：浏览器录音 → 16kHz 单声道 WAV → <code>input_audio</code> + <code>modalities:["text","audio"]</code> → 返回文本与 24kHz WAV；支持停止/中断请求和打断播放。</li>
          <li><strong>WebSocket 限制</strong>：公网入口 <code>wss://ai.ssemarket.cn/backend</code> 与 <code>/v1/realtime</code> 的 Upgrade 不完整（返回 101 但缺少 <code>Upgrade</code> / <code>Sec-WebSocket-Accept</code>），因此本页不使用原生全双工 WS。</li>
          <li>引擎本身支持原生 <code>/backend</code> 全双工 / FC 与 <code>/v1/realtime</code>（server_vad 异步 barge-in）；入口转发修复后可直接接入。</li>
        </ul>
        <div class="btn-row" style="margin-top:10px">
          <button type="button" class="btn sm" :disabled="wsResult.probing" @click="probeWs">
            <Icon :name="wsResult.probing ? 'loader' : 'network'" :size="13" :class="{ 'ico-spin': wsResult.probing }" />
            {{ wsResult.probing ? "探测中…" : "探测 WebSocket Upgrade" }}
          </button>
          <span class="muted" style="font-size:11.5px">仅做握手探测（4 秒超时），不会发送数据</span>
        </div>
        <div v-if="wsResult.backend || wsResult.realtime" class="omni-ws-result mono">
          <div>/backend：<span :class="wsResult.backend?.ok ? 'c-ok' : 'c-err'">{{ wsResult.backend?.ok ? "可用" : "不可用" }}</span> — {{ wsResult.backend?.reason }}</div>
          <div>/v1/realtime：<span :class="wsResult.realtime?.ok ? 'c-ok' : 'c-err'">{{ wsResult.realtime?.ok ? "可用" : "不可用" }}</span> — {{ wsResult.realtime?.reason }}</div>
        </div>
      </div>

      <div class="card">
        <div class="card-h"><h2>参考文档与协议备忘</h2></div>
        <div class="omni-doc-box">
          <a class="btn primary" href="https://ai.ssemarket.cn/skills/minicpmo-computer-use.md" target="_blank" rel="noopener">
            <Icon name="file" :size="14" /> /skills/minicpmo-computer-use.md ↗
          </a>
          <span class="muted" style="font-size:11.5px">完整协议、事件表、限制与验证命令（纯 Markdown，无需登录）</span>
        </div>
        <div class="omni-proto-grid">
          <div><code>POST /v1/chat/completions</code><p>OpenAI 兼容：文本 / 图片 / 音频 / 视频 / tools / structured / TTS 输出。</p></div>
          <div><code>WS /backend</code><p>原生全双工 / FC：session.init → input.append → response.* → unit.committed。</p></div>
          <div><code>WS /v1/realtime</code><p>OpenAI Realtime 兼容，server_vad 自动断句与打断。</p></div>
          <div><code>POST /v1/messages</code><p>Anthropic Messages 兼容入口（不支持音频/TTS）。</p></div>
          <div><code>video_options</code><p><code>fps</code> / <code>max_frames</code> / <code>max_side</code> / <code>extract_audio</code>（顶层）。</p></div>
          <div><code>audio</code><p>TTS：<code>format</code> = wav / mp3 / pcm16，<code>speed</code> 0.5–2.0，<code>voice</code> = seed / 参考音。</p></div>
        </div>
        <p class="omni-hint muted">
          不要把 <code>type:"video"</code> 与 <code>video_url</code> 混用（会构造空源导致服务端抽帧报错）；本页使用已验证的
          <code>{"type":"video_url","video_url":{"url":"data:video/webm;base64,..."}}</code>。
        </p>
      </div>
    </div>
  </section>
</template>
