<script setup>
import { computed, onMounted, ref } from "vue";
import Icon from "../../../src/components/ui/Icon.vue";
import { auth, authSummary, authSignedIn, openAuthModal } from "../auth";
import { fetchEngineStatus } from "../api";
import { showToast } from "../ui";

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

const wsUrls = computed(() => {
  const proto = typeof location !== "undefined" && location.protocol === "https:" ? "wss:" : "ws:";
  const host = typeof location !== "undefined" ? location.host : "ai.ssemarket.cn";
  return { realtime: `${proto}//${host}/v1/realtime`, backend: `${proto}//${host}/backend` };
});

async function copyText(text, label = "已复制") {
  try {
    await navigator.clipboard.writeText(text);
    showToast(`${label}：${text}`, "ok");
  } catch {
    showToast(text, "info", 5000);
  }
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
    ws.onopen = () => finish({ ok: true, reason: "握手成功（101 Upgrade + Sec-WebSocket-Accept）" });
    ws.onerror = () =>
      finish({
        ok: false,
        reason: authSignedIn()
          ? "WebSocket 握手失败（请查看网关日志或网络/代理 Upgrade 转发）"
          : "未登录或未携带同源 Cookie：浏览器 WebSocket 不能自定义 Authorization，仅 API Token 时请用 HTTP 音频回合",
      });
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
  ["WebSocket 全双工（/backend、/v1/realtime）", "支持", "网关真 WS 反向代理：同源 Cookie/API key 鉴权 + 代持 key + 原始帧双向透传"],
  ["HTTP 音频回合（回退）", "支持", "16kHz WAV → input_audio → 24kHz WAV；WS 不可用时自动回退"],
  ["全双工 Computer Use（边说边操作）", "支持", "/backend FC full_duplex：16kHz PCM + server_vad + 24kHz 语音 + computer_action 工具循环 + 语音插话 preempt（类 SkyDive）"],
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
          <h2>全双工 WebSocket 与 HTTP 回退</h2>
          <span class="pill ok">语音对话</span>
        </div>
        <ul class="omni-info-list">
          <li><strong>全双工 WebSocket（首选）</strong>：网关已实现真 WS 反向代理（<code>/v1/realtime</code> 与 <code>/backend</code>），与普通 HTTP 共用鉴权门禁（OAuth Cookie 或 API key），升级后剥离 <code>Origin</code>/<code>Referer</code>/<code>Cookie</code> 并注入引擎 key，原始 WebSocket 帧双向透传。</li>
          <li><strong>浏览器语音路径</strong>：24kHz PCM16 分片 → <code>input_audio_buffer.append</code>，<code>session.update.turn_detection=server_vad</code> 自动断句；<code>response.audio_transcript.delta</code> 文本 + <code>response.audio.delta</code> base64 PCM16@24kHz 边收边播；新语音 <code>speech_started</code> 触发服务端取消并立即打断本地播放（barge-in）。</li>
          <li><strong>鉴权说明</strong>：浏览器 WebSocket API 不能自定义 <code>Authorization</code> 头，因此 WS 依赖同源 OAuth 登录 Cookie；如果浏览器只设置了 API Token（未登录），WS 握手会被 401 拒绝，页面自动回退 HTTP 音频回合（可带 Authorization）。</li>
          <li><strong>HTTP 音频回合（自动回退）</strong>：16kHz 单声道 WAV → <code>input_audio</code> + <code>modalities:["text","audio"]</code> → 24kHz WAV 播放，支持停止/打断。</li>
          <li><strong>全双工 Computer Use（类似 SkyDive，边听边说边操作）</strong>：同一 <code>/backend</code> FC full_duplex 会话中，16kHz PCM 持续输入 + <code>server_vad</code> 自动断句，桌面截图通过 <code>input.append</code> 送入并循环执行 <code>computer_action</code> → <code>tool_result</code>；24kHz 语音回复边收边播；用户随时说话触发引擎 <code>preempt</code> 子会话，可插话打断/改任务。入口：<a href="#/duplexcu">「全双工 Computer Use」标签页</a>。</li>
        </ul>
        <div class="omni-ws-result mono">
          <div>/v1/realtime：<code>{{ wsUrls.realtime }}</code> <button type="button" class="chip" style="height:22px;font-size:10.5px;margin-left:4px" @click="copyText(wsUrls.realtime, '已复制 URL')">复制</button></div>
          <div>/backend：<code>{{ wsUrls.backend }}</code> <button type="button" class="chip" style="height:22px;font-size:10.5px;margin-left:4px" @click="copyText(wsUrls.backend, '已复制 URL')">复制</button></div>
        </div>
        <div class="btn-row" style="margin-top:10px">
          <button type="button" class="btn sm" :disabled="wsResult.probing" @click="probeWs">
            <Icon :name="wsResult.probing ? 'loader' : 'network'" :size="13" :class="{ 'ico-spin': wsResult.probing }" />
            {{ wsResult.probing ? "探测中…" : "探测 WebSocket Upgrade" }}
          </button>
          <span class="muted" style="font-size:11.5px">浏览器握手探测（4 秒超时，自动携带同源 Cookie；未登录/仅 Token 时预期失败）</span>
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
