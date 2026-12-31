<script setup>
import { computed } from "vue";
import { closeRequestDrawer, fmtMs, fmtNum, store } from "../stores/console";

const dr = computed(() => store.requestDrawer);
const d = computed(() => dr.value.data || {});

const cachePct = computed(() => {
  const p = Number(d.value.prompt_tokens || 0);
  const c = Number(d.value.cached_tokens || 0);
  return p > 0 ? Math.min(100, (c * 100) / p).toFixed(1) : "0.0";
});

const hasRag = computed(() => d.value.mode && d.value.mode !== "no_rag");
</script>

<template>
  <Transition name="drawer-spring">
  <div v-if="dr.open" class="drawer-mask" @click.self="closeRequestDrawer">
    <aside class="drawer-panel">
      <div class="drawer-head">
        <div>
          <h3>请求明细</h3>
          <div class="mono muted" style="font-size:11.5px;margin-top:2px">{{ dr.id }}</div>
        </div>
        <button class="btn sm" @click="closeRequestDrawer">关闭</button>
      </div>

      <div class="drawer-body">
        <div v-if="dr.loading" class="muted" style="padding:24px 0;text-align:center">加载中…</div>
        <div v-else-if="dr.error" class="pill err">{{ dr.error }}</div>
        <template v-else>
          <div class="drawer-kpis">
            <div class="dk">
              <span>状态</span>
              <strong :class="(d.http_status >= 400 || d.state === 'error') ? 'c-err' : 'c-ok'">
                {{ d.http_status ?? d.state }}
              </strong>
            </div>
            <div class="dk">
              <span>首字延迟</span>
              <strong class="mono">{{ fmtMs(d.ttft_ms) }}</strong>
            </div>
            <div class="dk">
              <span>总耗时</span>
              <strong class="mono">{{ fmtMs(d.total_ms) }}</strong>
            </div>
            <div class="dk">
              <span>解码速度</span>
              <strong class="mono">{{ d.decode_tok_s ? d.decode_tok_s.toFixed(1) + " t/s" : "-" }}</strong>
            </div>
          </div>

          <div v-if="d.error" class="err-banner mono">{{ d.error }}</div>

          <div class="drawer-sec">
            <h4>基本信息</h4>
            <div class="kv-grid">
              <div><span>时间</span><b class="mono">{{ d.iso || "-" }}</b></div>
              <div><span>模型</span><b class="mono">{{ d.model || "-" }}</b></div>
              <div><span>路由池</span><b>{{ d.lane_label || d.lane || "-" }}</b></div>
              <div><span>路径</span><b class="mono">{{ d.path || "-" }}</b></div>
              <div><span>会话</span><b class="mono">{{ d.session || "-" }}</b></div>
              <div><span>结束原因</span><b class="mono">{{ d.finish_reason || "-" }}</b></div>
              <div><span>模式 / 流式</span><b class="mono">{{ d.mode || "no_rag" }} · {{ d.stream ? "SSE" : "Sync" }}</b></div>
              <div><span>客户端 UA</span><b class="mono">{{ d.ua || "-" }}</b></div>
            </div>
          </div>

          <div class="drawer-sec">
            <h4>Token 与 KV 缓存</h4>
            <div class="kv-grid">
              <div><span>输入 Tokens</span><b class="mono">{{ fmtNum(d.prompt_tokens) }}</b></div>
              <div><span>缓存命中</span><b class="mono">{{ fmtNum(d.cached_tokens) }} ({{ cachePct }}%)</b></div>
              <div><span>输出 Tokens</span><b class="mono">{{ fmtNum(d.completion_tokens) }}</b></div>
              <div><span>Prefill 速度</span><b class="mono">{{ d.prompt_tok_s ? d.prompt_tok_s.toFixed(1) + " t/s" : "-" }}</b></div>
              <div><span>正文字符</span><b class="mono">{{ fmtNum(d.content_chars) }}</b></div>
              <div><span>思考字符</span><b class="mono">{{ fmtNum(d.reasoning_chars) }}</b></div>
              <div><span>工具调用</span><b class="mono">{{ d.tool_calls ?? 0 }}</b></div>
              <div><span>截断 / 重试</span><b class="mono">{{ d.truncated ?? 0 }} / {{ d.retries ?? 0 }}</b></div>
            </div>
          </div>

          <div v-if="hasRag" class="drawer-sec">
            <h4>RAG 检索指标</h4>
            <div class="kv-grid">
              <div><span>检索耗时</span><b class="mono">{{ fmtMs(d.retrieve_ms) }}</b></div>
              <div><span>候选 / 命中块</span><b class="mono">{{ d.rag_candidates ?? 0 }} / {{ d.rag_chunks ?? 0 }}</b></div>
              <div><span>最高 / 最低分</span><b class="mono">{{ d.rag_score_max ?? "-" }} / {{ d.rag_score_min ?? "-" }}</b></div>
              <div><span>精排 / 重建</span><b class="mono">{{ d.rag_rerank ?? 0 }} / {{ d.rag_rebuild ?? 0 }}</b></div>
            </div>
          </div>

          <div class="drawer-sec">
            <h4>传输与归档</h4>
            <div class="kv-grid">
              <div><span>SSE 事件数</span><b class="mono">{{ d.events ?? "-" }}</b></div>
              <div><span>响应字节</span><b class="mono">{{ fmtNum(d.resp_bytes || d.bytes_out) }} B</b></div>
              <div><span>请求体字节</span><b class="mono">{{ fmtNum(d.client_bytes) }} B</b></div>
              <div><span>归档分片</span><b class="mono">{{ d.seg || "-" }}</b></div>
            </div>
          </div>
        </template>
      </div>
    </aside>
  </div>
  </Transition>
</template>
