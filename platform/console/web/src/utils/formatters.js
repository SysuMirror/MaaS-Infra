/** Human-friendly Chinese formatters for Agent HITL approvals, tool args/results, and audit logs. */

const ACTION_LABELS = {
  start: "启动",
  stop: "停止",
  restart: "重启",
};

const CLEANUP_LABELS = {
  vision_tmp: "视觉临时图片缓存 (/tmp/strata-vision*)",
  empty_tmp_dirs: "陈旧空临时目录 (/tmp/tmp*)",
  infer_cache: "已归档本地推理分段缓存",
};

const PARAM_LABELS = {
  name: "目标服务",
  action: "执行动作",
  operation: "调度类型",
  gpus: "目标显卡",
  gpu: "目标显卡",
  target: "目标对象",
  dry_run: "预检模式",
  source: "日志源",
  lines: "读取行数",
  q: "筛选关键词",
  range: "统计窗口",
  request_id: "请求 ID",
  model: "模型",
  errors_only: "仅看异常",
  limit: "条数上限",
  rel_path: "文件路径",
  start_line: "起始行",
  end_line: "结束行",
  preset: "诊断命令",
  kind: "巡检项目",
  route: "目标页面",
  ref_id: "控件编号",
  label: "控件名称",
  reason: "操作说明",
  option: "目标选项",
  note: "讲解气泡",
  direction: "滚动方向",
  text: "输入文本",
  risk: "风险等级",
  include_summary: "包含指标摘要",
};

const PROBE_LABELS = {
  text_probe: "文本 3 题探活",
  vision_probe: "512² 视觉探活",
  ecosystem_probe: "全生态 7 节点探活",
  contract: "20/20 接口契约检查",
};

function fmtVal(key, val) {
  if (val == null || val === "") return "-";
  if (key === "action") return ACTION_LABELS[val] || String(val);
  if (key === "target" && CLEANUP_LABELS[val]) return CLEANUP_LABELS[val];
  if (key === "kind" && PROBE_LABELS[val]) return PROBE_LABELS[val];
  if (key === "gpus" && Array.isArray(val)) return val.map((g) => `GPU ${g}`).join("、");
  if (key === "gpu" && typeof val === "number") return `GPU ${val}`;
  if (typeof val === "boolean") return val ? "是" : "否";
  if (Array.isArray(val)) return val.join(", ");
  if (typeof val === "object") {
    return Object.entries(val)
      .map(([k, v]) => `${PARAM_LABELS[k] || k}=${v}`)
      .join(" · ");
  }
  return String(val);
}

/** Format a HITL confirmation card into clear, human-friendly rows + impact note. */
export function formatConfirmMeta(c) {
  const name = c?.tool_name || "";
  const a = c?.args || {};
  const rows = [];
  let impact = "";
  let badge = "高危变更";

  if (name === "manage_service") {
    badge = "服务变更";
    rows.push({ label: "目标服务", value: a.name || "-", mono: true });
    rows.push({ label: "执行动作", value: `${ACTION_LABELS[a.action] || a.action || "-"}` });
    if (a.name === "strata-a") impact = "LLM 主引擎将短暂中断约 8~15 秒后恢复。";
    else if (a.name === "tts-tunnel") impact = "仅影响语音合成隧道连接，不影响 LLM 主推理服务。";
    else if (a.name === "face-service") impact = "人脸识别服务将短暂不可用约 2~3 秒。";
    else impact = "该托管进程将短暂重启或变更运行状态。";
  } else if (name === "manage_gpu") {
    badge = "显卡调度";
    const opMap = { llm: "切换 LLM 显卡分配", face: "切换人脸服务设备", release: "释放整张显卡" };
    rows.push({ label: "操作类型", value: opMap[a.operation] || a.operation || "-" });
    if (a.operation === "llm") {
      rows.push({ label: "目标显卡", value: (a.gpus || []).map((g) => `GPU ${g}`).join(" + ") || "-" });
      impact = "会自动暂挂 watchdog、更新显卡分配并重启 strata-a（约 8~15 秒）。";
    } else if (a.operation === "face") {
      rows.push({ label: "目标设备", value: String(a.target || "cpu").toUpperCase() });
      impact = "face-service 将迁移到新设备，短暂中断约 2 秒。";
    } else {
      rows.push({ label: "释放卡号", value: `GPU ${a.gpu ?? "-"}` });
      impact = "迁走本 Pod 在该卡上的全部服务，腾出显存供他人使用。";
    }
  } else if (name === "ui_click") {
    badge = "页面高危操作";
    rows.push({ label: "目标控件", value: a.target || a.ref_id || "-", mono: false });
    if (a.reason) rows.push({ label: "操作说明", value: a.reason });
    impact = "运维Agent 将模拟光标点击该高危按钮并触发对应操作，请确认后放行。";
  } else if (name === "cleanup_storage") {
    badge = "存储清理";
    rows.push({ label: "清理对象", value: CLEANUP_LABELS[a.target] || a.target || "-" });
    impact = "仅删除可重建的临时缓存或已归档分段，不影响模型权重和主数据。";
  } else {
    for (const [k, v] of Object.entries(a)) {
      rows.push({ label: PARAM_LABELS[k] || k, value: fmtVal(k, v) });
    }
  }
  return { badge, rows, impact };
}

/** Format tool arguments into clean labeled pills (no raw JSON braces). */
export function formatArgChips(args) {
  if (!args || typeof args !== "object") return [];
  return Object.entries(args)
    .filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => ({
      label: PARAM_LABELS[k] || k,
      value: fmtVal(k, v),
    }));
}

/** Summarize structured JSON tool output into crisp human-readable lines; return null if plain text. */
export function summarizeToolOutput(toolName, rawText) {
  if (!rawText) return null;
  const trimmed = String(rawText).trim();
  if (!trimmed.startsWith("{") && !trimmed.startsWith("[")) return null;
  let d;
  try {
    d = JSON.parse(trimmed);
  } catch {
    return null;
  }

  const lines = [];
  if (toolName === "get_gpu_detail" || toolName === "get_cluster_overview") {
    if (Array.isArray(d.gpus)) {
      for (const g of d.gpus) {
        const usedG = g.mem_used_mib != null ? (g.mem_used_mib / 1024).toFixed(1) : "-";
        const totG = g.mem_total_mib != null ? (g.mem_total_mib / 1024).toFixed(1) : "-";
        const procs = Array.isArray(g.processes) ? g.processes.length : g.process_count ?? 0;
        lines.push({
          k: `GPU ${g.index}`,
          v: `显存 ${usedG}/${totG} GiB (${g.mem_pct ?? "-"}%) · 温度 ${g.temp_c ?? "-"}°C · 算力 ${g.util_pct ?? 0}% · ${procs} 进程`,
        });
      }
    }
    const sp = Array.isArray(d.spark) ? d.spark : d.spark?.cards || [];
    for (const c of sp) {
      lines.push({
        k: "Spark GB10",
        v: `内存 ${(c.used_mib / 1024).toFixed(1)}/${(c.total_mib / 1024).toFixed(0)} GiB · 温度 ${c.temp ?? "-"}°C`,
      });
    }
    if (Array.isArray(d.alerts)) {
      lines.push({
        k: "当前告警",
        v: d.alerts.length ? d.alerts.map((a) => a.title || a.detail).join("；") : "无告警",
      });
    }
    return lines.length ? lines : null;
  }

  if (toolName === "get_storage_status") {
    if (d.home_disk) {
      lines.push({
        k: "/home 主盘",
        v: `已用 ${d.home_disk.used_gib} / ${d.home_disk.total_gib} GiB (${d.home_disk.used_pct}%)`,
      });
    }
    if (d.tmp_disk) {
      lines.push({
        k: "/tmp 临时盘",
        v: `已用 ${d.tmp_disk.used_gib} / ${d.tmp_disk.total_gib} GiB (${d.tmp_disk.used_pct}%)`,
      });
    }
    if (d.vision_tmp) {
      lines.push({
        k: "视觉缓存",
        v: `${d.vision_tmp.total_mb ?? 0} MB · ${d.vision_tmp.empty_dirs ?? 0} 个空目录`,
      });
    }
    return lines.length ? lines : null;
  }

  if (toolName === "get_infer_analytics" && d.summary) {
    const s = d.summary;
    lines.push({ k: `窗口 (${d.range || "24h"})`, v: `总请求 ${s.total ?? 0} · 成功率 ${s.success_rate ?? "-"}%` });
    lines.push({ k: "首字延迟", v: `P50 ${s.ttft_p50_ms ?? "-"}ms · P95 ${s.ttft_p95_ms ?? "-"}ms · P99 ${s.ttft_p99_ms ?? "-"}ms` });
    lines.push({ k: "生成速度", v: `P50 ${s.decode_p50_tps ?? "-"} tok/s · KV 命中 ${s.kv_hit_pct ?? "-"}%` });
    return lines;
  }

  if (toolName === "get_routing_health") {
    const eps = d.endpoints || d.probes || [];
    for (const ep of eps.slice(0, 8)) {
      lines.push({
        k: ep.name || ep.id || "节点",
        v: `${ep.up || ep.ok ? "在线" : "离线"}${ep.latency_ms != null ? ` · ${Math.round(ep.latency_ms)}ms` : ""}`,
      });
    }
    return lines.length ? lines : null;
  }

  if (toolName === "web_search" && Array.isArray(d.results)) {
    const provStr = Array.isArray(d.providers_used) && d.providers_used.length ? ` · 源: ${d.providers_used.join("+")}` : "";
    const cacheTag = d.cache_hit && d.cache_hit !== "miss" ? ` · 命中 ${d.cache_hit}` : "";
    if (d.batch && Array.isArray(d.queries)) {
      lines.push({ k: "并发检索", v: `${d.queries.length} 组关键词 · 去重 ${d.results.length} 条${d.elapsed_ms ? ` · ${d.elapsed_ms}ms` : ""}${provStr}` });
    } else {
      lines.push({ k: d.intent ? `混合检索 (${d.intent})` : "混合检索", v: `${d.query || "-"} · ${d.results.length} 条${provStr}${cacheTag}` });
    }
    for (const r of d.results.slice(0, 5)) {
      lines.push({
        k: r.source || "网页",
        v: `${r.title || r.url}${r.snippet ? ` — ${r.snippet.slice(0, 90)}` : ""}`,
      });
    }
    return lines;
  }

  if (toolName === "web_fetch") {
    if (d.batch && Array.isArray(d.pages)) {
      lines.push({ k: "并发抓取", v: `成功 ${d.succeeded}/${d.total} 页${d.elapsed_ms ? ` · ${d.elapsed_ms}ms` : ""} · 纯文本脱脚本安全模式` });
      for (const p of d.pages) {
        lines.push({ k: p.ok ? (p.title || p.final_url || "网页") : "失败", v: p.ok ? `${p.chars} 字符 · ${p.final_url}` : (p.error || "抓取失败") });
      }
      return lines;
    }
    if (d.title) lines.push({ k: "网页标题", v: d.title });
    lines.push({ k: "来源地址", v: d.final_url || d.url || "-" });
    lines.push({
      k: "正文提取",
      v: `${d.chars ?? 0} 字符${d.truncated ? "（已截断）" : ""} · 纯文本脱脚本安全模式`,
    });
    return lines;
  }

  if (toolName === "read_log" && typeof d.lines === "string") {
    return [{ k: `${d.source || "日志"} (${d.returned ?? 0} 行)`, v: d.lines.slice(-600) || "(空)", pre: true }];
  }

  if (d.job_id) {
    lines.push({ k: "任务状态", v: `${d.state || "-"}${d.duration_ms != null ? ` · ${(d.duration_ms / 1000).toFixed(1)}s` : ""}` });
    if (Array.isArray(d.logs) && d.logs.length) {
      lines.push({ k: "尾部输出", v: d.logs.slice(-6).join("\n"), pre: true });
    }
    return lines;
  }

  // Generic compact key-value summary for flat objects
  if (!Array.isArray(d)) {
    const entries = Object.entries(d).slice(0, 6);
    for (const [k, v] of entries) {
      if (v != null && typeof v !== "object") {
        lines.push({ k: PARAM_LABELS[k] || k, v: String(v) });
      }
    }
    if (lines.length) return lines;
  }
  return null;
}

/** Human-readable formatting for flat audit/dry-run parameter objects. */
export function formatFlatKv(obj) {
  if (!obj || typeof obj !== "object") return String(obj ?? "");
  const parts = [];
  for (const [k, v] of Object.entries(obj)) {
    if (v === undefined || v === null || v === "") continue;
    parts.push(`${PARAM_LABELS[k] || k}: ${fmtVal(k, v)}`);
  }
  return parts.join(" · ");
}
