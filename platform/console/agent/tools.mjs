/**
 * Real AI Infra SRE toolset for SysuMirror Pi Ops Agent.
 * Dual-role RBAC:
 * - admin: all 13 tools (read-only + logs/files/cmds/probes + HITL-confirmed mutations).
 * - guest: ONLY 6 public-sanitized read-only tools fetched WITHOUT admin credentials
 *          so every response passes through gateway public sanitizers (zero PII/URLs/logs/PIDs).
 * Every tool respects AbortSignal so clicking "停止" cancels immediately.
 */
import { execFile } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { promisify } from "node:util";
import { Type } from "@mariozechner/pi-ai";
import { webFetch, webFetchBatch, webSearch, webSearchBatch } from "./web_tools.mjs";
import { createBrowserUiTools } from "./ui_tools.mjs";

const execFileAsync = promisify(execFile);
const HOME = "/home/cloud";
const INFRA_BASE = "http://127.0.0.1:8080";
const TOKEN_PATH = "/home/cloud/deploy/infra-admin-token.txt";

function readAdminToken() {
  return fs.readFileSync(TOKEN_PATH, "utf-8").trim();
}

function combineSignals(userSignal, timeoutMs = 20000) {
  const tSig = AbortSignal.timeout(timeoutMs);
  if (!userSignal) return tSig;
  if (typeof AbortSignal.any === "function") return AbortSignal.any([userSignal, tSig]);
  return userSignal;
}

function sleepAbortable(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new Error("已中止"));
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error("已中止"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function infraFetch(apiPath, opts = {}, signal = null, timeoutMs = 20000, role = "admin") {
  const headers = {
    "Content-Type": "application/json",
    ...(opts.headers || {}),
  };
  if (role === "admin") {
    headers.Authorization = `Bearer ${readAdminToken()}`;
  }
  const res = await fetch(`${INFRA_BASE}${apiPath}`, {
    ...opts,
    signal: combineSignals(signal, timeoutMs),
    headers,
  });
  const text = await res.text();
  try {
    return { status: res.status, ...JSON.parse(text) };
  } catch {
    return { status: res.status, ok: false, error: text.slice(0, 400) };
  }
}

function textResult(obj, maxChars = 12000) {
  let s = typeof obj === "string" ? obj : JSON.stringify(obj, null, 2);
  if (s.length > maxChars) s = s.slice(0, maxChars) + `\n...[truncated, total ${s.length} chars]`;
  return { content: [{ type: "text", text: s }], details: typeof obj === "object" ? obj : undefined };
}

async function waitJob(jid, maxSeconds, signal) {
  for (let i = 0; i < maxSeconds; i++) {
    await sleepAbortable(1000, signal);
    const jr = await infraFetch(`/api/infra/jobs/${encodeURIComponent(jid)}`, {}, signal, 10000, "admin");
    if (jr.ok && jr.data && jr.data.state !== "running") {
      return {
        job_id: jid,
        state: jr.data.state,
        duration_ms: jr.data.duration_ms,
        result: jr.data.result,
        logs: (jr.data.logs || []).slice(-30),
      };
    }
  }
  return { job_id: jid, state: "running", note: "任务仍在后台运行，可在右下角任务中心查看" };
}

/** Tools that mutate cluster state and require explicit human approval in UI. */
export const MUTATING_TOOLS = new Set(["manage_service", "manage_gpu", "cleanup_storage"]);

export function requiresConfirmation(toolName, args) {
  if (toolName === "manage_gpu" && args?.dry_run === true) return false;
  return MUTATING_TOOLS.has(toolName);
}

const CLEANUP_LABELS = {
  vision_tmp: "视觉临时图片缓存 (/tmp/strata-vision*)",
  empty_tmp_dirs: "陈旧空临时目录 (/tmp/tmp*)",
  infer_cache: "已归档的本地推理分段缓存",
};

export function describeConfirmation(toolName, args) {
  if (toolName === "manage_service") {
    return `对服务 ${args.name} 执行 ${args.action} 操作`;
  }
  if (toolName === "manage_gpu") {
    if (args.operation === "llm") return `切换 LLM 引擎显卡为 GPU [${(args.gpus || []).join(", ")}]（将重启 strata-a）`;
    if (args.operation === "face") return `切换人脸服务设备至 ${String(args.target || "").toUpperCase()}`;
    if (args.operation === "release") return `释放 GPU ${args.gpu}（迁走本 Pod 上该卡的所有服务）`;
  }
  if (toolName === "cleanup_storage") {
    return `清理存储目标: ${CLEANUP_LABELS[args.target] || args.target}`;
  }
  return `执行变更工具 ${toolName}`;
}

export function createOpsTools(role = "admin", uiBridge = null) {
  const isAdmin = role === "admin";
  const fetchRole = isAdmin ? "admin" : "guest";

  const publicReadOnlyTools = [
    {
      name: "get_cluster_overview",
      label: "集群总览",
      description: isAdmin
        ? "获取 SysuMirror 集群实时总览：3 张本地 RTX 4090D + 远端 Spark GB10 显存/温度/算力、LLM 解码速度/MTP/并发槽/KV 占用、主机 CPU/内存/FD、网关连接、Supervisord 进程状态与当前告警。"
        : "获取 SysuMirror 集群公开实时总览（已脱敏）：本地 3×RTX 4090D + 远端 Spark GB10 显存/温度/利用率、LLM 解码速度/MTP/并发槽/KV 占用、主机负载、服务在线状态与公开告警。",
      parameters: Type.Object({}),
      async execute(_id, _params, signal) {
        const r = await infraFetch("/api/infra/overview", {}, signal, 20000, fetchRole);
        if (!r.ok) throw new Error(r.error || `HTTP ${r.status}`);
        const d = r.data || {};
        const supSummary = isAdmin
          ? d.supervisor
          : Array.isArray(d.supervisor)
            ? d.supervisor.map((s) => ({ name: s?.name, state: s?.state, uptime: s?.uptime }))
            : d.supervisor && typeof d.supervisor === "object"
              ? Object.fromEntries(
                  Object.entries(d.supervisor).map(([k, v]) => [
                    k,
                    v && typeof v === "object" ? { state: v.state, uptime: v.uptime } : v,
                  ])
                )
              : [];
        return textResult({
          ts: d.ts,
          alerts: d.alert_summary?.alerts || [],
          host: d.host,
          gateway: { connections: d.gateway?.connections, counters: d.gateway?.counters, governance: d.governance },
          llm_live: {
            reachable: d.llm_live?.reachable,
            loaded: d.llm_live?.loaded,
            model: d.llm_live?.model,
            engine_version: d.llm_live?.engine_version,
            last_timings: d.llm_live?.last_timings,
            concurrency: {
              serving: d.llm_live?.concurrency?.serving,
              busy_slots: (d.llm_live?.concurrency?.slots || []).filter((s) => s?.busy).length,
              kv_inflight_tokens: d.llm_live?.concurrency?.kv_inflight_tokens,
              kv_budget_tokens: d.llm_live?.concurrency?.kv_budget_tokens,
              kv_queued: d.llm_live?.concurrency?.kv_queued,
            },
          },
          gpus: (d.gpus || []).map((g) => ({
            index: g.index,
            name: g.name,
            owners: g.pod_owners,
            mem_used_mib: g.mem_used_mib,
            mem_total_mib: g.mem_total_mib,
            mem_pct: g.mem_pct,
            util_pct: g.util_pct,
            temp_c: g.temp_c,
            power_w: g.power_w,
            pstate: g.pstate,
            pcie: g.pcie_gen ? `Gen${g.pcie_gen}x${g.pcie_width}` : null,
            process_count: (g.processes || []).length,
          })),
          spark: d.cluster?.spark?.cards || [],
          supervisor: supSummary,
          services: d.services,
        });
      },
    },

    {
      name: "get_gpu_detail",
      label: "显卡与进程详情",
      description: isAdmin
        ? "获取每张本地 GPU 的显存分段构成（权重/KV/Prefill）、时钟频率、风扇、PCIe 带宽以及精确的计算进程列表（区分本 Pod 与邻 Pod/宿主机进程）。"
        : "获取每张本地 GPU 与 Spark 节点的显存分段构成（权重/KV/Prefill）、温度、功耗、时钟频率、PCIe 带宽与脱敏后的任务归属概览。",
      parameters: Type.Object({}),
      async execute(_id, _params, signal) {
        const r = await infraFetch("/api/infra/overview", {}, signal, 20000, fetchRole);
        if (!r.ok) throw new Error(r.error || `HTTP ${r.status}`);
        const gpus = (r.data?.gpus || []).map((g) => ({
          index: g.index,
          name: g.name,
          pod_owners: g.pod_owners,
          mem_used_mib: g.mem_used_mib,
          mem_total_mib: g.mem_total_mib,
          mem_pct: g.mem_pct,
          util_pct: g.util_pct,
          temp_c: g.temp_c,
          power_w: g.power_w,
          clock_sm_mhz: g.clock_sm_mhz,
          clock_mem_mhz: g.clock_mem_mhz,
          fan_pct: g.fan_pct,
          pstate: g.pstate,
          pcie_gen: g.pcie_gen,
          pcie_width: g.pcie_width,
          vram_segments: g.vram_segments || [],
          processes: isAdmin
            ? g.processes || []
            : (g.processes || []).map((p) => ({
                name: p.scope === "local" ? p.name : "neighbor-workload",
                scope: p.scope || "local",
                mem_mib: p.mem_mib || 0,
              })),
        }));
        return textResult({
          gpus,
          spark: r.data?.cluster?.spark || {},
          llm_gpus: r.data?.services?.llm?.gpus,
          face_target: r.data?.services?.face?.target,
        });
      },
    },

    {
      name: "get_infer_analytics",
      label: "推理统计分析",
      description: "查询平台历史推理性能统计：总请求数、成功率、TTFT P50/P90/P95/P99、解码速度 P50/P95、KV 缓存命中率、按模型/状态码/结束原因拆分。",
      parameters: Type.Object({
        range: Type.Optional(Type.Union([Type.Literal("1h"), Type.Literal("6h"), Type.Literal("24h"), Type.Literal("7d")], { description: "统计时间窗口，默认 24h" })),
      }),
      async execute(_id, params, signal) {
        const rng = params.range || "24h";
        const r = await infraFetch(`/api/infra/infer/analytics?range=${encodeURIComponent(rng)}`, {}, signal, 20000, fetchRole);
        if (!r.ok) throw new Error(r.error || `HTTP ${r.status}`);
        const d = r.data || {};
        return textResult({
          range: d.range,
          summary: d.summary,
          ttft_hist: d.ttft_hist,
          decode_hist: d.decode_hist,
          by_model: d.by_model,
          by_finish: d.by_finish,
          by_status: d.by_status,
        });
      },
    },

    {
      name: "search_infer_requests",
      label: "检索推理记录",
      description: isAdmin
        ? "在 infer.db 历史推理记录中检索特定请求、错误请求或查看单个请求 ID 的全部字段详情。"
        : "查看近期已脱敏的推理性能流水（仅含时间、模型、状态码、TTFT、解码速度与 Token 数，不含用户身份或请求正文）。",
      parameters: isAdmin
        ? Type.Object({
            request_id: Type.Optional(Type.String({ description: "若提供，直接查该请求 ID 的完整字段明细" })),
            q: Type.Optional(Type.String({ description: "关键词（匹配 ID/会话/模型/错误/UA）" })),
            model: Type.Optional(Type.String({ description: "按模型过滤" })),
            errors_only: Type.Optional(Type.Boolean({ description: "是否仅返回异常/错误请求" })),
            limit: Type.Optional(Type.Number({ description: "返回条数，默认 15，最大 40" })),
          })
        : Type.Object({
            model: Type.Optional(Type.String({ description: "按模型过滤" })),
            errors_only: Type.Optional(Type.Boolean({ description: "是否仅返回异常状态统计" })),
            limit: Type.Optional(Type.Number({ description: "返回条数，默认 15，最大 30" })),
          }),
      async execute(_id, params, signal) {
        if (isAdmin && params.request_id) {
          const r = await infraFetch(`/api/infra/infer/requests/${encodeURIComponent(params.request_id)}`, {}, signal, 20000, "admin");
          if (!r.ok) throw new Error(r.error || `HTTP ${r.status}`);
          return textResult(r.data);
        }
        if (!isAdmin && params.request_id) {
          throw new Error("访客只读模式不支持查看单个请求的明细详情");
        }
        const qs = new URLSearchParams({
          q: isAdmin ? params.q || "" : "",
          model: params.model || "",
          errors_only: params.errors_only ? "1" : "0",
          limit: String(Math.min(isAdmin ? 40 : 30, Math.max(1, params.limit || 15))),
          offset: "0",
        });
        const r = await infraFetch(`/api/infra/infer/requests?${qs.toString()}`, {}, signal, 20000, fetchRole);
        if (!r.ok) throw new Error(r.error || `HTTP ${r.status}`);
        return textResult(r.data);
      },
    },

    {
      name: "get_routing_health",
      label: "路由与节点探测",
      description: "实时探测网关模型路由表与下游推理节点的在线状态与延迟（访客模式下已自动隐藏内部地址）。",
      parameters: Type.Object({}),
      async execute(_id, _params, signal) {
        const r = await infraFetch("/api/infra/routing", {}, signal, 20000, fetchRole);
        if (!r.ok) throw new Error(r.error || `HTTP ${r.status}`);
        return textResult(r.data);
      },
    },

    {
      name: "get_storage_status",
      label: "磁盘存储状态",
      description: isAdmin
        ? "查询主机磁盘、/tmp、视觉临时目录及各核心目录（archive/data/logs/workspaces）占用情况。"
        : "查询平台整体磁盘与缓存空间占用汇总（已隐藏服务器内部路径）。",
      parameters: Type.Object({}),
      async execute(_id, _params, signal) {
        const r = await infraFetch("/api/infra/storage?force=0", {}, signal, 20000, fetchRole);
        if (!r.ok) throw new Error(r.error || `HTTP ${r.status}`);
        return textResult(r.data);
      },
    },

    {
      name: "web_search",
      label: "联网搜索",
      description: "通过自建混合搜索中台（本地 SQLite FTS5 知识库 + 多引擎并发意图路由 Bing/360/GitHub/arXiv/OpenAlex + RRF 融合 + 限频熔断）检索技术资料、论文与报错排查线索（纯文本、零外部 JS）。支持单条 query 或并发 queries（最多 5 组），mode 可选 hybrid（默认先查本地再联网融合）/ local_only（仅查本地库）/ live（强制刷新外网）。",
      parameters: Type.Object({
        query: Type.Optional(Type.String({ description: "单条搜索关键词（中英文均可）" })),
        queries: Type.Optional(Type.Array(Type.String(), { description: "并发多组搜索关键词（最多 5 个，同时并行检索）" })),
        count: Type.Optional(Type.Number({ description: "每组返回条数，默认 5（并发时默认 4，最大 8）" })),
        mode: Type.Optional(Type.Union([Type.Literal("hybrid"), Type.Literal("local_only"), Type.Literal("live")], { description: "检索模式：hybrid（默认混合）/ local_only（仅本地索引）/ live（强制实时外网）" })),
      }),
      async execute(_id, params, signal) {
        const mode = params.mode || "hybrid";
        if (Array.isArray(params.queries) && params.queries.length > 0) {
          const data = await webSearchBatch(params.queries, params.count ?? 4, signal, mode);
          return textResult(data, 12000);
        }
        const data = await webSearch(params.query, params.count ?? 5, signal, mode);
        return textResult(data, 10000);
      },
    },

    {
      name: "web_fetch",
      label: "读取网页正文",
      description: "并发安全抓取指定公网 http/https 网页的纯文本正文（强制 SSRF 防护禁内网/回环，彻底剥离 script/style/iframe/svg 与 HTML 标签，不执行远程 JS）。支持单条 url 或并发传入 urls（最多 4 个网址同时抓取）。",
      parameters: Type.Object({
        url: Type.Optional(Type.String({ description: "单个公网 http:// 或 https:// 网页地址" })),
        urls: Type.Optional(Type.Array(Type.String(), { description: "并发抓取多个公网 http/https 网页地址（最多 4 个）" })),
        max_chars: Type.Optional(Type.Number({ description: "单页最大返回字符数，默认 6000（批量默认 3500）" })),
      }),
      async execute(_id, params, signal) {
        if (Array.isArray(params.urls) && params.urls.length > 0) {
          const data = await webFetchBatch(params.urls, params.max_chars ?? 3500, signal);
          return textResult(data, 14000);
        }
        const data = await webFetch(params.url, params.max_chars ?? 6000, signal);
        return textResult(data, 12000);
      },
    },
  ];

  const uiTools = createBrowserUiTools(role, uiBridge);
  if (!isAdmin) {
    return [...publicReadOnlyTools, ...uiTools];
  }

  const adminOnlyTools = [
    {
      name: "read_log",
      label: "读取实时日志",
      description: "读取并筛选线上 13 路真实日志源中的尾部内容。source 可选: strata-llm, strata-server-out, strata-server-err, rag-proxy-out, rag-proxy-err, face-service, face-service-err, health-watchdog, tts-tunnel-err, infra-agent-out, infra-agent-err, supervisord, audit。",
      parameters: Type.Object({
        source: Type.String({ description: "日志源名称" }),
        lines: Type.Optional(Type.Number({ description: "读取行数，默认 80，最大 300" })),
        q: Type.Optional(Type.String({ description: "关键词过滤" })),
      }),
      async execute(_id, params, signal) {
        const qs = new URLSearchParams({
          source: params.source || "strata-llm",
          lines: String(Math.min(300, Math.max(10, params.lines || 80))),
          q: params.q || "",
        });
        const r = await infraFetch(`/api/infra/logs?${qs.toString()}`, {}, signal, 20000, "admin");
        if (!r.ok) throw new Error(r.error || `HTTP ${r.status}`);
        const d = r.data || {};
        return textResult({
          source: params.source,
          path: d.path,
          returned: (d.lines || []).length,
          lines: (d.lines || []).join("\n"),
        });
      },
    },

    {
      name: "read_project_file",
      label: "读取项目文件",
      description: "只读查看 /home/cloud 下允许目录（platform/maas/apps/tools/deploy/docs）的代码或文档片段（自动禁止读取密钥与真实 config.json）。",
      parameters: Type.Object({
        rel_path: Type.String({ description: "相对 /home/cloud 的路径，如 platform/AGENTS.md 或 tools/gpu-ctl.py" }),
        start_line: Type.Optional(Type.Number({ description: "起始行（1-based），默认 1" })),
        end_line: Type.Optional(Type.Number({ description: "结束行，默认 160" })),
      }),
      async execute(_id, params) {
        const rel = String(params.rel_path || "").replace(/^\/+/, "");
        const allowedRoots = ["platform/", "maas/", "apps/", "tools/", "deploy/", "docs/", "PROJECT-AGENTS.md", "README.md"];
        if (!allowedRoots.some((p) => rel === p || rel.startsWith(p))) {
          throw new Error("仅允许读取 platform/maas/apps/tools/deploy/docs 或根规范文档");
        }
        const forbidden = [".session-secret", "token", "secret", ".key", ".env", "config.json", "admins.json", "qwen4-iq3-2gpu.json", "qwen4-uncensored", "maas/llm/profiles/", "hy4-deploy-brief"];
        if (forbidden.some((f) => rel.toLowerCase().includes(f))) {
          throw new Error("禁止读取含敏感凭据的文件");
        }
        const full = path.resolve(HOME, rel);
        if (!full.startsWith(HOME + "/")) throw new Error("非法路径");
        if (!fs.existsSync(full) || !fs.statSync(full).isFile()) throw new Error(`文件不存在: ${rel}`);
        const lines = fs.readFileSync(full, "utf-8").split("\n");
        const s = Math.max(1, Number(params.start_line || 1));
        const e = Math.min(lines.length, Number(params.end_line || s + 159));
        const numbered = lines.slice(s - 1, e).map((l, i) => `${s + i}: ${l}`).join("\n");
        return textResult({ path: rel, total_lines: lines.length, range: [s, e], content: numbered });
      },
    },

    {
      name: "run_readonly_cmd",
      label: "只读系统诊断",
      description: "运行白名单只读诊断命令：nvidia_smi, supervisor_status, df, free, uptime, ss_ports, ps_gpu, git_status, git_log。",
      parameters: Type.Object({
        preset: Type.Union([
          Type.Literal("nvidia_smi"),
          Type.Literal("supervisor_status"),
          Type.Literal("df"),
          Type.Literal("free"),
          Type.Literal("uptime"),
          Type.Literal("ss_ports"),
          Type.Literal("ps_gpu"),
          Type.Literal("git_status"),
          Type.Literal("git_log"),
        ]),
      }),
      async execute(_id, params, signal) {
        const cmds = {
          nvidia_smi: ["nvidia-smi"],
          supervisor_status: ["/home/cloud/.local/bin/supervisorctl", "-c", "/home/cloud/deploy/supervisord.conf", "status"],
          df: ["df", "-h", "/home/cloud", "/tmp"],
          free: ["free", "-h"],
          uptime: ["uptime"],
          ss_ports: ["ss", "-tlnp"],
          ps_gpu: ["ps", "-eo", "pid,ppid,%cpu,%mem,etime,comm,args", "--sort=-%mem"],
          git_status: ["git", "-C", "/home/cloud", "status", "--short"],
          git_log: ["git", "-C", "/home/cloud", "log", "--oneline", "-n", "12"],
        };
        const spec = cmds[params.preset];
        if (!spec) throw new Error(`未知诊断预设: ${params.preset}`);
        try {
          const { stdout, stderr } = await execFileAsync(spec[0], spec.slice(1), {
            timeout: 10000,
            maxBuffer: 512 * 1024,
            signal,
          });
          const out = (stdout || "") + (stderr ? `\n[stderr]\n${stderr}` : "");
          return textResult(out.split("\n").slice(0, 80).join("\n"));
        } catch (err) {
          if (signal?.aborted) throw new Error("已中止");
          const out = (err.stdout || "") + (err.stderr || "");
          if (out.trim()) return textResult(out.split("\n").slice(0, 80).join("\n"));
          throw err;
        }
      },
    },

    {
      name: "run_diagnostic_probe",
      label: "在线巡检",
      description: "触发只读在线巡检任务并等待完成返回结果：text_probe（文本3题探活）、vision_probe（512²视觉探活）、ecosystem_probe（7节点全生态探活）、contract（20/20接口契约门禁）。",
      parameters: Type.Object({
        kind: Type.Union([
          Type.Literal("text_probe"),
          Type.Literal("vision_probe"),
          Type.Literal("ecosystem_probe"),
          Type.Literal("contract"),
        ]),
      }),
      async execute(_id, params, signal) {
        const r = await infraFetch("/api/infra/diag", {
          method: "POST",
          body: JSON.stringify({ kind: params.kind }),
        }, signal, 20000, "admin");
        if (!r.ok || !r.data?.id) throw new Error(r.error || "启动巡检失败");
        return textResult(await waitJob(r.data.id, 60, signal));
      },
    },

    {
      name: "manage_service",
      label: "服务启停控制",
      description: "对 Supervisord 托管的服务执行 start / stop / restart（高危变更，调用时会自动弹窗请求管理员批准）。禁止停止 rag-proxy 或 infra-agent 本身以免控制台断连。",
      parameters: Type.Object({
        name: Type.String({ description: "服务名，如 strata-a, face-service, health-watchdog, tts-tunnel" }),
        action: Type.Union([Type.Literal("start"), Type.Literal("stop"), Type.Literal("restart")]),
      }),
      async execute(_id, params, signal) {
        if ((params.name === "rag-proxy" || params.name === "infra-agent") && params.action === "stop") {
          throw new Error(`禁止通过运维 Agent 停止 ${params.name}（会导致控制台或 Agent 自身断连）`);
        }
        const r = await infraFetch("/api/infra/service", {
          method: "POST",
          body: JSON.stringify({ name: params.name, action: params.action }),
        }, signal, 20000, "admin");
        if (!r.ok || !r.data?.id) throw new Error(r.error || "操作提交失败");
        return textResult(await waitJob(r.data.id, 25, signal));
      },
    },

    {
      name: "manage_gpu",
      label: "GPU 切卡与释放",
      description: "通过 tools/gpu-ctl.py 预检或执行显卡调度：operation='llm'（传 gpus 如 [0,1] 或 [0]）、operation='face'（传 target='cpu'|'0'|'1'|'2'）、operation='release'（传 gpu=0|1|2）。dry_run=true 可免确认预检，dry_run=false 会请求管理员批准。",
      parameters: Type.Object({
        operation: Type.Union([Type.Literal("llm"), Type.Literal("face"), Type.Literal("release")]),
        gpus: Type.Optional(Type.Array(Type.Number(), { description: "operation=llm 时的目标 GPU 索引列表" })),
        target: Type.Optional(Type.String({ description: "operation=face 时的目标设备: cpu|0|1|2" })),
        gpu: Type.Optional(Type.Number({ description: "operation=release 时要释放的 GPU 索引" })),
        dry_run: Type.Optional(Type.Boolean({ description: "是否仅预检不执行，默认 true" })),
      }),
      async execute(_id, params, signal) {
        const dry = params.dry_run !== false;
        let apiPath = "/api/infra/gpu/llm";
        let body = { dry_run: dry };
        if (params.operation === "llm") {
          apiPath = "/api/infra/gpu/llm";
          body = { gpus: params.gpus || [0, 1], dry_run: dry };
        } else if (params.operation === "face") {
          apiPath = "/api/infra/gpu/face";
          body = { gpu: params.target || "cpu", dry_run: dry };
        } else {
          apiPath = "/api/infra/gpu/release";
          body = { gpu: Number(params.gpu ?? 2), face_fallback: "cpu", dry_run: dry };
        }
        const r = await infraFetch(apiPath, { method: "POST", body: JSON.stringify(body) }, signal, 20000, "admin");
        if (!r.ok) throw new Error(r.error || "GPU 调度失败");
        if (dry || !r.data?.id) return textResult(r.data);
        return textResult(await waitJob(r.data.id, 35, signal));
      },
    },

    {
      name: "cleanup_storage",
      label: "清理临时存储",
      description: "清理线上临时存储释放磁盘空间（变更操作，调用时会自动弹窗请求管理员批准）。target 可选: vision_tmp（视觉临时图）、empty_tmp_dirs（空临时目录）、infer_cache（已归档推理分段缓存）。",
      parameters: Type.Object({
        target: Type.Union([
          Type.Literal("vision_tmp"),
          Type.Literal("empty_tmp_dirs"),
          Type.Literal("infer_cache"),
        ]),
      }),
      async execute(_id, params, signal) {
        const r = await infraFetch("/api/infra/governance/cleanup", {
          method: "POST",
          body: JSON.stringify({ target: params.target }),
        }, signal, 20000, "admin");
        if (!r.ok) throw new Error(r.error || "存储清理失败");
        return textResult(r.data);
      },
    },
  ];

  return [...publicReadOnlyTools, ...adminOnlyTools, ...uiTools];
}
