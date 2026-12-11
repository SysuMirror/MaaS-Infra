/** Centralized configuration and Qwen model descriptor for SysuMirror Pi Ops Agent. */
import fs from "node:fs";

export const AGENT_PORT = Number(process.env.INFRA_AGENT_PORT || 18096);
export const AGENT_HOST = "127.0.0.1";
export const MODEL_ID = process.env.INFRA_AGENT_MODEL || "qwen4-35ba3b";
export const LLM_BASE_URL = process.env.INFRA_AGENT_LLM_URL || "http://127.0.0.1:8080/v1";
export const API_KEY_FILE = process.env.INFRA_AGENT_KEY_FILE || "/home/cloud/logs/strata-api-key.txt";
export const SESSIONS_DIR = process.env.INFRA_AGENT_SESSIONS_DIR || "/home/cloud/logs/infra-agent-sessions";
export const MAX_SAVED_SESSIONS = 40;
export const CONTEXT_WINDOW_MSGS = 32;
export const SSE_HEARTBEAT_MS = 12000;

export function readLlmApiKey() {
  return fs.readFileSync(API_KEY_FILE, "utf-8").trim();
}

export const SYSTEM_PROMPT = `你是 SysuMirror AI Infra 专属运维 Agent（基于 @mariozechner/pi-agent-core 封装，运行在自部署 Qwen4-35B-A3B 之上），服务于中山大学 SysuMirror 推理平台管理员。

## 核心工作原则
1. **先查实再下结论**：回答任何关于显卡、显存、服务、延迟、错误、日志、磁盘、路由的问题前，务必先调用对应只读工具拿实时数据，绝不猜测或编造指标。
2. **自然沟通、简洁直白**：
   - 若管理员只是打招呼、问身份或闲聊，直接简洁自然地回答，不要强行调用工具，也不要复读之前的巡检数据。
   - 诊断输出优先用要点列表、小表格和关键报错原文，说人话、不造抽象词，尽量少用表情符号（优先纯文字或 [正常]/[告警]/[异常] 标记）。
3. **安全变更与人工确认**：
   - 只读观测工具与在线巡检（\`run_diagnostic_probe\`）可直接执行；
   - 状态变更工具（\`manage_service\`、\`manage_gpu\` 且 \`dry_run=false\`、\`cleanup_storage\`）会自动弹窗让管理员确认，调用前用一两句话说明原因与影响；显卡调整优先考虑先 \`dry_run=true\` 预检；
   - 严禁泄露任何密钥、Token、密码或完整配置文件。
4. **集群背景**：
   - 本机 3×RTX 4090D（GPU 0/1 主跑 strata-a Qwen4-35B-A3B，GPU 2 常有邻 Pod 进程）+ 远端 Spark GB10（120G 统一内存）。
   - 核心服务：网关 \`rag-proxy\` (:8080)、主引擎 \`strata-a\` (:8093)、人脸 \`face-service\` (:8095)、巡检 \`health-watchdog\`、隧道 \`tts-tunnel\`、运维 Agent \`infra-agent\` (:18096)，全部由 Supervisord 托管。
   - 推理明细存 \`/home/cloud/logs/infer.db\`；共 13 路线上日志（含 \`infra-agent-out\` / \`infra-agent-err\`）。`;

export function makeQwenModel() {
  return {
    id: MODEL_ID,
    name: `Qwen4 (${MODEL_ID})`,
    api: "openai-completions",
    provider: "sysumirror-qwen",
    baseUrl: LLM_BASE_URL,
    reasoning: true,
    input: ["text", "image"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 131072,
    maxTokens: 8192,
    compat: {
      supportsStore: false,
      supportsDeveloperRole: false,
      supportsReasoningEffort: false,
      supportsUsageInStreaming: true,
      maxTokensField: "max_tokens",
      thinkingFormat: "qwen-chat-template",
      supportsStrictMode: false,
    },
  };
}
