// 空态的建议问题。不再是写死的三条。
//
//  · 池子存在本地：每次进页面 / 新建对话，从池子里随机抽三条展示（「换一批」按钮也能手动换）；
//  · 机器**空闲**时（引擎不在生成、页面在前台、距上次够久），让本机这个模型自己再出几条补进池子；
//  · 接口不通、没设 key、池子还没攒够 —— 一律退回内置的那几条。页面任何时候都得有东西可点。
//
// 生成用的是本机模型，请求很小（一问一答、200 token 出头），但仍然只在**真的闲下来**时才发：
// 这台机器的 GPU 是跟推理服务共用的（见容器规范 §8 负载感知），不该为了几条提示语去插队。
import { reactive } from "vue";
import { headers } from "./api.js";
import { app } from "./store.js";
import { clean, dedupe, parseSuggestions } from "./text.js";

const KEY = "suggest";
const POOL_MAX = 40;
const SHOW = 3;
const FIRST_DELAY = 75e3;      // 进页面后先等一会儿，别和首屏那几个请求抢
const RETRY = 8 * 60e3;        // 条件不满足就过一阵再看
const MIN_GAP = 25 * 60e3;     // 两次生成至少隔这么久

/** 内置兜底：池子空的时候至少还有得点。也当作初始种子。 */
const BUILTIN = [
  "解释一下 KV cache 是干什么的",
  "写一个脚本：统计目录下每个文件的行数",
  "把这段话改得更简洁一点",
  "为什么推理速度会随上下文变长而下降？",
  "用三句话讲清楚什么是 MoE",
  "帮我读懂这段报错日志",
  "写一个正则：匹配所有 ISO 日期",
  "把这段中文翻译成地道的英文",
  "给一个 SQL 查询：找出重复的记录",
  "解释一下 GQA 和 MHA 的区别",
];

const PROMPT = [
  "生成 6 个中文问题示例，用来放在一个 AI 对话页的空状态里当快捷提问。",
  "规则：",
  "1. 每行一个问题，一共 6 行；",
  "2. 每条 8 到 20 个字；",
  "3. 主题要分散（代码、写作、翻译、推理、日常知识、效率各来一点）；",
  "4. 只输出问题本身：不要编号、不要引号、不要解释、不要任何其它文字。",
].join("\n");

export const suggest = reactive({ pool: [], shown: [], busy: false, lastAt: 0 });

// 解析器在 src/text.js（纯函数、零依赖），这里转出去方便调用方与测试统一入口
export { parseSuggestions };

// ------------------------------------------------------------------ 本地存取

function read() {
  try {
    const raw = JSON.parse(localStorage.getItem("strata." + KEY) || "null");
    if (raw && Array.isArray(raw.pool)) return raw;
  } catch (e) { /* 忽略 */ }
  return null;
}

function write() {
  try {
    localStorage.setItem("strata." + KEY, JSON.stringify({ pool: suggest.pool, at: suggest.lastAt }));
  } catch (e) { /* 配额满就只留内存 */ }
}

// ------------------------------------------------------------------ 展示

/** 抽 n 条展示。池子不够就拿内置的补，绝不留空。 */
export function rotate(n = SHOW) {
  const pool = suggest.pool.length ? suggest.pool : BUILTIN;
  const bag = [...pool];
  const out = [];
  while (out.length < n && bag.length) out.push(...bag.splice(Math.floor(Math.random() * bag.length), 1));
  for (const b of BUILTIN) {
    if (out.length >= n) break;
    if (!out.includes(b)) out.push(b);
  }
  suggest.shown = out.slice(0, n);
  return suggest.shown;
}

export function loadSuggestions() {
  const saved = read();
  suggest.pool = saved && saved.pool.length ? dedupe(saved.pool) : [...BUILTIN];
  suggest.lastAt = (saved && saved.at) || 0;
  if (!saved) write();
  rotate();
}

// ------------------------------------------------------------------ 空闲时生成

async function generate() {
  if (suggest.busy) return 0;
  suggest.busy = true;
  try {
    const body = {
      model: app.health.model,
      messages: [
        { role: "system", content: "你只输出问题本身，一行一个，不要编号、不要解释、不要任何多余文字。" },
        { role: "user", content: PROMPT },
      ],
      stream: false,
      max_tokens: 220,
      temperature: 1.1,
    };
    const r = await fetch("v1/chat/completions", { method: "POST", headers: headers(true), body: JSON.stringify(body) });
    if (!r.ok) return 0;
    const j = await r.json();
    const msg = (j.choices && j.choices[0] && j.choices[0].message) || {};
    const got = parseSuggestions(msg.content || "");
    if (!got.length) return 0;
    suggest.pool = dedupe([...suggest.pool, ...got]).slice(-POOL_MAX);
    suggest.lastAt = Date.now();
    write();
    if (!suggest.shown.length) rotate();
    return got.length;
  } catch (e) {
    return 0;                          // 生成建议是锦上添花，失败就静默，别打扰用户
  } finally {
    suggest.busy = false;
  }
}

// ------------------------------------------------------------------ 调度

let timer = null;

function schedule(delay) {
  clearTimeout(timer);
  timer = setTimeout(tick, delay);
}

/** 现在到底该不该发这个请求？四条都要满足。 */
export function idleEnough() {
  if (document.hidden) return false;
  if (suggest.busy) return false;
  if (!app.metrics) return false;                       // 连不上 / 没 key：连闲不闲都不知道，别发
  const live = app.metrics.live || {};
  if (live.state && live.state !== "idle") return false; // 引擎正在读提示词或生成中，让开
  if (Date.now() - suggest.lastAt < MIN_GAP) return false;
  return suggest.pool.length < POOL_MAX;
}

async function tick() {
  if (!idleEnough()) return schedule(RETRY);
  await generate();
  schedule(RETRY);
}

export function startSuggestionLoop() {
  if (timer) return;                    // 只跑一份
  schedule(FIRST_DELAY);
}

export function stopSuggestionLoop() {
  clearTimeout(timer);
  timer = null;
}
