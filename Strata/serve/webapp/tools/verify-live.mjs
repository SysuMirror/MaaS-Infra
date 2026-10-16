// 对**真实生产入口**的端到端验证：真浏览器打开 8080 的页面，带真 key 拉真实数据。
// 用法：STRATA_KEY=$(cat ~/logs/strata-api-key.txt) node tools/verify-live.mjs [地址]
import fs from "node:fs";
import puppeteer from "puppeteer";

const BASE = process.argv[2] || "http://127.0.0.1:8080";
const KEY = process.env.STRATA_KEY || fs.readFileSync("/home/cloud/logs/strata-api-key.txt", "utf8").trim();
const FAILS = [];
const ck = (n, ok, d = "") => { console.log((ok ? "  PASS  " : "  FAIL  ") + n + (d ? `  ${d}` : "")); if (!ok) FAILS.push(n); };

const browser = await puppeteer.launch({ headless: true, args: ["--no-sandbox", "--disable-dev-shm-usage"] });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 1100 });
const errs = [];
// 这些是**设计内的**，不算错：
//  · favicon.ico：浏览器都会去要一次，原版页面同样没有；
//  · /chats、/auth/me 的 401：这次跑没有登录会话（只带了 API key），
//    「没登录 → 401 → 界面标「只在本机」」正是要的行为，不是故障。
const EXPECTED_401 = /\/chats|\/auth\/me/;
page.on("console", (m) => {
  const u = (m.location() && m.location().url) || "";
  const t = m.text() + " " + u;
  if (m.type() === "error" && !/favicon\.ico/.test(t)
      && !(/401/.test(t) && EXPECTED_401.test(t))) errs.push(`${m.text()} @ ${u}`);
});
page.on("pageerror", (e) => errs.push(`pageerror: ${e.message}`));
// 预置 key（等价于用户在「关于」里填过）
await page.evaluateOnNewDocument((k) => {
  try { localStorage.setItem("strata.apikey", JSON.stringify(k)); localStorage.setItem("strata.lang", JSON.stringify("zh")); } catch (e) {}
}, KEY);

await page.goto(BASE + "/", { waitUntil: "networkidle2", timeout: 30000 });
console.log("== 对真实服务 " + BASE + " 的验证 ==");
const tabs = await page.$$eval(".st-tab", (e) => e.map((x) => x.textContent.trim()));
ck("中文标签页", JSON.stringify(tabs) === JSON.stringify(["对话", "监控", "记录", "推理可视化", "关于"]), JSON.stringify(tabs));
const logo = await page.$eval(".st-logo", (e) => ({ src: e.getAttribute("src"), w: e.naturalWidth }));
ck("页头 logo 真实加载", logo.w > 0, JSON.stringify(logo));

await page.click('.st-tab[aria-controls="view-monitor"]');
// 通道现在是图例行（.lane-key__row）+ 两张趋势图，不再是「每通道一张卡」——
// 这段原来还在找 .conc-lane / .conc-seg，早就对不上了，会一直等到超时。
await page.waitForFunction(() => document.querySelectorAll(".lane-key__row").length >= 1, { timeout: 15000 });
const lanes = await page.$$eval(".lane-key__row", (els) => els.map((e) => ({
  name: (e.querySelector(".lane-key__name") || {}).textContent?.trim(),
  state: (e.querySelector(".st-badge") || {}).textContent?.trim(),
  meta: (e.querySelector(".lane-key__meta") || {}).textContent?.replace(/\s+/g, " ").trim(),
})));
ck("并发区块渲染（真实通道）", lanes.length >= 1, JSON.stringify(lanes.map((l) => l.name)));
ck("通道名来自 lane_labels", lanes.map((l) => l.name).join(",") === "快道,普道",
   JSON.stringify(lanes.map((l) => l.name)));
ck("通道行有真实槽位 / GPU / 显存",
   lanes.every((l) => /GPU/.test(l.meta || "")) && lanes.some((l) => /GB/.test(l.meta || "")),
   JSON.stringify(lanes.map((l) => l.meta)));
ck("聚合数字卡在位", await page.$(".conc-sum .conc-nums") !== null, "");
ck("趋势图在位", (await page.$$(".chart-card")).length >= 1, "");
const metrics = await page.$$eval(".metric-card .st-metric__value", (els) => els.map((e) => e.textContent.trim()));
ck("八张指标卡有真实数值", metrics.filter((v) => v && v !== "–").length >= 5, JSON.stringify(metrics));
const card = await page.$eval(".state-card .card-title", (e) => e.textContent.replace(/\s+/g, " ").trim());
ck("引擎状态卡标注所属通道", /普道|快道/.test(card), card);
const proxy = await page.$eval(".conc-proxy", (e) => e.textContent.replace(/\s+/g, " ").trim());
ck("网关计数器可见", /透传|组装/.test(proxy), proxy.slice(0, 80));

await page.screenshot({ path: "/tmp/live-monitor.png", fullPage: true });

// 记录页：拿真实元信息（线上可能还没有记录 —— 那就该是空态而不是报错）
await page.click('.st-tab[aria-controls="view-records"]');
await page.waitForSelector(".rec-table .st-table, .rec-empty", { timeout: 15000 });
const recState = await page.evaluate(() => {
  const rows = document.querySelectorAll(".rec-row").length;
  const stats = document.querySelector(".rec-stats");
  const empty = document.querySelector(".rec-empty");
  const head = document.querySelector(".rec-row") ? document.querySelector(".rec-row").textContent.replace(/\s+/g, " ").trim() : "";
  return { rows, hasStats: !!stats, needLogin: !!empty, head,
           statsText: stats ? stats.textContent.replace(/\s+/g, " ").trim().slice(0, 90) : "" };
});
ck("记录页拿得到元信息（不是登录提示）", !recState.needLogin, JSON.stringify(recState).slice(0, 120));
ck("记录页有概览卡（真实统计）", recState.hasStats, recState.statsText);
ck("记录页有内容或明确空态", recState.rows > 0 || /还没有记录/.test(await page.$eval(".rec-table", (e) => e.textContent)),
   `${recState.rows} 行`);
await page.screenshot({ path: "/tmp/live-records.png", fullPage: true });
await page.click('.st-tab[aria-controls="view-chat"]');
ck("页面无 JS 报错", errs.length === 0, errs.slice(0, 3).join(" | "));
await browser.close();

console.log("=".repeat(56));
if (FAILS.length) { console.log(`FAIL: ${JSON.stringify(FAILS)}`); process.exit(1); }
console.log("ALL PASS（真实服务）");
