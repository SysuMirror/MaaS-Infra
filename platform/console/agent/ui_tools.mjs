/**
 * In-page Browser-Use (Semantic DOM Bridge) tools for SysuMirror Pi Ops Agent.
 * Declarative whitelist ONLY (zero eval_js, zero external URLs, strict same-origin /infra sandbox).
 * Supports Admin (full read/write + two-phase HITL on high-risk controls) and Guest (strict read-only guided tour).
 */
import { Type } from "@mariozechner/pi-ai";

export const UI_TOOL_NAMES = [
  "ui_inspect_page",
  "ui_navigate",
  "ui_click",
  "ui_type",
  "ui_select",
  "ui_highlight",
  "ui_scroll",
];

const PUBLIC_UI_ROUTES = new Set(["overview", "gpu", "infer", "tokens", "services"]);
const ALL_UI_ROUTES = new Set(["overview", "gpu", "infer", "tokens", "test", "services", "governance", "logs"]);

function textResult(obj) {
  const txt = typeof obj === "string" ? obj : JSON.stringify(obj, null, 2);
  return { content: [{ type: "text", text: txt }], details: typeof obj === "object" ? obj : {} };
}

export function createBrowserUiTools(role = "admin", uiBridge = null) {
  if (!uiBridge) return [];
  const isAdmin = role === "admin";

  const dispatch = async (op, args, signal) => {
    const res = await uiBridge.dispatchUi(op, args, signal);
    if (!res) throw new Error("前端页面未返回执行结果");
    if (res.abortedByUser) {
      throw new Error("用户已手动接管页面控制权，请立即停止后续页面操作并简短回应用户。");
    }
    return res;
  };

  return [
    {
      name: "ui_inspect_page",
      label: "感知当前页面",
      description:
        "获取用户当前打开的 /infra 控制台页面的精简语义快照（当前路由、关键 KPI 文本、可见可交互控件 [e1]..[eN] 及其标签/状态/风险等级）。在需要操作或讲解页面元素前先调用。",
      parameters: Type.Object({
        include_summary: Type.Optional(Type.Boolean({ description: "是否包含当前页面关键 KPI 摘要，默认 true" })),
      }),
      async execute(_id, params, signal) {
        const res = await dispatch("inspect", { include_summary: params.include_summary !== false }, signal);
        if (!res.ok) throw new Error(res.error || "无法读取当前页面快照");
        return textResult(res.snapshot || res);
      },
    },

    {
      name: "ui_navigate",
      label: "切换控制台页面",
      description: isAdmin
        ? "控制模拟光标飞向导航栏/磁贴并切换到 /infra 指定子页面（overview=总览、gpu=显卡、infer=推理、tokens=Token账本、test=测试、services=服务、governance=治理、logs=日志），切换完成后返回新页面语义快照。"
        : "控制模拟光标飞向导航栏/磁贴并切换到公开只读子页面（overview=总览、gpu=显卡、infer=推理、tokens=Token账本、services=服务），切换完成后返回新页面语义快照。",
      parameters: Type.Object({
        route: Type.Union(
          isAdmin
            ? [
                Type.Literal("overview"),
                Type.Literal("gpu"),
                Type.Literal("infer"),
                Type.Literal("tokens"),
                Type.Literal("test"),
                Type.Literal("services"),
                Type.Literal("governance"),
                Type.Literal("logs"),
              ]
            : [
                Type.Literal("overview"),
                Type.Literal("gpu"),
                Type.Literal("infer"),
                Type.Literal("tokens"),
                Type.Literal("services"),
              ],
          { description: "目标页面路由 ID" }
        ),
        reason: Type.Optional(Type.String({ description: "向用户展示的简短播报说明，如「查看近24h推理趋势」" })),
      }),
      async execute(_id, params, signal) {
        const target = String(params.route || "overview");
        if (!ALL_UI_ROUTES.has(target)) throw new Error(`未知页面路由: ${target}`);
        if (!isAdmin && !PUBLIC_UI_ROUTES.has(target)) {
          throw new Error("访客模式仅可浏览总览(overview)、显卡(gpu)、推理(infer)、Token账本(tokens)、服务(services)页面。");
        }
        const res = await dispatch("navigate", { route: target, reason: params.reason || "" }, signal);
        if (!res.ok) throw new Error(res.error || `切换到 ${target} 失败`);
        return textResult({
          ok: true,
          route: res.route || target,
          snapshot: res.snapshot || "",
        });
      },
    },

    {
      name: "ui_click",
      label: "点击页面控件",
      description: isAdmin
        ? "控制模拟光标沿平滑曲线移动到指定按钮/标签/开关并真实点击（优先传 ui_inspect_page 返回的 ref_id 如 e5，也可传可见文案 label）。点击高危操作按钮（如重启、停止、释放、清理）时会自动暂停并弹出管理员确认卡。"
        : "控制模拟光标移动到公开只读浏览控件（如时间窗口 6h/24h、刷新按钮、展开卡片、Tab 等）并点击。严禁点击任何写入或变更类按钮。",
      parameters: Type.Object({
        ref_id: Type.Optional(Type.String({ description: "ui_inspect_page 返回的元素编号，如 e5" })),
        label: Type.Optional(Type.String({ description: "备选：元素可见文案或 aria-label，如「24h」「刷新」" })),
        reason: Type.Optional(Type.String({ description: "简短播报给用户的动作说明" })),
      }),
      async execute(toolCallId, params, signal) {
        if (!params.ref_id && !params.label) {
          throw new Error("ui_click 必须提供 ref_id 或 label");
        }
        const res = await dispatch(
          "click",
          {
            ref_id: params.ref_id || "",
            label: params.label || "",
            reason: params.reason || "",
            confirmed: false,
            role,
          },
          signal
        );

        // Two-phase HITL gate for high-risk UI controls (Admin only)
        if (res.needs_confirm) {
          if (!isAdmin) {
            throw new Error("当前为访客只读模式，禁止点击变更类或高危控件。");
          }
          const targetLabel = res.target_label || params.label || params.ref_id || "未知按钮";
          const summary = `在页面上点击高危操作控件「${targetLabel}」${params.reason ? `（${params.reason}）` : ""}`;
          const approved = await uiBridge.requestConfirm(
            toolCallId,
            "ui_click",
            { target: targetLabel, ref_id: params.ref_id || "", risk: res.risk || "high", reason: params.reason || "" },
            summary,
            signal
          );
          if (!approved) {
            // Clear amber hover halo on frontend
            try {
              await uiBridge.dispatchUi("clear_highlight", {}, null);
            } catch {}
            return textResult({ ok: false, blocked: true, message: "管理员拒绝了该高危页面点击操作，已取消。" });
          }
          const res2 = await dispatch(
            "click",
            {
              ref_id: res.ref_id || params.ref_id || "",
              label: targetLabel,
              reason: params.reason || "",
              confirmed: true,
              role,
            },
            signal
          );
          if (!res2.ok) throw new Error(res2.error || "点击执行失败");
          return textResult({ ok: true, clicked: res2.target_label || targetLabel, snapshot: res2.snapshot || "" });
        }

        if (!res.ok) throw new Error(res.error || "点击控件失败");
        return textResult({ ok: true, clicked: res.target_label || params.label || params.ref_id, snapshot: res.snapshot || "" });
      },
    },

    {
      name: "ui_type",
      label: "在页面输入内容",
      description: isAdmin
        ? "控制模拟光标聚焦到页面输入框并模拟逐字输入（完整兼容 Vue v-model），可选按回车提交。"
        : "控制模拟光标聚焦到只读搜索/筛选输入框并输入筛选词（禁止修改配置项）。",
      parameters: Type.Object({
        ref_id: Type.Optional(Type.String({ description: "输入框编号，如 e4" })),
        label: Type.Optional(Type.String({ description: "备选：输入框占位符或标签" })),
        text: Type.String({ description: "要输入的纯文本内容" }),
        clear: Type.Optional(Type.Boolean({ description: "输入前是否先清空，默认 true" })),
        submit: Type.Optional(Type.Boolean({ description: "输入后是否按 Enter 提交，默认 false" })),
        reason: Type.Optional(Type.String({ description: "简短动作播报" })),
      }),
      async execute(_id, params, signal) {
        if (!params.ref_id && !params.label) {
          throw new Error("ui_type 必须提供 ref_id 或 label");
        }
        const res = await dispatch(
          "type",
          {
            ref_id: params.ref_id || "",
            label: params.label || "",
            text: String(params.text ?? "").slice(0, 400),
            clear: params.clear !== false,
            submit: !!params.submit,
            reason: params.reason || "",
            role,
          },
          signal
        );
        if (!res.ok) throw new Error(res.error || "输入内容失败");
        return textResult({ ok: true, target: res.target_label || params.label || params.ref_id, value: res.value, snapshot: res.snapshot || "" });
      },
    },

    {
      name: "ui_select",
      label: "选择下拉选项",
      description: "控制模拟光标点击下拉框（支持 GlassSelect 与原生 select）并选择指定选项文本。",
      parameters: Type.Object({
        ref_id: Type.Optional(Type.String({ description: "下拉框编号，如 e3" })),
        label: Type.Optional(Type.String({ description: "备选：下拉框当前展示文案或标签" })),
        option: Type.String({ description: "要选择的选项可见文案，如「5s 刷新」「strata-llm」" }),
        reason: Type.Optional(Type.String({ description: "简短动作播报" })),
      }),
      async execute(_id, params, signal) {
        if (!params.ref_id && !params.label) {
          throw new Error("ui_select 必须提供 ref_id 或 label");
        }
        const res = await dispatch(
          "select",
          {
            ref_id: params.ref_id || "",
            label: params.label || "",
            option: String(params.option || ""),
            reason: params.reason || "",
            role,
          },
          signal
        );
        if (!res.ok) throw new Error(res.error || "选择下拉选项失败");
        return textResult({ ok: true, selected: res.selected || params.option, snapshot: res.snapshot || "" });
      },
    },

    {
      name: "ui_highlight",
      label: "高亮讲解页面元素",
      description:
        "将页面平滑滚动到指定指标卡片、图表或控件，移动光标至旁边并绘制柔和聚焦框与讲解气泡，非常适合“带看巡检”和“把异常指标指给用户看”。",
      parameters: Type.Object({
        ref_id: Type.Optional(Type.String({ description: "目标元素编号，如 e8" })),
        label: Type.Optional(Type.String({ description: "备选：目标标题、卡片名或按钮文案" })),
        note: Type.String({ description: "显示在元素高亮框上的简短讲解气泡（建议 8~36 字）" }),
      }),
      async execute(_id, params, signal) {
        if (!params.ref_id && !params.label) {
          throw new Error("ui_highlight 必须提供 ref_id 或 label");
        }
        const res = await dispatch(
          "highlight",
          {
            ref_id: params.ref_id || "",
            label: params.label || "",
            note: String(params.note || "").slice(0, 80),
          },
          signal
        );
        if (!res.ok) throw new Error(res.error || "高亮元素失败");
        return textResult({ ok: true, highlighted: res.target_label || params.label || params.ref_id, note: params.note });
      },
    },

    {
      name: "ui_scroll",
      label: "滚动页面视图",
      description: "平滑滚动当前 /infra 页面（up/down/top/bottom 或滚动到指定 ref_id），并返回滚动后视口内的新页面快照。",
      parameters: Type.Object({
        direction: Type.Optional(
          Type.Union([Type.Literal("down"), Type.Literal("up"), Type.Literal("top"), Type.Literal("bottom")], {
            description: "滚动方向，默认 down",
          })
        ),
        ref_id: Type.Optional(Type.String({ description: "可选：直接平滑滚动到该元素居中" })),
      }),
      async execute(_id, params, signal) {
        const res = await dispatch(
          "scroll",
          {
            direction: params.direction || "down",
            ref_id: params.ref_id || "",
          },
          signal
        );
        if (!res.ok) throw new Error(res.error || "滚动页面失败");
        return textResult({ ok: true, snapshot: res.snapshot || "" });
      },
    },
  ];
}
