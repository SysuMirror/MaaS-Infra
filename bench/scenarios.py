"""实验场景定义：每个场景 = 若干 case，case = 一组同配置请求。"""
import images as img
import prompts
import toolsets

BASE_MSG = "你是一个严谨的助手。"
ARTICLE = "请写一段约 300 字的说明文，主题：{topic}。直接输出正文。"

TOPICS = [
    "城市地铁的调度原理", "咖啡豆的烘焙曲线", "候鸟迁徙的导航机制", "桥梁的抗震设计",
    "茶叶的发酵工艺", "射电望远镜的干涉测量", "疫苗的冷链运输", "珊瑚礁的生态修复",
    "锂电池的热管理", "古建筑的榫卯结构", "天气预报的数值模式", "深海探测器的耐压壳体",
    "高速公路的排水设计", "蜂群的分工机制", "电影的调色流程", "风力发电机的变桨控制",
    "水稻的杂交育种", "区块链的共识算法", "航天器的再入隔热", "香水的前中后调",
]


def _topic(i):
    return TOPICS[i % len(TOPICS)]


def case(cid, desc, specs, concurrency=None, cooldown=6, warmup=0):
    return {"id": cid, "desc": desc, "specs": specs,
            "concurrency": concurrency or len(specs),
            "cooldown": cooldown, "warmup": warmup}


# ---------- 场景 ----------

def sc_pilot(cpt):
    """冒烟：每维度各一个最小 case，验证测试台与口径。"""
    cs = []
    cs.append(case("conc-1", "单路 192 tok", [
        {"tag": "c1", "body": _chat(ARTICLE.format(topic=_topic(0)), 192, seed=1)}]))
    cs.append(case("conc-4", "4 路并发 192 tok", [
        {"tag": f"c{i}", "body": _chat(ARTICLE.format(topic=_topic(i)), 192, seed=100 + i)}
        for i in range(4)]))
    cs.append(case("ctx-8k", "8k 上下文单问", [
        {"tag": "8k", "body": _chat(_ctx_ask(8000, 11), 32, seed=11)}], cooldown=8))
    cs.append(case("img-1", "1 张真实截图", [
        {"tag": "i1", "body": _img_chat([img.real_images()[0]], "这张截图里是什么界面？一句话。", 64)}]))
    cs.append(case("tools-5", "5 个工具强制调用", [
        {"tag": "t5", "body": _chat(toolsets.TOOL_ASK, 192, seed=5,
                                    tools=toolsets.make_tools(5))}]))
    cs.append(case("reason-high", "high 思考档", [
        {"tag": "rh", "body": _chat("简述快速排序的平均复杂度推导。", 512, seed=6,
                                    effort="high")}], cooldown=8))
    cs.append(case("ignore-eos", "试探 ignore_eos 是否被支持", [
        {"tag": "ie", "body": _chat("从 1 开始连续报数，每行一个。", 128, seed=7,
                                    extra={"ignore_eos": True})}]))
    return cs


def sc_conc(cpt, rounds=3):
    cs = []
    for n in (1, 2, 4, 6, 8, 12):
        specs = []
        for r in range(rounds):
            for i in range(n):
                topic = _topic(n * 10 + r * 7 + i)
                specs.append({"tag": f"n{n}r{r}i{i}",
                              "body": _chat(ARTICLE.format(topic=topic), 256,
                                            seed=1000 + n * 100 + r * 10 + i),
                              "meta": {"n": n, "round": r, "idx": i}})
        cs.append(case(f"conc-{n}", f"{n} 路并发 × {rounds} 轮", specs,
                       concurrency=n, cooldown=8, warmup=1))
    return cs


def sc_ctx(cpt, levels=(2000, 8000, 32000, 64000, 128000, 200000, 250000)):
    cs = []
    for L in levels:
        cs.append(case(f"ctx-{L // 1000}k", f"上下文 {L} tok，单问",
                       [{"tag": f"ctx{L}",
                         "body": _chat(_ctx_ask(L, L, cpt), 32, seed=L)}],
                       cooldown=10))
    # 同提示词连发两次：看复用/缓存收益
    ask = _ctx_ask(64000, 77)
    cs.append(case("ctx-64k-reuse", "64k 同一提示词连发 2 次（看复用）",
                   [{"tag": "reuse-a", "body": _chat(ask, 32, seed=77, extra={"seed": 7})},
                    {"tag": "reuse-b", "body": _chat(ask, 32, seed=77, extra={"seed": 7})}],
                   concurrency=1, cooldown=10))
    return cs


def sc_decode(cpt, levels=(40, 1024, 4096, 16384, 65536, 131072, 200000, 250000)):
    """解码速度 vs 上下文长度：固定生成长文（512 tok），单路，无缓存前缀。"""
    ASK = ("任务：请详细介绍中国茶文化的历史、分类与冲泡方法，内容要充实，"
           "尽量写长，不要提前结束。")
    cs = []
    for L in levels:
        prompt = ASK if L <= 100 else prompts.make_filler(L, 7000 + L, cpt) + "\n\n" + ASK
        tag = f"dec-{L // 1000}k" if L >= 1000 else f"dec-{L}"
        cs.append(case(tag, f"上下文≈{L} tok 时解码 512 tok",
                       [{"tag": f"d{L}", "body": _chat(prompt, 512, seed=7000 + L),
                         "meta": {"target_ctx": L}}],
                       concurrency=1, cooldown=10))
    return cs


def sc_best(cpt):
    """短上下文 + 长生成：复现外部 130 tok/s 的最优口径（连发 3 次看稳定性）。"""
    ASK = ("任务：请详细介绍中国茶文化的历史、分类与冲泡方法，内容要充实，"
           "尽量写长，不要提前结束。")
    specs = [{"tag": f"b{i}", "body": _chat(ASK, 2048, seed=8100 + i)} for i in range(3)]
    return [case("best-2k", "短上下文连续生成 2048 tok ×3", specs,
                 concurrency=1, cooldown=8)]


def sc_ctxconc(cpt):
    """并发 × 长上下文：批槽同时吃大 KV，观察内存与吞吐。"""
    cs = []
    for n, L in ((2, 32000), (4, 32000), (4, 64000), (6, 64000)):
        specs = [{"tag": f"c{n}x{L // 1000}k-{i}",
                  "body": _chat(_ctx_ask(L, L * 10 + i, cpt), 32, seed=L + i),
                  "meta": {"n": n, "L": L, "idx": i}} for i in range(n)]
        cs.append(case(f"ctxconc-{n}x{L // 1000}k", f"{n} 路 × {L // 1000}k 并发",
                       specs, concurrency=n, cooldown=12))
    return cs


def sc_img_count(cpt, counts=(0, 1, 2, 4, 8)):
    real = img.real_images()
    cs = []
    for n in counts:
        files = [real[i % len(real)] for i in range(n)]
        q = "这些截图分别是什么内容？每张一句话概括。" if n > 1 else "这张截图里是什么？一句话。"
        cs.append(case(f"img-{n}", f"{n} 张图", [
            {"tag": f"img{n}", "body": _img_chat(files, q, 128)}], cooldown=8))
    return cs


def sc_img_res(cpt):
    cases = []
    for wh in ((256, 256), (512, 512), (1024, 1024), (2048, 2048), (4096, 4096)):
        p = img.synth(*wh, fmt="png", seed=wh[0])
        cases.append(case(f"res-{wh[0]}", f"合成图 {wh[0]}² PNG",
                          [{"tag": f"s{wh[0]}",
                            "body": _img_chat([p], "这张图里画了什么？一句话。", 48)}],
                          cooldown=8))
    p = img.synth(2048, 1152, fmt="jpg", seed=99)
    cases.append(case("res-2048-jpg", "合成图 2048×1152 JPEG",
                      [{"tag": "jpg",
                        "body": _img_chat([p], "这张图里画了什么？一句话。", 48)}],
                      cooldown=8))
    return cases


def sc_tools(cpt):
    cs = []
    for n in (0, 1, 5, 25):
        tools = toolsets.make_tools(n) if n else None
        cs.append(case(f"tools-{n}", f"{n} 个工具",
                       [{"tag": f"tb{n}",
                         "body": _chat(toolsets.TOOL_ASK, 192, seed=200 + n,
                                       tools=tools)}], cooldown=6))
    tools = toolsets.make_tools(10, verbose=True)
    cs.append(case("tools-10-verbose", "10 个工具（长描述）",
                   [{"tag": "tbv", "body": _chat(toolsets.TOOL_ASK, 192, seed=230,
                                                 tools=tools)}]))
    return cs


def sc_tool_loop(cpt, rounds=4):
    """模拟 agent：多轮工具调用，历史累积。"""
    tools = toolsets.make_tools(8)
    msgs = [{"role": "system", "content": BASE_MSG},
            {"role": "user", "content": "帮我读取 /etc/hosts，然后查杭州天气，最后查一下日志。"}]
    specs = []
    for r in range(rounds):
        specs.append({"tag": f"loop{r}",
                      "body": _sse({"model": "strata", "max_tokens": 192,
                                    "reasoning_effort": "none", "tools": tools,
                                    "messages": json_copy(msgs)}),
                      "meta": {"turn": r}})
        # 用上一轮真实返回拼下一轮（在 runner 里做不了，这里用固定桩）
        msgs = msgs + [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": f"call_{r}", "type": "function",
                             "function": {"name": "read_file",
                                          "arguments": '{"path": "/etc/hosts"}'}}]},
            {"role": "tool", "tool_call_id": f"call_{r}",
             "content": "127.0.0.1 localhost\n::1 localhost ip6-localhost\n"
                        "10.42.0.1 kubernetes.default.svc.cluster.local\n" * (r + 1)},
        ]
    return [case("tool-loop", f"{rounds} 轮工具调用历史累积", specs,
                 concurrency=1, cooldown=8)]


def sc_reason(cpt):
    cs = []
    for eff in ("none", "low", "medium", "high"):
        cs.append(case(f"reason-{eff}", f"思考档 {eff}",
                       [{"tag": f"r-{eff}",
                         "body": _chat("鸡兔同笼：35 个头，94 只脚，各几只？给出推理。",
                                       1024, seed=300, effort=eff)}], cooldown=6))
    return cs


def sc_lenrun(cpt):
    """不同生成长度：看 TPOT 随长度的漂移与 MTP 接受率。"""
    cs = []
    for n in (64, 256, 1024, 4096):
        cs.append(case(f"len-{n}", f"上限 {n} tok 的长文",
                       [{"tag": f"l{n}",
                         "body": _chat("请详细介绍中国茶文化的历史、分类与冲泡方法，"
                                       "内容要充实，尽量写长，不要提前结束。",
                                       n, seed=400 + n)}],
                       cooldown=8))
    return cs


def sc_agentic(cpt):
    """综合：图 + 工具 + 增长上下文的多轮会话。"""
    real = img.real_images()
    tools = toolsets.make_tools(6)
    msgs = [{"role": "system", "content": BASE_MSG}]
    specs = []
    for t in range(6):
        if t % 3 == 0:
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": f"第{t}轮：看看这张截图，用一句话记录它是什么。"},
                {"type": "image_url",
                 "image_url": {"url": img.data_url(real[t % len(real)])}}]})
        else:
            msgs.append({"role": "user",
                         "content": f"第{t}轮：基于前面的观察，补充一句分析。"})
        specs.append({"tag": f"ag{t}",
                      "body": _sse({"model": "strata", "max_tokens": 128,
                                    "reasoning_effort": "none", "tools": tools,
                                    "messages": json_copy(msgs)}),
                      "meta": {"turn": t}})
        msgs = msgs + [{"role": "assistant",
                        "content": f"（第{t}轮的记录与分析。）" * (t + 1)}]
    return [case("agentic-6", "6 轮图文+工具会话（上下文增长）", specs,
                 concurrency=1, cooldown=8)]


# ---------- 工具函数 ----------

def _sse(body):
    """补流式参数（手工构造 body 时容易漏）。"""
    body.setdefault("stream", True)
    body.setdefault("stream_options", {"include_usage": True})
    return body


def json_copy(x):
    import json
    return json.loads(json.dumps(x))


def _chat(prompt, max_tokens, seed=0, effort="none", tools=None, extra=None):
    body = {"model": "strata", "max_tokens": max_tokens,
            "reasoning_effort": effort, "seed": seed,
            "messages": [{"role": "system", "content": BASE_MSG},
                         {"role": "user", "content": prompt}],
            "stream": True, "stream_options": {"include_usage": True}}
    if tools:
        body["tools"] = tools
    if extra:
        body.update(extra)
    return body


def _ctx_ask(target_tokens, seed, cpt=1.6):
    filler = prompts.make_filler(target_tokens, seed, cpt)
    return filler + "\n\n请用一句话概括上面材料涉及的主题。"


def _img_chat(paths, question, max_tokens):
    content = [{"type": "text", "text": question}]
    for p in paths:
        content.append({"type": "image_url", "image_url": {"url": img.data_url(p)}})
    return {"model": "strata", "max_tokens": max_tokens, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": BASE_MSG},
                         {"role": "user", "content": content}],
            "stream": True, "stream_options": {"include_usage": True}}


REGISTRY = {
    "pilot": sc_pilot,
    "conc": sc_conc,
    "ctx": sc_ctx,
    "decode": sc_decode,
    "best": sc_best,
    "ctxconc": sc_ctxconc,
    "img": sc_img_count,
    "imgres": sc_img_res,
    "tools": sc_tools,
    "toolloop": sc_tool_loop,
    "reason": sc_reason,
    "lenrun": sc_lenrun,
    "agentic": sc_agentic,
}
