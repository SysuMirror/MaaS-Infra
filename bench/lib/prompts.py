"""提示构造：可控长度的填充文本（按实测 chars/token 校准），保证各长度前缀不共享。"""
import json
import os
import random
import time

CORPUS = [
    "分布式系统的一致性模型包括线性一致性、顺序一致性和因果一致性，它们对读写顺序的约束依次减弱。",
    "在机械硬盘上进行随机读取时，寻道时间通常占据总延迟的主要部分，这也是页表驻留策略的关键动机。",
    "量化技术通过降低权重表示的位宽来减少模型体积，IQ 系列量化还结合了重要性矩阵来补偿精度损失。",
    "注意力机制的计算复杂度随序列长度平方增长，而滑动窗口与稀疏注意力可以把复杂度降到线性级别。",
    "批处理解码允许在同一窗口内并行推进多个会话，但每个会话的采样参数与草稿状态必须相互隔离。",
    "页缓存是操作系统利用空闲内存缓存磁盘块的一种机制，命中时文件读取的延迟接近内存访问速度。",
    "在容器环境中，cgroup 的 CPU 配额会限制进程可用的核心数，超配的线程池会引发严重的调度节流。",
    "推测解码使用一个小的草稿模型提出候选 token，再由主模型并行验证，从而在不损失精度的前提下加速。",
    "混合专家模型在每一层只激活部分专家，使得总参数量可以远大于单次前向计算实际使用的参数量。",
    "键值缓存以 int8 量化存储可以把长上下文的显存占用压缩到原来的四分之一左右。",
    "结构化输出有两种实现路径：一是约束解码，逐 token 屏蔽非法分支；二是先生成再校验与重试。",
    "当请求队列深度超过批槽数量时，新到达的请求会在入口排队，客户端必须把超时设置得足够宽松。",
    "基准测试的可复现性依赖于固定随机种子、清空缓存以及记录每一次运行时的系统负载状况。",
    "在多租户 GPU 环境中，显存与算力通过时间片或 MPS 方式共享，邻居的负载会显著影响观测数据。",
    "视觉编码器把图像切成固定大小的补丁，经过投影层映射成与文本同维度的嵌入向量序列。",
    "工具调用让模型可以请求外部函数执行，服务端把工具清单渲染进提示，模型以结构化参数发起调用。",
    "The calibration of token boundaries matters because every measurement is only as precise as its unit.",
    "A deterministic harness should isolate one variable at a time while holding everything else constant.",
    "Prefill throughput is dominated by matrix multiplications, while decoding is bound by memory bandwidth.",
    "Caching intermediate results across requests trades memory for latency, which is often a favorable trade.",
    "Every long-context benchmark must report how much of the prompt was actually read from storage versus reused.",
    "当观测到吞吐拐点时，需要区分是计算资源饱和、存储带宽饱和，还是调度排队造成的假象。",
    "监控指标应当同时包含客户端视角的首字延迟与服务端视角的预处理耗时，两者不可互相替代。",
    "内存压力高时，操作系统会回收文件页缓存，导致原本驻留的权重分片重新落回磁盘，延迟骤增。",
]


def _rng(seed):
    return random.Random(seed)


def make_filler(target_tokens, seed, chars_per_token):
    """生成约 target_tokens 的填充文本（每句从语料随机抽，不同 seed 前缀不同）。"""
    rng = _rng(seed)
    head = f"[会话编号 {seed:x}-{int(time.time()) % 100000}]\n"  # 唯一前缀，防前缀复用
    target_chars = max(0, int(target_tokens * chars_per_token) - len(head))
    parts, size = [head], 0
    while size < target_chars:
        s = rng.choice(CORPUS)
        parts.append(s)
        size += len(s)
        if rng.random() < 0.15:
            parts.append("\n")
    return "".join(parts)


def calibrate(base_url, api_key, cache_path=None):
    """用一次真实请求测 chars/token（含消息模板开销修正）。"""
    if cache_path and os.path.exists(cache_path):
        try:
            return json.load(open(cache_path))
        except Exception:
            pass
    import httpx
    text = "".join(CORPUS) * 3  # ~1.1 万字
    r = httpx.post(f"{base_url}/v1/chat/completions",
                   headers={"Authorization": f"Bearer {api_key}"},
                   json={"model": "strata", "max_tokens": 1,
                         "reasoning_effort": "none",
                         "messages": [{"role": "user", "content": text}]},
                   timeout=600).json()
    n_tok = r["usage"]["prompt_tokens"]
    cpt = len(text) / max(1, n_tok - 40)  # 40 ≈ 模板/角色开销
    calib = {"chars_per_token": cpt, "probe_chars": len(text), "probe_tokens": n_tok,
             "at": time.time()}
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        json.dump(calib, open(cache_path, "w"), indent=1)
    return calib
