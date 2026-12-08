#!/usr/bin/env python3
"""扫描推理留档，找“只有 thinking、没有正文/工具调用”的早停，并判断是否由特殊 token 触发。

背景：2026-10-17 的 Claude 早停已定位为 prompt/工具结果里的
`<|endoftext|>` / `<|im_end|>` 字面量被模型复述，引擎当 EOS 停止。
详见 docs/reports/CLAUDE-EARLY-STOP-2026-10-18.md。

用法：
    python3 -I tools/scan_claude_early_stop.py                 # 全部
    python3 -I tools/scan_claude_early_stop.py --date 2026-10-17
    python3 -I tools/scan_claude_early_stop.py --model strata-a
    python3 -I tools/scan_claude_early_stop.py --json

只读：不修改 infer.db / infer-segs / 任何服务。
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

DB = Path('/home/cloud/logs/infer.db')
SEGS = Path('/home/cloud/logs/infer-segs')
SPECIAL = ('<|endoftext|>', '<|im_end|>')


def read_record(seg_cache: dict, seg: str, iso: str, line: int) -> dict | None:
    """按 infer 表的 seg/line 取完整记录；分段可能正在写，EOF 时返回 None。"""
    path = SEGS / iso[:10] / seg
    if path not in seg_cache:
        try:
            with gzip.open(path, 'rt', encoding='utf-8') as f:
                seg_cache[path] = f.read().splitlines()
        except (OSError, EOFError):
            seg_cache[path] = None
    lines = seg_cache[path]
    if not lines or line >= len(lines):
        return None
    try:
        return json.loads(lines[line])
    except json.JSONDecodeError:
        return None


def tool_json_ok(tools: list[dict]) -> bool:
    for t in tools:
        args = t.get('arguments')
        if isinstance(args, str):
            try:
                json.loads(args)
            except ValueError:
                return False
    return True


def classify(rec: dict, special: int) -> str:
    resp = rec.get('response') or {}
    content = (resp.get('content') or '').strip()
    reasoning = (resp.get('reasoning') or '').strip()
    tools = resp.get('tool_calls') or []
    finish = resp.get('finish_reason')
    if finish == 'length':
        return 'C_max_tokens'
    if special and not tools and not content and reasoning and finish == 'stop':
        return 'A_think_only_special'
    if special and tools and not tool_json_ok(tools):
        return 'A_tool_json_truncated'
    if not special and not tools and not content and reasoning and finish == 'stop':
        return 'B_think_only_no_special'
    return 'other'


def main() -> int:
    global SEGS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--db', default=str(DB))
    ap.add_argument('--segs', default=str(SEGS))
    ap.add_argument('--date', help='按 iso 的日期前缀过滤，例如 2026-10-17')
    ap.add_argument('--model', help='按 model 精确过滤，例如 strata-a / strata-b')
    ap.add_argument('--json', action='store_true', help='输出 JSON')
    ap.add_argument('--all', action='store_true', help='连正常的工具调用行也打印')
    args = ap.parse_args()

    SEGS = Path(args.segs)
    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    base = []
    params: list[str] = []
    if args.date:
        base.append('substr(iso, 1, 10) = ?')
        params.append(args.date)
    if args.model:
        base.append('model = ?')
        params.append(args.model)
    filters = f" and {' and '.join(base)}" if base else ''

    # 1) thinking-only 候选；2) 所有工具调用（用于发现 JSON 被截断的样本）
    q1 = ("select * from infer where finish_reason = 'stop' and content_chars = 0 "
          f"and reasoning_chars > 0{filters} order by ts")
    q2 = f"select * from infer where tool_calls > 0{filters} order by ts"
    rows = list(con.execute(q1, params).fetchall())
    seen = {r['id'] for r in rows}
    rows += [r for r in con.execute(q2, params).fetchall() if r['id'] not in seen]

    seg_cache: dict = {}
    out = []
    for r in rows:
        rec = read_record(seg_cache, r['seg'], r['iso'], r['line'])
        if rec is None:
            continue
        blob = json.dumps(rec.get('request') or {}, ensure_ascii=False)
        special = sum(blob.count(tok) for tok in SPECIAL)
        cls = classify(rec, special)
        resp = rec.get('response') or {}
        tools = resp.get('tool_calls') or []
        tail = (resp.get('reasoning') or '')[-120:].replace('\n', ' ')
        if tools:
            tail = 'TOOLS ' + ','.join(t.get('name', '?') for t in tools)
        out.append({
            'id': r['id'], 'iso': r['iso'], 'model': r['model'],
            'lane': r['lane_label'], 'prompt_tokens': r['prompt_tokens'],
            'completion_tokens': r['completion_tokens'], 'finish': r['finish_reason'],
            'special_tokens': special, 'class': cls,
            'tool_calls': len(tools), 'reasoning_tail': tail,
        })

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0

    print(f'候选 {len(rows)} 条；可读 {len(out)} 条；分类：')
    counts = Counter((x['model'], x['class']) for x in out)
    for (model, cls), n in sorted(counts.items()):
        print(f'  {model:32} {cls:24} {n}')
    print()
    shown = out if args.all else [x for x in out if x['class'] != 'other']
    print(f'异常/截断样本 {len(shown)} 条' + ('' if args.all else '（--all 可看全部）'))
    for x in shown:
        print(f"{x['id']} {x['iso']} {x['model']:10} {x['class']:24} "
              f"sp={x['special_tokens']:<3} p={x['prompt_tokens']:<6} "
              f"c={x['completion_tokens']:<6} finish={x['finish']}")
        print(f"    {x['reasoning_tail']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
