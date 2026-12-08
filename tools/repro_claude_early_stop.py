#!/usr/bin/env python3
"""可复现 Claude 本地模型“只 thinking / 早停”的实验。

两种模式：

  minimal  发那条最小提示（含 <|endoftext|> / <|im_end|>），可选 raw 或 escaped。
           在快道 A（已修复）上应返回正文；在普道 B（旧代码）上 raw 会复现 content=None。
  replay   从 ~/logs/infer.db + infer-segs 取当时保存的原始请求，原样重发。
           这是最忠实的复现：prompt / tools / messages 都不改，只可收紧输出上限。

示例：

  # 1) 先看原始 incident 请求长什么样，不发请求
  python3 -I ~/tools/repro_claude_early_stop.py replay --id 20261017-235221-665100 --dry-run

  # 2) 在已修复的快道 A 上重放（约 40 s）
  python3 -I ~/tools/repro_claude_early_stop.py replay --id 20261017-235221-665100 \
      --max-tokens 4000 --reasoning-budget 2000

  # 3) 最小 A/B：A 上 raw 应正常；B 上 raw 应 content=None（旧代码）
  python3 -I ~/tools/repro_claude_early_stop.py minimal --url http://127.0.0.1:8091/v1/chat/completions
  python3 -I ~/tools/repro_claude_early_stop.py minimal --url http://127.0.0.1:8092/v1/chat/completions

只读本地文件；唯一的副作用是向目标模型发一次真实请求。不打印 API key。
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DB = Path('/home/cloud/logs/infer.db')
SEGS = Path('/home/cloud/logs/infer-segs')
KEY_FILE = Path('/home/cloud/logs/strata-api-key.txt')
MARKER = '⁣'
LINE = ('/// Stop when the model emits an end-of-turn token '
        '(<|endoftext|> 248044, <|im_end|> 248046, or --eos-ids).')
SPECIALS = ('<|endoftext|>', '<|im_end|>')


def key_text(path: Path) -> str:
    return path.read_text(encoding='utf-8').strip()


def post(url: str, body: dict, key: str, timeout: float) -> tuple[int, dict, float]:
    data = json.dumps(body, ensure_ascii=False).encode()
    req = urllib.request.Request(url, data=data, headers={
        'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.time() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode('utf-8', 'replace')
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = {'raw': raw}
        return e.code, payload, time.time() - t0


def summarize(data: dict, status: int, dt: float, content_chars: int) -> None:
    print(f'HTTP {status} in {dt:.1f}s')
    if status != 200 or 'choices' not in data:
        print(json.dumps(data, ensure_ascii=False)[:2000])
        return
    choice = data['choices'][0]
    msg = choice.get('message') or {}
    content = msg.get('content') or ''
    reasoning = msg.get('reasoning_content') or msg.get('reasoning') or ''
    tools = msg.get('tool_calls') or []
    print('finish_reason:', choice.get('finish_reason'))
    print('usage:', json.dumps(data.get('usage') or {}, ensure_ascii=False))
    print(f'content: {len(content)} chars; reasoning: {len(reasoning)} chars; tool_calls: {len(tools)}')
    if content:
        print('--- content ---')
        print(content[:content_chars])
        if len(content) > content_chars:
            print('... [truncated]')
    if reasoning:
        print('--- reasoning tail ---')
        print(reasoning[-300:])
    for i, t in enumerate(tools):
        fn = t.get('function') or {}
        args = fn.get('arguments') or ''
        print(f'--- tool {i}: {fn.get("name")} ({len(args)} arg chars) ---')
        print('args head:', repr(args[:300]))
        print('args tail:', repr(args[-300:]))
        print('args has marker:', MARKER in args,
              '| has <|endoftext|>:', '<|endoftext|>' in args,
              '| has <|im_end|>:', '<|im_end|>' in args)
    print('content has marker:', MARKER in content,
          '| has <|endoftext|>:', '<|endoftext|>' in content,
          '| has <|im_end|>:', '<|im_end|>' in content)


def print_status(status_url: str, key: str) -> None:
    if not status_url:
        return
    try:
        req = urllib.request.Request(status_url, headers={'Authorization': 'Bearer ' + key})
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read())
        print('server prompt_escapes:', d.get('prompt_escapes'),
              '| stops_while_reasoning:', d.get('stops_while_reasoning'))
    except Exception as e:
        print('status query failed:', type(e).__name__, e)


def mode_minimal(args) -> int:
    line = LINE
    if args.escaped:
        line = line.replace('<|endoftext|>', '<' + MARKER + '|endoftext|>')
        line = line.replace('<|im_end|>', '<' + MARKER + '|im_end|>')
        print('mode: escaped (the model sees an ordinary-text marker)')
    else:
        print('mode: raw (on old code this reproduces the early stop)')
    print('prompt:', line)
    body = {
        'model': args.model or ('strata-a' if ':8091/' in args.url else 'strata-b'),
        'messages': [{'role': 'user', 'content':
                      'Explain this C++ comment in one sentence:\n' + line}],
        'max_tokens': args.max_tokens,
        'reasoning_budget_tokens': args.reasoning_budget,
    }
    key = key_text(Path(os.path.expanduser(args.key_file)))
    status, data, dt = post(args.url, body, key, args.timeout)
    summarize(data, status, dt, args.content_chars)
    print_status(args.status_url, key)
    return 0 if status == 200 else 1


def load_infer(record_id: str) -> dict:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    row = con.execute('select * from infer where id = ?', (record_id,)).fetchone()
    if row is None:
        raise SystemExit(f'record not found in {DB}: {record_id}')
    path = SEGS / row['iso'][:10] / row['seg']
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        lines = f.read().splitlines()
    if row['line'] >= len(lines):
        raise SystemExit(f'line {row["line"]} outside {path}')
    return json.loads(lines[row['line']])


def mode_replay(args) -> int:
    rec = load_infer(args.id)
    req = (rec.get('request') or {}).get('sent') or (rec.get('request') or {}).get('client')
    if not isinstance(req, dict):
        raise SystemExit('this record has no request body')
    body = dict(req)
    body['model'] = args.model or body.get('model') or 'strata-a'
    if args.max_tokens:
        body['max_tokens'] = args.max_tokens
    if args.reasoning_budget:
        body['reasoning_budget_tokens'] = args.reasoning_budget
    body.pop('stream', None)
    body.pop('stream_options', None)
    messages = body.get('messages') or []
    tools = body.get('tools') or []
    blob = json.dumps(body, ensure_ascii=False)
    print(f'id={args.id} model={body.get("model")} messages={len(messages)} tools={len(tools)} '
          f'bytes={len(blob)} max_tokens={body.get("max_tokens")} '
          f'reasoning_budget={body.get("reasoning_budget_tokens")}')
    hits = []
    for i, m in enumerate(messages):
        s = m.get('content') if isinstance(m.get('content'), str) else json.dumps(m.get('content'), ensure_ascii=False)
        n = sum(s.count(x) for x in SPECIALS)
        if n:
            hits.append((i, m.get('role'), n))
    print('special-token literals in messages:', hits or 'none')
    if args.dry_run:
        print('dry-run: not sending')
        return 0
    key = key_text(Path(os.path.expanduser(args.key_file)))
    status, data, dt = post(args.url, body, key, args.timeout)
    summarize(data, status, dt, args.content_chars)
    print_status(args.status_url, key)
    if args.save:
        Path(args.save).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
        print('saved response to', args.save)
    return 0 if status == 200 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    def common(p):
        p.add_argument('--url', default='http://127.0.0.1:8091/v1/chat/completions',
                       help='OpenAI chat-completions URL (default: fast lane A/8091)')
        p.add_argument('--status-url', default='',
                       help='optional /v1/status URL to print prompt_escapes/stops_while_reasoning')
        p.add_argument('--key-file', default=str(KEY_FILE))
        p.add_argument('--timeout', type=float, default=600)
        p.add_argument('--content-chars', type=int, default=1200)
        p.add_argument('--save', help='write the response JSON here')

    m = sub.add_parser('minimal', help='small raw/escaped prompt')
    common(m)
    m.add_argument('--escaped', action='store_true', help='insert U+2063 into the literals')
    m.add_argument('--model', help='override model name')
    m.add_argument('--max-tokens', type=int, default=800)
    m.add_argument('--reasoning-budget', type=int, default=300)

    r = sub.add_parser('replay', help='replay a stored inference request')
    common(r)
    r.add_argument('--id', required=True, help='infer.db id, e.g. 20261017-235221-665100')
    r.add_argument('--model', help='override model name')
    r.add_argument('--max-tokens', type=int, help='override max_tokens (e.g. 4000)')
    r.add_argument('--reasoning-budget', type=int, help='override reasoning_budget_tokens (e.g. 2000)')
    r.add_argument('--dry-run', action='store_true', help='assemble and print, send nothing')

    args = ap.parse_args()
    if not args.status_url:                       # derive http://host:port/v1/status from the chat URL
        from urllib.parse import urlsplit, urlunsplit
        parts = urlsplit(args.url)
        args.status_url = urlunsplit((parts.scheme, parts.netloc, '/v1/status', '', ''))
    if args.mode == 'minimal':
        return mode_minimal(args)
    return mode_replay(args)


if __name__ == '__main__':
    sys.exit(main())
