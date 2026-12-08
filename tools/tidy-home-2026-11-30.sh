#!/usr/bin/env bash
# 家目录顶层整理（只移动，不删除；可逐条核对/回滚）
# 用法：bash ~/tools/tidy-home-2026-11-30.sh
set -euo pipefail
cd /home/cloud

echo "== 1) 含密钥的 Claude Code 配置 → ~/.secrets/ (600) =="
mkdir -p .secrets/claude-configs .secrets/claude-tmp
for f in ds glm qwen qwen-alie curl; do
  if [ -e "$f" ]; then mv -- "$f" .secrets/claude-configs/; echo "  moved $f"; fi
done
for f in .claude.json.tmp.*; do
  if [ -e "$f" ]; then mv -- "$f" .secrets/claude-tmp/; echo "  moved $f"; fi
done
chmod 600 .secrets/claude-configs/* .secrets/claude-tmp/* 2>/dev/null || true

echo "== 2) 顶层截图（32 位 sha 命名的 .png）→ ~/archive/screenshots/2026-11/ =="
mkdir -p archive/screenshots/2026-11
for f in [0-9a-f]*.png; do
  if [ -e "$f" ]; then mv -- "$f" archive/screenshots/2026-11/; echo "  moved $f"; fi
done

echo "== 3) 日志与归档件 =="
if [ -f pip_torch.log ]; then mv -- pip_torch.log logs/pip_torch-2026-10-28.log; echo "  moved pip_torch.log"; fi
if [ -f llm-chat-train.tar.gz ]; then mv -- llm-chat-train.tar.gz archive/snapshots/llm-chat-train-2026-10-28.tar.gz; echo "  moved llm-chat-train.tar.gz"; fi

echo "== 4) 文档归位 =="
if [ -f hy4-deploy-brief.md ]; then mv -- hy4-deploy-brief.md docs/deployment/; echo "  moved hy4-deploy-brief.md"; fi
if [ -f 周报素材用户手册.md ]; then git mv -- 周报素材用户手册.md docs/; echo "  git mv 周报素材用户手册.md -> docs/"; fi

echo "== 完成。当前顶层： =="
ls -la /home/cloud