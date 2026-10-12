#!/usr/bin/env bash
# 窗口守卫真引擎验收（G 档）：日志落 bench/runs/window-guard-latest 目录
set -u
cd /home/cloud/bench
D=$(cat runs/window-guard-latest)
./venv/bin/python window_guard_live.py --model strata-b > "$D/G_window_guard.log" 2>&1
echo "rc=$?" >> "$D/G_window_guard.log"
