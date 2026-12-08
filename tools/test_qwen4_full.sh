#!/bin/bash
# Comprehensive validation of the engine concurrency fixes.
cd /home/cloud
B="python3 tools/bench_qwen4_conc.py"
echo "=== single + scaling (short prompts) ==="
$B --n 1 --tokens 128
$B --n 4 --tokens 128
$B --n 8 --tokens 192
$B --n 16 --tokens 128
echo "=== admission stall: 4 decoding + 4 new long varied prompts ==="
$B --n 4 --stagger 4 --delay 3 --long-prompt --vary --tokens 128
echo "=== burst: 8 simultaneous long varied prompts (coalesce) ==="
$B --n 8 --long-prompt --vary --tokens 96
