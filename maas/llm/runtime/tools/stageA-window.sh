#!/bin/sh
# Stage A 验证窗口（批槽链式窗口的逐 token 精确性）：
#   停生产服务 → 用新引擎（build/strata，生产二进制 engine/strata 不动）跑测试 → 无论成败都拉起服务。
# 预期 ~10-15 分钟（两次模型加载）。用法：bash tools/stageA-window.sh
CTL="supervisorctl -s unix:///home/cloud/deploy/supervisor.sock"
cd /home/cloud/Strata || exit 1
wait_vram() {
    for i in $(seq 1 60); do
        set -- $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -2)
        [ "$1" -lt 500 ] && [ "$2" -lt 500 ] && { echo "VRAM 已释放($1/$2 MiB)"; return 0; }
        sleep 2
    done
    echo "⚠ VRAM 未释放完全"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}
restore() {
    echo "== 拉起服务（engine/strata，未改动）=="
    wait_vram
    $CTL start strata
    sleep 3
    $CTL status
}
trap restore EXIT INT TERM

echo "== 1. 停服务 =="
$CTL stop strata
wait_vram

echo "== 2. 测试 1/2：单槽链 L=5（行序 slot-major，注意力/GDN/索引器逐行语义）=="
./.venv/bin/python tools/batch_chain_test.py --exe build/strata --config strata-iq3_xxs.json --chain 5 --slots 1 --prompts 2
R1=$?

echo "== 3. 测试 2/2：双槽链 L=3（多槽同窗互相隔离；槽1 行 = 3..5，须 <= max_t_）=="
wait_vram
./.venv/bin/python tools/batch_chain_test.py --exe build/strata --config strata-iq3_xxs.json --chain 3 --slots 2 --prompts 2
R2=$?

echo "== 结果：测试1 rc=$R1，测试2 rc=$R2 =="
