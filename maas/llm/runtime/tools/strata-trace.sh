#!/bin/sh
# 调试包装：预载崩溃回溯 shim 后运行引擎（仅调试期使用；改回 exe 即恢复）
export LD_PRELOAD=/home/cloud/Strata/tools/crash_trace.so
exec /home/cloud/Strata/build/strata "$@"
