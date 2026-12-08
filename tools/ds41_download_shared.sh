#!/bin/bash
# DeepSeek-V4.1-Flash 配套文件下载（/shared 只读，落到 home;sha256 对照上游 setup.py 钉值）
DIR=/home/cloud/models/deepseek-v4.1-flash-1017-shared
LOG=~/logs/ds41-download.log
mkdir -p "$DIR/UD-Q8_K_XL"
fetch() { # url outfile expected_sha expected_size
  local url=$1 out=$2 sha=$3 size=$4
  if [ -f "$DIR/$out" ] && [ "$(stat -c%s "$DIR/$out")" = "$size" ] && [ "$(sha256sum "$DIR/$out" | cut -d' ' -f1)" = "$sha" ]; then
    echo "ALREADY OK $out" >> $LOG; return 0
  fi
  echo "-- 开始 $out ($(TZ=Asia/Shanghai date '+%T'))" >> $LOG
  curl -fL -C - --retry 50 --retry-delay 5 --speed-time 60 --speed-limit 100000 -o "$DIR/$out" "$url" && \
  actual=$(sha256sum "$DIR/$out" | cut -d' ' -f1)
  if [ "${actual:-bad}" = "$sha" ]; then echo "OK $out $(TZ=Asia/Shanghai date '+%T')" >> $LOG
  else echo "FAIL $out sha=$actual want=$sha" >> $LOG; return 1; fi
}
M=https://hf-mirror.com
echo "=== 下载开始 $(TZ=Asia/Shanghai date '+%F %T') ===" >> $LOG
fetch "$M/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/resolve/main/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf" \
  "UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf" cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f 5780589
fetch "$M/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/resolve/main/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf" \
  "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf" 6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a 7976914240
fetch "$M/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/resolve/cb02422c900df489cea5833e8a92171224059b3c/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" \
  "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" eb19f30d368d393784e1fc54fdfaffc427ebb2110bf3762fdf5a8fbb9a2d740a 110595290816
echo "=== 下载结束 $(TZ=Asia/Shanghai date '+%F %T') ===" >> $LOG
