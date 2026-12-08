#!/usr/bin/env bash
# 下载 Qwen-Image-2.1 生图三件套（DiT + Qwen3-VL-8B 文本编码器 + VAE）到 ~/models/qwen-image-2.1/
# 用法：
#   bash ~/tools/fetch_qwen_image.sh turbo Q4_K_M     # 上游 Strata 现成配方（8 步 CFG 1）
#   bash ~/tools/fetch_qwen_image.sh full  Q6_K       # 完整版（需 cfg-scale≠1，见方案文档）
#   bash ~/tools/fetch_qwen_image.sh list             # 只看档位表
# 说明：huggingface.co 直连不通，走 hf-mirror.com；curl 必须 -L（302 跳 cas-bridge）。
set -euo pipefail

MODE="${1:-turbo}"
QUANT="${2:-Q4_K_M}"
DIR="${QIMAGE_DIR:-$HOME/models/qwen-image-2.1}"
MIRROR="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "$DIR"; cd "$DIR"

if [ "$MODE" = "list" ]; then
  cat <<'EOF'
DiT 档位（bytes 为上游 qimage.py 的 pin 值）：
  turbo  Q4_K_M  4,199,565,120   ≤8 GB   LPIPS 0.153
  turbo  Q6_K    6,271,551,296   ≤12 GB  LPIPS 0.055
  turbo  Q8_0    7,640,860,480   >12 GB  LPIPS 0.036
  full   见 leejet/Qwen-Image-2.1-GGUF：Q2_K Q3_K Q4_0 Q4_K Q5_0 Q6_K Q8_0（体积与 turbo 同量级）

三件套合计 ≈10 GB(Q4_K_M) / ≈12 GB(Q6_K) / ≈13.5 GB(Q8_0)，含：
  llm  Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf   5,148,699,488
  vae  qwen_image_2.1_vae_bf16.safetensors      675,508,656
EOF
  exit 0
fi

fetch() {  # fetch <url> <本地名> <期望字节> <期望sha256|->
  local url="$1" out="$2" size="$3" sha="$4"
  if [ -f "$out" ]; then
    local have; have=$(stat -c %s "$out")
    if [ "$have" = "$size" ]; then echo "已存在 $out ($have)"; return 0; fi
    echo "大小不符($have≠$size)，重下"
  fi
  echo "下载 $out  <- $url"
  curl -L --fail --retry 5 --retry-delay 3 -C - -o "$out.part" "$url"
  local got; got=$(stat -c %s "$out.part")
  [ "$got" = "$size" ] || { echo "!! $out 字节数 $got ≠ $size，保留 .part 供复查"; return 1; }
  mv "$out.part" "$out"
  if [ "$sha" != "-" ]; then
    echo "$sha  $out" | sha256sum -c - || { echo "!! $out SHA256 不匹配"; return 1; }
  else
    echo "SHA256(记录备用): $(sha256sum "$out" | cut -d' ' -f1)  $out"
  fi
}

case "$MODE" in
  turbo)
    REPO="unsloth/Qwen-Image-2.1-Turbo-GGUF"
    FILE="qwen-image-2.1-turbo-${QUANT}.gguf"
    case "$QUANT" in
      Q4_K_M) SZ=4199565120; SHA=8940e8b522af886e0c0f5afddf720e82dd223cb9a43580b5f61c4d740452ac20 ;;
      Q6_K)   SZ=6271551296; SHA=f4560fb47ad863ffed7e32737d3c42988c44bd0c459606777d7ffe2e895d0a70 ;;
      Q8_0)   SZ=7640860480; SHA=399d2ddc3636f36456e2f5bfa57187da4e38721bc046430317f42a9eab5b1712 ;;
      *) echo "未知档位 $QUANT（turbo 只 pin Q4_K_M/Q6_K/Q8_0）"; exit 1 ;;
    esac
    ;;
  full)
    REPO="leejet/Qwen-Image-2.1-GGUF"
    FILE="qwen_image_2.1-${QUANT}.gguf"
    SZ=0; SHA="-"          # 非上游 pin 的文件：下完打印 sha 供记录，不校验
    ;;
  *) echo "MODE 只能是 turbo / full / list"; exit 1 ;;
esac

fetch "$MIRROR/$REPO/resolve/main/$FILE" "$FILE" "$SZ" "$SHA"
fetch "$MIRROR/unsloth/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf" \
      "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf" 5148699488 \
      e3d1a6e87c5cb31e054f2c3bc0dd82ffde052f613de5eef3665b7bd33c9b703e
fetch "$MIRROR/unsloth/Qwen-Image-2.1-FP8/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors" \
      "qwen_image_2.1_vae_bf16.safetensors" 675508656 \
      71879ffd5321e6d10c3c87513e2b474b1252efa7f3dec2969214a9bf06a6dd5c

echo
echo "齐了：$DIR"; ls -l "$DIR"
echo "许可提醒：Qwen-Image 系是 Qwen Research License（非 Apache 2.0），对外/商用前先读其 LICENSE。"
