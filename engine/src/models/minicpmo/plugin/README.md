# MiniCPM-o 5.5 native modality plugin (`strata-omni-plugin`)

A modality-adapter worker for the Strata qwen35 engine.  It never runs the main LLM; the
text/multimodal inference stays in `strata-q36`.

Sources:
* `omni_plugin.{h,cpp}` — `VisionEncoder` / `AudioEncoder` wrappers (MME1 output)
* `vision.cpp`, `audition.cpp`, `token2wav/` — ported from llama.cpp-omni (MIT), compiling
  against the vendored `third_party/strata-llama` ggml; fork-only Metal/CUDA acceleration
  calls are guarded/stubbed
* `tts_engine.{h,cpp}` — native ggml 20-layer talker (conditioned on
  `emb_text + normalize(projector_semantic(hidden))`) + Token2Wav session
* `omni_plugin_main.cpp` — CLI / resident stdin protocol:
  * `vision`: `READY` then `ENC <image> <out.mme>` -> `OK ...`
  * `audio`:  `READY` then `ENC <wav> <out.mme>` -> `OK ...`
  * `tts`:    `READY` then `TTS <hidden.hid> <out.wav> [seed]` -> `OK ...`

Build: from the repo root configure `src/vision` with `-DSTRATA_VISION_CUDA=ON` and build
target `strata-omni-plugin` (see `maas/llm/plugins/README.md`).
