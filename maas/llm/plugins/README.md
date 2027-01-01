# MaaS plugin layer

The trunk (`serve/server.py`, `StrataEngine`, the Strata qwen35 core) stays model- and
protocol-agnostic.  Optional functionality is added by plugins:

```
maas/llm/plugins/
  registry.py          ModelPlugin / ProtocolPlugin interfaces + registry
  mme1.py              generic multimodal embedding stream (MME1) read/write/merge
  minicpmo/
    model.py           MiniCPM-o 5.5 model plugin (capabilities, prompt, TTS)
    prompt.py          chat-template rendering, marker/placeholder expansion
    workers.py         resident native modality workers (vision/audio/TTS)
    hidden.py          HID1 hidden-state stream -> TTS text/hidden pairs
    duplex.py          native O5 streaming duplex (system prompt, unit slot prefix, KV reuse)
    fc.py              native O5 function-calling session (FSM slots, tools, tool_result input events)
    tts_stream.py      incremental TTS driver (tails HID1, drives talker/Token2Wav PCM pieces)
  protocols/
    omni_http.py       omni HTTP/SSE protocol (`/v1/stream/*`, streaming text + audio deltas)
    realtime.py        realtime WebSocket (`/backend` native; `/v1/realtime` OpenAI Realtime compatible)
    duplex.py          generic ConversationSession / full-duplex unit state machine
    fc_protocol.py     model-agnostic O5 FC symbol table, FSM, masks, tool-call XML parser
    common.py          shared protocol helpers
    wsutil.py          small RFC6455 server-side WebSocket transport
  tests/
    test_minicpmo_plugins.py   CPU-only unit tests
    minicpmo_maas_harness.py   full-stack harness (OpenAI + omni HTTP + WS)
```

## Interfaces

* **ModelPlugin** (`registry.ModelPlugin`): `matches_config()`, `default_protocols()`,
  `on_attach(svc)`, `prepare(svc, messages, tools, kwargs, max_new)` -> `(ids, thinking,
  max_new)`.  The plugin owns all model-specific details: prompt token layout, media
  encoding via its modality workers, MME1 file creation and optional speech synthesis.
  It never replaces the engine or the trunk request loop.
* **Audio output / streaming**: `/v1/chat/completions` supports `modalities=["text","audio"]`
  and `audio={"format":"wav"|"pcm16"}` (non-stream WAV/PCM16 base64, stream PCM16 deltas).
  Full-duplex sends per-unit text deltas and streaming PCM pieces (24 kHz float32 base64 over WS,
  or pcm16 over OpenAI realtime/completions).  Video content parts are decoded with ffmpeg into
  frames and encoded as multiple image groups.
* **ProtocolPlugin** (`registry.ProtocolPlugin`): `handles_http` / `handle_http` and/or
  `handles_ws` / `handle_ws`.  It translates a wire protocol to the trunk `Service`
  (`Service.prepare` through the model plugin, `Service.generate_raw` for generation).
  Multiple protocols can be active for one model; they all use the same engine path.

Add a protocol by implementing `ProtocolPlugin`, calling `register_protocol(name, factory)`
and importing the module from `registry.load_builtin_plugins()`.  Add a model by
implementing `ModelPlugin`, calling `register_model(name, factory)` and listing its default
protocol plugins.  A profile enables it with `"model_plugin": "<name>"` and optionally
`"protocols": [...]`.

## MiniCPM-o 5.5 deployment pieces

* Native trunk/plugin engine (Strata worktree branch `feat/minicpmo55-adapt`):
  `include/strata/core/{multimodal_prompt,modality_plugin,hidden_stream}.hpp`, the MiniCPM
  prompt plugin in `include/strata/models/minicpmo/plugin.hpp`, and the native modality
  worker `src/models/minicpmo/plugin/` (`strata-omni-plugin`, built with the `src/vision`
  standalone CMake project).
* Tokenizer pack: build with
  `python -m strata_tokenizer --gguf <main.gguf> --out /home/cloud/data/strata/models/MiniCPM-o-5.5`.
* Profile template: `maas/llm/profiles/minicpmo-o55.example.json`.

Build the modality worker (from the Strata worktree):

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S src/vision -B ../build-vision \
  -G Ninja -DCMAKE_MAKE_PROGRAM=<ninja> -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86-real;89-real;89-virtual" -DSTRATA_PORTABLE=OFF
ninja -C ../build-vision strata-omni-plugin
```
