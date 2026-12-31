// tts_engine.h - MiniCPM-o 5.5 speech decoder plugin: text tokens + main-LLM hidden states -> 24 kHz PCM/WAV.
//
// Two stages, both native in the plugin (no llama.cpp engine):
//   1. Talker: 20-layer Llama-style transformer (768 hidden) conditioned on
//      emb_text(token) + L2Norm(projector_semantic(hidden)) -> autoregressive audio tokens (0..6561, 6561=EOS).
//   2. Token2Wav: encoder + flow-matching DiT + causal HiFT -> 24 kHz float PCM.
#pragma once

#include <cstdint>
#include <memory>
#include <functional>
#include <string>
#include <vector>

namespace strata::minicpmo::plugin {

struct TtsOptions {
    std::string tts_gguf;
    std::string projector_gguf;     // empty: use projector_semantic.* inside tts_gguf
    std::string token2wav_dir;
    bool use_gpu = true;
    int n_threads = 8;
    int max_audio_tokens = 500;
    float temperature = 0.8f;
    float repetition_penalty = 1.05f;
    float top_p = 0.85f;
    int top_k = 25;
    bool greedy = false;
};

struct TtsResult {
    int n_text_tokens = 0;
    int n_audio_tokens = 0;
    int n_samples = 0;
    double talker_ms = 0.0;
    double t2w_ms = 0.0;
};

struct TtsStreamChunk {
    int n_text_tokens = 0;
    int n_audio_tokens = 0;
    int n_samples = 0;
    double ms = 0.0;
};

class TtsEngine {
public:
    explicit TtsEngine(const TtsOptions& opt);
    ~TtsEngine();
    TtsEngine(const TtsEngine&) = delete;
    TtsEngine& operator=(const TtsEngine&) = delete;

    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }

    // text_ids[i] pairs with hidden_states[i*llm_n_embd .. +llm_n_embd] (main LLM hidden after feeding text_ids[i]).
    bool synthesize(const std::vector<int32_t>& text_ids, const std::vector<float>& hidden_states, int llm_n_embd,
                    const std::string& out_wav, uint64_t seed, TtsResult& res, std::string& err);

    // Incremental streaming: begin a turn, push text/hidden chunks as the LLM emits them, receive PCM floats
    // (24 kHz mono) as Token2Wav produces them.  In duplex mode the talker KV and Token2Wav state persist
    // across chunks until end_of_turn; in simplex mode each chunk is synthesized until EOS and end_of_turn
    // closes the turn with phase 2 (text_eos injection + flush).
    bool stream_begin(bool duplex, uint64_t seed, std::string& err);
    bool stream_chunk(const std::vector<int32_t>& text_ids, const std::vector<float>& hidden_states, int llm_n_embd,
                      bool end_of_turn, std::vector<float>& pcm_out, TtsStreamChunk& res, std::string& err,
                      const std::function<void(const float*, int64_t)>& on_pcm = {});
    void stream_abort();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool ok_ = false;
    std::string err_;
};

}  // namespace strata::minicpmo::plugin
