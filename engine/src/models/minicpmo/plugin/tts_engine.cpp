// tts_engine.cpp - native MiniCPM-o 5.5 talker (ggml) + Token2Wav session.
#include "tts_engine.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "token2wav/token2wav.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace strata::minicpmo::plugin {
namespace {

constexpr int kTalkerLayers = 20;
constexpr int kTalkerEmbd = 768;
constexpr int kTalkerHeads = 12;
constexpr int kHeadDim = 64;
constexpr int kTalkerFf = 3072;
constexpr int kTalkerCtx = 4096;
constexpr float kRmsEps = 1e-6f;
constexpr float kRopeTheta = 10000.0f;

constexpr int kLlmEmbd = 2048;
constexpr int kTtsEmbd = 768;
constexpr int kAudioVocab = 6562;       // 6561 audio tokens + EOS at 6561
constexpr int kAudioEos = kAudioVocab - 1;
constexpr int kTtsAudioBos = 248100;    // <|tts_bos|> (also audio token base id in llama-omni)
constexpr int kTtsTextEos = 248101;     // <|tts_eos|>

struct TensorInfo {
    size_t offset = 0;
    enum ggml_type type = GGML_TYPE_F32;
    int64_t ne[4] = {1, 1, 1, 1};
    size_t nbytes = 0;
};

struct Weight {
    ggml_tensor* t = nullptr;
    enum ggml_type type = GGML_TYPE_F32;
    std::vector<int64_t> ne;
};

static std::string json_escape(const std::string& s) { return s; }

}  // namespace

struct TtsEngine::Impl {
    TtsOptions opt;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    bool owns_weights = true;

    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_context* pctx = nullptr;
    ggml_backend_buffer_t pbuf = nullptr;
    ggml_context* cctx = nullptr;
    ggml_backend_buffer_t cbuf = nullptr;

    // talker weights
    struct Layer {
        ggml_tensor* attn_norm = nullptr;
        ggml_tensor* ffn_norm = nullptr;
        ggml_tensor* wq = nullptr;
        ggml_tensor* wk = nullptr;
        ggml_tensor* wv = nullptr;
        ggml_tensor* wo = nullptr;
        ggml_tensor* gate = nullptr;
        ggml_tensor* up = nullptr;
        ggml_tensor* down = nullptr;
    };
    std::vector<Layer> layers;
    ggml_tensor* output_norm = nullptr;
    ggml_tensor* head_code = nullptr;
    std::vector<ggml_tensor*> k_cache;
    std::vector<ggml_tensor*> v_cache;

    // projector_semantic weights (linear1/linear2 + biases)
    ggml_tensor* p_l1 = nullptr;
    ggml_tensor* p_b1 = nullptr;
    ggml_tensor* p_l2 = nullptr;
    ggml_tensor* p_b2 = nullptr;
    int proj_in = 0;
    int proj_out = 0;

    // host-side tables / file offsets from the TTS GGUF
    FILE* tts_file = nullptr;
    std::map<std::string, TensorInfo> infos;
    size_t data_offset = 0;
    TensorInfo emb_text_info;
    TensorInfo emb_code_info;
    std::vector<uint8_t> emb_code_f16;   // raw rows of emb_code (token-major, 768 F16)
    int emb_code_row_bytes = 0;
    bool emb_code_is_f16 = false;

    int kv_pos = 0;

    // streaming state
    bool stream_active = false;
    bool stream_duplex = true;
    bool stream_first_token = true;
    uint64_t stream_seed = 42;
    std::mt19937 stream_rng{42};
    std::vector<int32_t> stream_all_gen;

    // Token2Wav
    std::shared_ptr<omni::flow::t2w_weights> t2w_weights;
    std::unique_ptr<omni::flow::Token2WavSession> t2w_session;

    bool load_gguf_meta(const std::string& path, gguf_context** out_gguf, ggml_context** out_meta,
                        std::map<std::string, TensorInfo>& out, size_t& data_off, std::string& err);
    bool load_tts_weights(const std::string& path, std::string& err);
    bool load_projector(const std::string& tts_path, const std::string& projector_path, std::string& err);
    bool init_token2wav(std::string& err);
    bool init_runtime(std::string& err);

    bool read_file_tensor(FILE* f, size_t offset, void* dst, size_t nbytes);
    bool load_emb_text_row(int token_id, float* out768);
    bool load_emb_code_row(int rel_idx, float* out768);

    bool run_projector(const std::vector<float>& hidden, int n_tokens, std::vector<float>& projected, std::string& err);
    bool run_talker(const float* emb, int n_tok, int pos_start, float* logits_out, std::string& err);

    static bool sample_token(const std::vector<float>& logits, bool is_audio_bos, bool greedy,
                             float temperature, float rep_penalty, float top_p, int top_k,
                             const std::vector<int32_t>& history, std::mt19937& rng, int& out_idx);
    static void apply_repetition_penalty(std::vector<float>& logits, const std::vector<int32_t>& history,
                                         float penalty, int past_window);
    static int nucleus_sample(const std::vector<float>& logits, float top_p, int top_k, int min_keep,
                              std::mt19937& rng);
    static int random_sample(const std::vector<float>& logits, std::mt19937& rng);
    static bool write_wav16(const std::string& path, const std::vector<float>& pcm, int sample_rate);
};

static bool ggml_tensor_dims_of(const ggml_tensor* t, int64_t ne[4]) {
    for (int i = 0; i < 4; ++i) ne[i] = t->ne[i];
    return true;
}

bool TtsEngine::Impl::read_file_tensor(FILE* f, size_t offset, void* dst, size_t nbytes) {
    if (!f) return false;
    if (fseeko(f, (off_t) offset, SEEK_SET) != 0) return false;
    return fread(dst, 1, nbytes, f) == nbytes;
}

bool TtsEngine::Impl::load_gguf_meta(const std::string& path, gguf_context** out_gguf, ggml_context** out_meta,
                                     std::map<std::string, TensorInfo>& out, size_t& data_off, std::string& err) {
    ggml_context* meta = nullptr;
    gguf_init_params gp{true, &meta};
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g || !meta) {
        if (meta) ggml_free(meta);
        if (g) gguf_free(g);
        err = "cannot open GGUF " + path;
        return false;
    }
    data_off = gguf_get_data_offset(g);
    const int64_t nt = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < nt; ++i) {
        const char* name = gguf_get_tensor_name(g, i);
        ggml_tensor* t = ggml_get_tensor(meta, name);
        if (!t) continue;
        TensorInfo info;
        info.offset = data_off + gguf_get_tensor_offset(g, i);
        info.type = t->type;
        for (int k = 0; k < 4; ++k) info.ne[k] = t->ne[k];
        info.nbytes = ggml_nbytes(t);
        out[name] = info;
    }
    *out_gguf = g;
    *out_meta = meta;
    return true;
}

bool TtsEngine::Impl::load_tts_weights(const std::string& path, std::string& err) {
    gguf_context* g = nullptr;
    ggml_context* meta = nullptr;
    std::map<std::string, TensorInfo> infos;
    size_t data_off = 0;
    if (!load_gguf_meta(path, &g, &meta, infos, data_off, err)) return false;
    this->infos = infos;
    this->data_offset = data_off;

    auto check_meta = [&](const char* key, int64_t* out) -> bool {
        const int64_t idx = gguf_find_key(g, key);
        if (idx < 0) return false;
        if (out) *out = (int64_t) gguf_get_val_u32(g, idx);
        return true;
    };
    int64_t n_layer = 0, n_embd = 0, n_head = 0, n_ff = 0;
    check_meta("llama.block_count", &n_layer);
    check_meta("llama.embedding_length", &n_embd);
    check_meta("llama.attention.head_count", &n_head);
    check_meta("llama.feed_forward_length", &n_ff);
    if (n_layer != kTalkerLayers || n_embd != kTalkerEmbd || n_head != kTalkerHeads || n_ff != kTalkerFf) {
        err = "unexpected talker geometry in " + path;
        gguf_free(g); ggml_free(meta);
        return false;
    }
    if (infos.find("emb_text.weight") == infos.end() || infos.find("emb_code.0.weight") == infos.end() ||
        infos.find("head_code.0.weight") == infos.end()) {
        err = "TTS GGUF missing auxiliary weights";
        gguf_free(g); ggml_free(meta);
        return false;
    }
    emb_text_info = infos["emb_text.weight"];
    emb_code_info = infos["emb_code.0.weight"];
    if (emb_text_info.ne[0] != kTtsEmbd || emb_text_info.ne[1] < kTtsTextEos + 1 ||
        emb_code_info.ne[0] != kTtsEmbd || emb_code_info.ne[1] != kAudioVocab) {
        err = "unexpected TTS auxiliary tensor shapes";
        gguf_free(g); ggml_free(meta);
        return false;
    }

    // open persistent file for emb_text / emb_code row reads
    tts_file = fopen(path.c_str(), "rb");
    if (!tts_file) { err = "cannot reopen TTS GGUF"; gguf_free(g); ggml_free(meta); return false; }

    // emb_code table in host memory (raw type, token-major rows)
    emb_code_is_f16 = emb_code_info.type == GGML_TYPE_F16;
    emb_code_row_bytes = (int) (emb_code_info.nbytes / (size_t) kAudioVocab);
    if (emb_code_row_bytes <= 0 || (size_t) emb_code_row_bytes * kAudioVocab != emb_code_info.nbytes) {
        err = "unexpected emb_code row size";
        gguf_free(g); ggml_free(meta);
        return false;
    }
    emb_code_f16.resize(emb_code_info.nbytes);
    if (!read_file_tensor(tts_file, emb_code_info.offset, emb_code_f16.data(), emb_code_f16.size())) {
        err = "cannot read emb_code table";
        gguf_free(g); ggml_free(meta);
        return false;
    }

    // create talker tensors in one context, allocate one backend buffer, then load all bytes
    const size_t tensor_count = (size_t) (kTalkerLayers * 9 + 2);
    ggml_init_params wp{ggml_tensor_overhead() * (tensor_count + 8) + 1024 * 1024, nullptr, true};
    wctx = ggml_init(wp);
    if (!wctx) { err = "cannot allocate weight context"; gguf_free(g); ggml_free(meta); return false; }

    auto make_tensor = [&](const std::string& name) -> ggml_tensor* {
        auto it = infos.find(name);
        if (it == infos.end()) return nullptr;
        const TensorInfo& ti = it->second;
        const int nd = (ti.ne[2] > 1 || ti.ne[3] > 1) ? ((ti.ne[3] > 1) ? 4 : (ti.ne[2] > 1 ? 3 : 2))
                                                     : ((ti.ne[1] > 1) ? 2 : 1);
        ggml_tensor* t = nullptr;
        if (nd == 1) t = ggml_new_tensor_1d(wctx, ti.type, ti.ne[0]);
        else if (nd == 2) t = ggml_new_tensor_2d(wctx, ti.type, ti.ne[0], ti.ne[1]);
        else if (nd == 3) t = ggml_new_tensor_3d(wctx, ti.type, ti.ne[0], ti.ne[1], ti.ne[2]);
        else t = ggml_new_tensor_4d(wctx, ti.type, ti.ne[0], ti.ne[1], ti.ne[2], ti.ne[3]);
        ggml_set_name(t, name.c_str());
        return t;
    };
    layers.resize(kTalkerLayers);
    for (int il = 0; il < kTalkerLayers; ++il) {
        auto& L = layers[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.attn_norm = make_tensor(p + "attn_norm.weight");
        L.ffn_norm  = make_tensor(p + "ffn_norm.weight");
        L.wq        = make_tensor(p + "attn_q.weight");
        L.wk        = make_tensor(p + "attn_k.weight");
        L.wv        = make_tensor(p + "attn_v.weight");
        L.wo        = make_tensor(p + "attn_output.weight");
        L.gate      = make_tensor(p + "ffn_gate.weight");
        L.up        = make_tensor(p + "ffn_up.weight");
        L.down      = make_tensor(p + "ffn_down.weight");
        if (!L.attn_norm || !L.ffn_norm || !L.wq || !L.wk || !L.wv || !L.wo || !L.gate || !L.up || !L.down) {
            err = "TTS GGUF missing talker tensor in layer " + std::to_string(il);
            gguf_free(g); ggml_free(meta);
            return false;
        }
    }
    output_norm = make_tensor("output_norm.weight");
    head_code = make_tensor("head_code.0.weight");
    if (!output_norm || !head_code) {
        err = "TTS GGUF missing output_norm/head_code";
        gguf_free(g); ggml_free(meta);
        return false;
    }
    wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    if (!wbuf) { err = "cannot allocate talker weight buffer"; gguf_free(g); ggml_free(meta); return false; }

    auto load_tensor = [&](ggml_tensor* t, const std::string& name) -> bool {
        auto it = infos.find(name);
        if (it == infos.end() || !t) return false;
        if (t->type != it->second.type || ggml_nbytes(t) != it->second.nbytes) return false;
        std::vector<uint8_t> buf(it->second.nbytes);
        if (!read_file_tensor(tts_file, it->second.offset, buf.data(), buf.size())) return false;
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
        return true;
    };
    for (int il = 0; il < kTalkerLayers; ++il) {
        auto& L = layers[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!load_tensor(L.attn_norm, p + "attn_norm.weight") || !load_tensor(L.ffn_norm, p + "ffn_norm.weight") ||
            !load_tensor(L.wq, p + "attn_q.weight") || !load_tensor(L.wk, p + "attn_k.weight") ||
            !load_tensor(L.wv, p + "attn_v.weight") || !load_tensor(L.wo, p + "attn_output.weight") ||
            !load_tensor(L.gate, p + "ffn_gate.weight") || !load_tensor(L.up, p + "ffn_up.weight") ||
            !load_tensor(L.down, p + "ffn_down.weight")) {
            err = "cannot load talker weights in layer " + std::to_string(il);
            gguf_free(g); ggml_free(meta);
            return false;
        }
    }
    if (!load_tensor(output_norm, "output_norm.weight") || !load_tensor(head_code, "head_code.0.weight")) {
        err = "cannot load output_norm/head_code";
        gguf_free(g); ggml_free(meta);
        return false;
    }
    gguf_free(g);
    ggml_free(meta);
    return true;
}

bool TtsEngine::Impl::load_projector(const std::string& tts_path, const std::string& projector_path,
                                     std::string& err) {
    // Prefer the standalone projector GGUF (linear1/linear2 names); fall back to projector_semantic.* in the TTS GGUF.
    gguf_context* g = nullptr;
    ggml_context* meta = nullptr;
    std::map<std::string, TensorInfo> infos;
    size_t data_off = 0;
    std::string used_path = projector_path.empty() ? tts_path : projector_path;
    if (!load_gguf_meta(used_path, &g, &meta, infos, data_off, err)) return false;
    auto info_for = [&](const std::string& name) -> TensorInfo {
        auto it = infos.find(name);
        if (it == infos.end()) return TensorInfo{};
        return it->second;
    };
    TensorInfo i1 = info_for("linear1.weight");
    TensorInfo b1 = info_for("linear1.bias");
    TensorInfo i2 = info_for("linear2.weight");
    TensorInfo b2 = info_for("linear2.bias");
    if (i1.nbytes == 0 && !projector_path.empty() && projector_path != tts_path) {
        // fallback to projector_semantic.* inside the TTS GGUF
        gguf_free(g); ggml_free(meta);
        infos.clear();
        if (!load_gguf_meta(tts_path, &g, &meta, infos, data_off, err)) return false;
        i1 = info_for("projector_semantic.linear1.weight");
        b1 = info_for("projector_semantic.linear1.bias");
        i2 = info_for("projector_semantic.linear2.weight");
        b2 = info_for("projector_semantic.linear2.bias");
        used_path = tts_path;
        if (i1.nbytes == 0) {
            err = "projector GGUF missing linear1/linear2 weights";
            gguf_free(g); ggml_free(meta);
            return false;
        }
    }
    if (i1.ne[0] != kLlmEmbd || i1.ne[1] != kTtsEmbd || b1.nbytes != kTtsEmbd * sizeof(float) ||
        i2.ne[0] != kTtsEmbd || i2.ne[1] != kTtsEmbd || b2.nbytes != kTtsEmbd * sizeof(float)) {
        err = "unexpected projector dimensions";
        gguf_free(g); ggml_free(meta);
        return false;
    }
    proj_in = (int) i1.ne[0];
    proj_out = (int) i1.ne[1];

    ggml_init_params pp{ggml_tensor_overhead() * 16 + 64 * 1024, nullptr, true};
    pctx = ggml_init(pp);
    auto mk = [&](const TensorInfo& ti, int nd, int n0, int n1, const char* name) -> ggml_tensor* {
        ggml_tensor* t = nd == 1 ? ggml_new_tensor_1d(pctx, ti.type, n0)
                                 : ggml_new_tensor_2d(pctx, ti.type, n0, n1);
        ggml_set_name(t, name);
        return t;
    };
    p_l1 = mk(i1, 2, kLlmEmbd, kTtsEmbd, "projector.linear1.weight");
    p_b1 = mk(b1, 1, kTtsEmbd, 1, "projector.linear1.bias");
    p_l2 = mk(i2, 2, kTtsEmbd, kTtsEmbd, "projector.linear2.weight");
    p_b2 = mk(b2, 1, kTtsEmbd, 1, "projector.linear2.bias");
    pbuf = ggml_backend_alloc_ctx_tensors(pctx, backend);
    if (!pbuf) { err = "cannot allocate projector weight buffer"; gguf_free(g); ggml_free(meta); return false; }
    FILE* pf = fopen(used_path.c_str(), "rb");
    if (!pf) { err = "cannot open projector file"; gguf_free(g); ggml_free(meta); return false; }
    auto copy = [&](ggml_tensor* t, const TensorInfo& ti, const std::string& name) -> bool {
        if (ggml_nbytes(t) != ti.nbytes) return false;
        std::vector<uint8_t> buf(ti.nbytes);
        if (!read_file_tensor(pf, ti.offset, buf.data(), buf.size())) return false;
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
        (void) name;
        return true;
    };
    bool ok = copy(p_l1, i1, "linear1.weight") && copy(p_b1, b1, "linear1.bias") &&
              copy(p_l2, i2, "linear2.weight") && copy(p_b2, b2, "linear2.bias");
    fclose(pf);
    gguf_free(g); ggml_free(meta);
    if (!ok) { err = "cannot load projector weights"; return false; }
    return true;
}

bool TtsEngine::Impl::init_token2wav(std::string& err) {
    const std::string dir = opt.token2wav_dir;
    const std::string enc = dir + "/encoder.gguf";
    const std::string fm = dir + "/flow_matching.gguf";
    const std::string fe = dir + "/flow_extra.gguf";
    const std::string voc = dir + "/causal_hift.gguf";
    const std::string prompt = dir + "/prompt_cache.gguf";
    for (const std::string* p : {&enc, &fm, &fe, &voc, &prompt}) {
        FILE* f = fopen(p->c_str(), "rb");
        if (!f) { err = "missing token2wav file " + *p; return false; }
        fclose(f);
    }
    auto config = omni::flow::T2WConfig::deployment_defaults(omni::flow::T2WVersion::O5);
    const std::string dev = opt.use_gpu ? "gpu:0" : "cpu";
    t2w_weights = omni::flow::t2w_weights_load_o5(enc, fm, fe, voc, dev, "", prompt, config);
    if (!t2w_weights) { err = "t2w_weights_load_o5 failed"; return false; }
    t2w_session = std::make_unique<omni::flow::Token2WavSession>();
    if (!t2w_session->init_from_weights_o5(t2w_weights)) { err = "Token2WavSession init failed"; return false; }
    return true;
}

bool TtsEngine::Impl::init_runtime(std::string& err) {
    backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) { err = "cannot init CPU backend"; return false; }
    if (!opt.use_gpu) {
        backend = backend_cpu;
    } else {
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!backend) {
            err = "no GPU backend available";
            return false;
        }
    }
    if (ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, std::max(1, opt.n_threads));
    } else {
        ggml_backend_cpu_set_n_threads(backend_cpu, std::max(1, opt.n_threads));
    }
    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    backends.push_back(backend);
    bufts.push_back(ggml_backend_get_default_buffer_type(backend));
    if (backend != backend_cpu) {
        backends.push_back(backend_cpu);
        bufts.push_back(ggml_backend_get_default_buffer_type(backend_cpu));
    }
    sched = ggml_backend_sched_new(backends.data(), bufts.data(), (int) backends.size(), 8192, false, true);
    if (!sched) { err = "cannot create ggml scheduler"; return false; }
    return true;
}

bool TtsEngine::Impl::load_emb_text_row(int token_id, float* out) {
    if (token_id < 0 || (int64_t) token_id >= emb_text_info.ne[1]) return false;
    const size_t row_bytes = emb_text_info.nbytes / (size_t) emb_text_info.ne[1];
    if ((int64_t) row_bytes * emb_text_info.ne[1] != (int64_t) emb_text_info.nbytes) return false;
    std::vector<uint8_t> row(row_bytes);
    if (!read_file_tensor(tts_file, emb_text_info.offset + (size_t) token_id * row_bytes, row.data(), row_bytes))
        return false;
    if (emb_text_info.type == GGML_TYPE_F16) {
        if (row_bytes != (size_t) kTtsEmbd * sizeof(ggml_fp16_t)) return false;
        ggml_fp16_to_fp32_row((const ggml_fp16_t*) row.data(), out, kTtsEmbd);
        return true;
    }
    if (emb_text_info.type == GGML_TYPE_F32) {
        if (row_bytes != (size_t) kTtsEmbd * sizeof(float)) return false;
        std::memcpy(out, row.data(), row_bytes);
        return true;
    }
    return false;
}

bool TtsEngine::Impl::load_emb_code_row(int rel_idx, float* out) {
    if (rel_idx < 0 || rel_idx >= kAudioVocab) return false;
    const uint8_t* row = emb_code_f16.data() + (size_t) rel_idx * (size_t) emb_code_row_bytes;
    if (emb_code_is_f16) {
        if (emb_code_row_bytes != kTtsEmbd * (int) sizeof(ggml_fp16_t)) return false;
        ggml_fp16_to_fp32_row((const ggml_fp16_t*) row, out, kTtsEmbd);
        return true;
    }
    if (emb_code_info.type == GGML_TYPE_F32) {
        if (emb_code_row_bytes != kTtsEmbd * (int) sizeof(float)) return false;
        std::memcpy(out, row, (size_t) kTtsEmbd * sizeof(float));
        return true;
    }
    return false;
}

bool TtsEngine::Impl::run_projector(const std::vector<float>& hidden, int n_tokens, std::vector<float>& projected,
                                    std::string& err) {
    if (n_tokens <= 0 || hidden.size() != (size_t) n_tokens * (size_t) kLlmEmbd) {
        err = "projector: bad hidden size";
        return false;
    }
    ggml_init_params gp{16 * 1024 * 1024, nullptr, true};
    ggml_context* gctx = ggml_init(gp);
    if (!gctx) { err = "projector: cannot init graph context"; return false; }
    ggml_cgraph* gf = ggml_new_graph_custom(gctx, 4096, false);
    ggml_tensor* inp = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, kLlmEmbd, n_tokens);
    ggml_set_name(inp, "hidden");
    ggml_set_input(inp);
    ggml_tensor* cur = ggml_mul_mat(gctx, p_l1, inp);
    cur = ggml_add(gctx, cur, p_b1);
    cur = ggml_relu(gctx, cur);
    cur = ggml_mul_mat(gctx, p_l2, cur);
    cur = ggml_add(gctx, cur, p_b2);
    ggml_build_forward_expand(gf, cur);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        ggml_free(gctx);
        err = "projector: graph alloc failed";
        return false;
    }
    // p_b1 / p_b2 are 1D [768]; ggml_add needs broadcast? ggml_add supports [768,1]? use reshape
    // (we reshape bias to [768]? ggml_add of [768,n] and [768] broadcasts on ne1? yes ggml_add supports repeat.)
    ggml_backend_tensor_set(inp, hidden.data(), 0, hidden.size() * sizeof(float));
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(gctx);
        err = "projector: graph compute failed";
        return false;
    }
    projected.resize((size_t) n_tokens * kTtsEmbd);
    ggml_backend_tensor_get(cur, projected.data(), 0, projected.size() * sizeof(float));
    ggml_free(gctx);
    return true;
}

bool TtsEngine::Impl::run_talker(const float* emb, int n_tok, int pos_start, float* logits_out, std::string& err) {
    if (n_tok <= 0 || pos_start + n_tok > kTalkerCtx) { err = "talker: context overflow"; return false; }
    const int n_kv = pos_start + n_tok;
    ggml_init_params gp{32 * 1024 * 1024, nullptr, true};
    ggml_context* gctx = ggml_init(gp);
    if (!gctx) { err = "talker: cannot init graph context"; return false; }
    ggml_cgraph* gf = ggml_new_graph_custom(gctx, 16384, false);

    ggml_tensor* inp = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, kTalkerEmbd, n_tok);
    ggml_set_name(inp, "embd");
    ggml_set_input(inp);
    ggml_tensor* pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tok);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);
    ggml_tensor* idxs = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tok);
    ggml_set_name(idxs, "cache_idxs");
    ggml_set_input(idxs);
    ggml_tensor* mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, n_kv, n_tok, 1, 1);
    ggml_set_name(mask, "attn_mask");
    ggml_set_input(mask);

    ggml_tensor* x = inp;
    const float kq_scale = 1.0f / std::sqrt((float) kHeadDim);
    for (int il = 0; il < kTalkerLayers; ++il) {
        auto& L = layers[(size_t) il];
        ggml_tensor* norm = ggml_mul(gctx, ggml_rms_norm(gctx, x, kRmsEps), L.attn_norm);
        ggml_tensor* q = ggml_mul_mat(gctx, L.wq, norm);
        ggml_tensor* k = ggml_mul_mat(gctx, L.wk, norm);
        ggml_tensor* v = ggml_mul_mat(gctx, L.wv, norm);
        q = ggml_reshape_3d(gctx, q, kHeadDim, kTalkerHeads, n_tok);
        k = ggml_reshape_3d(gctx, k, kHeadDim, kTalkerHeads, n_tok);
        v = ggml_reshape_3d(gctx, v, kHeadDim, kTalkerHeads, n_tok);
        q = ggml_rope_ext(gctx, q, pos, nullptr, kHeadDim, GGML_ROPE_TYPE_NORMAL, kTalkerCtx,
                          kRopeTheta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        k = ggml_rope_ext(gctx, k, pos, nullptr, kHeadDim, GGML_ROPE_TYPE_NORMAL, kTalkerCtx,
                          kRopeTheta, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* k16 = ggml_cast(gctx, k, GGML_TYPE_F16);
        ggml_tensor* v16 = ggml_cast(gctx, v, GGML_TYPE_F16);
        ggml_tensor* k2d = ggml_view_2d(gctx, k16, kTalkerEmbd, n_tok, k16->nb[2], 0);
        ggml_tensor* v2d = ggml_view_2d(gctx, v16, kTalkerEmbd, n_tok, v16->nb[2], 0);
        ggml_tensor* sk = ggml_set_rows(gctx, k_cache[(size_t) il], k2d, idxs);
        ggml_tensor* sv = ggml_set_rows(gctx, v_cache[(size_t) il], v2d, idxs);
        ggml_build_forward_expand(gf, sk);
        ggml_build_forward_expand(gf, sv);

        const size_t k_nb1 = (size_t) kHeadDim * ggml_element_size(k_cache[(size_t) il]);
        const size_t k_nb2 = (size_t) kTalkerEmbd * ggml_element_size(k_cache[(size_t) il]);
        ggml_tensor* kv = ggml_view_4d(gctx, k_cache[(size_t) il], kHeadDim, kTalkerHeads, n_kv, 1,
                                       k_nb1, k_nb2, k_nb2 * (size_t) n_kv, 0);
        ggml_tensor* vv = ggml_view_4d(gctx, v_cache[(size_t) il], kHeadDim, kTalkerHeads, n_kv, 1,
                                       k_nb1, k_nb2, k_nb2 * (size_t) n_kv, 0);
        ggml_tensor* qp = ggml_permute(gctx, ggml_reshape_4d(gctx, q, kHeadDim, kTalkerHeads, n_tok, 1), 0, 2, 1, 3);
        ggml_tensor* kp = ggml_permute(gctx, kv, 0, 2, 1, 3);
        ggml_tensor* vp = ggml_permute(gctx, vv, 0, 2, 1, 3);
        ggml_tensor* attn = ggml_flash_attn_ext(gctx, qp, kp, vp, mask, kq_scale, 0.0f, 0.0f);
        attn = ggml_reshape_2d(gctx, attn, kTalkerEmbd, n_tok);
        ggml_tensor* o = ggml_mul_mat(gctx, L.wo, attn);
        x = ggml_add(gctx, x, o);

        ggml_tensor* fn = ggml_mul(gctx, ggml_rms_norm(gctx, x, kRmsEps), L.ffn_norm);
        ggml_tensor* gate = ggml_mul_mat(gctx, L.gate, fn);
        ggml_tensor* up = ggml_mul_mat(gctx, L.up, fn);
        ggml_tensor* act = ggml_mul(gctx, ggml_silu(gctx, gate), up);
        ggml_tensor* down = ggml_mul_mat(gctx, L.down, act);
        x = ggml_add(gctx, x, down);
    }
    ggml_tensor* h = ggml_mul(gctx, ggml_rms_norm(gctx, x, kRmsEps), output_norm);
    ggml_tensor* h_last = ggml_cont(gctx, ggml_view_2d(gctx, h, kTalkerEmbd, 1, h->nb[1],
                                                       (size_t) (n_tok - 1) * h->nb[1]));
    ggml_tensor* logits = ggml_mul_mat(gctx, head_code, h_last);
    ggml_build_forward_expand(gf, logits);

    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        ggml_free(gctx);
        err = "talker: graph alloc failed";
        return false;
    }
    ggml_backend_tensor_set(inp, emb, 0, (size_t) n_tok * kTalkerEmbd * sizeof(float));
    std::vector<int32_t> pos_h((size_t) n_tok);
    std::vector<int64_t> idx_h((size_t) n_tok);
    for (int i = 0; i < n_tok; ++i) {
        pos_h[(size_t) i] = pos_start + i;
        idx_h[(size_t) i] = pos_start + i;
    }
    ggml_backend_tensor_set(pos, pos_h.data(), 0, pos_h.size() * sizeof(int32_t));
    ggml_backend_tensor_set(idxs, idx_h.data(), 0, idx_h.size() * sizeof(int64_t));
    std::vector<ggml_fp16_t> mask_h((size_t) n_kv * (size_t) n_tok);
    const ggml_fp16_t neg_inf = ggml_fp32_to_fp16(-INFINITY);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int qt = 0; qt < n_tok; ++qt) {
        const int qpos = pos_start + qt;
        for (int kt = 0; kt < n_kv; ++kt) {
            mask_h[(size_t) qt * (size_t) n_kv + (size_t) kt] = (kt <= qpos) ? zero : neg_inf;
        }
    }
    ggml_backend_tensor_set(mask, mask_h.data(), 0, mask_h.size() * sizeof(ggml_fp16_t));
    if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(gctx);
        err = "talker: graph compute failed";
        return false;
    }
    ggml_backend_tensor_get(logits, logits_out, 0, (size_t) kAudioVocab * sizeof(float));
    ggml_free(gctx);
    kv_pos = pos_start + n_tok;
    return true;
}

void TtsEngine::Impl::apply_repetition_penalty(std::vector<float>& logits, const std::vector<int32_t>& history,
                                               float penalty, int past_window) {
    if (history.empty() || penalty == 1.0f) return;
    const int start = std::max(0, (int) history.size() - past_window);
    std::vector<int> freq(logits.size(), 0);
    for (int i = start; i < (int) history.size(); ++i) {
        const int tok = history[(size_t) i];
        if (tok >= 0 && tok < (int) logits.size()) ++freq[(size_t) tok];
    }
    for (size_t i = 0; i < logits.size(); ++i) {
        if (freq[i] > 0) {
            const float alpha = std::pow(penalty, (float) freq[i]);
            logits[i] = logits[i] < 0.0f ? logits[i] * alpha : logits[i] / alpha;
        }
    }
}

int TtsEngine::Impl::random_sample(const std::vector<float>& logits, std::mt19937& rng) {
    float mx = logits[0];
    for (float v : logits) mx = std::max(mx, v);
    std::vector<float> probs(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - mx);
        sum += probs[i];
    }
    if (sum <= 0.0) return 0;
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng) * (float) sum;
    float cum = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (r <= cum) return (int) i;
    }
    return (int) probs.size() - 1;
}

int TtsEngine::Impl::nucleus_sample(const std::vector<float>& logits, float top_p, int top_k, int min_keep,
                                    std::mt19937& rng) {
    float mx = logits[0];
    for (float v : logits) mx = std::max(mx, v);
    std::vector<float> probs(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - mx);
        sum += probs[i];
    }
    if (sum <= 0.0) return 0;
    for (float& p : probs) p /= (float) sum;
    std::vector<std::pair<float, int>> sorted;
    sorted.reserve(probs.size());
    for (size_t i = 0; i < probs.size(); ++i) sorted.push_back({probs[i], (int) i});
    std::partial_sort(sorted.begin(), sorted.begin() + std::min<size_t>(sorted.size(), (size_t) std::max(top_k, min_keep)),
                      sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<float> fp;
    std::vector<int> fi;
    float cum = 0.0f;
    for (const auto& p : sorted) {
        if ((int) fp.size() < min_keep) {
            cum += p.first; fp.push_back(p.first); fi.push_back(p.second);
        } else if (cum < top_p && (int) fp.size() < top_k) {
            cum += p.first; fp.push_back(p.first); fi.push_back(p.second);
        } else break;
    }
    float fs = 0.0f;
    for (float p : fp) fs += p;
    if (fs <= 0.0f) return fi.empty() ? 0 : fi.back();
    for (float& p : fp) p /= fs;
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng), c = 0.0f;
    for (size_t i = 0; i < fp.size(); ++i) {
        c += fp[i];
        if (r <= c) return fi[i];
    }
    return fi.back();
}

bool TtsEngine::Impl::sample_token(const std::vector<float>& logits, bool is_audio_bos, bool greedy,
                                   float temperature, float rep_penalty, float top_p, int top_k,
                                   const std::vector<int32_t>& history, std::mt19937& rng, int& out_idx) {
    if (greedy || temperature <= 0.0f) {
        out_idx = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        return true;
    }
    std::vector<float> lg = logits;
    for (float& v : lg) v /= temperature;
    if (!is_audio_bos && !history.empty()) apply_repetition_penalty(lg, history, rep_penalty, 16);
    if (is_audio_bos) out_idx = random_sample(lg, rng);
    else out_idx = nucleus_sample(lg, top_p, top_k, 3, rng);
    if (out_idx < 0 || out_idx >= (int) lg.size()) out_idx = 0;
    return true;
}

bool TtsEngine::Impl::write_wav16(const std::string& path, const std::vector<float>& pcm, int sample_rate) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    auto u16 = [&](uint16_t v) { uint8_t b[2] = {(uint8_t) (v & 0xff), (uint8_t) (v >> 8)}; fwrite(b, 1, 2, f); };
    auto u32 = [&](uint32_t v) { uint8_t b[4] = {(uint8_t) v, (uint8_t) (v >> 8), (uint8_t) (v >> 16), (uint8_t) (v >> 24)}; fwrite(b, 1, 4, f); };
    fwrite("RIFF", 1, 4, f); u32((uint32_t) (36 + pcm.size() * 2)); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); u32(16); u16(1); u16(1); u32((uint32_t) sample_rate);
    u32((uint32_t) (sample_rate * 2)); u16(2); u16(16);
    fwrite("data", 1, 4, f); u32((uint32_t) (pcm.size() * 2));
    for (float s : pcm) {
        if (!std::isfinite(s)) { fclose(f); return false; }
        const float c = std::clamp(s, -1.0f, 1.0f);
        u16((uint16_t) (int16_t) std::lround(c * 32767.0f));
    }
    fclose(f);
    return true;
}

TtsEngine::TtsEngine(const TtsOptions& opt) : impl_(new Impl()) {
    impl_->opt = opt;
    if (!impl_->init_runtime(err_)) { ok_ = false; return; }
    if (!impl_->load_tts_weights(opt.tts_gguf, err_)) { ok_ = false; return; }
    // KV caches (F16, layout [768, n_ctx] per layer)
    ggml_init_params cp{ggml_tensor_overhead() * (size_t) (2 * kTalkerLayers + 4), nullptr, true};
    impl_->cctx = ggml_init(cp);
    if (!impl_->cctx) { err_ = "cannot init cache context"; return; }
    for (int il = 0; il < kTalkerLayers; ++il) {
        ggml_tensor* kc = ggml_new_tensor_2d(impl_->cctx, GGML_TYPE_F16, kTalkerEmbd, kTalkerCtx);
        ggml_tensor* vc = ggml_new_tensor_2d(impl_->cctx, GGML_TYPE_F16, kTalkerEmbd, kTalkerCtx);
        ggml_set_name(kc, ("k_cache." + std::to_string(il)).c_str());
        ggml_set_name(vc, ("v_cache." + std::to_string(il)).c_str());
        impl_->k_cache.push_back(kc);
        impl_->v_cache.push_back(vc);
    }
    impl_->cbuf = ggml_backend_alloc_ctx_tensors(impl_->cctx, impl_->backend);
    if (!impl_->cbuf) { err_ = "cannot allocate KV cache"; return; }
    if (!impl_->load_projector(opt.tts_gguf, opt.projector_gguf, err_)) { return; }
    if (!impl_->init_token2wav(err_)) { return; }
    ok_ = true;
}

TtsEngine::~TtsEngine() {
    if (!impl_) return;
    impl_->t2w_session.reset();
    impl_->t2w_weights.reset();
    if (impl_->tts_file) fclose(impl_->tts_file);
    if (impl_->sched) ggml_backend_sched_free(impl_->sched);
    if (impl_->cbuf) ggml_backend_buffer_free(impl_->cbuf);
    if (impl_->cctx) ggml_free(impl_->cctx);
    if (impl_->pbuf) ggml_backend_buffer_free(impl_->pbuf);
    if (impl_->pctx) ggml_free(impl_->pctx);
    if (impl_->wbuf) ggml_backend_buffer_free(impl_->wbuf);
    if (impl_->wctx) ggml_free(impl_->wctx);
    if (impl_->backend && impl_->backend != impl_->backend_cpu) ggml_backend_free(impl_->backend);
    if (impl_->backend_cpu) ggml_backend_free(impl_->backend_cpu);
}

bool TtsEngine::synthesize(const std::vector<int32_t>& text_ids, const std::vector<float>& hidden_states,
                           int llm_n_embd, const std::string& out_wav, uint64_t seed, TtsResult& res,
                           std::string& err) {
    if (!ok_) { err = err_.empty() ? "TTS engine not initialized" : err_; return false; }
    Impl& I = *impl_;
    const int n_text = (int) text_ids.size();
    if (n_text <= 0 || hidden_states.size() != (size_t) n_text * (size_t) llm_n_embd) {
        err = "bad text/hidden input";
        return false;
    }
    if (llm_n_embd != kLlmEmbd) { err = "llm hidden width mismatch"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> projected;
    if (!I.run_projector(hidden_states, n_text, projected, err)) return false;

    // condition = emb_text(tok) + normalize(projected) for each text token, then <|tts_bos|>
    std::vector<float> cond((size_t) n_text * kTtsEmbd);
    std::vector<float> embtk(kTtsEmbd);
    for (int i = 0; i < n_text; ++i) {
        float* c = cond.data() + (size_t) i * kTtsEmbd;
        if (!I.load_emb_text_row(text_ids[(size_t) i], c)) {
            err = "emb_text lookup failed for token " + std::to_string(text_ids[(size_t) i]);
            return false;
        }
        const float* p = projected.data() + (size_t) i * kTtsEmbd;
        double sq = 0.0;
        for (int j = 0; j < kTtsEmbd; ++j) sq += (double) p[j] * (double) p[j];
        const float inv = 1.0f / std::sqrt((float) sq + 1e-8f);
        for (int j = 0; j < kTtsEmbd; ++j) c[j] += p[j] * inv;
    }
    if (!I.load_emb_text_row(kTtsAudioBos, embtk.data())) { err = "emb_text lookup failed for audio_bos"; return false; }
    const size_t cond_rows = cond.size() / kTtsEmbd;
    cond.insert(cond.end(), embtk.begin(), embtk.end());

    I.kv_pos = 0;
    std::vector<float> logits(kAudioVocab);
    const auto t_talk0 = std::chrono::steady_clock::now();
    if (!I.run_talker(cond.data(), (int) cond_rows, 0, logits.data(), err)) return false;

    std::mt19937 rng((uint32_t) seed);
    std::vector<int32_t> all_gen;   // relative audio token ids (no EOS)
    std::vector<int32_t> out_tokens;
    std::vector<float> audio_emb(kTtsEmbd);
    bool phase2 = false;
    bool got_eos = false;
    int max_new = std::max(1, I.opt.max_audio_tokens);
    int generated_phase1 = 0;
    int generated_phase2 = 0;
    for (int iter = 0; iter < max_new * 2; ++iter) {
        const bool is_phase1 = !phase2;
        const bool is_audio_bos = is_phase1 && (iter == 0);
        int rel = 0;
        if (!I.sample_token(logits, is_audio_bos, I.opt.greedy, I.opt.temperature, I.opt.repetition_penalty,
                            I.opt.top_p, I.opt.top_k, all_gen, rng, rel)) {
            err = "TTS sampling failed";
            return false;
        }
        const bool is_eos = rel == kAudioEos;
        if (is_eos) {
            if (is_phase1) {
                phase2 = true;
                // inject <|tts_eos|> + <|tts_bos|> (phase 2 of simplex generation)
                std::vector<float> inject(2 * kTtsEmbd);
                if (!I.load_emb_text_row(kTtsTextEos, inject.data()) ||
                    !I.load_emb_text_row(kTtsAudioBos, inject.data() + kTtsEmbd)) {
                    err = "emb_text lookup failed for phase2 special tokens";
                    return false;
                }
                if (!I.run_talker(inject.data(), 2, I.kv_pos, logits.data(), err)) return false;
                continue;
            }
            got_eos = true;
            break;
        }
        if (is_phase1) {
            if (generated_phase1 >= max_new) break;
            ++generated_phase1;
        } else {
            if (generated_phase2 >= max_new) break;
            ++generated_phase2;
        }
        all_gen.push_back(rel);
        out_tokens.push_back(rel);
        if (out_tokens.size() > (size_t) max_new * 2 + 8) break;
        if (!I.load_emb_code_row(rel, audio_emb.data())) {
            err = "emb_code lookup failed for " + std::to_string(rel);
            return false;
        }
        if (!I.run_talker(audio_emb.data(), 1, I.kv_pos, logits.data(), err)) return false;
    }
    (void) got_eos;
    const auto t_talk1 = std::chrono::steady_clock::now();
    if (out_tokens.empty()) { err = "TTS generated no audio tokens"; return false; }

    // Token2Wav (O5)
    const auto t2w0 = std::chrono::steady_clock::now();
    if (!I.t2w_session) { err = "token2wav session missing"; return false; }
    if (!I.t2w_session->begin_turn()) { err = "token2wav begin_turn failed"; return false; }
    std::vector<float> pcm;
    if (!I.t2w_session->feed_unit(out_tokens, false, true, pcm)) {
        err = "token2wav feed_unit failed";
        return false;
    }
    if (pcm.empty()) { err = "token2wav produced no audio"; return false; }
    if (!I.write_wav16(out_wav, pcm, 24000)) { err = "cannot write " + out_wav; return false; }
    const auto t2w1 = std::chrono::steady_clock::now();
    res.n_text_tokens = n_text;
    res.n_audio_tokens = (int) out_tokens.size();
    res.n_samples = (int) pcm.size();
    res.talker_ms = std::chrono::duration<double, std::milli>(t_talk1 - t_talk0).count();
    res.t2w_ms = std::chrono::duration<double, std::milli>(t2w1 - t2w0).count();
    (void) t0;
    return true;
}

bool TtsEngine::stream_begin(bool duplex, uint64_t seed, std::string& err) {
    err.clear();
    if (!ok_) { err = err_.empty() ? "TTS engine not initialized" : err_; return false; }
    Impl& I = *impl_;
    I.kv_pos = 0;
    I.stream_active = true;
    I.stream_duplex = duplex;
    I.stream_first_token = true;
    I.stream_seed = seed;
    I.stream_rng.seed((uint32_t) seed);
    I.stream_all_gen.clear();
    if (!I.t2w_session) { err = "token2wav session missing"; return false; }
    if (!I.t2w_session->begin_turn()) { err = "token2wav begin_turn failed"; return false; }
    return true;
}

void TtsEngine::stream_abort() {
    if (!impl_) return;
    Impl& I = *impl_;
    I.stream_active = false;
    I.kv_pos = 0;
    I.stream_all_gen.clear();
    I.stream_first_token = true;
    if (I.t2w_session) I.t2w_session->begin_turn();
}

bool TtsEngine::stream_chunk(const std::vector<int32_t>& text_ids, const std::vector<float>& hidden_states,
                             int llm_n_embd, bool end_of_turn, std::vector<float>& pcm_out,
                             TtsStreamChunk& res, std::string& err,
                             const std::function<void(const float*, int64_t)>& on_pcm) {
    err.clear();
    pcm_out.clear();
    res = TtsStreamChunk{};
    if (!ok_) { err = err_.empty() ? "TTS engine not initialized" : err_; return false; }
    Impl& I = *impl_;
    if (!I.stream_active) { err = "TTS stream not started"; return false; }
    if (llm_n_embd != kLlmEmbd) { err = "llm hidden width mismatch"; return false; }
    const int n_text = (int) text_ids.size();
    if (hidden_states.size() != (size_t) n_text * (size_t) llm_n_embd) {
        err = "bad text/hidden input";
        return false;
    }
    if (!I.t2w_session) { err = "token2wav session missing"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const bool duplex = I.stream_duplex;

    std::vector<float> projected;
    if (n_text > 0) {
        if (!I.run_projector(hidden_states, n_text, projected, err)) return false;
    }
    std::vector<float> cond;
    cond.reserve((size_t) (n_text + 3) * kTtsEmbd);
    std::vector<float> row(kTtsEmbd);
    for (int i = 0; i < n_text; ++i) {
        if (!I.load_emb_text_row(text_ids[(size_t) i], row.data())) {
            err = "emb_text lookup failed for token " + std::to_string(text_ids[(size_t) i]);
            return false;
        }
        const float* p = projected.data() + (size_t) i * kTtsEmbd;
        double sq = 0.0;
        for (int j = 0; j < kTtsEmbd; ++j) sq += (double) p[j] * (double) p[j];
        const float inv = 1.0f / std::sqrt((float) sq + 1e-8f);
        for (int j = 0; j < kTtsEmbd; ++j) row[(size_t) j] += p[j] * inv;
        cond.insert(cond.end(), row.begin(), row.end());
    }
    if (duplex && end_of_turn) {
        if (!I.load_emb_text_row(kTtsTextEos, row.data())) { err = "emb_text lookup failed for tts_eos"; return false; }
        cond.insert(cond.end(), row.begin(), row.end());
    }
    if (!I.load_emb_text_row(kTtsAudioBos, row.data())) { err = "emb_text lookup failed for audio_bos"; return false; }
    cond.insert(cond.end(), row.begin(), row.end());
    const int cond_rows = (int) (cond.size() / kTtsEmbd);
    // Long turns: the talker KV cache is bounded (kTalkerCtx).  Reset the talker (and Token2Wav turn)
    // before overflowing instead of failing the chunk; the next chunk starts a fresh streaming context.
    if (I.kv_pos + cond_rows + 32 > kTalkerCtx) {
        std::fprintf(stderr, "tts_engine: talker KV full (kv_pos=%d cond=%d), resetting stream\n", I.kv_pos, cond_rows);
        I.kv_pos = 0;
        I.stream_all_gen.clear();
        I.stream_first_token = true;
        if (I.t2w_session) I.t2w_session->begin_turn();
    }
    const int pos0 = I.kv_pos;
    std::vector<float> logits(kAudioVocab);
    if (!I.run_talker(cond.data(), cond_rows, pos0, logits.data(), err)) return false;

    std::vector<float> emb_audio(kTtsEmbd);
    auto emit_audio_token = [&](int32_t rel) -> bool {
        I.stream_all_gen.push_back(rel);
        res.n_audio_tokens += 1;
        if (!I.load_emb_code_row(rel, emb_audio.data())) {
            err = "emb_code lookup failed for " + std::to_string(rel);
            return false;
        }
        if (!I.run_talker(emb_audio.data(), 1, I.kv_pos, logits.data(), err)) return false;
        std::vector<float> chunk;
        if (!I.t2w_session->feed_unit(std::vector<int32_t>{rel}, false, false, chunk)) {
            err = "token2wav feed_unit failed";
            return false;
        }
        pcm_out.insert(pcm_out.end(), chunk.begin(), chunk.end());
        if (on_pcm && !chunk.empty()) on_pcm(chunk.data(), (int64_t) chunk.size());
        return true;
    };
    auto finish_t2w = [&]() -> bool {
        std::vector<float> chunk;
        if (!I.t2w_session->feed_unit(std::vector<int32_t>{}, false, true, chunk)) {
            err = "token2wav finalize failed";
            return false;
        }
        pcm_out.insert(pcm_out.end(), chunk.begin(), chunk.end());
        if (on_pcm && !chunk.empty()) on_pcm(chunk.data(), (int64_t) chunk.size());
        return true;
    };

    if (duplex) {
        const int max_new = 26;
        const bool is_turn_start = (pos0 == 0);
        const int min_new = (end_of_turn || is_turn_start) ? 0 : max_new;
        std::vector<float> lg;
        for (int t = 0; t < max_new; ++t) {
            lg = logits;
            if (t < min_new) lg[(size_t) kAudioEos] = -std::numeric_limits<float>::infinity();
            int rel = 0;
            const bool is_bos = I.stream_first_token && t == 0;
            if (!Impl::sample_token(lg, is_bos, I.opt.greedy, I.opt.temperature, I.opt.repetition_penalty,
                                    I.opt.top_p, I.opt.top_k, I.stream_all_gen, I.stream_rng, rel)) {
                err = "TTS sampling failed";
                return false;
            }
            if (rel == kAudioEos) break;
            I.stream_first_token = false;
            if (!emit_audio_token(rel)) return false;
        }
        if (end_of_turn) {
            if (!finish_t2w()) return false;
            I.stream_active = false;
        }
    } else {
        // simplex chunk: phase 1 until audio EOS; the final chunk then injects text_eos + audio_bos (phase 2)
        const bool is_final = end_of_turn;
        bool phase2 = false;
        int phase1_n = 0, phase2_n = 0;
        const int max_new = std::max(1, I.opt.max_audio_tokens);
        std::vector<float> lg;
        for (int t = 0; t < 2; ++t) {
            // phase1 (t=0) then optionally phase2 (t=1, only for is_final)
            if (t == 1) {
                if (!is_final) break;
                phase2 = true;
                std::vector<float> inject(2 * kTtsEmbd);
                if (!I.load_emb_text_row(kTtsTextEos, inject.data()) ||
                    !I.load_emb_text_row(kTtsAudioBos, inject.data() + kTtsEmbd)) {
                    err = "emb_text lookup failed for phase2 special tokens";
                    return false;
                }
                if (!I.run_talker(inject.data(), 2, I.kv_pos, logits.data(), err)) return false;
            }
            for (int iter = 0; iter < max_new; ++iter) {
                lg = logits;
                int rel = 0;
                const bool is_bos = !phase2 && I.stream_first_token && iter == 0;
                if (!Impl::sample_token(lg, is_bos, I.opt.greedy, I.opt.temperature, I.opt.repetition_penalty,
                                        I.opt.top_p, I.opt.top_k, I.stream_all_gen, I.stream_rng, rel)) {
                    err = "TTS sampling failed";
                    return false;
                }
                if (rel == kAudioEos) break;
                I.stream_first_token = false;
                if (!emit_audio_token(rel)) return false;
                if (phase2) ++phase2_n; else ++phase1_n;
            }
        }
        if (is_final) {
            if (!finish_t2w()) return false;
            I.stream_active = false;
        }
    }
    res.n_text_tokens = n_text;
    res.n_samples = (int) pcm_out.size();
    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::minicpmo::plugin
