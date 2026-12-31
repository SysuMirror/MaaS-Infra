// omni_plugin.cpp - vision / audio modality encoders for MiniCPM-o 5.5 producing MME1 streams.
#include "omni_plugin.h"
#include "mme1.h"
#include "vision.h"
#include "audition.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

// Provided by vision.cpp (declared in llama-omni's omni.h, which we do not vendor).
void vision_set_max_slice_nums(struct vision_ctx* ctx_vision, int max_slice_nums);

namespace strata::minicpmo::plugin {
namespace {

bool read_file_bytes(const std::string& path, std::vector<unsigned char>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open " + path; return false; }
    const std::streamoff sz = f.tellg();
    if (sz < 0) { err = "cannot size " + path; return false; }
    f.seekg(0, std::ios::beg);
    out.resize((size_t) sz);
    if (sz > 0 && !f.read((char*) out.data(), sz)) { err = "short read on " + path; return false; }
    return true;
}

std::pair<int, int> llm_grid(int n_tokens, int grid_h, int grid_w) {
    if (n_tokens <= 0 || grid_h <= 0 || grid_w <= 0) return {0, 0};
    int vit_total = grid_h * grid_w;
    if (vit_total == n_tokens) return {grid_h, grid_w};
    if (vit_total < n_tokens) return {0, 0};
    int factor = (int) std::llround(std::sqrt((double) vit_total / n_tokens));
    if (factor > 0 && grid_h % factor == 0 && grid_w % factor == 0) {
        int h = grid_h / factor, w = grid_w / factor;
        if (h * w == n_tokens) return {h, w};
    }
    double ratio = (double) grid_h / grid_w;
    int width = std::max(1, (int) std::lround(std::sqrt(n_tokens / ratio)));
    int height = n_tokens / width;
    if (height * width == n_tokens && height > 0) return {height, width};
    return {0, 0};
}

}  // namespace

VisionEncoder::VisionEncoder(const std::string& mmproj, bool use_gpu, int threads, int verbosity)
    : threads_(threads > 0 ? threads : 4) {
    // The vendored ggml-cuda has no llama-omni device-preprocess kernels: keep preprocessing on the CPU.
    setenv("OMNI_VISION_PREPROCESS", "cpu", 1);
    vision_context_params vp;
    vp.use_gpu = use_gpu;
    vp.verbosity = (enum ggml_log_level) verbosity;
    vp.coreml_model_path = nullptr;
    ctx_ = vision_init(mmproj.c_str(), vp);
    if (!ctx_) {
        err_ = "vision_init failed for " + mmproj;
        return;
    }
    n_embd_ = vision_n_mmproj_embd(ctx_);
}

VisionEncoder::~VisionEncoder() {
    if (ctx_) vision_free(ctx_);
}

int VisionEncoder::n_embd() const { return n_embd_; }

bool VisionEncoder::encode_to_mme1(const std::string& image_path, const std::string& out_path,
                                   int max_slices, EncodeResult& res, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!ctx_) { err = err_.empty() ? "vision encoder not initialized" : err_; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<unsigned char> bytes;
    if (!read_file_bytes(image_path, bytes, err)) return false;
    vision_image_u8* img = vision_image_u8_init();
    if (!img) { err = "vision_image_u8_init failed"; return false; }
    if (!vision_image_load_from_bytes(bytes.data(), bytes.size(), img)) {
        vision_image_u8_free(img);
        err = "cannot decode image " + image_path;
        return false;
    }
    if (max_slices >= 1) vision_set_max_slice_nums(ctx_, max_slices);
    std::vector<std::vector<float>> chunks;
    vision_image_plan plan;
    const bool enc = vision_image_packed_encode(ctx_, threads_, img, chunks, &plan);
    vision_image_u8_free(img);
    if (!enc) { err = "vision_image_packed_encode failed for " + image_path; return false; }
    if (chunks.empty() || chunks.size() != plan.chunks.size()) {
        err = "vision encoder returned inconsistent chunk count";
        return false;
    }
    const int n_chunks = (int) chunks.size();
    const int ne = n_embd_;
    std::vector<std::pair<int, int>> grids(n_chunks);
    int total_tokens = 0;
    for (int i = 0; i < n_chunks; ++i) {
        const auto& c = plan.chunks[(size_t) i];
        const int n = (int) (chunks[(size_t) i].size() / (size_t) ne);
        if (n <= 0 || n != c.tokens_out || (size_t) n * (size_t) ne != chunks[(size_t) i].size()) {
            err = "vision chunk token count mismatch";
            return false;
        }
        total_tokens += n;
        int gh = c.patch_y / 4, gw = c.patch_x / 4;
        if (gh * gw != n || (c.patch_y % 4) || (c.patch_x % 4)) grids[(size_t) i] = llm_grid(n, c.ny, c.nx);
        else grids[(size_t) i] = {gh, gw};
        if (grids[(size_t) i].first * grids[(size_t) i].second != n) {
            err = "cannot determine image token grid";
            return false;
        }
    }
    const int rows = n_chunks > 1 ? plan.grid_y : 0;
    const int cols = n_chunks > 1 ? plan.grid_x : 0;
    int canvas_h, canvas_w;
    if (n_chunks > 1 && rows > 0 && cols > 0) {
        canvas_h = rows * grids[1].first;
        canvas_w = cols * grids[1].second;
    } else {
        canvas_h = std::max(grids[0].first, 1);
        canvas_w = std::max(grids[0].second, 1);
    }
    const std::string tmp = out_path + ".tmp";
    FILE* out = std::fopen(tmp.c_str(), "wb");
    if (!out) { err = "cannot write " + out_path; return false; }
    bool ok = true;
    for (int i = 0; i < n_chunks && ok; ++i) {
        const auto& c = plan.chunks[(size_t) i];
        const int n = (int) (chunks[(size_t) i].size() / (size_t) ne);
        const int gh = grids[(size_t) i].first, gw = grids[(size_t) i].second;
        int h_off = 0, w_off = 0;
        int flags = (i == 0) ? 1 : 2;
        if (i == 0 && n_chunks > 1) flags |= 4;
        if (i > 0 && rows > 0 && cols > 0) {
            const int k = i - 1;
            h_off = (k / cols) * grids[1].first;
            w_off = (k % cols) * grids[1].second;
        }
        if (!write_mme1_record(out, 1, n, ne, 0, gh, gw, canvas_h, canvas_w, h_off, w_off, flags,
                               chunks[(size_t) i].data())) {
            err = "write failed " + out_path;
            ok = false;
        }
        (void) c;
    }
    std::fclose(out);
    if (!ok) { std::remove(tmp.c_str()); return false; }
    if (std::rename(tmp.c_str(), out_path.c_str()) != 0) {
        std::remove(tmp.c_str());
        err = "rename failed " + out_path;
        return false;
    }
    res.n_chunks = n_chunks;
    res.n_tokens = total_tokens;
    res.n_embd = ne;
    res.grid_h = grids[0].first;
    res.grid_w = grids[0].second;
    res.canvas_h = canvas_h;
    res.canvas_w = canvas_w;
    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

AudioEncoder::AudioEncoder(const std::string& audio_gguf, bool use_gpu, int threads, int verbosity)
    : threads_(threads > 0 ? threads : 4) {
    audition_context_params ap;
    ap.use_gpu = use_gpu;
    ap.verbosity = (enum ggml_log_level) verbosity;
    ctx_ = audition_init(audio_gguf.c_str(), ap);
    if (!ctx_) {
        err_ = "audition_init failed for " + audio_gguf;
        return;
    }
    n_embd_ = audition_n_mmproj_embd(ctx_);
}

AudioEncoder::~AudioEncoder() {
    if (ctx_) audition_free(ctx_);
}

bool AudioEncoder::encode_to_mme1(const std::string& wav_path, const std::string& out_path,
                                  EncodeResult& res, std::string& err) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!ctx_) { err = err_.empty() ? "audio encoder not initialized" : err_; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<unsigned char> bytes;
    bool ok = read_file_bytes(wav_path, bytes, err);
    int n_tokens = 0;
    std::vector<float> emb;
    if (ok) {
        std::vector<float> pcm;
        const bool decoded = audition_decode_audio(bytes.data(), bytes.size(), pcm);
        // long-form audio (>30 s): use the chunked offline encoder (the short preprocess path keeps only
        // the first mel window for >30 s clips)
        if (decoded && pcm.size() > (size_t) 30 * 16000) {
            const int total = audition_offline_encode_chunked(ctx_, threads_, pcm.data(), pcm.size(), emb);
            if (total > 0 && (size_t) total * (size_t) n_embd_ == emb.size()) {
                n_tokens = total;
            } else {
                ok = false;
                err = "audition_offline_encode_chunked failed";
            }
        } else {
            audition_audio_u8* audio = audition_audio_u8_init();
            if (!audio) { err = "audition_audio_u8_init failed"; return false; }
            audio->buf = std::move(bytes);
            audition_audio_f32* mel = nullptr;
            if (ok) ok = audition_audio_preprocess(ctx_, audio, &mel);
            if (!ok) err = err.empty() ? "audio preprocess failed" : err;
            if (ok) {
                n_tokens = audition_n_output_tokens(ctx_, mel);
                if (n_tokens <= 0) { ok = false; err = "audio encoder produced no tokens"; }
            }
            if (ok) {
                emb.resize((size_t) n_tokens * (size_t) n_embd_);
                if (!audition_audio_encode(ctx_, threads_, mel, emb.data())) {
                    ok = false;
                    err = "audition_audio_encode failed";
                }
            }
            if (mel) audition_audio_f32_free(mel);
            audition_audio_u8_free(audio);
        }
    }
    if (!ok) return false;
    const std::string tmp = out_path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { err = "cannot write " + out_path; return false; }
    ok = write_mme1_record(f, 2, n_tokens, n_embd_, 0, 0, 0, 0, 0, 0, 0, 0, emb.data());
    std::fclose(f);
    if (!ok) { std::remove(tmp.c_str()); err = "write failed " + out_path; return false; }
    if (std::rename(tmp.c_str(), out_path.c_str()) != 0) {
        std::remove(tmp.c_str());
        err = "rename failed " + out_path;
        return false;
    }
    res.n_chunks = 1;
    res.n_tokens = n_tokens;
    res.n_embd = n_embd_;
    res.grid_h = res.grid_w = res.canvas_h = res.canvas_w = 0;
    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::minicpmo::plugin
