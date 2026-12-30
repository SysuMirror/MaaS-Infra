// omni_plugin.h - MiniCPM-o 5.5 modality plugin workers (vision/audio encoder -> MME1; TTS later).
// These are modality adapters only: text/multimodal inference stays in the Strata qwen35 engine.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

struct vision_ctx;
struct audition_ctx;

namespace strata::minicpmo::plugin {

struct EncodeResult {
    int n_chunks = 0;
    int n_tokens = 0;      // total encoded embedding rows (sum over chunks)
    int n_embd = 0;
    int grid_h = 0;        // overview / single tile token grid
    int grid_w = 0;
    int canvas_h = 0;
    int canvas_w = 0;
    double ms = 0.0;
};

class VisionEncoder {
public:
    VisionEncoder(const std::string& mmproj, bool use_gpu, int threads, int verbosity = 2);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    bool ok() const { return ctx_ != nullptr; }
    const std::string& error() const { return err_; }
    int n_embd() const;

    // Encodes one image into MME1 records (overview + slices, canvas metadata).
    bool encode_to_mme1(const std::string& image_path, const std::string& out_path,
                        int max_slices, EncodeResult& res, std::string& err);

private:
    ::vision_ctx* ctx_ = nullptr;
    std::mutex mu_;
    int threads_ = 4;
    int n_embd_ = 0;
    std::string err_;
};

class AudioEncoder {
public:
    AudioEncoder(const std::string& audio_gguf, bool use_gpu, int threads, int verbosity = 2);
    ~AudioEncoder();
    AudioEncoder(const AudioEncoder&) = delete;
    AudioEncoder& operator=(const AudioEncoder&) = delete;

    bool ok() const { return ctx_ != nullptr; }
    const std::string& error() const { return err_; }
    int n_embd() const { return n_embd_; }

    bool encode_to_mme1(const std::string& wav_path, const std::string& out_path,
                        EncodeResult& res, std::string& err);

private:
    ::audition_ctx* ctx_ = nullptr;
    std::mutex mu_;
    int threads_ = 4;
    int n_embd_ = 0;
    std::string err_;
};

}  // namespace strata::minicpmo::plugin
