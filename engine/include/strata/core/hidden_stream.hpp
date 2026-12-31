// include/strata/core/hidden_stream.hpp - trunk hidden-state stream for speech/TTS-style modality plugins.
//
// The engine's serve protocol can export the normed hidden states of the last prompt cell and every generated
// token that gets fed back (the model cannot produce a hidden for its final un-fed token, matching the
// reference). One file per request, little-endian:
//
//   int32 magic = 'HID1' (0x31444948), int32 version = 1, int32 n_embd
//   repeated: int32 token_id, then n_embd x float32 normed hidden
//
// A speech plugin (e.g. MiniCPM-o 5.5 TTS) consumes this stream directly; the engine core stays agnostic to
// what a TTS projector does with it.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

inline constexpr int32_t kHiddenMagic = 0x31444948;   // "HID1"
inline constexpr int32_t kHiddenVersion = 1;

struct HiddenRecord {
    int32_t token = 0;
    std::vector<float> hidden;
};

class HiddenStreamWriter {
public:
    HiddenStreamWriter() = default;
    ~HiddenStreamWriter() { close(); }
    HiddenStreamWriter(const HiddenStreamWriter&) = delete;
    HiddenStreamWriter& operator=(const HiddenStreamWriter&) = delete;

    bool open(const std::string& path, int32_t n_embd) {
        close();
        err_.clear();
        n_embd_ = n_embd;
        count_ = 0;
        if (n_embd <= 0) { err_ = "n_embd must be positive"; return false; }
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) { err_ = "cannot open " + path; return false; }
        const int32_t hdr[3] = {kHiddenMagic, kHiddenVersion, n_embd};
        if (std::fwrite(hdr, sizeof(int32_t), 3, f_) != 3) { err_ = "short hidden stream header"; close(); return false; }
        return true;
    }

    bool append(int32_t token, const float* hidden, size_t n) {
        if (!f_) { err_ = "hidden stream is not open"; return false; }
        if ((int32_t) n != n_embd_) { err_ = "hidden length mismatch"; return false; }
        if (std::fwrite(&token, sizeof(int32_t), 1, f_) != 1 ||
            std::fwrite(hidden, sizeof(float), n, f_) != n) {
            err_ = "short hidden stream write";
            return false;
        }
        std::fflush(f_);   // incremental consumers (streaming TTS) tail the file while generation runs
        ++count_;
        return true;
    }
    bool append(int32_t token, const std::vector<float>& hidden) {
        return append(token, hidden.data(), hidden.size());
    }

    void close() {
        if (f_) { std::fclose(f_); f_ = nullptr; }
    }
    bool is_open() const { return f_ != nullptr; }
    bool ok() const { return err_.empty(); }
    const std::string& error() const { return err_; }
    size_t count() const { return count_; }

private:
    std::FILE* f_ = nullptr;
    int32_t n_embd_ = 0;
    size_t count_ = 0;
    std::string err_;
};

inline bool read_hidden_stream(const std::string& path, int32_t& n_embd, std::vector<HiddenRecord>& out,
                               std::string& err) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    int32_t hdr[3];
    if (std::fread(hdr, sizeof(int32_t), 3, f) != 3 || hdr[0] != kHiddenMagic) {
        std::fclose(f);
        err = "bad hidden stream header";
        return false;
    }
    if (hdr[1] != kHiddenVersion || hdr[2] <= 0) {
        std::fclose(f);
        err = "unsupported hidden stream version / width";
        return false;
    }
    n_embd = hdr[2];
    while (true) {
        int32_t tok = 0;
        const size_t got = std::fread(&tok, sizeof(int32_t), 1, f);
        if (got == 0) break;
        if (got != 1) { std::fclose(f); err = "short hidden stream record"; return false; }
        HiddenRecord r;
        r.token = tok;
        r.hidden.resize((size_t) n_embd);
        if (std::fread(r.hidden.data(), sizeof(float), r.hidden.size(), f) != r.hidden.size()) {
            std::fclose(f);
            err = "short hidden stream payload";
            return false;
        }
        out.push_back(std::move(r));
    }
    std::fclose(f);
    return true;
}

}  // namespace strata::core
