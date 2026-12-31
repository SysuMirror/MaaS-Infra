// mme1.h - writer for the generic multimodal embedding stream (MME1) consumed by Strata's prompt planner.
#pragma once
#include <cstdint>
#include <cstdio>

namespace strata::minicpmo::plugin {

inline bool write_mme1_record(FILE* f, int32_t kind, int32_t n_tokens, int32_t n_embd, int32_t group,
                              int32_t grid_h, int32_t grid_w, int32_t canvas_h, int32_t canvas_w,
                              int32_t h_off, int32_t w_off, int32_t flags, const float* data) {
    if (!f || !data || n_tokens < 1 || n_embd < 1) return false;
    const int32_t hdr[16] = {0x31454D4D, 1, kind, n_tokens, n_embd, group,
                             grid_h, grid_w, canvas_h, canvas_w, h_off, w_off, flags, 0, 0, 0};
    if (std::fwrite(hdr, sizeof(int32_t), 16, f) != 16) return false;
    const size_t count = (size_t) n_tokens * (size_t) n_embd;
    return std::fwrite(data, sizeof(float), count, f) == count;
}

}  // namespace strata::minicpmo::plugin
