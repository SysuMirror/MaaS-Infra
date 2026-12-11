// src/program/serve/engine/ipc_emit.cpp - Batched token IPC framing implementation.
// [SSE Stage 3/4 2026-12-10]
#include "strata/program/serve/engine/ipc_emit.hpp"

#include <cstdlib>

namespace strata::program::serve::engine {

bool ipc_batch_tokens_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IPC_BATCH_TOKENS");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

void emit_batch_tokens(int slot, const int32_t* toks, size_t n, std::FILE* out, bool force_batch) {
    if (toks == nullptr || n == 0 || out == nullptr) return;
    if ((force_batch || ipc_batch_tokens_enabled()) && n > 1) {
        std::fprintf(out, "TB %d ", slot);
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) std::fputc(',', out);
            std::fprintf(out, "%d", (int) toks[i]);
        }
        std::fputc('\n', out);
        return;
    }
    for (size_t i = 0; i < n; ++i)
        std::fprintf(out, "BT %d %d\n", slot, (int) toks[i]);
}

void emit_solo_tokens(const int32_t* toks, size_t n, std::FILE* out, bool force_batch) {
    if (toks == nullptr || n == 0 || out == nullptr) return;
    if ((force_batch || ipc_batch_tokens_enabled()) && n > 1) {
        std::fputs("TT ", out);
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) std::fputc(',', out);
            std::fprintf(out, "%d", (int) toks[i]);
        }
        std::fputc('\n', out);
        return;
    }
    for (size_t i = 0; i < n; ++i)
        std::fprintf(out, "T %d\n", (int) toks[i]);
}

}  // namespace strata::program::serve::engine
