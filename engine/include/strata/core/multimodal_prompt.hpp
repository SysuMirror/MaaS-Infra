// include/strata/core/multimodal_prompt.hpp - model-agnostic prompt planning for modality embeddings.
//
// The engine core knows one thing about multimodal input: a prompt is a flat list of cells; a planner maps some
// cells to rows of an encoder-produced embedding buffer, gives every cell its RoPE position stream(s), and reports
// the position delta for decoded text after the prompt plus the cache spans of every media chunk.
//
// Two on-disk embedding streams are read here (header-only, no GPU, no ggml):
//
//   * SVE1 (legacy, strata-vision): int32 'SVE1', n, nx, ny, n_embd, then n*n_embd floats. One record = one image
//     tile; the default placeholder planner lays it over a run of <|image_pad|> cells (Qwen3.8 / Qwen3.6 style).
//   * MME1 (generic, multimodal plugin encoders): a 16 x int32 header (magic 'MME1', version 1, kind, n_tokens,
//     n_embd, group, grid_h, grid_w, canvas_h, canvas_w, h_off, w_off, flags, reserved[3]) followed by
//     n_tokens*n_embd floats. Canvas / group metadata lets a model plugin (e.g. MiniCPM-o 5.5) build canvas
//     M-RoPE positions and audio/image embedding spans without putting model details in the core.
//
// PromptPlan::pos is laid out [cell][n_streams], streams ordered exactly as the engine's interleaved M-RoPE
// consumes them (pair p reads stream p % 3; text has all streams equal). For MiniCPM-o's qwen35moe canvas this is
// [canvas T, H, W]; note that this differs from llama.cpp's 4-slot layout only because the engine's qwen35 kernel
// takes the three section streams directly (equivalent to llama.cpp's section_order = "zyxt").
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

enum class MediaKind : int32_t { Image = 1, Audio = 2 };

enum MediaFlag : uint32_t {
    kMediaThumbnail = 1u << 0,  // image overview / thumbnail tile
    kMediaSlice     = 1u << 1,  // image slice tile
    kMediaHasSlices = 1u << 2,  // record belongs to an image group with slices
    kMediaDuplexUnit = 1u << 3, // audio embeddings placed directly after <unit>/slot markers (no <|audio_start|> markers)
};

/// One encoder-produced chunk: rows are contiguous in MediaInput::rows at row_offset.
struct MediaRecord {
    MediaKind kind = MediaKind::Image;
    int32_t n_tokens = 0;
    int32_t n_embd = 0;
    int32_t group = 0;        // chunks of one image/audio group share this id
    int32_t grid_h = 0;       // token grid of this tile (images); 0 for audio
    int32_t grid_w = 0;
    int32_t canvas_h = 0;     // token grid of the whole image canvas (images)
    int32_t canvas_w = 0;
    int32_t h_off = 0;        // tile origin in the canvas (slices)
    int32_t w_off = 0;
    uint32_t flags = 0;
    int64_t row_offset = 0;   // row index into MediaInput::rows
};

struct MediaInput {
    std::vector<float> rows;
    std::vector<MediaRecord> recs;
};

struct PromptPlan {
    int64_t n_cells = 0;
    int32_t n_streams = 3;            // RoPE streams per cell (engine order: pair p reads stream p % 3)
    std::vector<float> rows;          // embedding buffer the cell_row indices refer to
    std::vector<int32_t> cell_row;    // [n_cells] embedding row, or -1 (text / marker cell)
    std::vector<int32_t> pos;         // [n_cells][n_streams]
    int32_t delta = 0;                // decoded text after the prompt: rotary position = cell + delta
    struct Chunk {
        int64_t cell = 0;
        int64_t n = 0;
        uint64_t hash = 0;
    };
    std::vector<Chunk> chunks;        // every media chunk's prompt span and cache hash
};

inline uint64_t fnv1a64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/// Reads a media embedding stream (SVE1 or MME1, records may be mixed only if a planner accepts them).
inline bool read_media_records(const std::string& path, int64_t n_embd, MediaInput& out, std::string& err) {
    out = MediaInput{};
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    while (true) {
        int32_t hdr[16];
        const size_t got_head = std::fread(hdr, sizeof(int32_t), 1, f);
        if (got_head == 0) break;
        if (hdr[0] == 0x31455653) {   // 'SVE1'
            int32_t sv[5] = {hdr[0], 0, 0, 0, 0};
            // we already consumed the first int32; read the remaining four
            if (std::fread(sv + 1, sizeof(int32_t), 4, f) != 4) { std::fclose(f); err = "short embeddings header"; return false; }
            const int32_t n = sv[1], nx = sv[2], ny = sv[3], ne = sv[4];
            if (n < 1 || nx < 1 || ny < 1 || (int64_t) nx * ny != n || ne != (int32_t) n_embd) {
                std::fclose(f);
                err = "bad embeddings file (expected strata-vision records of width " + std::to_string((long long) n_embd) + ")";
                return false;
            }
            MediaRecord r;
            r.kind = MediaKind::Image;
            r.n_tokens = n;
            r.n_embd = ne;
            r.group = (int32_t) out.recs.size();
            r.grid_w = nx;
            r.grid_h = ny;
            r.canvas_w = nx;
            r.canvas_h = ny;
            r.flags = kMediaThumbnail;
            r.row_offset = (int64_t) out.rows.size() / n_embd;
            const size_t cnt = (size_t) n * (size_t) ne;
            const size_t off = out.rows.size();
            out.rows.resize(off + cnt);
            if (std::fread(out.rows.data() + off, sizeof(float), cnt, f) != cnt) {
                std::fclose(f);
                err = "short embeddings file";
                return false;
            }
            out.recs.push_back(r);
            continue;
        }
        if ((uint32_t) hdr[0] == 0x31454D4Du) {   // 'MME1'
            if (std::fread(hdr + 1, sizeof(int32_t), 15, f) != 15) { std::fclose(f); err = "short MME1 record header"; return false; }
            if (hdr[1] != 1) { std::fclose(f); err = "unsupported MME1 version " + std::to_string(hdr[1]); return false; }
            const int32_t kind = hdr[2], n = hdr[3], ne = hdr[4];
            if (n < 1 || ne != (int32_t) n_embd || (kind != (int32_t) MediaKind::Image && kind != (int32_t) MediaKind::Audio)) {
                std::fclose(f);
                err = "bad MME1 record (kind " + std::to_string(kind) + ", n " + std::to_string(n) + ", n_embd " +
                      std::to_string(ne) + ", expected width " + std::to_string((long long) n_embd) + ")";
                return false;
            }
            MediaRecord r;
            r.kind = (MediaKind) kind;
            r.n_tokens = n;
            r.n_embd = ne;
            r.group = hdr[5];
            r.grid_h = hdr[6];
            r.grid_w = hdr[7];
            r.canvas_h = hdr[8];
            r.canvas_w = hdr[9];
            r.h_off = hdr[10];
            r.w_off = hdr[11];
            r.flags = (uint32_t) hdr[12];
            r.row_offset = (int64_t) out.rows.size() / n_embd;
            const size_t cnt = (size_t) n * (size_t) ne;
            const size_t off = out.rows.size();
            out.rows.resize(off + cnt);
            if (std::fread(out.rows.data() + off, sizeof(float), cnt, f) != cnt) {
                std::fclose(f);
                err = "short MME1 record payload";
                return false;
            }
            out.recs.push_back(r);
            continue;
        }
        std::fclose(f);
        err = "bad embeddings file (expected SVE1 or MME1 records of width " + std::to_string((long long) n_embd) + ")";
        return false;
    }
    std::fclose(f);
    if (out.recs.empty()) { err = "empty embeddings file"; return false; }
    return true;
}

/// The historical strata-vision layout: one image record per contiguous run of `pad_token` cells, Qwen-style
/// interleaved M-RoPE (t, h, w) = (p, p + row, p + column), text after a picture continues at p + max(nx, ny).
inline std::string plan_placeholder_prompt(const std::vector<int32_t>& ids, const MediaInput& media,
                                           const std::vector<uint64_t>& keys, int64_t n_embd, int32_t pad_token,
                                           PromptPlan& out) {
    out = PromptPlan{};
    const int64_t n = (int64_t) ids.size();
    out.n_cells = n;
    out.n_streams = 3;
    out.rows = media.rows;
    out.cell_row.assign((size_t) n, -1);
    out.pos.assign((size_t) n * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        out.pos[(size_t) c * 3] = (int32_t) t;
        out.pos[(size_t) c * 3 + 1] = (int32_t) h;
        out.pos[(size_t) c * 3 + 2] = (int32_t) w;
    };
    // SVE1 records are per image; MME1 records also work when each is one full image tile.
    size_t k = 0;
    int64_t p = 0;
    for (int64_t i = 0; i < n;) {
        if (ids[(size_t) i] != pad_token) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= media.recs.size()) return "the prompt has more images than the embeddings file";
        const MediaRecord& im = media.recs[k];
        if (im.kind != MediaKind::Image) return "the embeddings file has a non-image record at picture " + std::to_string(k + 1);
        if (im.grid_w < 1 || im.grid_h < 1) return "image " + std::to_string(k + 1) + " has no grid (nx/ny)";
        uint64_t h;
        {
            const int64_t grid[3] = {im.n_tokens, im.grid_w, im.grid_h};
            h = fnv1a64(grid, sizeof grid);
            if (keys.size() == media.recs.size()) h = fnv1a64(&keys[k], sizeof(uint64_t), h);
            else h = fnv1a64(media.rows.data() + im.row_offset, (size_t) im.n_tokens * (size_t) n_embd * sizeof(float), h);
        }
        out.chunks.push_back({i, im.n_tokens, h});
        for (int64_t j = 0; j < im.n_tokens; ++j)
            if (i + j >= n || ids[(size_t) (i + j)] != pad_token)
                return "image " + std::to_string(k + 1) + " has " + std::to_string((long long) im.n_tokens) +
                       " rows but fewer image placeholder tokens";
        for (int64_t j = 0; j < im.n_tokens; ++j) {
            const int64_t y = j / im.grid_w, x = j % im.grid_w;
            put(i + j, p, p + y, p + x);
            out.cell_row[(size_t) (i + j)] = (int32_t) (im.row_offset + j);
        }
        i += im.n_tokens;
        p += std::max(im.grid_w, im.grid_h);
        ++k;
    }
    if (k != media.recs.size()) return "the embeddings file has more images than the prompt";
    if (n > 0 && ids[(size_t) (n - 1)] == pad_token) return "the prompt cannot end in an image";
    out.delta = (int32_t) (p - n);
    return "";
}

}  // namespace strata::core
