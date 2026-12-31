// include/strata/models/minicpmo/plugin.hpp - MiniCPM-o 5.5 modality plugin (prompt layout / canvas M-RoPE).
//
// Trunk (include/strata/core/modality_plugin.hpp) owns the generic MediaRecord/PromptPlan contract and the
// embedding-injection engine hooks. This plugin owns everything MiniCPM-o 5.5 specific:
//
//   * prompt markers: <image> 248078, </image> 248079, <slice> 248088, </slice> 248089,
//     <|audio_start|> 248070, <|audio_end|> 248071; <unk> 248077 cells carry encoder embeddings;
//   * canvas M-RoPE positions (config mrope_mode=canvas, GGUF qwen35moe.rope.section_order=zyxt): stream order
//     [canvas T/base, H, W] consumed by the engine's interleaved sections; text has T=H=W=cursor, an image group
//     shares base=canvas origin and advances the cursor by max(canvas_H, canvas_W)+1 after the group;
//   * audio embedding blocks lay over sequential text positions;
//   * cache spans/hashes for image and audio groups.
//
// Vision / audio encoders and TTS/Token2Wav are separate plugin modules layered on the same MediaRecord stream;
// this header is CPU-only so the layout can be unit-tested without a GPU.
#pragma once

#include "strata/core/modality_plugin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::minicpmo {

inline constexpr int32_t kImageStart = 248078;   // <image>
inline constexpr int32_t kImageEnd   = 248079;   // </image>
inline constexpr int32_t kSliceStart = 248088;   // <slice>
inline constexpr int32_t kSliceEnd   = 248089;   // </slice>
inline constexpr int32_t kAudioStart = 248070;   // <|audio_start|>
inline constexpr int32_t kAudioEnd   = 248071;   // <|audio_end|>
inline constexpr int32_t kUnk        = 248077;   // placeholder cell for modality embeddings
inline constexpr int32_t kTtsBos     = 248100;   // <|tts_bos|>
inline constexpr int32_t kEosImEnd   = 248046;   // <|im_end|>
inline constexpr int32_t kEosEndOfText = 248044; // <|endoftext|>

inline constexpr const char* kModelName = "minicpmo-o55";

inline bool is_minicpmo_o55(const strata::GgufFile& meta) {
    if (const strata::MetaValue* name = meta.get("general.name")) {
        if (name->type == strata::MetaType::STRING) {
            const std::string& s = name->s;
            if (s.find("MiniCPM-o") != std::string::npos || s.find("minicpm-o") != std::string::npos) return true;
        }
    }
    // Fallback for renamed files: qwen35moe with the MiniCPM-o 5.5 vocabulary (248168 tokens, <|tts_bos|> at 248100).
    if (const strata::MetaValue* arch = meta.get("general.architecture")) {
        if (arch->type == strata::MetaType::STRING && arch->s == "qwen35moe") {
            if (const strata::MetaValue* toks = meta.get("tokenizer.ggml.tokens")) {
                if (toks->count == 248168u && toks->items.size() > (size_t) kTtsBos &&
                    toks->items[(size_t) kTtsBos].s == "<|tts_bos|>")
                    return true;
            }
        }
    }
    return false;
}

namespace detail {

inline int32_t stretch(int32_t i, int32_t n, int32_t cv) {
    if (n <= 1 || cv <= 1) return 0;
    return (int32_t) std::nearbyint((double) i * (double) (cv - 1) / (double) (n - 1));
}

inline uint64_t record_hash(const strata::core::MediaRecord& r, const strata::core::MediaInput& media,
                            const std::vector<uint64_t>& keys, size_t rec_index, int64_t n_embd) {
    uint64_t h = 1469598103934665603ull;
    const int64_t dims[4] = {r.n_tokens, r.grid_w, r.grid_h, r.kind == strata::core::MediaKind::Image ? 1 : 2};
    h = strata::core::fnv1a64(dims, sizeof dims, h);
    if (keys.size() == media.recs.size()) h = strata::core::fnv1a64(&keys[rec_index], sizeof(uint64_t), h);
    else
        h = strata::core::fnv1a64(media.rows.data() + r.row_offset,
                                   (size_t) r.n_tokens * (size_t) n_embd * sizeof(float), h);
    return h;
}

}  // namespace detail

/// MiniCPM-o 5.5 prompt planner. Media records come from encoder streams (MME1 recommended; SVE1 thumb-only
/// records also work when an image has no slices): each image group is one thumbnail record (flags & kMediaThumbnail
/// or the first record of the group) followed by 0..N slice records sharing `group`. Audio blocks are one record
/// per <|audio_start|>...<|audio_end|> run.
inline std::string plan_minicpmo_prompt(const std::vector<int32_t>& ids, const strata::core::MediaInput& media,
                                        const std::vector<uint64_t>& keys, int64_t n_embd,
                                        strata::core::PromptPlan& out) {
    using strata::core::MediaKind;
    using strata::core::MediaRecord;
    out = strata::core::PromptPlan{};
    const int64_t n = (int64_t) ids.size();
    out.n_cells = n;
    out.n_streams = 3;
    out.rows = media.rows;
    out.cell_row.assign((size_t) n, -1);
    out.pos.assign((size_t) n * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        if (c < 0 || c >= n) return;
        out.pos[(size_t) c * 3] = (int32_t) t;
        out.pos[(size_t) c * 3 + 1] = (int32_t) h;
        out.pos[(size_t) c * 3 + 2] = (int32_t) w;
    };
    size_t ri = 0;
    int64_t pos_cur = 0;
    int64_t i = 0;
    while (i < n) {
        // Duplex unit audio: kMediaDuplexUnit audio record is placed over the next n_tokens placeholder cells
        // directly (the O5 duplex prompt wraps it in <user_audio_slot>...</user_audio_slot>, not audio markers).
        if (ids[(size_t) i] == kUnk && ri < media.recs.size() && media.recs[ri].kind == MediaKind::Audio &&
            (media.recs[ri].flags & (uint32_t) strata::core::kMediaDuplexUnit)) {
            const MediaRecord& au = media.recs[ri];
            const int64_t ss = i;
            const int64_t se = ss + au.n_tokens;
            if (se > n) return "duplex audio at cell " + std::to_string(i) + " overruns the prompt";
            for (int64_t j = 0; j < au.n_tokens; ++j) {
                if (ids[(size_t) (ss + j)] != kUnk)
                    return "duplex audio placeholder cell " + std::to_string(ss + j) + " is not <unk>";
                out.cell_row[(size_t) (ss + j)] = (int32_t) (au.row_offset + j);
            }
            for (int64_t c = ss; c < se; ++c) {
                put(c, pos_cur, pos_cur, pos_cur);
                ++pos_cur;
            }
            out.chunks.push_back({ss, se - ss, detail::record_hash(au, media, keys, ri, n_embd)});
            ++ri;
            i = se;
            continue;
        }
        if (ids[(size_t) i] == kImageStart) {
            if (ri >= media.recs.size() || media.recs[ri].kind != MediaKind::Image)
                return "prompt has <image> at cell " + std::to_string(i) + " but the embeddings stream has no image record";
            const int32_t group = media.recs[ri].group;
            std::vector<size_t> tiles;
            while (ri < media.recs.size() && media.recs[ri].kind == MediaKind::Image && media.recs[ri].group == group) {
                tiles.push_back(ri);
                ++ri;
            }
            const MediaRecord& thumb = media.recs[tiles[0]];
            if (thumb.grid_h < 1 || thumb.grid_w < 1 || thumb.grid_h * thumb.grid_w != thumb.n_tokens)
                return "image group " + std::to_string(group) + " thumbnail grid is inconsistent";
            const int32_t n_slices = (int32_t) tiles.size() - 1;
            const int64_t gstart = i;
            const int64_t ts = gstart + 1;
            const int64_t te = ts + thumb.n_tokens;
            if (te >= n || ids[(size_t) te] != kImageEnd)
                return "image at cell " + std::to_string(i) + " has " + std::to_string(thumb.n_tokens) +
                       " rows but the placeholder run does not end at </image>";
            for (int64_t j = 0; j < thumb.n_tokens; ++j)
                if (ids[(size_t) (ts + j)] != kUnk)
                    return "image placeholder cell " + std::to_string(ts + j) + " is not <unk>";
            // slices
            struct SliceBlock {
                int64_t open = 0, ss = 0, se = 0;
                size_t rec = 0;
            };
            std::vector<SliceBlock> blocks;
            int64_t cursor = te + 1;
            for (int32_t k = 0; k < n_slices; ++k) {
                // skip separator tokens (newlines between slice rows) until the next <slice>
                while (cursor < n && ids[(size_t) cursor] != kSliceStart) {
                    if (ids[(size_t) cursor] == kImageStart || ids[(size_t) cursor] == kAudioStart ||
                        ids[(size_t) cursor] == kImageEnd || ids[(size_t) cursor] == kSliceEnd)
                        return "unexpected marker before <slice> at cell " + std::to_string(cursor);
                    ++cursor;
                }
                if (cursor >= n) return "image at cell " + std::to_string(i) + " expects " + std::to_string(n_slices) + " slices";
                const int64_t open = cursor;
                const MediaRecord& sl = media.recs[tiles[(size_t) k + 1]];
                if (sl.grid_h < 1 || sl.grid_w < 1 || sl.grid_h * sl.grid_w != sl.n_tokens)
                    return "image group " + std::to_string(group) + " slice " + std::to_string(k) + " grid is inconsistent";
                const int64_t ss = open + 1;
                const int64_t se = ss + sl.n_tokens;
                if (se >= n || ids[(size_t) se] != kSliceEnd || ids[(size_t) open] != kSliceStart)
                    return "image group " + std::to_string(group) + " slice " + std::to_string(k) + " placeholder run mismatch";
                for (int64_t j = 0; j < sl.n_tokens; ++j)
                    if (ids[(size_t) (ss + j)] != kUnk)
                        return "slice placeholder cell " + std::to_string(ss + j) + " is not <unk>";
                blocks.push_back({open, ss, se, tiles[(size_t) k + 1]});
                cursor = se + 1;
            }
            const int64_t group_end = cursor;   // includes the closing </slice> (or </image>) token
            // canvas dims
            int32_t canvas_h = thumb.canvas_h, canvas_w = thumb.canvas_w;
            if (n_slices == 0) {
                canvas_h = std::max(thumb.grid_h, 1);
                canvas_w = std::max(thumb.grid_w, 1);
            } else {
                if (canvas_h <= 0 || canvas_w <= 0) {
                    int32_t maxh = 0, maxw = 0;
                    for (int32_t k = 0; k < n_slices; ++k) {
                        const MediaRecord& sl = media.recs[blocks[(size_t) k].rec];
                        maxh = std::max(maxh, sl.h_off + sl.grid_h);
                        maxw = std::max(maxw, sl.w_off + sl.grid_w);
                    }
                    canvas_h = maxh;
                    canvas_w = maxw;
                }
                if (canvas_h <= 0 || canvas_w <= 0)
                    return "image group " + std::to_string(group) + " has no canvas dimensions";
            }
            // rows / cols for separator geometry (uniform slice grid)
            int32_t cols = 0, slice_h = 0;
            if (n_slices > 0) {
                const MediaRecord& s0 = media.recs[blocks[0].rec];
                slice_h = s0.grid_h;
                cols = (s0.grid_w > 0 && canvas_w % s0.grid_w == 0) ? canvas_w / s0.grid_w : 1;
                if (cols < 1) cols = 1;
            }
            // base coat for the entire group (markers, placeholders and inter-slice separators)
            const int64_t base = pos_cur;
            const int64_t halo = std::max<int64_t>(base - 1, 0);
            for (int64_t c = gstart; c < group_end && c < n; ++c) put(c, base, base, base);
            // <image> marker gets the halo in H/W
            put(gstart, base, halo, halo);
            // thumbnail visual cells
            for (int64_t j = 0; j < thumb.n_tokens; ++j) {
                const int32_t row = (int32_t) (j / thumb.grid_w), col = (int32_t) (j % thumb.grid_w);
                const int32_t h = n_slices > 0 ? detail::stretch(row, thumb.grid_h, canvas_h) : row;
                const int32_t w = n_slices > 0 ? detail::stretch(col, thumb.grid_w, canvas_w) : col;
                put(ts + j, base, base + h, base + w);
            }
            // </image> marker: bottom-right of the canvas
            put(te, base, base + canvas_h, base + canvas_w);
            // slices
            for (int32_t k = 0; k < n_slices; ++k) {
                const SliceBlock& b = blocks[(size_t) k];
                const MediaRecord& sl = media.recs[b.rec];
                put(b.open, base, base + sl.h_off, base + sl.w_off);
                for (int64_t j = 0; j < sl.n_tokens; ++j) {
                    const int32_t row = (int32_t) (j / sl.grid_w), col = (int32_t) (j % sl.grid_w);
                    put(b.ss + j, base, base + sl.h_off + row, base + sl.w_off + col);
                }
                put(b.se, base, base + sl.h_off + sl.grid_h - 1, base + sl.w_off + sl.grid_w - 1);
            }
            // separators between slice rows (Python: only when the gap between placeholder runs exceeds 2 cells)
            for (int32_t k = 0; k + 1 < n_slices; ++k) {
                const int64_t prev_end = blocks[(size_t) k].se;          // index of </slice>
                const int64_t next_ss = blocks[(size_t) k + 1].ss;      // first <unk> of the next slice
                if (next_ss - prev_end > 2) {
                    const int32_t bh = (k / cols + 1) * slice_h - 1;
                    const int32_t bw = canvas_w;
                    for (int64_t c = prev_end + 1; c < blocks[(size_t) k + 1].open; ++c)
                        put(c, base, base + bh, base + bw);
                }
            }
            // embedding rows: overview then slices, in order
            {
                int64_t expected_rows = 0;
                for (size_t t : tiles) expected_rows += media.recs[t].n_tokens;
                int64_t total_cells = thumb.n_tokens;
                for (const SliceBlock& b : blocks) total_cells += media.recs[b.rec].n_tokens;
                if (expected_rows != total_cells)
                    return "image group " + std::to_string(group) + " embedding rows do not match prompt placeholders";
                const int64_t row_base = media.recs[tiles[0]].row_offset;
                for (int64_t j = 0; j < thumb.n_tokens; ++j) out.cell_row[(size_t) (ts + j)] = (int32_t) (row_base + j);
                for (const SliceBlock& b : blocks) {
                    const MediaRecord& sl = media.recs[b.rec];
                    for (int64_t j = 0; j < sl.n_tokens; ++j)
                        out.cell_row[(size_t) (b.ss + j)] = (int32_t) (sl.row_offset + j);
                }
            }
            // cache span/hash for the whole image group
            uint64_t h = 1469598103934665603ull;
            for (size_t t : tiles) {
                const uint64_t rh = detail::record_hash(media.recs[t], media, keys, t, n_embd);
                h = strata::core::fnv1a64(&rh, sizeof rh, h);
            }
            out.chunks.push_back({gstart, group_end - gstart, h});
            pos_cur = base + std::max(canvas_h, canvas_w) + 1;
            i = group_end;
            continue;
        }
        if (ids[(size_t) i] == kAudioStart) {
            if (ri >= media.recs.size() || media.recs[ri].kind != MediaKind::Audio)
                return "prompt has <|audio_start|> at cell " + std::to_string(i) + " but the embeddings stream has no audio record";
            const MediaRecord& au = media.recs[ri];
            const int64_t ss = i + 1;
            const int64_t se = ss + au.n_tokens;
            if (se >= n || ids[(size_t) se] != kAudioEnd)
                return "audio at cell " + std::to_string(i) + " expects " + std::to_string(au.n_tokens) + " placeholder cells";
            for (int64_t j = 0; j < au.n_tokens; ++j) {
                if (ids[(size_t) (ss + j)] != kUnk)
                    return "audio placeholder cell " + std::to_string(ss + j) + " is not <unk>";
                out.cell_row[(size_t) (ss + j)] = (int32_t) (au.row_offset + j);
            }
            for (int64_t c = i; c <= se; ++c) {
                put(c, pos_cur, pos_cur, pos_cur);
                ++pos_cur;
            }
            out.chunks.push_back({i, se + 1 - i, detail::record_hash(au, media, keys, ri, n_embd)});
            ++ri;
            i = se + 1;
            continue;
        }
        // ordinary text / marker cell
        put(i, pos_cur, pos_cur, pos_cur);
        ++pos_cur;
        ++i;
    }
    if (ri != media.recs.size())
        return "the embeddings file has " + std::to_string(media.recs.size() - ri) + " unused record(s)";
    out.delta = (int32_t) (pos_cur - n);
    return "";
}

/// Registers the MiniCPM-o 5.5 modality plugin with the trunk registry (idempotent).
inline void ensure_registered() {
    auto& reg = strata::core::ModalityPluginRegistry::instance();
    if (reg.find(kModelName)) return;
    reg.register_plugin(strata::core::ModalityPluginSpec{
        kModelName,
        (uint32_t) strata::core::Modality::Vision | (uint32_t) strata::core::Modality::Audio |
            (uint32_t) strata::core::Modality::Speech | (uint32_t) strata::core::Modality::Duplex,
        [](const strata::GgufFile& meta) { return is_minicpmo_o55(meta); },
        &plan_minicpmo_prompt,
    });
}

}  // namespace strata::minicpmo
