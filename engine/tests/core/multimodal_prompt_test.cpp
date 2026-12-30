// tests/core/multimodal_prompt_test.cpp - CPU-only tests for the trunk multimodal prompt contract
// (SVE1/MME1 readers, default placeholder planner) and the MiniCPM-o 5.5 modality plugin
// (canvas M-RoPE positions, image/audio embedding spans, plugin registry matching).
#include "gguf_fixture.hpp"

#include "strata/core/hidden_stream.hpp"
#include "strata/core/modality_plugin.hpp"
#include "strata/core/multimodal_prompt.hpp"
#include "strata/models/minicpmo/plugin.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-mm-prompt-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct MmeSpec {
    int32_t kind = 1, n = 0, n_embd = 8, group = 0, grid_h = 0, grid_w = 0, canvas_h = 0, canvas_w = 0,
            h_off = 0, w_off = 0, flags = 0;
};

void append_mme1(const fs::path& p, const std::vector<MmeSpec>& recs) {
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + p.string());
    for (const auto& r : recs) {
        int32_t hdr[16] = {0x31454D4D, 1, r.kind, r.n, r.n_embd, r.group, r.grid_h, r.grid_w,
                           r.canvas_h, r.canvas_w, r.h_off, r.w_off, r.flags, 0, 0, 0};
        std::fwrite(hdr, sizeof(int32_t), 16, f);
        std::vector<float> rows((size_t) r.n * r.n_embd);
        for (size_t j = 0; j < rows.size(); ++j) rows[j] = (float) (j + 1);
        std::fwrite(rows.data(), sizeof(float), rows.size(), f);
    }
    std::fclose(f);
}

void append_sve1(const fs::path& p, int32_t nx, int32_t ny, int32_t n_embd, float base) {
    std::FILE* f = std::fopen(p.c_str(), "ab");
    if (!f) throw std::runtime_error("cannot write " + p.string());
    const int32_t n = nx * ny;
    int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
    std::fwrite(hdr, sizeof(int32_t), 5, f);
    std::vector<float> rows((size_t) n * n_embd);
    for (size_t j = 0; j < rows.size(); ++j) rows[j] = base + (float) j;
    std::fwrite(rows.data(), sizeof(float), rows.size(), f);
    std::fclose(f);
}

bool eq_pos(const strata::core::PromptPlan& p, int64_t cell, int32_t t, int32_t h, int32_t w) {
    if (cell < 0 || cell >= p.n_cells || p.n_streams != 3) return false;
    const size_t o = (size_t) cell * 3;
    return p.pos[o] == t && p.pos[o + 1] == h && p.pos[o + 2] == w;
}

void test_sve1_and_default_planner(TempDir& d) {
    std::printf("SVE1 + default placeholder planner\n");
    const fs::path f = d.path / "img.sve";
    append_sve1(f, 2, 2, 8, 100.f);   // image 1: 2 cols x 2 rows
    append_sve1(f, 2, 1, 8, 200.f);   // image 2: 2 cols x 1 row
    strata::core::MediaInput media;
    std::string err;
    check(strata::core::read_media_records(f.string(), 8, media, err), "SVE1 stream reads");
    check(media.recs.size() == 2 && media.recs[0].n_tokens == 4 && media.recs[0].grid_w == 2 &&
              media.recs[0].grid_h == 2 && media.recs[1].n_tokens == 2 && media.recs[1].grid_w == 2 &&
              media.recs[1].grid_h == 1 && media.rows.size() == 48,
          "SVE1 records carry n/nx/ny and rows");

    const int32_t kPad = 248056;
    std::vector<int32_t> ids = {10, kPad, kPad, kPad, kPad, 11, kPad, kPad, 12};
    strata::core::PromptPlan plan;
    err = strata::core::plan_placeholder_prompt(ids, media, {}, 8, kPad, plan);
    check(err.empty(), "default planner accepts the prompt: " + err);
    check(plan.n_cells == 9 && plan.cell_row.size() == 9 && plan.pos.size() == 27, "plan shape");
    check(eq_pos(plan, 0, 0, 0, 0) && eq_pos(plan, 1, 1, 1, 1) && eq_pos(plan, 2, 1, 1, 2) &&
              eq_pos(plan, 3, 1, 2, 1) && eq_pos(plan, 4, 1, 2, 2) && eq_pos(plan, 5, 3, 3, 3) &&
              eq_pos(plan, 6, 4, 4, 4) && eq_pos(plan, 7, 4, 4, 5) && eq_pos(plan, 8, 6, 6, 6),
          "positions: mtmd t/h/w with p advancing by max(nx,ny)");
    check(plan.cell_row[0] == -1 && plan.cell_row[1] == 0 && plan.cell_row[4] == 3 && plan.cell_row[5] == -1 &&
              plan.cell_row[6] == 4 && plan.cell_row[7] == 5 && plan.cell_row[8] == -1,
          "cell -> embedding row map");
    check(plan.delta == -2, "delta = final p - cells");
    check(plan.chunks.size() == 2 && plan.chunks[0].cell == 1 && plan.chunks[0].n == 4 &&
              plan.chunks[1].cell == 6 && plan.chunks[1].n == 2,
          "chunk spans");
}

void test_minicpmo_canvas(TempDir& d) {
    std::printf("MiniCPM-o 5.5 canvas M-RoPE planner\n");
    using namespace strata::minicpmo;
    // Prompt: text(2) + image group 0 (thumb 2x2 + two 2x2 slices, 1 row x 2 cols)
    //         + text(2) + audio block (3 rows) = 27 cells
    std::vector<int32_t> ids = {10, 11,
                                kImageStart, kUnk, kUnk, kUnk, kUnk, kImageEnd,
                                kSliceStart, kUnk, kUnk, kUnk, kUnk, kSliceEnd,
                                kSliceStart, kUnk, kUnk, kUnk, kUnk, kSliceEnd,
                                20, 21,
                                kAudioStart, kUnk, kUnk, kUnk, kAudioEnd};
    const fs::path f = d.path / "mm.mme";
    std::vector<MmeSpec> recs = {
        {1, 4, 8, 0, 2, 2, 2, 4, 0, 0, (int32_t) (strata::core::kMediaThumbnail | strata::core::kMediaHasSlices)},
        {1, 4, 8, 0, 2, 2, 2, 4, 0, 0, (int32_t) strata::core::kMediaSlice},
        {1, 4, 8, 0, 2, 2, 2, 4, 0, 2, (int32_t) strata::core::kMediaSlice},
        {2, 3, 8, 1, 0, 0, 0, 0, 0, 0, 0},
    };
    append_mme1(f, recs);
    strata::core::MediaInput media;
    std::string err;
    check(strata::core::read_media_records(f.string(), 8, media, err), "MME1 stream reads: " + err);
    check(media.recs.size() == 4 && media.rows.size() == (4 + 4 + 4 + 3) * 8, "MME1 record dimensions");
    strata::core::PromptPlan plan;
    err = plan_minicpmo_prompt(ids, media, {}, 8, plan);
    check(err.empty(), "MiniCPM planner accepts the prompt: " + err);
    check(plan.n_cells == 27 && plan.n_streams == 3 && plan.pos.size() == 81 && plan.cell_row.size() == 27,
          "plan shape (27 cells)");
    // group 0: base = 2, halo = 1, canvas 2x4
    check(eq_pos(plan, 0, 0, 0, 0) && eq_pos(plan, 1, 1, 1, 1), "leading text positions");
    check(eq_pos(plan, 2, 2, 1, 1), "<image> marker gets halo H/W");
    check(eq_pos(plan, 3, 2, 2, 2) && eq_pos(plan, 4, 2, 2, 5) && eq_pos(plan, 5, 2, 3, 2) &&
              eq_pos(plan, 6, 2, 3, 5),
          "thumbnail stretched onto the slice canvas (2x2 -> 2x4)");
    check(eq_pos(plan, 7, 2, 4, 6), "</image> at (base+H, base+W)");
    check(eq_pos(plan, 8, 2, 2, 2) && eq_pos(plan, 9, 2, 2, 2) && eq_pos(plan, 10, 2, 2, 3) &&
              eq_pos(plan, 11, 2, 3, 2) && eq_pos(plan, 12, 2, 3, 3) && eq_pos(plan, 13, 2, 3, 3),
          "slice 0 markers/rows/close");
    check(eq_pos(plan, 14, 2, 2, 4) && eq_pos(plan, 15, 2, 2, 4) && eq_pos(plan, 16, 2, 2, 5) &&
              eq_pos(plan, 17, 2, 3, 4) && eq_pos(plan, 18, 2, 3, 5) && eq_pos(plan, 19, 2, 3, 5),
          "slice 1 markers/rows/close");
    // cursor after group = 2 + max(2,4) + 1 = 7
    check(eq_pos(plan, 20, 7, 7, 7) && eq_pos(plan, 21, 8, 8, 8), "text after image resumes at base+max(H,W)+1");
    // audio block: sequential 9..13
    for (int k = 0; k < 5; ++k) {
        const int32_t p = 9 + k;
        check(eq_pos(plan, 22 + k, p, p, p), "audio cell " + std::to_string(k) + " uses sequential positions");
    }
    check(plan.cell_row[3] == 0 && plan.cell_row[6] == 3 && plan.cell_row[9] == 4 && plan.cell_row[12] == 7 &&
              plan.cell_row[15] == 8 && plan.cell_row[18] == 11 && plan.cell_row[23] == 12 &&
              plan.cell_row[25] == 14 && plan.cell_row[2] == -1 && plan.cell_row[22] == -1 && plan.cell_row[26] == -1,
          "image/slice/audio cells map to embedding rows; markers stay text");
    check(plan.delta == 14 - 27, "delta = final stream cursor - cells");
    check(plan.chunks.size() == 2 && plan.chunks[0].cell == 2 && plan.chunks[0].n == 18 &&
              plan.chunks[1].cell == 22 && plan.chunks[1].n == 5,
          "image and audio cache spans");

    // Plugin registry matches the MiniCPM metadata and the end-to-end file helper uses the plugin.
    const fs::path meta_path = d.path / "minicpm-meta.gguf";
    fixture::write(meta_path, {fixture::str("general.name", "MiniCPM-o-5_5")}, {});
    const strata::GgufFile meta(meta_path.string());
    ensure_registered();
    const auto* plugin = strata::core::ModalityPluginRegistry::instance().find_for_model(meta);
    check(plugin != nullptr && plugin->id == std::string(kModelName) && plugin->has(strata::core::Modality::Vision) &&
              plugin->has(strata::core::Modality::Audio) && plugin->has(strata::core::Modality::Speech) &&
              plugin->has(strata::core::Modality::Duplex),
          "plugin registry resolves MiniCPM-o 5.5 by metadata");

    const fs::path other_path = d.path / "qwen-meta.gguf";
    fixture::write(other_path, {fixture::str("general.name", "Qwen3.6-35B-A3B")}, {});
    const strata::GgufFile other(other_path.string());
    check(strata::core::ModalityPluginRegistry::instance().find_for_model(other) == nullptr,
          "a non-MiniCPM qwen35moe model does not match the MiniCPM plugin");

    strata::core::PromptPlan via_file;
    err = strata::core::plan_prompt_from_file(meta, f.string(), ids, {}, 8, via_file);
    check(err.empty() && via_file.n_cells == plan.n_cells && via_file.pos == plan.pos &&
              via_file.cell_row == plan.cell_row && via_file.delta == plan.delta && via_file.rows == plan.rows,
          "plan_prompt_from_file end-to-end equals direct planner: " + err + " | " + err);
}

void test_minicpmo_newline_separator(TempDir& d) {
    std::printf("MiniCPM-o slice row separators\n");
    using namespace strata::minicpmo;
    // thumb 2x2, slices 2 rows x 1 col of 1x1 -> canvas 2x1; newline token between slice rows
    std::vector<int32_t> ids = {kImageStart, kUnk, kUnk, kUnk, kUnk, kImageEnd,
                                kSliceStart, kUnk, kSliceEnd, 13,
                                kSliceStart, kUnk, kSliceEnd};
    const fs::path f = d.path / "sep.mme";
    std::vector<MmeSpec> recs = {
        {1, 4, 8, 0, 2, 2, 2, 1, 0, 0, (int32_t) (strata::core::kMediaThumbnail | strata::core::kMediaHasSlices)},
        {1, 1, 8, 0, 1, 1, 2, 1, 0, 0, (int32_t) strata::core::kMediaSlice},
        {1, 1, 8, 0, 1, 1, 2, 1, 1, 0, (int32_t) strata::core::kMediaSlice},
    };
    append_mme1(f, recs);
    strata::core::MediaInput media;
    std::string err;
    check(strata::core::read_media_records(f.string(), 8, media, err), "reads separator fixture");
    strata::core::PromptPlan plan;
    err = plan_minicpmo_prompt(ids, media, {}, 8, plan);
    check(err.empty(), "planner accepts slice rows: " + err);
    // base = 0, halo = 0, canvas 2x1
    check(eq_pos(plan, 0, 0, 0, 0) && eq_pos(plan, 7, 0, 0, 0) && eq_pos(plan, 8, 0, 0, 0) &&
              eq_pos(plan, 9, 0, 0, 1) && eq_pos(plan, 10, 0, 1, 0) && eq_pos(plan, 11, 0, 1, 0),
          "row separator newline gets (base + boundary_h, base + canvas_w)");
    check(plan.cell_row[9] == -1 && plan.cell_row[7] == 4 && plan.cell_row[11] == 5, "separator is not an embedding cell");
}

void test_hidden_stream(TempDir& d) {
    std::printf("Trunk hidden-state stream (HID1)\n");
    const fs::path f = d.path / "hidden.hid";
    strata::core::HiddenStreamWriter w;
    check(w.open(f.string(), 4), "writer opens");
    const std::vector<float> h0 = {1.f, 2.f, 3.f, 4.f};
    const std::vector<float> h1 = {-1.f, 0.5f, 2.5f, 8.f};
    check(w.append(248100, h0) && w.append(777, h1) && w.count() == 2, "writer appends records");
    w.close();
    int32_t n_embd = 0;
    std::vector<strata::core::HiddenRecord> recs;
    std::string err;
    check(strata::core::read_hidden_stream(f.string(), n_embd, recs, err), "reader decodes: " + err);
    check(n_embd == 4 && recs.size() == 2 && recs[0].token == 248100 && recs[0].hidden == h0 &&
              recs[1].token == 777 && recs[1].hidden == h1,
          "hidden stream roundtrip");
}

}  // namespace

int main() {
    std::printf("multimodal_prompt_test\n");
    TempDir d;
    test_sve1_and_default_planner(d);
    test_minicpmo_canvas(d);
    test_minicpmo_newline_separator(d);
    test_hidden_stream(d);
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
