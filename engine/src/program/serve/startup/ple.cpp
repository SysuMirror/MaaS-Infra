// src/program/serve/startup/ple.cpp - PLE wire + setup (extracted verbatim from generate.cpp).
#include "strata/program/serve/startup/ple.hpp"

#include "strata/core/conversation_memory.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/program/options.hpp"
#include "strata/program/preflight.hpp"
#include "strata/program/serve_env.hpp"
#include "strata/program/serve_telemetry.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::program::serve::startup {
using strata::program::Clock;

bool WirePle(strata::core::SessionState& ss, const strata::program::Options& o,
             const strata::core::WeightTable& t) {
        const strata::core::WeightRef* wk = t.find("blk.1.ple_key.weight");
        const strata::core::WeightRef* wv = t.find("blk.1.ple_value.weight");
        const strata::core::WeightRef* wnk = t.find("blk.1.ple_norm_key.weight");
        const strata::core::WeightRef* wnq = t.find("blk.1.ple_norm_query.weight");
        const strata::core::WeightRef* wnc = t.find("blk.1.ple_norm_conv.weight");
        const strata::core::WeightRef* wc = t.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            std::fprintf(stderr, "strata generate: the pack has no blk.1.ple_* tensors, so the PLE cannot be "
                                 "wired - and running without it is a DIFFERENT MODEL (LEDGER L123)\n");
            return false;
        }
        // `ple_key` is S2 and the loader has already widened its scales to f32, so the two planes are located
        // by the sizes the `WeightRef` records rather than re-derived - the same rule `plane_ptrs` follows.
        if (!wk->quantized()) {
            // plan v0.3 P6: the IQ model files' BF16 key (the pack's extra.bin, raw BF16)
            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else if (wk->data != nullptr) {
            ss.ple.w.key_codes = (const uint8_t*) wk->data;
            ss.ple.w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
        }
        if (o.native_ple_key && wk->quantized()) {
            if (!wk->native_data || (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 &&
                                     wk->native_type != 8) || !wk->native_q8_1) {
                std::fprintf(stderr, "strata generate: native PLE key is absent or incompatible\n");
                return false;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
            ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;
        // The conv1d kernel reads F16, so this cast is a claim about the pack's storage.  A checkpoint that keeps
        // the tensor F32 (Q8_0, UD-Q4_K_XL) would hand the kernel the low halves of the f32 words - not an error,
        // a plausible wrong layer-1 routing.  tools/iq_pack.py narrows it (index kind 3); a pack that did not is
        // refused here (#255, gopinath87607).  F16 is index kind 5 or 3 (F16InF32) in a native pack and kind 0
        // (verbatim 2-byte F16) in the canonical Q2_0 pack; BF16 (kind 4) has the same size and is not F16.
        const bool f16 = wc->kind == strata::core::WeightKind::F16InF32 ||
                         (wc->kind == strata::core::WeightKind::Verbatim && wc->code_bits == 0);
        if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
            std::fprintf(stderr, "strata generate: blk.1.ple_conv1d.weight is not stored as F16 (pack index kind %d, "
                                 "%llu B for %lld values); the PLE conv1d kernel reads F16 - repack with "
                                 "tools/iq_pack.py\n",
                         (int) wc->kind, (unsigned long long) wc->bytes, (long long) wc->elements);
            return false;
        }
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        return true;
}

int SetupPle(PleCtx& ctx) {
    const strata::program::Options& o = ctx.o;
    const strata::core::ModelGeometry& g = ctx.g;
    (void) g;
    strata::core::SessionState& ss = ctx.ss;
    const strata::kernels::PleConsts& consts = ctx.ple_consts;
    std::string& err = ctx.err;
    auto& ple_table = ctx.ple.table;
    auto& ple_lock_by_policy = ctx.ple.lock_by_policy;
    auto& ple_emb_host = ctx.ple.emb_host;
    auto& ple_emb_dev = ctx.ple.emb_dev;
    auto& ple_scratch = ctx.ple.scratch;
        if (!o.ple_gguf.empty()) {
            strata::kernels::PleIoOptions pio;
            pio.mode = o.ple_io == "mmap" || o.ple_io == "ram" ? strata::kernels::PleIo::Mmap : strata::kernels::PleIo::Direct;
            pio.lock = o.ple_io == "ram";
            const auto tpl = Clock::now();
            pio.max_inflight = (uint32_t) o.ple_inflight;
            pio.cache_rows = (uint64_t) o.ple_row_cache;
            pio.io_thread = !o.ple_sync_submit;
            // Keep the SSD awake while rows are being asked for (PleReader::set_keepalive): some SSDs stall the first
            // reads 50-150 ms after ~250 ms without a command.  STRATA_SSD_KEEPALIVE = ms without a read before one
            // page is read anyway (default 100, 0 = off), STRATA_SSD_KEEPALIVE_WINDOW = seconds after the last row
            // request that this goes on (default 60; then the SSD may sleep until the next request).
            {
                const char* ka = std::getenv("STRATA_SSD_KEEPALIVE");
                const char* kw = std::getenv("STRATA_SSD_KEEPALIVE_WINDOW");
                pio.keepalive_ms = ka != nullptr && *ka ? std::clamp(std::atof(ka), 0.0, 10000.0) : 100.0;
                pio.keepalive_window_s = kw != nullptr && *kw ? std::clamp(std::atof(kw), 1.0, 86400.0) : 60.0;
                if (pio.mode != strata::kernels::PleIo::Direct || !pio.io_thread) pio.keepalive_ms = 0;
            }
            if (!ple_table.open(o.ple_gguf, err, pio)) {
                std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                return 1;
            }
            // 0.2.7 (R9700 measurement): keep the table resident in RAM when the PC can afford it.  The rows of a
            // prompt token are random 90 B reads in a 28.8 GB table, so even a cached direct read pays ~100 us a
            // token and a mapped read pays a minor fault a row.  Measured on p620 (R9700, IQ3_S, 8K prompt, 24576
            // expert pairs of which 13207 resident): PLE block 845 ms direct / 451 ms mmap / 132 ms resident,
            // prompt 2125 / 2368 / 2611 tok/s, and the answer md5 was identical in all three.  The RAM cost is the
            // table itself; the policy needs 8 GiB of headroom on top of it (available_host_bytes accounts for
            // cgroups and --memory-limit-mib), an explicit --ple-io always wins, and STRATA_PLE_AUTO_RAM=0 turns it off.
            // The expert arena is filled AFTER this point and wants its own RAM (51 GiB for IQ3_S), so the table is admitted
            // only when RAM holds table + arena + headroom (strata/core/ple_residency.hpp).  Measured on the 64 GB RTX 5070 PC
            // (2026-10-26): table + 8 GiB alone admitted it, the table's lock took the lockable memory and the expert load
            // died with error 1453 (ERROR_WORKING_SET_QUOTA).
            bool ple_auto_ram = false;
            if (pio.mode == strata::kernels::PleIo::Direct && !o.ple_io_explicit) {
                const strata::kernels::PleIoOptions direct_pio = pio;
                const char* auto_ram = std::getenv("STRATA_PLE_AUTO_RAM");
                bool allowed = strata::core::ple_auto_ram_allowed(auto_ram, strata::qwen_defaults_026());
    #if defined(__APPLE__)
                // Not on the Mac unless asked (STRATA_PLE_AUTO_RAM=1): unified memory with the experts mapped from the file cache.  M5 Max,
                // IQ3_S, 3 interleaved pairs: with the 26.8 GiB table locked, a cold 4K prompt after decode work is 10.6% slower (-10.7 -10.6
                // -10.0) than the same build with direct reads, the footprint is 42 GB against 15 and free memory dips to 19 GB against 46;
                // decode is the same (+0.2..0.6% median, inside the spread).  The Mac had direct reads until sample_host_memory learned
                // to read macOS RAM (the conversation cache fix), which let this policy fire there.
                if (!(auto_ram && std::string(auto_ram) == "1")) allowed = false;
    #endif
                const uint64_t need = ple_table.table_bytes();
                const auto available = strata::core::available_host_bytes();
                uint64_t experts_ram = 0;   // every routed expert's blob, the arena the engine copies into RAM at start
                {
                    const auto& elay = strata::kernels::cpu::expert_layout();
                    for (int64_t l = 0; l < elay.n_layers; ++l)
                        experts_ram += elay.blob_bytes(l) * (uint64_t) elay.n_expert;
                }
                if (allowed && need > 0 && strata::core::ple_resident_admit(available, need, experts_ram, 8ull << 30)) {
                    ple_table.close();
                    pio.mode = strata::kernels::PleIo::Mmap;
                    pio.lock = true;
                    pio.keepalive_ms = 0;
                    std::string ram_err;
                    if (ple_table.open(o.ple_gguf, ram_err, pio)) {
                        ple_auto_ram = true;
                        ple_lock_by_policy = ple_table.locked();
                        std::fprintf(stderr, "strata generate: --ple-io ram chosen by the residency policy (the table is "
                                             "%.1f GiB, the expert arena still to fill %.1f GiB and %.1f GiB of RAM is available; "
                                             "STRATA_PLE_AUTO_RAM=0 keeps the direct reads, --ple-io direct forces them)\n",
                                     (double) need / (1ull << 30), (double) experts_ram / (1ull << 30),
                                     (double) *available / (1ull << 30));
                    } else {
                        // Back to what was asked for; a table that cannot be mapped must not stop the engine.
                        std::fprintf(stderr, "strata generate: resident PLE table failed (%s); keeping direct reads\n",
                                     ram_err.c_str());
                        pio = direct_pio;
                        if (!ple_table.open(o.ple_gguf, err, pio)) {
                            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                            return 1;
                        }
                    }
                }
            }
            // Recommend, never force: when the default direct reads measure slow, switch to the mapped reads (40-100x
            // faster on the reporters' drives); an explicit --ple-io direct is kept and only warned about.
            if (pio.mode == strata::kernels::PleIo::Direct && std::getenv("STRATA_PLE_PROBE") == nullptr) {
                constexpr double kSlowRowsPerS = 15000.0;   // ~60 MB/s of 4 KiB pages; a healthy NVMe is >100k
                const double rps = ple_direct_rows_per_s(ple_table);
                if (rps >= kSlowRowsPerS)
                    std::fprintf(stderr, "strata generate: PLE direct read probe: %.0f rows/s (fine)\n", rps);
                if (rps > 0 && rps < kSlowRowsPerS) {
                    // #1984 #1971 #2040: on no platform is the switch made on its own.  Windows: the mapped reads stalled prompts (the first chunk waits for 16 serial page faults
                    // a token from a cold table with no progress mark).  Linux SATA SSD: the 15K rows/s bar is NVMe-calibrated, a SATA SSD
                    // tops out at 10-14K with direct's 16 reads in flight and mapped reads were 7x slower.  The switch is only made when asked for
                    // (STRATA_PLE_AUTO_MMAP=1, the 0.1.42 behaviour); otherwise the slow probe warns and direct is kept.
                    bool auto_mmap = !o.ple_io_explicit;
                    if (const char* am = std::getenv("STRATA_PLE_AUTO_MMAP"); am == nullptr || std::atoi(am) == 0) auto_mmap = false;
                    if (auto_mmap) {
                        std::fprintf(stderr, "strata generate: --ple-io direct measures slow here (%.0f rows/s, about %.0f MB/s of "
                                             "random 4 KiB reads): using --ple-io mmap instead (the OS file cache holds the pages; "
                                             "--ple-io direct forces the old mode, --ple-io ram keeps the table in RAM)\n",
                                     rps, rps * 4096.0 / 1e6);
                        ple_table.close();
                        pio.mode = strata::kernels::PleIo::Mmap;
                        pio.keepalive_ms = 0;
                        if (!ple_table.open(o.ple_gguf, err, pio)) {
                            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                            return 1;
                        }
                    } else {
                        std::fprintf(stderr, "strata generate: WARNING: --ple-io direct measures slow here (%.0f rows/s, about %.0f "
                                             "MB/s of random 4 KiB reads): a prompt can spend minutes reading layer 1 and trip the "
                                             "stall watchdog (#1425, #1629). --ple-io mmap was 40-100x faster on some DRAM-less NVMe drives but 7x slower on a SATA SSD (#2040), so it is not chosen for you; "
                                             "--ple-io ram needs the RAM for the table%s\n", rps, rps * 4096.0 / 1e6,
                                     o.ple_io_explicit ? "" : " (kept direct: pass --ple-io mmap or --ple-io ram to change it; in a config file's \"args\" they are two entries: \"--ple-io\", \"mmap\")");
                    }
                }
            }
    #if !defined(_WIN32)
            if (pio.mode == strata::kernels::PleIo::Direct) {
                // #605: --ple-io direct's random reads (up to --ple-inflight at once) are for SSDs; a rotational disk
                // can take longer than the stall watchdog's 60 s for one prompt chunk's rows.  Recommended, not forced.
                std::string dev;
                if (!ctx.under_wddm() && on_rotational_disk(o.ple_gguf, dev) == 1)   // (WSL's virtual disk says rotational)
                    std::fprintf(stderr, "strata generate: WARNING: the n-gram table (%s) is on a rotational disk (%s): "
                                         "--ple-io direct reads it at random and can stall a prompt for minutes (#605). "
                                         "--ple-io ram (it then needs RAM for the table) or the model on an SSD is "
                                         "recommended\n", o.ple_gguf.c_str(), dev.c_str());
            }
    #endif
            // the memory guard credits the process's own mapped file pages back only when they are not locked (conversation_memory.hpp)
            strata::core::set_locked_own_file_bytes(ple_table.locked() ? ple_table.table_bytes() : 0);
            if (pio.lock)
                std::fprintf(stderr, "strata generate: PLE table %s (%s) in %.1f s\n",
                             ple_table.locked() ? "locked in RAM" : "loaded (not locked)",
                             ple_auto_ram ? "--ple-io ram chosen by the residency policy" : "--ple-io ram",
                             std::chrono::duration<double>(Clock::now() - tpl).count());
            if (pio.keepalive_ms > 0)
                std::fprintf(stderr, "strata generate: the SSD is kept awake while rows are read: one page of the table after "
                                     "%.0f ms without a read, until %.0f s after the last request "
                                     "(STRATA_SSD_KEEPALIVE=0 turns it off)\n", pio.keepalive_ms, pio.keepalive_window_s);
            else if (pio.mode == strata::kernels::PleIo::Direct)
                std::fprintf(stderr, "strata generate: SSD keep-alive off: the SSD may fall asleep between reads\n");
            if (!WirePle(ss, o, ctx.wt)) return 1;
            ss.ple.consts = consts;
            for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {   // the hash may only reach rows the table has
                if (consts.offset[h] + consts.vocab[h] > ple_table.rows()) {
                    std::fprintf(stderr, "strata generate: PLE head %d reaches row %llu but the table has %llu rows (the model file's hash constants do not fit its PLE table)\n",
                                 h, (unsigned long long) (consts.offset[h] + consts.vocab[h]), (unsigned long long) ple_table.rows());
                    return 1;
                }
            }
            if (o.ple_delay_us > 0) ple_table.set_injected_delay_us(o.ple_delay_us);
            ss.ple.table = &ple_table;
            ss.ple.token = &ss.ple_token;
            ss.ple.prev = ss.ple_prev;
            // `ss.ple.hist` and the ready() check wait for `session_init`, which carves the history - the session is
            // now allocated after the layer-split search (see the carve), and the wiring lands there
            ss.ple.emb_host = ple_emb_host.data();
            if (cudaMalloc((void**) &ple_emb_dev, (size_t) strata::kernels::NG_N_EMBD * 4) != cudaSuccess ||
                cudaMalloc((void**) &ple_scratch, strata::core::ple_run_scratch_bytes()) != cudaSuccess) {
                std::fprintf(stderr, "strata generate: the PLE buffers failed\n");
                return 1;
            }
            ss.ple.emb_dev = ple_emb_dev;
            ss.ple.scratch = ple_scratch;
        } else {
            std::fprintf(stderr,
                         "strata generate: PLE OFF by explicit --no-ple diagnostic request.\n"
                         "  The tokens below are NOT this model's; this is only useful for A/B measurement.\n");
        }
    return 0;
}

}  // namespace strata::program::serve::startup
