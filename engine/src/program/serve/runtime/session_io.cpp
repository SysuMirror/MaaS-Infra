// src/program/serve/runtime/session_io.cpp - serve session identity + SAVE/RESTORE handler.
//
// [DEC-3 2026-12-16] Extracted verbatim from engine_main's session_identity lambda and SAVE/RESTORE
// command body.  Behaviour, protocol lines and side effects are unchanged.
#include "strata/program/serve/runtime/session_io.hpp"

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/session.hpp"
#include "strata/core/session_save_reclaim.hpp"
#include "strata/core/verify.hpp"
#include "strata/program/serve_telemetry.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::serve::runtime {

bool BuildSessionIdentity(SessionIdentityCtx& ctx, strata::core::SessionFileIdentity& id, std::string& e,
                          const std::function<void()>& next_file) {
    const strata::program::Options& o = ctx.o;
    const strata::kernels::RopeScaling& rope_cfg = ctx.rope_cfg;
    const uint64_t cvec_digest = ctx.cvec_digest;
    (void) o; (void) rope_cfg; (void) cvec_digest;
            if (!ctx.model_fp) {
                // what the loaders actually resolved: the CLI inputs, the pack's files and - from the expert source
                // itself - every file its experts were read from (native_experts.txt can name GGUFs per layer/role)
                strata::core::SessionInputs in;
                in.native_shards = o.native_shards;
                in.native_dense = o.native_dense_gguf;
                in.native_head = o.native_head_shards;
                in.embedding = o.embd_gguf;
                in.ple = o.ple_gguf;
                in.pack = o.pack;
                in.mtp = o.mtp.empty() ? std::string() : o.mtp + "/dense.bin";
                if (ctx.expert_model_inputs) in.experts = ctx.expert_model_inputs();
                std::vector<strata::core::SessionModelFile> files = strata::core::session_model_inputs(in);
                // the pack's other files the loader reads (weights.cpp, expert_layout.cpp)
                if (!o.pack.empty()) {
                    for (const char* n : {"index.txt", "dense.bin"}) files.push_back({std::string("pack ") + n, o.pack + "/" + n});
                    for (const char* n : {"embd.bin", "extra.bin", "manifest.json"})
                        files.push_back({std::string("pack ") + n, o.pack + "/" + n, true});
                    if (!ctx.has_expert_source) files.push_back({"pack experts.bin", o.pack + "/experts.bin", true});
                }
                if (!o.mtp.empty()) {
                    for (const char* n : {"dense.txt", "experts.bin"}) files.push_back({std::string("mtp ") + n, o.mtp + "/" + n});
                    files.push_back({"mtp draft_vocab.bin", o.mtp + "/draft_vocab.bin", true});
                }
                uint64_t fp = 0;
                // each file is one blocking read of at most 2 MiB (head and tail): announced before it starts
                if (next_file) next_file();
                if (!strata::core::session_model_fingerprint(files, fp, e, next_file))
                    return false;
                ctx.model_fp = fp;
            }
            if (!ctx.config_fp) {
                strata::core::SessionConfig c;
                c.engine_version = STRATA_VERSION;
#if defined(STRATA_USE_HIP)
                c.backend = "hip";
#else
                c.backend = "cuda";
#endif
                c.kv = o.kv;
                c.max_context = o.max_context;
                c.kv_resident = o.kv_resident;
                c.mtp_window = o.mtp.empty() ? -1 : o.mtp_window;
                const char* rot = std::getenv("STRATA_KV_ROT");
                c.kv_rot = rot != nullptr && rot[0] == '1';
                c.rope = {(int64_t) rope_cfg.type, rope_cfg.freq_base, rope_cfg.factor, rope_cfg.freq_scale(),
                          rope_cfg.orig_ctx, rope_cfg.ext_factor, rope_cfg.attn_factor, rope_cfg.beta_fast,
                          rope_cfg.beta_slow};
                c.cvec = cvec_digest;
                c.switches = {
                    {"no_ple", o.no_ple}, {"native_bf16", o.native_bf16}, {"native_bf16_extra", o.native_bf16_extra},
                    {"native_ple_key", o.native_ple_key}, {"native_moe_combine", o.native_moe_combine},
                    {"native_gdn", o.native_gdn}, {"native_flash_attn_short", o.native_flash_attn_short},
                    {"native_qsa_indexer", o.native_qsa_indexer}, {"native_qsa", o.native_qsa},
                    {"native_rope", o.native_rope}, {"native_ple_postops", o.native_ple_postops},
                    {"native_router", o.native_router}, {"cpu_oracle_q8_0", o.cpu_oracle_q8_0},
                    {"gr_fp32_activations", o.gr_fp32_activations}, {"gr_native_mmvf", o.gr_native_mmvf},
                    {"native_preset", !o.native_preset.empty()}, {"shared_late", o.shared_late},
                    {"keep_canonical", o.keep_canonical}, {"no_fused_gr", o.no_fused_gr},
                    {"no_fast_attn", o.no_fast_attn}, {"no_fused_gdn", o.no_fused_gdn},
                    {"no_fast_select", o.no_fast_select}, {"vision", o.vision}};
                ctx.config_fp = strata::core::session_config_fingerprint(c);
            }
            id.model = *ctx.model_fp;
            id.config = *ctx.config_fp;
            return true;
    return true;
}

bool HandleSessionFileCommand(SessionIoContext& ctx, const std::string& line) {
    const strata::program::Options& o = ctx.o;
    const strata::core::ModelGeometry& g = ctx.g;
    strata::core::Verifier& ver = ctx.ver;
    strata::core::SessionState& ss = ctx.ss;
    strata::core::MtpDrafter& mtp = ctx.mtp;
    auto& conversations = ctx.conversations;
    auto& live = ctx.live;
    auto& live_imgs = ctx.live_imgs;
    auto& checks = ctx.checks;
    auto& live_ok = ctx.live_ok;
    auto& cvec_cached = ctx.cvec_cached;
    auto& nan_flush = ctx.nan_flush;
    auto& tail_ckpt_len = ctx.tail_ckpt_len;
    auto& check_clock = ctx.check_clock;
    strata::program::ParkPoolsBudget& pools_budget = ctx.pools_budget;
    const bool multi_gpu = ctx.multi_gpu;
    auto kvg_ensure = ctx.kvg_ensure;
    auto adapt_quiesce = ctx.adapt_quiesce;
    std::string& err = ctx.err;
    using strata::program::ram_note;
    (void) g; (void) mtp;
                const bool save = line[0] == 'S';
                const std::string path = line.substr(save ? 5 : 8);
                const auto t0 = std::chrono::steady_clock::now();
                auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
                auto refuse = [&](const std::string& why, strata::core::SessionError kind = strata::core::SessionError::invalid,
                                  bool published = false) {
                    std::fprintf(stderr, "strata serve: session %s %s: %s\n", save ? "save" : "restore", path.c_str(),
                                 why.c_str());
                    std::string one = why;   // one protocol line
                    for (char& c : one) if (c == '\n' || c == '\r') c = ' ';
                    std::printf("SERR %s %d %s\n", strata::core::session_error_name(kind), published ? 1 : 0, one.c_str());
                    std::fflush(stdout);
                    err.clear();
                };
                auto moving = [&](uint64_t done, uint64_t total) {
                    strata::core::progress_at(save ? "writing a session file, MiB" : "reading a session file, MiB",
                                              (int64_t) (done >> 20));
                    strata::core::progress_allow(0);   // a block moved: the ordinary watchdog limit again, and a beat
                    std::printf("SESSION %llu %llu\n", (unsigned long long) done, (unsigned long long) total);
                    std::fflush(stdout);
                };
                // a step that blocks in one call: its explicit allowance, on both sides, announced before it starts
                auto blocking = [&](const char* phase, uint64_t bytes) {
                    const int64_t s = strata::core::session_phase_limit_s(bytes);
                    strata::core::progress_at(phase);
                    strata::core::progress_allow(s);
                    std::printf("SWAIT %s %lld\n", phase, (long long) s);
                    std::fflush(stdout);
                };
                strata::core::progress_at(save ? "saving a session" : "restoring a session");
                // the background copy of the last turn checkpoint (STRATA_CKPT_ASYNC) lands before anything below copies, frees
                // or writes the checkpoints (a join inside the session file writer would match only the copy of a checkpoint)
                strata::core::conversation_checkpoint_join(nullptr);
                strata::core::conversation_park_join();   // (STRATA_PARK_ASYNC: the last park's K/V)
                if (path.empty()) { refuse("missing path"); return true; }
                if (!ctx.has_stages || multi_gpu) { refuse("session files do not support --layer-split"); return true; }
                if (o.peer_device >= 1) { refuse("session files do not support --peer-device"); return true; }
                if (o.batch > 0) { refuse("session files do not support --batch (parallel requests)"); return true; }
                if (o.prompt_cache <= 0) { refuse("session files need --prompt-cache > 0"); return true; }
                if (!ver.wait_commit(err)) {
                    std::printf("ERR %s\n", err.c_str());
                    return false;
                }
                strata::core::SessionFileIdentity id;
                try {
                    if (!ctx.session_identity(id, err, [&] { blocking("fingerprint", 2u << 20); })) {
                        refuse(err, strata::core::SessionError::io);
                        return true;
                    }
                } catch (const std::bad_alloc&) {
                    refuse("session identity: out of memory", strata::core::SessionError::memory);
                    return true;
                } catch (const std::exception& e) {
                    refuse(std::string("session identity: ") + e.what(), strata::core::SessionError::io);
                    return true;
                }
                if (save) {
                    if (!ctx.has_live_session()) { refuse("no complete session to save"); return true; }
                    size_t bytes = 0, kept = 0;
                    double capture_ms = 0;
                    try {
                        // RAM PREFLIGHT for the save (not a reservation), BEFORE anything is copied: the deepest
                        // checkpoint is chosen by reference, and the copies it will take (the list below and the one
                        // in `meta`), the copied live running state with its tokens and images, the K/V source
                        // directory and the 16 MiB write buffer are asked for above the parking floor.  Only the
                        // deepest checkpoint goes to disk (the next turn's resume point); the K/V is streamed from
                        // the authoritative pools straight into the file, without a full host capture.
                        strata::core::SessionSaveLive sl;
                        {
                            strata::core::ConversationStateSizes z;
                            std::string why;
                            uint64_t state = UINT64_MAX;   // unknown sizes: the preflight refuses rather than guesses
                            if (strata::core::conversation_session_sizes(g, ss, z, why)) {
                                const uint64_t q = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0);
                                const uint64_t per = (uint64_t) z.tail + z.dead + z.block_pos;
                                if (q == 0 || per <= (UINT64_MAX - z.gdn - z.ple) / q) state = z.gdn + z.ple + q * per;
                            }
                            sl.state_bytes = state;
                            sl.tokens = live.size();
                            sl.images = live_imgs.size();
                            sl.kv_layers = (uint64_t) std::max<int64_t>(ss.qsa_alloc, 0) + 1;
                        }
                        const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                        pools_budget.shrink((size_t) -1);   // (the park pools' idle memory goes back before the RAM checks of a session save)
                        if (o.session_save_reclaim) {
                            const auto freed = strata::core::session_save_reclaim(
                                checks, conversations, sl, floor, strata::core::available_host_bytes);
                            if (freed.bytes || freed.checkpoints || freed.parked) {
                                // A removed tail must not mark a later checkpoint at this length as a tail.
                                if (tail_ckpt_len >= 0 && std::none_of(checks.begin(), checks.end(), [&](const auto& c) {
                                        return int64_t(c.ids.size()) == tail_ckpt_len;
                                    })) tail_ckpt_len = -1;
                                std::fprintf(stderr, "strata serve: save reclaimed %zu checkpoints, %zu parked, "
                                                     "%zu host bytes; checking RAM again\n",
                                             freed.checkpoints, freed.parked, freed.bytes);
                            }
                        }
                        auto admit = [&](uint64_t need, std::string& why) {
                            const auto mem = strata::core::sample_host_memory();
                            const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                            if (strata::core::conversation_memory_admit(avail, need, floor)) return true;
                            why = "not enough RAM to save the session (" +
                                  (need == UINT64_MAX ? std::string("unknown") : std::to_string(need >> 20)) +
                                  " MiB plus a floor of " + std::to_string((long long) o.conversation_cache_min_free_mib) +
                                  " MiB needed, " + ram_note(mem) + ")";
                            return false;
                        };
                        std::vector<ConvCheckpoint> disk_checks;
                        std::string why;
                        if (!strata::core::session_save_checkpoints(checks, sl, admit, disk_checks, why)) {
                            refuse(why, strata::core::SessionError::memory);
                            return true;
                        }
                        kept = disk_checks.size();
                        const strata::core::ConversationView view{live, live_imgs, disk_checks, cvec_cached};
                        strata::core::SavedConversation meta;
                        std::vector<strata::core::SessionKvSource> sources;
                        // the live running state comes off the device in one synchronous copy
                        blocking("capture", sl.state_bytes == UINT64_MAX ? 0 : sl.state_bytes);
                        if (!strata::core::conversation_snapshot_sources(meta, sources, view, ss, g, mtp.kv_state(),
                                                                         err)) {
                            refuse(err, strata::core::SessionError::io);
                            return true;
                        }
                        capture_ms = ms();
                        strata::core::SessionWriteOptions wo;
                        wo.min_free_bytes = (uint64_t) o.session_min_free_mib << 20;
                        wo.progress = moving;
                        wo.phase = blocking;
                        strata::core::SessionStatus st;
                        if (!strata::core::session_file_write(path, meta, sources, id, bytes, err, wo, &st)) {
                            refuse(err, st.error, st.published);
                            return true;
                        }
                        if (st.dir_flush_unsupported)
                            std::fprintf(stderr, "strata serve: session saved to %s; this filesystem cannot flush a "
                                                 "folder, so the new name is not flushed\n", path.c_str());
                    } catch (const std::bad_alloc&) {
                        refuse("not enough RAM to save the session", strata::core::SessionError::memory);
                        return true;
                    }
                    std::fprintf(stderr, "strata serve: session saved %zu tokens, %zu of %zu checkpoints, %zu bytes to %s "
                                 "in %.1f ms (state %.1f ms)\n", live.size(), kept, checks.size(), bytes,
                                 path.c_str(), ms(), capture_ms);
                    std::printf("SAVED %zu %zu %.1f\n", live.size(), bytes, ms());
                } else {
                    strata::core::SavedConversation image;
                    size_t bytes = 0;
                    try {
                        // bounds this session can ever restore (geometry, layer range, tokens, checkpoints, every
                        // state and K/V part), checked as the file is parsed and before each array is allocated; the
                        // file size follows from them.  The RAM the parse needs at its peak is asked first.
                        strata::core::SessionReadLimits limits;
                        limits.progress = moving;
                        const uint64_t floor = (uint64_t) o.conversation_cache_min_free_mib << 20;
                        pools_budget.shrink((size_t) -1);   // (the park pools' idle memory goes back before the RAM checks of a session load)
                        limits.admit = [floor, &o](uint64_t need, std::string& why) {
                            const auto mem = strata::core::sample_host_memory();
                            const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
                            if (strata::core::conversation_memory_admit(avail, need, floor)) return true;
                            why = "not enough RAM to read it (" + std::to_string(need >> 20) + " MiB plus a floor of " +
                                  std::to_string((long long) o.conversation_cache_min_free_mib) + " MiB needed, " +
                                  ram_note(mem) + ")";
                            return false;
                        };
                        if (!strata::core::conversation_session_read_limits(
                                limits, ss, g, mtp.kv_state(), (uint64_t) o.max_context,
                                (uint64_t) std::max(o.prompt_cache, 1), err)) {
                            refuse(err, strata::core::SessionError::io);
                            return true;
                        }
                        strata::core::SessionStatus st;
                        if (!strata::core::session_file_read(path, id, image, bytes, err, limits, &st)) {
                            refuse(err, st.error);
                            return true;
                        }
                    } catch (const std::bad_alloc&) {
                        refuse("not enough RAM to read the session", strata::core::SessionError::memory);
                        return true;
                    }
                    const double read_ms = ms();
                    // the whole image against this engine, still without any device write
                    blocking("validate", bytes);
                    if (!strata::core::conversation_snapshot_validate(image, ss, g, mtp.kv_state(), err)) {
                        refuse(err);
                        return true;
                    }
                    // the elastic K/V (--kv-grow) maps only the cells it has grown to: make room for the file's cells
                    if (!kvg_ensure((int64_t) image.live.ids.size() + 256, adapt_quiesce)) {
                        refuse("the K/V cannot grow to the saved conversation: no VRAM is left", strata::core::SessionError::memory);
                        return true;
                    }
                    ctx.take_reuse();   // retained K/V described the outgoing session
                    live_ok = false;
                    // host -> device in synchronous copies of the whole state: one bounded allowance
                    blocking("transfer", bytes);
                    if (strata::core::conversation_snapshot_restore(image, ss, g, mtp.kv_state(), err) !=
                        strata::core::ConversationRestore::restored) {
                        // validated above: a failure here is a transfer failure, after device writes began - never
                        // decode from a partial state; the server starts the engine again
                        std::fprintf(stderr, "strata serve: session restore %s: transfer failed: %s\n", path.c_str(),
                                     err.c_str());
                        std::printf("FATAL restoring the session file failed after the device state was changed: %s\n",
                                    err.c_str());
                        std::fflush(stdout);
                        return false;
                    }
                    live = std::move(image.live.ids);
                    live_imgs = std::move(image.live.imgs);
                    checks = std::move(image.checkpoints);
                    for (const ConvCheckpoint& c : checks) check_clock = std::max(check_clock, c.used);
                    cvec_cached = image.cvec;
                    live_ok = true;
                    if (nan_flush) {   // #879: the file replaced the poisoned session; the parked ones go (no slots here)
                        nan_flush = false;
                        const size_t n_parked = ctx.clear_parked();
                        std::fprintf(stderr, "strata serve: after non-finite logits (#879): the restored session "
                                             "replaces the live one; dropped %zu parked conversation%s\n", n_parked,
                                     n_parked == 1 ? "" : "s");
                    }
                    std::fprintf(stderr, "strata serve: session restored %zu tokens, %zu checkpoints, %zu bytes from %s "
                                 "in %.1f ms (read+check %.1f ms)\n", live.size(), checks.size(), bytes, path.c_str(),
                                 ms(), read_ms);
                    std::printf("RESTORED %zu %zu %.1f\n", live.size(), bytes, ms());
                }
                std::fflush(stdout);
    return true;
}

}  // namespace strata::program::serve::runtime
