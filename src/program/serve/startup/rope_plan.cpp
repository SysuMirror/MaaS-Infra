// src/program/serve/startup/rope_plan.cpp - geometry + rope planning extracted from generate.cpp.
#include "strata/program/serve/startup/rope_plan.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/builtin_plugins.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/model_plugin.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace strata::program::serve::startup {

int LoadGeometryAndPlanRope(GeometryRopeCtx& ctx) {
    const strata::program::Options& o = ctx.o;
    strata::core::ModelGeometry& g = ctx.g;
    int64_t& K = ctx.top_k;
    strata::kernels::PleConsts& ple_consts_run = ctx.ple_consts;
    strata::kernels::RopeScaling& rope_cfg = ctx.rope_cfg;
    (void) g; (void) K; (void) ple_consts_run; (void) rope_cfg;
            // The model file's rope keys (llama.cpp's names under the arch prefix), when it carries any - the
            // artifact today ships none, so this is a no-op defaults channel for future fine-tunes.
            std::string gguf_rope_type;
            double gguf_rope_base = 0, gguf_rope_factor = 0, gguf_rope_orig_ctx = 0;
            if (!o.native_preset.empty()) {
                // The geometry is the model file's (core::geometry_from_gguf: every "<arch>.*" shape key), checked
                // against the shapes this engine's kernels are built for.  The expert count and top-k are run-time
                // sizes: a pruned variant (GSQ-RCO Coder) ships fewer experts than the canonical 512x10.
                try {
                    strata::GgufFile model_gguf(o.native_shards.front());   // the metadata shard
                    // [DEC-4] WeightLoader hooks are called through the active Model Plugin when installed
                    // (Qwen4's read_geometry/unsupported_geometry delegate to the shared family_layout tables);
                    // spec-only builds fall back to the direct helpers with identical behaviour.
                    const auto* active_plugin = strata::core::ModelPluginRegistry::instance().find(
                        strata::core::resolve_plugin_id_for_geometry(strata::core::kGeometryName));
                    std::string gerr;
                    if (active_plugin != nullptr && active_plugin->weights.read_geometry) {
                        gerr = active_plugin->weights.read_geometry(model_gguf, g, &K);
                    } else if (!strata::core::geometry_from_gguf(model_gguf, g, K, gerr)) {
                        gerr = gerr;  // geometry_from_gguf already filled err
                        if (gerr.empty()) gerr = "geometry_from_gguf failed";
                    }
                    if (!gerr.empty()) {
                        std::fprintf(stderr, "strata generate: %s\n", gerr.c_str());
                        return 1;
                    }
                    const std::string mismatch =
                        (active_plugin != nullptr && active_plugin->weights.unsupported_geometry)
                            ? active_plugin->weights.unsupported_geometry(g)
                            : strata::core::compiled_geometry_mismatch(g);
                    if (!mismatch.empty()) {
                        std::fprintf(stderr, "strata generate: %s: %s\n", o.native_preset.c_str(), mismatch.c_str());
                        return 1;
                    }
                    const std::string p = std::string(strata::model_family_arch(g.family)) + ".";
                    if (const strata::MetaValue* v = model_gguf.get(p + "rope.freq_base")) gguf_rope_base = v->num();
                    if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.type")) gguf_rope_type = v->s;
                    if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.factor")) gguf_rope_factor = v->num();
                    if (const strata::MetaValue* v = model_gguf.get(p + "rope.scaling.original_context_length"))
                        gguf_rope_orig_ctx = v->num();
                    // The PLE hash constants (multipliers, head sizes, head offsets) when the file carries them; the artifact's
                    // own values stay the default for a file that does not.
                    {
                        auto arr = [&](const char* k, std::vector<uint64_t>& out) {
                            const strata::MetaValue* v = model_gguf.get(p + k);
                            if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
                            for (const strata::MetaValue& e : v->items) out.push_back(e.u);
                            return true;
                        };
                        std::vector<uint64_t> pm, pv, po;
                        const bool a1 = arr("ple.layer_multipliers", pm), a2 = arr("ple.head_vocab_sizes", pv), a3 = arr("ple.head_offsets", po);
                        if (a1 || a2 || a3) {
                            std::string perr;
                            if (!(a1 && a2 && a3) || !strata::kernels::ple_consts_from_arrays(pm, pv, po, 0, ple_consts_run, perr)) {
                                std::fprintf(stderr, "strata generate: %s: the PLE hash constants in the model file are not usable: %s\n",
                                             o.native_preset.c_str(), (a1 && a2 && a3) ? perr.c_str() : "one of the three arrays is missing");
                                return 1;
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "strata generate: reading the model's geometry from %s: %s\n",
                                 o.native_preset.c_str(), e.what());
                    return 1;
                }
            }
            using RST = strata::kernels::RopeScalingType;
            if (!o.rope_scaling.empty()) {
                // the early validation pinned the spelling; `none` here is the CLI opting OUT of the model file's keys
                if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
                else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
                else rope_cfg.type = RST::None;
            } else if (!gguf_rope_type.empty()) {
                if (gguf_rope_type == "linear") rope_cfg.type = RST::Linear;
                else if (gguf_rope_type == "yarn") rope_cfg.type = RST::YaRN;
                else if (gguf_rope_type != "none") {
                    std::fprintf(stderr, "strata generate: %s carries rope.scaling.type '%s' - none, linear or yarn only\n",
                                 o.native_preset.c_str(), gguf_rope_type.c_str());
                    return 2;
                }
            }
            if (o.rope_scale > 0) rope_cfg.factor = o.rope_scale;            // an explicit factor, 1 included
            else if (gguf_rope_factor > 1.0) rope_cfg.factor = gguf_rope_factor;
            if (o.rope_freq_base > 0) rope_cfg.freq_base = o.rope_freq_base;
            else if (gguf_rope_base > 1.0) rope_cfg.freq_base = gguf_rope_base;
            if (o.yarn_orig_ctx > 0) rope_cfg.orig_ctx = o.yarn_orig_ctx;
            else if (gguf_rope_orig_ctx >= 1) rope_cfg.orig_ctx = gguf_rope_orig_ctx;
            rope_cfg.freq_scale_in = o.rope_freq_scale;
            rope_cfg.ext_factor = o.yarn_ext_factor >= 0 ? o.yarn_ext_factor
                                                         : (rope_cfg.type == RST::YaRN ? 1.0 : 0.0);
            rope_cfg.attn_factor = o.yarn_attn_factor;
            rope_cfg.beta_fast = o.yarn_beta_fast;
            rope_cfg.beta_slow = o.yarn_beta_slow;
            if (rope_cfg.type == RST::None) {
                // none is the trained rotation, exactly: the scaling knobs are inert (the table builder and
                // `kernel_args` ignore them), and resetting them keeps the logged/queried config honest.  Only the
                // frequency base survives - it is the rotation itself, not a scaling knob.
                const bool knobs = o.rope_scale > 1.0 || o.rope_freq_scale > 0 || o.yarn_ext_factor > 0 ||
                                   o.yarn_attn_factor != 1.0;
                const double base = rope_cfg.freq_base;
                rope_cfg = strata::kernels::RopeScaling{};
                rope_cfg.freq_base = base;
                if (knobs)
                    std::fprintf(stderr, "strata generate: note: no rope scaling is active (none), so --rope-scale, "
                                         "--rope-freq-scale and the --yarn-* knobs have no effect\n");
            }
            // THE RESOLVED CONFIG IS VALIDATED AS A WHOLE, with the one rule every rotation site also applies
            // (rope_scaling.hpp): the CLI ranges above cannot see a model-file value, nor a combination such as a
            // --rope-freq-scale that turns the resolved factor non-finite.
            if (const char* why = strata::kernels::rope_scaling_invalid(rope_cfg)) {
                std::fprintf(stderr, "strata generate: invalid rope scaling configuration: %s (type %s, factor %g, "
                                     "freq_scale %g, base %g, original context %g)\n",
                             why, rope_cfg.type == RST::YaRN ? "yarn" : rope_cfg.type == RST::Linear ? "linear" : "none",
                             rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.orig_ctx);
                return 2;
            }
            strata::kernels::rope_scaling_set(rope_cfg);
            if (rope_cfg.type != RST::None) {
                const char* tn = rope_cfg.type == RST::YaRN ? "yarn" : "linear";
                std::fprintf(stderr,
                             "strata generate: rope scaling %s, factor %.6g (freq_scale %.6g, base %.6g, mscale %.6f), "
                             "--max-context %lld against a trained context of %.0f\n",
                             tn, rope_cfg.factor, rope_cfg.freq_scale(), rope_cfg.freq_base, rope_cfg.mscale(),
                             (long long) o.max_context, rope_cfg.orig_ctx);
                if ((double) o.max_context <= rope_cfg.orig_ctx)
                    std::fprintf(stderr,
                                 "strata generate: note: the context is within the trained %.0f - no position needs the "
                                 "extension, and the resolved scaling still applies to every angle\n",
                                 rope_cfg.orig_ctx);
                // only when there IS a magnitude correction: YaRN's log term (ext_factor != 0) or an explicit
                // --yarn-attn-factor; plain linear (mscale 1) has none, and saying otherwise was TODO 22
                if (rope_cfg.mscale() != 1.0)
                    std::fprintf(stderr,
                                 "strata generate: note: the %s magnitude correction scales cos and sin by %.6f "
                                 "at every position\n",
                                 rope_cfg.type == RST::YaRN ? "YaRN" : "--yarn-attn-factor", rope_cfg.mscale());
            }
    return 0;
}

}  // namespace strata::program::serve::startup
