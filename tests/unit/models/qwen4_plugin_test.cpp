// tests/unit/models/qwen4_plugin_test.cpp - DEC-4/5 contract test for the Qwen4 Model Plugin:
// ModelSpec + WeightLoaderHooks + ForwardGraphHooks + ModelOpsHooks + KernelRegistry live binding.
// Synthetic GGUF fixture only; no model weights, no GPU allocation (hooks are inspected/called at CPU level).
#include "strata/core/builtin_plugins.hpp"
#include "strata/core/kernel_registry.hpp"
#include "strata/core/model_plugin.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/program/options.hpp"
#include "../../core/gguf_fixture.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

strata::core::ModelGeometry compiled_geometry() { return strata::core::kCompiledGeometry; }

std::vector<fixture::Kv> metadata_of(const strata::core::ModelGeometry& g) {
    const std::string p = "qwen4exp.";
    std::vector<fixture::Kv> kv = {
        fixture::str("general.architecture", "qwen4exp"),
        fixture::u32(p + "block_count", (uint64_t) g.n_layers),
        fixture::u32(p + "embedding_length", (uint64_t) g.n_embd),
        fixture::u32(p + "attention.head_count", (uint64_t) g.n_head),
        fixture::u32(p + "attention.head_count_kv", (uint64_t) g.n_head_kv),
        fixture::u32(p + "attention.key_length", (uint64_t) g.head_dim),
        fixture::u32(p + "attention.value_length", (uint64_t) g.head_dim),
        fixture::u32(p + "rope.dimension_count", (uint64_t) g.n_rot),
        fixture::u32(p + "expert_count", (uint64_t) g.n_expert),
        fixture::u32(p + "expert_used_count", (uint64_t) g.n_expert_used),
        fixture::u32(p + "expert_feed_forward_length", (uint64_t) g.n_ff),
        fixture::u32(p + "expert_shared_feed_forward_length", (uint64_t) g.n_ff_shexp),
        fixture::u32(p + "ssm.conv_kernel", (uint64_t) g.ssm_d_conv),
        fixture::u32(p + "ssm.state_size", (uint64_t) g.ssm_state_size),
        fixture::u32(p + "ssm.group_count", (uint64_t) g.ssm_k_heads),
        fixture::u32(p + "ssm.time_step_rank", (uint64_t) g.ssm_v_heads),
        fixture::u32(p + "ssm.inner_size", (uint64_t) g.ssm_value_dim),
        fixture::u32(p + "full_attention_interval", (uint64_t) g.qsa_interval),
        fixture::u32(p + "attention.indexer.head_count", (uint64_t) g.idx_q_heads),
        fixture::u32(p + "attention.indexer.key_length", (uint64_t) g.idx_key_dim),
        fixture::u32(p + "attention.indexer.top_k", (uint64_t) g.idx_top_k),
        fixture::u32(p + "hyper_connection.count", (uint64_t) g.hc),
        fixture::u32(p + "hyper_connection.low_rank", (uint64_t) g.hc_lr),
        fixture::f32(p + "attention.layer_norm_rms_epsilon", (float) g.rms_eps),
        fixture::str_array("tokenizer.ggml.tokens", {"a", "b", "c", "d"}),
    };
    return kv;
}

}  // namespace

int main() {
    using namespace strata::core;
    using namespace strata;

    // 1. Builtin specs + architecture lookup (before full hook install).
    register_builtin_plugins_and_kernels();
    auto& pr = ModelPluginRegistry::instance();
    const auto* spec_only = pr.find("qwen4-35b-a3b");
    assert(spec_only != nullptr);
    assert(pr.find_by_architecture("qwen4exp") == spec_only);
    assert(pr.find_by_architecture("qwen35moe") != nullptr);
    assert(pr.find_by_architecture("qwen35moe")->spec.family == ModelFamily::Qwen35Moe);

    // 2. Full Qwen4 plugin install.
    register_qwen4_plugin();
    const auto* plugin = pr.find("qwen4-35b-a3b");
    assert(plugin != nullptr);
    assert(plugin->spec.architecture == "qwen4exp");
    assert(plugin->spec.has(kCapPle) && plugin->spec.has(kCapGdn) && plugin->spec.has(kCapHyperConnections));
    assert(plugin->spec.has(kCapQsaIndexer) && plugin->spec.has(kCapMtp) && plugin->spec.has(kCapDFlash2) &&
           plugin->spec.has(kCapVision));

    // WeightLoader hooks are installed.
    assert(plugin->weights.read_geometry);
    assert(plugin->weights.unsupported_geometry);
    assert(plugin->weights.layer_tensors);
    assert(plugin->weights.global_tensors);
    assert(plugin->weights.layout_complete);

    // ForwardGraph hooks are installed and bound to the composed layer implementation.
    assert(plugin->forward.layer_kind);
    assert(plugin->forward.gdn_layer);
    assert(plugin->forward.qsa_layer);
    assert(plugin->forward.moe_layer);
    assert(plugin->forward.block_layer_pre);
    assert(plugin->forward.block_layer_post);
    using GdnFn = bool (*)(const WeightTable&, const ModelGeometry&, int64_t, const GdnBuffers&,
                           const float*, float*, void*, std::string&);
    {
        const GdnFn* stored = plugin->forward.gdn_layer.target<GdnFn>();
        assert(stored != nullptr && *stored == &gdn_layer);
    }

    // ModelOps hook delegates capability validation.
    assert(plugin->ops.validate_options);
    {
        program::Options o;
        std::string err;
        assert(plugin->ops.validate_options(o, plugin->spec, err));
        ModelSpec no_caps;
        no_caps.id = "empty-plugin";
        o.ple_gguf = "/tmp/ple.gguf";
        assert(!plugin->ops.validate_options(o, no_caps, err));
        assert(err.find("kCapPle") != std::string::npos);
    }

    // 3. WeightLoader on a synthetic GGUF whose metadata equals the compiled geometry.
    const auto g_compiled = compiled_geometry();
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "strata-qwen4-plugin-test";
    std::filesystem::create_directories(dir);
    const std::filesystem::path meta_path = dir / "meta.gguf";
    fixture::write(meta_path, metadata_of(g_compiled), {});
    {
        const GgufFile meta(meta_path.string());
        ModelGeometry g;
        int64_t top_k = 0;
        const std::string err = plugin->weights.read_geometry(meta, g, &top_k);
        assert(err.empty());
        assert(g.family == ModelFamily::Qwen4Exp);
        assert(g.n_layers == g_compiled.n_layers && g.n_embd == g_compiled.n_embd);
        assert(g.n_head == g_compiled.n_head && g.n_head_kv == g_compiled.n_head_kv);
        assert(g.ssm_state_size == g_compiled.ssm_state_size && g.ssm_k_heads == g_compiled.ssm_k_heads);
        assert(g.ssm_v_heads == g_compiled.ssm_v_heads && g.hc_lr == g_compiled.hc_lr);
        assert(g.n_expert == g_compiled.n_expert && top_k == g_compiled.n_expert_used);
        assert(plugin->weights.unsupported_geometry(g).empty());

        // A geometry of another shape is refused by the compatibility hook.
        ModelGeometry bad = g;
        bad.n_layers += 1;
        assert(!plugin->weights.unsupported_geometry(bad).empty());

        // Layout tables: GDN layer vs attention layer vs MTP block.
        auto has = [](const std::vector<ModelTensorSpec>& ts, const std::string& name) {
            for (const auto& t : ts) if (t.name == name) return true;
            return false;
        };
        const auto gdn = plugin->weights.layer_tensors(g, 0);
        const auto attn = plugin->weights.layer_tensors(g, 3);
        assert(has(gdn, "attn_qkv.weight") && !has(gdn, "attn_q.weight"));
        assert(has(attn, "attn_q.weight") && !has(attn, "attn_qkv.weight"));
        const auto glob = plugin->weights.global_tensors(g);
        assert(has(glob, "token_embd.weight") && has(glob, "output.weight"));
        assert(!plugin->weights.layout_complete(g));

        // Layer classification via the plugin forward graph.
        assert(plugin->forward.layer_kind(g, 0) == LayerKind::Gdn);
        assert(plugin->forward.layer_kind(g, 3) == LayerKind::Attention);
        assert(plugin->forward.layer_kind(g, g.n_layers) == LayerKind::Mtp);
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    // 4. KernelRegistry live binding + fallback resolution (DEC-5).
    auto& kr = KernelRegistry::instance();
    using QsaFn = bool (*)(const WeightTable&, const ModelGeometry&, int64_t, int64_t, int32_t,
                           const QsaState&, const QsaBuffers&, const float*, float*, void*, std::string&,
                           float*);
    using RouteFn = bool (*)(const WeightTable&, const ModelGeometry&, int64_t, int64_t, const MoEBuffers&,
                             const float*, void*, std::string&, const Doorbell*);
    using CombineFn = bool (*)(const ModelGeometry&, int64_t, int64_t, const MoEBuffers&, const float*, float*,
                               void*, std::string&);
    using FinishFn = bool (*)(const WeightTable&, const ModelGeometry&, int64_t, int64_t, const MoEBuffers&,
                              const float*, const float*, float*, void*, std::string&);

    const GdnFn gdn_sm89 = kr.resolve_as<GdnFn>(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b");
    assert(gdn_sm89 == &gdn_layer);
    const GdnFn gdn_ref = kr.resolve_as<GdnFn>(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm86, "qwen4-35b-a3b");
    assert(gdn_ref == &gdn_layer);
    assert(kr.resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b")->name ==
           "qwen4_sm89_fused_gdn");
    assert(kr.resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "other-model")->is_reference);

    assert(kr.resolve_as<QsaFn>(OpKind::kAttentionDecode, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b") == &qsa_layer);
    assert(kr.resolve(OpKind::kAttentionDecode, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b")->name ==
           "qwen4_sm89_fast_attn");
    assert(kr.resolve_as<QsaFn>(OpKind::kAttentionDecode, "bf16", ArchTag::kCudaSm86, "qwen4-35b-a3b") == &qsa_layer);
    assert(kr.resolve_as<RouteFn>(OpKind::kMoERoute, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b") == &moe_route);
    assert(kr.resolve_as<CombineFn>(OpKind::kMoECombine, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b") ==
           &moe_combine_parts);
    assert(kr.resolve_as<FinishFn>(OpKind::kMoEFinish, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b") == &moe_finish);

    std::printf("qwen4_plugin_test: ALL PASS\n");
    return 0;
}
