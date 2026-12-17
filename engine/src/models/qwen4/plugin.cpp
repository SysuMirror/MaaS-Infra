// src/models/qwen4/plugin.cpp - the Qwen4 model plugin (ModelSpec + WeightLoader + ForwardGraph + ModelOps).
//
// [DEC-4/5 2026-12-15] Qwen4 is the first concrete Model Plugin: its geometry/layout hooks delegate to the
// family_layout tables, its ForwardGraph binds the composed layer functions in src/models/qwen4/layer.cpp,
// and its ModelOps installs the capability validation + live CUDA kernel pointers into KernelRegistry.
#include "strata/core/builtin_plugins.hpp"
#include "strata/core/kernel_registry.hpp"
#include "strata/core/model_plugin.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/layer.hpp"
#include "strata/program/options.hpp"

#include <string>
#include <utility>
#include <vector>

namespace strata::core {
namespace {

std::vector<ModelTensorSpec> to_tensor_specs(const std::vector<TensorWant>& wants) {
    std::vector<ModelTensorSpec> out;
    out.reserve(wants.size());
    for (const TensorWant& w : wants) out.push_back({w.name, w.shape});
    return out;
}

WeightLoaderHooks qwen4_weight_loader() {
    WeightLoaderHooks w;
    w.read_geometry = [](const strata::GgufFile& meta, ModelGeometry& g, int64_t* top_k) -> std::string {
        int64_t k = top_k != nullptr ? *top_k : 10;
        std::string err;
        if (!geometry_from_gguf(meta, g, k, err)) return err;
        if (g.family != strata::ModelFamily::Qwen4Exp) {
            return "plugin 'qwen4-35b-a3b' expects architecture qwen4exp, got '" +
                   std::string(strata::model_family_arch(g.family)) + "'";
        }
        if (top_k != nullptr) *top_k = k;
        return {};
    };
    w.unsupported_geometry = [](const ModelGeometry& g) -> std::string {
        return compiled_geometry_mismatch(g);
    };
    w.layer_tensors = [](const ModelGeometry& g, int64_t layer) -> std::vector<ModelTensorSpec> {
        return to_tensor_specs(layer_tensors(g, layer));
    };
    w.global_tensors = [](const ModelGeometry& g) -> std::vector<ModelTensorSpec> {
        return to_tensor_specs(global_tensors(g));
    };
    w.layout_complete = [](const ModelGeometry& g) -> bool { return layout_table_complete(g); };
    return w;
}

ForwardGraphHooks qwen4_forward_graph() {
    ForwardGraphHooks f;
    f.layer_kind = [](const ModelGeometry& g, int64_t layer) -> LayerKind {
        return layer_kind(g, layer);
    };
    f.gdn_layer = &gdn_layer;
    f.qsa_layer = &qsa_layer;
    f.moe_layer = &moe_layer;
    f.block_layer_pre = &block_layer_pre;
    f.block_layer_post = &block_layer_post;
    return f;
}

ModelOpsHooks qwen4_model_ops() {
    ModelOpsHooks o;
    o.validate_options = [](const strata::program::Options& opts, const ModelSpec& spec,
                            std::string& err) -> bool {
        return validate_plugin_capabilities(opts, spec, err);
    };
    return o;
}

void bind_qwen4_kernel_pointers() {
    auto& kr = KernelRegistry::instance();
    // Reference fallbacks + sm_89 fast-path entries share the composed model implementation; typed
    // resolution in layer.cpp selects them through KernelRegistry::resolve_as<>().
    kr.bind_fn("ref_gdn_recurrence", reinterpret_cast<void*>(&gdn_layer));
    kr.bind_fn("qwen4_sm89_fused_gdn", reinterpret_cast<void*>(&gdn_layer));
    kr.bind_fn("ref_attn_decode", reinterpret_cast<void*>(&qsa_layer));
    kr.bind_fn("qwen4_sm89_fast_attn", reinterpret_cast<void*>(&qsa_layer));
    kr.bind_fn("ref_moe_gemv", reinterpret_cast<void*>(&moe_layer));
    kr.bind_fn("ref_moe_route", reinterpret_cast<void*>(&moe_route));
    kr.bind_fn("qwen4_sm89_moe_route", reinterpret_cast<void*>(&moe_route));
    kr.bind_fn("ref_moe_combine", reinterpret_cast<void*>(&moe_combine_parts));
    kr.bind_fn("qwen4_sm89_moe_combine", reinterpret_cast<void*>(&moe_combine_parts));
    kr.bind_fn("ref_moe_finish", reinterpret_cast<void*>(&moe_finish));
    kr.bind_fn("qwen4_sm89_moe_finish", reinterpret_cast<void*>(&moe_finish));
}

}  // namespace

void register_qwen4_plugin() {
    static std::once_flag once;
    std::call_once(once, [] {
        register_builtin_plugins_and_kernels();
        auto& pr = ModelPluginRegistry::instance();
        if (pr.find("qwen4-35b-a3b") == nullptr) {
            pr.register_plugin(ModelPluginSpec{
                "qwen4-35b-a3b",
                strata::ModelFamily::Qwen4Exp,
                kCapPle | kCapGdn | kCapHyperConnections | kCapQsaIndexer | kCapMtp | kCapDFlash2 | kCapVision,
                {151645, 151643},
                [] { return ModelGeometry{}; },
                "qwen4exp",
            });
        }
        pr.set_hooks("qwen4-35b-a3b", qwen4_weight_loader(), qwen4_forward_graph(), qwen4_model_ops());
        bind_qwen4_kernel_pointers();
    });
}

void register_qwen4_cuda_kernels() { register_qwen4_plugin(); }

}  // namespace strata::core
