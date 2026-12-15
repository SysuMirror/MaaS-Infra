// src/models/qwen35/plugin.cpp - Qwen3.6-35B-A3B (qwen35moe) model plugin hooks.
//
// [DEC-7 2026-12-15] Registers the family as a real Model Plugin: its WeightLoader hooks use the shared
// family_layout tables (qwen35moe layout), and ModelOpsHooks::run_cli routes the family switch in main()
// to the Qwen35 engine path through the plugin registry instead of a hard-coded family check.
#include "strata/core/builtin_plugins.hpp"
#include "strata/core/model_plugin.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/program/options.hpp"
#include "strata/qwen35/engine.hpp"

#include <mutex>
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

WeightLoaderHooks qwen35_weight_loader() {
    WeightLoaderHooks w;
    w.read_geometry = [](const strata::GgufFile& meta, ModelGeometry& g, int64_t* top_k) -> std::string {
        int64_t k = top_k != nullptr ? *top_k : 10;
        std::string err;
        if (!geometry_from_gguf(meta, g, k, err)) return err;
        if (g.family != strata::ModelFamily::Qwen35Moe) {
            return "plugin 'qwen3.6-35b-a3b' expects architecture qwen35moe, got '" +
                   std::string(strata::model_family_arch(g.family)) + "'";
        }
        if (top_k != nullptr) *top_k = k;
        return {};
    };
    // Qwen35 has its own engine path (run_cli); the Qwen4 compiled-geometry pin does not apply to it.
    w.unsupported_geometry = [](const ModelGeometry& g) -> std::string {
        if (g.family != strata::ModelFamily::Qwen35Moe)
            return std::string("plugin 'qwen3.6-35b-a3b' expects architecture qwen35moe, got '") +
                   strata::model_family_arch(g.family) + "'";
        return {};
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

ModelOpsHooks qwen35_model_ops() {
    ModelOpsHooks o;
    o.validate_options = [](const strata::program::Options& opts, const ModelSpec& spec,
                            std::string& err) -> bool {
        return validate_plugin_capabilities(opts, spec, err);
    };
    o.run_cli = [](int argc, char** argv) -> int { return strata::qwen35::run(argc, argv); };
    return o;
}

}  // namespace

void register_qwen35_plugin() {
    static std::once_flag once;
    std::call_once(once, [] {
        register_builtin_plugins_and_kernels();
        auto& pr = ModelPluginRegistry::instance();
        if (pr.find("qwen3.6-35b-a3b") == nullptr) {
            pr.register_plugin(ModelPluginSpec{
                "qwen3.6-35b-a3b",
                strata::ModelFamily::Qwen35Moe,
                kCapGdn | kCapMtp | kCapVision,
                {151645, 151643},
                [] { return ModelGeometry{}; },
                "qwen35moe",
            });
        }
        pr.set_hooks("qwen3.6-35b-a3b", qwen35_weight_loader(), ForwardGraphHooks{}, qwen35_model_ops());
    });
}

}  // namespace strata::core
