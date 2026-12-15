#pragma once
// [SSE generic-engine 2026-12-10] Model-specific plugin contract: separates model-family geometry,
// capability flags, and loader hooks from the model-agnostic Strata engine core.
// [DEC-4 2026-12-15] Entity-ised plugin interface: ModelSpec + WeightLoaderHooks + ForwardGraphHooks +
// ModelOpsHooks.  A plugin is the one place a model family names its geometry, weight layout, layer graph
// and model-specific operations; the engine core reaches them only through this contract.

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include "strata/core/geometry.hpp"

namespace strata { class GgufFile; }
namespace strata::program { struct Options; }

namespace strata::core {

class WeightTable;
struct GdnBuffers;
struct QsaBuffers;
struct QsaState;
struct MoEBuffers;
struct BlockBuffers;
struct Doorbell;
struct PleRun;

enum ModelCap : uint32_t {
    kCapNone             = 0,
    kCapPle              = 1u << 0,   // Per-Layer Embeddings (Qwen4)
    kCapGdn              = 1u << 1,   // Gated DeltaNet recurrent layers (Qwen4 / Qwen3.5)
    kCapHyperConnections = 1u << 2,   // Hyper-Connection residual mixing (Qwen4)
    kCapQsaIndexer       = 1u << 3,   // Sparse attention block indexer (Qwen4 / Flash-Next)
    kCapMla              = 1u << 4,   // Multi-head Latent Attention (DeepSeek)
    kCapEngram           = 1u << 5,   // Engram table lookup (Hy4)
    kCapMtp              = 1u << 6,   // Native Multi-Token Prediction drafter
    kCapDFlash2          = 1u << 7,   // DFlash2 speculative drafter
    kCapVision           = 1u << 8,   // Multimodal vision tower bridge
};

/// Layer classification shared by the generic scheduler and model plugins.
enum class LayerKind { Gdn, Attention, Mtp };

/// ModelSpec: identity + capabilities + runtime geometry rules of one model family plugin.
struct ModelSpec {
    std::string id;                       // e.g. "qwen4-35b-a3b", "qwen3.6-35b-a3b", "deepseek-v4", "hy4-flash"
    strata::ModelFamily family = strata::ModelFamily::Qwen4Exp;
    uint32_t capabilities = kCapNone;
    std::vector<int32_t> default_eos_ids;
    std::function<ModelGeometry()> default_geometry;
    /// The GGUF `general.architecture` string this plugin owns (empty: placeholder / not a GGUF family yet).
    std::string architecture;

    constexpr bool has(ModelCap cap) const { return (capabilities & cap) != 0; }
};
/// Backward-compatible alias for existing call sites/tests.
using ModelPluginSpec = ModelSpec;

/// One tensor a model file must carry (name + shape in GGUF dimension order).
struct ModelTensorSpec {
    std::string name;
    std::vector<int64_t> shape;
};

/// WeightLoader: metadata geometry, compile-compatibility check, and tensor layout requirements.
struct WeightLoaderHooks {
    /// Reads the runtime geometry (and top-k) from a GGUF metadata shard. Returns "" or a diagnostic.
    std::function<std::string(const strata::GgufFile&, ModelGeometry&, int64_t* top_k)> read_geometry;
    /// "" when this build's compiled kernels can run `g`, else the first mismatching field.
    std::function<std::string(const ModelGeometry&)> unsupported_geometry;
    /// Tensor layout of one layer (kind from ForwardGraphHooks::layer_kind / geometry).
    std::function<std::vector<ModelTensorSpec>(const ModelGeometry&, int64_t layer)> layer_tensors;
    /// Tensors outside the per-layer blocks.
    std::function<std::vector<ModelTensorSpec>(const ModelGeometry&)> global_tensors;
    /// True when layer/global tables name every blk.* tensor the family's files carry.
    std::function<bool(const ModelGeometry&)> layout_complete;
};

/// ForwardGraph: layer classification and the model's per-layer forward entry points
/// (exact signatures of strata/core/layer.hpp; bound by the plugin that owns the implementation).
struct ForwardGraphHooks {
    std::function<LayerKind(const ModelGeometry&, int64_t layer)> layer_kind;
    std::function<bool(const WeightTable&, const ModelGeometry&, int64_t, const GdnBuffers&,
                       const float*, float*, void*, std::string&)> gdn_layer;
    std::function<bool(const WeightTable&, const ModelGeometry&, int64_t, int64_t, int32_t,
                       const QsaState&, const QsaBuffers&, const float*, float*, void*, std::string&,
                       float*)> qsa_layer;
    std::function<bool(const WeightTable&, const ModelGeometry&, int64_t, int64_t, const MoEBuffers&,
                       const float*, const float*, float*, void*, std::string&,
                       const Doorbell*)> moe_layer;
    std::function<bool(const WeightTable&, const ModelGeometry&, int64_t, int64_t, int32_t,
                       const GdnBuffers&, const QsaState&, const QsaBuffers&, const MoEBuffers&,
                       int64_t, const BlockBuffers&, void*, std::string&, const Doorbell*,
                       const PleRun*, int, int)> block_layer_pre;
    std::function<bool(const WeightTable&, const ModelGeometry&, int64_t, int64_t, const MoEBuffers&,
                       const BlockBuffers&, const float*, void*, std::string&)> block_layer_post;
};

/// ModelOps: model-specific operations the engine core calls on the plugin's behalf.
struct ModelOpsHooks {
    /// Model-specific option validation (runs after the generic capability checks; the default plugin
    /// behaviour is the capability validation itself).
    std::function<bool(const strata::program::Options&, const ModelSpec&, std::string&)> validate_options;
    /// Optional complete CLI runner for a family that keeps its own engine path (e.g. qwen35moe);
    /// empty means the generic serve runtime owns the family.
    std::function<int(int, char**)> run_cli;
};

/// ModelPlugin: the complete model-family plug-in installed into ModelPluginRegistry.
struct ModelPlugin {
    ModelSpec spec;
    WeightLoaderHooks weights;
    ForwardGraphHooks forward;
    ModelOpsHooks ops;
};

class ModelPluginRegistry {
public:
    static ModelPluginRegistry& instance() {
        static ModelPluginRegistry r;
        return r;
    }

    bool register_plugin(ModelPlugin plugin) {
        if (plugin.spec.id.empty()) return false;
        plugins_[plugin.spec.id] = std::move(plugin);
        return true;
    }

    /// Spec-only registration (lightweight clients/tests; hooks can be added later by set_hooks).
    bool register_plugin(ModelPluginSpec spec) {
        if (spec.id.empty()) return false;
        ModelPlugin plugin;
        plugin.spec = std::move(spec);
        plugins_[plugin.spec.id] = std::move(plugin);
        return true;
    }

    /// Install/upgrade the hooks of an already registered plugin id. Returns false for an unknown id.
    bool set_hooks(const std::string& id, WeightLoaderHooks weights, ForwardGraphHooks forward,
                   ModelOpsHooks ops) {
        auto it = plugins_.find(id);
        if (it == plugins_.end()) return false;
        it->second.weights = std::move(weights);
        it->second.forward = std::move(forward);
        it->second.ops = std::move(ops);
        return true;
    }

    const ModelPlugin* find(const std::string& id) const {
        auto it = plugins_.find(id);
        return it == plugins_.end() ? nullptr : &it->second;
    }

    const ModelPlugin* find_by_architecture(const std::string& architecture) const {
        if (architecture.empty()) return nullptr;
        const ModelPlugin* found = nullptr;
        for (const auto& kv : plugins_) {
            if (kv.second.spec.architecture != architecture) continue;
            if (found != nullptr && found->spec.id != kv.second.spec.id) return nullptr;  // ambiguous
            found = &kv.second;
        }
        return found;
    }

    std::vector<std::string> list_ids() const {
        std::vector<std::string> out;
        out.reserve(plugins_.size());
        for (const auto& kv : plugins_) out.push_back(kv.first);
        return out;
    }

    void clear_for_test() { plugins_.clear(); }

private:
    std::unordered_map<std::string, ModelPlugin> plugins_;
};

}  // namespace strata::core
