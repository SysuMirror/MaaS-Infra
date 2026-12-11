#pragma once
// [SSE generic-engine 2026-12-10] Model-specific plugin contract: separates model-family geometry,
// capability flags, and loader hooks from the model-agnostic Strata engine core.

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include "strata/core/geometry.hpp"

namespace strata::core {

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

struct ModelPluginSpec {
    std::string id;                       // e.g. "qwen4-35b-a3b", "deepseek-v4", "hy4-flash"
    strata::ModelFamily family = strata::ModelFamily::Qwen4Exp;
    uint32_t capabilities = kCapNone;
    std::vector<int32_t> default_eos_ids;
    std::function<ModelGeometry()> default_geometry;

    constexpr bool has(ModelCap cap) const { return (capabilities & cap) != 0; }
};

class ModelPluginRegistry {
public:
    static ModelPluginRegistry& instance() {
        static ModelPluginRegistry r;
        return r;
    }

    bool register_plugin(ModelPluginSpec spec) {
        if (spec.id.empty()) return false;
        plugins_[spec.id] = std::move(spec);
        return true;
    }

    const ModelPluginSpec* find(const std::string& id) const {
        auto it = plugins_.find(id);
        return it == plugins_.end() ? nullptr : &it->second;
    }

    std::vector<std::string> list_ids() const {
        std::vector<std::string> out;
        out.reserve(plugins_.size());
        for (const auto& kv : plugins_) out.push_back(kv.first);
        return out;
    }

    void clear_for_test() { plugins_.clear(); }

private:
    std::unordered_map<std::string, ModelPluginSpec> plugins_;
};

}  // namespace strata::core
