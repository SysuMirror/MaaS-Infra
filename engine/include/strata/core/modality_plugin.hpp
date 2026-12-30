// include/strata/core/modality_plugin.hpp - model-agnostic registry for multimodal prompt planners.
//
// The engine core only needs a PromptPlan (which cells take encoder rows, their RoPE streams, the post-prompt
// delta and cache spans). Everything model-specific about *how* a prompt's markers, canvas grids and audio
// placeholders turn into that plan lives in a modality plugin registered here (see
// include/strata/models/minicpmo/plugin.hpp). Models without a plugin keep the historical strata-vision
// placeholder layout (SVE1 + <|image_pad|> runs).
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/multimodal_prompt.hpp"

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

enum class Modality : uint32_t {
    Vision = 1u << 0,
    Audio  = 1u << 1,
    Speech = 1u << 2,
    Duplex = 1u << 3,
};

using PromptPlannerFn = std::string (*)(const std::vector<int32_t>& ids, const MediaInput& media,
                                        const std::vector<uint64_t>& keys, int64_t n_embd, PromptPlan& out);

struct ModalityPluginSpec {
    std::string id;
    uint32_t modalities = 0;
    std::function<bool(const strata::GgufFile&)> matches;
    PromptPlannerFn planner = nullptr;

    bool has(Modality m) const { return (modalities & (uint32_t) m) != 0; }
};

class ModalityPluginRegistry {
public:
    static ModalityPluginRegistry& instance() {
        static ModalityPluginRegistry r;
        return r;
    }

    bool register_plugin(ModalityPluginSpec spec) {
        if (spec.id.empty() || !spec.planner || !spec.matches) return false;
        plugins_[spec.id] = std::move(spec);
        return true;
    }

    /// First registered plugin whose matcher accepts the model's metadata (nullptr when none).
    const ModalityPluginSpec* find_for_model(const strata::GgufFile& meta) const {
        for (const auto& kv : plugins_) {
            const ModalityPluginSpec& s = kv.second;
            try {
                if (s.matches(meta)) return &s;
            } catch (...) {
                // a malformed header must not take the engine down; treat it as no match
            }
        }
        return nullptr;
    }

    const ModalityPluginSpec* find(const std::string& id) const {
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
    std::unordered_map<std::string, ModalityPluginSpec> plugins_;
};

/// Reads a media embedding stream and plans it with the plugin matching `meta`, or the historical placeholder
/// layout (SVE1, <|image_pad|> = 248056) when no plugin matches. Keeps the loaded embedding rows in `out.rows`.
inline std::string plan_prompt_from_file(const strata::GgufFile& meta, const std::string& path,
                                         const std::vector<int32_t>& ids, const std::vector<uint64_t>& keys,
                                         int64_t n_embd, PromptPlan& out) {
    MediaInput media;
    std::string err;
    if (!read_media_records(path, n_embd, media, err)) return err;
    const ModalityPluginSpec* plugin = ModalityPluginRegistry::instance().find_for_model(meta);
    if (plugin) {
        err = plugin->planner(ids, media, keys, n_embd, out);
    } else {
        err = plan_placeholder_prompt(ids, media, keys, n_embd, /*pad_token=*/248056, out);
    }
    if (err.empty()) out.rows = std::move(media.rows);
    return err;
}

}  // namespace strata::core
