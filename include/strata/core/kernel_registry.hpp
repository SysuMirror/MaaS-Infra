#pragma once
// [SSE generic-engine 2026-12-10] Kernel Registry with Reference Fallback:
// Every op MUST register a model-agnostic reference fallback (is_reference=true).
// Model-specific or GPU-arch-specific fused kernels (e.g. Qwen4 fused_gdn on sm_89, DeepSeek MLA)
// register as optional fast-path overrides with priority:
//   (exact model + exact arch) > (exact model + generic arch) > (any model + exact arch) > reference fallback.
// [DEC-5 2026-12-15] Typed resolve_as<Fn>() + live dispatch wired into the Qwen4 layer execution path.

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

enum class OpKind : uint16_t {
    kMoEGemv = 0,
    kMoEGemmFused,
    kAttentionDecode,
    kAttentionPrefill,
    kGdnRecurrence,
    kHyperConnection,
    kMlaProject,
    kQuantDequant,
    kMoERoute,
    kMoECombine,
    kMoEFinish,
};

enum class ArchTag : uint16_t {
    kAny = 0,
    kCpu,
    kCudaSm80,
    kCudaSm86,
    kCudaSm89,
    kCudaSm120,
    kHipGfx1100,
};

struct KernelDescriptor {
    OpKind op = OpKind::kMoEGemv;
    std::string quant;           // e.g. "iq4_nl", "iq3_xxs", "bf16", "*" (any)
    ArchTag arch = ArchTag::kAny;
    std::string model_id;        // "" = model-agnostic; non-empty = model-specific fast-path
    std::string name;            // human-readable kernel symbol / tag
    bool is_reference = false;
    void* fn = nullptr;          // opaque function pointer (typed by caller per OpKind)
};

class KernelRegistry {
public:
    static KernelRegistry& instance() {
        static KernelRegistry r;
        return r;
    }

    void register_kernel(KernelDescriptor desc) {
        entries_.push_back(std::move(desc));
    }

    /// Bind a live function pointer to an existing registered kernel by name (returns true if found).
    bool bind_fn(const std::string& name, void* fn) {
        for (auto& e : entries_) {
            if (e.name == name) { e.fn = fn; return true; }
        }
        return false;
    }

    size_t bound_count() const {
        size_t n = 0;
        for (const auto& e : entries_) if (e.fn != nullptr) ++n;
        return n;
    }

    const KernelDescriptor* resolve(OpKind op, const std::string& quant,
                                    ArchTag arch, const std::string& model_id = "") const {
        const KernelDescriptor* best = nullptr;
        int best_score = -1;
        for (const auto& e : entries_) {
            if (e.op != op) continue;
            if (e.quant != "*" && e.quant != quant) continue;
            if (e.arch != ArchTag::kAny && e.arch != arch) continue;
            if (!e.model_id.empty() && e.model_id != model_id) continue;

            int score = 0;
            if (!e.is_reference) score += 10;
            if (e.quant == quant) score += 4;
            if (e.arch == arch && arch != ArchTag::kAny) score += 20;
            if (!e.model_id.empty() && e.model_id == model_id) score += 40;
            if (score > best_score) {
                best_score = score;
                best = &e;
            }
        }
        return best;
    }

    /// Resolve and cast the live function pointer to the caller's exact function type.
    /// Returns nullptr when no kernel matches or the selected entry has no bound function.
    template <class Fn>
    Fn resolve_as(OpKind op, const std::string& quant, ArchTag arch,
                  const std::string& model_id = "") const {
        const KernelDescriptor* d = resolve(op, quant, arch, model_id);
        return (d != nullptr && d->fn != nullptr) ? reinterpret_cast<Fn>(d->fn) : nullptr;
    }

    const KernelDescriptor* resolve_reference(OpKind op, const std::string& quant) const {
        for (const auto& e : entries_) {
            if (e.op == op && e.is_reference && (e.quant == quant || e.quant == "*")) return &e;
        }
        return nullptr;
    }

    void clear_for_test() { entries_.clear(); }

private:
    std::vector<KernelDescriptor> entries_;
};

}  // namespace strata::core
