#include "strata/core/builtin_plugins.hpp"
#include "strata/core/kernel_registry.hpp"
#include "strata/core/model_plugin.hpp"

#include "strata/program/options.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <sstream>

namespace strata::core {

void register_builtin_plugins_and_kernels() {
    static std::once_flag once;
    std::call_once(once, [] {
        auto& pr = ModelPluginRegistry::instance();
        pr.register_plugin(ModelPluginSpec{
            "qwen4-35b-a3b",
            strata::ModelFamily::Qwen4Exp,
            kCapPle | kCapGdn | kCapHyperConnections | kCapQsaIndexer | kCapMtp | kCapDFlash2 | kCapVision,
            {151645, 151643},
            [] { return ModelGeometry{}; },
            "qwen4exp",
        });
        pr.register_plugin(ModelPluginSpec{
            "qwen3.6-35b-a3b",
            strata::ModelFamily::Qwen35Moe,
            kCapGdn | kCapMtp | kCapVision,
            {151645, 151643},
            [] { return ModelGeometry{}; },
            "qwen35moe",
        });
        pr.register_plugin(ModelPluginSpec{
            "deepseek-v4",
            strata::ModelFamily::Qwen4Exp,
            kCapMla | kCapMtp,
            {1},
            [] { return ModelGeometry{}; },
        });
        pr.register_plugin(ModelPluginSpec{
            "hy4-flash",
            strata::ModelFamily::Qwen4Exp,
            kCapEngram | kCapVision,
            {151645},
            [] { return ModelGeometry{}; },
        });

        auto& kr = KernelRegistry::instance();
        // Generic reference fallbacks (every op MUST have a model-agnostic fallback)
        kr.register_kernel({OpKind::kMoEGemv, "*", ArchTag::kAny, "", "ref_moe_gemv", true, nullptr});
        kr.register_kernel({OpKind::kMoEGemmFused, "*", ArchTag::kAny, "", "ref_moe_gemm", true, nullptr});
        kr.register_kernel({OpKind::kAttentionDecode, "*", ArchTag::kAny, "", "ref_attn_decode", true, nullptr});
        kr.register_kernel({OpKind::kGdnRecurrence, "*", ArchTag::kAny, "", "ref_gdn_recurrence", true, nullptr});
        kr.register_kernel({OpKind::kHyperConnection, "*", ArchTag::kAny, "", "ref_hyper_connection", true, nullptr});
        kr.register_kernel({OpKind::kMoERoute, "*", ArchTag::kAny, "", "ref_moe_route", true, nullptr});
        kr.register_kernel({OpKind::kMoECombine, "*", ArchTag::kAny, "", "ref_moe_combine", true, nullptr});
        kr.register_kernel({OpKind::kMoEFinish, "*", ArchTag::kAny, "", "ref_moe_finish", true, nullptr});
        // Architecture & model-specific fast-paths (4090D sm_89)
        kr.register_kernel({OpKind::kMoEGemmFused, "iq4_nl", ArchTag::kCudaSm89, "", "sm89_moe_fused_iq4nl", false, nullptr});
        kr.register_kernel({OpKind::kGdnRecurrence, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_fused_gdn", false, nullptr});
        kr.register_kernel({OpKind::kAttentionDecode, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_fast_attn", false, nullptr});
        kr.register_kernel({OpKind::kHyperConnection, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_hc_staged", false, nullptr});
        kr.register_kernel({OpKind::kMoERoute, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_moe_route", false, nullptr});
        kr.register_kernel({OpKind::kMoECombine, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_moe_combine", false, nullptr});
        kr.register_kernel({OpKind::kMoEFinish, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_moe_finish", false, nullptr});
    });
}

ArchTag arch_tag_from_cc(int major, int minor) {
    if (major == 8 && minor == 0) return ArchTag::kCudaSm80;
    if (major == 8 && minor == 6) return ArchTag::kCudaSm86;
    if (major == 8 && minor == 9) return ArchTag::kCudaSm89;
    if (major >= 12) return ArchTag::kCudaSm120;
    return ArchTag::kAny;
}

const char* arch_tag_name(ArchTag arch) {
    switch (arch) {
    case ArchTag::kCpu:        return "cpu";
    case ArchTag::kCudaSm80:   return "cuda_sm80";
    case ArchTag::kCudaSm86:   return "cuda_sm86";
    case ArchTag::kCudaSm89:   return "cuda_sm89";
    case ArchTag::kCudaSm120:  return "cuda_sm120";
    case ArchTag::kHipGfx1100: return "hip_gfx1100";
    case ArchTag::kAny:
    default:                   return "any";
    }
}

std::string resolve_plugin_id_for_geometry(const char* geom_name) {
    if (geom_name == nullptr || *geom_name == '\0') return "qwen4-35b-a3b";
    if (std::strstr(geom_name, "deepseek") != nullptr) return "deepseek-v4";
    if (std::strstr(geom_name, "hy4") != nullptr) return "hy4-flash";
    return "qwen4-35b-a3b";
}

bool validate_plugin_capabilities(const strata::program::Options& o, const ModelPluginSpec& plugin,
                                  std::string& err) {
    if (!o.ple_gguf.empty() && !o.no_ple && !plugin.has(kCapPle)) {
        err = "plugin '" + plugin.id + "' does not support --ple-gguf (missing kCapPle)";
        return false;
    }
    if (o.vision && !plugin.has(kCapVision)) {
        err = "plugin '" + plugin.id + "' does not support --vision (missing kCapVision)";
        return false;
    }
    if ((!o.mtp.empty() || o.draft == "mtp") && !plugin.has(kCapMtp)) {
        err = "plugin '" + plugin.id + "' does not support --mtp / --draft mtp (missing kCapMtp)";
        return false;
    }
    if (o.draft == "dflash2" && !plugin.has(kCapDFlash2)) {
        err = "plugin '" + plugin.id + "' does not support --draft dflash2 (missing kCapDFlash2)";
        return false;
    }
    return true;
}

std::string format_plugin_kernel_report(const std::string& plugin_id, ArchTag arch) {
    register_builtin_plugins_and_kernels();
    const auto* plugin = ModelPluginRegistry::instance().find(plugin_id);
    const auto* spec = plugin ? &plugin->spec : nullptr;
    const auto& kr = KernelRegistry::instance();
    const auto* k_moe = kr.resolve(OpKind::kMoEGemmFused, "iq4_nl", arch, plugin_id);
    const auto* k_gdn = kr.resolve(OpKind::kGdnRecurrence, "bf16", arch, plugin_id);
    const auto* k_hc  = kr.resolve(OpKind::kHyperConnection, "bf16", arch, plugin_id);
    const auto* k_att = kr.resolve(OpKind::kAttentionDecode, "bf16", arch, plugin_id);

    std::ostringstream oss;
    oss << "plugin=" << (spec ? spec->id : plugin_id)
        << " registered=" << (spec ? "yes" : "no")
        << " bound_fns=" << kr.bound_count()
        << " arch=" << arch_tag_name(arch)
        << " caps=0x" << std::hex << (spec ? spec->capabilities : 0u) << std::dec
        << " kernels[moe=" << (k_moe ? k_moe->name : "none")
        << ",gdn=" << (k_gdn ? k_gdn->name : "none")
        << ",hc=" << (k_hc ? k_hc->name : "none")
        << ",attn=" << (k_att ? k_att->name : "none") << "]";
    return oss.str();
}

}  // namespace strata::core
