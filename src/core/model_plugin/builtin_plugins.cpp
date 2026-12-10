#include "strata/core/builtin_plugins.hpp"
#include "strata/core/kernel_registry.hpp"
#include "strata/core/model_plugin.hpp"

#include <mutex>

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
        kr.register_kernel({OpKind::kAttentionDecode, "*", ArchTag::kAny, "", "ref_attn_decode", true, nullptr});
        kr.register_kernel({OpKind::kGdnRecurrence, "*", ArchTag::kAny, "", "ref_gdn_recurrence", true, nullptr});
        kr.register_kernel({OpKind::kHyperConnection, "*", ArchTag::kAny, "", "ref_hyper_connection", true, nullptr});
        // Architecture & model-specific fast-paths (4090D sm_89)
        kr.register_kernel({OpKind::kMoEGemmFused, "iq4_nl", ArchTag::kCudaSm89, "", "sm89_moe_fused_iq4nl", false, nullptr});
        kr.register_kernel({OpKind::kGdnRecurrence, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_fused_gdn", false, nullptr});
        kr.register_kernel({OpKind::kHyperConnection, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_hc_staged", false, nullptr});
    });
}

}  // namespace strata::core
