#include <cassert>
#include <cstdio>
#include "strata/core/model_plugin.hpp"
#include "strata/core/kernel_registry.hpp"

using namespace strata::core;

static void ref_moe() {}
static void sm89_moe() {}
static void qwen4_sm89_gdn() {}
static void ref_gdn() {}

int main() {
    // 1. ModelPluginRegistry tests
    auto& pr = ModelPluginRegistry::instance();
    pr.clear_for_test();
    bool ok1 = pr.register_plugin(ModelPluginSpec{
        "qwen4-35b-a3b",
        strata::ModelFamily::Qwen4Exp,
        kCapPle | kCapGdn | kCapHyperConnections | kCapQsaIndexer | kCapMtp | kCapVision,
        {151645, 151643},
        [] { return ModelGeometry{}; },
    });
    assert(ok1);
    bool ok2 = pr.register_plugin(ModelPluginSpec{
        "deepseek-v4",
        strata::ModelFamily::Qwen4Exp,
        kCapMla | kCapMtp,
        {1},
        [] { return ModelGeometry{}; },
    });
    assert(ok2);
    const auto* q4 = pr.find("qwen4-35b-a3b");
    assert(q4 != nullptr && q4->has(kCapPle) && q4->has(kCapGdn) && !q4->has(kCapMla));
    const auto* ds = pr.find("deepseek-v4");
    assert(ds != nullptr && ds->has(kCapMla) && !ds->has(kCapPle));

    // 2. KernelRegistry dispatch priority & reference fallback tests
    auto& kr = KernelRegistry::instance();
    kr.clear_for_test();
    kr.register_kernel({OpKind::kMoEGemv, "iq4_nl", ArchTag::kAny, "", "ref_iq4nl_moe", true, (void*)&ref_moe});
    kr.register_kernel({OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm89, "", "sm89_iq4nl_moe", false, (void*)&sm89_moe});
    kr.register_kernel({OpKind::kGdnRecurrence, "*", ArchTag::kAny, "", "ref_gdn", true, (void*)&ref_gdn});
    kr.register_kernel({OpKind::kGdnRecurrence, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_fused_gdn", false, (void*)&qwen4_sm89_gdn});

    // On sm_89, MoE resolves to arch-specialized fast path; on sm_80, safely falls back to reference
    const auto* k1 = kr.resolve(OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm89, "qwen4-35b-a3b");
    assert(k1 != nullptr && k1->name == "sm89_iq4nl_moe" && !k1->is_reference);
    const auto* k2 = kr.resolve(OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm80, "qwen4-35b-a3b");
    assert(k2 != nullptr && k2->name == "ref_iq4nl_moe" && k2->is_reference);

    // Model-specific fused GDN only activates for qwen4-35b-a3b on sm_89; a brand new model safely uses reference
    const auto* k3 = kr.resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b");
    assert(k3 != nullptr && k3->name == "qwen4_sm89_fused_gdn");
    const auto* k4 = kr.resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "brand-new-model");
    assert(k4 != nullptr && k4->name == "ref_gdn" && k4->is_reference);

    // Reference lookup for parity testing always returns the reference entry
    const auto* rref = kr.resolve_reference(OpKind::kGdnRecurrence, "bf16");
    assert(rref != nullptr && rref->name == "ref_gdn");

    std::printf("ALL PLUGIN & KERNEL REGISTRY TESTS PASSED\n");
    return 0;
}
