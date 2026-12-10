#include <cassert>
#include <cstdio>
#include "strata/core/builtin_plugins.hpp"
#include "strata/core/kernel_registry.hpp"
#include "strata/core/model_plugin.hpp"

using namespace strata::core;

static void ref_moe() {}
static void sm89_moe() {}
static void qwen4_sm89_gdn() {}
static void ref_gdn() {}

int main() {
    // 1. Built-in bootstrap test
    register_builtin_plugins_and_kernels();
    const auto* b_q4 = ModelPluginRegistry::instance().find("qwen4-35b-a3b");
    assert(b_q4 != nullptr && b_q4->has(kCapPle) && b_q4->has(kCapGdn) && b_q4->has(kCapQsaIndexer));
    const auto* b_ds = ModelPluginRegistry::instance().find("deepseek-v4");
    assert(b_ds != nullptr && b_ds->has(kCapMla) && !b_ds->has(kCapPle));
    const auto* b_k = KernelRegistry::instance().resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b");
    assert(b_k != nullptr && b_k->name == "qwen4_sm89_fused_gdn" && !b_k->is_reference);
    const auto* b_fb = KernelRegistry::instance().resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "unknown-new-model");
    assert(b_fb != nullptr && b_fb->name == "ref_gdn_recurrence" && b_fb->is_reference);

    // 2. Isolated custom registration & priority tests
    auto& pr = ModelPluginRegistry::instance();
    pr.clear_for_test();
    bool ok1 = pr.register_plugin(ModelPluginSpec{
        "custom-model", strata::ModelFamily::Qwen4Exp, kCapMtp, {2}, [] { return ModelGeometry{}; },
    });
    assert(ok1 && pr.find("custom-model") != nullptr);

    auto& kr = KernelRegistry::instance();
    kr.clear_for_test();
    kr.register_kernel({OpKind::kMoEGemv, "iq4_nl", ArchTag::kAny, "", "ref_iq4nl_moe", true, (void*)&ref_moe});
    kr.register_kernel({OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm89, "", "sm89_iq4nl_moe", false, (void*)&sm89_moe});
    kr.register_kernel({OpKind::kGdnRecurrence, "*", ArchTag::kAny, "", "ref_gdn", true, (void*)&ref_gdn});
    kr.register_kernel({OpKind::kGdnRecurrence, "*", ArchTag::kCudaSm89, "qwen4-35b-a3b", "qwen4_sm89_fused_gdn", false, (void*)&qwen4_sm89_gdn});

    const auto* k1 = kr.resolve(OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm89, "qwen4-35b-a3b");
    assert(k1 != nullptr && k1->name == "sm89_iq4nl_moe" && !k1->is_reference);
    const auto* k2 = kr.resolve(OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm80, "qwen4-35b-a3b");
    assert(k2 != nullptr && k2->name == "ref_iq4nl_moe" && k2->is_reference);
    const auto* k3 = kr.resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b");
    assert(k3 != nullptr && k3->name == "qwen4_sm89_fused_gdn");
    const auto* k4 = kr.resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "brand-new-model");
    assert(k4 != nullptr && k4->name == "ref_gdn" && k4->is_reference);
    const auto* rref = kr.resolve_reference(OpKind::kGdnRecurrence, "bf16");
    assert(rref != nullptr && rref->name == "ref_gdn");

    std::printf("ALL PLUGIN & KERNEL REGISTRY TESTS PASSED\n");
    return 0;
}
