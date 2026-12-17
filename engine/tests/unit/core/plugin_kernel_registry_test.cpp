#include "strata/core/builtin_plugins.hpp"
#include "strata/core/kernel_registry.hpp"
#include "strata/core/model_plugin.hpp"

#include <cassert>
#include <cstdio>
#include <string>

int main() {
    using namespace strata::core;

    // 1. Built-in plugin & kernel auto-registration (wired into strata_engine & startup)
    register_builtin_plugins_and_kernels();
    const auto* b_q4 = ModelPluginRegistry::instance().find("qwen4-35b-a3b");
    assert(b_q4 != nullptr && b_q4->spec.has(kCapPle) && b_q4->spec.has(kCapGdn) && b_q4->spec.has(kCapVision));
    assert(b_q4->spec.architecture == "qwen4exp");
    const auto* b_q35 = ModelPluginRegistry::instance().find_by_architecture("qwen35moe");
    assert(b_q35 != nullptr && b_q35->spec.family == strata::ModelFamily::Qwen35Moe);
    const auto* b_ds = ModelPluginRegistry::instance().find("deepseek-v4");
    assert(b_ds != nullptr && b_ds->spec.has(kCapMla) && !b_ds->spec.has(kCapPle));
    const auto* b_k = KernelRegistry::instance().resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "qwen4-35b-a3b");
    assert(b_k != nullptr && b_k->name == "qwen4_sm89_fused_gdn");
    const auto* b_fb = KernelRegistry::instance().resolve(OpKind::kGdnRecurrence, "bf16", ArchTag::kCudaSm89, "unknown-new-model");
    assert(b_fb != nullptr && b_fb->is_reference && b_fb->name == "ref_gdn_recurrence");

    // 2. Startup arch/geometry report helpers
    assert(arch_tag_from_cc(8, 9) == ArchTag::kCudaSm89);
    assert(arch_tag_from_cc(12, 0) == ArchTag::kCudaSm120);
    assert(resolve_plugin_id_for_geometry("q4_lite") == "qwen4-35b-a3b");
    assert(resolve_plugin_id_for_geometry("deepseek_v4") == "deepseek-v4");
    const std::string rep_sm89 = format_plugin_kernel_report("qwen4-35b-a3b", ArchTag::kCudaSm89);
    assert(rep_sm89.find("qwen4_sm89_fused_gdn") != std::string::npos);
    assert(rep_sm89.find("sm89_moe_fused_iq4nl") != std::string::npos);
    const std::string rep_cpu = format_plugin_kernel_report("deepseek-v4", ArchTag::kCpu);
    assert(rep_cpu.find("ref_gdn_recurrence") != std::string::npos);

    // 3. Dynamic registration, hook upgrade & priority resolution tests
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
    const auto* q4 = pr.find("qwen4-35b-a3b");
    assert(q4 != nullptr && q4->spec.has(kCapPle) && !q4->spec.has(kCapMla));
    // A spec-only plugin has no hooks until set_hooks installs them.
    assert(!q4->forward.gdn_layer);
    bool installed = pr.set_hooks("qwen4-35b-a3b", WeightLoaderHooks{}, ForwardGraphHooks{},
                                  ModelOpsHooks{});
    assert(installed);
    assert(!pr.set_hooks("does-not-exist", {}, {}, {}));

    auto& kr = KernelRegistry::instance();
    kr.clear_for_test();
    kr.register_kernel({OpKind::kMoEGemv, "*", ArchTag::kAny, "", "ref_moe_gemv", true, nullptr});
    kr.register_kernel({OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm89, "", "sm89_iq4nl_generic", false, nullptr});
    kr.register_kernel({OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm89, "qwen4-35b-a3b", "sm89_iq4nl_qwen4_fused", false, nullptr});

    const auto* k1 = kr.resolve(OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm89, "qwen4-35b-a3b");
    assert(k1 != nullptr && k1->name == "sm89_iq4nl_qwen4_fused");
    const auto* k2 = kr.resolve(OpKind::kMoEGemv, "iq4_nl", ArchTag::kCudaSm89, "other-moe-model");
    assert(k2 != nullptr && k2->name == "sm89_iq4nl_generic");
    const auto* k3 = kr.resolve(OpKind::kMoEGemv, "q6_k", ArchTag::kCudaSm89, "other-moe-model");
    assert(k3 != nullptr && k3->is_reference && k3->name == "ref_moe_gemv");

    // Typed resolution: unbound descriptors yield nullptr, bound ones cast to the caller's exact type.
    using MockFn = int (*)(int);
    auto mock_ref = [](int x) -> int { return x + 1; };
    auto mock_fast = [](int x) -> int { return x * 2; };
    kr.clear_for_test();
    kr.register_kernel({OpKind::kQuantDequant, "*", ArchTag::kAny, "", "mock_ref", true,
                        reinterpret_cast<void*>(+mock_ref)});
    assert(kr.resolve_as<MockFn>(OpKind::kQuantDequant, "q4", ArchTag::kAny) == +mock_ref);
    assert(kr.resolve_as<MockFn>(OpKind::kQuantDequant, "q4", ArchTag::kAny)(20) == 21);
    kr.register_kernel({OpKind::kQuantDequant, "q4", ArchTag::kCudaSm89, "", "mock_fast", false,
                        reinterpret_cast<void*>(+mock_fast)});
    assert(kr.resolve_as<MockFn>(OpKind::kQuantDequant, "q4", ArchTag::kCudaSm89)(20) == 40);
    kr.register_kernel({OpKind::kQuantDequant, "q4", ArchTag::kCudaSm120, "", "mock_unbound", false, nullptr});
    assert(kr.resolve_as<MockFn>(OpKind::kQuantDequant, "q4", ArchTag::kCudaSm120) == nullptr);

    std::printf("plugin_kernel_registry_test: ALL PASS (%s)\n", rep_sm89.c_str());
    return 0;
}
