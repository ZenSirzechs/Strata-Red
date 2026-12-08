// src/kernels/cpu/tier_stubs.cpp - compile-time stubs for x86 ISA tiers omitted by STRATA_X86_TIER.
// Reached only if a caller bypasses the runtime CPU feature checks; every compiled tier keeps its real kernels.
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/iq_avx1.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/kq_avx1.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/nvfp4_avx512.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels::cpu {
namespace {

[[noreturn]] void tier_unreachable(const char* name) {
    std::fprintf(stderr, "strata: %s was omitted from this slim STRATA_X86_TIER build\n", name);
    std::abort();
}

}  // namespace

#ifdef STRATA_TIER_NO_AVX512
void act_quant_q8_1(const float* x, int n, ActQ& a) {
#ifndef STRATA_TIER_NO_AVX2
    act_quant_q8_1_avx2(x, n, a);
#else
    a.nchunks = n / QKA;
    for (int k = 0; k < a.nchunks; ++k) {
        const float* xb = x + k * QKA;
        float amax = 0.f;
        for (int j = 0; j < QKA; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
        const float s = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = s > 0.f ? 1.f / s : 0.f;
        int32_t sum = 0;
        int8_t* q = a.q + k * QKA;
        for (int j = 0; j < QKA; ++j) {
            const float t = xb[j] * inv;
            const float r = t + (t >= 0.f ? 0.5f : -0.5f);
            int v = (int) r;
            v = v < -127 ? -127 : (v > 127 ? 127 : v);
            q[j] = (int8_t) v;
            sum += v;
        }
        a.scale[k] = s;
        a.sum[k] = sum;
        a.hx[k] = s * (float) sum;
    }
#endif
}

void s2_expert_vnni(const uint8_t*, const float*, float*, ExpertScratch&) { tier_unreachable("s2_expert_vnni"); }
void s2_expert_vnni_q(const uint8_t*, const ActQ&, float*, ExpertScratch&) { tier_unreachable("s2_expert_vnni_q"); }
void s2_expert_gu_rows(const uint8_t*, const ActQ&, float*, int, int) { tier_unreachable("s2_expert_gu_rows"); }
void s2_expert_down_rows(const uint8_t*, const ActQ&, float*, int, int) { tier_unreachable("s2_expert_down_rows"); }
void s2_expert_gu_rows_multi(const uint8_t*, const ActQ* const*, int, float* const*, int, int) {
    tier_unreachable("s2_expert_gu_rows_multi");
}
void s2_expert_down_rows_multi(const uint8_t*, const ActQ* const*, int, float* const*, int, int) {
    tier_unreachable("s2_expert_down_rows_multi");
}
void s2_expert_vnni_multi(const uint8_t*, const ActQ* const*, int, float* const*, ExpertScratchMulti&) {
    tier_unreachable("s2_expert_vnni_multi");
}
void q2_0_gguf_rows_multi(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    tier_unreachable("q2_0_gguf_rows_multi");
}
void s2_expert_scalar(const uint8_t*, const float*, float*, bool) { tier_unreachable("s2_expert_scalar"); }

void iq512_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq512_gu_rows");
}
void iq512_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq512_rows");
}
bool iq512_gather_on() noexcept { return false; }
bool iq512x_supported(int) noexcept { return false; }
void iq512x_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq512x_rows");
}
void q50_512_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("q50_512_down_rows");
}
bool iq512f_supported(int) noexcept { return false; }
bool q2_rows_512_ok() { return false; }
void iq512_reference_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq512_reference_gu_rows");
}
void iq512_fused_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq512_fused_gu_rows");
}
void kq512_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int, bool) {
    tier_unreachable("kq512_gu_rows");
}
void kq512_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, bool) {
    tier_unreachable("kq512_rows");
}
void i8_cpu_avx512_quantize(const float*, void*, int) { tier_unreachable("i8_cpu_avx512_quantize"); }
void i8_cpu_avx512_expert(int, int, int, int, const uint8_t*, size_t, size_t, size_t, size_t, const void* const*, int, float* const*) {
    tier_unreachable("i8_cpu_avx512_expert");
}
bool nvfp4_512_fits(int) { return false; }
void nvfp4_512_gu_rows(const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int, float, float) {
    tier_unreachable("nvfp4_512_gu_rows");
}
void nvfp4_512_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float) {
    tier_unreachable("nvfp4_512_rows");
}
#endif

#ifdef STRATA_TIER_NO_AVX1
void act_quant_q8_1_avx1(const float*, int, ActQ&) { tier_unreachable("act_quant_q8_1_avx1"); }
void q2_0_gguf_rows_multi_avx1_legacy(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    tier_unreachable("q2_0_gguf_rows_multi_avx1_legacy");
}
void q2_0_gguf_rows_multi_avx1(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    tier_unreachable("q2_0_gguf_rows_multi_avx1");
}
void bf16_rows_dot_multi_avx1(const uint16_t*, int, int, const float*, int, float*) {
    tier_unreachable("bf16_rows_dot_multi_avx1");
}
void iq128_down_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq128_down_rows");
}
bool iq128_down_supported(int) noexcept { return false; }
void iq128_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq128_gu_rows");
}
bool iq128_supported(int) noexcept { return false; }
void q8k_quant_avx1(const float*, void*, int64_t) { tier_unreachable("q8k_quant_avx1"); }
#endif

#ifdef STRATA_TIER_NO_AVX2
void act_quant_q8_1_avx2(const float*, int, ActQ&) { tier_unreachable("act_quant_q8_1_avx2"); }
void q2_0_gguf_rows_multi_avx2(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    tier_unreachable("q2_0_gguf_rows_multi_avx2");
}
bool q2_bitplane_enabled() { return false; }
void q2_0_gguf_rows_multi_avx2_legacy(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    tier_unreachable("q2_0_gguf_rows_multi_avx2_legacy");
}
void q2_0_gguf_rows_multi_avx2_v(bool, const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    tier_unreachable("q2_0_gguf_rows_multi_avx2_v");
}
bool iq256x_supported(int) noexcept { return false; }
void iq256x_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq256x_rows");
}
int iq256_variant() noexcept { return 0; }
int iq256_variants() noexcept { return 0; }
void iq256_gu_rows_v(int, int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq256_gu_rows_v");
}
void iq256_rows_v(int, int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq256_rows_v");
}
void iq256_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq256_gu_rows");
}
void iq256_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq256_rows");
}
void iq256_gu_rows_exact_one(int, const uint8_t*, size_t, size_t, int, const void*, float*, int, int) {
    tier_unreachable("iq256_gu_rows_exact_one");
}
void iq4nl256_down_rows_v(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq4nl256_down_rows_v");
}
void iq4nl256_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("iq4nl256_down_rows");
}
void q8k_quant_avx2(const float*, void*, int64_t) { tier_unreachable("q8k_quant_avx2"); }
void kq256_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("kq256_gu_rows");
}
void kq256_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    tier_unreachable("kq256_rows");
}
void bf16_rows_dot(const uint16_t*, int, int, const float*, float*) { tier_unreachable("bf16_rows_dot"); }
void bf16_rows_dot_multi(const uint16_t*, int, int, const float*, int, float*) {
    tier_unreachable("bf16_rows_dot_multi");
}
bool nvfp4_256_fits(int) { return false; }
void nvfp4_256_gu_rows(const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int, float, float) {
    tier_unreachable("nvfp4_256_gu_rows");
}
void nvfp4_256_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float) {
    tier_unreachable("nvfp4_256_rows");
}
#endif

}  // namespace strata::kernels::cpu
