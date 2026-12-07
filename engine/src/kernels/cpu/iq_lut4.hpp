#pragma once

#include "strata/kernels/cpu/native_expert.hpp"

#include <memory>

namespace strata::kernels::cpu {

// AVX2's grouped rows and its singleton dot use different floating-point reductions.
enum class Lut4Arithmetic { Grouped, Reference, QuantIq3xxs };

bool iq_lut4_enabled();
using IqLut4Shadow = std::shared_ptr<const IqLut4Block[]>;
IqLut4Shadow iq_lut4_hold(const NativeFmt& f);
bool iq_lut4_gu(const NativeFmt& f, const void* const* act, int nt,
                float* const* out, int r0, int r1, Lut4Arithmetic arithmetic);
bool iq_lut4_down(const NativeFmt& f, const void* const* act, int nt,
                  float* const* out, int r0, int r1, Lut4Arithmetic arithmetic);

struct IqLut4CacheStats {
    size_t bytes, transcodes, hits, misses, evictions;
    double transcode_ms;
    size_t contended, queued, pending, full, unavailable;
};
IqLut4CacheStats iq_lut4_cache_stats();
void iq_lut4_wait_idle();

struct IqLut4Block {
    uint8_t codes[8][16]; // Low nibbles hold values 0..15, high nibbles hold 16..31.
    uint16_t d;
    uint8_t scales[4];
};
static_assert(sizeof(IqLut4Block) == 134);

// These two functions require AVX2, FMA and F16C. Their callers check the ISA first.
void iq_lut4_transcode(int type, const uint8_t* src, size_t src_stride, int blocks, int rows, IqLut4Block* dst);
void iq_lut4_rows(int type, const IqLut4Block* rows, const IqLut4Block* up, int blocks,
                  const void* const* act, int nt, float* const* out, int r0, int r1, Lut4Arithmetic arithmetic);

} // namespace strata::kernels::cpu
