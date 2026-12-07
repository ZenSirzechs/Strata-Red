#include "iq_lut4.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <array>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace strata::kernels::cpu {
namespace {

constexpr int kChunks = QK_K / 32;
constexpr int8_t kIq3sLut[16] = {1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15};
constexpr int8_t kIq3xxsLut[16] = {4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62};

template <int MagnitudeShift, size_t N>
std::array<uint32_t, N> grid_codes(const uint32_t (&grid)[N]) {
    std::array<uint32_t, N> result{};
    for (size_t i = 0; i < N; ++i)
        for (int j = 0; j < 4; ++j)
            result[i] |= ((grid[i] >> (8 * j + MagnitudeShift)) & 7) << (8 * j);
    return result;
}

constexpr std::array<uint32_t, 16> sign_codes() {
    std::array<uint32_t, 16> result{};
    for (int s = 0; s < 16; ++s)
        for (int j = 0; j < 4; ++j)
            result[s] |= ((uint32_t(s) >> j) & 1) << (8 * j + 3);
    return result;
}
constexpr auto kSigns = sign_codes();

template <bool XXS>
void transcode(const uint8_t* src, size_t src_stride, int blocks, int rows, IqLut4Block* dst) {
    using Original = std::conditional_t<XXS, block_iq3_xxs, block_iq3_s>;
    const auto& grid = []() -> const auto& {
        if constexpr (XXS) {
            static const auto codes = grid_codes<3>(iq3xxs_grid);
            return codes;
        } else {
            static const auto codes = grid_codes<1>(iq3s_grid);
            return codes;
        }
    }();
    for (int r = 0; r < rows; ++r, src += src_stride) {
        for (int b = 0; b < blocks; ++b, ++dst) {
            Original original;
            std::memcpy(&original, src + size_t(b) * sizeof(Original), sizeof(Original));
            dst->d = original.d;
            for (int c = 0; c < kChunks; ++c) {
                unsigned signs;
                unsigned qh = 0;
                if constexpr (XXS) {
                    uint32_t meta;
                    std::memcpy(&meta, original.qs + 64 + 4 * c, sizeof(meta));
                    const uint8_t scale = uint8_t(meta >> 28);
                    if (c % 2 == 0) dst->scales[c / 2] = scale;
                    else dst->scales[c / 2] |= uint8_t(scale << 4);
                    signs = unsigned(ksigns_iq2xs[meta & 127]) |
                            (unsigned(ksigns_iq2xs[(meta >> 7) & 127]) << 8) |
                            (unsigned(ksigns_iq2xs[(meta >> 14) & 127]) << 16) |
                            (unsigned(ksigns_iq2xs[(meta >> 21) & 127]) << 24);
                } else {
                    qh = original.qh[c];
                    std::memcpy(&signs, original.signs + 4 * c, sizeof(signs));
                }
                for (int g = 0; g < 4; ++g) {
                    const unsigned lo = original.qs[8 * c + g] | (((qh >> g) & 1) << 8);
                    const unsigned hi = original.qs[8 * c + g + 4] | (((qh >> (g + 4)) & 1) << 8);
                    const uint32_t low = grid[lo] | kSigns[(signs >> (4 * g)) & 15];
                    const uint32_t high = grid[hi] | kSigns[(signs >> (4 * (g + 4))) & 15];
                    const uint32_t packed = low | (high << 4);
                    std::memcpy(dst->codes[c] + 4 * g, &packed, sizeof(packed));
                }
            }
            if constexpr (!XXS) std::memcpy(dst->scales, original.scales, sizeof(dst->scales));
        }
    }
}

struct alignas(32) ScaleVectors {
    int16_t lanes[16][16]{};
    constexpr ScaleVectors() {
        for (int s = 0; s < 16; ++s)
            for (int lane = 0; lane < 16; ++lane)
                lanes[s][lane] = 2 * s + 1;
    }
};
constexpr ScaleVectors kScales;

template <Lut4Arithmetic Arithmetic>
inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    if constexpr (Arithmetic == Lut4Arithmetic::Grouped) {
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(_mm_hadd_ps(s, s));
    } else {
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
    }
}

template <bool XXS, int NT, Lut4Arithmetic Arithmetic>
inline void dot(const IqLut4Block* row, int blocks, const block_q8_K* const* y,
                __m256i lut, float* result) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    const __m256i mask = _mm256_set1_epi8(15);
    for (int b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int c = 0; c < kChunks; ++c) {
            const __m256i packed = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.codes[c])));
            const __m256i nibbles = _mm256_blend_epi32(packed, _mm256_srli_epi16(packed, 4), 0xf0);
            const __m256i w = _mm256_shuffle_epi8(lut, _mm256_and_si256(nibbles, mask));
            const __m256i magnitude = _mm256_abs_epi8(w);
            const int index = (blk.scales[c / 2] >> (4 * (c % 2))) & 15;
            const __m256i scale = _mm256_load_si256(reinterpret_cast<const __m256i*>(kScales.lanes[index]));
            for (int t = 0; t < NT; ++t) {
                const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][b].qs + 32 * c));
                const __m256i pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(q8, w));
                acc[t][c % 2] = _mm256_add_epi32(acc[t][c % 2], _mm256_madd_epi16(pairs, scale));
            }
        }
        float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(blk.d)));
        if constexpr (XXS && Arithmetic == Lut4Arithmetic::Grouped) d *= 0.25f;
        for (int t = 0; t < NT; ++t) {
            float scale = d * y[t][b].d;
            if constexpr (XXS && Arithmetic == Lut4Arithmetic::QuantIq3xxs) scale *= 0.25f;
            const __m256i sum = _mm256_add_epi32(acc[t][0], acc[t][1]);
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(sum), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        result[t] = hsum8<Arithmetic>(accf[t]);
        if constexpr (XXS && Arithmetic == Lut4Arithmetic::Reference) result[t] *= 0.25f;
    }
}

template <bool XXS, int NT, Lut4Arithmetic Arithmetic>
void rows(const IqLut4Block* gate, const IqLut4Block* up, int blocks,
          const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_K*>(act[t]);
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(XXS ? kIq3xxsLut : kIq3sLut)));
    if (up != nullptr) {
        for (int r = r0; r < r1; ++r) {
            float g[NT], u[NT];
            dot<XXS, NT, Arithmetic>(gate + size_t(r) * blocks, blocks, y, lut, g);
            dot<XXS, NT, Arithmetic>(up + size_t(r) * blocks, blocks, y, lut, u);
            for (int t = 0; t < NT; ++t) out[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    } else {
        for (int r = r0; r < r1; ++r) {
            float value[NT];
            dot<XXS, NT, Arithmetic>(gate + size_t(r) * blocks, blocks, y, lut, value);
            for (int t = 0; t < NT; ++t) out[t][r] = value[t];
        }
    }
}

template <bool XXS, Lut4Arithmetic Arithmetic>
void grouped_rows(const IqLut4Block* gate, const IqLut4Block* up, int blocks,
                  const void* const* act, int nt, float* const* out, int r0, int r1) {
    while (nt >= 4) {
        rows<XXS, 4, Arithmetic>(gate, up, blocks, act, out, r0, r1);
        act += 4;
        out += 4;
        nt -= 4;
    }
    switch (nt) {
        case 3: rows<XXS, 3, Arithmetic>(gate, up, blocks, act, out, r0, r1); break;
        case 2: rows<XXS, 2, Arithmetic>(gate, up, blocks, act, out, r0, r1); break;
        case 1: rows<XXS, 1, Arithmetic>(gate, up, blocks, act, out, r0, r1); break;
    }
}

} // namespace

void iq_lut4_transcode(int type, const uint8_t* src, size_t src_stride, int blocks, int rows, IqLut4Block* dst) {
    if (type == 18) transcode<true>(src, src_stride, blocks, rows, dst);
    else transcode<false>(src, src_stride, blocks, rows, dst);
}

void iq_lut4_rows(int type, const IqLut4Block* gate, const IqLut4Block* up, int blocks,
                  const void* const* act, int nt, float* const* out, int r0, int r1, Lut4Arithmetic arithmetic) {
    if (type == 18) {
        switch (arithmetic) {
            case Lut4Arithmetic::Grouped: grouped_rows<true, Lut4Arithmetic::Grouped>(gate, up, blocks, act, nt, out, r0, r1); break;
            case Lut4Arithmetic::Reference: grouped_rows<true, Lut4Arithmetic::Reference>(gate, up, blocks, act, nt, out, r0, r1); break;
            case Lut4Arithmetic::QuantIq3xxs: grouped_rows<true, Lut4Arithmetic::QuantIq3xxs>(gate, up, blocks, act, nt, out, r0, r1); break;
        }
    } else if (arithmetic == Lut4Arithmetic::Grouped) {
        grouped_rows<false, Lut4Arithmetic::Grouped>(gate, up, blocks, act, nt, out, r0, r1);
    } else {
        grouped_rows<false, Lut4Arithmetic::Reference>(gate, up, blocks, act, nt, out, r0, r1);
    }
}

} // namespace strata::kernels::cpu
