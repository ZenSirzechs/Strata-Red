// Standalone IQ3_S gate/up benchmark. Both layouts use 110 bytes per 256 weights.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kH = 2560, kFF = 640, kRows = 4;
constexpr int kBlocks = kH / QK_K, kChunks = QK_K / 32;
constexpr int kSeedExperts = 16, kTokens = 8, kReps = 5;
constexpr size_t kRowBytes = kBlocks * sizeof(block_iq3_s);
constexpr size_t kUpOffset = kFF * kRowBytes;
constexpr size_t kExpertBytes = 2 * kUpOffset;
constexpr size_t kExperts = (size_t{1} << 30) / kExpertBytes;
static_assert(GGML_TYPE_IQ3_S == 21 && kFF % kRows == 0);

struct R4Chunk {
    uint8_t qs[kRows][8];
    uint32_t signs[kRows];
    uint8_t qh[kRows];
};

struct R4Block {
    R4Chunk chunks[kChunks];
    uint16_t d[kRows];
    uint8_t scales[IQ3S_N_SCALE][kRows];
};

struct R4Expert {
    R4Block gate[kFF / kRows][kBlocks];
    R4Block up[kFF / kRows][kBlocks];
};
static_assert(sizeof(R4Block) == kRows * sizeof(block_iq3_s));
static_assert(sizeof(R4Expert) == kExpertBytes);

using Activation = std::array<block_q8_K, kBlocks>;
using Output = std::array<float, kFF>;

void repack(const block_iq3_s* src, R4Block (&dst)[kFF / kRows][kBlocks]) {
    for (int group = 0; group < kFF / kRows; ++group) {
        for (int block = 0; block < kBlocks; ++block) {
            R4Block& packed = dst[group][block];
            for (int row = 0; row < kRows; ++row) {
                const block_iq3_s& original = src[(group * kRows + row) * kBlocks + block];
                packed.d[row] = original.d;
                for (int scale = 0; scale < IQ3S_N_SCALE; ++scale)
                    packed.scales[scale][row] = original.scales[scale];
                for (int chunk = 0; chunk < kChunks; ++chunk) {
                    R4Chunk& out = packed.chunks[chunk];
                    std::memcpy(out.qs[row], original.qs + 8 * chunk, sizeof(out.qs[row]));
                    std::memcpy(&out.signs[row], original.signs + 4 * chunk, sizeof(out.signs[row]));
                    out.qh[row] = original.qh[chunk];
                }
            }
        }
    }
}

constexpr auto spread_high_bits() {
    std::array<uint64_t, 256> table{};
    for (unsigned h = 0; h < table.size(); ++h)
        for (int bit = 0; bit < 8; ++bit)
            table[h] |= uint64_t((h >> bit) & 1) << (8 * bit);
    return table;
}

constexpr auto kHighBits = spread_high_bits();

inline __m256i grid(const R4Chunk& chunk, int row) {
    uint64_t low;
    std::memcpy(&low, chunk.qs[row], sizeof(low));
    const __m128i indices = _mm_unpacklo_epi8(_mm_cvtsi64_si128(low), _mm_cvtsi64_si128(kHighBits[chunk.qh[row]]));
    alignas(16) uint16_t index[8];
    _mm_store_si128(reinterpret_cast<__m128i*>(index), indices);
    return _mm256_setr_epi32(iq3s_grid[index[0]], iq3s_grid[index[1]], iq3s_grid[index[2]], iq3s_grid[index[3]],
                             iq3s_grid[index[4]], iq3s_grid[index[5]], iq3s_grid[index[6]], iq3s_grid[index[7]]);
}

inline __m256i dot_chunk(const R4Chunk& chunk, int row, int scale, __m256i act) {
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32(chunk.signs[row]),
        _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303));
    const __m256i mask = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ull));
    const __m256i negative = _mm256_cmpeq_epi8(_mm256_and_si256(bits, mask), mask);
    const __m256i sign = _mm256_or_si256(negative, _mm256_set1_epi8(1));
    const __m256i pairs = _mm256_maddubs_epi16(grid(chunk, row), _mm256_sign_epi8(act, sign));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(2 * scale + 1));
}

inline __m256 accumulate(__m256 sum, __m256i dots, float scale) {
    return _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(dots), sum);
}

inline __m128 add_halves(__m256 v) {
    return _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
}

__m128 dot_r4(const R4Block* weight, const Activation& act) {
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    for (int block = 0; block < kBlocks; ++block) {
        const R4Block& w = weight[block];
        const block_q8_K& a = act[block];
        __m256i dot0 = _mm256_setzero_si256(), dot1 = dot0, dot2 = dot0, dot3 = dot0;
        for (int chunk = 0; chunk < kChunks; ++chunk) {
            const R4Chunk& q = w.chunks[chunk];
            const __m256i values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs + 32 * chunk));
            const auto& scale = w.scales[chunk / 2];
            const int shift = 4 * (chunk % 2);
            dot0 = _mm256_add_epi32(dot0, dot_chunk(q, 0, (scale[0] >> shift) & 15, values));
            dot1 = _mm256_add_epi32(dot1, dot_chunk(q, 1, (scale[1] >> shift) & 15, values));
            dot2 = _mm256_add_epi32(dot2, dot_chunk(q, 2, (scale[2] >> shift) & 15, values));
            dot3 = _mm256_add_epi32(dot3, dot_chunk(q, 3, (scale[3] >> shift) & 15, values));
        }
        const __m128 scale = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w.d))),
                                        _mm_set1_ps(a.d));
        sum0 = accumulate(sum0, dot0, _mm_cvtss_f32(scale));
        sum1 = accumulate(sum1, dot1, _mm_cvtss_f32(_mm_shuffle_ps(scale, scale, 0x55)));
        sum2 = accumulate(sum2, dot2, _mm_cvtss_f32(_mm_shuffle_ps(scale, scale, 0xaa)));
        sum3 = accumulate(sum3, dot3, _mm_cvtss_f32(_mm_shuffle_ps(scale, scale, 0xff)));
    }
    // Four reductions together, each using the reference's high+low halves and two adjacent-pair adds.
    return _mm_hadd_ps(_mm_hadd_ps(add_halves(sum0), add_halves(sum1)),
                       _mm_hadd_ps(add_halves(sum2), add_halves(sum3)));
}

void r4_gu(const R4Expert& expert, const Activation& act, Output& ff) {
    for (int group = 0; group < kFF / kRows; ++group) {
        float gate[kRows], up[kRows];
        _mm_storeu_ps(gate, dot_r4(expert.gate[group], act));
        _mm_storeu_ps(up, dot_r4(expert.up[group], act));
        for (int row = 0; row < kRows; ++row)
            ff[group * kRows + row] = (gate[row] / (1.f + std::exp(-gate[row]))) * up[row];
    }
}

void current_gu(const block_iq3_s* weights, const Activation& act, Output& ff) {
    const void* input = act.data();
    float* output = ff.data();
    cpu::iq256_gu_rows(GGML_TYPE_IQ3_S, reinterpret_cast<const uint8_t*>(weights), kRowBytes, kUpOffset, kH,
                      &input, 1, &output, 0, kFF);
}

void quantize_expert(block_iq3_s* weights, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, 0.02f);
    std::array<float, kH> row;
    for (int r = 0; r < 2 * kFF; ++r) {
        for (float& x : row) x = normal(rng);
        ggml_quantize_chunk(GGML_TYPE_IQ3_S, row.data(), weights + r * kBlocks, 0, 1, kH, nullptr);
    }
}

template <typename Run>
double measure(Run run, bool hot, int threads) {
    std::atomic<int> ready{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (int worker = 0; worker < threads; ++worker) {
        workers.emplace_back([&, worker] {
            Output ff;
            const size_t begin = kExperts * worker / threads;
            const size_t end = kExperts * (worker + 1) / threads;
            run(hot ? 0 : begin, ff);  // warm the kernel and, for hot runs, the shared expert
            ready.fetch_add(1, std::memory_order_release);
            start.wait(false, std::memory_order_acquire);
            for (size_t e = begin; e < end; ++e) run(hot ? 0 : e, ff);
            volatile float sink = ff[worker];
            (void) sink;
        });
    }
    while (ready.load(std::memory_order_acquire) != threads) std::this_thread::yield();
    const auto before = std::chrono::steady_clock::now();
    start.store(true, std::memory_order_release);
    start.notify_all();
    for (auto& worker : workers) worker.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
}

void print_times(const char* name, bool hot, int threads, std::array<double, kReps> times) {
    std::sort(times.begin(), times.end());
    const double best = times.front(), median = times[kReps / 2];
    const double gb = kExperts * double(kExpertBytes) / 1e9;
    const double ms_per_expert = threads * 1e3 / kExperts;
    std::printf("%-9s %dT %-7s  best %6.2f GB/s  %7.4f ms/expert  median %6.2f GB/s  %7.4f ms/expert\n",
                hot ? "cache-hot" : "DRAM", threads, name, gb / best, best * ms_per_expert,
                gb / median, median * ms_per_expert);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (!cpu::cpu_avx2_ok()) {
        std::fprintf(stderr, "This benchmark requires AVX2, FMA and F16C.\n");
        return 77;
    }
    ggml_cpu_init();
    ggml_quantize_init(GGML_TYPE_IQ3_S);

    constexpr size_t expert_blocks = kExpertBytes / sizeof(block_iq3_s);
    constexpr size_t projection_blocks = kUpOffset / sizeof(block_iq3_s);
    std::printf("%s (AVX2, AVX-512 %d, reference variant %d)\n", cpu::cpu_name().c_str(),
                int(cpu::cpu_avx512_ok()), cpu::iq256_variant());
    std::printf("IQ3_S gate/up: H=%d FF=%d nt=1, %zu experts x %zu bytes = %.1f MB per layout; %d reps\n",
                kH, kFF, kExperts, kExpertBytes, kExperts * double(kExpertBytes) / 1e6, kReps);
    std::printf("Quantizing %d distinct experts.\n", kSeedExperts);
    auto weights = std::make_unique_for_overwrite<block_iq3_s[]>(kExperts * expert_blocks);
    auto packed = std::make_unique_for_overwrite<R4Expert[]>(kExperts);
    std::mt19937 weights_rng(1234);
    for (size_t e = 0; e < kSeedExperts; ++e) {
        block_iq3_s* expert = weights.get() + e * expert_blocks;
        quantize_expert(expert, weights_rng);
        repack(expert, packed[e].gate);
        repack(expert + projection_blocks, packed[e].up);
    }

    std::array<Activation, kTokens> activations;
    std::mt19937 act_rng(77);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::array<float, kH> x;
    double max_abs = 0, max_rel = 0;
    int mismatches = 0;
    for (Activation& act : activations) {
        for (float& value : x) value = normal(act_rng);
        cpu::q8k_quant_avx2(x.data(), act.data(), kH);
        for (size_t e = 0; e < kSeedExperts; ++e) {
            Output reference, candidate;
            current_gu(weights.get() + e * expert_blocks, act, reference);
            r4_gu(packed[e], act, candidate);
            for (int row = 0; row < kFF; ++row) {
                if (std::memcmp(&reference[row], &candidate[row], sizeof(float)) == 0) continue;
                const double abs_error = std::abs(double(candidate[row]) - reference[row]);
                max_abs = std::max(max_abs, abs_error);
                max_rel = std::max(max_rel, abs_error / std::abs(double(reference[row])));
                ++mismatches;
            }
        }
    }
    std::printf("Parity: %d/%d bitwise mismatches, max abs %.9g, max rel %.9g\n", mismatches,
                kSeedExperts * kTokens * kFF, max_abs, max_rel);
    if (mismatches != 0) return 1;

    for (size_t e = kSeedExperts; e < kExperts; ++e) {
        const size_t seed = e % kSeedExperts;
        std::memcpy(weights.get() + e * expert_blocks, weights.get() + seed * expert_blocks, kExpertBytes);
        std::memcpy(&packed[e], &packed[seed], kExpertBytes);
    }

    const auto current = [&](size_t e, Output& ff) { current_gu(weights.get() + e * expert_blocks, activations[0], ff); };
    const auto r4 = [&](size_t e, Output& ff) { r4_gu(packed[e], activations[0], ff); };
    std::puts("GB/s is aggregate; ms/expert is wall time scaled by the number of workers.");
    for (bool hot : {false, true}) {
        for (int threads : {1, 8}) {
            std::array<double, kReps> current_times, r4_times;
            for (int rep = 0; rep < kReps; ++rep) {
                if (rep % 2 == 0) {
                    current_times[rep] = measure(current, hot, threads);
                    r4_times[rep] = measure(r4, hot, threads);
                } else {
                    r4_times[rep] = measure(r4, hot, threads);
                    current_times[rep] = measure(current, hot, threads);
                }
            }
            print_times("current", hot, threads, current_times);
            print_times("R4", hot, threads, r4_times);
        }
    }
}
