// Standalone LUT4 transcode and AVX2 expert-row benchmark.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kChunks = QK_K / 32;
constexpr int kSeeds = 4, kReps = 5;
constexpr size_t kDramBytes = (size_t{1025} << 20);
constexpr int8_t kIq3sLut[16] = {1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15};
constexpr int8_t kIq3xxsLut[16] = {4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62};
constexpr int8_t kIq2Lut[16] = {8, 25, 43, 0, 0, 0, 0, 0, -8, -25, -43, 0, 0, 0, 0, 0};

template<class Original, bool TwoScales, int ScaleBytes, const int8_t (&Lut)[16], int ScaleDivisor>
struct Format {
    using Source = Original;
    static constexpr bool two_scales = TwoScales;
    static constexpr float scale_factor = 1.0f / ScaleDivisor;
    static constexpr const int8_t (&lut)[16] = Lut;
    struct Block {
        uint8_t codes[kChunks][16];  // Low nibbles are values 0..15, high nibbles are values 16..31.
        uint16_t d;
        uint8_t scales[ScaleBytes];
    };
    static_assert(sizeof(Block) == 128 + 2 + ScaleBytes);
};

using Iq3s = Format<block_iq3_s, false, 4, kIq3sLut, 1>;
using Iq3xxs = Format<block_iq3_xxs, false, 4, kIq3xxsLut, 4>;
using Iq2s = Format<block_iq2_s, true, 8, kIq2Lut, 8>;
using Iq2xs = Format<block_iq2_xs, true, 8, kIq2Lut, 8>;
using Iq2xxs = Format<block_iq2_xxs, false, 4, kIq2Lut, 8>;

template<class T>
T read_word(const void* src) {
    T result;
    std::memcpy(&result, src, sizeof(result));
    return result;
}

template<class F, int N>
void pack_grid(uint8_t* codes, int offset, uint64_t grid, unsigned signs) {
    for (int i = 0; i < N; ++i) {
        const int value = (grid >> (8 * i)) & 255;
        const int8_t* code = std::find(F::lut, F::lut + 8, value);
        if (code == F::lut + 8)
            throw std::runtime_error("grid magnitude missing from LUT");
        const unsigned nibble = (code - F::lut) | (((signs >> i) & 1) << 3);
        const int weight = offset + i;
        codes[weight & 15] |= uint8_t(nibble << (weight < 16 ? 0 : 4));
    }
}

template<class F>
typename F::Block transcode_block(const typename F::Source& src) {
    typename F::Block dst{};
    dst.d = src.d;
    for (int c = 0; c < kChunks; ++c) {
        uint32_t meta = 0;
        if constexpr (std::is_same_v<F, Iq3xxs>)
            meta = read_word<uint32_t>(src.qs + 64 + c * 4);
        else if constexpr (std::is_same_v<F, Iq2xxs>)
            meta = read_word<uint32_t>(reinterpret_cast<const uint8_t*>(src.qs) + c * 8 + 4);
        if constexpr (std::is_same_v<F, Iq3xxs> || std::is_same_v<F, Iq2xxs>)
            dst.scales[c / 2] |= uint8_t((meta >> 28) << (4 * (c % 2)));
        if constexpr (std::is_same_v<F, Iq3s> || std::is_same_v<F, Iq3xxs>) {
            for (int g = 0; g < 8; ++g) {
                if constexpr (std::is_same_v<F, Iq3s>) {
                    const int index = src.qs[c * 8 + g] | (((src.qh[c] >> g) & 1) << 8);
                    const int signs = src.signs[c * 4 + g / 2] >> (4 * (g % 2));
                    pack_grid<F, 4>(dst.codes[c], g * 4, iq3s_grid[index], signs);
                } else {
                    const int signs = ksigns_iq2xs[(meta >> (7 * (g / 2))) & 127] >> (4 * (g % 2));
                    pack_grid<F, 4>(dst.codes[c], g * 4, iq3xxs_grid[src.qs[c * 8 + g]], signs);
                }
            }
        } else {
            for (int g = 0; g < 4; ++g) {
                const int pos = c * 4 + g;
                if constexpr (std::is_same_v<F, Iq2s>) {
                    const int index = src.qs[pos] | (((src.qh[c] >> (2 * g)) & 3) << 8);
                    pack_grid<F, 8>(dst.codes[c], g * 8, iq2s_grid[index], src.qs[32 + pos]);
                } else if constexpr (std::is_same_v<F, Iq2xs>) {
                    const uint16_t index = src.qs[pos];
                    pack_grid<F, 8>(dst.codes[c], g * 8, iq2xs_grid[index & 511], ksigns_iq2xs[index >> 9]);
                } else {
                    const auto* bytes = reinterpret_cast<const uint8_t*>(src.qs) + c * 8;
                    pack_grid<F, 8>(dst.codes[c], g * 8, iq2xxs_grid[bytes[g]], ksigns_iq2xs[(meta >> (7 * g)) & 127]);
                }
            }
        }
    }
    if constexpr (std::is_same_v<F, Iq3s> || F::two_scales)
        std::memcpy(dst.scales, src.scales, sizeof(dst.scales));
    return dst;
}

struct ScaleVectors {
    int16_t single[16][16]{};
    int16_t split[256][16]{};
    constexpr ScaleVectors() {
        for (int s = 0; s < 256; ++s) {
            for (int i = 0; i < 8; ++i) {
                split[s][i] = 2 * (s & 15) + 1;
                split[s][i + 8] = 2 * (s >> 4) + 1;
            }
        }
        for (int s = 0; s < 16; ++s)
            for (int i = 0; i < 16; ++i)
                single[s][i] = 2 * s + 1;
    }
};

alignas(32) constexpr ScaleVectors kScaleVectors;

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(_mm_hadd_ps(s, s));
}

template<class F, int NT>
inline void lut4_dot(const typename F::Block* row, int blocks, const block_q8_K* const* y,
                     __m256i lut, float* result) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    const __m256i mask = _mm256_set1_epi8(15);
    for (int b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        __m256i acc[NT][2];
        for (int t = 0; t < NT; ++t)
            acc[t][0] = acc[t][1] = _mm256_setzero_si256();
        for (int c = 0; c < kChunks; ++c) {
            const __m256i packed = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.codes[c])));
            const __m256i nibbles = _mm256_blend_epi32(packed, _mm256_srli_epi16(packed, 4), 0xf0);
            const __m256i w = _mm256_shuffle_epi8(lut, _mm256_and_si256(nibbles, mask));
            const __m256i magnitude = _mm256_abs_epi8(w);
            const int16_t* scales;
            if constexpr (F::two_scales)
                scales = kScaleVectors.split[blk.scales[c]];
            else
                scales = kScaleVectors.single[(blk.scales[c / 2] >> (4 * (c % 2))) & 15];
            const __m256i scale = _mm256_load_si256(reinterpret_cast<const __m256i*>(scales));
            for (int t = 0; t < NT; ++t) {
                const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][b].qs + 32 * c));
                // Match the original sign-on-activation dot, including vpsignb's wrap for -128.
                const __m256i pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(q8, w));
                acc[t][c % 2] = _mm256_add_epi32(acc[t][c % 2], _mm256_madd_epi16(pairs, scale));
            }
        }
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(blk.d))) * F::scale_factor;
        for (int t = 0; t < NT; ++t) {
            const __m256i sum = _mm256_add_epi32(acc[t][0], acc[t][1]);
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][b].d), _mm256_cvtepi32_ps(sum), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) result[t] = hsum8(accf[t]);
}

struct Shape {
    int width, rows;
    bool gu;
    int blocks_per_row() const { return width / QK_K; }
    size_t projection_blocks() const { return size_t(rows) * blocks_per_row(); }
    size_t expert_blocks() const { return (gu ? 2 : 1) * projection_blocks(); }
};

template<class F, int NT>
void lut4_rows(const typename F::Block* expert, const Shape& shape, const void* const* act, float* const* out) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_K*>(act[t]);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(F::lut)));
    const int blocks = shape.blocks_per_row();
    const auto* up = expert + shape.projection_blocks();
    if (shape.gu) {
        for (int r = 0; r < shape.rows; ++r, expert += blocks, up += blocks) {
            float g[NT], u[NT];
            lut4_dot<F, NT>(expert, blocks, y, lut, g);
            lut4_dot<F, NT>(up, blocks, y, lut, u);
            for (int t = 0; t < NT; ++t) out[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    } else {
        for (int r = 0; r < shape.rows; ++r, expert += blocks) {
            float value[NT];
            lut4_dot<F, NT>(expert, blocks, y, lut, value);
            for (int t = 0; t < NT; ++t) out[t][r] = value[t];
        }
    }
}

struct Activations {
    std::vector<block_q8_K> data[2];
    const void* ptr[2];
    explicit Activations(const Shape& shape) {
        std::mt19937 rng(77);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::vector<float> values(shape.width);
        for (int t = 0; t < 2; ++t) {
            for (auto& v : values) v = normal(rng) * (shape.gu ? 1.0f : 0.1f);
            data[t].resize(shape.blocks_per_row());
            cpu::q8k_quant_avx2(values.data(), data[t].data(), shape.width);
            ptr[t] = data[t].data();
        }
    }
};

struct Output {
    std::vector<float> data[2];
    float* ptr[2];
    explicit Output(int rows) {
        for (int t = 0; t < 2; ++t) {
            data[t].resize(rows);
            ptr[t] = data[t].data();
        }
    }
};

template<class F>
void make_seeds(ggml_type type, const Shape& shape, uint8_t* original, typename F::Block* packed) {
    const size_t row_bytes = size_t(shape.blocks_per_row()) * sizeof(typename F::Source);
    const size_t rows = kSeeds * shape.expert_blocks() / shape.blocks_per_row();
    std::mt19937 rng(1234 + type);
    std::normal_distribution<float> normal(0.f, 0.02f);
    std::vector<float> values(shape.width), importance(shape.width, 1.0f);
    const float* imatrix = ggml_quantize_requires_imatrix(type) ? importance.data() : nullptr;
    for (size_t row = 0; row < rows; ++row) {
        for (auto& value : values) value = normal(rng);
        auto* src = original + row * row_bytes;
        if (ggml_quantize_chunk(type, values.data(), src, 0, 1, shape.width, imatrix) != row_bytes)
            throw std::runtime_error("ggml returned a different row size");
        for (int b = 0; b < shape.blocks_per_row(); ++b) {
            const auto block = read_word<typename F::Source>(src + b * sizeof(typename F::Source));
            packed[row * shape.blocks_per_row() + b] = transcode_block<F>(block);
        }
    }
}

void current_rows(ggml_type type, const uint8_t* expert, size_t block_bytes, const Shape& shape,
                  const void* const* act, int nt, float* const* out) {
    const size_t stride = shape.blocks_per_row() * block_bytes;
    if (shape.gu)
        cpu::iq256_gu_rows(type, expert, stride, shape.rows * stride, shape.width, act, nt, out, 0, shape.rows);
    else
        cpu::iq256_rows(type, expert, stride, shape.width, act, nt, out, 0, shape.rows);
}

template<class F, int NT>
bool compare(ggml_type type, const Shape& shape, const Activations& act,
             const uint8_t* original, const typename F::Block* packed) {
    size_t mismatches = 0;
    double abs_error = 0, rel_error = 0;
    Output current(shape.rows), lut4(shape.rows);
    for (int e = 0; e < kSeeds; ++e) {
        current_rows(type, original + e * shape.expert_blocks() * sizeof(typename F::Source),
                     sizeof(typename F::Source), shape, act.ptr, NT, current.ptr);
        lut4_rows<F, NT>(packed + e * shape.expert_blocks(), shape, act.ptr, lut4.ptr);
        for (int t = 0; t < NT; ++t) {
            for (int r = 0; r < shape.rows; ++r) {
                const float x = current.data[t][r], y = lut4.data[t][r];
                if (std::memcmp(&x, &y, sizeof(x)) == 0) continue;
                ++mismatches;
                const double error = std::abs(double(x) - y);
                abs_error = std::max(abs_error, error);
                rel_error = std::max(rel_error, error / std::max(1e-30, std::abs(double(x))));
            }
        }
    }
    std::printf("parity,%s,%s,%d,%zu,%zu,%.9g,%.9g\n", ggml_type_name(type), shape.gu ? "gu" : "down",
                NT, size_t(kSeeds) * NT * shape.rows, mismatches, abs_error, rel_error);
    return mismatches == 0;
}

bool gpu_tools_running() {
#ifdef _WIN32
    FILE* tasks = _popen("tasklist /fo csv /nh", "r");
    if (!tasks) throw std::runtime_error("could not start tasklist");
    bool found = false;
    char line[2048];
    while (std::fgets(line, sizeof(line), tasks)) {
        char* end = std::strchr(line + 1, '"');
        if (line[0] != '"' || !end) continue;
        *end = '\0';
        for (const char* process : {"strata.exe", "ncu.exe", "nsys.exe", "nvcc.exe"})
            if (_stricmp(line + 1, process) == 0) found = true;
    }
    if (_pclose(tasks) != 0) throw std::runtime_error("tasklist failed");
    return found;
#else
    return false;
#endif
}

void verify_ac_power() {
#ifdef _WIN32
    const int rc = std::system(
        "powershell.exe -NoProfile -NonInteractive -Command \"try { "
        "$status = Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus -ErrorAction Stop; "
        "if ($status.PowerOnline -eq $true) { exit 0 } "
        "} catch { Write-Error $_ }; exit 1\"");
    if (rc != 0) throw std::runtime_error("BatteryStatus.PowerOnline could not be verified as True");
    std::puts("BatteryStatus.PowerOnline,True");
#endif
}

int wait_for_timing_host() {
    int waited = 0;
    while (gpu_tools_running()) {
        if (waited == 0) std::puts("waiting for strata.exe, ncu.exe, nsys.exe or nvcc.exe to exit");
        std::this_thread::sleep_for(std::chrono::seconds(2));
        waited += 2;
    }
#ifdef _WIN32
    SYSTEM_POWER_STATUS power{};
    if (!GetSystemPowerStatus(&power) || power.ACLineStatus != 1)
        throw std::runtime_error("AC power is required for timing");
#endif
    return waited;
}

template<class Run>
double time_experts(const Shape& shape, int threads, size_t jobs, Run run) {
    std::mutex mutex;
    std::condition_variable ready_cv, start_cv;
    int ready = 0;
    bool start = false;
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            Output out(shape.rows);
            const size_t first = jobs * t / threads, last = jobs * (t + 1) / threads;
            run(first, out.ptr);  // Warm each worker's activation and output buffers.
            {
                std::unique_lock<std::mutex> lock(mutex);
                ++ready;
                ready_cv.notify_one();
                start_cv.wait(lock, [&] { return start; });
            }
            for (size_t e = first; e < last; ++e) run(e, out.ptr);
            volatile float sink = out.data[0][0];
            (void)sink;
        });
    }
    std::unique_lock<std::mutex> lock(mutex);
    ready_cv.wait(lock, [&] { return ready == threads; });
    const auto begin = std::chrono::steady_clock::now();
    start = true;
    lock.unlock();
    start_cv.notify_all();
    for (auto& worker : workers) worker.join();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

template<class F, int NT>
void time_pair(ggml_type type, const Shape& shape, const Activations& act, const uint8_t* original,
               const typename F::Block* packed, int threads, size_t jobs, bool hot) {
    const size_t blocks = shape.expert_blocks(), original_bytes = blocks * sizeof(typename F::Source);
    const size_t lut_bytes = blocks * sizeof(typename F::Block);
    double times[2][kReps];
    int waited = 0;
    for (int rep = 0; rep < kReps; ++rep) {
        for (int order = 0; order < 2; ++order) {
            const int impl = (order + rep) % 2;  // Alternate which kernel runs first.
            waited += wait_for_timing_host();
            if (impl == 0) {
                times[impl][rep] = time_experts(shape, threads, jobs, [&](size_t e, float* const* out) {
                    current_rows(type, original + (hot ? 0 : e) * original_bytes,
                                 sizeof(typename F::Source), shape, act.ptr, NT, out);
                });
            } else {
                times[impl][rep] = time_experts(shape, threads, jobs, [&](size_t e, float* const* out) {
                    lut4_rows<F, NT>(packed + (hot ? 0 : e) * blocks, shape, act.ptr, out);
                });
            }
        }
    }
    for (int impl = 0; impl < 2; ++impl) {
        std::sort(times[impl], times[impl] + kReps);
        for (int stat : {0, kReps / 2}) {
            const double per_second = jobs / times[impl][stat];
            std::printf("timing,%s,%s,%s,%d,%d,%s,%s,%.5f,%.5f,%.5f,%.6f\n", ggml_type_name(type),
                        shape.gu ? "gu" : "down", hot ? "hot" : "dram", NT, threads,
                        impl == 0 ? "current" : "lut4", stat == 0 ? "best" : "median",
                        per_second * original_bytes / 1e9, per_second * lut_bytes / 1e9,
                        per_second * blocks * QK_K * NT / 1e9, 1e3 * threads / per_second);
        }
    }
    std::printf("wait_seconds,%s,%s,%s,%d,%d,%d\n", ggml_type_name(type), shape.gu ? "gu" : "down",
                hot ? "hot" : "dram", NT, threads, waited);
}

template<class F>
bool bench_part(ggml_type type, const Shape& shape, bool check_only) {
    const size_t blocks = shape.expert_blocks(), original_bytes = blocks * sizeof(typename F::Source);
    const size_t lut_bytes = blocks * sizeof(typename F::Block);
    const size_t experts = check_only ? kSeeds : (kDramBytes + original_bytes - 1) / original_bytes;
    std::unique_ptr<uint8_t[]> original(new uint8_t[experts * original_bytes]);
    std::unique_ptr<typename F::Block[]> packed(new typename F::Block[experts * blocks]);
    const Activations act(shape);
    make_seeds<F>(type, shape, original.get(), packed.get());
    const bool pass1 = compare<F, 1>(type, shape, act, original.get(), packed.get());
    const bool pass2 = compare<F, 2>(type, shape, act, original.get(), packed.get());
    if (check_only) return pass1 && pass2;

    // Independent memory for every streamed expert, as in kq_cpu_bench. Repeat the quantized seeds.
    for (size_t e = kSeeds; e < experts; ++e) {
        std::memcpy(original.get() + e * original_bytes, original.get() + (e % kSeeds) * original_bytes, original_bytes);
        std::memcpy(packed.get() + e * blocks, packed.get() + (e % kSeeds) * blocks, lut_bytes);
    }
    std::printf("corpus,%s,%s,%zu,%zu,%zu\n", ggml_type_name(type), shape.gu ? "gu" : "down",
                experts, experts * original_bytes, experts * lut_bytes);
    for (bool hot : {false, true}) {
        for (int threads : {1, 8}) {
            const size_t jobs = hot ? 128 * threads : experts;
            time_pair<F, 1>(type, shape, act, original.get(), packed.get(), threads, jobs, hot);
            time_pair<F, 2>(type, shape, act, original.get(), packed.get(), threads, jobs, hot);
        }
    }
    return pass1 && pass2;
}

template<class F>
bool bench_format(ggml_type type, int h, int ff, bool gu_only, bool check_only) {
    ggml_quantize_init(type);
    std::printf("storage,%s,%zu,%zu,%.6f\n", ggml_type_name(type), sizeof(typename F::Source),
                sizeof(typename F::Block), double(sizeof(typename F::Block)) / sizeof(typename F::Source));
    const bool gu = bench_part<F>(type, {h, ff, true}, check_only);
    const bool down = gu_only || bench_part<F>(type, {ff, h, false}, check_only);
    return gu && down;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int h = 2048, ff = 512;
    bool check_only = false, gu_only = false;
    std::string format;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--check-only") check_only = true;
        else if (option == "--gu-only") gu_only = true;
        else if (option == "--format" && i + 1 < argc) format = argv[++i];
        else if (option == "--h" && i + 1 < argc) h = std::atoi(argv[++i]);
        else if (option == "--ff" && i + 1 < argc) ff = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: iq_lut4_bench [--check-only] [--format iq3_s|iq3_xxs|iq2_s|iq2_xs|iq2_xxs]"
                                 " [--h 2048 --ff 512] [--gu-only]\n");
            return 2;
        }
    }
    if (h <= 0 || ff <= 0 || h % QK_K || (!gu_only && ff % QK_K)) {
        std::fprintf(stderr, "Each quantized row width must be a positive multiple of %d.\n", QK_K);
        return 2;
    }
    if (!cpu::cpu_avx2_ok() || cpu::iq256_variant() != 0) {
        std::fprintf(stderr, "This benchmark requires the plain AVX2 i-quant variant (no gathers or AVX-VNNI).\n");
        return 2;
    }
    ggml_cpu_init();
    std::printf("host,%s,%d,%d,%d,variant=%d\n", cpu::cpu_name().c_str(), h, ff, kReps, cpu::iq256_variant());
    std::puts("timing_columns,format,part,cache,nt,threads,implementation,stat,original_GB/s,LUT4_GB/s,Gweights/s,ms/expert/thread");
    bool pass = true, known = false;
    auto run = [&](auto tag, ggml_type type) {
        if (format.empty() || format == ggml_type_name(type)) {
            known = true;
            pass = bench_format<decltype(tag)>(type, h, ff, gu_only, check_only) && pass;
        }
    };
    try {
        if (!check_only) verify_ac_power();
        run(Iq3s{}, GGML_TYPE_IQ3_S);
        run(Iq3xxs{}, GGML_TYPE_IQ3_XXS);
        run(Iq2s{}, GGML_TYPE_IQ2_S);
        run(Iq2xs{}, GGML_TYPE_IQ2_XS);
        run(Iq2xxs{}, GGML_TYPE_IQ2_XXS);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
    if (!known) std::fprintf(stderr, "Unknown format: %s\n", format.c_str());
    return known ? (pass ? 0 : 1) : 2;
}
