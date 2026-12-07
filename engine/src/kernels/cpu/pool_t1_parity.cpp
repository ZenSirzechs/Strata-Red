#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {
constexpr int kRows = 512;
constexpr int kExperts = 4;

void set_split(bool on) {
#ifdef _WIN32
    _putenv_s("STRATA_CPU_T1_SPLIT", on ? "1" : "0");
#else
    setenv("STRATA_CPU_T1_SPLIT", on ? "1" : "0", 1);
#endif
}

void make_weights(uint8_t* blob, const cpu::NativeFmt& f, std::mt19937& rng) {
    for (size_t i = 0; i < f.bytes; ++i) blob[i] = uint8_t(rng());
    auto scales = [&](size_t start, size_t end, int type) {
        const auto block = cpu::pq::type_size_of(type);
        for (size_t at = start; at < end; at += block) {
            const uint16_t d = uint16_t(0x1c00 + rng() % 0xe00);
            if (type == 29) { // IQ1_M stores the scale in the high nibbles of four words.
                for (int w = 0; w < 4; ++w)
                    blob[at + 49 + 2 * w] = uint8_t((blob[at + 49 + 2 * w] & 15) | (((d >> (w * 4)) & 15) << 4));
            } else {
                std::memcpy(blob + at, &d, sizeof(d));
            }
        }
    };
    scales(0, f.down_off, f.gu_type);
    scales(f.down_off, f.bytes, f.d_type);
}
} // namespace

int main() {
    std::mt19937 rng(4583);
    constexpr int types[][2] = {{16, 21}, {29, 16}, {16, 17}, {22, 22}, {17, 21}, {21, 21}, {22, 18}, {18, 18}};
    int comparisons = 0;
    for (const auto& [gu, down] : types) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(gu, down, kRows, kRows, f, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        std::vector<uint8_t> blobs(kExperts * f.bytes);
        std::array<uint8_t, cpu::kNativeActBytes> xq{};
        std::array<float, kRows> x;
        for (float& v : x) v = float(int(rng() % 4097) - 2048) / 2048.f;
        cpu::native_quant_act(f, x.data(), xq.data());
        std::array<cpu::ExpertJobMulti, kExperts> jobs;
        std::array<float, kExperts * kRows> expected, actual;
        for (int e = 0; e < kExperts; ++e) {
            make_weights(blobs.data() + e * f.bytes, f, rng);
            jobs[e].blob = blobs.data() + e * f.bytes;
            jobs[e].nt = 1;
            jobs[e].nact[0] = xq.data();
        }
        for (int workers : {2, 7}) for (bool host : {false, true}) {
            set_split(false);
            cpu::ExpertPool before(workers, false, host);
            set_split(true);
            cpu::ExpertPool after(workers, false, host);
            for (auto mode : {cpu::NativeArithmetic::Default, cpu::NativeArithmetic::WindowInvariant}) {
                for (int jobs_count = 1; jobs_count <= kExperts; ++jobs_count) {
                    for (int e = 0; e < jobs_count; ++e) jobs[e].out[0] = expected.data() + e * kRows;
                    before.run_split_multi_native(f, jobs.data(), jobs_count, mode);
                    for (int e = 0; e < jobs_count; ++e) jobs[e].out[0] = actual.data() + e * kRows;
                    for (int rep = 0; rep < 3; ++rep) {
                        actual.fill(-123.f);
                        after.run_split_multi_native(f, jobs.data(), jobs_count, mode);
                        if (std::memcmp(expected.data(), actual.data(), size_t(jobs_count) * kRows * sizeof(float)) != 0) {
                            std::fprintf(stderr, "pool T=1 parity failed for types %d/%d, %d experts, %d workers, host=%d\n",
                                         gu, down, jobs_count, workers, host);
                            return 1;
                        }
                        ++comparisons;
                    }
                }
            }
        }
    }
    std::printf("pool T=1 split parity: %d bitwise comparisons passed\n", comparisons);
}
