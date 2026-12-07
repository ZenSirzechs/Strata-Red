#include "iq_lut4.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kTokens = 4;
constexpr size_t kBudget = 1024 * 1024;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

cpu::NativeFmt format(int gu, int down, int h = 512, int ff = 512) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, down, h, ff, f, err)) throw std::runtime_error(err);
    return f;
}

struct Case {
    cpu::NativeFmt fmt;
    std::vector<uint8_t> blob;
    std::array<std::vector<uint8_t>, kTokens> xq, hq;
    const void* act[kTokens];
    const void* hidden[kTokens];

    Case(const cpu::NativeFmt& f, unsigned seed) : fmt(f), blob(f.bytes) {
        std::mt19937 rng(seed);
        for (auto& b : blob) b = uint8_t(rng());
        auto set_scales = [&](size_t begin, size_t end, int type) {
            const size_t block = cpu::pq::type_size_of(type);
            for (size_t at = begin; at < end; at += block) {
                const uint16_t d = uint16_t(0x1800 + rng() % 0x1200);
                std::memcpy(blob.data() + at, &d, sizeof(d));
            }
        };
        set_scales(0, f.down_off, f.gu_type);
        set_scales(f.down_off, f.bytes, f.d_type);
        auto fill = [&](std::vector<float>& v) {
            for (float& x : v) x = float(int(rng() % 2049) - 1024) / 1024.f;
        };
        std::vector<float> x(size_t(f.n_embd)), h(size_t(f.n_ff));
        for (int t = 0; t < kTokens; ++t) {
            fill(x);
            fill(h);
            xq[t].resize(f.act_bytes);
            hq[t].resize(f.h_bytes);
            cpu::native_quant_act(f, x.data(), xq[t].data());
            cpu::native_quant_h(f, h.data(), hq[t].data());
            act[t] = xq[t].data();
            hidden[t] = hq[t].data();
        }
    }
};

class BackgroundSource {
public:
    BackgroundSource(uint64_t id, int64_t experts, const std::vector<cpu::NativeFmt>& formats,
                     const std::vector<std::pair<int32_t, int32_t>>& warm, std::vector<const Case*> blobs,
                     bool blocked = false)
        : id_(id), blocked_(blocked), blobs_(std::move(blobs)) {
        cpu::iq_lut4_start_source(id, experts, formats, warm,
            [this, experts](int64_t layer, int64_t expert, std::vector<uint8_t>&) -> const uint8_t* {
                std::unique_lock<std::mutex> lock(mutex_);
                if (std::this_thread::get_id() == caller_) return nullptr;
                ready_.wait(lock, [&] { return !blocked_; });
                reads.emplace_back(layer, expert);
                return blobs_[size_t(layer * experts + expert)]->blob.data();
            });
    }

    ~BackgroundSource() {
        block(false);
        cpu::iq_lut4_stop_source(id_);
    }

    void block(bool blocked) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            blocked_ = blocked;
        }
        ready_.notify_one();
    }

    std::vector<std::pair<int64_t, int64_t>> reads; // inspected only after the cache becomes idle

private:
    uint64_t id_;
    bool blocked_;
    std::vector<const Case*> blobs_;
    const std::thread::id caller_ = std::this_thread::get_id();
    std::mutex mutex_;
    std::condition_variable ready_;
};

struct Output {
    std::vector<float> values;
    float* ptr[kTokens];
    explicit Output(int rows) : values(size_t(rows) * kTokens, -123.f) {
        for (int t = 0; t < kTokens; ++t) ptr[t] = values.data() + size_t(t) * rows;
    }
    bool same(const Output& other) const {
        return std::memcmp(values.data(), other.values.data(), values.size() * sizeof(float)) == 0;
    }
};

void compare_rows(const Case& c, cpu::IqLut4Key key, uint8_t* staging, bool split_storage = false) {
    auto keyed = c.fmt;
    keyed.lut4 = key;
    std::memcpy(staging, c.blob.data(), c.blob.size());
    std::vector<uint8_t> separate;
    if (split_storage) {
        // Put gate last to exercise a wrapping address difference for up and down.
        separate.insert(separate.end(), c.blob.begin() + c.fmt.up_off, c.blob.end());
        separate.insert(separate.end(), c.blob.begin(), c.blob.begin() + c.fmt.up_off);
        staging = separate.data() + (c.fmt.bytes - c.fmt.up_off);
        keyed.up_off = uintptr_t(separate.data()) - uintptr_t(staging);
        keyed.down_off = keyed.up_off + c.fmt.down_off - c.fmt.up_off;
    }
    const int ff = int(c.fmt.n_ff), h = int(c.fmt.n_embd);
    for (bool invariant : {false, true}) {
        const auto gu = invariant ? cpu::native_gu_rows_invariant : cpu::native_gu_rows;
        const auto down = invariant ? cpu::native_down_rows_invariant : cpu::native_down_rows;
        for (int nt = 1; nt <= kTokens; ++nt) {
            Output expected_gu(ff), actual_gu(ff), expected_down(h), actual_down(h);
            gu(c.fmt, c.blob.data(), c.act, nt, expected_gu.ptr, 0, ff);
            down(c.fmt, c.blob.data(), c.hidden, nt, expected_down.ptr, 0, h);
            gu(keyed, staging, c.act, nt, actual_gu.ptr, 0, 19);
            gu(keyed, staging, c.act, nt, actual_gu.ptr, 19, ff);
            down(keyed, staging, c.hidden, nt, actual_down.ptr, 0, 13);
            down(keyed, staging, c.hidden, nt, actual_down.ptr, 13, h);
            if (!expected_gu.same(actual_gu) || !expected_down.same(actual_down)) {
                std::fprintf(stderr, "types %d/%d nt=%d invariant=%d GU=%d down=%d\n",
                             c.fmt.gu_type, c.fmt.d_type, nt, invariant, expected_gu.same(actual_gu), expected_down.same(actual_down));
                throw std::runtime_error("row outputs differ");
            }
        }
    }
    if (!split_storage)
        require(std::memcmp(staging, c.blob.data(), c.blob.size()) == 0, "original blob was modified");
}

void compare_pool(const Case& a, const Case& b, bool enabled) {
    const std::array<const Case*, 2> cases{&a, &b};
    auto formats = std::array<cpu::NativeFmt, 2>{a.fmt, b.fmt};
    cpu::ExpertJobMulti jobs[2];
    Output expected[2]{Output(512), Output(512)}, actual[2]{Output(512), Output(512)};
    BackgroundSource source(2, 2, {a.fmt}, {}, {&a, &b});
    cpu::ExpertPool pool(4, false, true, cpu::PoolAffinity::All, 8);
    for (int e = 0; e < 2; ++e) {
        jobs[e].blob = cases[e]->blob.data();
        jobs[e].nt = e == 0 ? 1 : 4;
        for (int t = 0; t < jobs[e].nt; ++t) {
            jobs[e].nact[t] = cases[e]->act[t];
            jobs[e].out[t] = expected[e].ptr[t];
        }
    }
    pool.run_split_multi_native(a.fmt, jobs, 2);
    for (int e = 0; e < 2; ++e) {
        formats[e].lut4 = {2, 0, e};
        jobs[e].fmt = &formats[e];
        for (int t = 0; t < jobs[e].nt; ++t) jobs[e].out[t] = actual[e].ptr[t];
    }
    const auto before = cpu::iq_lut4_cache_stats();
    for (int repeat = 0; repeat < 3; ++repeat) {
        pool.run_split_multi_native(a.fmt, jobs, 2);
        require(expected[0].same(actual[0]) && expected[1].same(actual[1]), "pool outputs differ");
        cpu::iq_lut4_wait_idle();
    }
    const auto after = cpu::iq_lut4_cache_stats();
    require(after.transcodes - before.transcodes == (enabled ? 2 : 0), "pool did not publish one shadow per expert");
    if (enabled) require(after.hits > before.hits, "pool did not reuse a shadow");
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const bool enabled = std::strcmp(argv[1], "on") == 0;
    if (!cpu::cpu_avx2_ok()) return 77;
    require(cpu::iq_lut4_enabled() == enabled, "unexpected LUT4 configuration");

    const auto f = format(21, 18);
    const Case cases[] = {{f, 19}, {f, 27}, {f, 53}};
    std::vector<uint8_t> staging(f.bytes);
    BackgroundSource source(1, 3, {f}, {{0, 1}, {0, 0}, {0, 2}}, {&cases[0], &cases[1], &cases[2]});
    cpu::iq_lut4_wait_idle();
    if (enabled) {
        require(source.reads == std::vector<std::pair<int64_t, int64_t>>{{0, 1}, {0, 0}},
                "warmup did not use profile order and budget");
    }
    const int order[] = {0, 2, 0, 1};
    const bool miss[] = {false, true, false, true};
    constexpr size_t shadow_bytes = 3 * 512 * 2 * sizeof(cpu::IqLut4Block);
    for (int i = 0; i < 4; ++i) {
        const int e = order[i];
        const auto before = cpu::iq_lut4_cache_stats();
        if (miss[i]) source.block(true);
        compare_rows(cases[e], {1, 0, e}, staging.data());
        if (enabled && miss[i]) {
            const auto cold = cpu::iq_lut4_cache_stats();
            require(cold.hits == before.hits && cold.misses > before.misses && cold.transcodes == before.transcodes,
                    "a cold row used a shadow while the background reader was blocked");
        }
        std::memset(staging.data(), 0, staging.size()); // a queued identity must never retain this reused address
        source.block(false);
        cpu::iq_lut4_wait_idle();
        const auto after = cpu::iq_lut4_cache_stats();
        require(after.transcodes - before.transcodes == (enabled && miss[i] ? 1 : 0), "unexpected hit or re-transcode");
        require(after.evictions - before.evictions == (enabled && miss[i] ? 1 : 0), "unexpected LRU eviction");
        require(after.bytes == (enabled ? shadow_bytes * 2 : 0), "incorrect cache byte accounting");
        compare_rows(cases[e], {1, 0, e}, staging.data());
        if (enabled) require(cpu::iq_lut4_cache_stats().hits > after.hits, "warm rows did not use a shadow");
    }
    compare_pool(cases[0], cases[1], enabled);

    const auto reversed = format(18, 21, 768, 256);
    const Case odd_blocks(reversed, 57);
    const auto gu_only = format(21, 8, 256, 640);
    const Case mixed(gu_only, 61);
    const auto down_only = format(8, 18, 320, 256);
    const Case mixed_down(down_only, 67);
    const auto large = format(21, 18, 2048, 512);
    const Case oversize(large, 73);
    BackgroundSource extra(3, 1, {reversed, gu_only, down_only, large}, {}, {&odd_blocks, &mixed, &mixed_down, &oversize});
    const Case* extra_cases[] = {&odd_blocks, &mixed, &mixed_down};
    for (int l = 0; l < 3; ++l) {
        const Case& c = *extra_cases[l];
        staging.resize(c.blob.size());
        compare_rows(c, {3, l, 0}, staging.data(), l == 0);
        cpu::iq_lut4_wait_idle();
        const auto before = cpu::iq_lut4_cache_stats();
        compare_rows(c, {3, l, 0}, staging.data(), l == 0);
        if (enabled) require(cpu::iq_lut4_cache_stats().hits > before.hits, "mixed rows did not use a shadow");
    }
    staging.resize(large.bytes);
    const auto before = cpu::iq_lut4_cache_stats();
    compare_rows(oversize, {3, 3, 0}, staging.data());
    cpu::iq_lut4_wait_idle();
    const auto after = cpu::iq_lut4_cache_stats();
    require(after.bytes <= kBudget && before.bytes == after.bytes && before.transcodes == after.transcodes,
            "an oversized shadow was admitted");

    std::printf("IQ3_S/IQ3_XXS pool and native rows are bitwise equal, nt=1..4 (LUT4 %s)\n", enabled ? "on" : "off");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "iq_lut4_pool_parity: %s\n", e.what());
    return 1;
}
