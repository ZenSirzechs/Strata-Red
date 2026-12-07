#include "iq_lut4.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <unordered_map>

namespace strata::kernels::cpu {
namespace {

constexpr size_t kMiB = 1024 * 1024;

size_t budget() {
    static const size_t bytes = []() -> size_t {
        const char* enable = std::getenv("STRATA_CPU_LUT4");
        if (enable == nullptr || std::strcmp(enable, "1") != 0) return 0;

        constexpr size_t max_mib = std::numeric_limits<size_t>::max() / kMiB;
        size_t mib = max_mib < 8192 ? max_mib : 8192;
        const char* value = std::getenv("STRATA_CPU_LUT4_MIB");
        if (value != nullptr && *value >= '0' && *value <= '9') {
            char* end;
            errno = 0;
            const auto parsed = std::strtoull(value, &end, 10);
            if (errno == 0 && *end == '\0' && parsed <= max_mib) mib = size_t(parsed);
        }
        const bool avx2 = cpu_avx2_ok() && std::getenv("STRATA_NO_IQ256") == nullptr;
        const bool active = avx2 && mib != 0;
        std::fprintf(stderr, "strata cpu LUT4: %s, IQ3_S/IQ3_XXS, budget %zu MiB\n",
                     active ? "on" : "off", mib);
        return active ? mib * kMiB : 0;
    }();
    return bytes;
}

struct KeyHash {
    size_t operator()(const IqLut4Key& k) const noexcept {
        return size_t(k.source * 0x9e3779b97f4a7c15ULL ^ uint64_t(k.layer) * 0xc2b2ae3d27d4eb4fULL ^ uint64_t(k.expert));
    }
};

struct KeyEqual {
    bool operator()(const IqLut4Key& a, const IqLut4Key& b) const noexcept {
        return a.source == b.source && a.layer == b.layer && a.expert == b.expert;
    }
};

using Shadow = std::shared_ptr<IqLut4Block[]>;

struct Entry {
    IqLut4Key key;
    size_t bytes;
    Shadow shadow;
};

uint64_t gu_blocks(const NativeFmt& f) {
    return uint64_t(f.n_embd / 256) * uint64_t(f.n_ff);
}

size_t shadow_bytes(const NativeFmt& f) {
    if (f.n_embd <= 0 || f.n_ff <= 0 || f.n_embd > std::numeric_limits<int>::max() ||
        f.n_ff > std::numeric_limits<int>::max()) return 0;
    const uint64_t count = (iq_lut4_supported(f.gu_type) ? 2 * gu_blocks(f) : 0) +
        (iq_lut4_supported(f.d_type) ? uint64_t(f.n_ff / 256) * uint64_t(f.n_embd) : 0);
    return count <= budget() / sizeof(IqLut4Block) ? size_t(count) * sizeof(IqLut4Block) : 0;
}

struct Source {
    int64_t n_expert;
    std::vector<NativeFmt> formats;
    std::vector<size_t> bytes;
    IqLut4Reader read;
    std::vector<uint8_t> pending;
    std::vector<IqLut4Key> warm;
    size_t warm_next = 0;
    bool closing = false;

    uint8_t& queued(const IqLut4Key& key) { return pending[size_t(key.layer) * size_t(n_expert) + size_t(key.expert)]; }
};

class Cache {
public:
    ~Cache();
    void start_source(uint64_t id, Source source);
    void stop_source(uint64_t id);
    Shadow get(const IqLut4Key& key);
    void wait_idle();

    IqLut4CacheStats stats() {
        std::lock_guard<std::mutex> lock(mutex_);
        auto result = stats_;
        result.contended = contended_.load(std::memory_order_relaxed);
        result.misses += result.contended;
        return result;
    }

private:
    void work();
    bool warm_pending() const;
    bool make_room(std::unique_lock<std::mutex>& lock, size_t bytes, bool prewarm);
    void publish(const IqLut4Key& key, size_t bytes, const Shadow& shadow);

    std::mutex mutex_;
    std::condition_variable ready_, idle_;
    std::thread worker_;
    bool stopping_ = false;
    uint64_t active_ = 0;
    std::unordered_map<uint64_t, Source> sources_;
    std::array<IqLut4Key, 128> demand_;
    size_t demand_head_ = 0, demand_count_ = 0;
    std::list<Entry> lru_;
    std::unordered_map<IqLut4Key, std::list<Entry>::iterator, KeyHash, KeyEqual> entries_;
    IqLut4CacheStats stats_{};
    std::atomic<size_t> contended_{0};
};

Cache::~Cache() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    ready_.notify_one();
    if (worker_.joinable()) worker_.join();
    if (budget() != 0) {
        const auto s = stats();
        std::fprintf(stderr, "strata cpu LUT4 stats: hits=%zu misses=%zu transcodes=%zu transcode_ms=%.3f bytes_held=%zu evictions=%zu"
                     " contended=%zu queued=%zu pending=%zu full=%zu unavailable=%zu\n",
                     s.hits, s.misses, s.transcodes, s.transcode_ms, s.bytes, s.evictions,
                     s.contended, s.queued, s.pending, s.full, s.unavailable);
    }
}

void Cache::start_source(uint64_t id, Source source) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!worker_.joinable()) worker_ = std::thread([this] { work(); });
        sources_.emplace(id, std::move(source));
    }
    ready_.notify_one();
}

void Cache::stop_source(uint64_t id) {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto source = sources_.find(id);
    if (source == sources_.end()) return;
    source->second.closing = true;
    idle_.wait(lock, [&] { return active_ != id; });
    sources_.erase(id); // Completed shadows own their bytes and can age out normally.
}

Shadow Cache::get(const IqLut4Key& key) {
    // Decode never waits for cache management. The fixed demand queue holds identities, so
    // admission neither allocates nor copies expert bytes here.
    std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        contended_.fetch_add(1, std::memory_order_relaxed);
        return {};
    }
    const auto hit = entries_.find(key);
    if (hit != entries_.end()) {
        lru_.splice(lru_.begin(), lru_, hit->second);
        ++stats_.hits;
        return hit->second->shadow;
    }
    ++stats_.misses;
    const auto found = sources_.find(key.source);
    if (found == sources_.end() || found->second.closing) {
        ++stats_.unavailable;
        return {};
    }
    auto& source = found->second;
    if (key.layer < 0 || size_t(key.layer) >= source.bytes.size() || key.expert < 0 || key.expert >= source.n_expert ||
        source.bytes[size_t(key.layer)] == 0) {
        ++stats_.unavailable;
        return {};
    }
    if (source.queued(key)) {
        ++stats_.pending;
        return {};
    }
    if (demand_count_ == demand_.size()) {
        ++stats_.full;
        return {};
    }
    source.queued(key) = 1;
    demand_[(demand_head_ + demand_count_) % demand_.size()] = key;
    ++demand_count_;
    ++stats_.queued;
    lock.unlock();
    ready_.notify_one();
    return {};
}

bool Cache::warm_pending() const {
    for (const auto& item : sources_)
        if (!item.second.closing && item.second.warm_next < item.second.warm.size()) return true;
    return false;
}

void Cache::wait_idle() {
    std::unique_lock<std::mutex> lock(mutex_);
    idle_.wait(lock, [&] { return active_ == 0 && demand_count_ == 0 && !warm_pending(); });
}

bool Cache::make_room(std::unique_lock<std::mutex>& lock, size_t bytes, bool prewarm) {
    const size_t limit = budget();
    while (stats_.bytes > limit - bytes) {
        if (prewarm) return false;
        auto candidate = lru_.rbegin();
        while (candidate != lru_.rend() && candidate->shadow.use_count() != 1) ++candidate;
        if (candidate == lru_.rend()) return false;
        Shadow retired = std::move(candidate->shadow);
        stats_.bytes -= candidate->bytes;
        entries_.erase(candidate->key);
        lru_.erase(std::prev(candidate.base()));
        ++stats_.evictions;
        lock.unlock();
        retired.reset();
        lock.lock();
    }
    return true;
}

void Cache::publish(const IqLut4Key& key, size_t bytes, const Shadow& shadow) {
    lru_.push_front({key, bytes, shadow});
    try {
        entries_.emplace(key, lru_.begin());
    } catch (const std::bad_alloc&) {
        lru_.pop_front();
        throw;
    }
    stats_.bytes += bytes;
}

Shadow transcode(const NativeFmt& f, const uint8_t* blob, size_t bytes, double& elapsed) {
    if (blob == nullptr) return {};
    Shadow shadow(new IqLut4Block[bytes / sizeof(IqLut4Block)]);
    const auto begin = std::chrono::steady_clock::now();
    const bool gu = iq_lut4_supported(f.gu_type);
    const auto up = gu ? gu_blocks(f) : 0;
    if (gu) {
        iq_lut4_transcode(f.gu_type, blob, f.gu_row, int(f.n_embd / 256), int(f.n_ff), shadow.get());
        iq_lut4_transcode(f.gu_type, blob + f.up_off, f.gu_row, int(f.n_embd / 256), int(f.n_ff), shadow.get() + up);
    }
    if (iq_lut4_supported(f.d_type)) {
        iq_lut4_transcode(f.d_type, blob + f.down_off, f.d_row, int(f.n_ff / 256), int(f.n_embd), shadow.get() + 2 * up);
    }
    elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return shadow;
}

void Cache::work() {
#if defined(_WIN32)
    if (!SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN))
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#elif defined(__linux__)
    (void) setpriority(PRIO_PROCESS, 0, 19);
#endif
    std::vector<uint8_t> scratch;
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        idle_.notify_all();
        ready_.wait(lock, [&] { return stopping_ || demand_count_ != 0 || warm_pending(); });
        if (stopping_) return;

        IqLut4Key key;
        const bool prewarm = demand_count_ == 0;
        if (prewarm) {
            for (auto& item : sources_) {
                auto& source = item.second;
                if (source.closing || source.warm_next == source.warm.size()) continue;
                key = source.warm[source.warm_next++];
                break;
            }
        } else {
            key = demand_[demand_head_];
            demand_head_ = (demand_head_ + 1) % demand_.size();
            --demand_count_;
        }
        const auto found = sources_.find(key.source);
        if (found == sources_.end() || found->second.closing) continue;
        auto& source = found->second;
        if (entries_.find(key) != entries_.end()) {
            source.queued(key) = 0;
            continue;
        }
        source.queued(key) = 1;
        active_ = key.source;
        const auto bytes = source.bytes[size_t(key.layer)];
        Shadow shadow;
        double elapsed = 0;
        if (make_room(lock, bytes, prewarm) && !source.closing && !stopping_) {
            lock.unlock();
            try {
                const uint8_t* blob = source.read(key.layer, key.expert, scratch);
                shadow = transcode(source.formats[size_t(key.layer)], blob, bytes, elapsed);
            } catch (const std::bad_alloc&) {
                // The next decode call may request it again.
            }
            lock.lock();
        }
        if (shadow) {
            ++stats_.transcodes;
            stats_.transcode_ms += elapsed;
            if (!source.closing && !stopping_) {
                try {
                    publish(key, bytes, shadow);
                } catch (const std::bad_alloc&) {
                    // Keep using the original rows when a shadow cannot be cached.
                }
            }
        }
        source.queued(key) = 0;
        active_ = 0;
        lock.unlock();
        shadow.reset();
        lock.lock();
    }
}

Cache& cache() {
    static Cache c;
    return c;
}

} // namespace

bool iq_lut4_enabled() { return budget() != 0; }

uint64_t iq_lut4_new_source() {
    static std::atomic<uint64_t> next{1};
    if (!iq_lut4_enabled()) return 0;
    (void) cache();
    return next.fetch_add(1, std::memory_order_relaxed);
}

void iq_lut4_start_source(uint64_t id, int64_t n_expert, const std::vector<NativeFmt>& formats,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked_cpu, IqLut4Reader reader) {
    if (id == 0 || !iq_lut4_enabled() || n_expert <= 0 ||
        uint64_t(n_expert) > std::numeric_limits<size_t>::max() / (formats.empty() ? 1 : formats.size())) return;
    try {
        Source source{};
        source.n_expert = n_expert;
        source.formats = formats;
        source.read = std::move(reader);
        for (const auto& f : formats) source.bytes.push_back(shadow_bytes(f));
        source.pending.resize(formats.size() * size_t(n_expert));
        size_t remaining = budget();
        for (const auto& pair : ranked_cpu) {
            const auto [layer, expert] = pair;
            if (layer < 0 || size_t(layer) >= formats.size() || expert < 0 || expert >= n_expert) continue;
            const size_t bytes = source.bytes[size_t(layer)];
            if (bytes == 0 || bytes > remaining) continue;
            source.warm.push_back({id, layer, expert});
            remaining -= bytes;
        }
        cache().start_source(id, std::move(source));
    } catch (const std::bad_alloc&) {
        // LUT4 is optional even under memory pressure.
    } catch (const std::system_error&) {
        // A worker that cannot start leaves the original kernel available.
    }
}

void iq_lut4_stop_source(uint64_t id) {
    if (id != 0 && iq_lut4_enabled()) cache().stop_source(id);
}

IqLut4Shadow iq_lut4_hold(const NativeFmt& f) {
    if (f.lut4.source == 0 || !iq_lut4_enabled()) return {};
    return cache().get(f.lut4);
}

bool iq_lut4_gu(const NativeFmt& f, const void* const* act, int nt,
                float* const* out, int r0, int r1, Lut4Arithmetic arithmetic) {
    if (f.lut4.source == 0 || !iq_lut4_supported(f.gu_type) || !iq_lut4_enabled()) return false;
    const auto shadow = f.lut4_shadow ? IqLut4Shadow{} : iq_lut4_hold(f);
    const auto* rows = f.lut4_shadow ? f.lut4_shadow : shadow.get();
    if (!rows) return false;
    iq_lut4_rows(f.gu_type, rows, rows + gu_blocks(f), int(f.n_embd / 256),
                 act, nt, out, r0, r1, arithmetic);
    return true;
}

bool iq_lut4_down(const NativeFmt& f, const void* const* act, int nt,
                  float* const* out, int r0, int r1, Lut4Arithmetic arithmetic) {
    if (f.lut4.source == 0 || !iq_lut4_supported(f.d_type) || !iq_lut4_enabled()) return false;
    const auto shadow = f.lut4_shadow ? IqLut4Shadow{} : iq_lut4_hold(f);
    const auto* rows = f.lut4_shadow ? f.lut4_shadow : shadow.get();
    if (!rows) return false;
    const size_t offset = iq_lut4_supported(f.gu_type) ? size_t(2 * gu_blocks(f)) : 0;
    iq_lut4_rows(f.d_type, rows + offset, nullptr, int(f.n_ff / 256), act, nt, out, r0, r1, arithmetic);
    return true;
}

IqLut4CacheStats iq_lut4_cache_stats() { return cache().stats(); }
void iq_lut4_wait_idle() { cache().wait_idle(); }

} // namespace strata::kernels::cpu
