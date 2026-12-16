#pragma once

#include "dataloader_c_api.h"
#include "lib/feature_extractor.h"
#include "lib/uttt_position.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nn3u::dl {

inline constexpr size_t CACHE_LINE_SIZE = 64;

static_assert(std::is_standard_layout_v<NN3ULoaderConfig>,
              "NN3ULoaderConfig must be standard-layout for C/ctypes ABI");
static_assert(std::is_standard_layout_v<NN3UBatch>,
              "NN3UBatch must be standard-layout for C/ctypes ABI");
static_assert(sizeof(QoxdGameHeader) == 20,
              "QoxdGameHeader packed wire size must be 20 bytes");
static_assert(sizeof(QoxdPlyPrefix) == 18,
              "QoxdPlyPrefix packed wire size must be 18 bytes");

#if defined(__GNUC__) || defined(__clang__)
#define NN3U_ALWAYS_INLINE __attribute__((always_inline)) inline
#define NN3U_LIKELY(x) __builtin_expect(!!(x), 1)
#define NN3U_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define NN3U_PREFETCH_R(ptr) __builtin_prefetch((ptr), 0, 1)
#define NN3U_PREFETCH_W(ptr) __builtin_prefetch((ptr), 1, 1)
#elif defined(_MSC_VER)
#define NN3U_ALWAYS_INLINE __forceinline
#define NN3U_LIKELY(x) (x)
#define NN3U_UNLIKELY(x) (x)
#define NN3U_PREFETCH_R(ptr) ((void)(ptr))
#define NN3U_PREFETCH_W(ptr) ((void)(ptr))
#else
#define NN3U_ALWAYS_INLINE inline
#define NN3U_LIKELY(x) (x)
#define NN3U_UNLIKELY(x) (x)
#define NN3U_PREFETCH_R(ptr) ((void)(ptr))
#define NN3U_PREFETCH_W(ptr) ((void)(ptr))
#endif

template <typename T>
NN3U_ALWAYS_INLINE void do_not_optimize(T const& value) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r,m"(value) : "memory");
#else
    volatile auto sink = &value;
    (void)sink;
#endif
}

template <typename T, size_t Alignment = CACHE_LINE_SIZE>
class AlignedBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "AlignedBuffer requires trivially copyable T");
    static_assert((Alignment & (Alignment - 1)) == 0 && Alignment >= alignof(T),
                  "Alignment must be a power of two >= alignof(T)");

public:
    AlignedBuffer() noexcept = default;

    explicit AlignedBuffer(size_t initial_cap) {
        reserve(initial_cap);
    }

    ~AlignedBuffer() {
        release();
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), cap_(other.cap_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            cap_ = other.cap_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    void reserve(size_t new_cap) {
        if (new_cap <= cap_) return;
        size_t alloc_cap = std::max(new_cap, cap_ ? cap_ * 2 : size_t{64});
        T* next = static_cast<T*>(::operator new(alloc_cap * sizeof(T), std::align_val_t{Alignment}));
        if (size_ > 0 && ptr_) {
            std::memcpy(next, ptr_, size_ * sizeof(T));
        }
        release();
        ptr_ = next;
        cap_ = alloc_cap;
    }

    NN3U_ALWAYS_INLINE void clear() noexcept { size_ = 0; }

    NN3U_ALWAYS_INLINE void resize_uninitialized(size_t n) {
        if (NN3U_UNLIKELY(n > cap_)) reserve(n);
        size_ = n;
    }

    NN3U_ALWAYS_INLINE void push_back(T v) {
        if (NN3U_UNLIKELY(size_ == cap_)) reserve(cap_ ? cap_ * 2 : 64);
        ptr_[size_++] = v;
    }

    NN3U_ALWAYS_INLINE void push_back_unchecked(T v) noexcept {
        ptr_[size_++] = v;
    }

    NN3U_ALWAYS_INLINE T* data() noexcept { return ptr_; }
    NN3U_ALWAYS_INLINE const T* data() const noexcept { return ptr_; }
    NN3U_ALWAYS_INLINE size_t size() const noexcept { return size_; }
    NN3U_ALWAYS_INLINE size_t capacity() const noexcept { return cap_; }
    NN3U_ALWAYS_INLINE bool empty() const noexcept { return size_ == 0; }

    NN3U_ALWAYS_INLINE T& operator[](size_t i) noexcept { return ptr_[i]; }
    NN3U_ALWAYS_INLINE const T& operator[](size_t i) const noexcept { return ptr_[i]; }

    NN3U_ALWAYS_INLINE T* begin() noexcept { return ptr_; }
    NN3U_ALWAYS_INLINE T* end() noexcept { return ptr_ + size_; }
    NN3U_ALWAYS_INLINE const T* begin() const noexcept { return ptr_; }
    NN3U_ALWAYS_INLINE const T* end() const noexcept { return ptr_ + size_; }

private:
    void release() noexcept {
        if (ptr_) {
            ::operator delete(ptr_, std::align_val_t{Alignment});
            ptr_ = nullptr;
            cap_ = 0;
            size_ = 0;
        }
    }

    T* ptr_ = nullptr;
    size_t size_ = 0;
    size_t cap_ = 0;
};

struct alignas(CACHE_LINE_SIZE) AlignedBatchSlab {
    int32_t batch_size = 0;
    AlignedBuffer<int32_t> stm_indices;
    AlignedBuffer<int32_t> stm_offsets;
    AlignedBuffer<int32_t> nstm_indices;
    AlignedBuffer<int32_t> nstm_offsets;
    AlignedBuffer<int32_t> grid_ids;
    AlignedBuffer<float> score_cb;
    AlignedBuffer<float> wdl;

    void reserve(int32_t max_batch, int32_t avg_nnz_per_persp = 64) {
        const size_t b = static_cast<size_t>(std::max<int32_t>(max_batch, 1));
        const size_t nnz = b * static_cast<size_t>(std::max<int32_t>(avg_nnz_per_persp, 16));
        stm_indices.reserve(nnz);
        nstm_indices.reserve(nnz);
        stm_offsets.reserve(b);
        nstm_offsets.reserve(b);
        grid_ids.reserve(b);
        score_cb.reserve(b);
        wdl.reserve(b);
    }

    NN3U_ALWAYS_INLINE void reset() noexcept {
        batch_size = 0;
        stm_indices.clear();
        stm_offsets.clear();
        nstm_indices.clear();
        nstm_offsets.clear();
        grid_ids.clear();
        score_cb.clear();
        wdl.clear();
    }

    NN3U_ALWAYS_INLINE NN3UBatch as_c_batch() const noexcept {
        NN3UBatch out{};
        out.batch_size = batch_size;
        out.stm_nnz = static_cast<int32_t>(stm_indices.size());
        out.nstm_nnz = static_cast<int32_t>(nstm_indices.size());
        out.stm_indices = stm_indices.data();
        out.stm_offsets = stm_offsets.data();
        out.nstm_indices = nstm_indices.data();
        out.nstm_offsets = nstm_offsets.data();
        out.grid_ids = grid_ids.data();
        out.score_cb = score_cb.data();
        out.wdl = wdl.data();
        out._opaque = nullptr;
        return out;
    }

    NN3U_ALWAYS_INLINE size_t payload_bytes() const noexcept {
        return (stm_indices.size() + nstm_indices.size() +
                stm_offsets.size() + nstm_offsets.size() +
                grid_ids.size()) * sizeof(int32_t) +
               (score_cb.size() + wdl.size()) * sizeof(float);
    }
};

struct BatchView {
    int32_t batch_size = 0;
    std::span<const int32_t> stm_indices;
    std::span<const int32_t> stm_offsets;
    std::span<const int32_t> nstm_indices;
    std::span<const int32_t> nstm_offsets;
    std::span<const int32_t> grid_ids;
    std::span<const float> score_cb;
    std::span<const float> wdl;

    static NN3U_ALWAYS_INLINE BatchView from_c_batch(const NN3UBatch& b) noexcept {
        BatchView v{};
        if (b.batch_size <= 0) return v;
        const size_t bs = static_cast<size_t>(b.batch_size);
        v.batch_size = b.batch_size;
        v.stm_indices = {b.stm_indices, static_cast<size_t>(b.stm_nnz)};
        v.stm_offsets = {b.stm_offsets, bs};
        v.nstm_indices = {b.nstm_indices, static_cast<size_t>(b.nstm_nnz)};
        v.nstm_offsets = {b.nstm_offsets, bs};
        v.grid_ids = {b.grid_ids, bs};
        v.score_cb = {b.score_cb, bs};
        v.wdl = {b.wdl, bs};
        return v;
    }

    NN3U_ALWAYS_INLINE std::span<const int32_t> stm_slice(int32_t i) const noexcept {
        const size_t begin = static_cast<size_t>(stm_offsets[static_cast<size_t>(i)]);
        const size_t end = (i + 1 < batch_size)
                               ? static_cast<size_t>(stm_offsets[static_cast<size_t>(i + 1)])
                               : stm_indices.size();
        return stm_indices.subspan(begin, end - begin);
    }

    NN3U_ALWAYS_INLINE std::span<const int32_t> nstm_slice(int32_t i) const noexcept {
        const size_t begin = static_cast<size_t>(nstm_offsets[static_cast<size_t>(i)]);
        const size_t end = (i + 1 < batch_size)
                               ? static_cast<size_t>(nstm_offsets[static_cast<size_t>(i + 1)])
                               : nstm_indices.size();
        return nstm_indices.subspan(begin, end - begin);
    }

    NN3U_ALWAYS_INLINE size_t total_nnz() const noexcept {
        return stm_indices.size() + nstm_indices.size();
    }

    NN3U_ALWAYS_INLINE size_t payload_bytes() const noexcept {
        return (stm_indices.size() + nstm_indices.size() +
                stm_offsets.size() + nstm_offsets.size() +
                grid_ids.size()) * sizeof(int32_t) +
               (score_cb.size() + wdl.size()) * sizeof(float);
    }
};

template <typename T, size_t CapacityPow2>
class SpscRing {
    static_assert(CapacityPow2 >= 2 && (CapacityPow2 & (CapacityPow2 - 1)) == 0,
                  "SpscRing capacity must be a power of two >= 2");
    static constexpr size_t MASK = CapacityPow2 - 1;

public:
    SpscRing() = default;
    SpscRing(const SpscRing&) = delete;
    SpscRing& operator=(const SpscRing&) = delete;

    NN3U_ALWAYS_INLINE bool try_push(T&& item) noexcept(std::is_nothrow_move_assignable_v<T>) {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = head + 1;
        if (NN3U_UNLIKELY(next - cached_tail_ > CapacityPow2)) {
            cached_tail_ = tail_.load(std::memory_order_acquire);
            if (next - cached_tail_ > CapacityPow2) return false;
        }
        slots_[head & MASK] = std::move(item);
        head_.store(next, std::memory_order_release);
        return true;
    }

    NN3U_ALWAYS_INLINE bool try_pop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (NN3U_UNLIKELY(cached_head_ == tail)) {
            cached_head_ = head_.load(std::memory_order_acquire);
            if (cached_head_ == tail) return false;
        }
        out = std::move(slots_[tail & MASK]);
        tail_.store(tail + 1, std::memory_order_release);
        return true;
    }

    NN3U_ALWAYS_INLINE size_t approx_size() const noexcept {
        return head_.load(std::memory_order_acquire) - tail_.load(std::memory_order_acquire);
    }

private:
    alignas(CACHE_LINE_SIZE) std::atomic<size_t> head_{0};
    size_t cached_tail_ = 0;

    alignas(CACHE_LINE_SIZE) std::atomic<size_t> tail_{0};
    size_t cached_head_ = 0;

    alignas(CACHE_LINE_SIZE) std::array<T, CapacityPow2> slots_{};
};

class ScopedBatch {
public:
    ScopedBatch() noexcept = default;

    ~ScopedBatch() {
        reset();
    }

    ScopedBatch(const ScopedBatch&) = delete;
    ScopedBatch& operator=(const ScopedBatch&) = delete;

    ScopedBatch(ScopedBatch&& other) noexcept : batch_(other.batch_) {
        std::memset(&other.batch_, 0, sizeof(NN3UBatch));
    }

    ScopedBatch& operator=(ScopedBatch&& other) noexcept {
        if (this != &other) {
            reset();
            batch_ = other.batch_;
            std::memset(&other.batch_, 0, sizeof(NN3UBatch));
        }
        return *this;
    }

    NN3U_ALWAYS_INLINE void reset() noexcept {
        if (batch_._opaque) {
            nn3u_batch_free(&batch_);
        }
    }

    NN3U_ALWAYS_INLINE NN3UBatch* raw() noexcept { return &batch_; }
    NN3U_ALWAYS_INLINE const NN3UBatch& get() const noexcept { return batch_; }
    NN3U_ALWAYS_INLINE BatchView view() const noexcept { return BatchView::from_c_batch(batch_); }
    NN3U_ALWAYS_INLINE explicit operator bool() const noexcept { return batch_.batch_size > 0; }

private:
    NN3UBatch batch_{};
};

class ScopedLoader {
public:
    ScopedLoader() noexcept = default;
    explicit ScopedLoader(NN3ULoaderHandle* handle) noexcept : handle_(handle) {}

    ~ScopedLoader() {
        reset();
    }

    ScopedLoader(const ScopedLoader&) = delete;
    ScopedLoader& operator=(const ScopedLoader&) = delete;

    ScopedLoader(ScopedLoader&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    ScopedLoader& operator=(ScopedLoader&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    void reset(NN3ULoaderHandle* next = nullptr) noexcept {
        if (handle_) nn3u_loader_destroy(handle_);
        handle_ = next;
    }

    NN3U_ALWAYS_INLINE NN3ULoaderHandle* get() const noexcept { return handle_; }
    NN3U_ALWAYS_INLINE explicit operator bool() const noexcept { return handle_ != nullptr; }

private:
    NN3ULoaderHandle* handle_ = nullptr;
};

enum class BenchMode : uint8_t {
    CApi = 0,
    Direct = 1,
    Extract = 2,
    All = 3
};

struct BenchmarkConfig {
    std::vector<std::string> data_paths;
    int32_t batch_size = 16384;
    int32_t batches = 50;
    int32_t warmup_batches = 3;
    int32_t num_workers = 4;
    int32_t queue_depth = 8;
    int32_t shuffle_buffer = 65536;
    uint64_t seed = 20261210ULL;
    bool cyclic = true;
    bool include_virtual = true;
    bool synthetic = false;
    int32_t synthetic_grid = 0; // 0 = 3x3, 1 = 4x4, 2 = 5x5, -1 = mixed
    int32_t synthetic_games = 512;
    bool verify = false;
    bool json_output = false;
    BenchMode mode = BenchMode::CApi;

    NN3ULoaderConfig to_c_config() const noexcept {
        NN3ULoaderConfig c{};
        c.batch_size = batch_size;
        c.num_workers = num_workers;
        c.queue_depth = queue_depth;
        c.shuffle_buffer = shuffle_buffer;
        c.seed = seed;
        c.cyclic = cyclic ? 1 : 0;
        c.include_virtual = include_virtual ? 1 : 0;
        return c;
    }
};

struct alignas(CACHE_LINE_SIZE) BenchmarkResult {
    std::string mode_name;
    double init_sec = 0.0;
    double elapsed_sec = 0.0;
    uint64_t batches_measured = 0;
    uint64_t total_positions = 0;
    uint64_t total_stm_nnz = 0;
    uint64_t total_nstm_nnz = 0;
    uint64_t total_payload_bytes = 0;
    uint64_t validation_errors = 0;
    uint64_t checksum = 0;
    std::array<uint64_t, NUM_GRIDS> grid_counts{};
    std::vector<double> batch_latencies_ms;

    double positions_per_sec() const noexcept {
        return elapsed_sec > 0.0 ? static_cast<double>(total_positions) / elapsed_sec : 0.0;
    }

    double batches_per_sec() const noexcept {
        return elapsed_sec > 0.0 ? static_cast<double>(batches_measured) / elapsed_sec : 0.0;
    }

    double avg_nnz_per_persp() const noexcept {
        const uint64_t denom = total_positions * 2;
        return denom > 0 ? static_cast<double>(total_stm_nnz + total_nstm_nnz) / static_cast<double>(denom) : 0.0;
    }

    double bandwidth_gb_s() const noexcept {
        return elapsed_sec > 0.0 ? (static_cast<double>(total_payload_bytes) / (1024.0 * 1024.0 * 1024.0)) / elapsed_sec : 0.0;
    }

    double percentile_ms(double p) const {
        if (batch_latencies_ms.empty()) return 0.0;
        std::vector<double> sorted = batch_latencies_ms;
        std::sort(sorted.begin(), sorted.end());
        const double rank = std::clamp(p, 0.0, 1.0) * static_cast<double>(sorted.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(rank));
        const size_t hi = static_cast<size_t>(std::ceil(rank));
        const double frac = rank - static_cast<double>(lo);
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }
};

inline uint64_t verify_batch_view(const BatchView& view) noexcept {
    uint64_t errors = 0;
    if (view.batch_size <= 0) return 1;
    if (view.stm_offsets.size() != static_cast<size_t>(view.batch_size) ||
        view.nstm_offsets.size() != static_cast<size_t>(view.batch_size)) {
        return 1;
    }

    const int32_t stm_total = static_cast<int32_t>(view.stm_indices.size());
    const int32_t nstm_total = static_cast<int32_t>(view.nstm_indices.size());

    for (int32_t i = 0; i < view.batch_size; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const int32_t g = view.grid_ids[idx];
        if (NN3U_UNLIKELY(g < 0 || g >= NUM_GRIDS)) ++errors;

        const float w = view.wdl[idx];
        if (NN3U_UNLIKELY(!(w >= 0.0f && w <= 1.0f))) ++errors;
        if (NN3U_UNLIKELY(!std::isfinite(view.score_cb[idx]))) ++errors;

        const int32_t sb = view.stm_offsets[idx];
        const int32_t se = (i + 1 < view.batch_size) ? view.stm_offsets[idx + 1] : stm_total;
        if (NN3U_UNLIKELY(sb < 0 || se < sb || se > stm_total)) {
            ++errors;
        } else {
            int32_t prev = -1;
            for (int32_t k = sb; k < se; ++k) {
                const int32_t feat = view.stm_indices[static_cast<size_t>(k)];
                if (NN3U_UNLIKELY(feat < 0 || feat >= TOTAL_FEATURE_DIM || feat <= prev)) ++errors;
                prev = feat;
            }
        }

        const int32_t nb = view.nstm_offsets[idx];
        const int32_t ne = (i + 1 < view.batch_size) ? view.nstm_offsets[idx + 1] : nstm_total;
        if (NN3U_UNLIKELY(nb < 0 || ne < nb || ne > nstm_total)) {
            ++errors;
        } else {
            int32_t prev = -1;
            for (int32_t k = nb; k < ne; ++k) {
                const int32_t feat = view.nstm_indices[static_cast<size_t>(k)];
                if (NN3U_UNLIKELY(feat < 0 || feat >= TOTAL_FEATURE_DIM || feat <= prev)) ++errors;
                prev = feat;
            }
        }
    }
    return errors;
}

inline uint64_t touch_batch_checksum(const BatchView& view) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    const size_t bs = static_cast<size_t>(view.batch_size);
    const int32_t* __restrict stm_idx = view.stm_indices.data();
    const int32_t* __restrict nstm_idx = view.nstm_indices.data();
    const int32_t* __restrict stm_off = view.stm_offsets.data();
    const int32_t* __restrict nstm_off = view.nstm_offsets.data();
    const int32_t* __restrict gids = view.grid_ids.data();
    const float* __restrict scores = view.score_cb.data();
    const float* __restrict wdls = view.wdl.data();

    const size_t stride = 16;
    for (size_t i = 0; i < bs; i += stride) {
        if (i + 64 < bs) {
            NN3U_PREFETCH_R(stm_off + i + 64);
            NN3U_PREFETCH_R(nstm_off + i + 64);
            NN3U_PREFETCH_R(gids + i + 64);
        }
        uint32_t sc_bits = 0;
        uint32_t wdl_bits = 0;
        std::memcpy(&sc_bits, scores + i, sizeof(uint32_t));
        std::memcpy(&wdl_bits, wdls + i, sizeof(uint32_t));
        const uint64_t mix = static_cast<uint64_t>(static_cast<uint32_t>(stm_off[i])) ^
                             (static_cast<uint64_t>(static_cast<uint32_t>(nstm_off[i])) << 16) ^
                             (static_cast<uint64_t>(static_cast<uint32_t>(gids[i])) << 48) ^
                             static_cast<uint64_t>(sc_bits) ^
                             (static_cast<uint64_t>(wdl_bits) << 32);
        h = (h ^ mix) * 0x100000001B3ULL;
    }

    const size_t sn = view.stm_indices.size();
    for (size_t i = 0; i < sn; i += 64) {
        if (i + 256 < sn) NN3U_PREFETCH_R(stm_idx + i + 256);
        h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(stm_idx[i]))) * 0x100000001B3ULL;
    }

    const size_t nn = view.nstm_indices.size();
    for (size_t i = 0; i < nn; i += 64) {
        if (i + 256 < nn) NN3U_PREFETCH_R(nstm_idx + i + 256);
        h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(nstm_idx[i]))) * 0x100000001B3ULL;
    }

    return h;
}

} // namespace nn3u::dl
