#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <vector>

namespace hft::disruptor {

inline constexpr std::size_t kCacheLineSize = 64;
inline constexpr std::int64_t kInitialCursor = -1;

/// Cache-line aligned atomic sequence number to prevent false sharing across CPU cores.
class alignas(kCacheLineSize) Sequence {
public:
    explicit Sequence(std::int64_t initial_value = kInitialCursor) noexcept
        : value_(initial_value) {}

    Sequence(const Sequence&) = delete;
    Sequence& operator=(const Sequence&) = delete;

    [[nodiscard]] inline std::int64_t get_acquire() const noexcept {
        return value_.load(std::memory_order_acquire);
    }

    [[nodiscard]] inline std::int64_t get_relaxed() const noexcept {
        return value_.load(std::memory_order_relaxed);
    }

    inline void set_release(std::int64_t value) noexcept {
        value_.store(value, std::memory_order_release);
    }

    inline void set_relaxed(std::int64_t value) noexcept {
        value_.store(value, std::memory_order_relaxed);
    }

    inline bool compare_exchange_weak(std::int64_t& expected, std::int64_t desired) noexcept {
        return value_.compare_exchange_weak(
            expected, desired, std::memory_order_acq_rel, std::memory_order_relaxed);
    }

    [[nodiscard]] inline std::int64_t increment_and_get() noexcept {
        return value_.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

private:
    std::atomic<std::int64_t> value_;
    // Pad the remainder of the 64-byte cache line explicitly.
    char padding_[kCacheLineSize - sizeof(std::atomic<std::int64_t>)]{};
};

static_assert(sizeof(Sequence) == kCacheLineSize, "Sequence must occupy exactly one cache line");

/// Computes the minimum sequence across all gating sequences (or `minimum` if empty).
[[nodiscard]] inline std::int64_t get_minimum_sequence(
    const std::vector<const Sequence*>& sequences,
    std::int64_t minimum = std::numeric_limits<std::int64_t>::max()) noexcept {
    for (const Sequence* seq : sequences) {
        const std::int64_t value = seq->get_acquire();
        minimum = std::min(minimum, value);
    }
    return minimum;
}

}  // namespace hft::disruptor
