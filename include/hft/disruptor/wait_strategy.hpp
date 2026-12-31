#pragma once

#include "hft/disruptor/sequence.hpp"

#include <atomic>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace hft::disruptor {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

template <typename T>
concept WaitStrategy = requires(
    T& ws,
    std::int64_t sequence,
    const Sequence& cursor,
    const std::vector<const Sequence*>& dependents,
    const std::atomic<bool>& running) {
    { ws.wait_for(sequence, cursor, dependents, running) } -> std::same_as<std::int64_t>;
    { ws.signal_all_when_blocking() } -> std::same_as<void>;
};

[[nodiscard]] inline std::int64_t available_sequence(
    const Sequence& cursor,
    const std::vector<const Sequence*>& dependents) noexcept {
    if (dependents.empty()) {
        return cursor.get_acquire();
    }
    return get_minimum_sequence(dependents, std::numeric_limits<std::int64_t>::max());
}

/// Lowest-latency strategy: spins with CPU pause instructions (high CPU utilization).
class BusySpinWaitStrategy {
public:
    [[nodiscard]] inline std::int64_t wait_for(
        std::int64_t sequence,
        const Sequence& cursor,
        const std::vector<const Sequence*>& dependents,
        const std::atomic<bool>& running) noexcept {
        std::int64_t avail = available_sequence(cursor, dependents);
        while (avail < sequence) {
            if (!running.load(std::memory_order_acquire)) [[unlikely]] {
                return avail;
            }
            cpu_relax();
            avail = available_sequence(cursor, dependents);
        }
        return avail;
    }

    inline void signal_all_when_blocking() noexcept {}
};

/// Balanced strategy used in the paper's Disruptor benchmarks: spins briefly, then yields.
class YieldWaitStrategy {
public:
    explicit YieldWaitStrategy(int spin_tries = 100) noexcept : spin_tries_(spin_tries) {}

    [[nodiscard]] inline std::int64_t wait_for(
        std::int64_t sequence,
        const Sequence& cursor,
        const std::vector<const Sequence*>& dependents,
        const std::atomic<bool>& running) noexcept {
        int counter = spin_tries_;
        std::int64_t avail = available_sequence(cursor, dependents);
        while (avail < sequence) {
            if (!running.load(std::memory_order_acquire)) [[unlikely]] {
                return avail;
            }
            if (counter > 0) {
                --counter;
                cpu_relax();
            } else {
                std::this_thread::yield();
            }
            avail = available_sequence(cursor, dependents);
        }
        return avail;
    }

    inline void signal_all_when_blocking() noexcept {}

private:
    int spin_tries_;
};

/// Low-CPU strategy: spins -> yields -> short 1-microsecond sleep.
class SleepingWaitStrategy {
public:
    explicit SleepingWaitStrategy(int retries = 200) noexcept : retries_(retries) {}

    [[nodiscard]] inline std::int64_t wait_for(
        std::int64_t sequence,
        const Sequence& cursor,
        const std::vector<const Sequence*>& dependents,
        const std::atomic<bool>& running) noexcept {
        int counter = retries_;
        std::int64_t avail = available_sequence(cursor, dependents);
        while (avail < sequence) {
            if (!running.load(std::memory_order_acquire)) [[unlikely]] {
                return avail;
            }
            if (counter > 100) {
                --counter;
                cpu_relax();
            } else if (counter > 0) {
                --counter;
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::nanoseconds(500));
            }
            avail = available_sequence(cursor, dependents);
        }
        return avail;
    }

    inline void signal_all_when_blocking() noexcept {}

private:
    int retries_;
};

/// Mutex + condition_variable strategy: lowest idle CPU usage, higher wakeup jitter.
class BlockingWaitStrategy {
public:
    [[nodiscard]] inline std::int64_t wait_for(
        std::int64_t sequence,
        const Sequence& cursor,
        const std::vector<const Sequence*>& dependents,
        const std::atomic<bool>& running) {
        std::int64_t avail = cursor.get_acquire();
        if (avail < sequence) {
            std::unique_lock<std::mutex> lock(mutex_);
            while ((avail = cursor.get_acquire()) < sequence) {
                if (!running.load(std::memory_order_acquire)) {
                    return avail;
                }
                cv_.wait_for(lock, std::chrono::microseconds(50));
            }
        }
        if (!dependents.empty()) {
            while ((avail = get_minimum_sequence(dependents)) < sequence) {
                if (!running.load(std::memory_order_acquire)) {
                    return avail;
                }
                cpu_relax();
            }
        }
        return avail;
    }

    inline void signal_all_when_blocking() {
        std::lock_guard<std::mutex> lock(mutex_);
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
};

}  // namespace hft::disruptor
