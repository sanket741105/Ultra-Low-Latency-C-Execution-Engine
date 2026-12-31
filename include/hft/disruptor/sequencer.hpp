#pragma once

#include "hft/disruptor/sequence.hpp"
#include "hft/disruptor/wait_strategy.hpp"

#include <atomic>
#include <bit>
#include <cstdint>
#include <memory>
#include <vector>

namespace hft::disruptor {

/// Coordinates consumer dependencies and waits for published sequences.
template <typename SequencerT>
class SequenceBarrier {
public:
    SequenceBarrier(SequencerT& sequencer, std::vector<const Sequence*> dependents = {})
        : sequencer_(sequencer), dependents_(std::move(dependents)) {}

    [[nodiscard]] inline std::int64_t wait_for(
        std::int64_t sequence, const std::atomic<bool>& running) {
        const std::int64_t available =
            sequencer_.wait_strategy().wait_for(
                sequence, sequencer_.cursor(), dependents_, running);
        if (available < sequence) {
            return available;
        }
        return sequencer_.get_highest_published_sequence(sequence, available);
    }

    [[nodiscard]] inline std::int64_t get_cursor() const noexcept {
        return sequencer_.cursor().get_acquire();
    }

private:
    SequencerT& sequencer_;
    std::vector<const Sequence*> dependents_;
};

/// Single-producer sequencer: lock-free and CAS-free on the claim path.
template <std::size_t Capacity, WaitStrategy WaitStrategyT = YieldWaitStrategy>
class SingleProducerSequencer {
    static_assert(Capacity >= 2 && std::has_single_bit(Capacity),
                  "Capacity must be a power of two >= 2");

public:
    static constexpr std::int64_t kBufferSize = static_cast<std::int64_t>(Capacity);

    SingleProducerSequencer() = default;

    void add_gating_sequence(const Sequence* seq) { gating_sequences_.push_back(seq); }

    /// Claims `n` contiguous sequence slots, blocking/spinning if the ring buffer is full.
    [[nodiscard]] inline std::int64_t next(std::int64_t n = 1) noexcept {
        const std::int64_t next_seq = next_value_ + n;
        const std::int64_t wrap_point = next_seq - kBufferSize;
        const std::int64_t cached_gating = cached_value_;

        if (wrap_point > cached_gating || cached_gating > next_value_) {
            std::int64_t min_seq = get_minimum_sequence(gating_sequences_, next_value_);
            while (wrap_point > min_seq) {
                cpu_relax();
                min_seq = get_minimum_sequence(gating_sequences_, next_value_);
            }
            cached_value_ = min_seq;
        }

        next_value_ = next_seq;
        return next_seq;
    }

    /// Non-blocking try_next for backpressure-aware producers.
    [[nodiscard]] inline bool try_next(std::int64_t n, std::int64_t& out_seq) noexcept {
        const std::int64_t next_seq = next_value_ + n;
        const std::int64_t wrap_point = next_seq - kBufferSize;
        const std::int64_t cached_gating = cached_value_;

        if (wrap_point > cached_gating || cached_gating > next_value_) {
            const std::int64_t min_seq = get_minimum_sequence(gating_sequences_, next_value_);
            cached_value_ = min_seq;
            if (wrap_point > min_seq) {
                return false;
            }
        }
        next_value_ = next_seq;
        out_seq = next_seq;
        return true;
    }

    inline void publish(std::int64_t sequence) noexcept {
        cursor_.set_release(sequence);
        wait_strategy_.signal_all_when_blocking();
    }

    inline void publish(std::int64_t /*lo*/, std::int64_t hi) noexcept { publish(hi); }

    [[nodiscard]] inline std::int64_t get_highest_published_sequence(
        std::int64_t /*next_seq*/, std::int64_t available_seq) const noexcept {
        return available_seq;
    }

    [[nodiscard]] inline const Sequence& cursor() const noexcept { return cursor_; }
    [[nodiscard]] inline WaitStrategyT& wait_strategy() noexcept { return wait_strategy_; }

private:
    alignas(kCacheLineSize) Sequence cursor_{kInitialCursor};
    alignas(kCacheLineSize) std::int64_t next_value_{kInitialCursor};
    std::int64_t cached_value_{kInitialCursor};
    WaitStrategyT wait_strategy_{};
    std::vector<const Sequence*> gating_sequences_;
};

/// Multi-producer sequencer: uses CAS on the claim cursor and an availability flag array.
template <std::size_t Capacity, WaitStrategy WaitStrategyT = YieldWaitStrategy>
class MultiProducerSequencer {
    static_assert(Capacity >= 2 && std::has_single_bit(Capacity),
                  "Capacity must be a power of two >= 2");

public:
    static constexpr std::int64_t kBufferSize = static_cast<std::int64_t>(Capacity);
    static constexpr std::size_t kIndexMask = Capacity - 1;
    static constexpr unsigned int kIndexShift = static_cast<unsigned int>(std::countr_zero(Capacity));

    MultiProducerSequencer()
        : available_buffer_(std::make_unique<std::atomic<int>[]>(Capacity)) {
        for (std::size_t i = 0; i < Capacity; ++i) {
            available_buffer_[i].store(-1, std::memory_order_relaxed);
        }
    }

    void add_gating_sequence(const Sequence* seq) { gating_sequences_.push_back(seq); }

    [[nodiscard]] inline std::int64_t next(std::int64_t n = 1) noexcept {
        std::int64_t current = cursor_.get_relaxed();
        std::int64_t next_seq = 0;
        for (;;) {
            next_seq = current + n;
            const std::int64_t wrap_point = next_seq - kBufferSize;
            const std::int64_t cached_gating = gating_sequence_cache_.get_acquire();

            if (wrap_point > cached_gating || cached_gating > current) {
                const std::int64_t min_seq = get_minimum_sequence(gating_sequences_, current);
                if (wrap_point > min_seq) {
                    cpu_relax();
                    current = cursor_.get_relaxed();
                    continue;
                }
                gating_sequence_cache_.set_release(min_seq);
            } else if (cursor_.compare_exchange_weak(current, next_seq)) {
                break;
            }
        }
        return next_seq;
    }

    inline void publish(std::int64_t sequence) noexcept {
        set_available(sequence);
        wait_strategy_.signal_all_when_blocking();
    }

    inline void publish(std::int64_t lo, std::int64_t hi) noexcept {
        for (std::int64_t s = lo; s <= hi; ++s) {
            set_available(s);
        }
        wait_strategy_.signal_all_when_blocking();
    }

    [[nodiscard]] inline std::int64_t get_highest_published_sequence(
        std::int64_t lower_bound, std::int64_t available_seq) const noexcept {
        for (std::int64_t seq = lower_bound; seq <= available_seq; ++seq) {
            if (!is_available(seq)) {
                return seq - 1;
            }
        }
        return available_seq;
    }

    [[nodiscard]] inline const Sequence& cursor() const noexcept { return cursor_; }
    [[nodiscard]] inline WaitStrategyT& wait_strategy() noexcept { return wait_strategy_; }

private:
    inline void set_available(std::int64_t sequence) noexcept {
        const std::size_t idx = static_cast<std::size_t>(sequence) & kIndexMask;
        const int flag = static_cast<int>(sequence >> kIndexShift);
        available_buffer_[idx].store(flag, std::memory_order_release);
    }

    [[nodiscard]] inline bool is_available(std::int64_t sequence) const noexcept {
        const std::size_t idx = static_cast<std::size_t>(sequence) & kIndexMask;
        const int flag = static_cast<int>(sequence >> kIndexShift);
        return available_buffer_[idx].load(std::memory_order_acquire) == flag;
    }

    alignas(kCacheLineSize) Sequence cursor_{kInitialCursor};
    alignas(kCacheLineSize) Sequence gating_sequence_cache_{kInitialCursor};
    std::unique_ptr<std::atomic<int>[]> available_buffer_;
    WaitStrategyT wait_strategy_{};
    std::vector<const Sequence*> gating_sequences_;
};

}  // namespace hft::disruptor
