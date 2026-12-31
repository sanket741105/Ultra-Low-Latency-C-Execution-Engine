#pragma once

#include "hft/benchmark/profiler.hpp"
#include "hft/disruptor/ring_buffer.hpp"
#include "hft/disruptor/sequence.hpp"
#include "hft/disruptor/sequencer.hpp"
#include "hft/disruptor/wait_strategy.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace hft::disruptor {

/// Consumes batches of events from a RingBuffer via a SequenceBarrier.
template <typename EventT, std::size_t Capacity, typename SequencerT, typename HandlerT>
class BatchEventProcessor {
public:
    BatchEventProcessor(
        RingBuffer<EventT, Capacity>& ring_buffer,
        SequenceBarrier<SequencerT>& barrier,
        HandlerT& handler)
        : ring_buffer_(ring_buffer), barrier_(barrier), handler_(handler) {}

    [[nodiscard]] const Sequence& sequence() const noexcept { return sequence_; }

    void run() {
        if (halted_.load(std::memory_order_acquire)) {
            return;
        }
        running_.store(true, std::memory_order_release);
        std::int64_t next_seq = sequence_.get_relaxed() + 1;

        while (!halted_.load(std::memory_order_acquire)) {
            const std::int64_t available = barrier_.wait_for(next_seq, running_);
            if (available < next_seq) {
                continue;
            }
            // Batch catch-up: consume all newly published slots before updating sequence_.
            while (next_seq <= available) {
                const bool end_of_batch = (next_seq == available);
                handler_(ring_buffer_.get(next_seq), next_seq, end_of_batch);
                ++next_seq;
            }
            sequence_.set_release(available);
        }

        // Drain any remaining published events after halt() was requested.
        const std::int64_t final_cursor = barrier_.get_cursor();
        while (next_seq <= final_cursor) {
            const bool end_of_batch = (next_seq == final_cursor);
            handler_(ring_buffer_.get(next_seq), next_seq, end_of_batch);
            ++next_seq;
        }
        if (next_seq - 1 > sequence_.get_relaxed()) {
            sequence_.set_release(next_seq - 1);
        }
        running_.store(false, std::memory_order_release);
    }

    void halt() noexcept {
        halted_.store(true, std::memory_order_release);
        running_.store(false, std::memory_order_release);
    }

private:
    RingBuffer<EventT, Capacity>& ring_buffer_;
    SequenceBarrier<SequencerT>& barrier_;
    HandlerT& handler_;
    Sequence sequence_{kInitialCursor};
    std::atomic<bool> running_{true};
    std::atomic<bool> halted_{false};
};

// ============================================================================
// Disruptor vs std::queue Benchmark (Section 5.3 & 6.3)
// ============================================================================
struct BenchOrderEvent {
    std::int64_t id = 0;
    double price = 0.0;
    std::int64_t qty = 0;
    std::uint64_t timestamp_ns = 0;
};

template <WaitStrategy WaitStrategyT>
inline double run_disruptor_once(std::size_t num_events) {
    constexpr std::size_t kRingSize = 4096;
    RingBuffer<BenchOrderEvent, kRingSize> ring;
    SingleProducerSequencer<kRingSize, WaitStrategyT> sequencer;
    SequenceBarrier<decltype(sequencer)> barrier(sequencer);

    std::int64_t checksum = 0;
    auto handler = [&](const BenchOrderEvent& ev, std::int64_t /*seq*/, bool /*eob*/) {
        checksum += ev.id;
    };

    BatchEventProcessor<BenchOrderEvent, kRingSize, decltype(sequencer), decltype(handler)>
        processor(ring, barrier, handler);
    sequencer.add_gating_sequence(&processor.sequence());

    std::atomic<bool> consumer_ready{false};
    std::thread consumer_thread([&]() {
        consumer_ready.store(true, std::memory_order_release);
        processor.run();
    });
    while (!consumer_ready.load(std::memory_order_acquire)) {
        cpu_relax();
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < num_events; ++i) {
        const std::int64_t seq = sequencer.next();
        auto& slot = ring.get(seq);
        slot.id = static_cast<std::int64_t>(i);
        slot.price = 100.0 + static_cast<double>(i & 63) * 0.01;
        slot.qty = 10;
        sequencer.publish(seq);
    }

    // Wait until consumer catches up to all published events, then halt cleanly.
    const std::int64_t last_seq = static_cast<std::int64_t>(num_events) - 1;
    while (processor.sequence().get_acquire() < last_seq) {
        cpu_relax();
    }
    processor.halt();
    sequencer.wait_strategy().signal_all_when_blocking();
    consumer_thread.join();
    const auto t1 = std::chrono::steady_clock::now();

    bench::do_not_optimize(checksum);
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
}

inline double run_simple_queue_once(std::size_t num_events) {
    std::queue<BenchOrderEvent> queue;
    std::mutex mtx;
    std::condition_variable cv;
    bool done = false;
    std::int64_t checksum = 0;

    std::atomic<bool> consumer_ready{false};
    std::thread consumer_thread([&]() {
        consumer_ready.store(true, std::memory_order_release);
        for (;;) {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [&]() { return !queue.empty() || done; });
            while (!queue.empty()) {
                const BenchOrderEvent ev = queue.front();
                queue.pop();
                lock.unlock();
                checksum += ev.id;
                lock.lock();
            }
            if (done && queue.empty()) {
                break;
            }
        }
    });
    while (!consumer_ready.load(std::memory_order_acquire)) {
        cpu_relax();
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < num_events; ++i) {
        BenchOrderEvent ev;
        ev.id = static_cast<std::int64_t>(i);
        ev.price = 100.0 + static_cast<double>(i & 63) * 0.01;
        ev.qty = 10;
        {
            std::lock_guard<std::mutex> lock(mtx);
            queue.push(ev);
        }
        cv.notify_one();
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        done = true;
    }
    cv.notify_one();
    consumer_thread.join();
    const auto t1 = std::chrono::steady_clock::now();

    bench::do_not_optimize(checksum);
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
}

inline void print_disruptor_benchmarks(std::size_t trials = 15) {
    std::cout << "\n=== [2] LMAX DISRUPTOR vs std::queue BENCHMARK (Sections 5 & 6.3) ===\n";
    const std::vector<std::size_t> event_counts = {100, 1000, 10000, 100000};

    for (std::size_t n : event_counts) {
        std::cout << "\n-- Event Count: " << n << " --\n";
        bench::print_comparison_header();

        // Warmup
        (void)run_simple_queue_once(n);
        (void)run_disruptor_once<YieldWaitStrategy>(n);
        (void)run_disruptor_once<BusySpinWaitStrategy>(n);
        (void)run_disruptor_once<BlockingWaitStrategy>(n);

        std::vector<double> q_samples, yield_samples, spin_samples, block_samples;
        q_samples.reserve(trials);
        yield_samples.reserve(trials);
        spin_samples.reserve(trials);
        block_samples.reserve(trials);

        for (std::size_t t = 0; t < trials; ++t) {
            q_samples.push_back(run_simple_queue_once(n));
            yield_samples.push_back(run_disruptor_once<YieldWaitStrategy>(n));
            spin_samples.push_back(run_disruptor_once<BusySpinWaitStrategy>(n));
            block_samples.push_back(run_disruptor_once<BlockingWaitStrategy>(n));
        }

        const auto q_stats = bench::summarize_samples("std::queue + mutex/cv", q_samples);
        const auto y_stats = bench::summarize_samples("Disruptor (YieldWait)", yield_samples);
        const auto s_stats = bench::summarize_samples("Disruptor (BusySpinWait)", spin_samples);
        const auto b_stats = bench::summarize_samples("Disruptor (BlockingWait)", block_samples);

        bench::print_comparison_row(q_stats, q_samples, y_stats, yield_samples, true);
        bench::print_comparison_row(q_stats, q_samples, s_stats, spin_samples, false);
        bench::print_comparison_row(q_stats, q_samples, b_stats, block_samples, false);
    }
}

}  // namespace hft::disruptor
