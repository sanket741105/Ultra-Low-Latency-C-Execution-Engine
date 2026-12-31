#pragma once

#include "hft/benchmark/profiler.hpp"
#include "hft/disruptor/disruptor.hpp"
#include "hft/oms/order_events.hpp"
#include "hft/strategy/pairs_trading.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

namespace hft::oms {

struct PipelineRunResult {
    OmsMetrics oms;
    double total_wall_ns = 0.0;
    std::size_t ticks_processed = 0;
};

/// End-to-end 3-thread Disruptor HFT Pipeline (Section 7 "Full trading system"):
///   Thread 1: Market Data Feed Producer -> MarketRing
///   Thread 2: Pairs Strategy Engine (AVX2 + Fixed Buffer) -> OrderRing
///   Thread 3: Order Management System (Cache-Warmed or Cold-Path)
template <disruptor::WaitStrategy WaitStrategyT = disruptor::BusySpinWaitStrategy,
          std::size_t MaxWindow = 256>
[[nodiscard]] inline PipelineRunResult run_integrated_trading_pipeline(
    const strategy::PairPriceSeries& series,
    const strategy::PairsStrategyConfig& strat_cfg,
    bool cache_warming_enabled = true,
    std::uint64_t inter_tick_pace_ns = 0) {
    constexpr std::size_t kRingCapacity = 4096;
    const std::size_t n = strat_cfg.window_size;
    const std::size_t total_ticks = series.asset1_prices.size();

    disruptor::RingBuffer<MarketTickEvent, kRingCapacity> tick_ring;
    disruptor::SingleProducerSequencer<kRingCapacity, WaitStrategyT> tick_seq;
    disruptor::SequenceBarrier<decltype(tick_seq)> tick_barrier(tick_seq);

    disruptor::RingBuffer<OrderEvent, kRingCapacity> order_ring;
    disruptor::SingleProducerSequencer<kRingCapacity, WaitStrategyT> order_seq;
    disruptor::SequenceBarrier<decltype(order_seq)> order_barrier(order_seq);

    RiskConfig risk_cfg;
    risk_cfg.initial_capital = strat_cfg.initial_capital;
    risk_cfg.hedge_ratio = strat_cfg.hedge_ratio;
    OrderManagementSystem oms(risk_cfg);

    auto oms_handler = [&](const OrderEvent& ev, std::int64_t /*seq*/, bool /*eob*/) {
        oms.on_order_event(ev);
    };
    disruptor::BatchEventProcessor<OrderEvent, kRingCapacity, decltype(order_seq),
                                   decltype(oms_handler)>
        oms_processor(order_ring, order_barrier, oms_handler);
    order_seq.add_gating_sequence(&oms_processor.sequence());

    // Strategy state (stack/heap local to strategy thread, zero hot-path allocations).
    alignas(32) std::array<double, MaxWindow> spread_buf{};
    std::size_t count = 0;
    std::size_t write_idx = 0;
    strategy::PositionState pos = strategy::PositionState::Flat;
    std::int64_t order_id = 0;
    std::atomic<std::int64_t> ticks_seen{0};

    auto strat_handler = [&](const MarketTickEvent& tick, std::int64_t /*seq*/, bool /*eob*/) {
        const double spread =
            tick.asset1_price - strat_cfg.hedge_ratio * tick.asset2_price;

        if (count < n) {
            spread_buf[count] = spread;
            ++count;
            ticks_seen.fetch_add(1, std::memory_order_release);
            return;
        }

        double mean = 0.0;
        double stddev = 0.0;
        strategy::detail::calc_mean_stddev_avx2(spread_buf.data(), n, mean, stddev);
        double z = 0.0;
        if (stddev > 1e-12) [[likely]] {
            z = (spread - mean) / stddev;
        }

        spread_buf[write_idx] = spread;
        write_idx = (write_idx + 1 == n) ? 0 : write_idx + 1;

        OrderSide side = OrderSide::None;
        OrderAction action = OrderAction::HeartbeatWarmup;

        if (pos == strategy::PositionState::Flat) {
            if (z > strat_cfg.entry_z) {
                pos = strategy::PositionState::ShortSpread;
                side = OrderSide::ShortPair;
                action = OrderAction::ReleaseToExchange;
            } else if (z < -strat_cfg.entry_z) {
                pos = strategy::PositionState::LongSpread;
                side = OrderSide::LongPair;
                action = OrderAction::ReleaseToExchange;
            }
        } else {
            if (std::abs(z) < strat_cfg.exit_z) {
                pos = strategy::PositionState::Flat;
                side = OrderSide::ClosePair;
                action = OrderAction::ReleaseToExchange;
            }
        }

        // If cache_warming_enabled, always send event (warmup or live order) to keep OMS hot.
        if (action == OrderAction::ReleaseToExchange || cache_warming_enabled) {
            const std::int64_t oseq = order_seq.next();
            OrderEvent& oev = order_ring.get(oseq);
            oev.order_id = order_id++;
            oev.tick_id = tick.tick_id;
            oev.ingest_ns = tick.ingest_ns;
            oev.signal_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count());
            oev.price1 = tick.asset1_price;
            oev.price2 = tick.asset2_price;
            oev.z_score = z;
            oev.side = side;
            oev.action = action;
            oev.error_flags = kErrNone;
            order_seq.publish(oseq);
        }

        ticks_seen.fetch_add(1, std::memory_order_release);
    };

    disruptor::BatchEventProcessor<MarketTickEvent, kRingCapacity, decltype(tick_seq),
                                   decltype(strat_handler)>
        strat_processor(tick_ring, tick_barrier, strat_handler);
    tick_seq.add_gating_sequence(&strat_processor.sequence());

    std::atomic<bool> oms_ready{false};
    std::atomic<bool> strat_ready{false};

    std::thread oms_thread([&]() {
        oms_ready.store(true, std::memory_order_release);
        oms_processor.run();
    });
    std::thread strat_thread([&]() {
        strat_ready.store(true, std::memory_order_release);
        strat_processor.run();
    });

    while (!oms_ready.load(std::memory_order_acquire) ||
           !strat_ready.load(std::memory_order_acquire)) {
        disruptor::cpu_relax();
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < total_ticks; ++i) {
        if (inter_tick_pace_ns > 0) {
            const auto target = t0 + std::chrono::nanoseconds(inter_tick_pace_ns * i);
            while (std::chrono::steady_clock::now() < target) {
                disruptor::cpu_relax();
            }
        }
        const std::int64_t tseq = tick_seq.next();
        MarketTickEvent& tev = tick_ring.get(tseq);
        tev.tick_id = static_cast<std::int64_t>(i);
        tev.ingest_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        tev.asset1_price = series.asset1_prices[i];
        tev.asset2_price = series.asset2_prices[i];
        tev.is_last = (i + 1 == total_ticks) ? 1 : 0;
        tick_seq.publish(tseq);
    }

    // Drain Stage 1 -> Stage 2 -> Stage 3 cleanly.
    const std::int64_t last_tick_seq = static_cast<std::int64_t>(total_ticks) - 1;
    while (strat_processor.sequence().get_acquire() < last_tick_seq) {
        disruptor::cpu_relax();
    }
    strat_processor.halt();
    tick_seq.wait_strategy().signal_all_when_blocking();
    strat_thread.join();

    const std::int64_t last_order_seq = order_seq.cursor().get_acquire();
    while (oms_processor.sequence().get_acquire() < last_order_seq) {
        disruptor::cpu_relax();
    }
    oms_processor.halt();
    order_seq.wait_strategy().signal_all_when_blocking();
    oms_thread.join();
    const auto t1 = std::chrono::steady_clock::now();

    PipelineRunResult result;
    result.oms = oms.metrics();
    result.ticks_processed = static_cast<std::size_t>(ticks_seen.load(std::memory_order_acquire));
    result.total_wall_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return result;
}

inline void print_integrated_pipeline_report(
    const strategy::PairPriceSeries& series,
    const strategy::PairsStrategyConfig& cfg) {
    std::cout << "\n=== [4] INTEGRATED HFT PIPELINE (Feed -> Pairs Strategy -> Disruptor -> OMS) ===\n";

    // Paced arrival (2 us/tick) measures unqueued wire-to-order latency (Fig. 4 vs Fig. 5);
    // Burst arrival (0 ns pacing) measures peak pipeline throughput.
    const auto warm_paced = run_integrated_trading_pipeline<disruptor::BusySpinWaitStrategy>(
        series, cfg, true, 2000);
    const auto cold_paced = run_integrated_trading_pipeline<disruptor::BusySpinWaitStrategy>(
        series, cfg, false, 2000);
    const auto burst_res = run_integrated_trading_pipeline<disruptor::BusySpinWaitStrategy>(
        series, cfg, true, 0);

    auto print_mode = [](const char* label, const PipelineRunResult& r) {
        const auto& lat = r.oms.tick_to_trade_latency;
        const double throughput =
            (r.total_wall_ns > 0.0)
                ? (static_cast<double>(r.ticks_processed) * 1e9 / r.total_wall_ns)
                : 0.0;
        std::cout << std::left << std::setw(28) << label
                  << " | Ticks: " << r.ticks_processed
                  << " | Orders: " << r.oms.orders_released
                  << " | Warmups: " << r.oms.warmups_processed
                  << " | Equity: $" << std::fixed << std::setprecision(2) << r.oms.final_equity
                  << " | Throughput: " << std::setprecision(0) << throughput << " ticks/s\n"
                  << "   Tick-to-Trade Latency -> mean: " << std::setprecision(1) << lat.mean_ns
                  << " ns | p50: " << lat.p50_ns
                  << " ns | p95: " << lat.p95_ns
                  << " ns | p99: " << lat.p99_ns
                  << " ns | max: " << lat.max_ns << " ns\n";
    };

    print_mode("Paced Warm-Cache OMS (Fig.5)", warm_paced);
    print_mode("Paced Cold-Path OMS  (Fig.4)", cold_paced);
    print_mode("Burst Peak Throughput", burst_res);
}

}  // namespace hft::oms
