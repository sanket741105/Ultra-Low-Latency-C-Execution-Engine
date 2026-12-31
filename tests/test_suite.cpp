#include "hft/benchmark/profiler.hpp"
#include "hft/disruptor/disruptor.hpp"
#include "hft/oms/trading_pipeline.hpp"
#include "hft/strategy/cointegration.hpp"
#include "hft/strategy/pairs_trading.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << '\n';
        ++g_failures;
    }
}

void test_paired_t_test() {
    const std::vector<double> base = {100.0, 102.0, 99.0, 101.0, 103.0, 100.5, 99.5, 101.5};
    const std::vector<double> opt = {50.0, 51.0, 49.5, 50.5, 51.5, 50.2, 49.8, 50.7};

    const auto same = hft::bench::paired_t_test(base, base);
    check(std::abs(same.t_statistic) < 1e-9, "paired_t_test identical t_stat == 0");
    check(std::abs(same.p_value - 1.0) < 1e-6, "paired_t_test identical p_value == 1");

    const auto diff = hft::bench::paired_t_test(base, opt);
    check(diff.t_statistic > 50.0, "paired_t_test separated series large t_stat");
    check(diff.p_value < 1e-8, "paired_t_test separated series tiny p_value");
    check(std::abs(diff.speedup_pct - 50.0) < 0.2, "paired_t_test speedup ~50%");
}

template <hft::disruptor::WaitStrategy WaitStrategyT>
void test_single_producer_wraparound(const std::string& label) {
    constexpr std::size_t kCap = 64;
    constexpr std::size_t kEvents = 20000;
    hft::disruptor::RingBuffer<std::int64_t, kCap> ring;
    hft::disruptor::SingleProducerSequencer<kCap, WaitStrategyT> seq;
    hft::disruptor::SequenceBarrier<decltype(seq)> barrier(seq);

    std::size_t received = 0;
    bool order_ok = true;
    auto handler = [&](const std::int64_t& val, std::int64_t s, bool /*eob*/) {
        if (val != s || static_cast<std::size_t>(val) != received) {
            order_ok = false;
        }
        ++received;
    };

    hft::disruptor::BatchEventProcessor<std::int64_t, kCap, decltype(seq), decltype(handler)>
        proc(ring, barrier, handler);
    seq.add_gating_sequence(&proc.sequence());

    std::thread t([&]() { proc.run(); });
    for (std::size_t i = 0; i < kEvents; ++i) {
        const std::int64_t s = seq.next();
        ring.get(s) = static_cast<std::int64_t>(i);
        seq.publish(s);
    }

    while (proc.sequence().get_acquire() < static_cast<std::int64_t>(kEvents - 1)) {
        hft::disruptor::cpu_relax();
    }
    proc.halt();
    seq.wait_strategy().signal_all_when_blocking();
    t.join();

    check(order_ok, "Disruptor SPSC FIFO order (" + label + ")");
    check(received == kEvents, "Disruptor SPSC exact event count (" + label + ")");
}

void test_multi_producer_disruptor() {
    constexpr std::size_t kCap = 256;
    constexpr std::size_t kProducers = 4;
    constexpr std::size_t kPerProducer = 5000;
    constexpr std::size_t kTotal = kProducers * kPerProducer;

    struct MpItem {
        std::size_t producer_id = 0;
        std::size_t item_id = 0;
    };

    hft::disruptor::RingBuffer<MpItem, kCap> ring;
    hft::disruptor::MultiProducerSequencer<kCap, hft::disruptor::YieldWaitStrategy> seq;
    hft::disruptor::SequenceBarrier<decltype(seq)> barrier(seq);

    std::vector<std::uint8_t> seen(kTotal, 0);
    std::size_t received = 0;
    bool no_duplicates = true;

    auto handler = [&](const MpItem& item, std::int64_t /*s*/, bool /*eob*/) {
        const std::size_t flat_idx = item.producer_id * kPerProducer + item.item_id;
        if (flat_idx >= kTotal || seen[flat_idx] != 0) {
            no_duplicates = false;
        } else {
            seen[flat_idx] = 1;
        }
        ++received;
    };

    hft::disruptor::BatchEventProcessor<MpItem, kCap, decltype(seq), decltype(handler)>
        proc(ring, barrier, handler);
    seq.add_gating_sequence(&proc.sequence());

    std::thread consumer([&]() { proc.run(); });
    std::vector<std::thread> producers;
    for (std::size_t p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p]() {
            for (std::size_t k = 0; k < kPerProducer; ++k) {
                const std::int64_t s = seq.next();
                ring.get(s) = MpItem{p, k};
                seq.publish(s);
            }
        });
    }
    for (auto& pt : producers) pt.join();

    while (proc.sequence().get_acquire() < static_cast<std::int64_t>(kTotal - 1)) {
        hft::disruptor::cpu_relax();
    }
    proc.halt();
    seq.wait_strategy().signal_all_when_blocking();
    consumer.join();

    check(no_duplicates, "Disruptor MPSC no duplicate or corrupted items");
    check(received == kTotal, "Disruptor MPSC received all 20,000 events");
}

void test_dependency_barrier_pipeline() {
    constexpr std::size_t kCap = 128;
    constexpr std::size_t kEvents = 4000;

    hft::disruptor::RingBuffer<std::int64_t, kCap> ring;
    hft::disruptor::SingleProducerSequencer<kCap, hft::disruptor::BusySpinWaitStrategy> seq;
    hft::disruptor::SequenceBarrier<decltype(seq)> stage1_barrier(seq);

    std::atomic<std::int64_t> stage1_last{-1};
    bool dependency_respected = true;

    auto stage1_handler = [&](const std::int64_t& val, std::int64_t s, bool /*eob*/) {
        stage1_last.store(s, std::memory_order_release);
        ring.get(s) = val * 2;
    };
    hft::disruptor::BatchEventProcessor<std::int64_t, kCap, decltype(seq),
                                        decltype(stage1_handler)>
        stage1_proc(ring, stage1_barrier, stage1_handler);

    // Stage 2 depends on Stage 1's sequence!
    hft::disruptor::SequenceBarrier<decltype(seq)> stage2_barrier(
        seq, {&stage1_proc.sequence()});

    std::int64_t stage2_sum = 0;
    auto stage2_handler = [&](const std::int64_t& val, std::int64_t s, bool /*eob*/) {
        if (stage1_last.load(std::memory_order_acquire) < s) {
            dependency_respected = false;
        }
        stage2_sum += val;
    };
    hft::disruptor::BatchEventProcessor<std::int64_t, kCap, decltype(seq),
                                        decltype(stage2_handler)>
        stage2_proc(ring, stage2_barrier, stage2_handler);

    // Only the leaf consumer gates the producer.
    seq.add_gating_sequence(&stage2_proc.sequence());

    std::thread t1([&]() { stage1_proc.run(); });
    std::thread t2([&]() { stage2_proc.run(); });

    for (std::size_t i = 0; i < kEvents; ++i) {
        const std::int64_t s = seq.next();
        ring.get(s) = static_cast<std::int64_t>(i);
        seq.publish(s);
    }

    while (stage2_proc.sequence().get_acquire() < static_cast<std::int64_t>(kEvents - 1)) {
        hft::disruptor::cpu_relax();
    }
    stage1_proc.halt();
    stage2_proc.halt();
    t1.join();
    t2.join();

    const std::int64_t expected_sum =
        static_cast<std::int64_t>(kEvents) * static_cast<std::int64_t>(kEvents - 1);
    check(dependency_respected, "Disruptor SequenceBarrier Stage2 never overtook Stage1");
    check(stage2_sum == expected_sum, "Disruptor 2-stage dependency pipeline sum matches");
}

void test_cointegration() {
    const auto coint_pair = hft::strategy::generate_cointegrated_pair(1260, 42ULL);
    const auto ols = hft::strategy::fit_ols(coint_pair.asset1_prices, coint_pair.asset2_prices);
    const auto adf = hft::strategy::adf_test(ols.residuals, 1);

    check(std::abs(ols.beta - 1.0) < 0.25, "OLS beta near 1.0 on cointegrated pair");
    check(adf.cointegrated_5pct, "Engle-Granger ADF detects cointegration at 5%");

    // Two independent random walks should generally not be cointegrated.
    std::mt19937_64 rng(999);
    std::normal_distribution<double> step(0.0, 1.0);
    std::vector<double> rw1(1000), rw2(1000);
    double p1 = 100.0, p2 = 50.0;
    for (std::size_t i = 0; i < 1000; ++i) {
        p1 += step(rng);
        p2 += step(rng);
        rw1[i] = p1;
        rw2[i] = p2;
    }
    const auto ols_rw = hft::strategy::fit_ols(rw1, rw2);
    const auto adf_rw = hft::strategy::adf_test(ols_rw.residuals, 1);
    check(!adf_rw.cointegrated_5pct, "Independent random walks reject false cointegration");
}

void test_pairs_variants_equivalence() {
    const auto series = hft::strategy::generate_cointegrated_pair(1260, 20230911ULL);
    for (std::size_t win : {std::size_t{20}, std::size_t{21}}) {
        hft::strategy::PairsStrategyConfig cfg;
        cfg.window_size = win;
        const auto b = hft::strategy::run_pairs_baseline(series, cfg);
        const auto inl = hft::strategy::run_pairs_inlined(series, cfg);
        const auto simd = hft::strategy::run_pairs_simd(series, cfg);
        const auto fix = hft::strategy::run_pairs_fixed_array(series, cfg);
        const auto comb = hft::strategy::run_pairs_combined_optimised(series, cfg);

        const std::string tag = " (window=" + std::to_string(win) + ")";
        check(b.closed_trades > 10, "Pairs trading generated trades" + tag);
        check(b.sharpe_ratio > 0.5, "Pairs trading Sharpe ratio positive & non-zero" + tag);
        check(b.closed_trades == inl.closed_trades && b.closed_trades == simd.closed_trades &&
                  b.closed_trades == fix.closed_trades && b.closed_trades == comb.closed_trades,
              "All 5 pairs variants produce identical trade counts" + tag);
        check(std::abs(b.final_equity - simd.final_equity) < 1e-4,
              "Baseline vs SIMD final equity equivalence" + tag);
        check(std::abs(b.final_equity - fix.final_equity) < 1e-4,
              "Baseline vs FixedArray final equity equivalence" + tag);
        check(std::abs(b.final_equity - comb.final_equity) < 1e-4,
              "Baseline vs Combined final equity equivalence" + tag);
        check(std::abs(b.checksum - comb.checksum) < 1e-6,
              "Baseline vs Combined Z-score checksum equivalence" + tag);
    }
}

void test_integrated_pipeline_and_oms_risk() {
    const auto series = hft::strategy::generate_cointegrated_pair(600, 777ULL);
    hft::strategy::PairsStrategyConfig cfg;
    cfg.window_size = 20;

    const auto warm =
        hft::oms::run_integrated_trading_pipeline<hft::disruptor::BusySpinWaitStrategy>(
            series, cfg, true);
    const auto cold =
        hft::oms::run_integrated_trading_pipeline<hft::disruptor::BusySpinWaitStrategy>(
            series, cfg, false);

    check(warm.ticks_processed == series.asset1_prices.size(),
          "Warm pipeline processed all ticks");
    check(cold.ticks_processed == series.asset1_prices.size(),
          "Cold pipeline processed all ticks");
    check(warm.oms.orders_released == cold.oms.orders_released,
          "Warm and Cold pipelines release identical order counts");
    check(std::abs(warm.oms.final_equity - cold.oms.final_equity) < 1e-6,
          "Warm and Cold pipelines achieve identical OMS equity");
    check(warm.oms.warmups_processed > 0, "Warm pipeline executed cache-warming heartbeats");
    check(cold.oms.warmups_processed == 0, "Cold pipeline emitted zero warmup heartbeats");

    // Verify OMS slowpath risk guard rejects bad prices / extreme Z-scores.
    hft::oms::OrderManagementSystem oms;
    hft::oms::OrderEvent bad_ev;
    bad_ev.order_id = 1;
    bad_ev.price1 = -5.0;  // Invalid negative price
    bad_ev.price2 = 50.0;
    bad_ev.z_score = 40.0;  // Extreme Z-score
    bad_ev.action = hft::oms::OrderAction::ReleaseToExchange;
    oms.on_order_event(bad_ev);
    const auto m = oms.metrics();
    check(m.risk_rejections == 1 && m.orders_released == 0,
          "OMS slowpath rejects invalid risk event");
}

}  // namespace

int main() {
    test_paired_t_test();
    test_single_producer_wraparound<hft::disruptor::BusySpinWaitStrategy>("BusySpin");
    test_single_producer_wraparound<hft::disruptor::YieldWaitStrategy>("Yield");
    test_single_producer_wraparound<hft::disruptor::SleepingWaitStrategy>("Sleeping");
    test_single_producer_wraparound<hft::disruptor::BlockingWaitStrategy>("Blocking");
    test_multi_producer_disruptor();
    test_dependency_barrier_pipeline();
    test_cointegration();
    test_pairs_variants_equivalence();
    test_integrated_pipeline_and_oms_risk();

    if (g_failures == 0) {
        std::cout << "[PASS] All HFT unit and integration tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " test check(s) failed.\n";
    return 1;
}
