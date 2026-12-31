#pragma once

#include "hft/benchmark/profiler.hpp"
#include "hft/strategy/pairs_trading.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace hft::oms {

#if defined(__GNUC__) || defined(__clang__)
#define HFT_OMS_NOINLINE [[gnu::noinline]]
#define HFT_OMS_COLD [[gnu::cold]]
#else
#define HFT_OMS_NOINLINE
#define HFT_OMS_COLD
#endif

enum class OrderSide : std::uint8_t {
    None = 0,
    LongPair = 1,
    ShortPair = 2,
    ClosePair = 3
};

enum class OrderAction : std::uint8_t {
    HeartbeatWarmup = 0,  // Figure 5: keeps OMS hot-path I-cache/D-cache warm without releasing order
    ReleaseToExchange = 1
};

enum ErrorFlag : std::uint32_t {
    kErrNone = 0U,
    kErrInvalidPrice = 1U << 0,
    kErrExtremeZScore = 1U << 1,
    kErrInvalidState = 1U << 2
};

/// Cache-line aligned market tick passed from Market Data Feed -> Strategy.
struct alignas(64) MarketTickEvent {
    std::int64_t tick_id = 0;
    std::uint64_t ingest_ns = 0;
    double asset1_price = 0.0;
    double asset2_price = 0.0;
    std::uint8_t is_last = 0;
};

/// Cache-line aligned order event passed from Strategy -> OMS Execution Engine.
struct alignas(64) OrderEvent {
    std::int64_t order_id = 0;
    std::int64_t tick_id = 0;
    std::uint64_t ingest_ns = 0;
    std::uint64_t signal_ns = 0;
    double price1 = 0.0;
    double price2 = 0.0;
    double z_score = 0.0;
    OrderSide side = OrderSide::None;
    OrderAction action = OrderAction::HeartbeatWarmup;
    std::uint32_t error_flags = kErrNone;
};

struct RiskConfig {
    double min_price = 1e-3;
    double max_price = 1e6;
    double max_abs_z = 25.0;
    double initial_capital = 1'000'000.0;
    double hedge_ratio = 1.0;
};

struct OmsMetrics {
    std::size_t orders_released = 0;
    std::size_t warmups_processed = 0;
    std::size_t risk_rejections = 0;
    double final_equity = 0.0;
    bench::BenchmarkStats tick_to_trade_latency;
};

/// Order Management System with branch-reduced risk checks, slowpath separation,
/// and cache-warmed execution path (Section 3.1 Figure 5 & Section 7).
class OrderManagementSystem {
public:
    explicit OrderManagementSystem(const RiskConfig& cfg = {})
        : cfg_(cfg), equity_(cfg.initial_capital) {
        order_latencies_ns_.reserve(4096);
    }

    inline void on_order_event(const OrderEvent& ev) noexcept {
        // Branch reduction: collapse multiple risk predicates into a single bitmask.
        std::uint32_t flags = ev.error_flags;
        if (ev.price1 <= cfg_.min_price || ev.price1 >= cfg_.max_price ||
            ev.price2 <= cfg_.min_price || ev.price2 >= cfg_.max_price) [[unlikely]] {
            flags |= kErrInvalidPrice;
        }
        if (std::abs(ev.z_score) > cfg_.max_abs_z) [[unlikely]] {
            flags |= kErrExtremeZScore;
        }

        if (flags != kErrNone) [[unlikely]] {
            handle_risk_rejection_slowpath(flags, ev);
            return;
        }

        // Always touch OMS portfolio state so D-cache & I-cache stay warm (Figure 5).
        const double leg_notional = 0.5 * equity_;
        const double candidate_qty1 = leg_notional / ev.price1;
        const double candidate_qty2 = (leg_notional * cfg_.hedge_ratio) / ev.price2;
        bench::do_not_optimize(candidate_qty1);
        bench::do_not_optimize(candidate_qty2);

        if (ev.action == OrderAction::HeartbeatWarmup) {
            ++warmups_processed_;
            return;
        }

        // Execute order state transition.
        if (ev.side == OrderSide::LongPair || ev.side == OrderSide::ShortPair) {
            pos_ = (ev.side == OrderSide::LongPair) ? strategy::PositionState::LongSpread
                                                    : strategy::PositionState::ShortSpread;
            entry_p1_ = ev.price1;
            entry_p2_ = ev.price2;
            qty1_ = candidate_qty1;
            qty2_ = candidate_qty2;
        } else if (ev.side == OrderSide::ClosePair && pos_ != strategy::PositionState::Flat) {
            const double dir = (pos_ == strategy::PositionState::LongSpread) ? 1.0 : -1.0;
            const double trade_pnl =
                dir * qty1_ * (ev.price1 - entry_p1_) - dir * qty2_ * (ev.price2 - entry_p2_);
            equity_ += trade_pnl;
            pos_ = strategy::PositionState::Flat;
            qty1_ = 0.0;
            qty2_ = 0.0;
        }

        ++orders_released_;
        const auto now_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        if (now_ns >= ev.ingest_ns && ev.ingest_ns > 0) {
            order_latencies_ns_.push_back(static_cast<double>(now_ns - ev.ingest_ns));
        }
    }

    [[nodiscard]] OmsMetrics metrics() const {
        OmsMetrics m;
        m.orders_released = orders_released_;
        m.warmups_processed = warmups_processed_;
        m.risk_rejections = risk_rejections_;
        m.final_equity = equity_;
        m.tick_to_trade_latency =
            bench::summarize_samples("OMS Tick-to-Trade", order_latencies_ns_);
        return m;
    }

private:
    HFT_OMS_NOINLINE HFT_OMS_COLD void handle_risk_rejection_slowpath(
        std::uint32_t flags, const OrderEvent& ev) noexcept {
        ++risk_rejections_;
        last_rejected_order_ = ev.order_id;
        last_reject_flags_ = flags;
        bench::do_not_optimize(last_rejected_order_);
    }

    RiskConfig cfg_;
    strategy::PositionState pos_ = strategy::PositionState::Flat;
    double equity_ = 0.0;
    double entry_p1_ = 0.0;
    double entry_p2_ = 0.0;
    double qty1_ = 0.0;
    double qty2_ = 0.0;

    std::size_t orders_released_ = 0;
    std::size_t warmups_processed_ = 0;
    std::size_t risk_rejections_ = 0;
    std::int64_t last_rejected_order_ = -1;
    std::uint32_t last_reject_flags_ = 0;
    std::vector<double> order_latencies_ns_;
};

}  // namespace hft::oms
