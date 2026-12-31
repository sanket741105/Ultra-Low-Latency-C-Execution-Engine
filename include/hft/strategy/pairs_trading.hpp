#pragma once

#include "hft/benchmark/profiler.hpp"
#include "hft/strategy/cointegration.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <immintrin.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hft::strategy {

#if defined(__GNUC__) || defined(__clang__)
#define HFT_STRAT_NOINLINE [[gnu::noinline]]
#define HFT_STRAT_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define HFT_STRAT_NOINLINE
#define HFT_STRAT_ALWAYS_INLINE inline
#endif

struct PairPriceSeries {
    std::string asset1_name = "GS";
    std::string asset2_name = "MS";
    std::vector<double> asset1_prices;
    std::vector<double> asset2_prices;
};

struct PairsStrategyConfig {
    std::size_t window_size = 20;     // Multiple of 4 aligns cleanly with AVX2
    double entry_z = 1.0;             // Section 4.3: |Z| > 1.0 opens position
    double exit_z = 0.8;              // Section 4.3: |Z| < 0.8 closes position
    double hedge_ratio = 1.0;         // 1.0 for raw spread (Sec 4.3), or OLS beta
    double initial_capital = 1'000'000.0;
};

enum class PositionState : std::int8_t {
    Flat = 0,
    LongSpread = 1,   // Long Asset1, Short Asset2
    ShortSpread = -1  // Short Asset1, Long Asset2
};

struct BacktestSummary {
    double initial_capital = 1'000'000.0;
    double final_equity = 1'000'000.0;
    double total_return_pct = 0.0;
    double sharpe_ratio = 0.0;
    double max_drawdown_pct = 0.0;
    double win_rate_pct = 0.0;
    std::size_t closed_trades = 0;
    std::size_t signals_long = 0;
    std::size_t signals_short = 0;
    std::size_t signals_close = 0;
    double checksum = 0.0;  // Sum of Z-scores to verify bit-exact/near-exact equivalence
};

/// Generates a synthetic cointegrated pair (e.g. GS & MS over 5 years = 1260 days)
/// with a common stochastic trend + mean-reverting Ornstein-Uhlenbeck spread.
[[nodiscard]] inline PairPriceSeries generate_cointegrated_pair(
    std::size_t num_points = 1260,
    std::uint64_t seed = 20230911ULL) {
    PairPriceSeries series;
    series.asset1_prices.reserve(num_points);
    series.asset2_prices.reserve(num_points);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> shock_x(0.03, 1.05);
    std::normal_distribution<double> shock_ou(0.0, 4.2);

    double x = 45.0;      // MS-like baseline price
    double spread = 155.0;
    constexpr double kMeanSpread = 158.0;
    constexpr double kTheta = 0.92;  // Mean reversion speed

    for (std::size_t i = 0; i < num_points; ++i) {
        x = std::max(15.0, x + shock_x(rng));
        spread = kMeanSpread + kTheta * (spread - kMeanSpread) + 0.55 * shock_ou(rng);
        const double y = 1.0 * x + spread;  // Cointegrated with gamma = 1.0
        series.asset1_prices.push_back(y);
        series.asset2_prices.push_back(x);
    }
    return series;
}

/// Loads a CSV file with 2 or 3 columns: `asset1,asset2` or `date,asset1,asset2`.
[[nodiscard]] inline PairPriceSeries load_pair_csv(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open CSV file: " + path);
    }
    PairPriceSeries series;
    std::string line;
    bool first_line = true;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string item;
        while (std::getline(ss, item, ',')) {
            cols.push_back(item);
        }
        if (cols.size() < 2) continue;

        const std::size_t idx1 = (cols.size() >= 3) ? 1 : 0;
        const std::size_t idx2 = (cols.size() >= 3) ? 2 : 1;
        try {
            const double p1 = std::stod(cols[idx1]);
            const double p2 = std::stod(cols[idx2]);
            series.asset1_prices.push_back(p1);
            series.asset2_prices.push_back(p2);
            first_line = false;
        } catch (...) {
            if (first_line) {
                series.asset1_name = cols[idx1];
                series.asset2_name = cols[idx2];
                first_line = false;
                continue;
            }
            throw std::runtime_error("Malformed numeric row in CSV: " + line);
        }
    }
    if (series.asset1_prices.size() < 32) {
        throw std::runtime_error("CSV must contain at least 32 valid price rows");
    }
    return series;
}

namespace detail {

HFT_STRAT_NOINLINE inline double calc_mean_noinline(const std::vector<double>& v) noexcept {
    double sum = 0.0;
    for (double x : v) sum += x;
    return sum / static_cast<double>(v.size());
}

HFT_STRAT_NOINLINE inline double calc_stddev_noinline(
    const std::vector<double>& v, double mean) noexcept {
    double sq_sum = 0.0;
    for (double x : v) sq_sum += x * x;
    const double var = std::max(0.0, sq_sum / static_cast<double>(v.size()) - mean * mean);
    return std::sqrt(var);
}

HFT_STRAT_ALWAYS_INLINE double calc_mean_inline(const std::vector<double>& v) noexcept {
    double sum = 0.0;
    for (double x : v) sum += x;
    return sum / static_cast<double>(v.size());
}

HFT_STRAT_ALWAYS_INLINE double calc_stddev_inline(
    const std::vector<double>& v, double mean) noexcept {
    double sq_sum = 0.0;
    for (double x : v) sq_sum += x * x;
    const double var = std::max(0.0, sq_sum / static_cast<double>(v.size()) - mean * mean);
    return std::sqrt(var);
}

/// Listing 7 (p. 30): AVX2 vectorized sum & sum-of-squares with horizontal reduction + tail loop.
HFT_STRAT_ALWAYS_INLINE void calc_mean_stddev_avx2(
    const double* data, std::size_t n, double& mean_out, double& stddev_out) noexcept {
    __m256d sum_vec = _mm256_setzero_pd();
    __m256d sq_sum_vec = _mm256_setzero_pd();

    std::size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const __m256d spread_vec = _mm256_loadu_pd(&data[j]);
        sum_vec = _mm256_add_pd(sum_vec, spread_vec);
        sq_sum_vec = _mm256_fmadd_pd(spread_vec, spread_vec, sq_sum_vec);
    }

    const __m256d temp1 = _mm256_hadd_pd(sum_vec, sum_vec);
    const __m256d sum_total = _mm256_add_pd(temp1, _mm256_permute2f128_pd(temp1, temp1, 0x1));

    const __m256d temp2 = _mm256_hadd_pd(sq_sum_vec, sq_sum_vec);
    const __m256d sq_total = _mm256_add_pd(temp2, _mm256_permute2f128_pd(temp2, temp2, 0x1));

    double sum = _mm_cvtsd_f64(_mm256_castpd256_pd128(sum_total));
    double sq_sum = _mm_cvtsd_f64(_mm256_castpd256_pd128(sq_total));

    for (; j < n; ++j) {
        const double x = data[j];
        sum += x;
        sq_sum += x * x;
    }

    const double n_d = static_cast<double>(n);
    mean_out = sum / n_d;
    const double var = std::max(0.0, sq_sum / n_d - mean_out * mean_out);
    stddev_out = std::sqrt(var);
}

class PortfolioTracker {
public:
    explicit PortfolioTracker(const PairsStrategyConfig& cfg)
        : cfg_(cfg),
          equity_(cfg.initial_capital),
          prev_mtm_equity_(cfg.initial_capital),
          peak_equity_(cfg.initial_capital) {
        daily_returns_.reserve(2048);
    }

    HFT_STRAT_ALWAYS_INLINE void on_tick(double p1, double p2, double z_score) {
        checksum_ += z_score;

        if (pos_ == PositionState::Flat) {
            if (z_score > cfg_.entry_z) {
                open_position(PositionState::ShortSpread, p1, p2);
                ++signals_short_;
            } else if (z_score < -cfg_.entry_z) {
                open_position(PositionState::LongSpread, p1, p2);
                ++signals_long_;
            }
        } else {
            if (std::abs(z_score) < cfg_.exit_z) {
                close_position(p1, p2);
                ++signals_close_;
            }
        }

        const double cur_mtm = current_mtm_equity(p1, p2);
        if (prev_mtm_equity_ > 0.0) {
            daily_returns_.push_back((cur_mtm - prev_mtm_equity_) / prev_mtm_equity_);
        }
        prev_mtm_equity_ = cur_mtm;
        peak_equity_ = std::max(peak_equity_, cur_mtm);
        const double dd = (peak_equity_ > 0.0) ? ((peak_equity_ - cur_mtm) / peak_equity_) : 0.0;
        max_drawdown_ = std::max(max_drawdown_, dd);
    }

    [[nodiscard]] BacktestSummary finalize(double last_p1, double last_p2) {
        if (pos_ != PositionState::Flat) {
            close_position(last_p1, last_p2);
        }
        BacktestSummary out;
        out.initial_capital = cfg_.initial_capital;
        out.final_equity = equity_;
        out.total_return_pct = ((equity_ - cfg_.initial_capital) / cfg_.initial_capital) * 100.0;
        out.max_drawdown_pct = max_drawdown_ * 100.0;
        out.closed_trades = closed_trades_;
        out.win_rate_pct = (closed_trades_ > 0)
                               ? (static_cast<double>(winning_trades_) /
                                  static_cast<double>(closed_trades_)) *
                                     100.0
                               : 0.0;
        out.signals_long = signals_long_;
        out.signals_short = signals_short_;
        out.signals_close = signals_close_;
        out.checksum = checksum_;

        if (daily_returns_.size() > 1) {
            double sum = 0.0;
            for (double r : daily_returns_) sum += r;
            const double mean_r = sum / static_cast<double>(daily_returns_.size());
            double sq = 0.0;
            for (double r : daily_returns_) {
                const double d = r - mean_r;
                sq += d * d;
            }
            const double std_r =
                std::sqrt(sq / static_cast<double>(daily_returns_.size() - 1));
            out.sharpe_ratio = (std_r > 1e-12) ? ((mean_r / std_r) * std::sqrt(252.0)) : 0.0;
        }
        return out;
    }

private:
    HFT_STRAT_ALWAYS_INLINE double current_mtm_equity(double p1, double p2) const noexcept {
        if (pos_ == PositionState::Flat) return equity_;
        const double dir = (pos_ == PositionState::LongSpread) ? 1.0 : -1.0;
        const double pnl1 = dir * qty1_ * (p1 - entry_p1_);
        const double pnl2 = -dir * qty2_ * (p2 - entry_p2_);
        return equity_ + pnl1 + pnl2;
    }

    HFT_STRAT_ALWAYS_INLINE void open_position(
        PositionState dir, double p1, double p2) noexcept {
        pos_ = dir;
        entry_p1_ = p1;
        entry_p2_ = p2;
        const double leg_notional = 0.5 * equity_;
        qty1_ = leg_notional / p1;
        qty2_ = (leg_notional * cfg_.hedge_ratio) / p2;
    }

    HFT_STRAT_ALWAYS_INLINE void close_position(double p1, double p2) noexcept {
        const double dir = (pos_ == PositionState::LongSpread) ? 1.0 : -1.0;
        const double trade_pnl =
            dir * qty1_ * (p1 - entry_p1_) - dir * qty2_ * (p2 - entry_p2_);
        equity_ += trade_pnl;
        if (trade_pnl > 0.0) ++winning_trades_;
        ++closed_trades_;
        pos_ = PositionState::Flat;
        qty1_ = 0.0;
        qty2_ = 0.0;
    }

    PairsStrategyConfig cfg_;
    PositionState pos_ = PositionState::Flat;
    double equity_ = 0.0;
    double prev_mtm_equity_ = 0.0;
    double peak_equity_ = 0.0;
    double max_drawdown_ = 0.0;
    double entry_p1_ = 0.0;
    double entry_p2_ = 0.0;
    double qty1_ = 0.0;
    double qty2_ = 0.0;
    std::size_t closed_trades_ = 0;
    std::size_t winning_trades_ = 0;
    std::size_t signals_long_ = 0;
    std::size_t signals_short_ = 0;
    std::size_t signals_close_ = 0;
    double checksum_ = 0.0;
    std::vector<double> daily_returns_;
};

}  // namespace detail

// ============================================================================
// Variant 1: Baseline (Dynamic vector allocation + non-inlined scalar loops)
// ============================================================================
[[nodiscard]] inline BacktestSummary run_pairs_baseline(
    const PairPriceSeries& series, const PairsStrategyConfig& cfg) {
    const std::size_t n = cfg.window_size;
    const std::size_t total = series.asset1_prices.size();
    detail::PortfolioTracker tracker(cfg);

    for (std::size_t i = n; i < total; ++i) {
        std::vector<double> window;
        window.reserve(n);
        for (std::size_t j = i - n; j < i; ++j) {
            window.push_back(series.asset1_prices[j] - cfg.hedge_ratio * series.asset2_prices[j]);
        }
        const double mean = detail::calc_mean_noinline(window);
        const double stddev = detail::calc_stddev_noinline(window, mean);
        const double p1 = series.asset1_prices[i];
        const double p2 = series.asset2_prices[i];
        const double current_spread = p1 - cfg.hedge_ratio * p2;
        const double z = (stddev > 1e-12) ? ((current_spread - mean) / stddev) : 0.0;
        tracker.on_tick(p1, p2, z);
    }
    return tracker.finalize(series.asset1_prices.back(), series.asset2_prices.back());
}

// ============================================================================
// Variant 2: Inlined Helpers (reusing vector capacity, isolating inlining gain)
// ============================================================================
[[nodiscard]] inline BacktestSummary run_pairs_inlined(
    const PairPriceSeries& series, const PairsStrategyConfig& cfg) {
    const std::size_t n = cfg.window_size;
    const std::size_t total = series.asset1_prices.size();
    detail::PortfolioTracker tracker(cfg);
    std::vector<double> window(n);

    for (std::size_t i = n; i < total; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t j = i - n + k;
            window[k] = series.asset1_prices[j] - cfg.hedge_ratio * series.asset2_prices[j];
        }
        const double mean = detail::calc_mean_inline(window);
        const double stddev = detail::calc_stddev_inline(window, mean);
        const double p1 = series.asset1_prices[i];
        const double p2 = series.asset2_prices[i];
        const double current_spread = p1 - cfg.hedge_ratio * p2;
        const double z = (stddev > 1e-12) ? ((current_spread - mean) / stddev) : 0.0;
        tracker.on_tick(p1, p2, z);
    }
    return tracker.finalize(series.asset1_prices.back(), series.asset2_prices.back());
}

// ============================================================================
// Variant 3: AVX2 SIMD + Loop Unrolling (reusing vector buffer, isolating SIMD)
// ============================================================================
[[nodiscard]] inline BacktestSummary run_pairs_simd(
    const PairPriceSeries& series, const PairsStrategyConfig& cfg) {
    const std::size_t n = cfg.window_size;
    const std::size_t total = series.asset1_prices.size();
    detail::PortfolioTracker tracker(cfg);
    std::vector<double> window(n);

    for (std::size_t i = n; i < total; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t j = i - n + k;
            window[k] = series.asset1_prices[j] - cfg.hedge_ratio * series.asset2_prices[j];
        }
        double mean = 0.0;
        double stddev = 0.0;
        detail::calc_mean_stddev_avx2(window.data(), n, mean, stddev);
        const double p1 = series.asset1_prices[i];
        const double p2 = series.asset2_prices[i];
        const double current_spread = p1 - cfg.hedge_ratio * p2;
        const double z = (stddev > 1e-12) ? ((current_spread - mean) / stddev) : 0.0;
        tracker.on_tick(p1, p2, z);
    }
    return tracker.finalize(series.asset1_prices.back(), series.asset2_prices.back());
}

// ============================================================================
// Variant 4: Fixed-Size Stack Array (Zero Heap Allocation, Rolling Index)
// ============================================================================
template <std::size_t MaxWindow = 256>
[[nodiscard]] inline BacktestSummary run_pairs_fixed_array(
    const PairPriceSeries& series, const PairsStrategyConfig& cfg) {
    const std::size_t n = cfg.window_size;
    if (n > MaxWindow) {
        throw std::invalid_argument("window_size exceeds MaxWindow");
    }
    const std::size_t total = series.asset1_prices.size();
    detail::PortfolioTracker tracker(cfg);

    alignas(32) std::array<double, MaxWindow> spread_buf{};
    for (std::size_t j = 0; j < n; ++j) {
        spread_buf[j] = series.asset1_prices[j] - cfg.hedge_ratio * series.asset2_prices[j];
    }

    std::size_t write_idx = 0;
    for (std::size_t i = n; i < total; ++i) {
        double sum = 0.0;
        double sq_sum = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            const double x = spread_buf[j];
            sum += x;
            sq_sum += x * x;
        }
        const double n_d = static_cast<double>(n);
        const double mean = sum / n_d;
        const double stddev = std::sqrt(std::max(0.0, sq_sum / n_d - mean * mean));

        const double p1 = series.asset1_prices[i];
        const double p2 = series.asset2_prices[i];
        const double current_spread = p1 - cfg.hedge_ratio * p2;
        const double z = (stddev > 1e-12) ? ((current_spread - mean) / stddev) : 0.0;
        tracker.on_tick(p1, p2, z);

        spread_buf[write_idx] = current_spread;
        write_idx = (write_idx + 1 == n) ? 0 : write_idx + 1;
    }
    return tracker.finalize(series.asset1_prices.back(), series.asset2_prices.back());
}

// ============================================================================
// Variant 5: Combined Optimised (Fixed Aligned Buffer + AVX2 + Inlining + Branchless)
// ============================================================================
template <std::size_t MaxWindow = 256>
[[nodiscard]] inline BacktestSummary run_pairs_combined_optimised(
    const PairPriceSeries& series, const PairsStrategyConfig& cfg) {
    const std::size_t n = cfg.window_size;
    if (n > MaxWindow) {
        throw std::invalid_argument("window_size exceeds MaxWindow");
    }
    const std::size_t total = series.asset1_prices.size();
    detail::PortfolioTracker tracker(cfg);

    alignas(32) std::array<double, MaxWindow> spread_buf{};
    for (std::size_t j = 0; j < n; ++j) {
        spread_buf[j] = series.asset1_prices[j] - cfg.hedge_ratio * series.asset2_prices[j];
    }

    const double* __restrict p1_ptr = series.asset1_prices.data();
    const double* __restrict p2_ptr = series.asset2_prices.data();
    std::size_t write_idx = 0;

    for (std::size_t i = n; i < total; ++i) {
        double mean = 0.0;
        double stddev = 0.0;
        detail::calc_mean_stddev_avx2(spread_buf.data(), n, mean, stddev);

        const double p1 = p1_ptr[i];
        const double p2 = p2_ptr[i];
        const double current_spread = p1 - cfg.hedge_ratio * p2;
        double z = 0.0;
        if (stddev > 1e-12) [[likely]] {
            z = (current_spread - mean) / stddev;
        }
        tracker.on_tick(p1, p2, z);

        spread_buf[write_idx] = current_spread;
        write_idx = (write_idx + 1 == n) ? 0 : write_idx + 1;
    }
    return tracker.finalize(series.asset1_prices.back(), series.asset2_prices.back());
}

inline void print_pairs_trading_benchmarks(
    const PairPriceSeries& series,
    const PairsStrategyConfig& cfg,
    std::size_t trials = 20) {
    std::cout << "\n=== [3] STATISTICAL ARBITRAGE PAIRS TRADING (Section 4 & 6.2) ===\n";

    // Cointegration Check (Section 4.2)
    const auto ols = fit_ols(series.asset1_prices, series.asset2_prices);
    const auto adf = adf_test(ols.residuals, 1);
    std::cout << "Pair: " << series.asset1_name << " vs " << series.asset2_name
              << " | Samples: " << series.asset1_prices.size()
              << " | Window: " << cfg.window_size << '\n';
    std::cout << std::fixed << std::setprecision(4)
              << "Engle-Granger Cointegration -> OLS beta=" << ols.beta
              << ", R^2=" << ols.r_squared
              << ", ADF t-stat=" << adf.t_statistic
              << " (5% crit=" << adf.critical_5pct << ") => "
              << (adf.cointegrated_5pct ? "COINTEGRATED" : "NOT COINTEGRATED") << "\n\n";

    std::vector<double> s_base, s_inline, s_simd, s_fixed, s_comb;
    BacktestSummary summary;

    const auto b_base = bench::run_benchmark(
        "1. Baseline (No Optimisations)", 3, trials, 1,
        [&]() {
            summary = run_pairs_baseline(series, cfg);
            bench::do_not_optimize(summary.final_equity);
        },
        &s_base);

    const auto b_inline = bench::run_benchmark(
        "2. Inlining Only", 3, trials, 1,
        [&]() {
            auto r = run_pairs_inlined(series, cfg);
            bench::do_not_optimize(r.final_equity);
        },
        &s_inline);

    const auto b_simd = bench::run_benchmark(
        "3. AVX2 SIMD + Unrolling", 3, trials, 1,
        [&]() {
            auto r = run_pairs_simd(series, cfg);
            bench::do_not_optimize(r.final_equity);
        },
        &s_simd);

    const auto b_fixed = bench::run_benchmark(
        "4. Fixed Array (Zero Alloc)", 3, trials, 1,
        [&]() {
            auto r = run_pairs_fixed_array(series, cfg);
            bench::do_not_optimize(r.final_equity);
        },
        &s_fixed);

    const auto b_comb = bench::run_benchmark(
        "5. Combined Optimised", 3, trials, 1,
        [&]() {
            auto r = run_pairs_combined_optimised(series, cfg);
            bench::do_not_optimize(r.final_equity);
        },
        &s_comb);

    bench::print_comparison_header();
    bench::print_comparison_row(b_base, s_base, b_inline, s_inline, true);
    bench::print_comparison_row(b_base, s_base, b_simd, s_simd, false);
    bench::print_comparison_row(b_base, s_base, b_fixed, s_fixed, false);
    bench::print_comparison_row(b_base, s_base, b_comb, s_comb, false);

    std::cout << std::fixed << std::setprecision(2)
              << "\nBacktest Outcome -> Initial: $" << summary.initial_capital
              << " | Final Equity: $" << summary.final_equity
              << " (" << summary.total_return_pct << "%)"
              << " | Sharpe: " << summary.sharpe_ratio
              << " | MaxDD: " << summary.max_drawdown_pct << "%"
              << " | Closed Trades: " << summary.closed_trades
              << " (WinRate: " << summary.win_rate_pct << "%)\n";
}

}  // namespace hft::strategy
