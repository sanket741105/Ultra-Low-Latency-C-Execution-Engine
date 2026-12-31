#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <x86intrin.h>
#endif

namespace hft::bench {

/// Prevents the compiler from optimizing away a computed value without memory barriers.
template <typename T>
inline void do_not_optimize(T const& value) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "X"(value) : "memory");
#else
    volatile T sink = value;
    (void)sink;
#endif
}

template <typename T>
inline void do_not_optimize(T& value) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+m"(value) : : "memory");
#else
    volatile T sink = value;
    (void)sink;
#endif
}

/// Full compiler read/write memory barrier.
inline void clobber_memory() noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : : "memory");
#endif
}

/// Reads the CPU Time Stamp Counter (TSC).
inline std::uint64_t rdtsc() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

/// Serializing TSC read (waits for prior instructions to retire).
inline std::uint64_t rdtscp(unsigned int& aux) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtscp(&aux);
#else
    aux = 0;
    return rdtsc();
#endif
}

struct BenchmarkStats {
    std::string name;
    std::size_t samples = 0;
    double mean_ns = 0.0;
    double stddev_ns = 0.0;
    double min_ns = 0.0;
    double p50_ns = 0.0;
    double p95_ns = 0.0;
    double p99_ns = 0.0;
    double max_ns = 0.0;
};

[[nodiscard]] inline double percentile_sorted(const std::vector<double>& sorted, double pct) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted.front();
    const double idx = (pct / 100.0) * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(idx));
    const auto hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

[[nodiscard]] inline BenchmarkStats summarize_samples(
    std::string name, std::vector<double> samples_ns) {
    BenchmarkStats stats;
    stats.name = std::move(name);
    stats.samples = samples_ns.size();
    if (samples_ns.empty()) return stats;

    const double sum = std::accumulate(samples_ns.begin(), samples_ns.end(), 0.0);
    const double n = static_cast<double>(samples_ns.size());
    stats.mean_ns = sum / n;

    double sq_diff_sum = 0.0;
    for (double x : samples_ns) {
        const double d = x - stats.mean_ns;
        sq_diff_sum += d * d;
    }
    stats.stddev_ns = (samples_ns.size() > 1)
                          ? std::sqrt(sq_diff_sum / static_cast<double>(samples_ns.size() - 1))
                          : 0.0;

    std::sort(samples_ns.begin(), samples_ns.end());
    stats.min_ns = samples_ns.front();
    stats.p50_ns = percentile_sorted(samples_ns, 50.0);
    stats.p95_ns = percentile_sorted(samples_ns, 95.0);
    stats.p99_ns = percentile_sorted(samples_ns, 99.0);
    stats.max_ns = samples_ns.back();
    return stats;
}

/// Runs `fn` for `warmup` runs then `trials` timed trials, returning per-trial nanoseconds
/// divided by `ops_per_trial` (set ops_per_trial=1 for total trial latency).
template <typename Fn>
[[nodiscard]] inline BenchmarkStats run_benchmark(
    std::string name,
    std::size_t warmup_trials,
    std::size_t measured_trials,
    std::size_t ops_per_trial,
    Fn&& fn,
    std::vector<double>* raw_samples_out = nullptr) {
    for (std::size_t i = 0; i < warmup_trials; ++i) {
        fn();
    }

    std::vector<double> samples;
    samples.reserve(measured_trials);
    const double divisor = static_cast<double>(ops_per_trial > 0 ? ops_per_trial : 1);

    for (std::size_t i = 0; i < measured_trials; ++i) {
        clobber_memory();
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        clobber_memory();
        const auto t1 = std::chrono::steady_clock::now();
        const double ns = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        samples.push_back(ns / divisor);
    }

    if (raw_samples_out != nullptr) {
        *raw_samples_out = samples;
    }
    return summarize_samples(std::move(name), std::move(samples));
}

namespace detail {

[[nodiscard]] inline double betacf(double a, double b, double x) noexcept {
    constexpr int max_iter = 200;
    constexpr double eps = 3.0e-14;
    constexpr double fpmin = 1.0e-300;

    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < fpmin) d = fpmin;
    d = 1.0 / d;
    double h = d;

    for (int m = 1; m <= max_iter; ++m) {
        const double m_d = static_cast<double>(m);
        const double m2 = 2.0 * m_d;

        double aa = m_d * (b - m_d) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c;
        if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        h *= d * c;

        aa = -(a + m_d) * (qab + m_d) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c;
        if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < eps) break;
    }
    return h;
}

[[nodiscard]] inline double regularized_incomplete_beta(double a, double b, double x) noexcept {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;

    const double bt = std::exp(
        std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
        a * std::log(x) + b * std::log(1.0 - x));

    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * betacf(a, b, x) / a;
    }
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

}  // namespace detail

struct PairedTTestResult {
    double t_statistic = 0.0;
    double p_value = 1.0;
    std::size_t df = 0;
    double mean_diff = 0.0;
    double speedup_pct = 0.0;
};

/// Computes a paired two-tailed Student's t-test (baseline vs optimised), as in Section 6.2 & 6.3.
[[nodiscard]] inline PairedTTestResult paired_t_test(
    const std::vector<double>& baseline,
    const std::vector<double>& optimised) noexcept {
    PairedTTestResult res;
    const std::size_t n = std::min(baseline.size(), optimised.size());
    if (n < 2) return res;

    double sum_diff = 0.0;
    double sum_base = 0.0;
    double sum_opt = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum_diff += (baseline[i] - optimised[i]);
        sum_base += baseline[i];
        sum_opt += optimised[i];
    }

    const double n_d = static_cast<double>(n);
    res.mean_diff = sum_diff / n_d;
    res.speedup_pct = (sum_base > 0.0) ? ((sum_base - sum_opt) / sum_base) * 100.0 : 0.0;
    res.df = n - 1;

    double sq_diff = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = (baseline[i] - optimised[i]) - res.mean_diff;
        sq_diff += d * d;
    }

    const double sd = std::sqrt(sq_diff / static_cast<double>(res.df));
    const double se = sd / std::sqrt(n_d);
    if (se <= 1e-18) {
        res.t_statistic = (res.mean_diff > 0.0) ? 1e9 : (res.mean_diff < 0.0 ? -1e9 : 0.0);
        res.p_value = (res.mean_diff == 0.0) ? 1.0 : 0.0;
        return res;
    }

    res.t_statistic = res.mean_diff / se;
    const double df_d = static_cast<double>(res.df);
    const double x = df_d / (df_d + res.t_statistic * res.t_statistic);
    res.p_value = detail::regularized_incomplete_beta(0.5 * df_d, 0.5, x);
    return res;
}

inline void print_comparison_header() {
    std::cout << std::left << std::setw(32) << "Benchmark"
              << std::right << std::setw(12) << "Mean (ns)"
              << std::setw(12) << "StdDev"
              << std::setw(12) << "P50 (ns)"
              << std::setw(12) << "P99 (ns)"
              << std::setw(12) << "Speedup"
              << std::setw(12) << "t-stat"
              << std::setw(12) << "p-value"
              << '\n'
              << std::string(116, '-') << '\n';
}

inline void print_comparison_row(
    const BenchmarkStats& baseline,
    const std::vector<double>& baseline_samples,
    const BenchmarkStats& optimised,
    const std::vector<double>& optimised_samples,
    bool print_baseline = true) {
    if (print_baseline) {
        std::cout << std::left << std::setw(32) << baseline.name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(12) << baseline.mean_ns
                  << std::setw(12) << baseline.stddev_ns
                  << std::setw(12) << baseline.p50_ns
                  << std::setw(12) << baseline.p99_ns
                  << std::setw(12) << "baseline"
                  << std::setw(12) << "-"
                  << std::setw(12) << "-"
                  << '\n';
    }

    const auto ttest = paired_t_test(baseline_samples, optimised_samples);
    std::ostringstream sp_ss;
    sp_ss << std::fixed << std::setprecision(1) << ttest.speedup_pct << "%";

    std::ostringstream p_ss;
    if (ttest.p_value < 1e-4 && ttest.p_value > 0.0) {
        p_ss << std::scientific << std::setprecision(2) << ttest.p_value;
    } else {
        p_ss << std::fixed << std::setprecision(4) << ttest.p_value;
    }

    std::cout << std::left << std::setw(32) << optimised.name
              << std::right << std::fixed << std::setprecision(2)
              << std::setw(12) << optimised.mean_ns
              << std::setw(12) << optimised.stddev_ns
              << std::setw(12) << optimised.p50_ns
              << std::setw(12) << optimised.p99_ns
              << std::setw(12) << sp_ss.str()
              << std::setw(12) << ttest.t_statistic
              << std::setw(12) << p_ss.str()
              << '\n';
}

}  // namespace hft::bench
