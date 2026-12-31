#pragma once

#include "hft/benchmark/profiler.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <immintrin.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace hft::patterns {

#if defined(__GNUC__) || defined(__clang__)
#define HFT_NOINLINE [[gnu::noinline]]
#define HFT_ALWAYS_INLINE [[gnu::always_inline]] inline
#define HFT_COLD [[gnu::cold]]
#else
#define HFT_NOINLINE
#define HFT_ALWAYS_INLINE inline
#define HFT_COLD
#endif

// ============================================================================
// 1. Compile-Time Dispatch (Virtual vs CRTP) — Section 3.1
// ============================================================================
struct VirtualSignalModel {
    virtual ~VirtualSignalModel() = default;
    [[nodiscard]] virtual double evaluate(double spread, double beta) const noexcept = 0;
};

struct VirtualMeanRevModel final : VirtualSignalModel {
    [[nodiscard]] HFT_NOINLINE double evaluate(double spread, double beta) const noexcept override {
        return spread * beta - 0.05;
    }
};

struct VirtualMomentumModel final : VirtualSignalModel {
    [[nodiscard]] HFT_NOINLINE double evaluate(double spread, double beta) const noexcept override {
        return spread * beta + 0.05;
    }
};

template <typename Derived>
struct CrtpSignalModel {
    [[nodiscard]] HFT_ALWAYS_INLINE double evaluate(double spread, double beta) const noexcept {
        return static_cast<const Derived*>(this)->evaluate_impl(spread, beta);
    }
};

struct CrtpMeanRevModel final : CrtpSignalModel<CrtpMeanRevModel> {
    [[nodiscard]] HFT_ALWAYS_INLINE double evaluate_impl(double spread, double beta) const noexcept {
        return spread * beta - 0.05;
    }
};

// Opaque factory prevents devirtualization across translation/inline boundaries.
HFT_NOINLINE inline VirtualSignalModel* make_virtual_model(int selector) {
    static VirtualMeanRevModel m1;
    static VirtualMomentumModel m2;
    return (selector & 1) == 0 ? static_cast<VirtualSignalModel*>(&m1)
                               : static_cast<VirtualSignalModel*>(&m2);
}

// ============================================================================
// 2. Constexpr vs Runtime Computation — Section 3.1
// ============================================================================
constexpr std::int64_t constexpr_factorial(int n) noexcept {
    return (n <= 1) ? 1 : static_cast<std::int64_t>(n) * constexpr_factorial(n - 1);
}

HFT_NOINLINE inline std::int64_t runtime_factorial(int n) noexcept {
    return (n <= 1) ? 1 : static_cast<std::int64_t>(n) * runtime_factorial(n - 1);
}

// ============================================================================
// 3. Inlining (NoInline vs AlwaysInline) — Section 3.1
// ============================================================================
HFT_NOINLINE inline double add_noinline(double a, double b) noexcept {
    return a + b * 0.9995;
}

HFT_ALWAYS_INLINE double add_always_inline(double a, double b) noexcept {
    return a + b * 0.9995;
}

// ============================================================================
// 4. Slowpath Removal & Branch Reduction — Section 3.2
// ============================================================================
struct OrderTelemetry {
    std::uint64_t sent_orders = 0;
    std::uint64_t error_count = 0;
    std::uint64_t last_error_code = 0;
};

HFT_NOINLINE HFT_COLD inline void handle_error_slowpath(
    std::uint32_t error_flags, OrderTelemetry& telemetry) noexcept {
    ++telemetry.error_count;
    telemetry.last_error_code = error_flags;
    bench::do_not_optimize(telemetry.last_error_code);
}

inline void execute_hotpath_fast(double price, OrderTelemetry& telemetry) noexcept {
    ++telemetry.sent_orders;
    bench::do_not_optimize(price);
}

// ============================================================================
// 5. Signed vs Unsigned Loop Overflow Handling — Section 3.3 (Figure 8)
// ============================================================================
HFT_NOINLINE inline int loop_sum_signed(int start) noexcept {
    int acc = 0;
    for (int k = start; k < start + 10; ++k) {
        acc += k;
    }
    return acc;
}

HFT_NOINLINE inline unsigned int loop_sum_unsigned(unsigned int start) noexcept {
    unsigned int acc = 0;
    for (unsigned int k = start; k < start + 10U; ++k) {
        acc += k;
    }
    return acc;
}

HFT_NOINLINE inline bool heavy_volatility_check(double v) noexcept {
    return (std::sin(v) * std::cos(v) + v) > 1.0;
}

// ============================================================================
// Pattern Benchmark Suite Runner
// ============================================================================
struct PatternComparison {
    std::string topic;
    bench::BenchmarkStats baseline;
    bench::BenchmarkStats optimised;
    std::vector<double> baseline_samples;
    std::vector<double> optimised_samples;
};

[[nodiscard]] inline std::vector<PatternComparison> run_all_pattern_benchmarks(
    std::size_t trials = 25) {
    std::vector<PatternComparison> results;
    results.reserve(13);

    // ------------------------------------------------------------------------
    // Pattern 1: Cache Warming (Cold Random vs Warm Sequential)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kSize = 1U << 17;  // 131,072 ints = 512 KB (L2/L3 boundary)
        std::vector<int> data(kSize);
        std::iota(data.begin(), data.end(), 1);
        std::vector<std::size_t> random_indices(kSize);
        std::iota(random_indices.begin(), random_indices.end(), 0);
        std::mt19937 rng(42);
        std::shuffle(random_indices.begin(), random_indices.end(), rng);

        // Cold/random access pattern defeats spatial locality & hardware prefetcher.
        std::vector<double> base_samples, opt_samples;
        auto base = bench::run_benchmark(
            "Cache: Cold Random Access", 3, trials, 1,
            [&]() {
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < kSize; ++i) {
                    sum += data[random_indices[i]];
                }
                bench::do_not_optimize(sum);
            },
            &base_samples);

        // Pre-warm cache sequentially before timed access.
        auto opt = bench::run_benchmark(
            "Cache: Warmed Sequential", 3, trials, 1,
            [&]() {
                volatile std::int64_t warm = 0;
                for (std::size_t i = 0; i < kSize; i += 16) {
                    warm += data[i];
                }
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < kSize; ++i) {
                    sum += data[i];
                }
                bench::do_not_optimize(sum);
            },
            &opt_samples);

        results.push_back({"1. Cache Warming", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 2: Compile-Time Dispatch (Virtual vs CRTP)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kIters = 10000;
        VirtualSignalModel* vmodel = make_virtual_model(0);
        CrtpMeanRevModel crtp_model;

        std::vector<double> base_samples, opt_samples;
        auto base = bench::run_benchmark(
            "Dispatch: Virtual (Runtime)", 5, trials, 1,
            [&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < kIters; ++i) {
                    acc += vmodel->evaluate(static_cast<double>(i) * 0.01, 1.05);
                }
                bench::do_not_optimize(acc);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Dispatch: CRTP (Compile-Time)", 5, trials, 1,
            [&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < kIters; ++i) {
                    acc += crtp_model.evaluate(static_cast<double>(i) * 0.01, 1.05);
                }
                bench::do_not_optimize(acc);
            },
            &opt_samples);

        results.push_back({"2. Compile-Time Dispatch", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 3: Constexpr vs Runtime Computation
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kIters = 10000;
        volatile int runtime_arg = 12;

        std::vector<double> base_samples, opt_samples;
        auto base = bench::run_benchmark(
            "Constexpr: Runtime Factorial", 5, trials, 1,
            [&]() {
                std::int64_t acc = 0;
                for (std::size_t i = 0; i < kIters; ++i) {
                    acc += runtime_factorial(runtime_arg);
                }
                bench::do_not_optimize(acc);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Constexpr: Compile-Time Fold", 5, trials, 1,
            [&]() {
                std::int64_t acc = 0;
                for (std::size_t i = 0; i < kIters; ++i) {
                    constexpr std::int64_t val = constexpr_factorial(12);
                    acc += val;
                }
                bench::do_not_optimize(acc);
            },
            &opt_samples);

        results.push_back({"3. Constexpr Evaluation", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 4: Inlining (noinline vs always_inline)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kIters = 20000;
        std::vector<double> base_samples, opt_samples;
        auto base = bench::run_benchmark(
            "Inlining: No-Inline Call", 5, trials, 1,
            [&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < kIters; ++i) {
                    acc = add_noinline(acc, static_cast<double>(i) * 0.001);
                }
                bench::do_not_optimize(acc);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Inlining: Always-Inline", 5, trials, 1,
            [&]() {
                double acc = 0.0;
                for (std::size_t i = 0; i < kIters; ++i) {
                    acc = add_always_inline(acc, static_cast<double>(i) * 0.001);
                }
                bench::do_not_optimize(acc);
            },
            &opt_samples);

        results.push_back({"4. Function Inlining", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 5: Loop Unrolling (4x Independent Accumulators)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kLen = 16384;
        std::vector<double> arr(kLen, 1.0001);
        std::vector<double> base_samples, opt_samples;

        auto base = bench::run_benchmark(
            "Loop: Standard Scalar Loop", 5, trials, 1,
            [&]() {
                double sum = 0.0;
                for (std::size_t i = 0; i < kLen; ++i) {
                    sum += arr[i];
                }
                bench::do_not_optimize(sum);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Loop: 4x Unrolled", 5, trials, 1,
            [&]() {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (std::size_t i = 0; i < kLen; i += 4) {
                    s0 += arr[i];
                    s1 += arr[i + 1];
                    s2 += arr[i + 2];
                    s3 += arr[i + 3];
                }
                double sum = (s0 + s1) + (s2 + s3);
                bench::do_not_optimize(sum);
            },
            &opt_samples);

        results.push_back({"5. Loop Unrolling", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 6: Short-Circuiting Boolean Evaluation
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kIters = 8192;
        std::vector<int> fast_flags(kIters, 0);  // Mostly false (fails fast)
        std::vector<double> heavy_data(kIters, 1.25);

        std::vector<double> base_samples, opt_samples;
        auto base = bench::run_benchmark(
            "Logic: Eager (No Short-Circuit)", 5, trials, 1,
            [&]() {
                std::size_t pass = 0;
                for (std::size_t i = 0; i < kIters; ++i) {
                    const bool a = (fast_flags[i] != 0);
                    const bool b = heavy_volatility_check(heavy_data[i]);
                    if (a && b) ++pass;
                }
                bench::do_not_optimize(pass);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Logic: Short-Circuit (Cheap-1st)", 5, trials, 1,
            [&]() {
                std::size_t pass = 0;
                for (std::size_t i = 0; i < kIters; ++i) {
                    if ((fast_flags[i] != 0) && heavy_volatility_check(heavy_data[i])) ++pass;
                }
                bench::do_not_optimize(pass);
            },
            &opt_samples);

        results.push_back({"6. Short-Circuiting", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 7: Slowpath Removal (Cold Error Handler Isolation)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kIters = 10000;
        OrderTelemetry telemetry;
        std::vector<double> base_samples, opt_samples;

        auto base = bench::run_benchmark(
            "Slowpath: Inline Error Handling", 5, trials, 1,
            [&]() {
                for (std::size_t i = 0; i < kIters; ++i) {
                    const bool ok = ((i % 16) != 0);
                    if (ok) {
                        ++telemetry.sent_orders;
                    } else {
                        ++telemetry.error_count;
                        telemetry.last_error_code = static_cast<std::uint64_t>(i);
                        bench::do_not_optimize(telemetry.last_error_code);
                    }
                }
                bench::do_not_optimize(telemetry.sent_orders);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Slowpath: Outlined Cold Handler", 5, trials, 1,
            [&]() {
                for (std::size_t i = 0; i < kIters; ++i) {
                    const bool ok = ((i % 16) != 0);
                    if (ok) [[likely]] {
                        ++telemetry.sent_orders;
                    } else {
                        handle_error_slowpath(static_cast<std::uint32_t>(i), telemetry);
                    }
                }
                bench::do_not_optimize(telemetry.sent_orders);
            },
            &opt_samples);

        results.push_back({"7. Slowpath Removal", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 8: Branch Reduction (Cascading if-else vs Bitmask)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kIters = 10000;
        std::vector<std::uint8_t> err_a(kIters, 0);
        std::vector<std::uint8_t> err_b(kIters, 0);
        std::vector<std::uint8_t> err_c(kIters, 0);
        std::vector<std::uint32_t> masks(kIters, 0);
        for (std::size_t i = 0; i < kIters; i += 37) {
            err_b[i] = 1;
            masks[i] = 0x2U;
        }
        OrderTelemetry telemetry;
        std::vector<double> base_samples, opt_samples;

        auto base = bench::run_benchmark(
            "Branch: Cascading If-Else", 5, trials, 1,
            [&]() {
                for (std::size_t i = 0; i < kIters; ++i) {
                    if (err_a[i]) {
                        handle_error_slowpath(1, telemetry);
                    } else if (err_b[i]) {
                        handle_error_slowpath(2, telemetry);
                    } else if (err_c[i]) {
                        handle_error_slowpath(4, telemetry);
                    } else {
                        execute_hotpath_fast(100.5, telemetry);
                    }
                }
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Branch: Bitmask + Likely", 5, trials, 1,
            [&]() {
                for (std::size_t i = 0; i < kIters; ++i) {
                    const std::uint32_t flags = masks[i];
                    if (flags != 0U) [[unlikely]] {
                        handle_error_slowpath(flags, telemetry);
                    } else {
                        execute_hotpath_fast(100.5, telemetry);
                    }
                }
            },
            &opt_samples);

        results.push_back({"8. Branch Reduction", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 9: Hardware/Software Prefetching (Random Gather > L3 Cache)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kSize = 1U << 23;  // 8,388,608 doubles = 64 MB (> L3 cache)
        constexpr std::size_t kLookups = 65536;
        constexpr std::size_t kPrefetchDist = 16;
        std::vector<double> table(kSize, 1.25);
        std::vector<std::size_t> indices(kLookups);
        std::mt19937 rng(1337);
        std::uniform_int_distribution<std::size_t> dist(0, kSize - 1);
        for (auto& idx : indices) idx = dist(rng);

        std::vector<double> base_samples, opt_samples;
        auto base = bench::run_benchmark(
            "Prefetch: No Prefetch (Gather)", 3, trials, 1,
            [&]() {
                double sum = 0.0;
                for (std::size_t i = 0; i < kLookups; ++i) {
                    sum += table[indices[i]];
                }
                bench::do_not_optimize(sum);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Prefetch: __builtin_prefetch", 3, trials, 1,
            [&]() {
                double sum = 0.0;
                for (std::size_t i = 0; i < kLookups; ++i) {
                    if (i + kPrefetchDist < kLookups) [[likely]] {
                        __builtin_prefetch(&table[indices[i + kPrefetchDist]], 0, 1);
                    }
                    sum += table[indices[i]];
                }
                bench::do_not_optimize(sum);
            },
            &opt_samples);

        results.push_back({"9. Software Prefetching", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 10: Signed vs Unsigned Loop Bounds (Section 3.3, Figure 8)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kIters = 10000;
        std::vector<double> base_samples, opt_samples;

        auto base = bench::run_benchmark(
            "Index: Unsigned Loop Overflow", 5, trials, 1,
            [&]() {
                unsigned int acc = 0;
                for (unsigned int i = 0; i < static_cast<unsigned int>(kIters); ++i) {
                    acc += loop_sum_unsigned(i);
                }
                bench::do_not_optimize(acc);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Index: Signed Loop Counter", 5, trials, 1,
            [&]() {
                int acc = 0;
                for (int i = 0; i < static_cast<int>(kIters); ++i) {
                    acc += loop_sum_signed(i);
                }
                bench::do_not_optimize(acc);
            },
            &opt_samples);

        results.push_back({"10. Signed vs Unsigned", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 11: Avoid Mixing Float and Double (Section 3.3)
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kLen = 16384;
        std::vector<float> prices(kLen, 101.25f);
        std::vector<double> base_samples, opt_samples;

        auto base = bench::run_benchmark(
            "Types: Mixed float * double", 5, trials, 1,
            [&]() {
                float acc = 1.0f;
                for (std::size_t i = 0; i < kLen; ++i) {
                    // 1.0001 is double -> forces float->double->float conversion on serial chain.
                    acc = static_cast<float>(acc * 1.0001) + prices[i] * 0.001f;
                }
                bench::do_not_optimize(acc);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Types: Uniform float * float", 5, trials, 1,
            [&]() {
                float acc = 1.0f;
                for (std::size_t i = 0; i < kLen; ++i) {
                    acc = acc * 1.0001f + prices[i] * 0.001f;
                }
                bench::do_not_optimize(acc);
            },
            &opt_samples);

        results.push_back({"11. Avoid Mixed Float/Double", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 12: SIMD Vectorization (Scalar vs AVX2) — Section 3.4
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kLen = 16384;
        std::vector<double> a(kLen, 1.5);
        std::vector<double> b(kLen, 2.25);
        std::vector<double> out(kLen, 0.0);
        std::vector<double> base_samples, opt_samples;

        auto base = bench::run_benchmark(
            "SIMD: Scalar Array Addition", 5, trials, 1,
            [&]() {
                for (std::size_t i = 0; i < kLen; ++i) {
                    out[i] = a[i] + b[i];
                }
                bench::do_not_optimize(out.data());
                bench::clobber_memory();
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "SIMD: AVX2 Vectorized Add", 5, trials, 1,
            [&]() {
                for (std::size_t i = 0; i < kLen; i += 4) {
                    const __m256d va = _mm256_loadu_pd(&a[i]);
                    const __m256d vb = _mm256_loadu_pd(&b[i]);
                    const __m256d vc = _mm256_add_pd(va, vb);
                    _mm256_storeu_pd(&out[i], vc);
                }
                bench::do_not_optimize(out.data());
                bench::clobber_memory();
            },
            &opt_samples);

        results.push_back({"12. SIMD (AVX2)", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    // ------------------------------------------------------------------------
    // Pattern 13: Lock-Free Atomic vs Mutex — Section 3.4
    // ------------------------------------------------------------------------
    {
        constexpr std::size_t kOpsPerThread = 20000;
        std::vector<double> base_samples, opt_samples;

        auto base = bench::run_benchmark(
            "Concurrency: std::mutex Guard", 2, trials, 1,
            [&]() {
                std::int64_t counter = 0;
                std::mutex mtx;
                auto worker = [&]() {
                    for (std::size_t i = 0; i < kOpsPerThread; ++i) {
                        std::lock_guard<std::mutex> lock(mtx);
                        ++counter;
                    }
                };
                std::thread t1(worker);
                std::thread t2(worker);
                t1.join();
                t2.join();
                bench::do_not_optimize(counter);
            },
            &base_samples);

        auto opt = bench::run_benchmark(
            "Concurrency: Lock-Free Atomic", 2, trials, 1,
            [&]() {
                std::atomic<std::int64_t> counter{0};
                auto worker = [&]() {
                    for (std::size_t i = 0; i < kOpsPerThread; ++i) {
                        counter.fetch_add(1, std::memory_order_relaxed);
                    }
                };
                std::thread t1(worker);
                std::thread t2(worker);
                t1.join();
                t2.join();
                bench::do_not_optimize(counter.load(std::memory_order_relaxed));
            },
            &opt_samples);

        results.push_back({"13. Lock-Free Programming", std::move(base), std::move(opt),
                           std::move(base_samples), std::move(opt_samples)});
    }

    return results;
}

inline void print_pattern_benchmarks(std::size_t trials = 25) {
    std::cout << "\n=== [1] LOW-LATENCY C++ DESIGN PATTERNS BENCHMARK (Section 3) ===\n";
    bench::print_comparison_header();
    const auto results = run_all_pattern_benchmarks(trials);
    for (const auto& r : results) {
        bench::print_comparison_row(r.baseline, r.baseline_samples, r.optimised, r.optimised_samples);
        std::cout << std::string(116, '.') << '\n';
    }
}

}  // namespace hft::patterns
