# C++20 Low-Latency HFT Framework & Benchmark Suite

A modular C++20 project built around the research paper:
> **C++ design patterns for low-latency applications including high-frequency trading**  
> Paul Bilokon & Burak Gunduz (Imperial College London, Sep 2023 — arXiv:2309.04259v1)

## Project Architecture

| Module | Paper Section | Description |
| --- | --- | --- |
| [`include/hft/benchmark/profiler.hpp`](include/hft/benchmark/profiler.hpp) | §2.5, §6.2, §6.3 | High-resolution timer, `rdtsc`/`rdtscp`, compiler barriers (`do_not_optimize`, `clobber_memory`), percentile summaries (`p50`/`p95`/`p99`), and **paired two-tailed Student's t-test** (`t-stat`, `p-value`). |
| [`include/hft/patterns/design_patterns.hpp`](include/hft/patterns/design_patterns.hpp) | §2.3, §3 | Paired microbenchmarks for all 13 optimization techniques: Cache Warming, CRTP Compile-Time Dispatch, `constexpr`, Inlining, Loop Unrolling, Short-Circuiting, Cold Slowpath Removal, Bitmask Branch Reduction, Software Prefetching, Signed vs Unsigned Loops, Avoiding Mixed `float`/`double`, AVX2 SIMD, and Lock-Free Atomics vs Mutex. |
| [`include/hft/disruptor/`](include/hft/disruptor/disruptor.hpp) | §2.4, §5, §6.3 | Cache-line padded (`alignas(64)`) C++20 LMAX Disruptor: power-of-two `RingBuffer`, `SingleProducerSequencer` (CAS-free), `MultiProducerSequencer` (CAS + availability flags), `SequenceBarrier` dependency chains, and 4 compile-time `WaitStrategy` policies (`BusySpin`, `Yield`, `Sleeping`, `Blocking`), benchmarked against `std::queue + std::mutex`. |
| [`include/hft/strategy/cointegration.hpp`](include/hft/strategy/cointegration.hpp) | §4.2 | Engle-Granger two-step cointegration analysis: Ordinary Least Squares (OLS) hedge ratio estimator + Augmented Dickey-Fuller (ADF) unit-root t-test on residuals. |
| [`include/hft/strategy/pairs_trading.hpp`](include/hft/strategy/pairs_trading.hpp) | §4.3–4.5, §6.2 | Market-neutral statistical arbitrage pairs trading backtester (Z-score `|Z| > 1.0` entry, `|Z| < 0.8` exit, Sharpe ratio, drawdown) comparing Baseline, Inlined, AVX2 SIMD + Loop Unrolling, Fixed-Size Rolling Buffer, and Combined Optimised implementations. Supports synthetic cointegrated series and CSV input. |
| [`include/hft/oms/trading_pipeline.hpp`](include/hft/oms/trading_pipeline.hpp) | §3.1 (Fig. 4–5), §7 | Integrated 3-thread HFT system (`Feed Thread -> Pairs Strategy Thread -> Disruptor RingBuffers -> Cache-Warmed OMS Thread`) measuring end-to-end tick-to-trade latency (`mean`, `p50`, `p95`, `p99`, `max`) and comparing Warm-Cache vs Cold-Path execution. |
| [`tests/test_suite.cpp`](tests/test_suite.cpp) | — | Unit & integration tests for t-test math, Disruptor SPSC/MPSC/DAG ordering, cointegration, numerical equivalence across all 5 pairs trading variants, and OMS risk slowpath. |

## Build & Run (Windows / PowerShell + GCC)

```powershell
# Run unit tests + all benchmarks and integrated pipeline
.\build.ps1

# Run tests only
.\build.ps1 -TestOnly

# Run specific sections via compiled binary
.\build\hft_bench.exe --patterns
.\build\hft_bench.exe --disruptor
.\build\hft_bench.exe --pairs --ticks 10000 --window 20
.\build\hft_bench.exe --pipeline
.\build\hft_bench.exe --pairs --csv data\sample_gs_ms.csv
```

Or using CMake:

```powershell
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```
