# `Ultra-Low-Latency C++ Execution Engine`

A beginner-friendly, end-to-end **Ultra-Low-Latency C++20 Framework for High-Frequency Trading (HFT)** based on the Imperial College London research paper:

> **C++ design patterns for low-latency applications including high-frequency trading**  
> *Paul Bilokon & Burak Gunduz (2023) — arXiv:2309.04259v1*

---

## What Is This Project About? (Plain-English Guide)

In High-Frequency Trading (HFT), programs react to stock price updates and place orders in **microseconds** (millionths of a second) or **nanoseconds** (billionths of a second). If your code takes even a few extra microseconds because of slow memory allocation, thread locks, or CPU cache misses, another trader gets the better price first.

This project takes every major idea from the research paper and turns it into working, runnable C++20 code divided into **4 parts**:

1. **13 C++ Speed Tricks (Design Patterns)** — Small coding habits that help the CPU do less work, stay inside fast CPU cache memory, and avoid branch mispredictions.
2. **LMAX Disruptor (Fast Thread-to-Thread Messaging)** — A lock-free circular buffer (`RingBuffer`) that passes market events between threads much faster than a regular `std::queue` with a mutex lock.
3. **Pairs Trading Strategy (Statistical Arbitrage)** — A real trading algorithm that tracks two historically linked stocks (like Goldman Sachs `GS` and Morgan Stanley `MS`). When their price gap stretches too far from normal, it bets the gap will snap back—and we optimize this calculation using fixed memory and AVX2 SIMD vector math.
4. **Full Integrated Trading System (Feed → Strategy → OMS)** — Connects everything together across 3 threads, simulating live market ticks flowing through the Disruptor into the Pairs Strategy and finally into an Order Management System (OMS) with **cache warming** enabled.

---

## Visual Results & What Each Plot Shows

### 1. Low-Latency C++ Design Patterns
We benchmarked 13 C++ optimization techniques against their unoptimized versions and verified statistical significance with a **paired Student's t-test**.

![Low-Latency C++ Design Patterns Speedup](plots/patterns_speedup.png)

- **Big wins (`64% – 99.9%` faster):** Pre-computing constants at compile time (`constexpr`), skipping expensive checks early (`Short-Circuit`), keeping data sequential in CPU cache (`Cache Warming`), avoiding mixed `float`/`double` conversions, unrolling loops, replacing `virtual` calls with CRTP templates, and using lock-free atomics instead of `std::mutex`.
- **Important takeaway:** Modern compilers (`g++ -O3 -mavx2`) can already auto-vectorize simple array loops (`a[i] + b[i]`), and manual prefetching can actually hurt if your dataset fits inside L3 cache or adds instruction overhead—which is why benchmarking on real hardware always beats guessing.

---

### 2. LMAX Disruptor vs Standard Queue (`std::queue + mutex`)
Normal multi-threaded queues force threads to lock a mutex and wait for the operating system to wake them up. The **LMAX Disruptor** uses a pre-allocated circular array (`RingBuffer`) and atomic sequence numbers so producer and consumer threads never block each other.

![LMAX Disruptor Scaling Comparison](plots/disruptor_scaling.png)

- **What the chart shows (log-log scale):** From `100` to `100,000` events, `Disruptor (BusySpinWait)` and `Disruptor (YieldWait)` stay **3× to 5× faster** (`~73% – 83%` lower latency) than `std::queue + mutex/cv`.
- **Wait Strategy trade-off:** Switching the Disruptor to `BlockingWait` (which uses a mutex/condition variable when idle) brings its speed right back down near `std::queue`, showing why choosing the right wait strategy matters.

---

### 3. Pairs Trading Strategy Optimization
The trading engine checks whether two stocks are **cointegrated** (move together long-term using an OLS regression + Augmented Dickey-Fuller test), calculates a rolling Z-score over a window of prices, and trades when `|Z| > 1.0` and closes when `|Z| < 0.8`.

![Pairs Trading Optimisation Comparison](plots/pairs_optimisation.png)

- **What the chart shows:** Creating a fresh `std::vector` inside every price tick (`1. Baseline`) causes unpredictable heap-allocation spikes (`~2,400 us` mean, `~693 us` median). Reusing buffers, inlining, using AVX2 SIMD vector instructions, and switching to a fixed-size stack array (`4. Fixed Array` / `5. Combined Optimised`) cuts median latency by more than half (`~286 us`) with much tighter variance.

---

### 4. Integrated HFT Pipeline (Warm-Cache vs Cold-Path OMS)
Here all 3 threads run together in real time:
`Market Feed Thread` → *(Disruptor)* → `Pairs Strategy Thread` → *(Disruptor)* → `Order Management System (OMS)`

![Integrated HFT Pipeline Warm vs Cold OMS](plots/pipeline_latency.png)

- **What the chart shows:** Even when no trade is triggered, **Warm-Cache OMS** runs lightweight heartbeat events through the risk & sizing code so the CPU keeps OMS instructions and data hot in L1/L2 cache (Paper Figure 5). When an actual order finally fires, **95th-percentile (P95) latency drops from `39.3 us` (Cold-Path) down to `1.3 us` (Warm-Cache)**, and peak burst throughput reaches **~4.68 million ticks/second**.

---

## Project Layout

```text
├── include/hft/
│   ├── benchmark/profiler.hpp       # Timing, compiler barriers, percentiles & paired t-test
│   ├── patterns/design_patterns.hpp # 13 C++ optimization benchmarks (Paper Section 3)
│   ├── disruptor/                   # RingBuffer, Sequence, Sequencers, WaitStrategies
│   ├── strategy/cointegration.hpp   # Engle-Granger OLS + ADF cointegration test
│   ├── strategy/pairs_trading.hpp   # Backtester + Baseline/Inlined/AVX2/Fixed/Combined variants
│   └── oms/                         # Order events, risk checks, and 3-thread HFT pipeline
├── src/main.cpp                     # CLI benchmark runner
├── tests/test_suite.cpp             # Unit & correctness tests
├── scripts/plot_benchmarks.py       # Parses benchmark output into matplotlib PNGs
└── plots/                           # Generated benchmark charts
```

---

## How to Build & Run

### Option A: Linux / WSL (`bash`)
```bash
# 1. Build & run unit tests (verifies math, thread safety, and strategy equivalence)
mkdir -p build
g++ -std=c++20 -Iinclude -O3 -mavx2 -mfma -pthread tests/test_suite.cpp -o build/hft_tests && ./build/hft_tests

# 2. Build & run all benchmarks + integrated pipeline
g++ -std=c++20 -Iinclude -O3 -mavx2 -mfma -pthread src/main.cpp -o build/hft_bench && ./build/hft_bench
```

### Option B: Windows PowerShell
```powershell
# Run unit tests + all benchmarks
.\build.ps1

# Run only unit tests
.\build.ps1 -TestOnly
```

### Run Individual Sections or Custom CSV Data
```bash
./build/hft_bench --patterns                    # Section 1: 13 C++ design patterns
./build/hft_bench --disruptor                   # Section 2: Disruptor vs std::queue
./build/hft_bench --pairs --ticks 5000          # Section 3: Pairs trading backtest & speedups
./build/hft_bench --pipeline                    # Section 4: 3-thread Feed->Strategy->OMS
./build/hft_bench --pairs --csv your_pair.csv   # Use your own CSV (asset1,asset2 or date,a1,a2)
```

### Regenerate the Plots
```bash
# Requires matplotlib: pip install matplotlib
./build/hft_bench | python3 scripts/plot_benchmarks.py
```
