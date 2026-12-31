#!/usr/bin/env python3
"""
Parse output from `hft_bench` / `hft_bench.exe` and generate publication-style
matplotlib charts mirroring the figures in Bilokon & Gunduz (2023):
  1. plots/patterns_speedup.png     (cf. Figure 11)
  2. plots/disruptor_scaling.png    (cf. Figure 27)
  3. plots/pairs_optimisation.png   (cf. Figure 18)
  4. plots/pipeline_latency.png     (Integrated OMS Warm vs Cold)

Usage:
  ./build/hft_bench > bench_output.txt
  python3 scripts/plot_benchmarks.py --input bench_output.txt

  # Or run the binary directly:
  python3 scripts/plot_benchmarks.py --run
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is required. Install with: pip install matplotlib", file=sys.stderr)
    sys.exit(1)


ROW_RE = re.compile(
    r"^(?P<name>.+?)\s{2,}"
    r"(?P<mean>\d+(?:\.\d+)?)\s+"
    r"(?P<stddev>\d+(?:\.\d+)?)\s+"
    r"(?P<p50>\d+(?:\.\d+)?)\s+"
    r"(?P<p99>\d+(?:\.\d+)?)\s+"
    r"(?P<speedup>baseline|-?\d+(?:\.\d+)?%)"
)


def parse_patterns(text: str) -> List[Tuple[str, float]]:
    """Returns [(pattern_name, speedup_pct), ...] from Section [1]."""
    sec = re.search(
        r"=== \[1\] LOW-LATENCY C\+\+ DESIGN PATTERNS.*?(?==== \[2\]|\Z)",
        text,
        re.DOTALL,
    )
    if not sec:
        return []

    results: List[Tuple[str, float]] = []
    for line in sec.group(0).splitlines():
        m = ROW_RE.match(line.strip())
        if not m:
            continue
        sp = m.group("speedup")
        if sp == "baseline":
            continue
        results.append((m.group("name").strip(), float(sp.rstrip("%"))))
    return results


def parse_disruptor(text: str) -> Dict[int, Dict[str, float]]:
    """Returns {event_count: {impl_name: mean_ns}} from Section [2]."""
    sec = re.search(
        r"=== \[2\] LMAX DISRUPTOR.*?(?==== \[3\]|\Z)",
        text,
        re.DOTALL,
    )
    if not sec:
        return {}

    data: Dict[int, Dict[str, float]] = {}
    current_n = None
    for line in sec.group(0).splitlines():
        n_match = re.search(r"-- Event Count:\s*(\d+)\s*--", line)
        if n_match:
            current_n = int(n_match.group(1))
            data[current_n] = {}
            continue
        if current_n is None:
            continue
        m = ROW_RE.match(line.strip())
        if m:
            data[current_n][m.group("name").strip()] = float(m.group("mean"))
    return data


def parse_pairs(text: str) -> List[Tuple[str, float, float]]:
    """Returns [(variant_name, mean_ns, p50_ns), ...] from Section [3]."""
    sec = re.search(
        r"=== \[3\] STATISTICAL ARBITRAGE PAIRS TRADING.*?(?==== \[4\]|\Z)",
        text,
        re.DOTALL,
    )
    if not sec:
        return []

    results: List[Tuple[str, float, float]] = []
    for line in sec.group(0).splitlines():
        m = ROW_RE.match(line.strip())
        if m:
            results.append(
                (m.group("name").strip(), float(m.group("mean")), float(m.group("p50")))
            )
    return results


def parse_pipeline(text: str) -> Dict[str, Dict[str, float]]:
    """Returns {mode_label: {mean, p50, p95, p99}} from Section [4]."""
    sec = re.search(r"=== \[4\] INTEGRATED HFT PIPELINE.*", text, re.DOTALL)
    if not sec:
        return {}

    results: Dict[str, Dict[str, float]] = {}
    current_label = None
    for line in sec.group(0).splitlines():
        if "|" in line and "Ticks:" in line:
            current_label = line.split("|")[0].strip()
        elif "Tick-to-Trade Latency" in line and current_label:
            lat_match = re.search(
                r"mean:\s*([\d.]+)\s*ns\s*\|\s*p50:\s*([\d.]+)\s*ns\s*\|\s*"
                r"p95:\s*([\d.]+)\s*ns\s*\|\s*p99:\s*([\d.]+)\s*ns",
                line,
            )
            if lat_match:
                results[current_label] = {
                    "mean": float(lat_match.group(1)),
                    "p50": float(lat_match.group(2)),
                    "p95": float(lat_match.group(3)),
                    "p99": float(lat_match.group(4)),
                }
            current_label = None
    return results


def plot_patterns(patterns: List[Tuple[str, float]], out_dir: Path) -> None:
    if not patterns:
        return
    names = [p[0] for p in patterns]
    speedups = [p[1] for p in patterns]
    colors = ["#1f77b4" if s >= 0 else "#d62728" for s in speedups]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, speedups, color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Speed Improvement (%)")
    ax.set_title("Low-Latency C++ Design Patterns: Speedup vs Baseline")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.invert_yaxis()

    for bar, val in zip(bars, speedups):
        x_pos = val + (1.5 if val >= 0 else -1.5)
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha=ha, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "patterns_speedup.png", dpi=160)
    plt.close(fig)


def plot_disruptor(data: Dict[int, Dict[str, float]], out_dir: Path) -> None:
    if not data:
        return
    counts = sorted(data.keys())
    impls = [
        "std::queue + mutex/cv",
        "Disruptor (BlockingWait)",
        "Disruptor (YieldWait)",
        "Disruptor (BusySpinWait)",
    ]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for impl in impls:
        ys = [data[n].get(impl, float("nan")) for n in counts]
        ax.plot(counts, ys, marker="o", linewidth=2, label=impl)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of Events (log scale)")
    ax.set_ylabel("Mean Latency (ns, log scale)")
    ax.set_title("LMAX Disruptor Wait Strategies vs std::queue + mutex")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "disruptor_scaling.png", dpi=160)
    plt.close(fig)


def plot_pairs(pairs: List[Tuple[str, float, float]], out_dir: Path) -> None:
    if not pairs:
        return
    names = [p[0] for p in pairs]
    means = [p[1] / 1000.0 for p in pairs]  # microseconds
    p50s = [p[2] / 1000.0 for p in pairs]

    x = list(range(len(names)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.bar([i - width / 2 for i in x], means, width=width, label="Mean (us)", color="#2b5c8f")
    ax.bar([i + width / 2 for i in x], p50s, width=width, label="Median P50 (us)", color="#6baed6")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Latency (microseconds)")
    ax.set_title("Pairs Trading Strategy: Optimisation Latency Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "pairs_optimisation.png", dpi=160)
    plt.close(fig)


def plot_pipeline(pipeline: Dict[str, Dict[str, float]], out_dir: Path) -> None:
    warm = pipeline.get("Paced Warm-Cache OMS (Fig.5)")
    cold = pipeline.get("Paced Cold-Path OMS  (Fig.4)") or pipeline.get("Paced Cold-Path OMS (Fig.4)")
    if not warm or not cold:
        return

    metrics = ["mean", "p50", "p95", "p99"]
    warm_vals = [warm[m] / 1000.0 for m in metrics]
    cold_vals = [cold[m] / 1000.0 for m in metrics]

    x = list(range(len(metrics)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([i - width / 2 for i in x], cold_vals, width=width, label="Cold-Path OMS (Fig. 4)", color="#d95f02")
    ax.bar([i + width / 2 for i in x], warm_vals, width=width, label="Warm-Cache OMS (Fig. 5)", color="#1b9e77")

    ax.set_xticks(x)
    ax.set_xticklabels(["Mean", "P50", "P95", "P99"])
    ax.set_ylabel("Tick-to-Trade Latency (microseconds)")
    ax.set_title("Integrated HFT Pipeline: Warm-Cache vs Cold-Path OMS")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "pipeline_latency.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot HFT benchmark results.")
    parser.add_argument("--input", type=Path, help="Path to saved hft_bench output text file")
    parser.add_argument("--run", action="store_true", help="Run build/hft_bench(.exe) and plot its output")
    parser.add_argument("--out-dir", type=Path, default=Path("plots"), help="Output directory for PNGs")
    args = parser.parse_args()

    if args.run:
        exe = Path("build/hft_bench.exe") if os.name == "nt" else Path("build/hft_bench")
        if not exe.exists():
            print(f"Executable not found: {exe}. Build it first.", file=sys.stderr)
            sys.exit(1)
        proc = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        text = proc.stdout
    elif args.input:
        text = args.input.read_text(encoding="utf-8", errors="replace")
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.print_help()
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_patterns(parse_patterns(text), args.out_dir)
    plot_disruptor(parse_disruptor(text), args.out_dir)
    plot_pairs(parse_pairs(text), args.out_dir)
    plot_pipeline(parse_pipeline(text), args.out_dir)

    print(f"Generated charts in: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
