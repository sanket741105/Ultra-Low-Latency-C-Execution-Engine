#include "hft/disruptor/disruptor.hpp"
#include "hft/oms/trading_pipeline.hpp"
#include "hft/patterns/design_patterns.hpp"
#include "hft/strategy/pairs_trading.hpp"

#include <cstring>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --all          Run all benchmarks and pipeline demos (default)\n"
              << "  --patterns     Run Section 3 low-latency C++ design pattern benchmarks\n"
              << "  --disruptor    Run Section 5/6.3 LMAX Disruptor vs std::queue benchmarks\n"
              << "  --pairs        Run Section 4/6.2 pairs trading optimization benchmarks\n"
              << "  --pipeline     Run Section 7 integrated Feed->Strategy->Disruptor->OMS demo\n"
              << "  --csv <path>   Load pair prices from CSV (columns: asset1,asset2 or date,a1,a2)\n"
              << "  --ticks <N>    Synthetic ticks for pairs/pipeline (default: 5000)\n"
              << "  --window <W>   Rolling Z-score window size (default: 20)\n"
              << "  --help         Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    bool run_patterns = false;
    bool run_disruptor = false;
    bool run_pairs = false;
    bool run_pipeline = false;
    bool explicit_selection = false;
    std::string csv_path;
    std::size_t num_ticks = 5000;
    std::size_t window_size = 20;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--all") {
            run_patterns = run_disruptor = run_pairs = run_pipeline = true;
            explicit_selection = true;
        } else if (arg == "--patterns") {
            run_patterns = true;
            explicit_selection = true;
        } else if (arg == "--disruptor") {
            run_disruptor = true;
            explicit_selection = true;
        } else if (arg == "--pairs") {
            run_pairs = true;
            explicit_selection = true;
        } else if (arg == "--pipeline") {
            run_pipeline = true;
            explicit_selection = true;
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--ticks" && i + 1 < argc) {
            num_ticks = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (arg == "--window" && i + 1 < argc) {
            window_size = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << '\n';
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!explicit_selection) {
        run_patterns = run_disruptor = run_pairs = run_pipeline = true;
    }

    std::cout << "====================================================================================\n"
              << "  C++20 Low-Latency HFT Framework (Bilokon & Gunduz, 2023 - arXiv:2309.04259)\n"
              << "====================================================================================\n";

    try {
        if (run_patterns) {
            hft::patterns::print_pattern_benchmarks(25);
        }

        if (run_disruptor) {
            hft::disruptor::print_disruptor_benchmarks(12);
        }

        if (run_pairs || run_pipeline) {
            const auto series = csv_path.empty()
                                    ? hft::strategy::generate_cointegrated_pair(num_ticks)
                                    : hft::strategy::load_pair_csv(csv_path);
            hft::strategy::PairsStrategyConfig cfg;
            cfg.window_size = window_size;
            cfg.entry_z = 1.0;
            cfg.exit_z = 0.8;
            cfg.hedge_ratio = 1.0;
            cfg.initial_capital = 1'000'000.0;

            if (run_pairs) {
                hft::strategy::print_pairs_trading_benchmarks(series, cfg, 20);
            }
            if (run_pipeline) {
                hft::oms::print_integrated_pipeline_report(series, cfg);
            }
        }
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}
