#!/usr/bin/env python3
"""Run the full RASE-Bench evolution benchmark.

Usage:
    python scripts/run_benchmark.py --model qwen2.5:7b --generations 5
    python scripts/run_benchmark.py --backend ollama --model qwen2.5:7b --generations 10
    python scripts/run_benchmark.py --dry-run  # test with simulated LLM
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rase_bench import BenchmarkRunner, BenchmarkConfig


def parse_args():
    p = argparse.ArgumentParser(
        description="RASE-Bench: Recursive Agent Skill Evolution Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Quick test with dry-run (no LLM needed):\n"
            "  python scripts/run_benchmark.py --dry-run --generations 3\n\n"
            "  # Full run with Ollama (default):\n"
            "  python scripts/run_benchmark.py --model qwen2.5:7b --generations 10\n\n"
            "  # With llama.cpp backend:\n"
            "  python scripts/run_benchmark.py --backend llamacpp --gguf-path /path/to/model.q4_K_M.gguf --generations 5\n"
        ),
    )
    p.add_argument("--backend", choices=["ollama", "llamacpp", "dry-run"],
                    default="ollama", help="LLM backend (default: ollama)")
    p.add_argument("--model", default="qwen2.5:7b",
                    help="Ollama model tag (default: qwen2.5:7b)")
    p.add_argument("--gguf-path", help="Path to GGUF file (for llamacpp backend)")
    p.add_argument("--generations", type=int, default=10,
                    help="Number of evolution generations (default: 10)")
    p.add_argument("--population", type=int, default=4,
                    help="Population size per generation (default: 4)")
    p.add_argument("--debate-agents", type=int, default=3,
                    help="Number of debate agents (default: 3)")
    p.add_argument("--gpu-layers", type=int, default=20,
                    help="GPU layers to offload (default: 20, 0 = CPU only)")
    p.add_argument("--no-meta", action="store_true",
                    help="Disable meta-evolution")
    p.add_argument("--log-dir", default="results",
                    help="Results directory (default: results)")
    p.add_argument("--dry-run", action="store_true",
                    help="Run with simulated LLM (no backend needed)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def main():
    args = parse_args()

    backend = "ollama"
    if args.dry_run:
        backend = "dry-run"
        print("  [Dry-run mode: using simulated LLM responses]")
    elif args.backend == "dry-run":
        backend = "dry-run"
        print("  [Dry-run mode: using simulated LLM responses]")
    elif args.backend:
        backend = args.backend

    config = BenchmarkConfig(
        model_backend=backend,
        model_name=args.model,
        gguf_path=args.gguf_path,
        generations=args.generations,
        population_size=args.population,
        num_debate_agents=args.debate_agents,
        num_gpu_layers=args.gpu_layers,
        meta_evolution_enabled=not args.no_meta,
        log_dir=args.log_dir,
        seed=args.seed,
    )

    print("=" * 60)
    print("RASE-Bench: Recursive Agent Skill Evolution Benchmark")
    print("=" * 60)
    print(f"  Backend:    {config.model_backend}")
    print(f"  Model:      {config.model_name}")
    print(f"  Generations: {config.generations}")
    print(f"  Population: {config.population_size}")
    print(f"  Debate:     {config.num_debate_agents} agents")
    print(f"  Meta-evol:  {config.meta_evolution_enabled}")

    runner = BenchmarkRunner(config)
    summary = runner.run()

    print("\nDone. Results in:", runner.results_dir)


if __name__ == "__main__":
    main()
