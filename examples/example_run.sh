#!/usr/bin/env bash
# Example RASE-Bench run scripts
# Run these from the repo root: bash examples/example_run.sh

set -e

echo "==========================================="
echo "RASE-Bench Example Runs"
echo "==========================================="

# 1. Quick dry-run (no LLM needed) - 3 generations
echo ""
echo "[1] Quick dry-run test (3 generations)"
echo "    python scripts/run_benchmark.py --dry-run --generations 3"
python scripts/run_benchmark.py --dry-run --generations 3

# 2. Full dry-run (simulates full benchmark for testing)
echo ""
echo "[2] Full dry-run (10 generations for testing pipeline)"
echo "    python scripts/run_benchmark.py --dry-run --generations 10"
python scripts/run_benchmark.py --dry-run --generations 10 --log-dir results/dry_run_full

# 3. Analyze the results
echo ""
echo "[3] Analyze results"
LAST_RUN=$(ls -td results/run_* 2>/dev/null | head -1)
if [ -n "$LAST_RUN" ]; then
    echo "    python scripts/analyze_results.py $LAST_RUN"
    python scripts/analyze_results.py "$LAST_RUN"
else
    echo "    No results found to analyze"
fi

echo ""
echo "==========================================="
echo "For real runs with Ollama:"
echo "==========================================="
echo ""
echo "# Ensure Ollama is running and has a model:"
echo "  ollama pull qwen2.5:7b"
echo ""
echo "# Run benchmark (10 generations, 4 population):"
echo "  python scripts/run_benchmark.py --model qwen2.5:7b --generations 10"
echo ""
echo "# Use a smaller model for faster testing:"
echo "  python scripts/run_benchmark.py --model qwen2.5:3b --generations 5 --population 2"
echo ""
echo "# CPU-only mode:"
echo "  python scripts/run_benchmark.py --model qwen2.5:7b --gpu-layers 0 --generations 5"
echo ""
echo "# Analyze results:"
echo "  python scripts/analyze_results.py results/run_YYYYMMDD_HHMMSS/ --details"
echo ""
