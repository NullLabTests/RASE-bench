#!/usr/bin/env python3
"""Analyze and visualize RASE-Bench results."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_results(results_dir: str) -> List[Dict]:
    """Load all generation results from a run directory."""
    path = Path(results_dir)
    if not path.exists():
        print(f"Error: {results_dir} not found")
        sys.exit(1)

    generations = []
    for gen_file in sorted(path.glob("generation_*.json")):
        with open(gen_file) as f:
            generations.append(json.load(f))

    summary_file = path / "summary.json"
    summary = {}
    if summary_file.exists():
        with open(summary_file) as f:
            summary = json.load(f)

    return generations, summary


def print_summary(generations: List[Dict], summary: Dict):
    """Print a text summary of results."""
    print("\n" + "=" * 60)
    print("RASE-Bench Results Summary")
    print("=" * 60)

    if summary:
        print(f"Model:    {summary.get('model_name', 'N/A')}")
        print(f"Duration: {summary.get('duration_seconds', 0):.1f}s")
        print(f"Tokens:   {summary.get('total_tokens', 0):,}")
        print(f"Baseline: {summary.get('generation_scores', [0])[0]:.3f}")
        print(f"Best:     {summary.get('final_best_score', 0):.3f}")
        print(f"Improvement: {summary.get('improvement_over_baseline', 0):+.3f}")
        print()

    print(f"{'Gen':>4}  {'Success%':>8}  {'AvgScore':>8}  {'Delta':>8}  {'Tokens':>8}  {'Skill':<25}")
    print("-" * 70)
    for g in generations:
        delta = g.get("improvement_delta", 0)
        delta_str = f"{delta:+.3f}" if delta else "     -"
        skill = (g.get("skill_proposal") or "baseline")[:25]
        print(
            f"{g['generation']:>4}  "
            f"{g['success_rate']:>7.1%}  "
            f"{g['avg_score']:>8.3f}  "
            f"{delta_str:>8}  "
            f"{g['total_tokens']:>8,}  "
            f"{skill:<25}"
        )

    print()


def print_task_details(generations: List[Dict]):
    """Print per-task performance across generations."""
    print("\nPer-Task Performance (last generation):")
    if not generations:
        return
    last = generations[-1]
    print(f"{'Task':<35}  {'Success':>8}  {'Score':>6}  {'Tokens':>8}")
    print("-" * 60)
    for t in last.get("tasks", []):
        success = "✓" if t.get("success") else "✗"
        print(
            f"{t.get('task_name', '?'):<35}  "
            f"{success:>8}  "
            f"{t.get('score', 0):>6.2f}  "
            f"{t.get('tokens_used', 0):>8,}"
        )

    held_out = last.get("held_out", [])
    if held_out:
        print(f"\nHeld-Out Performance:")
        for t in held_out:
            success = "✓" if t.get("success") else "✗"
            print(
                f"  {t.get('task_name', '?'):<33}  "
                f"{success:>8}  "
                f"{t.get('score', 0):>6.2f}"
            )


def main():
    p = argparse.ArgumentParser(description="Analyze RASE-Bench results")
    p.add_argument("results_dir", help="Path to results/run_YYYYMMDD_HHMMSS directory")
    p.add_argument("--details", action="store_true", help="Show per-task details")
    args = p.parse_args()

    generations, summary = load_results(args.results_dir)
    print_summary(generations, summary)
    if args.details:
        print_task_details(generations)


if __name__ == "__main__":
    main()
