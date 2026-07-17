"""Main benchmark runner: orchestrates the full RASE-Bench evolution loop."""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .agent_harness import LocalAgentHarness
from .collective_debate import CollectiveDebate
from .config import BenchmarkConfig
from .evolution_engine import EvolutionEngine, Skill
from .held_out_validator import HeldOutValidator
from .meta_evolution import MetaEvolution
from .metrics import GenerationMetrics, RunSummary, TaskResult
from .task_suite import TaskSuite, get_all_tasks, split_train_held_out
from .utils import format_timestamp, save_json, setup_logging, Timer


class BenchmarkRunner:
    """Orchestrates a full RASE-Bench run from generation 0 through evolution."""

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.timestamp = format_timestamp()
        self.logger = setup_logging(config.log_dir)
        self.harness = LocalAgentHarness(config)

        # Tasks
        all_tasks = get_all_tasks()
        train_tasks, held_tasks = split_train_held_out(
            all_tasks, config.held_out_ratio, config.seed
        )
        self.train_suite = TaskSuite(train_tasks)
        self.held_suite = TaskSuite(held_tasks) if held_tasks else TaskSuite([])

        self.logger.info(f"Train tasks ({len(train_tasks)}): {[t.name for t in train_tasks]}")
        if held_tasks:
            self.logger.info(f"Held-out tasks ({len(held_tasks)}): {[t.name for t in held_tasks]}")

        # Core modules
        self.evolution = EvolutionEngine(config, self.harness)
        self.debate = CollectiveDebate(config, self.harness)
        self.validator = HeldOutValidator(config, self.harness, self.held_suite)
        self.meta_evolve = MetaEvolution(config, self.harness) if config.meta_evolution_enabled else None

        # State
        self.all_generations: List[GenerationMetrics] = []
        self.results_dir = Path(config.log_dir) / f"run_{self.timestamp}"
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Config:\n{config.describe()}")

    def run(self) -> RunSummary:
        """Run the full benchmark."""
        overall_timer = Timer()
        self.logger.info("=" * 60)
        self.logger.info("RASE-Bench Starting")
        self.logger.info("=" * 60)

        # Generation 0: Baseline
        self.logger.info("\n--- Generation 0: Baseline ---")
        gen0 = self._run_generation(0, skill=None)
        self.all_generations.append(gen0)
        self._save_generation(gen0, 0)

        # Evolve over generations
        for gen in range(1, self.config.generations + 1):
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"--- Generation {gen} ---")

            # Check total token budget
            if self.harness.total_tokens > self.config.max_total_tokens:
                self.logger.warning("Token budget exceeded. Stopping early.")
                break

            # 1. Evolve skills from trajectories
            self.logger.info("1. Evolving skills...")
            traj = self._collect_trajectories(gen0) if gen == 1 else self._collect_trajectories(self.all_generations[-1])
            perf = self._collect_performance(self.all_generations[-1])

            # 2. Collective debate on skill proposals
            self.logger.info("2. Running collective debate...")
            debate_result = self.debate.debate(
                self.evolution.population, perf, round_num=gen
            )

            # 3. Evolve (incorporate debate results)
            new_skill = self.evolution.evolve(perf, traj)
            self.logger.info(f"  New skill: {new_skill.name} (score: {new_skill.score:.3f})")

            # 4. Run tasks with new skill
            self.logger.info("3. Running tasks with new skill...")
            gen_result = self._run_generation(gen, skill=new_skill)
            gen_result.debate_summary = debate_result.final_proposal[:200]
            gen_result.skill_proposal = new_skill.name
            gen_result.skill_description = new_skill.description

            # 5. Held-out validation
            self.logger.info("4. Validating on held-out tasks...")
            if self.held_suite.tasks:
                held_results = self.validator.validate(new_skill, traj)
                gen_result.held_out_results = {
                    tid: TaskResult(
                        task_name=r.task_name,
                        success=r.success,
                        score=r.score,
                        tokens_used=r.tokens_used,
                        attempts=r.attempts,
                    )
                    for tid, r in held_results.items()
                }
                held_score = self.validator.compute_generalization_score(held_results)
                self.logger.info(f"  Held-out score: {held_score:.3f}")
            else:
                self.logger.info("  No held-out tasks configured.")

            # 6. Track improvement
            gen_result.improvement_delta = gen_result.avg_score - self.all_generations[-1].avg_score
            gen_result.compute()
            self.all_generations.append(gen_result)
            self._save_generation(gen_result, gen)

            self.logger.info(
                f"  → Success rate: {gen_result.success_rate:.2%}, "
                f"Avg score: {gen_result.avg_score:.3f}, "
                f"Delta: {gen_result.improvement_delta:+.3f}"
            )

            # 7. Meta-evolution: improve the evolution process
            if self.meta_evolve and gen % max(1, self.config.generations // self.config.meta_generations) == 0:
                self.logger.info("5. Running meta-evolution...")
                improved = self.meta_evolve.improve(self.all_generations)
                if improved:
                    self.logger.info(f"  Improved meta-prompt: {improved.name}")

            # Save population
            self.evolution.save_population(
                str(self.results_dir / f"population_gen_{gen}.json")
            )

        # Final summary
        summary = RunSummary(
            config_name=f"rase_bench_{self.timestamp}",
            model_name=self.config.model_name,
            generations=self.all_generations,
            meta_evolution_results=[
                {"generation": h["generation"]}
                for h in (self.meta_evolve.history if self.meta_evolve else [])
            ],
            duration_seconds=overall_timer.elapsed(),
        ).compute()

        self._save_summary(summary)
        self._log_final_summary(summary)
        return summary

    def _run_generation(
        self, gen_number: int, skill: Optional[Skill]
    ) -> GenerationMetrics:
        """Run all training tasks and return metrics."""
        task_results = {}

        for task_id, task in self.train_suite.tasks.items():
            self.logger.info(f"  Task: {task.name}")

            prompt = task.get_prompt()
            if skill:
                prompt = f"## Skill: {skill.name}\n{skill.description}\n\n{prompt}"

            best_score = 0.0
            best_success = False
            best_error = None
            trajectory = []
            total_tokens = 0

            for attempt in range(task.max_attempts):
                traj_timer = Timer()
                response = self.harness.query(prompt)
                trajectory.append(response.text)
                total_tokens += response.tokens_used

                if not response.success:
                    self.logger.info(f"    Attempt {attempt+1}: LLM error - {response.error}")
                    continue

                result = task.evaluate(response.text, trajectory)
                elapsed = traj_timer.elapsed()

                self.logger.info(
                    f"    Attempt {attempt+1}: score={result.score:.3f}, "
                    f"tokens={response.tokens_used}, time={elapsed:.1f}s"
                )

                if result.score > best_score:
                    best_score = result.score
                    best_success = result.success
                    best_error = result.feedback

                if result.success:
                    break

            task_results[task_id] = TaskResult(
                task_name=task.name,
                success=best_success,
                score=best_score,
                tokens_used=total_tokens,
                attempts=task.max_attempts,
                trajectory=trajectory,
                error=best_error,
            )

        gen_metrics = GenerationMetrics(
            generation=gen_number,
            task_results=task_results,
            held_out_results={},
        ).compute()
        return gen_metrics

    def _collect_trajectories(self, gen: GenerationMetrics) -> Dict[str, List[str]]:
        return {
            tid: r.trajectory
            for tid, r in gen.task_results.items()
        }

    def _collect_performance(self, gen: GenerationMetrics) -> Dict[str, dict]:
        return {
            tid: {"success": r.success, "score": r.score}
            for tid, r in gen.task_results.items()
        }

    def _save_generation(self, gen: GenerationMetrics, gen_num: int) -> None:
        path = self.results_dir / f"generation_{gen_num}.json"
        data = {
            "generation": gen.generation,
            "success_rate": gen.success_rate,
            "avg_score": gen.avg_score,
            "total_tokens": gen.total_tokens,
            "improvement_delta": gen.improvement_delta,
            "skill_proposal": gen.skill_proposal,
            "skill_description": gen.skill_description,
            "tasks": [
                {
                    "task_name": r.task_name,
                    "success": r.success,
                    "score": r.score,
                    "tokens_used": r.tokens_used,
                    "error": r.error,
                }
                for r in gen.task_results.values()
            ],
            "held_out": [
                {
                    "task_name": r.task_name,
                    "success": r.success,
                    "score": r.score,
                    "tokens_used": r.tokens_used,
                }
                for r in gen.held_out_results.values()
            ],
        }
        save_json(data, str(path))

    def _save_summary(self, summary: RunSummary) -> None:
        path = self.results_dir / "summary.json"
        data = {
            "config_name": summary.config_name,
            "model_name": summary.model_name,
            "total_tokens": summary.total_tokens,
            "duration_seconds": summary.duration_seconds,
            "final_best_score": summary.final_best_score,
            "improvement_over_baseline": summary.improvement_over_baseline,
            "generations": len(summary.generations),
            "generation_scores": [g.avg_score for g in summary.generations],
            "generation_success_rates": [g.success_rate for g in summary.generations],
        }
        save_json(data, str(path))

    def _log_final_summary(self, summary: RunSummary) -> None:
        self.logger.info("\n" + "=" * 60)
        self.logger.info("RASE-Bench Complete")
        self.logger.info("=" * 60)
        self.logger.info(f"Model: {summary.model_name}")
        self.logger.info(f"Generations: {len(summary.generations)}")
        self.logger.info(f"Duration: {summary.duration_seconds:.1f}s")
        self.logger.info(f"Total tokens: {summary.total_tokens}")
        self.logger.info(
            f"Baseline score: {summary.generations[0].avg_score:.3f}"
        )
        self.logger.info(f"Best score:     {summary.final_best_score:.3f}")
        self.logger.info(
            f"Improvement:    {summary.improvement_over_baseline:+.3f}"
        )

        scores_str = " → ".join(
            f"Gen{g.generation}:{g.avg_score:.3f}"
            for g in summary.generations
        )
        self.logger.info(f"Score trajectory: {scores_str}")
        self.logger.info(f"\nResults saved to: {self.results_dir}")
