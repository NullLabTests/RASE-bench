"""Metrics tracking for evolution runs."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TaskResult:
    task_name: str
    success: bool
    score: float
    tokens_used: int
    attempts: int
    trajectory: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class GenerationMetrics:
    generation: int
    task_results: Dict[str, TaskResult]
    held_out_results: Dict[str, TaskResult]  # empty unless validated
    success_rate: float = 0.0
    avg_score: float = 0.0
    total_tokens: int = 0
    improvement_delta: Optional[float] = None
    skill_proposal: Optional[str] = None
    skill_description: Optional[str] = None
    debate_summary: Optional[str] = None
    timestamp: Optional[str] = None

    def compute(self) -> "GenerationMetrics":
        scores = [r.score for r in self.task_results.values()]
        successes = [r.success for r in self.task_results.values()]
        self.success_rate = sum(successes) / len(successes) if successes else 0.0
        self.avg_score = sum(scores) / len(scores) if scores else 0.0
        self.total_tokens = sum(r.tokens_used for r in self.task_results.values())
        return self


@dataclass
class RunSummary:
    config_name: str
    model_name: str
    generations: List[GenerationMetrics]
    meta_evolution_results: Optional[List[Dict]] = None
    total_tokens: int = 0
    duration_seconds: float = 0.0
    final_best_score: float = 0.0
    improvement_over_baseline: float = 0.0

    def compute(self) -> "RunSummary":
        if not self.generations:
            return self
        self.total_tokens = sum(g.total_tokens for g in self.generations)
        baseline = self.generations[0].avg_score if self.generations else 0.0
        best = max(g.avg_score for g in self.generations)
        self.final_best_score = best
        self.improvement_over_baseline = best - baseline
        return self
