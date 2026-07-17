"""Held-out validation to prevent overfitting during skill evolution."""

from typing import Dict, List

from .agent_harness import LocalAgentHarness
from .config import BenchmarkConfig
from .evolution_engine import Skill
from .metrics import TaskResult
from .task_suite import TaskSuite


class HeldOutValidator:
    """Run held-out tasks to check generalization of evolved skills."""

    def __init__(
        self,
        config: BenchmarkConfig,
        harness: LocalAgentHarness,
        held_out_suite: TaskSuite,
    ):
        self.config = config
        self.harness = harness
        self.suite = held_out_suite

    def validate(
        self,
        skill: Skill,
        trajectories: Dict[str, List[str]],
    ) -> Dict[str, TaskResult]:
        """Evaluate skill on held-out tasks. Returns results per task."""
        results = {}
        for task_id, task in self.suite.tasks.items():
            prompt = task.get_prompt()
            augmented_prompt = (
                f"Strategy: {skill.prompt_template}\n\n"
                f"Task: {prompt}"
            )
            response = self.harness.query(augmented_prompt)

            task_trajectories = trajectories.get(task_id, [response.text])
            result = task.evaluate(response.text, task_trajectories)

            results[task_id] = TaskResult(
                task_name=task.name,
                success=result.success,
                score=result.score,
                tokens_used=response.tokens_used,
                attempts=1,
                trajectory=[response.text],
                error=result.feedback if not result.success else None,
            )
        return results

    def compute_generalization_score(
        self, results: Dict[str, TaskResult]
    ) -> float:
        """Compute average score across held-out tasks."""
        if not results:
            return 0.0
        return sum(r.score for r in results.values()) / len(results)
