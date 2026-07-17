"""Task suite loader and held-out splitter."""

import random
from typing import Dict, List, Tuple

from .tasks.base_task import BaseTask, TaskResult
from .tasks.coding_optimization import OptimizeSumOfSquares, VectorizeLoop
from .tasks.trajectory_analysis import AnalyzeTrajectory, IdentifyRedundantSteps
from .tasks.experiment_design import DesignAblationStudy, ProposeMetric
from .tasks.prompt_engineering import ImproveReasoningPrompt, SystemPromptDesign


def get_all_tasks() -> List[BaseTask]:
    """Return all available tasks."""
    return [
        OptimizeSumOfSquares(),
        VectorizeLoop(),
        AnalyzeTrajectory(),
        IdentifyRedundantSteps(),
        DesignAblationStudy(),
        ProposeMetric(),
        ImproveReasoningPrompt(),
        SystemPromptDesign(),
    ]


def split_train_held_out(
    tasks: List[BaseTask], held_out_ratio: float = 0.25, seed: int = 42
) -> Tuple[List[BaseTask], List[BaseTask]]:
    """Split tasks into training and held-out validation sets."""
    rng = random.Random(seed)
    shuffled = tasks.copy()
    rng.shuffle(shuffled)
    split_idx = max(1, int(len(shuffled) * (1 - held_out_ratio)))
    train = shuffled[:split_idx]
    held_out = shuffled[split_idx:]
    return train, held_out


class TaskSuite:
    """Manages task execution and evaluation."""

    def __init__(self, tasks: List[BaseTask]):
        self.tasks = {t.task_id: t for t in tasks}

    def get_task(self, task_id: str) -> BaseTask:
        return self.tasks[task_id]

    def list_tasks(self) -> List[dict]:
        return [t.to_dict() for t in self.tasks.values()]

    def evaluate(
        self, task: BaseTask, response: str, trajectory: List[str]
    ) -> TaskResult:
        return task.evaluate(response, trajectory)
