"""Base task definition for RASE-Bench."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TaskResult:
    success: bool
    score: float
    feedback: str
    details: Dict[str, Any] = field(default_factory=dict)


class BaseTask(ABC):
    """Abstract base for all RASE-Bench tasks."""

    def __init__(self, task_id: str, name: str, description: str, category: str):
        self.task_id = task_id
        self.name = name
        self.description = description
        self.category = category
        self.max_attempts = 3
        self.timeout = 120

    @abstractmethod
    def get_prompt(self) -> str:
        """Return the task prompt to send to the agent."""

    @abstractmethod
    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        """Evaluate agent response; return structured result."""

    def get_reference_solution(self) -> Optional[str]:
        """Optional reference solution for verification."""
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "category": self.category,
            "description": self.description[:100],
        }
