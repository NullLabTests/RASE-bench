"""Evolution engine: proposes improved agent skills from trajectory data."""

import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .agent_harness import LocalAgentHarness
from .config import BenchmarkConfig


@dataclass
class Skill:
    """A skill is a prompt template or strategy that an agent uses."""
    name: str
    description: str
    prompt_template: str
    generation: int
    parent_ids: List[str] = field(default_factory=list)
    score: float = 0.0
    tokens_cost: int = 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "prompt_template": self.prompt_template,
            "generation": self.generation,
            "parent_ids": self.parent_ids,
            "score": self.score,
            "tokens_cost": self.tokens_cost,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Skill":
        return cls(
            name=data["name"],
            description=data["description"],
            prompt_template=data["prompt_template"],
            generation=data["generation"],
            parent_ids=data.get("parent_ids", []),
            score=data.get("score", 0.0),
            tokens_cost=data.get("tokens_cost", 0),
        )


SKILL_SEEDS = [
    Skill(
        name="chain_of_thought",
        description="Solve problems step-by-step with explicit reasoning.",
        prompt_template="Think through this step by step:\n1. Understand the problem\n2. Break it down\n3. Solve each part\n4. Verify the answer",
        generation=0,
    ),
    Skill(
        name="verify_solutions",
        description="After writing a solution, verify with edge cases.",
        prompt_template="After implementing, verify:\n- Edge cases (empty, single, extreme values)\n- Test with example inputs\n- Check time/space complexity",
        generation=0,
    ),
    Skill(
        name="research_ablation",
        description="Design controlled experiments with clear hypotheses.",
        prompt_template="For experiment design:\n1. Identify the independent variable\n2. Define control condition\n3. Predict outcome for each ablation\n4. Interpret results against baseline",
        generation=0,
    ),
]


class EvolutionEngine:
    """Evolves agent skills using trajectory data and LLM feedback."""

    def __init__(self, config: BenchmarkConfig, harness: LocalAgentHarness):
        self.config = config
        self.harness = harness
        self.population: List[Skill] = SKILL_SEEDS.copy()
        self.generation = 0
        self.history: List[List[Skill]] = []

    def get_best_skill(self) -> Skill:
        return max(self.population, key=lambda s: s.score)

    def get_skill_for_task(self, task_category: str) -> Skill:
        """Get best matching skill for a task category."""
        category_keywords = {
            "coding": "chain_of_thought",
            "trajectory": "verify_solutions",
            "experiment": "research_ablation",
            "prompt": "chain_of_thought",
        }
        preferred = None
        for kw, skill_name in category_keywords.items():
            if kw in task_category.lower():
                preferred = next((s for s in self.population if s.name == skill_name), None)
        return preferred or self.get_best_skill()

    def evolve(
        self,
        task_results: Dict[str, dict],
        trajectories: Dict[str, List[str]],
    ) -> Skill:
        """Propose a new skill based on task performance and trajectories."""
        self.generation += 1

        # Build context from trajectories
        trajectory_summary = self._summarize_trajectories(trajectories)
        performance_summary = self._summarize_performance(task_results)

        evolution_prompt = self._build_evolution_prompt(
            trajectory_summary, performance_summary
        )

        response = self.harness.query(
            evolution_prompt,
            system_prompt="You are an AI skill designer. Propose a single, concrete improvement.",
        )

        new_skill = self._parse_skill_from_response(response.text, self.generation)

        # Score the new skill by testing it
        new_skill.score = self._estimate_skill_quality(new_skill)
        new_skill.tokens_cost = response.tokens_used

        # Add to population and keep best
        self.population.append(new_skill)
        self.population.sort(key=lambda s: s.score, reverse=True)
        self.population = self.population[:self.config.population_size]

        self.history.append(self.population.copy())
        return new_skill

    def _summarize_trajectories(self, trajectories: Dict[str, List[str]]) -> str:
        lines = []
        for task_id, traj in trajectories.items():
            n_steps = len(traj)
            if traj:
                lines.append(f"- {task_id}: {n_steps} steps, first step: {traj[0][:100]}")
        return "\n".join(lines[:10])

    def _summarize_performance(self, results: Dict[str, dict]) -> str:
        lines = []
        for task_id, r in results.items():
            lines.append(f"- {task_id}: success={r.get('success', False)}, score={r.get('score', 0):.2f}")
        return "\n".join(lines)

    def _build_evolution_prompt(
        self, trajectory_summary: str, performance_summary: str
    ) -> str:
        best = self.get_best_skill()
        return (
            "You are evolving an AI agent's skill set. Current best skill:\n"
            f"  Name: {best.name}\n"
            f"  Description: {best.description}\n"
            f"  Score: {best.score:.3f}\n\n"
            "Recent task performance:\n"
            f"{performance_summary}\n\n"
            "Recent reasoning trajectories:\n"
            f"{trajectory_summary}\n\n"
            "Design an IMPROVED skill (a thinking strategy/prompt template) that would "
            "help the agent perform better. The skill should be:\n"
            "1. Concrete and actionable (a specific reasoning pattern)\n"
            "2. Different from existing skills\n"
            "3. Focused on observed failure modes\n\n"
            "Output format:\n"
            "NAME: <short skill name>\n"
            "DESCRIPTION: <1-2 sentence description>\n"
            "PROMPT: <the actual prompt template the agent will use>\n"
        )

    def _parse_skill_from_response(self, text: str, generation: int) -> Skill:
        name = "evolved_skill"
        desc = "Evolved from trajectory analysis"
        prompt = text

        name_match = re.search(r"NAME:\s*(.+)", text)
        if name_match:
            name = name_match.group(1).strip()

        desc_match = re.search(r"DESCRIPTION:\s*(.+?)(?:\nPROMPT:|\Z)", text, re.DOTALL)
        if desc_match:
            desc = desc_match.group(1).strip()

        prompt_match = re.search(r"PROMPT:\s*(.+)", text, re.DOTALL)
        if prompt_match:
            prompt = prompt_match.group(1).strip()

        return Skill(
            name=name,
            description=desc,
            prompt_template=prompt,
            generation=generation,
            parent_ids=[self.get_best_skill().name],
        )

    def _estimate_skill_quality(self, skill: Skill) -> float:
        """Heuristic to estimate skill quality without running all tasks."""
        score = 0.5  # baseline
        # Longer prompts = more specific (within reason)
        word_count = len(skill.prompt_template.split())
        if 20 <= word_count <= 150:
            score += 0.1
        elif word_count > 150:
            score += 0.05
        # Has structure markers
        if re.search(r"\d+\.|•|-|\*|step|first|then|finally", skill.prompt_template.lower()):
            score += 0.15
        # Has verification step
        if re.search(r"verif|check|test|edge case", skill.prompt_template.lower()):
            score += 0.1
        # Not too generic
        if len(skill.name) > 5 and skill.name != "evolved_skill":
            score += 0.1
        return min(score, 1.0)

    def save_population(self, path: str) -> None:
        import json
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = [s.to_dict() for s in self.population]
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load_population(self, path: str) -> None:
        import json
        with open(path) as f:
            data = json.load(f)
        self.population = [Skill.from_dict(d) for d in data]
