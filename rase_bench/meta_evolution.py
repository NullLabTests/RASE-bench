"""Meta-evolution: improve the evolution process itself over generations."""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .agent_harness import LocalAgentHarness
from .config import BenchmarkConfig
from .metrics import GenerationMetrics


@dataclass
class MetaPrompt:
    """A prompt template for the evolution engine itself."""
    name: str
    prompt: str
    score: float = 0.0
    generation: int = 0


DEFAULT_EVOLUTION_PROMPT = (
    "You are evolving an AI agent's skill set. Current best skill:\n"
    "  Name: {best_name}\n"
    "  Description: {best_description}\n"
    "  Score: {best_score}\n\n"
    "Recent task performance:\n"
    "{performance}\n\n"
    "Recent reasoning trajectories:\n"
    "{trajectories}\n\n"
    "Design an IMPROVED skill. Output:\n"
    "NAME: <name>\n"
    "DESCRIPTION: <description>\n"
    "PROMPT: <prompt>"
)


class MetaEvolution:
    """Improves the evolution engine's prompts/strategy over time."""

    def __init__(self, config: BenchmarkConfig, harness: LocalAgentHarness):
        self.config = config
        self.harness = harness
        self.prompts: List[MetaPrompt] = [
            MetaPrompt(name="default", prompt=DEFAULT_EVOLUTION_PROMPT, generation=0)
        ]
        self.generation = 0
        self.history: List[Dict] = []

    def improve(
        self,
        generation_history: List[GenerationMetrics],
    ) -> Optional[MetaPrompt]:
        """Analyze past evolution rounds and propose an improved evolution prompt."""
        self.generation += 1

        if len(generation_history) < 2:
            return None

        # Analyze what worked and what didn't
        analysis = self._analyze_evolution_history(generation_history)

        prompt = (
            f"Review the evolution history below and improve the prompt used to evolve skills.\n\n"
            f"{analysis}\n\n"
            "Output an IMPROVED meta-prompt that will be used to evolve agent skills. "
            "The meta-prompt should instruct an LLM to design better agent skills.\n\n"
            "Output:\n"
            "META_PROMPT_NAME: <name>\n"
            "META_PROMPT: <the full improved prompt>\n"
            "RATIONALE: <why this is better>"
        )

        response = self.harness.query(
            prompt,
            system_prompt="You are improving an AI skill evolution system. Be analytical and specific.",
        )

        new_prompt = self._parse_meta_prompt(response.text)
        if new_prompt:
            new_prompt.generation = self.generation
            new_prompt.score = self._score_meta_prompt(new_prompt, generation_history)
            self.prompts.append(new_prompt)
            self.prompts.sort(key=lambda p: p.score, reverse=True)
            self.prompts = self.prompts[:3]  # keep top 3

        self.history.append({
            "generation": self.generation,
            "response": response.text,
            "tokens": response.tokens_used,
        })
        return new_prompt

    def get_best_prompt(self) -> str:
        return self.prompts[0].prompt if self.prompts else DEFAULT_EVOLUTION_PROMPT

    def _analyze_evolution_history(
        self, history: List[GenerationMetrics]
    ) -> str:
        lines = []
        for gen in history[-5:]:  # Last 5 generations
            delta = gen.improvement_delta or 0.0
            lines.append(
                f"Generation {gen.generation}: "
                f"success_rate={gen.success_rate:.2f}, "
                f"avg_score={gen.avg_score:.2f}, "
                f"improvement={delta:+.3f}, "
                f"tokens={gen.total_tokens}"
            )
            if gen.skill_proposal:
                lines.append(f"  Proposed skill: {gen.skill_proposal[:80]}")
        return "\n".join(lines)

    def _parse_meta_prompt(self, text: str) -> Optional[MetaPrompt]:
        name_match = re.search(r"META_PROMPT_NAME:\s*(.+)", text)
        prompt_match = re.search(r"META_PROMPT:\s*(.+?)(?:\nRATIONALE:|\Z)", text, re.DOTALL)

        if not prompt_match:
            return None

        name = name_match.group(1).strip() if name_match else f"meta_v{self.generation}"
        prompt = prompt_match.group(1).strip()
        return MetaPrompt(name=name, prompt=prompt, generation=self.generation)

    def _score_meta_prompt(
        self, prompt: MetaPrompt, history: List[GenerationMetrics]
    ) -> float:
        """Score meta-prompt quality heuristically."""
        score = 0.5
        if len(prompt.prompt) > 200:
            score += 0.15
        if re.search(r"format|output|structure", prompt.prompt.lower()):
            score += 0.1
        if re.search(r"fail|error|mistake|weakness", prompt.prompt.lower()):
            score += 0.1
        if re.search(r"example|specific|concrete", prompt.prompt.lower()):
            score += 0.1
        if "{" in prompt.prompt:  # uses template variables
            score += 0.05
        return min(score, 1.0)
