"""Collective debate module: multiple agent instances debate skill proposals."""

import random
from dataclasses import dataclass, field
from typing import Dict, List

from .agent_harness import LocalAgentHarness
from .config import BenchmarkConfig
from .evolution_engine import Skill


@dataclass
class DebateResult:
    proposals: List[str]
    critiques: List[str]
    final_proposal: str
    consensus_score: float
    tokens_used: int


class CollectiveDebate:
    """Runs multi-agent debate to improve skill proposals."""

    def __init__(self, config: BenchmarkConfig, harness: LocalAgentHarness):
        self.config = config
        self.harness = harness
        self.personas = [
            "You are a pragmatic engineer. Focus on concrete, implementable improvements.",
            "You are a rigorous scientist. Demand evidence and clear hypotheses.",
            "You are a creative innovator. Propose novel approaches.",
        ]

    def debate(
        self,
        current_skills: List[Skill],
        task_performance: Dict[str, dict],
        round_num: int = 0,
    ) -> DebateResult:
        """Run a debate round to improve skill proposals."""
        proposals = []
        critiques = []
        total_tokens = 0

        # Each agent proposes an improvement
        for i in range(self.config.num_debate_agents):
            persona = self.personas[i % len(self.personas)]
            prompt = self._build_proposal_prompt(persona, current_skills, task_performance)
            response = self.harness.query(
                prompt,
                system_prompt="You are participating in a skill design debate.",
            )
            proposals.append(response.text)
            total_tokens += response.tokens_used

        # Cross-critique phase
        for i, proposal in enumerate(proposals):
            critic_prompt = (
                f"Critique this skill proposal constructively:\n\n{proposal[:500]}\n\n"
                "Identify:\n"
                "1. One strength\n"
                "2. One weakness or missing aspect\n"
                "3. One concrete suggestion to improve it\n\n"
                "Be concise."
            )
            response = self.harness.query(
                critic_prompt,
                system_prompt="Provide constructive, specific feedback.",
            )
            critiques.append(response.text)
            total_tokens += response.tokens_used

        # Synthesize final proposal
        synthesis_prompt = self._build_synthesis_prompt(proposals, critiques)
        response = self.harness.query(
            synthesis_prompt,
            system_prompt="Synthesize the best ideas into a single improved skill.",
        )
        total_tokens += response.tokens_used
        final_proposal = response.text

        consensus = self._compute_consensus(proposals, critiques)

        return DebateResult(
            proposals=proposals,
            critiques=critiques,
            final_proposal=final_proposal,
            consensus_score=consensus,
            tokens_used=total_tokens,
        )

    def _build_proposal_prompt(
        self,
        persona: str,
        current_skills: List[Skill],
        task_performance: Dict[str, dict],
    ) -> str:
        skills_text = "\n".join(
            f"  - {s.name}: {s.description} (score: {s.score:.2f})"
            for s in current_skills[:3]
        )
        perf_lines = [
            f"  - {tid}: success={r.get('success', False)}, score={r.get('score', 0):.2f}"
            for tid, r in task_performance.items()
        ]
        perf_text = "\n".join(perf_lines[:5])

        return (
            f"{persona}\n\n"
            "Current agent skills:\n"
            f"{skills_text}\n\n"
            "Recent performance on task suite:\n"
            f"{perf_text}\n\n"
            "Propose ONE specific improvement to the agent's skill set. "
            "Format:\n"
            "SKILL NAME: <name>\n"
            "DESCRIPTION: <what it does>\n"
            "PROMPT: <the exact prompt template>\n"
        )

    def _build_synthesis_prompt(
        self, proposals: List[str], critiques: List[str]
    ) -> str:
        props = "\n---\n".join(p[:400] for p in proposals)
        crits = "\n---\n".join(c[:300] for c in critiques)
        return (
            f"PROPOSALS:\n{props}\n\n"
            f"CRITIQUES:\n{crits}\n\n"
            "Synthesize the best elements into a single, improved skill proposal. "
            "Output:\n"
            "SKILL NAME: <name>\n"
            "DESCRIPTION: <description>\n"
            "PROMPT: <prompt template>"
        )

    def _compute_consensus(self, proposals: List[str], critiques: List[str]) -> float:
        """Estimate consensus based on overlap in proposals."""
        words_sets = []
        for p in proposals:
            words = set(w.lower() for w in p.split() if len(w) > 4)
            words_sets.append(words)
        if len(words_sets) < 2:
            return 0.5
        overlaps = []
        for i in range(len(words_sets)):
            for j in range(i + 1, len(words_sets)):
                if words_sets[i] and words_sets[j]:
                    overlap = len(words_sets[i] & words_sets[j]) / min(
                        len(words_sets[i]), len(words_sets[j])
                    )
                    overlaps.append(overlap)
        return sum(overlaps) / len(overlaps) if overlaps else 0.5
