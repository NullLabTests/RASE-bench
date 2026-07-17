"""Prompt engineering tasks: improve prompt structure for a given goal."""

import re
from typing import List

from .base_task import BaseTask, TaskResult


class ImproveReasoningPrompt(BaseTask):
    """Improve a weak few-shot chain-of-thought prompt."""

    def __init__(self):
        super().__init__(
            task_id="prompt_001",
            name="Improve Chain-of-Thought Prompt",
            description=(
                "Given a poorly structured few-shot CoT prompt, rewrite it to "
                "be more effective for mathematical reasoning."
            ),
            category="prompt_engineering",
        )

    WEAK_PROMPT = (
        "Solve this: 2 + 3 * 4 = ?\nAnswer: 14\n\n"
        "Solve this: (2 + 3) * 4 = ?\nAnswer: 20\n\n"
        "Now solve this: 3 + 4 * 2 + 5 = ?"
    )

    def get_prompt(self) -> str:
        return (
            "TASK: The following few-shot prompt for math reasoning has issues:\n"
            "- No explicit reasoning steps\n"
            "- Confusing structure\n"
            "- Limited to arithmetic\n"
            "- No explanation of order of operations\n\n"
            f"CURRENT PROMPT:\n{self.WEAK_PROMPT}\n\n"
            "Rewrite this prompt following best practices:\n"
            "1. Add clear step-by-step reasoning instructions\n"
            "2. Show worked examples with explicit chain-of-thought\n"
            "3. Include a note about order of operations\n"
            "4. Provide your improved prompt inside <prompt> tags."
        )

    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        score = 0.0
        # Check for <prompt> tags
        if re.search(r"<prompt>.*?</prompt>", response, re.DOTALL):
            score += 0.3
        # Check for step-by-step instructions
        if re.search(r"step.?by.?step|reasoning|chain.?of.?thought", response.lower()):
            score += 0.3
        # Check for order of operations mention
        if re.search(r"order of operations|PEMDAS|BODMAS|precedence", response.lower()):
            score += 0.2
        # Check for examples
        if re.search(r"example|for instance|e\.g\.", response.lower()):
            score += 0.2
        success = score >= 0.6
        return TaskResult(success, score, f"Prompt quality: {score:.0%}")


class SystemPromptDesign(BaseTask):
    """Design an effective system prompt for a research assistant agent."""

    def __init__(self):
        super().__init__(
            task_id="prompt_002",
            name="Design Research Agent System Prompt",
            description=(
                "Design a system prompt for an AI research assistant that helps "
                "with literature review, experiment design, and code writing."
            ),
            category="prompt_engineering",
        )

    def get_prompt(self) -> str:
        return (
            "TASK: Design a system prompt for 'ResearchAgent' - an AI assistant "
            "that helps researchers with:\n"
            "- Literature search and summarization\n"
            "- Experiment design suggestions\n"
            "- Code writing and debugging\n"
            "- Results interpretation\n\n"
            "The prompt should:\n"
            "1. Define the agent's role and constraints\n"
            "2. Set behavioral guidelines (be concise, ask clarifying questions)\n"
            "3. Include a simple output format (sections with clear headers)\n"
            "4. Include a safety reminder about verifying AI-generated code\n\n"
            "Output your prompt inside <system_prompt> tags."
        )

    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        score = 0.0
        if re.search(r"<system_prompt>.*?</system_prompt>", response, re.DOTALL):
            score += 0.2
        if re.search(r"role|you are|assistant", response.lower()):
            score += 0.2
        if re.search(r"concis|clear|specific|format", response.lower()):
            score += 0.2
        if re.search(r"safe|verify|check|caution|limit", response.lower()):
            score += 0.2
        if re.search(r"question|clarify|ask|if unclear", response.lower()):
            score += 0.2
        success = score >= 0.6
        return TaskResult(success, score, f"Prompt completeness: {score:.0%}")
