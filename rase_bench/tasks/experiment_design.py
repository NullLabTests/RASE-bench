"""Experiment design tasks: agent must design a small experiment."""

import re
from typing import List

from .base_task import BaseTask, TaskResult


class DesignAblationStudy(BaseTask):
    """Design an ablation study for a hypothetical ML paper."""

    def __init__(self):
        super().__init__(
            task_id="exp_001",
            name="Design Ablation Study",
            description=(
                "Given a description of a new ML method, design an ablation study "
                "to isolate which component contributes most to performance."
            ),
            category="experiment_design",
        )

    def get_prompt(self) -> str:
        return (
            "TASK: A new method called 'AttentionMixer' for text classification uses:\n"
            "1. A BERT encoder\n"
            "2. Cross-attention between document sentences\n"
            "3. A learnable gating mechanism for sentence weighting\n"
            "4. A classification head\n\n"
            "Design a minimal ablation study (3-4 experiments) to determine which "
            "component is most important. For each experiment, state:\n"
            "- What you remove/modify\n"
            "- What you expect to happen\n"
            "- How you would interpret the result\n\n"
            "Be concise and practical."
        )

    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        score = 0.0
        # Check for ablation elements
        criteria = {
            r"ablati": "mentions ablation",
            r"baseline": "includes baseline",
            r"remov|without|w\/o|w\/out": "removes a component",
            r"cross.attent|gating": "mentions specific component",
            r"interpret|conclud|mean": "discusses interpretation",
            r"control|vary|isolate": "mentions experimental control",
        }
        for pattern, reason in criteria.items():
            if re.search(pattern, response.lower()):
                score += 1.0 / len(criteria)
        success = score >= 0.5
        return TaskResult(success, score, f"Ablation completeness: {score:.0%}")


class ProposeMetric(BaseTask):
    """Propose a novel evaluation metric for a research scenario."""

    def __init__(self):
        super().__init__(
            task_id="exp_002",
            name="Propose Evaluation Metric",
            description=(
                "Given a research scenario, propose a novel evaluation metric "
                "that captures something existing metrics miss."
            ),
            category="experiment_design",
        )

    def get_prompt(self) -> str:
        return (
            "TASK: In code generation from natural language, existing metrics like "
            "pass@k measure functional correctness but don't capture:\n"
            "- Code quality (readability, maintainability)\n"
            "- Efficiency (time/memory complexity)\n"
            "- Security (vulnerabilities)\n\n"
            "Propose a new composite metric that combines multiple quality axes. "
            "Explain:\n"
            "1. What axes you include and their weights\n"
            "2. How you would measure each axis practically\n"
            "3. Why this is better than using pass@k alone\n\n"
            "Keep it concrete - give an example scoring."
        )

    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        score = 0.0
        checks = {
            "weight|scale|normaliz": "scoring methodology",
            "readab|maintain|style": "quality axis",
            "secur|vulner|safe": "security axis",
            "effici|complex|speed|memory": "efficiency axis",
            "example|sample|illustr": "concrete example",
        }
        matched = 0
        for pattern, reason in checks.items():
            if re.search(pattern, response.lower()):
                matched += 1
        score = matched / len(checks)
        success = score >= 0.5
        return TaskResult(success, score, f"Metric completeness: {score:.0%} ({matched}/{len(checks)})")
