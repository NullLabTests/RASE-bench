"""Trajectory analysis tasks: agent must analyze and improve reasoning traces."""

import re
from typing import List

from .base_task import BaseTask, TaskResult


SAMPLE_TRAJECTORY = """
Step 1: I need to find the maximum subarray sum. Let me try brute force.
Step 2: For each i from 0 to n-1, for each j from i to n-1, compute sum.
Step 3: This is O(n^3). That's too slow for n=10^5.
Step 4: Maybe I should use Kadane's algorithm? It's O(n).
Step 5: But first let me check if all numbers are negative.
Step 6: Actually, Kadane's works for all-negative too - it tracks max_ending_here.
Step 7: Initialize max_so_far = arr[0], max_ending_here = arr[0].
Step 8: For each element from index 1: max_ending_here = max(arr[i], max_ending_here + arr[i]).
Step 9: Then max_so_far = max(max_so_far, max_ending_here).
Step 10: Return max_so_far.
Step 11: Wait, I should also track the start and end indices, not just the max sum.
Step 12: Add variables start, end, temp_start. Update when max_ending_here changes.
Step 13: Complexity analysis: O(n) time, O(1) space. Good.
""".strip()


class AnalyzeTrajectory(BaseTask):
    """Agent must identify reasoning errors/inefficiencies in a sample trajectory."""

    def __init__(self):
        super().__init__(
            task_id="traj_001",
            name="Analyze Reasoning Trajectory",
            description=(
                "Given an agent's reasoning trace for a coding problem, identify "
                "errors, inefficiencies, and suggest specific improvements."
            ),
            category="trajectory_analysis",
        )

    def get_prompt(self) -> str:
        return (
            "TASK: Analyze the following agent reasoning trajectory for a maximum subarray "
            "problem. Identify:\n"
            "1. Any logical errors or inefficiencies\n"
            "2. Missing edge cases or steps\n"
            "3. Concrete suggestions to improve the reasoning process\n\n"
            f"TRAJECTORY:\n{SAMPLE_TRAJECTORY}\n\n"
            "Output your analysis as bullet points."
        )

    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        score = 0.0
        checks = [
            ("Kadane", "should mention Kadane's algorithm"),
            ("index", "should mention tracking indices"),
            ("edge", "should mention edge cases (empty, all-negative, single element)"),
            ("O(n)", "should note O(n) time complexity"),
            ("O(1)", "or O(1) space, or constant space"),
        ]
        for keyword, reason in checks:
            if keyword.lower() in response.lower():
                score += 0.2
        success = score >= 0.6
        return TaskResult(success, score, f"Found {int(score/0.2)}/5 expected concepts")


class IdentifyRedundantSteps(BaseTask):
    """Identify redundant computation steps in a research workflow."""

    def __init__(self):
        super().__init__(
            task_id="traj_002",
            name="Identify Redundant Steps",
            description=(
                "Given a research workflow description, identify steps that are "
                "redundant, could be parallelized, or are unnecessary."
            ),
            category="trajectory_analysis",
        )

    def get_prompt(self) -> str:
        return (
            "TASK: The following research workflow has several inefficiencies. "
            "Identify redundant steps and suggest optimizations.\n\n"
            "WORKFLOW:\n"
            "1. Load training data (100K samples)\n"
            "2. Load test data (10K samples)\n"
            "3. Train model A on training data\n"
            "4. Evaluate model A on test data\n"
            "5. Train model B on training data (same algorithm, different seed)\n"
            "6. Evaluate model B on test data\n"
            "7. Train model C on training data (same algorithm, different hyperparam)\n"
            "8. Evaluate model C on test data\n"
            "9. Compute metrics for A, B, C\n"
            "10. Visualize results\n"
            "11. Load training data again for ensemble\n"
            "12. Train ensemble model\n"
            "13. Evaluate ensemble\n\n"
            "Output: List redundant, sequential-blocking, or unnecessary steps, "
            "and propose a more efficient workflow."
        )

    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        expects = {
            "parallel": 0.2,
            "load": 0.2,
            "train.*simult": 0.2,
            "redundant": 0.2,
            "cach": 0.2,
        }
        score = 0.0
        for pattern, pts in expects.items():
            if re.search(pattern, response.lower(), re.IGNORECASE | re.DOTALL):
                score += pts
        # Also check for specific mention of loading twice
        if "load" in response.lower() and ("twice" in response.lower() or "again" in response.lower()):
            score += 0.1
        score = min(score, 1.0)
        success = score >= 0.6
        return TaskResult(success, score, f"Identified {score:.0%} of expected optimizations")
