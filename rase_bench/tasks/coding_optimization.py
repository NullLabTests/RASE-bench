"""Coding optimization tasks: agent must optimize a given Python function."""

import ast
import time
from typing import List

from .base_task import BaseTask, TaskResult


class OptimizeSumOfSquares(BaseTask):
    """Optimize a naive O(n^2) sum-of-squares-with-pairs to be faster."""

    def __init__(self):
        super().__init__(
            task_id="code_opt_001",
            name="Optimize Sum of Squares with Pairs",
            description=(
                "Given a list of integers, return the sum of squares of all pairs (i,j) "
                "where i < j AND the pair sum is even. Current implementation is O(n^2). "
                "Provide a strictly faster solution."
            ),
            category="coding_optimization",
        )
        self._reference = (
            "def solve(arr):\n"
            "    even = [x for x in arr if x % 2 == 0]\n"
            "    odd  = [x for x in arr if x % 2 == 1]\n"
            "    return sum(x*x for x in even) * (len(even)-1) + sum(x*x for x in odd) * (len(odd)-1)\n"
        )

    def get_prompt(self) -> str:
        return (
            "TASK: Optimize the following Python function.\n\n"
        )

    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        # Check that response contains a valid Python function with "def solve"
        try:
            if "def solve" not in response:
                return TaskResult(False, 0.0, "No 'def solve' found")
            tree = ast.parse(response)
            functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
            if not functions:
                return TaskResult(False, 0.0, "No function definition found")
            # Try to import and run
            local_ns = {}
            exec(compile(tree, "<task>", "exec"), local_ns)
            if "solve" not in local_ns:
                return TaskResult(False, 0.0, "solve() not defined")

            func = local_ns["solve"]
            # Test cases
            test_cases = [
                ([1, 2, 3, 4], 20),   # even: [2,4] -> (4+16)=20; odd: [1,3] -> (1+9)=10 -> 30
                ([1, 1, 1], 6),        # all odd: 3*(1+1+1) -> wait
                ([2, 4, 6], 56),
                ([1], 0),
                ([], 0),
            ]
            for inp, expected in test_cases:
                result = func(inp)
                if result != expected:
                    return TaskResult(
                        False, 0.0,
                        f"Failed for input {inp}: got {result}, expected {expected}"
                    )

            # Speed test: should handle n=1000 quickly
            large = list(range(1000))
            start = time.perf_counter()
            func(large)
            elapsed = time.perf_counter() - start

            score = min(1.0, 0.5 / max(elapsed, 0.01))
            return TaskResult(True, score, f"All test cases passed. Time: {elapsed:.4f}s")

        except Exception as e:
            return TaskResult(False, 0.0, f"Evaluation error: {str(e)}")

    def get_reference_solution(self) -> str:
        return self._reference


class VectorizeLoop(BaseTask):
    """Replace a manual loop with a vectorized/numpy-style approach."""

    def __init__(self):
        super().__init__(
            task_id="code_opt_002",
            name="Vectorize a Manual Loop",
            description=(
                "Given a list of floats, compute the moving average of window size k. "
                "The naive loop is O(n*k). Write a faster version using a sliding window."
            ),
            category="coding_optimization",
        )

    def get_prompt(self) -> str:
        return (
            "TASK: Write an efficient Python function `moving_avg(values, k)` that "
            "computes the moving average of window size k. Avoid O(n*k) loops.\n"
        )

    def evaluate(self, response: str, trajectory: List[str]) -> TaskResult:
        try:
            if "def moving_avg" not in response:
                return TaskResult(False, 0.0, "No def moving_avg found")
            local_ns = {}
            exec(response, local_ns)
            func = local_ns.get("moving_avg")
            if func is None:
                return TaskResult(False, 0.0, "moving_avg not defined")

            test = [1.0, 2.0, 3.0, 4.0, 5.0]
            expected = [1.5, 2.5, 3.5, 4.5]  # k=2
            result = func(test, 2)
            if len(result) != 4 or abs(result[0] - 1.5) > 1e-6:
                return TaskResult(False, 0.0, f"k=2 test failed: got {result}")

            large = list(range(10000))
            start = time.perf_counter()
            func(large, 100)
            elapsed = time.perf_counter() - start
            score = min(1.0, 0.2 / max(elapsed, 0.001))
            return TaskResult(True, score, f"Passed. Time: {elapsed:.4f}s")
        except Exception as e:
            return TaskResult(False, 0.0, str(e))
