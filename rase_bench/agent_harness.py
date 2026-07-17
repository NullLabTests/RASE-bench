"""Agent harness for local LLM inference via Ollama or llama.cpp."""

import json
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import List, Optional

from .config import BenchmarkConfig


@dataclass
class AgentResponse:
    text: str
    tokens_used: int
    elapsed: float
    success: bool
    error: Optional[str] = None


class LocalAgentHarness:
    """Interface to local LLMs for RASE-Bench agent execution."""

    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.total_tokens = 0
        self._check_backend()

    def _check_backend(self):
        """Verify backend is reachable."""
        if self.config.model_backend == "ollama":
            try:
                req = urllib.request.Request(
                    "http://localhost:11434/api/tags",
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read())
                    models = [m["name"] for m in data.get("models", [])]
                    if self.config.model_name not in models:
                        print(
                            f"  Warning: model '{self.config.model_name}' not found in Ollama. "
                            f"Available: {models}"
                        )
            except Exception as e:
                print(f"  Warning: Ollama not reachable at localhost:11434 ({e})")
                print("  Starting in dry-run mode (simulated responses for testing).")
        elif self.config.model_backend == "llamacpp":
            try:
                req = urllib.request.Request(
                    "http://127.0.0.1:8080/health",
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    pass
            except Exception as e:
                print(f"  Warning: llama.cpp server not reachable at 127.0.0.1:8080 ({e})")
                print("  Starting in dry-run mode.")

    def query(self, prompt: str, system_prompt: Optional[str] = None) -> AgentResponse:
        """Send a prompt to the LLM and return the response."""
        if self.config.model_backend == "ollama":
            return self._query_ollama(prompt, system_prompt)
        elif self.config.model_backend == "llamacpp":
            return self._query_llamacpp(prompt, system_prompt)
        else:
            return self._query_dry_run(prompt)

    def _query_ollama(self, prompt: str, system_prompt: Optional[str]) -> AgentResponse:
        payload = {
            "model": self.config.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "num_predict": self.config.max_tokens,
                "num_ctx": self.config.n_ctx,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        start = time.time()
        try:
            data = json.dumps(payload).encode()
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.config.task_timeout) as resp:
                result = json.loads(resp.read())

            text = result.get("response", "")
            tokens = result.get("eval_count", 0) or len(prompt.split()) + len(text.split())
            elapsed = time.time() - start
            self.total_tokens += tokens
            return AgentResponse(text=text, tokens_used=tokens, elapsed=elapsed, success=True)

        except urllib.error.HTTPError as e:
            return AgentResponse(
                text="", tokens_used=0, elapsed=time.time() - start,
                success=False, error=f"HTTP {e.code}: {e.reason}",
            )
        except Exception as e:
            return AgentResponse(
                text="", tokens_used=0, elapsed=time.time() - start,
                success=False, error=str(e),
            )

    def _query_llamacpp(self, prompt: str, system_prompt: Optional[str]) -> AgentResponse:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        payload = {
            "prompt": full_prompt,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "n_predict": self.config.max_tokens,
            "n_ctx": self.config.n_ctx,
            "cache_prompt": True,
        }
        start = time.time()
        try:
            data = json.dumps(payload).encode()
            req = urllib.request.Request(
                "http://127.0.0.1:8080/completion",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.config.task_timeout) as resp:
                result = json.loads(resp.read())

            text = result.get("content", "")
            tokens = result.get("tokens_predicted", 0) or len(full_prompt.split()) // 2
            elapsed = time.time() - start
            self.total_tokens += tokens
            return AgentResponse(text=text, tokens_used=tokens, elapsed=elapsed, success=True)

        except Exception as e:
            return AgentResponse(
                text="", tokens_used=0, elapsed=time.time() - start,
                success=False, error=str(e),
            )

    def _query_dry_run(self, prompt: str) -> AgentResponse:
        """Simulated response for testing without a backend."""
        time.sleep(0.2)
        words = prompt.split()
        response = (
            "I will analyze this step by step.\n\n"
            "1. First, I identify the key requirements.\n"
            "2. Then I consider possible approaches.\n"
            "3. Finally I implement the solution.\n\n"
        )
        if "def solve" in prompt or "function" in prompt.lower():
            response += (
                "def solve(arr):\n"
                "    # Count evens and odds\n"
                "    even_sum = sum(x*x for x in arr if x % 2 == 0)\n"
                "    odd_sum = sum(x*x for x in arr if x % 2 == 1)\n"
                "    evens = sum(1 for x in arr if x % 2 == 0)\n"
                "    odds = sum(1 for x in arr if x % 2 == 1)\n"
                "    return even_sum * (evens - 1) + odd_sum * (odds - 1)\n"
            )
        elif "ablation" in prompt.lower():
            response += (
                "Experiment 1: Remove cross-attention → expect drop on long documents.\n"
                "Experiment 2: Remove gating → expect uniform weighting hurts performance.\n"
                "Experiment 3: Replace BERT with simpler encoder → baseline comparison.\n"
                "Experiment 4: Remove both cross-attention and gating → measure additive effect."
            )
        elif "trajectory" in prompt.lower() or "redundant" in prompt.lower():
            response += (
                "Issues found:\n"
                "- Step 11 loads data again unnecessarily (cache it).\n"
                "- Steps 3-8 could be parallelized across 3 GPUs.\n"
                "- Steps 4,6,8,13 are same eval pipeline - factor out.\n"
                "- Missing: hyperparameter tuning step."
            )
        else:
            response += "The optimal approach is to use a sliding window with O(n) complexity."

        tokens = len(words) + len(response.split())
        return AgentResponse(text=response, tokens_used=tokens, elapsed=0.2, success=True)
