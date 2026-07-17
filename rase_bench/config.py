"""Configuration for RASE-Bench."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BenchmarkConfig:
    """Central configuration for a RASE-Bench run."""

    # --- Model ---
    model_backend: str = "ollama"       # "ollama" or "llamacpp"
    model_name: str = "qwen2.5:7b"      # Ollama model tag or GGUF path
    llamacpp_path: Optional[str] = None  # Path to llama.cpp server binary
    gguf_path: Optional[str] = None      # Path to .gguf file
    num_gpu_layers: int = 20            # GPU offload layers (0 = CPU only)
    n_ctx: int = 4096
    n_batch: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 2048

    # --- Evolution ---
    generations: int = 10
    population_size: int = 4            # Candidates per generation
    elites_kept: int = 1                # Number of best skills to keep
    mutation_rate: float = 0.3
    crossover_rate: float = 0.5

    # --- Collective ---
    num_debate_agents: int = 3
    debate_rounds: int = 2

    # --- Meta-evolution ---
    meta_evolution_enabled: bool = True
    meta_generations: int = 3           # How often to improve the improver

    # --- Tasks ---
    held_out_ratio: float = 0.2
    task_timeout: int = 120             # seconds per task
    max_task_attempts: int = 3

    # --- Logging ---
    log_dir: str = "results"
    verbose: bool = True
    seed: int = 42

    # --- Resource ---
    max_total_tokens: int = 10_000_000  # safety limit per run
    parallel_agents: int = 1            # >1 for multi-process debate

    def describe(self) -> str:
        lines = [
            f"Backend: {self.model_backend}",
            f"Model:   {self.model_name}",
            f"GPU layers: {self.num_gpu_layers}",
            f"Generations: {self.generations}",
            f"Population: {self.population_size}",
            f"Debate agents: {self.num_debate_agents}",
            f"Meta-evolution: {self.meta_evolution_enabled}",
        ]
        return "\n".join(lines)
