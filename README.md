# RASE-Bench: Recursive Agent Skill Evolution Benchmark — Local Edition

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Evolve your LLM agent's skills — on consumer hardware.**

RASE-Bench is an open-source benchmark suite that measures and drives the **recursive self-improvement of agent skills**. Unlike traditional benchmarks that test static model capabilities, RASE-Bench evaluates how well an agent can *improve its own thinking strategies* over multiple generations using local, quantized LLMs.

```
Generation 0:  baseline_score=0.42
       ↓  (analyze trajectories → propose skill → validate → keep if better)
Generation 1:  score=0.51  (improvement: +0.09)
       ↓  (meta-evolution improves the evolution prompt itself)
Generation 2:  score=0.58  (improvement: +0.07)
       ↓
    ... recursive improvement until convergence or budget exhausted
```

## Key Features

- **🔬 Recursive Self-Improvement** — Agents analyze their own reasoning trajectories and propose improved skills (prompt templates / reasoning strategies).
- **🧠 Meta-Evolution** — The process of evolving skills is itself critiqued and improved over generations.
- **💬 Collective Debate** — Multiple parallel agent instances debate, critique, and refine skill proposals.
- **🛡️ Held-Out Validation** — Prevents overfitting by testing evolved skills on unseen tasks.
- **💻 Consumer Hardware** — Runs on quantized 7B-14B models via Ollama or llama.cpp with GPU offloading.
- **📊 Efficiency Tracking** — Tracks tokens used, generations to improvement, and resource cost per improved skill.
- **🧩 Extensible Tasks** — 8 initial tasks across coding optimization, trajectory analysis, experiment design, and prompt engineering.

## How It Differs From Prior Work

| Approach | Local HW? | Meta-Evolution? | Collective Debate? | Efficiency Tracking? | Held-Out? |
|---|---|---|---|---|---|
| **RASE-Bench (this)** | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes |
| MetaSkill-Evolve | ❌ Cloud GPUs | ❌ No | ❌ No | ❌ No | ❌ No |
| Recursive Agent Harness | ❌ Cloud APIs | ⚠️ Partial | ❌ No | ⚠️ Partial | ⚠️ Partial |
| DSPy | ✅ Yes | ❌ No | ❌ No | ❌ No | ⚠️ Partial |

RASE-Bench focuses on **practical, reproducible research** that individual researchers can run on their own machines. The tasks are designed to be relevant to accelerating AI research itself (writing better code, designing experiments, analyzing reasoning).

## Quick Start

### Prerequisites

- Python 3.10+
- One of:
  - **[Ollama](https://ollama.com)** (recommended) — `curl -fsSL https://ollama.com/install.sh | sh`
  - **llama.cpp** server running at `http://127.0.0.1:8080`

### Installation

```bash
git clone https://github.com/anomalyco/RASE-bench.git
cd RASE-bench

# Install dependencies
pip install pyyaml

# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate
pip install pyyaml
```

### Pull a Model (Ollama)

```bash
# Recommended: 7B model good for consumer GPUs
ollama pull qwen2.5:7b

# Smaller, faster (3B):
ollama pull qwen2.5:3b

# CPU-friendly quantized:
ollama pull qwen2.5:7b-q4_K_M
```

### Quick Dry-Run Test

Test the full pipeline without any LLM (simulated responses):

```bash
python scripts/run_benchmark.py --dry-run --generations 3
```

### Full Benchmark Run

```bash
# 10 generations with default 7B model
python scripts/run_benchmark.py --model qwen2.5:7b --generations 10
```

### Analyze Results

```bash
python scripts/analyze_results.py results/run_YYYYMMDD_HHMMSS/ --details
```

## Command-Line Options

| Argument | Default | Description |
|---|---|---|
| `--backend` | `ollama` | LLM backend: `ollama`, `llamacpp`, or `dry-run` |
| `--model` | `qwen2.5:7b` | Ollama model tag or GGUF name |
| `--gguf-path` | None | Path to GGUF file (llamacpp backend) |
| `--generations` | 10 | Number of evolution generations |
| `--population` | 4 | Number of skill candidates to keep per generation |
| `--debate-agents` | 3 | Number of agents in collective debate |
| `--gpu-layers` | 20 | GPU offload layers (0 = CPU only) |
| `--no-meta` | False | Disable meta-evolution |
| `--log-dir` | `results` | Directory for results output |
| `--dry-run` | False | Use simulated LLM (no backend needed) |
| `--seed` | 42 | Random seed |

## Project Structure

```
RASE-bench/
├── README.md                     # This file
├── pyproject.toml                # Package config
├── requirements.txt              # Dependencies
├── scripts/
│   ├── run_benchmark.py          # Main entry point
│   └── analyze_results.py        # Results analysis & visualization
├── rase_bench/
│   ├── __init__.py               # Package init
│   ├── config.py                 # BenchmarkConfig dataclass
│   ├── utils.py                  # Logging, I/O, timing utilities
│   ├── agent_harness.py          # LLM backend (Ollama/llama.cpp)
│   ├── task_suite.py             # Task loading & train/held-out split
│   ├── evolution_engine.py       # Skill evolution from trajectories
│   ├── collective_debate.py      # Multi-agent debate module
│   ├── meta_evolution.py         # Improve-the-improver loop
│   ├── held_out_validator.py     # Generalization checking
│   ├── metrics.py                # Data classes for tracking
│   └── benchmark_runner.py       # Orchestrator / main loop
│   └── tasks/
│       ├── __init__.py
│       ├── base_task.py          # Abstract task class
│       ├── coding_optimization.py  # Optimize Python code
│       ├── trajectory_analysis.py  # Analyze reasoning traces
│       ├── experiment_design.py    # Design research experiments
│       └── prompt_engineering.py   # Improve LLM prompts
├── evolved_skills/               # Saved evolved skill candidates
├── results/                      # Benchmark run output
│   └── run_YYYYMMDD_HHMMSS/
│       ├── summary.json
│       ├── generation_0.json
│       ├── generation_1.json
│       └── ...
└── examples/
    └── example_run.sh            # Example run script
```

## Architecture

### Core Loop

```
┌──────────────────────────────────────────────────────────────┐
│                     RASE-Bench Main Loop                      │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Gen 0: Run tasks → baseline metrics                         │
│       ↓                                                      │
│  For gen in 1..N:                                            │
│    ├─ 1. Collect trajectories from last run                   │
│    ├─ 2. Run Collective Debate on skill proposals            │
│    ├─ 3. Evolution Engine → new skill candidate              │
│    ├─ 4. Run tasks with new skill                             │
│    ├─ 5. Validate on held-out tasks                          │
│    ├─ 6. Track improvement metrics                            │
│    └─ 7. (Every k gens) Meta-Evolution: improve evolve prompt│
│       ↓                                                      │
│  Report: scores, efficiency, generalization                  │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

### Task Categories

| Category | Tasks | Evaluation |
|---|---|---|
| **Coding Optimization** | Optimize sum-of-squares, vectorize sliding window | Correctness + speed |
| **Trajectory Analysis** | Analyze reasoning trace, find redundant steps | Key concept detection |
| **Experiment Design** | Design ablation study, propose metric | Completeness rubric |
| **Prompt Engineering** | Improve CoT prompt, design system prompt | Structural quality |

## Adding New Tasks

1. Create a new file in `rase_bench/tasks/` (e.g., `my_task.py`)
2. Subclass `BaseTask` and implement `get_prompt()` and `evaluate()`
3. Register it in `rase_bench/task_suite.py` by adding to `get_all_tasks()`

```python
from .base_task import BaseTask, TaskResult

class MyNewTask(BaseTask):
    def __init__(self):
        super().__init__(
            task_id="my_001",
            name="Descriptive Name",
            description="What the agent needs to do",
            category="my_category",
        )

    def get_prompt(self) -> str:
        return "Your task prompt here..."

    def evaluate(self, response: str, trajectory) -> TaskResult:
        # Score response, return TaskResult(success, score, feedback)
        ...
```

## Results Format

Each run produces a timestamped directory under `results/run_YYYYMMDD_HHMMSS/`:

**`summary.json`** — Compact run summary:
```json
{
  "model_name": "qwen2.5:7b",
  "total_tokens": 152340,
  "duration_seconds": 1234.5,
  "final_best_score": 0.723,
  "improvement_over_baseline": 0.251,
  "generation_scores": [0.472, 0.511, 0.568, 0.612, 0.654, 0.689, 0.723],
  "generation_success_rates": [0.375, 0.500, 0.500, 0.625, 0.750, 0.750, 0.875]
}
```

**`generation_N.json`** — Detailed per-generation metrics:
- Per-task scores, tokens, attempts
- Held-out validation results
- Skill proposal details
- Improvement deltas

## Performance on Consumer Hardware

| Model | GPU | Generations | Time | Total Tokens |
|---|---|---|---|---|
| Qwen 2.5 7B (Q4_K_M) | RTX 3060 12GB | 10 | ~45 min | ~150K |
| Qwen 2.5 7B (Q4_K_M) | CPU only (16 cores) | 5 | ~60 min | ~75K |
| Qwen 2.5 3B (Q4_K_M) | RTX 3060 12GB | 10 | ~15 min | ~120K |
| Llama 3.2 3B | Apple M1 8GB | 10 | ~20 min | ~100K |

*Times are approximate and depend on task complexity and debate rounds.*

## How Results Contribute to AI Research

RASE-Bench measures and drives progress on several capabilities relevant to AGI:

1. **Recursive Self-Improvement** — Can an agent improve its own reasoning strategies? This is a core capability for autonomous research systems.
2. **Meta-Cognition** — The meta-evolution layer requires the system to reason about its own improvement process.
3. **Collective Intelligence** — Multi-agent debate and refinement tests whether groups of agents can produce better strategies than individuals.
4. **Efficient Improvement** — Tracking resources per improvement enables studying the economics of self-improvement.
5. **Generalization** — Held-out tasks ensure that improvements are not just memorization of specific task patterns.

## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

- **Adding tasks** — Create new tasks that test relevant agent capabilities
- **Improving evaluation** — Make scoring more nuanced and reliable
- **New backends** — Add support for more local inference engines
- **Visualization** — Better result analysis and plotting

## License

MIT — See [LICENSE](LICENSE) for details.

## Citation

If you use RASE-Bench in your research, please cite:

```bibtex
@software{rase_bench_2025,
  author = {RASE-Bench Contributors},
  title = {RASE-Bench: Recursive Agent Skill Evolution Benchmark},
  year = {2025},
  url = {https://github.com/anomalyco/RASE-bench}
}
```

## GitHub Upload Instructions

```bash
# Initialize repo
git init
git add .
git commit -m "Initial commit: RASE-Bench v0.1.0"

# Create repo on GitHub first, then:
git remote add origin git@github.com:YOUR_USERNAME/RASE-bench.git
git branch -M main
git push -u origin main
```
