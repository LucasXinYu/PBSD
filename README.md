<div align="center">

# PBSD: Preference-Based Self-Distillation for Large Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2605.05040-b31b1b.svg)](https://arxiv.org/abs/2605.05040)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Base: Qwen3-4B](https://img.shields.io/badge/Base-Qwen3--4B--Instruct-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

*A single model teaches itself: the student learns to prefer its own teacher-conditioned
trajectories — no separate teacher model, no reward model.*

</div>

<p align="center">
  <img src="concept.png" width="92%" alt="PBSD concept">
</p>

## Overview

**PBSD (Preference-Based Self-Distillation)** turns one model into both **student** and
**teacher**. The teacher sees a *correct reference solution* and produces a high-quality
trajectory; the student sees only the problem. Along the student's own on-policy rollouts, a
**sequence-level preference** loss teaches it to prefer the teacher's trajectory over its own —
distilling the teacher's privileged knowledge back into the student **without a separate teacher
model** (the teacher is the same model with its LoRA adapter disabled) and **without a reward
model**. Updates pass through a **correctness gate**: only when the teacher is right and the
student is wrong.

📄 **Paper:** [arXiv:2605.05040](https://arxiv.org/abs/2605.05040)

## Table of Contents
- [Methods](#methods)
- [Installation](#installation)
- [Data](#data)
- [Teacher-Completion Construction](#teacher-completion-construction)
- [Training](#training)
- [Evaluation](#evaluation)
- [Repository Structure](#repository-structure)
- [Citation](#citation)

## Methods

This repo implements three training methods that share the same data, generation and eval stack:

| Method | Entry | Objective |
|--------|-------|-----------|
| **SFT**  | `sft_train.py`  | supervised fine-tuning on reference solutions (baseline) |
| **GRPO** | `grpo_train.py` | GRPO RL with a correctness reward (baseline) |
| **PBSD** | `pbsd_train.py` | **preference-based self-distillation** — the student prefers the teacher trajectory over its own, gated on correctness |

PBSD uses LoRA so the teacher = the same model with the adapter disabled. In one step, for a
problem the student currently gets wrong:

1. the **student** (problem only) rolls out its own attempt `y_s`;
2. a **teacher** trajectory `y_t` is a correct, self-contained solution (generated on-policy by
   the reference-conditioned model, or a pre-built [best-of-N completion](docs/TEACHER_DATA.md));
3. a **correctness gate** keeps only *teacher-correct & student-wrong* examples;
4. a sequence-level preference loss pushes the student toward `y_t` and away from `y_s`.

## Installation

```bash
conda env create -f environment.yml && conda activate pbsd    # or: pip install -r requirements.txt
# optional faster attention (scripts otherwise default to --attn_implementation sdpa):
pip install flash-attn==2.8.3 --no-build-isolation
```

## Data

Datasets are loaded from a local disk dir (`save_to_disk`). The **math** set:

```python
from datasets import load_dataset
load_dataset("siyanzhao/Openthoughts_math_30k_opsd").save_to_disk("data")
```

Trainers / eval only need a `save_to_disk` directory with these columns:

| column | used by | meaning |
|--------|---------|---------|
| `problem` | all | the question (student input) |
| `solution` | SFT / PBSD | reference solution (a clean CoT works best as the teacher target) |
| `Answer` | GRPO reward · PBSD gate · eval | ground-truth final answer (checked with `math_verify`) |
| `messages` | SFT / PBSD tokenization | `[{"role":"user",...},{"role":"assistant",...}]` |
| `teacher_trajectory` | PBSD (optional) | pre-built best-of-N teacher completion |

Any instruction-tuned causal LM works as the base; experiments use `Qwen/Qwen3-4B-Instruct-2507`.

> A **tool-use** task is also scaffolded (experimental): `scripts/prepare_tooluse_data.py`,
> `eval/evaluate_tooluse.py`, and the `tooluse` branches in `grpo_train.py` / `data_collator.py`.
> The main focus of this repo is math reasoning.

## Teacher-Completion Construction

The quality of the teacher trajectory is the single most important input to PBSD. We build
**best-of-N, verified, self-contained** teacher completions and use them directly as the
preferred target `y_t`. The full method — prompt design, best-of-N + `math_verify` filtering,
reference-leakage removal, and a teacher-vs-reference analysis — is documented in
**[docs/TEACHER_DATA.md](docs/TEACHER_DATA.md)**.

```bash
# 1. hard subset of the training data
python scripts/make_hard_subset.py --out data_hard --min_tok_pct 60 --drop_sources math
# 2. best-of-N, correct + self-contained teacher completions (adds a `teacher_trajectory` column)
python scripts/build_teacher_data.py --data data_hard --bon 3 --out data_teacher
# 3. (optional) validate teacher quality
python scripts/check_teacher.py --data data_hard --num 100 --val_n 4
```

> The pre-built teacher-completion dataset is **released separately** and is not stored in this
> repo. The scripts above reproduce it from scratch.

## Training

Each launcher takes `[MODEL] [DATA_DIR] [OUTPUT_DIR]` and runs under `accelerate`.

```bash
bash scripts/run_sft.sh   Qwen/Qwen3-4B-Instruct-2507 ./data         ./output/sft
bash scripts/run_grpo.sh  Qwen/Qwen3-4B-Instruct-2507 ./data         ./output/grpo
bash scripts/run_pbsd.sh  Qwen/Qwen3-4B-Instruct-2507 ./data_teacher ./output/pbsd
```

`run_pbsd.sh` exposes the PBSD knobs as env vars:

```bash
CORRECTNESS_GATE=True TEACHER_USE_REFERENCE=True BETA=0.1 LR=3e-5 \
  MAX_STEPS=150 GEN_MAX_NEW_TOKENS=4096 THINK_MODE=disabled \
  bash scripts/run_pbsd.sh Qwen/Qwen3-4B-Instruct-2507 ./data_teacher ./output/pbsd
```

> **Hardware / config.** Experiments use **2×80GB** GPUs; `run_pbsd.sh` defaults
> (`NUM_GPUS=2`, `VLLM_MEM=0.5`, …) target that — override the env vars for other setups. Use
> **`accelerate_zero2_nooffload.yaml`** (the default); the CPU-offload `accelerate.yaml` needs to
> build the DeepSpeed `cpu_adam` extension, which fails to link on some machines.

## Evaluation

vLLM + `math_verify`; reports Pass@k / Avg@k / Majority@k:

```bash
python eval/evaluate_math.py --base_model Qwen/Qwen3-4B-Instruct-2507 \
    --checkpoint_dir ./output/pbsd \                # omit to eval the base model
    --dataset aime25 \                              # math500 | aime24 | aime25 | hmmt25 | amc23 | minerva
    --val_n 8 --no_thinking --tensor_parallel_size 2 \
    --max_model_len 32768 --max_new_tokens 8192 \
    --output_file eval/pbsd/aime25.json
```

Keep decode settings identical (e.g. `--no_thinking` for the non-thinking Instruct model) across
the base and every trained model so differences are attributable to the method, not decoding.

## Repository Structure

```
pbsd_train.py / pbsd_trainer.py      # PBSD: preference-based self-distillation
sft_train.py / grpo_train.py         # SFT / GRPO baselines
data_collator.py                     # builds the student/teacher prompt pair
verify_utils.py                      # shared math_verify correctness checks
accelerate_zero2_nooffload.yaml      # recommended training config (also .yaml / _zero3.yaml)
scripts/  run_{sft,grpo,pbsd}.sh, build_teacher_data.py, make_hard_subset.py,
          check_teacher.py, prepare_*.py, download_*.py
eval/     evaluate_math.py, evaluate_tooluse.py
docs/     TEACHER_DATA.md            # teacher-completion construction & analysis
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{yu2026pbsd,
  title   = {Preference-Based Self-Distillation for Large Language Models},
  author  = {Yu, Xin},
  journal = {arXiv preprint arXiv:2605.05040},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.05040}
}
```

## License

Released under the [MIT License](LICENSE).
