<div align="center">
  <img src="docs/pbsd_banner.svg" width="100%" alt="PBSD banner" />

## Preference-Based Self-Distillation for Large Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2605.05040-b31b1b.svg)](https://arxiv.org/abs/2605.05040)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Base: Qwen3-4B](https://img.shields.io/badge/Base-Qwen3--4B--Instruct-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

**A university × TikTok research collaboration on efficient self-distillation, reasoning, and deployment-friendly post-training for large language models.**

PBSD turns a single model into both teacher and student, enabling reward-free preference optimization with strong performance on reasoning and tool-use tasks.

</div>

## Project Overview

PBSD is a research codebase for **Preference-Based Self-Distillation**, a post-training framework that replaces direct KL matching with a teacher-anchored preference objective. Instead of training a student to imitate a teacher token by token, PBSD lets the student learn from comparisons between its own rollout and a stronger teacher-conditioned trajectory.

This repository is organized as a full project stack rather than a minimal paper release. It includes:

- a unified training pipeline for **SFT**, **GRPO**, and **PBSD**
- scripts for **teacher-completion construction**
- reproducible **math evaluation** and **tool-use scaffolding**
- training configs for multi-GPU experiments
- analysis utilities for data quality and teacher behavior

## Project Snapshot

| Scope | Repository Signal |
|---|---|
| **Training stack** | Unified implementations of **SFT**, **GRPO**, and **PBSD** |
| **Data pipeline** | Best-of-N teacher construction, filtering, and validation scripts |
| **Evaluation** | Math evaluation with `math_verify` plus tool-use scaffolding |
| **Infrastructure** | Multi-config launch scripts and distributed training setup |

<p align="center">
  <img src="concept.png" width="92%" alt="PBSD concept">
</p>

## Collaboration Context

This repository is part of a broader **academic-industry collaboration** on scalable and deployment-friendly post-training for large language models, with a focus on:

- efficient self-distillation without an external reward model
- reasoning-oriented post-training on hard math data
- tool-use and broader downstream generalization
- reproducible infrastructure for research iteration

## Why PBSD

Traditional on-policy self-distillation methods rely on KL matching to push the student toward the teacher distribution. In practice, this can make optimization brittle and can over-constrain the student to imitate surface-form behavior.

PBSD addresses this by shifting the target from **distribution matching** to **preference alignment**:

- the **student** sees only the original problem
- the **teacher** sees privileged information and produces a stronger trajectory
- the model is optimized to prefer the teacher trajectory over the student trajectory
- no separate teacher model is required
- no learned reward model is required

## Highlights

| Theme | What This Repo Provides |
|---|---|
| **Method** | A unified implementation of **PBSD**, **SFT**, and **GRPO** under the same data and evaluation stack |
| **Efficiency** | Single-model teacher-student setup with LoRA, avoiding a separate teacher model |
| **Data Pipeline** | Verified, best-of-N, self-contained teacher-completion construction |
| **Evaluation** | Math evaluation with `math_verify`, plus scaffolding for tool-use experiments |
| **Project Scale** | Training code, data preparation, teacher analysis, and multi-config launch scripts in one repo |

## Why This Repo Looks Bigger Than a Paper Release

This repository is designed to function as a **full research project workspace**, not just a minimal artifact drop. It combines:

- method implementation
- data generation and curation
- evaluation and teacher analysis
- launcher scripts for large-GPU training
- infrastructure for extending from math reasoning to tool-use settings

## Quick Links

- **Paper:** [Preference-Based Self-Distillation for Large Language Models](https://arxiv.org/abs/2605.05040)
- **Teacher data notes:** [docs/TEACHER_DATA.md](docs/TEACHER_DATA.md)
- **PBSD training entry:** [`pbsd_train.py`](pbsd_train.py)
- **Trainer implementation:** [`pbsd_trainer.py`](pbsd_trainer.py)
- **Math evaluation:** [`eval/evaluate_math.py`](eval/evaluate_math.py)

## Repository at a Glance

This repo implements three training methods that share the same generation and evaluation stack:

| Method | Entry | Objective |
|---|---|---|
| **SFT** | `sft_train.py` | supervised fine-tuning on reference solutions |
| **GRPO** | `grpo_train.py` | GRPO with a correctness reward |
| **PBSD** | `pbsd_train.py` | preference-based self-distillation with correctness gating |

PBSD uses LoRA so the teacher is the **same base model** with the adapter disabled. In one training step, for a problem the student currently gets wrong:

1. the **student** rolls out its own attempt `y_s`
2. the **teacher** produces a correct, self-contained trajectory `y_t`
3. a **correctness gate** keeps only teacher-correct and student-wrong examples
4. a **sequence-level preference loss** pushes the student toward `y_t` and away from `y_s`

## Table of Contents

- [Installation](#installation)
- [Data](#data)
- [Teacher-Completion Construction](#teacher-completion-construction)
- [Training](#training)
- [Evaluation](#evaluation)
- [Repository Structure](#repository-structure)
- [Citation](#citation)

## Installation

```bash
conda env create -f environment.yml && conda activate pbsd
# or: pip install -r requirements.txt

# optional faster attention (scripts otherwise default to --attn_implementation sdpa)
pip install flash-attn==2.8.3 --no-build-isolation
```

## Data

Datasets are loaded from a local disk directory via `save_to_disk`. The main release is built around **math reasoning**:

```python
from datasets import load_dataset
load_dataset("siyanzhao/Openthoughts_math_30k_opsd").save_to_disk("data")
```

Trainers and evaluation scripts only require a `save_to_disk` directory with the following columns:

| Column | Used By | Meaning |
|---|---|---|
| `problem` | all | the question shown to the student |
| `solution` | SFT / PBSD | reference solution used as the teacher target |
| `Answer` | GRPO reward / PBSD gate / eval | ground-truth final answer checked with `math_verify` |
| `messages` | SFT / PBSD tokenization | chat-style message list |
| `teacher_trajectory` | PBSD (optional) | pre-built best-of-N teacher completion |

Any instruction-tuned causal LM can be used as the base. Our experiments use `Qwen/Qwen3-4B-Instruct-2507`.

> A tool-use task is also scaffolded in this repo through `scripts/prepare_tooluse_data.py`, `eval/evaluate_tooluse.py`, and the `tooluse` branches in `grpo_train.py` and `data_collator.py`. The main focus of the current release remains math reasoning.

## Teacher-Completion Construction

The quality of the teacher trajectory is the single most important input to PBSD. We build **best-of-N, verified, self-contained** teacher completions and use them directly as the preferred target `y_t`.

The full construction pipeline, including prompt design, best-of-N generation, `math_verify` filtering, reference-leakage removal, and teacher-vs-reference analysis, is documented in [docs/TEACHER_DATA.md](docs/TEACHER_DATA.md).

```bash
# 1. hard subset of the training data
python scripts/make_hard_subset.py --out data_hard --min_tok_pct 60 --drop_sources math

# 2. build correct + self-contained teacher completions
python scripts/build_teacher_data.py --data data_hard --bon 3 --out data_teacher

# 3. optional teacher-quality validation
python scripts/check_teacher.py --data data_hard --num 100 --val_n 4
```

> The pre-built teacher-completion dataset is released separately and is not stored in this repository. The scripts above reproduce it from scratch.

## Training

Each launcher takes `[MODEL] [DATA_DIR] [OUTPUT_DIR]` and runs under `accelerate`.

```bash
bash scripts/run_sft.sh   Qwen/Qwen3-4B-Instruct-2507 ./data         ./output/sft
bash scripts/run_grpo.sh  Qwen/Qwen3-4B-Instruct-2507 ./data         ./output/grpo
bash scripts/run_pbsd.sh  Qwen/Qwen3-4B-Instruct-2507 ./data_teacher ./output/pbsd
```

`run_pbsd.sh` exposes the main PBSD knobs as environment variables:

```bash
CORRECTNESS_GATE=True TEACHER_USE_REFERENCE=True BETA=0.1 LR=3e-5 \
  MAX_STEPS=150 GEN_MAX_NEW_TOKENS=4096 THINK_MODE=disabled \
  bash scripts/run_pbsd.sh Qwen/Qwen3-4B-Instruct-2507 ./data_teacher ./output/pbsd
```

> **Hardware note.** Our experiments use **2×80GB GPUs**. The default values in `run_pbsd.sh` and `accelerate_zero2_nooffload.yaml` are tuned for that setup. Override the environment variables if you are using a different machine configuration.

## Evaluation

The main evaluation path uses vLLM together with `math_verify` and reports Pass@k, Avg@k, and Majority@k.

```bash
python eval/evaluate_math.py --base_model Qwen/Qwen3-4B-Instruct-2507 \
    --checkpoint_dir ./output/pbsd \
    --dataset aime25 \
    --val_n 8 --no_thinking --tensor_parallel_size 2 \
    --max_model_len 32768 --max_new_tokens 8192 \
    --output_file eval/pbsd/aime25.json
```

Keep decode settings identical across the base model and all trained checkpoints so that observed differences come from the training method rather than decoding changes.

## Repository Structure

```text
pbsd_train.py / pbsd_trainer.py      PBSD training entry and trainer
sft_train.py / grpo_train.py         SFT and GRPO baselines
data_collator.py                     student-teacher prompt construction
verify_utils.py                      shared correctness checks
accelerate_zero2_nooffload.yaml      recommended training config
scripts/                             launchers, data prep, teacher construction, downloads
eval/                                math and tool-use evaluation
docs/                                teacher-data construction and analysis notes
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

---

## TODO / 交接（Handoff）：补齐 baseline 对比，凸显 PBSD 优势

> 给接手同事及其 agent：本节是当前最优先的交接清单。核心目标不是再堆新方法，而是**补齐 baseline 对比**，用同一协议证明 PBSD 的优势，尤其两点：**(1) unforgetting（OOD 能力不退化）** 与 **(2) 生成序列长度（sequence length）**。投稿节点：**ACL ARR，2027 年 1 月 4 日**。

### 现状（已有什么、还缺什么）

- PBSD 已胜过目前已纳入的 baseline：Qwen3-4B 数学 **64.5 vs OPSD 63.5**；tool **60.6 vs 53.9**。
- **尚未对比**：SDPO、AntiSD——这是审稿人最可能追问的缺口，必须补。
- OOD 目前仅 **+0.33pp，p=0.495，不显著**——不能据此宣称 unforgetting 已成立，需要更完整的 OOD 评测与置信区间。
- 长度目前不占优：AvgTok **8085 → 8348–8403**，truncation rate 上升——需要如实量化，并分析长度与准确率的关系，不能回避。
- 已有结果与文件：Hugging Face **`lucas1026/pbsd-iclr2027-results`**；本仓库的 `docs/`（`reproducibility.md`、`results_manifest.md`、`ood_eval.md`、`hyperparameters.md`）、`evaluation/`、`scripts/`、`training/`。先读这些再动手，避免重复已有实验。

### 要补齐 / 确认的 baseline（同一协议）

- [ ] **SDPO**（arXiv:2601.20802）——新增，头对头对比。
- [ ] **AntiSD**（negative teacher）——新增，头对头对比。
- [ ] **OPSD**（arXiv:2601.18734）——确认已有结果可与新实验直接并表。
- [ ] **SDFT**（arXiv:2601.19897）——确认已有结果可与新实验直接并表。
- [ ] **SRPO**、**GRPO/DAPO**、**SFT**——确认齐全且协议一致。
- [ ] 所有方法严格对齐：相同 prompts、rollouts、tokens、训练 steps、teacher cost、tuning 预算；任何一项对不齐都要在表注中披露，不得默默占便宜。

### 实验清单（按顺序做）

1. [ ] **SDPO + AntiSD 头对头**：同一协议，先在 **Qwen3-4B** 上跑通并出表，再决定是否扩到其他规模；与 PBSD/OPSD 放在同一张主表。
2. [ ] **Unforgetting（OOD 不退化）**：评测 OOD **Macro-4 / GPQA-D**，对比 **base vs PBSD vs OPSD/SDPO**，报告差值、**95% CI** 与显著性；目标是证明 PBSD 至少不退化、 ideally 优于会遗忘的 baseline。若仍不显著，如实写明并扩大样本/任务，不要只挑有利子集。
3. [ ] **生成序列长度**：报告 **AvgTok、truncation rate、length vs accuracy**（含分桶或曲线），PBSD vs 各 baseline；解释 8085 → 8348–8403 的增长来自哪里、是否换来准确率、截断是否伤害得分。
4. [ ] **补齐占位符**：为 ACL ARR（2027-01-04）填好所有 **CI** 与 **cost/token disclosure** 占位符（teacher 调用、rollout/token 总量、训练步数、tuning 次数与成本），主表与附录口径一致。

### 从哪里开始

1. 先读 `docs/reproducibility.md` 与 `docs/results_manifest.md`，再从 HF `lucas1026/pbsd-iclr2027-results` 拉已有结果，确认哪些数字可直接复用、哪些必须重跑。
2. 复用 `training/` 与 `scripts/` 的现有入口新增 SDPO/AntiSD 配置，不要另起一套不兼容的 pipeline；评测统一走 `evaluation/` 与 `docs/ood_eval.md`。
3. 每跑完一组就把配置、日志路径、原始结果文件回填到 results manifest，并同步更新本节勾选状态。

### 成功标准（Definition of Done）

- [ ] 主表中 PBSD 与 SDPO、AntiSD、OPSD、SDFT、SRPO、GRPO/DAPO、SFT 同协议并列，无缺格、无不可比数字。
- [ ] Unforgetting 有 OOD Macro-4/GPQA-D 的 base/PBSD/OPSD/SDPO 对比 + CI，结论与显著性一致。
- [ ] 长度有 AvgTok、truncation rate、length-vs-accuracy 的完整对比与解释。
- [ ] CI 与 cost/token disclosure 占位符全部填完，可直接支撑 ACL ARR 2027-01-04 投稿。
