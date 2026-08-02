#!/usr/bin/env bash
set -euo pipefail

export TRL_EXPERIMENTAL_SILENCE=1

# Positional arguments with default values
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODEL_NAME_OR_PATH=${1:-"Qwen/Qwen3-4B-Instruct-2507"}
DATASET_PATH=${2:-"$REPO_DIR/data"}
OUTPUT_DIR=${3:-"$REPO_DIR/output/pbsd/math"}

# Rollout length: long math CoT overflows 1024 tokens, so the teacher trajectory
# gets truncated before \boxed and poisons the preference target. 4k (raise to 8k
# if you still see truncation in the step dumps) fixes it.
GEN_MAX_NEW_TOKENS=${GEN_MAX_NEW_TOKENS:-4096}
# Thinking mode: Qwen3-4B-Instruct-2507 is the NON-thinking variant, so train with
# thinking disabled AND eval with --no_thinking so the two distributions match.
THINK_MODE=${THINK_MODE:-disabled}

# This box has 2 GPUs (upstream default assumed 8). Effective batch =
# NUM_GPUS * per_device(2) * GRAD_ACCUM. MAX_STEPS bounds each research round.
NUM_GPUS=${NUM_GPUS:-2}
GRAD_ACCUM=${GRAD_ACCUM:-8}
MAX_STEPS=${MAX_STEPS:-100}
SAVE_STEPS=${SAVE_STEPS:-50}
CVD=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NUM_GPUS-1)))}

# Research knobs (swept by the auto-research loop).
BETA=${BETA:-0.1}
LR=${LR:-1e-5}
PAIRWISE_LOSS=${PAIRWISE_LOSS:-logistic_gap}
CORRECTNESS_GATE=${CORRECTNESS_GATE:-True}
# Default to ZeRO-2 without CPU offload — upstream accelerate.yaml offloads the
# optimizer to CPU, whose cpu_adam extension fails to build here; plain DDP hits a
# device_map='auto' conflict. ZeRO-2 no-offload avoids both. Override via ACCEL_CONFIG.
ACCEL_CONFIG=${ACCEL_CONFIG:-$REPO_DIR/accelerate_zero2_nooffload.yaml}

# WandB: offline by default. To log online, `wandb login` yourself and set WANDB_MODE=online.
export WANDB_MODE="${WANDB_MODE:-offline}"

echo "Model Path: ${MODEL_NAME_OR_PATH}" >&2
echo "Dataset Path: ${DATASET_PATH}" >&2
echo "Output Dir: ${OUTPUT_DIR}" >&2

# Automatically get an idle port
MAIN_PROCESS_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')

mkdir -p "${OUTPUT_DIR}"

# Materialize a run-specific accelerate config so the DeepSpeed gradient-accumulation
# and process count always match the trainer args (this accelerate build rejects 'auto').
GEN_ACCEL="${OUTPUT_DIR}/accel.yaml"
sed -e "s/gradient_accumulation_steps:.*/gradient_accumulation_steps: ${GRAD_ACCUM}/" \
    -e "s/num_processes:.*/num_processes: ${NUM_GPUS}/" \
    "${ACCEL_CONFIG}" > "${GEN_ACCEL}"

echo "[run_pbsd] main_process_port=${MAIN_PROCESS_PORT}"

# 3. Start training using accelerate
CUDA_VISIBLE_DEVICES="${CVD}" accelerate launch \
  --config_file "${GEN_ACCEL}" \
  --num_processes "${NUM_GPUS}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  "${REPO_DIR}/pbsd_train.py" \
  --model_name_or_path "${MODEL_NAME_OR_PATH}" \
  --dataset_name "${DATASET_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --torch_dtype bfloat16 \
  --attn_implementation sdpa \
  --use_peft \
  --lora_r 64 \
  --lora_alpha 128 \
  --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --use_vllm True \
  --vllm_gpu_memory_utilization "${VLLM_MEM:-0.5}" \
  --vllm_mode "colocate" \
  --vllm_tensor_parallel_size 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --learning_rate "${LR}" \
  --logging_steps 1 \
  --max_length 20000 \
  --max_steps "${MAX_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --pairwise_loss_type "${PAIRWISE_LOSS}" \
  --teacher_generate_max_new_tokens "${GEN_MAX_NEW_TOKENS}" \
  --student_generate_max_new_tokens "${GEN_MAX_NEW_TOKENS}" \
  --temperature 1.1 \
  --top_p 0.95 \
  --top_k 20 \
  --beta "${BETA}" \
  --normalize_logprob_by_length "${NORMALIZE_LOGPROB:-False}" \
  --remove_unused_columns False \
  --correctness_gate "${CORRECTNESS_GATE}" \
  --teacher_use_reference "${TEACHER_USE_REFERENCE:-False}" \
  --teacher_think_mode "${THINK_MODE}" \
  --student_think_mode "${THINK_MODE}"