#!/bin/bash

# Positional arguments with default values
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODEL_PATH=${1:-"Qwen/Qwen3-4B-Instruct-2507"}
DATASET_PATH=${2:-"$REPO_DIR/data"}
OUTPUT_DIR=${3:-"$REPO_DIR/output/grpo/math"}

# WandB: offline by default. To log online, `wandb login` yourself and set WANDB_MODE=online.
export WANDB_MODE="${WANDB_MODE:-offline}"

# Dynamically find a free port for distributed training
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-}"
if [[ -z "${MAIN_PROCESS_PORT}" ]]; then
  MAIN_PROCESS_PORT="$(python - <<'PY'
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)"
fi

echo "Starting GRPO training with:"
echo "Model Path: $MODEL_PATH"
echo "Dataset Path: $DATASET_PATH"
echo "Output Dir: $OUTPUT_DIR"
echo "Main Process Port: $MAIN_PROCESS_PORT"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
    --config_file accelerate.yaml \
    --num_processes 8 \
    --gradient_accumulation_steps 4 \
    --main_process_port "${MAIN_PROCESS_PORT}" \
    grpo_train.py \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name "$DATASET_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 2 \
    --num_iterations 2 \
    --gradient_checkpointing \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --max_prompt_length 2048 \
    --max_completion_length 16000 \
    --num_generations 8 \
    --temperature 1.2 \
    --use_vllm \
    --use_peft \
    --vllm_mode colocate \
    --logging_steps 10 \
    --save_steps 20 \
    --beta 0.0 \
    --loss_type grpo \
    --scale_rewards group \
    --wandb_project PBSD