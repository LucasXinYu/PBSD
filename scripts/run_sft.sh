#!/bin/bash
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
# Positional arguments: [MODEL] [DATA_DIR] [OUTPUT_DIR]
MODEL_PATH=${1:-"$REPO_DIR/models/Qwen3-4B-Instruct-2507"}
DATASET_PATH=${2:-"$REPO_DIR/data"}
OUTPUT_DIR=${3:-"$REPO_DIR/output/sft/math"}

cd "$REPO_DIR"
. "$REPO_DIR/.venv/bin/activate"

# ---- CUDA libs (torch 2.8 + vllm/deepspeed need pip nvidia libs on the path) ----
SP="$REPO_DIR/.venv/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="$(echo $SP/nvidia/*/lib | tr ' ' ':'):$SP/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="$SP/nvidia/cublas/lib/libcublas.so.12:$SP/nvidia/cublas/lib/libcublasLt.so.12${LD_PRELOAD:+:$LD_PRELOAD}"
export CUDA_HOME=/usr/local/cuda-12.8
# Unversioned .so symlinks so DeepSpeed cpu_adam JIT link (-lcudart -lcurand ...) succeeds
# (system /usr/local/cuda-12.8/lib64 is empty on this box).
export LIBRARY_PATH="$REPO_DIR/cuda_link_libs${LIBRARY_PATH:+:$LIBRARY_PATH}"
# Long COT targets (~5-12k tokens) spike activation memory; reduce fragmentation.
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
# Only 2 GPUs on this box (scripts originally hardcoded 8).
export CUDA_VISIBLE_DEVICES=0,1
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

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

echo "Starting SFT training with:"
echo "Model Path: $MODEL_PATH"
echo "Dataset Path: $DATASET_PATH"
echo "Output Dir: $OUTPUT_DIR"
echo "Main Process Port: $MAIN_PROCESS_PORT"

# 1 epoch + frequent checkpoints: prior run showed full 1ep overtrains (Avg@8 collapses);
# early checkpoint (~150 steps) beats base. Keep save_steps small to enable early-stop eval.
accelerate launch \
    --config_file accelerate.yaml \
    --num_processes 2 \
    --gradient_accumulation_steps 8 \
    --main_process_port "${MAIN_PROCESS_PORT}" \
    sft_train.py \
    --model_name_or_path "$MODEL_PATH" \
    --dataset_name "$DATASET_PATH" \
    --attn_implementation sdpa \
    --learning_rate 5e-6 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 1 \
    --gradient_checkpointing \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --max_length 12000 \
    --logging_steps 10 \
    --save_steps 150
