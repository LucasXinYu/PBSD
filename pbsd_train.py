import os
from dataclasses import dataclass, field
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer

from trl import (
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.experimental.gold import GOLDConfig

from pbsd_trainer import PBSDTrainer


os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")


@dataclass
class CustomScriptArguments(ScriptArguments):
    run_config: str | None = field(
        default=None,
        metadata={
            "help": "Run name for this experiment. If set, it will be appended to output_dir."
        },
    )
    pairwise_loss_type: str = field(
        default="logistic_gap",
        metadata={"help": "Pairwise loss type: 'logistic_gap', 'mse_to_zero', or 'mse'. "},
    )
    normalize_logprob_by_length: bool = field(
        default=False,
        metadata={"help": "If True, normalize completion sequence log-prob by completion length."},
    )
    teacher_generate_max_new_tokens: int = field(
        default=1024,
        metadata={"help": "Max new tokens for teacher completion generation y_t."},
    )
    student_generate_max_new_tokens: int = field(
        default=1024,
        metadata={"help": "Max new tokens for student completion generation y_s."},
    )
    dataset_name: str = field(
        default="./data",
        metadata={"help": "Path to the dataset directory. Default is the original math data."},
    )
    teacher_think_mode: str = field(
        default="auto",
        metadata={"help": "Teacher think mode: 'auto', 'enabled', or 'disabled'."},
    )
    student_think_mode: str = field(
        default="auto",
        metadata={"help": "Student think mode: 'auto', 'enabled', or 'disabled'."},
    )
    correctness_gate: bool = field(
        default=True,
        metadata={
            "help": "Only apply the preference on examples where the teacher rollout is "
            "correct and the student's is wrong (needs a gold `Answer`). Set False for "
            "the original ungated behavior."
        },
    )
    teacher_use_reference: bool = field(
        default=False,
        metadata={
            "help": "Let the teacher USE the reference solution (instead of being forbidden "
            "to copy). Raises teacher accuracy toward ~100% and makes the gate fire far more "
            "often with a higher-quality, always-boxed target."
        },
    )


if __name__ == "__main__":
    parser = TrlParser((CustomScriptArguments, GOLDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    is_main = os.environ.get("LOCAL_RANK", "0") == "0"

    if script_args.run_config:
        if not training_args.output_dir.endswith(script_args.run_config):
            training_args.output_dir = str(Path(training_args.output_dir) / script_args.run_config)

    if is_main:
        print("\n" + "=" * 80)
        print("[pbsd_train] parsed args")
        print(f"model_name_or_path={model_args.model_name_or_path}")
        print(f"output_dir={training_args.output_dir}")
        print(f"run_config={script_args.run_config}")
        print(f"pairwise_loss_type={script_args.pairwise_loss_type}")
        print(f"normalize_logprob_by_length={script_args.normalize_logprob_by_length}")
        print(
            f"teacher_generate_max_new_tokens={script_args.teacher_generate_max_new_tokens} | "
            f"student_generate_max_new_tokens={script_args.student_generate_max_new_tokens}"
        )
        print(f"dataset_name={script_args.dataset_name}")
        print(f"correctness_gate={script_args.correctness_gate}")
        print(f"teacher_think_mode={script_args.teacher_think_mode} | student_think_mode={script_args.student_think_mode}")
        # use_vllm and other vllm args are now natively in TRL configs (training_args/model_args)
        resolved_use_vllm = getattr(training_args, "use_vllm", getattr(model_args, "use_vllm", False))
        resolved_vllm_mode = getattr(training_args, "vllm_mode", getattr(model_args, "vllm_mode", "colocate"))
        resolved_vllm_tp = getattr(training_args, "vllm_tensor_parallel_size", getattr(model_args, "vllm_tensor_parallel_size", 1))
        resolved_vllm_mem = getattr(training_args, "vllm_gpu_memory_utilization", getattr(model_args, "vllm_gpu_memory_utilization", 0.9))

        print(
            f"use_vllm={resolved_use_vllm} | mode={resolved_vllm_mode} | "
            f"tp={resolved_vllm_tp} | mem_util={resolved_vllm_mem}"
        )
        print("=" * 80, flush=True)

    import torch

    if hasattr(model_args, "torch_dtype") and model_args.torch_dtype is not None:
        if isinstance(model_args.torch_dtype, str):
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            model_dtype = dtype_map.get(model_args.torch_dtype.lower(), torch.bfloat16)
        else:
            model_dtype = model_args.torch_dtype
    elif hasattr(model_args, "dtype") and model_args.dtype is not None:
        model_dtype = model_args.dtype
    else:
        model_dtype = torch.bfloat16

    if is_main:
        print(f"[pbsd_train] resolved torch dtype: {model_dtype}", flush=True)

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation or "flash_attention_2",
        torch_dtype=model_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )

    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs

    if not getattr(model_args, "use_peft", False):
        raise ValueError(
            "pbsd_train.py currently requires --use_peft so the teacher can be frozen by disabling adapters."
        )

    if is_main:
        print("[pbsd_train] loading tokenizer...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_main:
        print(
            f"[pbsd_train] tokenizer loaded (pad_token_id={tokenizer.pad_token_id}, eos_token_id={tokenizer.eos_token_id})",
            flush=True,
        )

    dataset_path = script_args.dataset_name
    
    if is_main:
        print(f"[pbsd_train] loading local dataset {dataset_path}...", flush=True)

    dataset = load_from_disk(dataset_path)
    # Handle both math data (only train split) and tooluse data (train and test splits)
    if "train" in dataset:
        train_dataset = dataset["train"]
    else:
        # For backward compatibility with datasets that don't have split names
        train_dataset = dataset

    if is_main:
        try:
            print(f"[pbsd_train] dataset loaded (train size={len(train_dataset)})", flush=True)
        except Exception:
            print("[pbsd_train] dataset loaded", flush=True)
        print("[pbsd_train] initializing trainer (model load happens here)...", flush=True)

    # Attach the extra settings directly to training_args so the trainer can read them.
    training_args.model_name_or_path = model_args.model_name_or_path
    training_args.dataset_name = dataset_path
    
    # use_vllm might be defined in training_args or model_args by newer TRL versions
    resolved_use_vllm = getattr(training_args, "use_vllm", getattr(model_args, "use_vllm", False))
    training_args.use_vllm = bool(resolved_use_vllm)
    
    training_args.vllm_mode = getattr(training_args, "vllm_mode", getattr(model_args, "vllm_mode", "colocate"))
    training_args.vllm_tensor_parallel_size = int(getattr(training_args, "vllm_tensor_parallel_size", getattr(model_args, "vllm_tensor_parallel_size", 1)))
    training_args.vllm_gpu_memory_utilization = float(getattr(training_args, "vllm_gpu_memory_utilization", getattr(model_args, "vllm_gpu_memory_utilization", 0.9)))
    training_args.vllm_enable_sleep_mode = bool(getattr(training_args, "vllm_enable_sleep_mode", getattr(model_args, "vllm_enable_sleep_mode", False)))
    training_args.vllm_guided_decoding_regex = getattr(training_args, "vllm_guided_decoding_regex", getattr(model_args, "vllm_guided_decoding_regex", None))

    trainer = PBSDTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        pairwise_loss_type=script_args.pairwise_loss_type,
        normalize_logprob_by_length=script_args.normalize_logprob_by_length,
        teacher_generate_max_new_tokens=script_args.teacher_generate_max_new_tokens,
        student_generate_max_new_tokens=script_args.student_generate_max_new_tokens,
        teacher_think_mode=script_args.teacher_think_mode,
        student_think_mode=script_args.student_think_mode,
        correctness_gate=script_args.correctness_gate,
        teacher_use_reference=script_args.teacher_use_reference,
    )

    if training_args.gradient_checkpointing and hasattr(trainer.model, "enable_input_require_grads"):
        trainer.model.enable_input_require_grads()

    # Auto-resume: if the output dir already has a checkpoint-* (e.g. after pausing for
    # an intermediate eval), continue from the latest one instead of restarting.
    from transformers.trainer_utils import get_last_checkpoint
    resume_ckpt = None
    if os.path.isdir(training_args.output_dir):
        resume_ckpt = get_last_checkpoint(training_args.output_dir)

    if is_main:
        if resume_ckpt:
            print(f"[pbsd_train] resuming from checkpoint: {resume_ckpt}", flush=True)
        print("[pbsd_train] trainer initialized; starting trainer.train()...", flush=True)

    trainer.train(resume_from_checkpoint=resume_ckpt)

    if is_main:
        print(f"[pbsd_train] training finished; saving to {training_args.output_dir}...", flush=True)

    trainer.save_model(training_args.output_dir)

    if is_main:
        print("[pbsd_train] done", flush=True)