import random
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils import is_peft_model
from datasets import Dataset
from transformers.data.data_collator import DataCollator
from transformers.feature_extraction_utils import FeatureExtractionMixin
from transformers.generation.configuration_utils import GenerationConfig
from transformers.image_processing_utils import BaseImageProcessor
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from trl.experimental.gold.gold_config import GOLDConfig
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.utils import disable_dropout_in_model

from data_collator import SelfDistillationDataCollator
from verify_utils import is_correct


class PBSDTrainer(SFTTrainer):
    _tag_names = ["trl", "pbsd"]
    _name = "PBSD"

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        required_columns = [
            "problem",
            "solution",
            "question",
            "answer",
            "prompt",
            "response",
            "input",
            "output",
            "completion",
        ]
        if self._signature_columns is None:
            self._signature_columns = required_columns
        else:
            for column in required_columns:
                if column not in self._signature_columns:
                    self._signature_columns.append(column)

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | str | None = None,
        args: GOLDConfig | None = None,
        data_collator: DataCollator | None = None,  # type: ignore
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        processing_class: (
            PreTrainedTokenizerBase | BaseImageProcessor | FeatureExtractionMixin | ProcessorMixin | None
        ) = None,
        peft_config=None,
        pairwise_loss_type: str = "logistic_gap",
        normalize_logprob_by_length: bool = False,
        teacher_generate_max_new_tokens: int | None = None,
        student_generate_max_new_tokens: int | None = None,
        teacher_think_mode: str = "auto",
        student_think_mode: str = "auto",
        correctness_gate: bool = True,
        teacher_use_reference: bool = False,
    ):
        if args is None:
            raise ValueError("PBSDTrainer requires args")
        if processing_class is None:
            raise ValueError("PBSDTrainer requires processing_class (tokenizer)")

        if data_collator is None:
            dataset_name = getattr(args, "dataset_name", "")
            data_collator = SelfDistillationDataCollator(
                tokenizer=processing_class,
                max_length=args.max_length,
                reason_first=False,
                dataset_name=dataset_name,
                student_think_mode=student_think_mode,
                teacher_think_mode=teacher_think_mode,
                teacher_use_reference=teacher_use_reference,
            )

        super().__init__(
            model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            peft_config=peft_config,
        )

        if args.disable_dropout:
            disable_dropout_in_model(self.model)

        if pairwise_loss_type not in {"logistic_gap", "mse_to_zero", "mse"}:
            raise ValueError(f"Unknown pairwise_loss_type: {pairwise_loss_type}")
        self.pairwise_loss_type = pairwise_loss_type
        self.normalize_logprob_by_length = bool(normalize_logprob_by_length)
        self.teacher_think_mode = teacher_think_mode
        self.student_think_mode = student_think_mode
        # Correctness gate: only apply the preference (push student toward teacher) on
        # examples where the teacher trajectory is correct and the student's is wrong.
        # Prevents demoting already-correct student trajectories or imitating a bad/
        # truncated teacher trajectory.
        self.correctness_gate = bool(correctness_gate)
        self._is_tooluse = "tooluse" in str(getattr(args, "dataset_name", "")).lower()

        self.teacher_generate_max_new_tokens = (
            int(teacher_generate_max_new_tokens)
            if teacher_generate_max_new_tokens is not None
            else int(getattr(args, "max_completion_length", 1024))
        )
        self.student_generate_max_new_tokens = (
            int(student_generate_max_new_tokens)
            if student_generate_max_new_tokens is not None
            else int(getattr(args, "max_completion_length", 1024))
        )

        if not is_peft_model(self.model):
            raise ValueError(
                "PBSDTrainer currently requires use_peft=True so the teacher can be frozen "
                "by disabling adapters (base model remains fixed while LoRA updates)."
            )

        self._teacher_generation_config = self._build_generation_config(self.teacher_generate_max_new_tokens)
        self._student_generation_config = self._build_generation_config(self.student_generate_max_new_tokens)

        self._debug_printed_first_step = False
        self._last_vllm_sync_step = None
        self._student_lora_request = None

        self.use_vllm = getattr(args, "use_vllm", False)
        if self.use_vllm:
            from trl.import_utils import is_vllm_available

            if not is_vllm_available():
                raise ImportError("vLLM is not available and use_vllm is set to True.")

            import os
            import tempfile

            from trl.trainer.utils import ensure_master_addr_port
            from vllm import LLM
            from vllm.lora.request import LoRARequest

            self.vllm_mode = getattr(args, "vllm_mode", "colocate")
            self.vllm_tensor_parallel_size = getattr(args, "vllm_tensor_parallel_size", 1)
            self.vllm_gpu_memory_utilization = getattr(args, "vllm_gpu_memory_utilization", 0.9)
            self.vllm_enable_sleep_mode = getattr(args, "vllm_enable_sleep_mode", False)
            self.vllm_guided_decoding_regex = getattr(args, "vllm_guided_decoding_regex", None)

            if self.vllm_mode == "colocate":
                if self.accelerator.num_processes % self.vllm_tensor_parallel_size != 0:
                    raise ValueError("vllm_tensor_parallel_size must divide world size evenly.")

                if self.vllm_tensor_parallel_size > 1:
                    import torch.distributed

                    self.vllm_tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [
                            list(range(i * self.vllm_tensor_parallel_size, (i + 1) * self.vllm_tensor_parallel_size))
                            for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)
                        ]
                    )

                os.environ["RANK"] = str(self.accelerator.process_index)
                os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
                os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
                ensure_master_addr_port()

                model_name = getattr(self.args, "model_name_or_path", None)
                if model_name is None and hasattr(self.model, "config"):
                    model_name = getattr(self.model.config, "_name_or_path", None)
                if model_name is None:
                    raise ValueError("Could not resolve model_name_or_path for vLLM initialization.")

                max_lora_rank = 64
                if is_peft_model(self.model):
                    for config in self.model.peft_config.values():
                        if hasattr(config, "r"):
                            max_lora_rank = max(max_lora_rank, int(config.r))

                # Reserve room for generated tokens: prompts can be up to max_length, and we
                # then append up to max_new_tokens. Without headroom, prompt+generation overflows
                # max_model_len and vLLM errors/truncates.
                gen_headroom = max(self.teacher_generate_max_new_tokens, self.student_generate_max_new_tokens)
                vllm_max_model_len = int(args.max_length) + int(gen_headroom)

                self.vllm_engine = LLM(
                    model=model_name,
                    tensor_parallel_size=self.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps * 2,
                    max_model_len=vllm_max_model_len,
                    distributed_executor_backend="external_launcher",
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    enable_sleep_mode=self.vllm_enable_sleep_mode,
                    enable_lora=True,
                    max_loras=1,
                    max_lora_rank=max_lora_rank,
                )

                if self.vllm_enable_sleep_mode:
                    self.vllm_engine.sleep(level=2)
                self.accelerator.wait_for_everyone()

                self.vllm_lora_tmp_dir = os.path.join(self.args.output_dir, "vllm_lora_tmp")
                if self.accelerator.is_main_process:
                    os.makedirs(self.vllm_lora_tmp_dir, exist_ok=True)
                self.accelerator.wait_for_everyone()
                self.vllm_lora_id = 1
                self._student_lora_request = LoRARequest("student_lora", self.vllm_lora_id, self.vllm_lora_tmp_dir)
            else:
                raise ValueError(f"vllm_mode '{self.vllm_mode}' not supported for PBSD yet.")

    def _build_generation_config(self, max_new_tokens: int) -> GenerationConfig:
        temperature = float(getattr(self.args, "temperature", 1.0))
        top_p = float(getattr(self.args, "top_p", 1.0))
        top_k = int(getattr(self.args, "top_k", 0))

        cfg = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            use_cache=False,
        )
        if top_k > 0:
            cfg.top_k = top_k
        if hasattr(self.args, "presence_penalty"):
            cfg.presence_penalty = float(getattr(self.args, "presence_penalty", 0.0))
        if hasattr(self.model.generation_config, "eos_token_id") and self.model.generation_config.eos_token_id is not None:
            cfg.eos_token_id = self.model.generation_config.eos_token_id

        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        if pad_token_id is not None:
            cfg.pad_token_id = int(pad_token_id)
        elif hasattr(self.model.generation_config, "pad_token_id") and self.model.generation_config.pad_token_id is not None:
            cfg.pad_token_id = self.model.generation_config.pad_token_id

        return cfg

    def _teacher_context(self):
        return self.accelerator.unwrap_model(self.model).disable_adapter()

    @staticmethod
    def _completion_attention_mask(completion_ids: torch.Tensor, pad_token_id: int | None) -> torch.Tensor:
        if pad_token_id is None:
            return torch.ones_like(completion_ids, dtype=torch.long)
        mask = (completion_ids != pad_token_id).long()
        # When pad_token_id == eos_token_id (e.g. Qwen3 base), the real terminating EOS
        # is identical to padding and would be dropped. Re-include the first pad position
        # per row (the EOS that ended generation) so the model is still scored on stopping.
        no_real = (mask == 0)
        has_pad = no_real.any(dim=1)
        first_pad = no_real.float().argmax(dim=1)
        rows = torch.arange(mask.shape[0], device=mask.device)
        mask[rows[has_pad], first_pad[has_pad]] = 1
        return mask

    @staticmethod
    def _pad_right_to_length(x: torch.Tensor, target_len: int, pad_token_id: int) -> torch.Tensor:
        cur_len = int(x.shape[1])
        if cur_len >= target_len:
            return x
        pad = x.new_full((x.shape[0], target_len - cur_len), pad_token_id)
        return torch.cat([x, pad], dim=1)

    @staticmethod
    def score_two_completions_logprob(
        model,
        prompt_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor | None,
        completion_ids_a: torch.Tensor,
        completion_ids_b: torch.Tensor,
        pad_token_id: int,
        normalize_by_length: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt_attention_mask is None:
            prompt_attention_mask = torch.ones_like(prompt_ids, dtype=torch.long)

        max_len = max(int(completion_ids_a.shape[1]), int(completion_ids_b.shape[1]))
        completion_ids_a = PBSDTrainer._pad_right_to_length(completion_ids_a, max_len, pad_token_id)
        completion_ids_b = PBSDTrainer._pad_right_to_length(completion_ids_b, max_len, pad_token_id)

        completion_mask_a = PBSDTrainer._completion_attention_mask(completion_ids_a, pad_token_id)
        completion_mask_b = PBSDTrainer._completion_attention_mask(completion_ids_b, pad_token_id)

        input_ids_a = torch.cat([prompt_ids, completion_ids_a], dim=1)
        input_ids_b = torch.cat([prompt_ids, completion_ids_b], dim=1)
        attention_mask_a = torch.cat([prompt_attention_mask, completion_mask_a], dim=1)
        attention_mask_b = torch.cat([prompt_attention_mask, completion_mask_b], dim=1)

        input_ids = torch.cat([input_ids_a, input_ids_b], dim=0)
        attention_mask = torch.cat([attention_mask_a, attention_mask_b], dim=0)

        # Build position_ids from the attention mask. Prompts are LEFT-padded, so without
        # explicit positions the model would assign RoPE positions to pad tokens and shift
        # every real token, biasing the log-probs. cumsum-based positions fix this.
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        logits = outputs.logits

        prompt_len = prompt_ids.shape[1]
        logits_for_completion = logits[:, prompt_len - 1 : prompt_len + max_len - 1, :]

        completion_ids = torch.cat([completion_ids_a, completion_ids_b], dim=0)
        completion_mask = torch.cat([completion_mask_a, completion_mask_b], dim=0)

        # Mask trailing padding via ignore_index=-100 (NOT pad_token_id: that would also drop
        # the terminating EOS when pad_token_id == eos_token_id). completion_mask already
        # keeps the first EOS, so only true trailing pads are ignored here.
        flat_logits = logits_for_completion.reshape(-1, logits_for_completion.size(-1))
        masked_targets = completion_ids.clone()
        masked_targets[completion_mask == 0] = -100
        flat_targets = masked_targets.reshape(-1)

        flat_loss = F.cross_entropy(
            flat_logits,
            flat_targets,
            ignore_index=-100,
            reduction='none',
        )
        token_log_probs = -flat_loss.reshape(completion_ids.shape)

        token_log_probs = token_log_probs * completion_mask.to(token_log_probs.dtype)
        seq_log_prob = token_log_probs.sum(dim=1)

        if normalize_by_length:
            denom = completion_mask.sum(dim=1).clamp(min=1).to(seq_log_prob.dtype)
            seq_log_prob = seq_log_prob / denom

        bs = prompt_ids.shape[0]
        return seq_log_prob[:bs], seq_log_prob[bs:]

    def _generate_completion_ids(
        self,
        model,
        prompt_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor | None,
        generation_config: GenerationConfig,
    ) -> torch.Tensor:
        if prompt_attention_mask is None:
            prompt_attention_mask = torch.ones_like(prompt_ids, dtype=torch.long)

        original_use_cache = model.config.use_cache
        original_gen_use_cache = generation_config.use_cache
        model.config.use_cache = True
        generation_config.use_cache = True
        try:
            out = model.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_attention_mask,
                generation_config=generation_config,
                return_dict_in_generate=True,
                use_cache=True,
            )
            sequences = out.sequences
        finally:
            model.config.use_cache = original_use_cache
            generation_config.use_cache = original_gen_use_cache

        prompt_len = prompt_ids.shape[1]
        return sequences[:, prompt_len:]

    def _sync_model_to_vllm(self):
        """Synchronize the latest student LoRA weights to disk for vLLM to load dynamically."""
        import deepspeed
        from trl.trainer.utils import empty_cache

        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        gather_if_zero3 = deepspeed.zero.GatheredParameters if zero_stage_3 else nullcontext

        if self.vllm_enable_sleep_mode:
            empty_cache()
            self.vllm_engine.wake_up(tags=["weights"])

        if is_peft_model(self.model):
            with gather_if_zero3(list(self.model.parameters())):
                if self.accelerator.is_main_process:
                    self.model.save_pretrained(self.vllm_lora_tmp_dir, safe_serialization=True)
            self.accelerator.wait_for_everyone()

            from vllm.lora.request import LoRARequest
            self.vllm_lora_id += 1
            self._student_lora_request = LoRARequest(
                f"student_lora_{self.vllm_lora_id}",
                self.vllm_lora_id,
                self.vllm_lora_tmp_dir
            )

    def _maybe_sync_model_to_vllm(self):
        """
        Sync student LoRA weights at most once per optimizer step.
        During gradient accumulation, self.state.global_step stays constant, so repeated
        microbatches reuse the same adapter instead of saving/loading every time.
        """
        current_step = int(self.state.global_step)
        if self._last_vllm_sync_step != current_step:
            if self.accelerator.is_main_process:
                print(f"[PBSDTrainer] syncing LoRA to vLLM for global_step={current_step}", flush=True)
            self._sync_model_to_vllm()
            self._last_vllm_sync_step = current_step

    def _generate_completion_ids_vllm(
        self,
        prompt_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor | None,
        generation_config: GenerationConfig,
        lora_request=None,
    ) -> torch.Tensor:
        import time

        from trl.trainer.utils import empty_cache
        from vllm import SamplingParams

        start_time = time.time()

        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        pad_id = int(pad_token_id) if pad_token_id is not None else int(getattr(self.processing_class, "eos_token_id", 0))

        if prompt_attention_mask is None:
            prompt_attention_mask = torch.ones_like(prompt_ids, dtype=torch.long)

        if self.vllm_enable_sleep_mode:
            empty_cache()
            self.vllm_engine.wake_up(tags=["weights", "caches"])

        prompts = [
            prompt[mask.bool()].tolist()
            for prompt, mask in zip(prompt_ids.detach().cpu(), prompt_attention_mask.detach().cpu())
        ]

        if self.vllm_guided_decoding_regex:
            from vllm.sampling_params import GuidedDecodingParams

            guided_decoding = GuidedDecodingParams(backend="outlines", regex=self.vllm_guided_decoding_regex)
        else:
            guided_decoding = None

        sampling_params = SamplingParams(
            temperature=generation_config.temperature,
            top_p=generation_config.top_p,
            top_k=generation_config.top_k if generation_config.top_k > 0 else -1,
            max_tokens=generation_config.max_new_tokens,
            skip_special_tokens=False,
            presence_penalty=getattr(generation_config, "presence_penalty", 0.0),
            guided_decoding=guided_decoding,
        )

        if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
            orig_size = len(prompts)
            gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
            import torch.distributed as dist

            dist.all_gather_object(gathered_prompts, prompts, group=self.vllm_tp_group)
            all_prompts = [p for sublist in gathered_prompts for p in sublist]
        else:
            all_prompts = prompts

        outputs = self.vllm_engine.generate(
            prompts=[{"prompt_token_ids": p} for p in all_prompts],
            sampling_params=sampling_params,
            use_tqdm=False,
            lora_request=lora_request,
        )

        if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
            import torch.distributed as dist

            local_rank_in_group = dist.get_rank(group=self.vllm_tp_group)
            tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
            outputs = outputs[tp_slice]

        if self.vllm_enable_sleep_mode:
            self.vllm_engine.sleep(level=2)
            empty_cache()

        elapsed_time = time.time() - start_time
        total_completion_tokens = sum(len(out.outputs[0].token_ids) for out in outputs)
        num_prompts = len(outputs)
        avg_completion_length = total_completion_tokens / num_prompts if num_prompts > 0 else 0
        tokens_per_sec = total_completion_tokens / elapsed_time if elapsed_time > 0 else 0

        if self.accelerator.is_main_process:
            print(
                f"vLLM generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, "
                f"total tokens: {total_completion_tokens}, avg length: {avg_completion_length:.1f}, "
                f"speed: {tokens_per_sec:.1f} tok/s",
                flush=True,
            )

        max_len = max(len(out.outputs[0].token_ids) for out in outputs)
        padded_outputs = []
        for out in outputs:
            tokens = list(out.outputs[0].token_ids)
            padded_outputs.append(tokens + [pad_id] * (max_len - len(tokens)))

        return torch.tensor(padded_outputs, dtype=torch.long, device=prompt_ids.device)

    def _generate_student_teacher_vllm(
        self,
        student_prompt_ids: torch.Tensor,
        student_mask: torch.Tensor | None,
        teacher_prompt_ids: torch.Tensor,
        teacher_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Parallel rollout: generate the student completions (student LoRA) AND the teacher
        completions (base model, no adapter) in a SINGLE batched vLLM call, using a per-request
        LoRA list. This keeps all 2*B sequences in one continuous batch so vLLM saturates the
        GPU, instead of two serial single-adapter calls. Falls back to two calls on any error
        or when tensor-parallel replication is in use.
        """
        import time

        from vllm import SamplingParams

        # TP>1 needs the all_gather bookkeeping in the single-call path; keep it simple there.
        if getattr(self, "vllm_tensor_parallel_size", 1) != 1:
            y_s = self._generate_completion_ids_vllm(
                student_prompt_ids, student_mask, self._student_generation_config,
                lora_request=self._student_lora_request)
            y_t = self._generate_completion_ids_vllm(
                teacher_prompt_ids, teacher_mask, self._teacher_generation_config, lora_request=None)
            return y_s, y_t

        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        pad_id = int(pad_token_id) if pad_token_id is not None else int(getattr(self.processing_class, "eos_token_id", 0))

        if student_mask is None:
            student_mask = torch.ones_like(student_prompt_ids, dtype=torch.long)
        if teacher_mask is None:
            teacher_mask = torch.ones_like(teacher_prompt_ids, dtype=torch.long)

        s_prompts = [p[m.bool()].tolist() for p, m in zip(student_prompt_ids.detach().cpu(), student_mask.detach().cpu())]
        t_prompts = [p[m.bool()].tolist() for p, m in zip(teacher_prompt_ids.detach().cpu(), teacher_mask.detach().cpu())]
        n_s = len(s_prompts)

        cfg = self._student_generation_config  # student/teacher share sampling params in our configs
        sampling_params = SamplingParams(
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k if cfg.top_k > 0 else -1,
            max_tokens=max(self.student_generate_max_new_tokens, self.teacher_generate_max_new_tokens),
            skip_special_tokens=False,
            presence_penalty=getattr(cfg, "presence_penalty", 0.0),
        )

        all_prompts = s_prompts + t_prompts
        lora_list = [self._student_lora_request] * n_s + [None] * (len(all_prompts) - n_s)

        start = time.time()
        try:
            outputs = self.vllm_engine.generate(
                prompts=[{"prompt_token_ids": p} for p in all_prompts],
                sampling_params=sampling_params,
                use_tqdm=False,
                lora_request=lora_list,
            )
        except Exception as e:  # noqa: BLE001 - robustly fall back to the proven 2-call path
            if self.accelerator.is_main_process:
                print(f"[PBSDTrainer] combined rollout failed ({type(e).__name__}: {e}); falling back to 2 calls", flush=True)
            y_s = self._generate_completion_ids_vllm(
                student_prompt_ids, student_mask, self._student_generation_config,
                lora_request=self._student_lora_request)
            y_t = self._generate_completion_ids_vllm(
                teacher_prompt_ids, teacher_mask, self._teacher_generation_config, lora_request=None)
            return y_s, y_t

        def _to_tensor(outs, device):
            max_len = max(len(o.outputs[0].token_ids) for o in outs)
            rows = [list(o.outputs[0].token_ids) + [pad_id] * (max_len - len(o.outputs[0].token_ids)) for o in outs]
            return torch.tensor(rows, dtype=torch.long, device=device)

        y_s = _to_tensor(outputs[:n_s], student_prompt_ids.device)
        y_t = _to_tensor(outputs[n_s:], teacher_prompt_ids.device)

        if self.accelerator.is_main_process:
            el = time.time() - start
            tot = sum(len(o.outputs[0].token_ids) for o in outputs)
            print(
                f"vLLM combined rollout - {el:.1f}s, prompts: {len(outputs)} (student={n_s}, teacher={len(outputs) - n_s}), "
                f"tokens: {tot}, speed: {tot / el if el > 0 else 0:.0f} tok/s",
                flush=True,
            )
        return y_s, y_t

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("PBSDTrainer does not support return_outputs=True")

        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        pad_id = int(pad_token_id) if pad_token_id is not None else int(getattr(self.processing_class, "eos_token_id", 0))

        student_prompt_ids = inputs["student_prompts"]
        student_prompt_attention_mask = inputs.get("student_prompt_attention_mask")
        teacher_prompt_ids = inputs["teacher_prompts"]
        teacher_prompt_attention_mask = inputs.get("teacher_prompt_attention_mask")
        # Precomputed best-of-N teacher completion (if the dataset provided teacher_trajectory).
        # Use it directly as y_t and skip on-policy teacher generation (also ~2x faster).
        precomp_yt = inputs.get("teacher_completion_ids")

        if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
            try:
                print(
                    f"[PBSDTrainer] compute_loss enter step={self.state.global_step} "
                    f"student_prompt_ids={tuple(student_prompt_ids.shape)} "
                    f"teacher_prompt_ids={tuple(teacher_prompt_ids.shape)}",
                    flush=True,
                )
            except Exception:
                pass

        with unwrap_model_for_generation(model, self.accelerator) as unwrapped:
            if self.use_vllm:
                self._maybe_sync_model_to_vllm()

                if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
                    print(f"[PBSDTrainer] step={self.state.global_step} generating y_s + y_t in one batched vLLM call...", flush=True)

                if precomp_yt is not None:
                    # Only the student rolls out; teacher trajectory is precomputed.
                    y_s = self._generate_completion_ids_vllm(
                        student_prompt_ids, student_prompt_attention_mask,
                        self._student_generation_config, lora_request=self._student_lora_request)
                    y_t = precomp_yt
                else:
                    # Parallel rollout: student (LoRA) + teacher (base) completions in a single call.
                    y_s, y_t = self._generate_student_teacher_vllm(
                        student_prompt_ids,
                        student_prompt_attention_mask,
                        teacher_prompt_ids,
                        teacher_prompt_attention_mask,
                    )

                if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
                    try:
                        print(f"[PBSDTrainer] y_s shape={tuple(y_s.shape)} y_t shape={tuple(y_t.shape)}", flush=True)
                    except Exception:
                        pass
            else:
                if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
                    print(f"[PBSDTrainer] step={self.state.global_step} generating y_s (student)...", flush=True)

                with torch.no_grad():
                    y_s = self._generate_completion_ids(
                        unwrapped,
                        student_prompt_ids,
                        student_prompt_attention_mask,
                        self._student_generation_config,
                    )

                if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
                    try:
                        print(f"[PBSDTrainer] y_s generated shape={tuple(y_s.shape)}", flush=True)
                    except Exception:
                        pass
                    print(f"[PBSDTrainer] step={self.state.global_step} generating y_t (teacher)...", flush=True)

                if precomp_yt is not None:
                    y_t = precomp_yt
                else:
                    with torch.no_grad(), self._teacher_context():
                        y_t = self._generate_completion_ids(
                            unwrapped,
                            teacher_prompt_ids,
                            teacher_prompt_attention_mask,
                            self._teacher_generation_config,
                        )

                if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
                    try:
                        print(f"[PBSDTrainer] y_t generated shape={tuple(y_t.shape)}", flush=True)
                    except Exception:
                        pass

        if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
            print("[PBSDTrainer] scoring teacher_y_t/teacher_y_s (teacher context, no_grad)...", flush=True)

        with torch.no_grad(), self._teacher_context():
            teacher_y_t, teacher_y_s = self.score_two_completions_logprob(
                model=model,
                prompt_ids=teacher_prompt_ids,
                prompt_attention_mask=teacher_prompt_attention_mask,
                completion_ids_a=y_t,
                completion_ids_b=y_s,
                pad_token_id=pad_id,
                normalize_by_length=self.normalize_logprob_by_length,
            )

        if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
            print("[PBSDTrainer] scoring student_y_t/student_y_s (trainable)...", flush=True)

        student_y_t, student_y_s = self.score_two_completions_logprob(
            model=model,
            prompt_ids=student_prompt_ids,
            prompt_attention_mask=student_prompt_attention_mask,
            completion_ids_a=y_t,
            completion_ids_b=y_s,
            pad_token_id=pad_id,
            normalize_by_length=self.normalize_logprob_by_length,
        )

        delta = (teacher_y_t - student_y_t) - (teacher_y_s - student_y_s)

        # ---- Correctness gate ---------------------------------------------------
        # Score each rollout and build a per-example weight. We only keep examples
        # where the teacher trajectory is CORRECT and the student's is WRONG — the
        # only case where "prefer the teacher over yourself" is a trustworthy signal.
        # When both are correct (common for a strong base) the gate is 0, so we never
        # demote an already-correct student trajectory; when the teacher is wrong we
        # never push the student to imitate a bad/truncated trajectory.
        ground_truth_answers = inputs.get("ground_truth_answers")
        gate = torch.ones_like(delta)
        teacher_acc = student_acc = float("nan")
        if self.correctness_gate and ground_truth_answers is not None:
            y_t_texts = self.processing_class.batch_decode(y_t, skip_special_tokens=True)
            y_s_texts = self.processing_class.batch_decode(y_s, skip_special_tokens=True)
            n = min(len(ground_truth_answers), len(y_t_texts), len(y_s_texts), int(delta.shape[0]))
            t_ok = torch.zeros_like(delta)
            s_ok = torch.zeros_like(delta)
            for i in range(n):
                gt = ground_truth_answers[i]
                t_ok[i] = 1.0 if is_correct(y_t_texts[i], gt, self._is_tooluse) else 0.0
                s_ok[i] = 1.0 if is_correct(y_s_texts[i], gt, self._is_tooluse) else 0.0
            gate = t_ok * (1.0 - s_ok)
            teacher_acc = t_ok.mean().item()
            student_acc = s_ok.mean().item()

        if (not self._debug_printed_first_step) and self.accelerator.is_main_process:
            try:
                print(
                    f"[PBSDTrainer] delta stats: mean={delta.detach().mean().item():.6f} "
                    f"win_rate={(delta.detach() > 0).float().mean().item():.3f} "
                    f"gate_frac={gate.detach().mean().item():.3f} "
                    f"teacher_acc={teacher_acc:.3f} student_acc={student_acc:.3f}",
                    flush=True,
                )
            except Exception:
                pass
            self._debug_printed_first_step = True

        if self.pairwise_loss_type == "logistic_gap":
            beta = float(getattr(self.args, "beta", 1.0))
            per_example_loss = -F.logsigmoid(-beta * delta)
        elif self.pairwise_loss_type == "mse":
            per_example_loss = (torch.sigmoid(delta) - 0.5) ** 2
        else:
            per_example_loss = delta * delta

        # Gated mean. When no example is gated in this microbatch, denom clamps to 1
        # and the numerator is 0 → loss 0 with a valid (zero) gradient.
        denom = gate.sum().clamp(min=1.0)
        loss = (per_example_loss * gate).sum() / denom

        if self.accelerator.is_main_process and getattr(self.args, "logging_steps", 0):
            if (self.state.global_step % int(self.args.logging_steps)) == 0:
                logs = {
                    "pbsd/delta_mean": delta.detach().mean().item(),
                    "pbsd/teacher_y_t": teacher_y_t.detach().mean().item(),
                    "pbsd/teacher_y_s": teacher_y_s.detach().mean().item(),
                    "pbsd/student_y_t": student_y_t.detach().mean().item(),
                    "pbsd/student_y_s": student_y_s.detach().mean().item(),
                    "pbsd/teacher_win_rate": (delta.detach() > 0).float().mean().item(),
                    "pbsd/gate_frac": gate.detach().mean().item(),
                    "pbsd/teacher_acc": teacher_acc,
                    "pbsd/student_acc": student_acc,
                }
                self.log(logs)

        # Deterministic completion dump: once every `dump_every` optimizer steps (not random),
        # so we get a clean learning curve. Also flag whether each side reached \boxed and EOS,
        # which tells us the truncation rate and whether the student is actually finishing.
        dump_every = 25
        gstep = int(self.state.global_step)
        do_dump = (
            self.accelerator.is_main_process
            and gstep % dump_every == 0
            and getattr(self, "_last_dump_step", None) != gstep
        )
        if do_dump:
            self._last_dump_step = gstep
            try:
                y_s_text = self.processing_class.batch_decode(y_s[:1], skip_special_tokens=False)[0]
                y_t_text = self.processing_class.batch_decode(y_t[:1], skip_special_tokens=False)[0]
                ys_box = "\\boxed" in y_s_text
                yt_box = "\\boxed" in y_t_text
                eos = self.processing_class.eos_token or ""
                ys_eos = eos in y_s_text
                yt_eos = eos in y_t_text
                print("\n" + "=" * 80)
                print(
                    f"PBSD sample (step {gstep}) | "
                    f"y_s: boxed={ys_box} ended={ys_eos} len={len(y_s_text)} | "
                    f"y_t: boxed={yt_box} ended={yt_eos} len={len(y_t_text)}"
                )
                print("y_s:\n" + y_s_text)
                print("y_t:\n" + y_t_text)
                print("=" * 80 + "\n", flush=True)
            except Exception:
                pass

        return loss