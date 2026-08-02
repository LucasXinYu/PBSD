import torch

from verify_utils import extract_boxed_answer


class SelfDistillationDataCollator:
    """
    Data collator for self-distillation that creates both student and teacher inputs.

    Student: sees only the problem (with chat template)
    Teacher: sees problem + solution + transition prompt (with chat template)

    To enable batch-level operations (like original GKD), we pad prompts to the same length
    within each batch, and track the actual (unpadded) prompt lengths for loss masking.
    """

    @staticmethod
    def _resolve_think(mode, default: bool) -> bool:
        """Map a think-mode string ('enabled'/'disabled'/'auto') to enable_thinking bool."""
        if mode is None:
            return default
        m = str(mode).lower()
        if m == "enabled":
            return True
        if m == "disabled":
            return False
        return default  # "auto" keeps the historical default

    def __init__(self, tokenizer, max_length=2048, reason_first=True, dataset_name="",
                 student_think_mode="auto", teacher_think_mode="auto",
                 teacher_use_reference=False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.reason_first = reason_first
        # When True, the teacher is ALLOWED to use the reference solution (instead of being
        # forbidden to copy it). This lifts the artificial handicap: teacher accuracy rises
        # toward ~100% and the correctness gate fires far more often, giving a denser,
        # higher-quality, always-boxed target. See RESEARCH_LOG (v6).
        self.teacher_use_reference = teacher_use_reference
        if reason_first:
            raise NotImplementedError(
                "reason_first=True is not fully wired (compute_loss expects 'teacher_prompts'); "
                "use reason_first=False (default)."
            )
        self.dataset_name = dataset_name
        self.is_tooluse = "tooluse" in str(self.dataset_name).lower()
        # Historical defaults: student non-thinking, teacher thinking. CLI flags override.
        self.student_enable_thinking = self._resolve_think(student_think_mode, default=False)
        self.teacher_enable_thinking = self._resolve_think(teacher_think_mode, default=True)

        # Prompt for reasoning about the solution before teaching
        self.reason_first_prompt = (
            "\n\nThe reference reasoning above arrives at the correct answer. "
            "Please analyze this solution and explain the key reasoning steps and problem-solving strategies employed. "
            "Do NOT use <think> tags. Do NOT derive your own solution. "
            "Simply analyze and explain the reference solution provided above.\n"
        )
        # Prompt for transitioning to teaching mode after reasoning
        if self.teacher_use_reference:
            # Relaxed teacher = FAITHFUL RE-EXPLANATION, not independent solving. The teacher
            # analyzes the verified ground-truth solution and re-tells that same solution in
            # its own words. Because it re-expresses a known-correct solution (rather than
            # re-deriving), accuracy should jump toward ~90%+, and the trajectory is both
            # correct AND on-distribution/learnable for the student. See RESEARCH_LOG (v6).
            self.transition_prompt = (
                "\n\nWrite a clear, correct, SELF-CONTAINED step-by-step solution to the problem, "
                "as if you are solving it yourself and teaching a student. The correct solution "
                "above shows the right method and answer — follow its approach and reach the same "
                "answer — but your write-up MUST stand on its own: do NOT mention, cite, quote, or "
                "refer to 'the reference', 'the reference solution', 'the solution above', or the "
                "fact that you were given any solution. Do NOT critique or verify it. Just present "
                "the solution directly and concisely. Put the final answer within \\boxed{}:\n"
            )
        else:
            # Original handicapped teacher: forbidden to copy, must re-derive independently.
            self.transition_prompt = (
                "\n\nAfter reading the reference solution above, make sure you truly understand "
                "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
                "own words and independent reasoning, derive the same final answer to the problem above. "
                "Think step by step, explore different approaches, and don't be afraid to backtrack "
                "or reconsider if something doesn't work out:\n"
            )

        # Set padding side explicitly for consistency
        print(f"[DataCollator] Original padding_side: {self.tokenizer.padding_side}")
        self.tokenizer.padding_side = "left"
        print(f"[DataCollator] Set padding_side to: {self.tokenizer.padding_side}")
        print(f"[DataCollator] Reason first mode: {self.reason_first}")
        print(f"[DataCollator] enable_thinking -> student={self.student_enable_thinking} teacher={self.teacher_enable_thinking}")

    def __call__(self, features):

        batch_size = len(features)

        # Prepare student and teacher prompts using chat template (matching evaluation)
        student_prompts = []
        teacher_prompts = []
        teacher_reasoning_prompts = []  # NEW: for reason_first mode
        ground_truth_answers = []  # gold answer per example, for the correctness gate
        teacher_trajectories = []  # precomputed best-of-N teacher completion text (optional)

        for feature in features:
            teacher_trajectories.append(feature.get("teacher_trajectory"))
            # Extract problem and solution from dataset
            # Handle different possible column names
            problem = feature["problem"]
            solution = feature["solution"]

            # Ground-truth answer for correctness gating. Prefer the explicit `Answer`
            # column (used by GRPO reward + eval); fall back to the boxed answer inside
            # the reference solution so the gate still works on datasets without it.
            gold = feature.get("Answer")
            if gold is None or (isinstance(gold, str) and gold.strip() == ""):
                gold = extract_boxed_answer(solution) if not self.is_tooluse else solution
            ground_truth_answers.append("" if gold is None else str(gold))

            # Student prompt: just the problem with instruction (matching evaluation format).
            # NOTE: keep this identical to evaluate_math.py's prompt (no "Problem:" prefix) so
            # train and eval distributions match.
            if self.is_tooluse:
                student_user_message = problem
            else:
                student_user_message = f"{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."

            student_messages = [{"role": "user", "content": student_user_message}]

            # Apply chat template for student (matching evaluation)
            student_prompt = self.tokenizer.apply_chat_template(
                student_messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.student_enable_thinking,
            )
            student_prompts.append(student_prompt)

            if self.reason_first:
                # Reasoning prompt: ask teacher to analyze the solution
                reasoning_user_message = (
                    f"Problem: {problem}\n\n"
                    f"Here is a correct reasoning to this problem:"
                    f"=== Reference Reasoning Start ===\n"
                    f"{solution}\n"
                    f"=== Reference Reasoning End ===\n\n"
                    f"{self.reason_first_prompt}"
                )
                reasoning_messages = [{"role": "user", "content": reasoning_user_message}]
                reasoning_prompt = self.tokenizer.apply_chat_template(
                    reasoning_messages, tokenize=False, add_generation_prompt=True
                )
                teacher_reasoning_prompts.append(reasoning_prompt)

                # Teacher prompt will be constructed during training after reasoning
                # For now, create placeholder (will be replaced in training_step)
                teacher_prompts.append("")  # Placeholder
            else:
                # Original teacher prompt (unchanged)
                if self.is_tooluse:
                    teacher_user_message = (
                        f"{problem}\n\n"
                        f"Here is a reference solution to this problem:\n"
                        f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
                        f"{self.transition_prompt}\n"
                    )
                else:
                    # Pin the gold answer in the teacher-scoring context so it EXACTLY matches
                    # the build_teacher_data.py prompt that generated the precomputed y_t.
                    pin = ""
                    if self.teacher_use_reference:
                        pin = (f"\n\nThe correct final answer is exactly: {gold}. Your solution "
                               f"MUST end by boxing this exact answer.")
                    teacher_user_message = (
                        f"Problem: {problem}\n\n"
                        f"Here is a reference solution to this problem:\n"
                        f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
                        f"{self.transition_prompt}{pin}\n"
                        f"Please reason step by step, and put your final answer within \\boxed{{}}."
                    )
                teacher_messages = [{"role": "user", "content": teacher_user_message}]

                # Apply chat template for teacher
                teacher_prompt = self.tokenizer.apply_chat_template(
                    teacher_messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=self.teacher_enable_thinking,
                )
                teacher_prompts.append(teacher_prompt)

        # Tokenize WITHOUT padding first to get true lengths
        student_encoded_no_pad = self.tokenizer(
            student_prompts,
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        student_prompt_lengths = [len(ids) for ids in student_encoded_no_pad["input_ids"]]

        # Find max lengths in this batch
        max_student_prompt_len = max(student_prompt_lengths)

        # Tokenize WITH padding to max length in batch
        student_encoded = self.tokenizer(
            student_prompts,
            padding="max_length",
            truncation=True,
            max_length=max_student_prompt_len,
            return_tensors="pt",
        )

        result = {
            "input_ids": student_encoded["input_ids"],  # Added for trainer FLOPs estimation and general compatibility
            "student_prompts": student_encoded["input_ids"],
            "student_prompt_attention_mask": student_encoded["attention_mask"],
            "student_prompt_length": max_student_prompt_len,  # Single value for batch!
            # Keep individual lengths for proper masking
            "student_prompt_lengths_per_example": torch.tensor(student_prompt_lengths),
            # Gold answers (list[str]) for the PBSD correctness gate; not a tensor so it
            # passes through Trainer._prepare_inputs unchanged.
            "ground_truth_answers": ground_truth_answers,
        }

        # Precomputed best-of-N teacher trajectories: if every example has one, tokenize and
        # emit as right-padded completion ids so the trainer can use them directly as y_t
        # (skipping on-policy teacher generation). Each ends with EOS so scoring sees the stop.
        if all(t is not None and str(t).strip() != "" for t in teacher_trajectories):
            eos_id = self.tokenizer.eos_token_id
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos_id
            tok_ids = [self.tokenizer(str(t), add_special_tokens=False,
                                      truncation=True, max_length=self.max_length)["input_ids"] + [eos_id]
                       for t in teacher_trajectories]
            max_len = max(len(ids) for ids in tok_ids)
            padded = [ids + [pad_id] * (max_len - len(ids)) for ids in tok_ids]
            result["teacher_completion_ids"] = torch.tensor(padded, dtype=torch.long)

        if self.reason_first:
            # Tokenize reasoning prompts
            reasoning_encoded_no_pad = self.tokenizer(
                teacher_reasoning_prompts,
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            reasoning_prompt_lengths = [len(ids) for ids in reasoning_encoded_no_pad["input_ids"]]
            max_reasoning_prompt_len = max(reasoning_prompt_lengths)

            reasoning_encoded = self.tokenizer(
                teacher_reasoning_prompts,
                padding="max_length",
                truncation=True,
                max_length=max_reasoning_prompt_len,
                return_tensors="pt",
            )

            # Tokenize transition prompt (this will be appended after reasoning)
            # Don't use chat template here - just the raw text
            if self.is_tooluse:
                transition_text = f"\n{self.transition_prompt}\n"
            else:
                transition_text = f"\n{self.transition_prompt}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
                
            transition_encoded = self.tokenizer(
                [transition_text] * batch_size,
                padding=False,
                truncation=False,
                return_tensors="pt",
            )

            result.update(
                {
                    "teacher_reasoning_prompts": reasoning_encoded["input_ids"],
                    "teacher_reasoning_attention_mask": reasoning_encoded["attention_mask"],
                    "teacher_reasoning_prompt_length": max_reasoning_prompt_len,
                    "teacher_transition_tokens": transition_encoded["input_ids"],
                }
            )
        else:
            # Normal mode: tokenize teacher prompts
            teacher_encoded_no_pad = self.tokenizer(
                teacher_prompts,
                padding=False,
                truncation=True,
                max_length=self.max_length,
            )
            teacher_prompt_lengths = [len(ids) for ids in teacher_encoded_no_pad["input_ids"]]
            max_teacher_prompt_len = max(teacher_prompt_lengths)

            teacher_encoded = self.tokenizer(
                teacher_prompts,
                padding="max_length",
                truncation=True,
                max_length=max_teacher_prompt_len,
                return_tensors="pt",
            )

            result.update(
                {
                    "teacher_prompts": teacher_encoded["input_ids"],
                    "teacher_prompt_attention_mask": teacher_encoded["attention_mask"],
                    "teacher_prompt_length": max_teacher_prompt_len,
                    "teacher_prompt_lengths_per_example": torch.tensor(teacher_prompt_lengths),
                }
            )

        return result