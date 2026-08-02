#!/usr/bin/env python
"""Validate TEACHER quality BEFORE spending hours on PBSD training.

Generates teacher trajectories on hard problems under both prompts (handicapped
re-derivation vs. faithful re-explanation of the ground-truth solution) and reports
accuracy. The relaxed teacher is only worth training with if its failure rate is low
(target ~<=10%). Runs both modes in one vLLM load for a direct comparison.

Usage: python scripts/check_teacher.py --n 80 --val_n 4
"""
import argparse
from datasets import load_from_disk
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from verify_utils import is_math_correct
from data_collator import SelfDistillationDataCollator


def teacher_prompt(tok, problem, solution, transition):
    msg = (
        f"Problem: {problem}\n\n"
        f"Here is a reference solution to this problem:\n"
        f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
        f"{transition}\n"
        f"Please reason step by step, and put your final answer within \\boxed{{}}."
    )
    return tok.apply_chat_template(
        [{"role": "user", "content": msg}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="data_hard")
    ap.add_argument("--num", type=int, default=80)
    ap.add_argument("--val_n", type=int, default=4)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--temp", type=float, default=1.1)
    ap.add_argument("--new_only", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    # transition prompts for both modes
    c_new = SelfDistillationDataCollator(tok, max_length=20000, reason_first=False,
        dataset_name="", teacher_think_mode="disabled", student_think_mode="disabled",
        teacher_use_reference=True).transition_prompt
    c_old = SelfDistillationDataCollator(tok, max_length=20000, reason_first=False,
        dataset_name="", teacher_think_mode="disabled", student_think_mode="disabled",
        teacher_use_reference=False).transition_prompt

    ds = load_from_disk(args.data)["train"].select(range(args.num))
    modes = {"NEW(re-explain GT)": c_new} if args.new_only else {"OLD(re-derive)": c_old, "NEW(re-explain GT)": c_new}
    order, prompts, answers = [], [], []
    for name, tr in modes.items():
        for r in ds:
            order.append(name)
            prompts.append(teacher_prompt(tok, r["problem"], r["solution"], tr))
            answers.append(r["Answer"])

    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=32768,
              gpu_memory_utilization=0.85, enforce_eager=True)
    sp = SamplingParams(temperature=args.temp, top_p=0.95, top_k=20, max_tokens=4096, n=args.val_n)
    outs = llm.generate(prompts, sp)

    agg = {m: {"corr": 0, "tot": 0, "boxed": 0} for m in modes}
    for name, ans, o in zip(order, answers, outs):
        for g in o.outputs:
            agg[name]["tot"] += 1
            if "\\boxed" in g.text:
                agg[name]["boxed"] += 1
            if is_math_correct(g.text, ans):
                agg[name]["corr"] += 1
    print(f"\n==== TEACHER QUALITY on {args.num} hard problems, val_n={args.val_n} ====")
    for m, a in agg.items():
        acc = a["corr"] / a["tot"] * 100
        print(f"  {m:22} acc={acc:5.1f}%  (failure {100-acc:4.1f}%)  boxed={a['boxed']/a['tot']*100:.1f}%")


if __name__ == "__main__":
    main()
