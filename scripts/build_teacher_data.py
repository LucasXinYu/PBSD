#!/usr/bin/env python
"""Build a best-of-N high-quality TEACHER-TRAJECTORY dataset.

For each hard problem, sample N teacher re-explanations of the ground-truth solution
(teacher_use_reference prompt), verify each with math_verify, and keep the BEST correct
one (correct + boxed, then shortest = cleanest, since the student's failure mode is
rambling without concluding). This gives a fixed, guaranteed-correct, learnable teacher
target per problem — far better than the on-policy single sample (~78% correct) used in
v6. A later trainer variant (v7) uses `teacher_trajectory` directly as y_t.

Usage: PYTHONPATH=. python scripts/build_teacher_data.py --num 1000 --n 6 --out data_teacher_bon
"""
import argparse
from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from verify_utils import is_math_correct
from data_collator import SelfDistillationDataCollator


def teacher_prompt(tok, problem, solution, transition, answer=None):
    pin = ""
    if answer is not None:
        pin = (f"\n\nThe correct final answer is exactly: {answer}. Your solution MUST end by "
               f"boxing this exact answer.")
    msg = (
        f"Problem: {problem}\n\n"
        f"Here is a reference solution to this problem:\n"
        f"=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
        f"{transition}{pin}\n"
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
    ap.add_argument("--num", type=int, default=1000)
    ap.add_argument("--bon", type=int, default=6)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default="data_teacher_bon")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    transition = SelfDistillationDataCollator(
        tok, max_length=20000, reason_first=False, dataset_name="",
        teacher_think_mode="disabled", student_think_mode="disabled",
        teacher_use_reference=True,
    ).transition_prompt

    ds = load_from_disk(args.data)["train"]
    if args.num > 0:
        ds = ds.select(range(min(args.num, len(ds))))
    prompts = [teacher_prompt(tok, r["problem"], r["solution"], transition, r["Answer"]) for r in ds]

    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=32768,
              gpu_memory_utilization=0.85, enforce_eager=True)
    sp = SamplingParams(temperature=args.temp, top_p=0.95, top_k=20, max_tokens=4096, n=args.bon)
    outs = llm.generate(prompts, sp)

    import re
    LEAK = re.compile(r"reference|the solution above|as shown above|given solution|provided solution",
                      re.IGNORECASE)
    best = [None] * len(ds)
    n_any = n_clean = 0
    for i, (r, o) in enumerate(zip(ds, outs)):
        ans = r["Answer"]
        cands = [g.text for g in o.outputs if "\\boxed" in g.text and is_math_correct(g.text, ans)]
        if not cands:
            continue
        n_any += 1
        # Prefer SELF-CONTAINED candidates (no meta-reference to the given solution) so the
        # student never learns to cite a reference it cannot see. Fall back to any correct one.
        clean = [c for c in cands if not LEAK.search(c)]
        if clean:
            n_clean += 1
            best[i] = min(clean, key=len)  # shortest clean correct = cleanest
        else:
            best[i] = min(cands, key=len)
    idx = [i for i in range(len(ds)) if best[i] is not None]
    sub = ds.select(idx).add_column("teacher_trajectory", [best[i] for i in idx])
    DatasetDict({"train": sub}).save_to_disk(args.out)
    print(f"\n==== best-of-{args.bon} teacher data ====")
    print(f"coverage: {n_any}/{len(ds)} = {n_any/len(ds)*100:.1f}% got >=1 correct teacher trajectory")
    print(f"clean (self-contained, no reference leak): {n_clean}/{n_any} of the covered")
    print(f"saved {len(sub)} rows -> {args.out}")
    tl = [len(t) for t in sub["teacher_trajectory"]]
    if tl:
        import statistics as st
        print(f"teacher_trajectory len (chars): median={st.median(tl):.0f} mean={st.mean(tl):.0f}")


if __name__ == "__main__":
    main()
