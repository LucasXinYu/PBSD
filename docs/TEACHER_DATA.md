# Teacher-Completion Construction for PBSD

In PBSD the student is trained to **prefer a teacher trajectory over its own**. The student
therefore directly imitates the teacher completion, so the quality of the teacher completions is
the single most important input to the method. This document describes how we construct
high-quality teacher completions and what we learned analyzing them.

> The constructed teacher-completion dataset is **released separately** (not stored in this
> repo). This document + `scripts/build_teacher_data.py` fully reproduce it.

## 1. What makes a teacher completion usable

A teacher completion is only kept if it is:

1. **Correct** — its `\boxed{}` answer matches the ground-truth answer (checked with `math_verify`).
2. **Boxed** — it actually produces a final `\boxed{}` (no rambling that never concludes).
3. **Self-contained** — it does **not** reference "the reference solution / the solution above",
   because the *student* never sees a reference and would otherwise learn to cite something it
   cannot see (which degrades cold-solve accuracy).

## 2. The teacher prompt

The teacher is the base model shown the problem **and** the ground-truth solution, then asked to
re-express it as its own self-contained solution:

```
Problem: {problem}

Here is a reference solution to this problem:
=== Reference Solution Begin ===
{ground_truth_solution}
=== Reference Solution End ===

Write a clear, correct, SELF-CONTAINED step-by-step solution to the problem, as if you are
solving it yourself and teaching a student. The correct solution above shows the right method
and answer — follow its approach and reach the same answer — but your write-up MUST stand on its
own: do NOT mention, cite, quote, or refer to 'the reference', 'the reference solution', 'the
solution above', or the fact that you were given any solution. Do NOT critique or verify it.
Just present the solution directly and concisely.

The correct final answer is exactly: {answer}. Your solution MUST end by boxing this exact answer.
Please reason step by step, and put your final answer within \boxed{}.
```

Two design choices matter:

- **Self-contained instruction** — forbids meta-references to the given solution (see §4).
- **Pinned answer** — telling the model the exact target answer removes "re-derives and slips"
  errors and guarantees the completion boxes the correct value.

The same prompt (byte-identical, including the pinned-answer line) is used both to *generate* the
completions and to *score* them during PBSD training, so the teacher log-probs are computed under
the exact context that produced the completion.

## 3. Best-of-N selection (`scripts/build_teacher_data.py`)

For each problem we sample `N` teacher completions and pick the best one:

1. keep only candidates that are **boxed and correct** (`math_verify`);
2. drop any candidate that **leaks a reference** (`reference | solution above | as shown above |
   given solution | provided solution`);
3. among the survivors, pick the **shortest** (cleanest, least rambling).

Problems where all `N` samples fail are dropped rather than forced. With `N=3` on hard
competition problems this yields ~95% coverage and, after filtering, a dataset that is
**100% correct, 100% boxed, 100% self-contained**.

## 4. Analysis findings

### 4.1 Prompt evolution
| teacher instruction | single-sample accuracy on hard problems |
|---|---|
| "here's a reference, but re-derive independently (don't copy)" | ~70–80% (re-derives and slips) |
| "re-explain the reference in your own words" | ~80% |
| + pinned answer | ~88% |
| + self-contained / anti-leak (final) | ~88%, and reference-leakage removed |

### 4.2 Failure modes (case analysis)
- **NO_BOX**: the teacher over-reasons — sometimes even *questioning* the given solution — and
  runs past the token budget without ever boxing. The self-contained + "do not critique"
  instruction reduces this.
- **BOXED_WRONG**: mostly `math_verify` formatting/MCQ artifacts (the teacher is actually
  correct, e.g. `\text{A}` vs `\text{(A) Equal to 4}`, `\lceil x\rceil` vs `\left\lceil x\right\rceil`);
  genuine wrong answers are rare.

### 4.3 Reference-leakage (the important catch)
Even with "re-explain", ~23% of completions still said "the reference solution …". Since the
student's prompt has no reference, training on these teaches hallucinated citation and **reduces
the student's cold-solve accuracy**. The self-contained prompt + leak filter drive leakage to 0.

### 4.4 Teacher completion vs. ground-truth solution
Comparing the teacher completion to the original GT `solution` (200-sample):

| metric | value |
|---|---|
| length ratio (teacher / GT) | median ~1.6 (teacher is more explanatory) |
| character-level similarity (difflib) | median ~0.07 (almost entirely different text) |
| word-set overlap (Jaccard) | median ~0.36 (shares mostly math vocabulary) |

The teacher is **not** paraphrasing the GT — it re-expresses the solution in its own words and
often fills in steps the terse GT skipped. This is the essence of self-distillation: the teacher
is "the model after seeing the answer", and the student learns to internalize that reasoning in
its own on-distribution style — which is more learnable than SFT on an off-distribution reference.

## 5. Using the completions in training

`data_collator.py` detects a `teacher_trajectory` column and the trainer uses it **directly as
the teacher trajectory `y_t`**, skipping on-policy teacher generation. This makes each step
cheaper (only the student rolls out) and, more importantly, replaces a noisy single sample with
the pre-verified best-of-N completion. Combined with the correctness gate (only update when the
teacher is correct and the student is wrong), every gradient step uses a correct, clean,
self-contained target.

## 6. Reproduce

```bash
# 1. build a hard subset of the training data
python scripts/make_hard_subset.py --out data_hard --min_tok_pct 60 --drop_sources math

# 2. build best-of-N verified, self-contained teacher completions
python scripts/build_teacher_data.py --data data_hard --bon 3 --out data_teacher

# 3. (optional) validate teacher quality
python scripts/check_teacher.py --data data_hard --num 100 --val_n 4

# 4. train PBSD on the constructed teacher data
bash scripts/run_pbsd.sh Qwen/Qwen3-4B-Instruct-2507 ./data_teacher ./output/pbsd/teacher
```
