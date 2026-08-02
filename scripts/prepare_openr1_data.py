#!/usr/bin/env python
"""Build a training/eval dataset from open-r1/OpenR1-Math-220k (default/verified config).

Maps to this repo's schema: problem / solution / COT_Reason / Answer.
- solution / COT_Reason = a *correct* R1 reasoning trace (long CoT ending in \\boxed),
  picked via correctness_math_verify; falls back to the human `solution`.
- Answer = the ground-truth `answer` (for math_verify grading).

Usage:
    python scripts/prepare_openr1_data.py --out ./data_openr1            # full default (~94k)
    python scripts/prepare_openr1_data.py --out ./data_openr1 --limit 20000
"""
import argparse
import glob
import os

import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_home", default=os.path.expanduser("~/PBSD_git/.cache/huggingface"))
    ap.add_argument("--out", default="./data_openr1")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    hub = os.path.join(args.hf_home, "hub", "datasets--open-r1--OpenR1-Math-220k", "snapshots")
    files = sorted(glob.glob(os.path.join(hub, "*", "data", "*.parquet")))
    if not files:
        raise SystemExit("No default-config parquet found; download open-r1/OpenR1-Math-220k first.")

    rows = []
    for f in files:
        t = pq.read_table(f, columns=["problem", "solution", "answer", "generations", "correctness_math_verify"])
        for r in t.to_pylist():
            gens = r.get("generations") or []
            corr = r.get("correctness_math_verify") or []
            cot = ""
            for i, g in enumerate(gens):
                if i < len(corr) and corr[i]:
                    cot = g
                    break
            if not cot:
                cot = gens[0] if gens else (r.get("solution") or "")
            prob = r["problem"]
            rows.append({
                "problem": prob,
                "solution": cot,                       # correct R1 trace (teacher reference)
                "COT_Reason": cot,
                "Answer": str(r.get("answer", "")),
                "messages": [{"role": "user", "content": prob}, {"role": "assistant", "content": cot}],
            })
            if args.limit and len(rows) >= args.limit:
                break
        if args.limit and len(rows) >= args.limit:
            break

    ds = Dataset.from_list(rows)
    DatasetDict({"train": ds}).save_to_disk(args.out)
    print(f"Saved {args.out}: train={len(ds)} cols={ds.column_names}")


if __name__ == "__main__":
    main()
