#!/usr/bin/env python
"""Build a harder training subset so the correctness gate fires more often.

On the easy full set the base student is already correct ~83% of the time, so the
gate (teacher-correct & student-wrong) zeros out most updates. Filtering to harder
problems raises the gate hit-rate and makes rollout compute count.

Difficulty proxies available in Openthoughts-30k: `source` and `generated_token_count`
(capped at 5000). We drop the easy `math` source and keep the longer-CoT tail.

Usage: python scripts/make_hard_subset.py --out data_hard --min_tok_pct 60
"""
import argparse
import os

import numpy as np
from datasets import DatasetDict, load_from_disk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data")
    ap.add_argument("--out", default="data_hard")
    ap.add_argument("--min_tok_pct", type=float, default=60.0,
                    help="keep examples with generated_token_count >= this percentile")
    ap.add_argument("--drop_sources", default="math",
                    help="comma-sep sources to drop (easier)")
    args = ap.parse_args()

    tr = load_from_disk(args.src)["train"]
    tok = np.array(tr["generated_token_count"])
    thresh = np.percentile(tok, args.min_tok_pct)
    drop = set(s.strip() for s in args.drop_sources.split(",") if s.strip())

    keep = [i for i in range(len(tr))
            if tr[i]["generated_token_count"] >= thresh and tr[i]["source"] not in drop]
    sub = tr.select(keep)
    DatasetDict({"train": sub}).save_to_disk(args.out)
    print(f"kept {len(sub)}/{len(tr)} (tok>=p{args.min_tok_pct:.0f}={thresh:.0f}, dropped {drop}) -> {args.out}")


if __name__ == "__main__":
    main()
