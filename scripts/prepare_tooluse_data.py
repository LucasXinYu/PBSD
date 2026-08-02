#!/usr/bin/env python
"""Build the tool-use training/eval dataset for this repo.

Source: idanshen/Self-Distillation (arXiv 2601.19897), directory
`data/tooluse_data/{train_data,eval_data}`. Those arrow files use a newer
`datasets` feature spec, so we read them with pyarrow and re-save a clean
DatasetDict whose fields match this repo's collator (`problem` / `solution`).

Usage:
    python scripts/prepare_tooluse_data.py \
        --src ~/Self-Distillation/data/tooluse_data \
        --out ./data_tooluse
"""
import argparse
import glob
import json
import os

import pyarrow.ipc as ipc
from datasets import Dataset, DatasetDict


def _read_arrow(split_dir):
    f = glob.glob(os.path.join(split_dir, "*.arrow"))[0]
    try:
        return ipc.open_stream(f).read_all().to_pylist()
    except Exception:
        return ipc.open_file(f).read_all().to_pylist()


def _to_rows(rows):
    out = []
    for r in rows:
        gr = r.get("golden_response") or []
        # train rows have golden_response (reasoning); eval rows only have golden_answer (gold actions)
        if isinstance(gr, list) and gr:
            solution = "\n".join(gr)
        else:
            solution = str(r.get("golden_answer"))  # Python-repr list of {Action, Action_Input} for grading
        out.append({
            "problem": r["prompt"],                       # student sees this
            "solution": solution,                          # teacher's reference (expert trajectory)
            "instruction": r.get("instruction", ""),
            "name": r.get("name", ""),
            "description": r.get("description", ""),
            "nl_documentation": r.get("nl_documentation", ""),
            "golden_answer": json.dumps(r.get("golden_answer")),  # gold actions, for eval
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/Self-Distillation/data/tooluse_data"))
    ap.add_argument("--out", default="./data_tooluse")
    args = ap.parse_args()

    train = Dataset.from_list(_to_rows(_read_arrow(os.path.join(args.src, "train_data"))))
    test = Dataset.from_list(_to_rows(_read_arrow(os.path.join(args.src, "eval_data"))))
    DatasetDict({"train": train, "test": test}).save_to_disk(args.out)
    print(f"Saved {args.out}: train={len(train)} test={len(test)} cols={train.column_names}")


if __name__ == "__main__":
    main()
