"""Shared correctness checking used by GRPO reward, PBSD gating, and (implicitly) eval.

Keeping a single implementation here means the PBSD correctness gate scores a
completion exactly the way `grpo_train.reward_correctness` does, so "correct"
means the same thing in training-signal and reward code.
"""
import re

from math_verify import parse, verify


def extract_boxed_answer(text):
    """Extract the answer from the last ``\\boxed{...}`` in ``text``.

    For thinking models (e.g. Qwen3) we only search *after* the final
    ``</think>`` so intermediate scratch answers inside the thinking block are
    ignored. Handles nested braces (e.g. ``\\boxed{\\frac{1}{2}}``).
    """
    if not text:
        return None
    think_end = text.rfind("</think>")
    search_text = text[think_end + len("</think>") :] if think_end != -1 else text

    idx = search_text.find(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(search_text) and depth > 0:
        if search_text[i] == "{":
            depth += 1
        elif search_text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return search_text[start : i - 1].strip()
    return None


def _preprocess_for_parse(answer):
    """Convert ratio notation ``a:b`` -> ``\\frac{a}{b}`` so math_verify parses it."""
    if answer is None:
        return None
    ratio_match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)\s*", answer)
    if ratio_match:
        return rf"\frac{{{ratio_match.group(1)}}}{{{ratio_match.group(2)}}}"
    return answer


def is_math_correct(completion, ground_truth):
    """Return True iff the boxed answer in ``completion`` matches ``ground_truth``.

    Same logic as ``grpo_train.reward_correctness`` (math_verify with a
    whitespace-insensitive string fallback for MCQ-style answers).
    """
    pred_answer = extract_boxed_answer(completion)

    gold_parsed = parse(ground_truth) if ground_truth is not None else None
    pred_parsed = parse(_preprocess_for_parse(pred_answer))
    if gold_parsed is not None and pred_parsed is not None:
        try:
            if verify(gold_parsed, pred_parsed):
                return True
        except Exception:
            pass

    pred_norm = re.sub(r"\s+", "", pred_answer or "").lower()
    gt_norm = re.sub(r"\s+", "", ground_truth or "").lower()
    return bool(pred_norm) and pred_norm == gt_norm


def _get_action_part(text):
    if not text:
        return ""
    idx = text.find("Action:")
    return text[idx:].strip() if idx != -1 else text.strip()


def is_tooluse_correct(completion, ground_truth):
    """Return True iff the completion's action string contains the gold action.

    Mirrors ``grpo_train.reward_tooluse``.
    """
    pred_norm = re.sub(r"\s+", "", _get_action_part(completion)).lower()
    gt_norm = re.sub(r"\s+", "", _get_action_part(ground_truth)).lower()
    return bool(gt_norm) and gt_norm in pred_norm


def is_correct(completion, ground_truth, is_tooluse=False):
    """Dispatch to the math or tool-use correctness check."""
    if is_tooluse:
        return is_tooluse_correct(completion, ground_truth)
    return is_math_correct(completion, ground_truth)
