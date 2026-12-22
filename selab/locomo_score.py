"""The official LoCoMo QA metric (port of task_eval/evaluation.py from snap-research/locomo).

CC BY-NC 4.0 like the original, not MIT: see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .porter import stem


def normalize_answer(s: str) -> str:
    """NFD, drop commas, lowercase, drop articles and punctuation, collapse whitespace."""
    s = unicodedata.normalize("NFD", s).replace(",", "").lower()
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    s = "".join(ch for ch in s if ch not in "!\"#$%&'()*+-./:;<=>?@[\\]^_`{|}~")
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    """F1 over Porter-stemmed tokens."""
    pred = [stem(w) for w in normalize_answer(prediction).split()]
    gold = [stem(w) for w in normalize_answer(ground_truth).split()]
    same = sum((Counter(pred) & Counter(gold)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(gold)
    return 2 * precision * recall / (precision + recall)


def f1_multi(prediction: str, ground_truth: str) -> float:
    """Split both sides on commas; mean over gold parts of the best F1 over predicted parts."""
    preds = [p.strip() for p in prediction.split(",") if p.strip()]
    golds = [g.strip() for g in ground_truth.split(",") if g.strip()]
    if not preds or not golds:
        return 0.0
    return sum(max(f1_score(p, g) for p in preds) for g in golds) / len(golds)


def exact_match(prediction: str, ground_truth: str) -> float:
    """Set equality of normalized tokens."""
    return float(set(normalize_answer(prediction).split()) == set(normalize_answer(ground_truth).split()))


def score_generation(qa: dict, prediction: str) -> dict:
    """Per-category scoring of one answer: {score, f1, em, refused}."""
    category = qa["category"]
    if category == 5:  # adversarial: a point for refusing
        refused = "no information available" in prediction.lower() or "not mentioned" in prediction.lower()
        return {"score": float(refused), "f1": None, "em": None, "refused": refused}
    answer = qa["answer"]
    if answer is None:
        return {"score": None, "f1": None, "em": None, "refused": None}
    answer = str(answer)
    if category == 3:  # the official metric keeps only the text before the first ';'
        answer = answer.split(";")[0].strip()
    f1 = f1_multi(prediction, answer) if category == 1 else f1_score(prediction, answer)
    return {"score": f1, "f1": f1, "em": exact_match(prediction, answer), "refused": None}
