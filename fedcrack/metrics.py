"""Scores, the paired bootstrap over source photos, and the decision rule in docs/design.md."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

MARGIN = 0.02


@dataclass(frozen=True)
class Exam:
    """One company's exam answers for one seed: the same tiles scored by every approach."""

    y: np.ndarray
    photo: np.ndarray
    scores: Mapping[str, np.ndarray]


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Chosen on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def at_threshold(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    said = score >= threshold
    hits = float(np.sum(said & y))
    precision = hits / max(1, int(said.sum()))
    recall = hits / int(y.sum())
    return {"f1": 2 * hits / float(said.sum() + y.sum()), "precision": precision, "recall": recall}


def bootstrap_gap(
    exams: Mapping[str, Sequence[Exam]], better: str, worse: str, draws: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """AP(better) - AP(worse) under resampled source photos: company average, and per company.

    A photo gets the same number of copies for both approaches and in every seed's exam.
    """
    rng = np.random.default_rng(0)
    gaps = {company: np.empty(draws) for company in exams}
    for company, seeds in exams.items():
        photos = np.unique(np.concatenate([exam.photo for exam in seeds]))
        index = [np.searchsorted(photos, exam.photo) for exam in seeds]
        for draw in range(draws):
            while True:
                copies = rng.multinomial(len(photos), np.full(len(photos), 1 / len(photos)))
                weights = [copies[i] for i in index]
                if all((w * exam.y).sum() > 0 for w, exam in zip(weights, seeds, strict=True)):
                    break
            gaps[company][draw] = np.mean(
                [
                    average_precision_score(exam.y[w > 0], exam.scores[better][w > 0], sample_weight=w[w > 0])
                    - average_precision_score(exam.y[w > 0], exam.scores[worse][w > 0], sample_weight=w[w > 0])
                    for w, exam in zip(weights, seeds, strict=True)
                ]
            )
    return np.mean(list(gaps.values()), axis=0), gaps


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def verdict(gap: float, low: float, high: float, by_seed: Sequence[float], by_company: Sequence[float]) -> str:
    if high < MARGIN:
        return "沒用"
    if gap >= MARGIN and low > 0 and min(by_seed) > 0:
        return "平均有用，但有公司退步" if min(by_company) < -MARGIN else "有用"
    return "看不出來"
