"""Dependency-free statistical helpers for rebuttal experiment summaries."""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Iterable, Sequence


def mean(values: Iterable[float]) -> float:
    items = list(values)
    if not items:
        raise ValueError("mean() requires at least one value")
    return sum(items) / len(items)


def percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile() requires at least one value")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return (
        float(sorted_values[lower]) * (1.0 - weight)
        + float(sorted_values[upper]) * weight
    )


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    iterations: int = 5000,
    seed: int = 20260724,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    if not values:
        raise ValueError("bootstrap_mean_ci() requires at least one value")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    rng = random.Random(seed)
    observed = mean(values)
    count = len(values)
    draws = [
        mean(values[rng.randrange(count)] for _ in range(count))
        for _ in range(iterations)
    ]
    draws.sort()
    return (
        observed,
        percentile(draws, alpha / 2.0),
        percentile(draws, 1.0 - alpha / 2.0),
    )


def linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("linear_slope() requires equal sequences of length >= 2")
    x_bar = mean(xs)
    y_bar = mean(ys)
    denominator = sum((x - x_bar) ** 2 for x in xs)
    if denominator == 0:
        raise ValueError("linear_slope() requires non-identical x values")
    numerator = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys))
    return numerator / denominator


def rankdata(values: Sequence[float], *, higher_is_better: bool) -> list[float]:
    """Return one-based average ranks, with rank 1 assigned to the best value."""

    indexed = list(enumerate(values))
    indexed.sort(key=lambda item: item[1], reverse=higher_is_better)
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        average_rank = ((cursor + 1) + end) / 2.0
        for position in range(cursor, end):
            ranks[indexed[position][0]] = average_rank
        cursor = end
    return ranks


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_bar = mean(xs)
    y_bar = mean(ys)
    numerator = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys))
    x_scale = math.sqrt(sum((x - x_bar) ** 2 for x in xs))
    y_scale = math.sqrt(sum((y - y_bar) ** 2 for y in ys))
    if x_scale == 0 or y_scale == 0:
        return None
    return numerator / (x_scale * y_scale)


def spearman(
    reference_values: Sequence[float],
    candidate_values: Sequence[float],
    *,
    higher_is_better: bool,
) -> float | None:
    return pearson(
        rankdata(reference_values, higher_is_better=higher_is_better),
        rankdata(candidate_values, higher_is_better=higher_is_better),
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

