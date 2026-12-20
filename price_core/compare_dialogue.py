"""Paired, vertical-stratified bootstrap of exact macro-F1 differences."""

import numpy as np

from shared import NONE, VERTICALS


# Оцениваем интервал разницы метрик парным бутстрепом по диалогам.
def paired(rows, old, new, repeats=5000):
    rng = np.random.default_rng(2026)
    delta = np.zeros(repeats)
    for v in VERTICALS:
        # Encode per-row contributions (denominator, numerator) to both F1 scores.
        stats = []
        for (vertical, g, _, _), a, b in zip(rows, old, new, strict=True):
            if vertical != v:
                continue
            stats.append(
                [
                    int(g != NONE) + int(p != NONE)
                    if k == 0
                    else 2 * int(p == g != NONE)
                    for p in (a, b)
                    for k in (0, 1)
                ]
            )
        states, n = np.unique(stats, axis=0, return_counts=True)
        draws = rng.multinomial(len(stats), n / len(stats), size=repeats) @ states
        delta += (
            draws[:, 3] / np.maximum(draws[:, 2], 1)
            - draws[:, 1] / np.maximum(draws[:, 0], 1)
        ) / 4
    return {
        "changed": sum(int(a != b) for a, b in zip(old, new, strict=True)),
        "ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
    }
