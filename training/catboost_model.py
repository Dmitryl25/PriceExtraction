import numpy as np

from price_core.trees import cat_scores, numeric
from shared import OUT, expanded, features, report_scores, split_data

if __name__ == "__main__":
    tr, v, t = split_data()
    a, b = features(tr, expanded), features(v + t, expanded)
    X = numeric(tr + v + t)
    y = np.array([tr[i][1] == s for i, s in zip(*a[:2])])
    scores = cat_scores(
        X, np.array(a[2] + b[2]), y, slice(0, len(y)), slice(len(y), None)
    )
    np.save(OUT / "cat.npy", scores)
    report_scores("catboost", v, t, b, scores, 0.4)
