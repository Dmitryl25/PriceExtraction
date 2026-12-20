"""Out-of-fold candidate probabilities with fold-local feature vocabularies."""

import numpy as np

from price_core.trees import cat_scores, numeric
from shared import OUT, expanded, features, fit_predict, folds, split_data


# Создаём оценки классических моделей на отложенных фолдах.
def run_oof():
    tr, v, t = split_data()
    a, b = features(tr, expanded), features(v + t, expanded)
    X = numeric(tr)
    y = np.array([tr[i][1] == s for i, s in zip(*a[:2])])
    windows = np.array(a[2])
    oof = np.full((len(y), 2), np.nan)
    for k, (fit, hold) in enumerate(folds(tr)):
        print("Fold", k, flush=True)
        ia, ib = np.isin(a[0], fit), np.isin(a[0], hold)

        # Выбираем признаки кандидатов по маске фолда.
        def select(ix):
            return [np.asarray(c)[ix] for c in a]

        oof[ib, 0] = fit_predict(tr, select(ia), select(ib))
        oof[ib, 1] = cat_scores(X, windows, y, ia, ib)
    assert np.isfinite(oof).all()
    np.save(OUT / "classic_oof.npy", oof)
    np.save(OUT / "lr.npy", fit_predict(tr, a, b))


if __name__ == "__main__":
    run_oof()
