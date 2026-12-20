"""Refit the BERT classifier excluding all of fold zero, including from the candidate filter."""

import numpy as np

from price_core.trees import cat_scores, numeric
from shared import OUT, expanded, features, fit_predict, folds, load
from training.bert_classifier import dataset, train


# Обучаем BERT для выбранного отложенного фолда и сохраняем оценки.
def main(fold=0, destination=OUT / "base_hold.npy"):
    rows = load("train.csv")
    fit, hold = folds(rows)[fold]
    subset = [rows[i] for i in fit]
    a = features(subset, expanded)
    X = numeric(subset)
    y = np.array([subset[i][1] == s for i, s in zip(*a[:2])])
    windows = np.array(a[2])
    inner = np.full((len(y), 2), np.nan)
    for k, (fi, ho) in enumerate(folds(subset)):
        print("Inner fold", k, flush=True)
        ia, ib = np.isin(a[0], fi), np.isin(a[0], ho)

        # Выбираем признаки кандидатов по маске фолда.
        def select(ix):
            return [np.asarray(c)[ix] for c in a]

        inner[ib, 0] = fit_predict(subset, select(ia), select(ib))
        inner[ib, 1] = cat_scores(X, windows, y, ia, ib)
    assert np.isfinite(inner).all()
    all_ids = features(rows, expanded)[0]
    ix = np.flatnonzero(np.isin(all_ids, fit))
    assert np.array_equal(fit[a[0]], all_ids[ix])
    train_ids = ix[inner.max(1) > 0.035].tolist()
    oof = np.load(OUT / "classic_oof.npy")
    test_ids = np.flatnonzero(np.isin(all_ids, hold) & (oof.max(1) > 0.035)).tolist()
    scores = train(dataset(rows), train_ids, test_ids)
    np.save(destination, scores)


if __name__ == "__main__":
    main()
