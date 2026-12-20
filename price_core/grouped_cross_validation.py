"""Grouped cross-validation and candidate-level offer classification."""

import json
from collections import defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from price_core.trees import cat_scores, numeric
from shared import NONE, OUT, VERTICALS, best, evaluate, expanded, features, split_data


# Объединяем одинаковые диалоги и идентификаторы в группы.
def groups_for(rows):
    # Union by chat ID and exact message sequence so neither can cross folds.
    parent = list(range(len(rows)))

    # Находим представителя группы для текущего диалога.
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ids, payloads = {}, {}
    for i, (_, _, messages, key) in enumerate(rows):
        payload = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        for seen, value in ((ids, key), (payloads, payload)):
            if value in seen:
                parent[root(i)] = root(seen[value])
            else:
                seen[value] = i
    return np.array([root(i) for i in range(len(rows))])


# Формируем стратифицированные фолды без пересечения групп.
def grouped_folds(rows, k=3):
    groups = groups_for(rows)
    labels = [r[0] + str(r[1] != NONE) for r in rows]
    return list(
        StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=121).split(
            rows, labels, groups
        )
    )


# Выбираем ответы по порогам для каждой категории.
def threshold_predict(rows, data, scores, thresholds):
    pred, confidence = best(rows, data, scores)
    return np.where(
        confidence >= np.array([thresholds[r[0]] for r in rows]), pred, NONE
    )


# Подбираем порог каждой категории по macro-F1.
def optimize(rows, data, scores):
    answer = {}
    for v in VERTICALS:
        bestscore, threshold = -1, 0.4
        for t in np.arange(0.15, 0.81, 0.025):
            pred = threshold_predict(
                rows, data, scores, {name: t for name in VERTICALS}
            )
            value = evaluate(rows, pred)[v]["f1"]
            if value > bestscore:
                bestscore, threshold = value, float(t)
        answer[v] = round(threshold, 3)
    return answer


# Подсчитываем типы ошибок по категориям.
def error_report(rows, preds):
    report = defaultdict(lambda: defaultdict(int))
    for (vertical, gold, ms, _), pred in zip(rows, preds, strict=True):
        if gold == pred:
            continue
        if gold == NONE:
            typ = "false_positive"
        elif not any(not m["side"] and gold in m["text"] for m in ms):
            typ = "gold_absent_buyer"
        elif not any(ms[i]["text"][a:b] == gold for i, a, b, _ in expanded(ms)):
            typ = "candidate_missing"
        elif pred == NONE:
            typ = "false_negative"
        else:
            typ = "wrong_candidate"
        report[vertical][typ] += 1
    return report


# Выполняем групповую кросс-валидацию и сохраняем результаты.
def main():
    train, val, test = split_data()
    allrows = train + val + test
    tr = features(train, expanded)
    vt = features(val + test, expanded)
    matrix = numeric(allrows)
    windows = np.array(tr[2] + vt[2])
    labels = np.array([train[i][1] == s for i, s in zip(*tr[:2])])
    n = len(labels)
    oof = np.full(n, np.nan)
    assignments = np.empty(len(train), dtype=int)
    folds = grouped_folds(train)
    for fold, (fit, hold) in enumerate(folds):
        print("fold", fold, flush=True)
        fitmask = np.isin(tr[0], fit)
        holdmask = np.isin(tr[0], hold)
        oof[holdmask] = cat_scores(
            matrix[:n],
            windows[:n],
            labels,
            fitmask,
            holdmask,
        )
        assignments[hold] = fold
    assert np.isfinite(oof).all()
    # Thresholds for each fold are chosen only on the remaining folds' OOF predictions.
    predictions = np.full(len(train), NONE, dtype=object)
    per_fold = []
    for fold, (fit, hold) in enumerate(folds):
        fitmask = np.isin(tr[0], fit)
        ids = tr[0][fitmask]
        mapped = np.full(len(train), -1, dtype=int)
        mapped[fit] = np.arange(len(fit))
        sub = (mapped[ids], tr[1][fitmask])
        th = optimize([train[i] for i in fit], sub, oof[fitmask])
        p = threshold_predict(train, tr, oof, th)
        predictions[hold] = p[hold]
        per_fold.append(
            {"thresholds": th, "metrics": evaluate([train[i] for i in hold], p[hold])}
        )
    final_th = optimize(train, tr, oof)
    p = threshold_predict(train, tr, oof, final_th)
    report = {
        "folds": per_fold,
        "cross_fitted": evaluate(train, predictions),
        "optimistic_pooled_thresholds": evaluate(train, p),
        "thresholds": final_th,
        "errors": error_report(train, predictions),
    }
    (OUT / "grouped_cv.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    np.save(OUT / "grouped_candidate_oof.npy", oof)
    np.save(OUT / "grouped_fold_assignment.npy", assignments)
    print("cross-fitted", report["cross_fitted"], flush=True)
    s = cat_scores(matrix, windows, labels, slice(0, n), slice(n, None))
    np.save(OUT / "grouped_candidate_eval.npy", s)
    pred = threshold_predict(val + test, vt, s, final_th)
    from shared import save

    save(
        "grouped",
        val,
        test,
        pred,
        {"cross_fitted": report["cross_fitted"], "thresholds": final_th},
    )


if __name__ == "__main__":
    main()
