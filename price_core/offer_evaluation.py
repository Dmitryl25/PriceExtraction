"""Compare successive buyer-price postprocessors with cached fold predictions."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from price_core.compare_dialogue import paired
from price_core.grouped_cross_validation import groups_for
from price_span_verification import resolve
from shared import NONE, OUT, ensemble, evaluate, folds, run, save, split_data


# Сравниваем точные ответы двух версий и их метрики.
def compare(rows, old, updated, labels):
    changes = [
        (g, a, b)
        for (_, g, _, _), a, b in zip(rows, old, updated, strict=True)
        if a != b
    ]
    return {
        "n": len(rows),
        labels[0]: evaluate(rows, old),
        labels[1]: evaluate(rows, updated),
        "fixes": sum(int(g == b) for g, _, b in changes),
        "regressions": sum(int(g == a) for g, a, _ in changes),
        "delta": paired(rows, old, updated),
    }


# Сверяем прогнозы с сохранёнными ответами по идентификаторам.
def check_reference(path, rows, prices):
    with path.open(encoding="utf-8", newline="") as f:
        actual = [(r["chat_id"], r["target_price"]) for r in csv.DictReader(f)]
    if actual != [(r[3], p) for r, p in zip(rows, prices, strict=True)]:
        raise ValueError(f"Prediction reconstruction mismatch in {path}")


# Запускаем проверку цены и сравниваем её с ансамблем на val.
def evaluate_50b():
    """Reproduce the price verification experiment and compare it with the ensemble on val."""
    _, val, test = split_data()
    predictions, scores = ensemble(val + test, False)
    updated, changes = run(val + test, predictions, scores, resolve)
    for split, rows, base in (
        ("val", val, predictions[: len(val)]),
        ("test", test, predictions[len(val) :]),
    ):
        check_reference(OUT / f"ensemble_{split}.csv", rows, base)
    report = {
        "comparison": compare(
            val,
            predictions[: len(val)],
            updated[: len(val)],
            ("ensemble", "price_spans"),
        ),
        "changed": len(changes),
    }
    save("price_spans_cleaned", val, test, updated, report)
    Path("answer_price_check.csv").write_bytes(
        (OUT / "price_spans_cleaned_test.csv").read_bytes()
    )


# Последовательно оцениваем этапы обработки на фолдах и val.
def evaluate_stages(stages):
    """Report each stage relative to price verification and, if different, its immediate predecessor."""
    train, val, test = split_data()
    group = groups_for(train)
    names = ["price_spans", *(name for name, _ in stages)]
    tags = [name.split("_")[0] for name in names]
    reports = {name: {} for name, _ in stages}
    diffs = {name: [] for name, _ in stages}
    pooled = []
    outputs = [[] for _ in names]

    # Применяем этапы обработки к одному набору диалогов.
    def predict(split, rows, ensemble_predictions, scores):
        base, _ = run(rows, ensemble_predictions, scores, resolve)
        batches = [base]
        for j, (name, fn) in enumerate(stages, 1):
            updated, changes = run(rows, batches[-1], scores, fn)
            for (_, _, ms, key), p in zip(rows, updated, strict=True):
                if not p or (
                    p != NONE and not any(not m["side"] and p in m["text"] for m in ms)
                ):
                    raise ValueError(f"Invalid buyer span in {key}")
            diffs[name].extend((split, *z) for z in changes)
            changed = Counter(
                row[0] for row, a, b in zip(rows, base, updated, strict=True) if a != b
            )
            info = {
                "n": len(rows),
                "rules": dict(Counter(z[5] for z in changes)),
                "changed_vs_previous": len(changes),
                "changed_vs_price_spans": sum(changed.values()),
                "verticals_vs_price_spans": dict(changed),
            }
            if split != "test":
                info.update(compare(rows, base, updated, (tags[0], tags[j])))
                if j > 1:
                    info["vs_previous"] = compare(
                        rows, batches[-1], updated, (tags[j - 1], tags[j])
                    )
                print(
                    split,
                    name,
                    info[tags[0]]["macro"],
                    info[tags[j]]["macro"],
                    info["delta"],
                    flush=True,
                )
            reports[name][split] = info
            batches.append(updated)
        return batches

    for k, (fit, hold) in enumerate(folds(train)):
        ids = hold[~np.isin(group[hold], group[fit])]
        subset = [train[j] for j in ids]
        preds, scores = ensemble(
            train,
            True,
            cache=OUT if k == 0 else OUT / ("fold_first" if k == 1 else "fold_second"),
        )
        tag = ("fold_initial", "fold_first", "fold_second")[k]
        batches = predict(tag, subset, preds[ids], [scores[j] for j in ids])
        for name, _ in stages:
            reports[name][tag]["duplicates_excluded"] = len(hold) - len(ids)
        pooled.extend(subset)
        for out, batch in zip(outputs, batches, strict=True):
            out.extend(batch)
    for j, (name, _) in enumerate(stages, 1):
        for split, start in (
            ("oof", 0),
            ("transfer", reports[name]["fold_initial"]["n"]),
        ):
            summary = compare(
                pooled[start:],
                outputs[0][start:],
                outputs[j][start:],
                (tags[0], tags[j]),
            )
            if j > 1:
                summary["vs_previous"] = compare(
                    pooled[start:],
                    outputs[j - 1][start:],
                    outputs[j][start:],
                    (tags[j - 1], tags[j]),
                )
            reports[name][split] = summary

    preds, scores = ensemble(val + test, False)
    pv = predict("val", val, preds[: len(val)], scores[: len(val)])
    pt = predict("test", test, preds[len(val) :], scores[len(val) :])
    for j, (name, _) in enumerate(stages, 1):
        print(name, reports[name]["test"])
        save(name, val, test, pv[j] + pt[j], reports[name])
        with (OUT / f"{name}_changes.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "split",
                    "row",
                    "chat_id",
                    "vertical",
                    "baseline",
                    "prediction",
                    "reason",
                    "gold",
                ]
            )
            writer.writerows(diffs[name])
        if name == "repeated_price_cleaned":
            Path("Final Answer.csv").write_bytes((OUT / f"{name}_test.csv").read_bytes())
