"""Запуск отдельных этапов ансамбля и сохранение ответов."""

import csv
from pathlib import Path

from shared import NONE, VERTICALS, evaluate, split_data


# Печатаем качество и сохраняем выбранные цены в CSV.
def write_experiment(val, test, predictions, output):
    if len(predictions) != len(val) + len(test):
        raise ValueError("Число предсказаний не совпадает с числом диалогов")
    report = evaluate(val, predictions[: len(val)])
    print(f"Macro-F1 на val: {report['macro']:.5f}")
    for name in VERTICALS:
        print(f"{name}: {report[name]['f1']:.5f}")
    if output is None:
        return
    if len({row[3] for row in test}) != len(test):
        raise ValueError("В test.csv есть повторяющиеся chat_id")
    with Path(output).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for (_, _, messages, key), price in zip(
            test, predictions[len(val) :], strict=True
        ):
            if not price or (
                price != NONE
                and not any(not m["side"] and price in m["text"] for m in messages)
            ):
                raise ValueError(f"Недопустимый ответ для chat_id={key}")
            writer.writerow([key, price])
    print("Ответы сохранены в", output)


# Вычисляем выбранный этап с помощью обученных моделей.
def run_experiment(stage, output):
    from live_pipeline import predict_rows

    _, val, test = split_data()
    rows = val + test if output else val
    predictions = predict_rows(rows, stage=stage)
    write_experiment(val, test if output else [], predictions, output)
