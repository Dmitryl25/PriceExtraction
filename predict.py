"""Generate predictions and validation metrics for CSV files."""

import argparse
import csv
from pathlib import Path

from live_pipeline import predict_rows
from shared import NONE, VERTICALS, evaluate, load


# Загружаем данные, оцениваем val и записываем итоговый CSV.
def main():
    parser = argparse.ArgumentParser(description="Сформировать прогноз ансамбля")
    parser.add_argument(
        "--output", default="Final Answer.csv", help="Путь к итоговому CSV"
    )
    parser.add_argument(
        "--input",
        help="Новый CSV с полями chat_id, vertical и payload",
    )
    args = parser.parse_args()
    if args.input:
        val, test = [], load(args.input)
        predictions = predict_rows(test)
    else:
        val, test = load("val.csv"), load("test.csv")
        predictions = predict_rows(val + test)

    if val:
        report = evaluate(val, predictions[: len(val)])
        print("Macro-F1 на val:", f"{report['macro']:.5f}")
        for vertical in VERTICALS:
            metric = report[vertical]
            print(
                f"{vertical}: {metric['f1']:.5f} (P={metric['P']}, T={metric['T']}, C={metric['C']})"
            )

    if len({r[3] for r in test}) != len(test):
        raise ValueError("В test.csv есть повторяющиеся chat_id")
    with Path(args.output).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        for (_, _, messages, key), prediction in zip(
            test, predictions[len(val) :], strict=True
        ):
            if not prediction or (
                prediction != NONE
                and not any(not m["side"] and prediction in m["text"] for m in messages)
            ):
                raise ValueError(f"Недопустимый ответ для chat_id={key}")
            writer.writerow([key, prediction])
    print("Прогноз сохранён в", args.output)


if __name__ == "__main__":
    main()
