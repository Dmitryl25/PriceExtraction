"""Оценка обученных компонентов на размеченной проверочной выборке."""

import argparse
import json

from live_pipeline import predict_rows
from shared import evaluate, load


# Считаем метрики модели на всех или части диалогов val.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Оценить только первые диалоги val")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    val = load("val.csv")
    if args.limit:
        val = val[: args.limit]
    predictions = predict_rows(val)
    report = {"n": len(val), "live": evaluate(val, predictions)}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
