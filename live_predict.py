"""Предсказание цены из JSON-диалога, переданного через аргумент или stdin."""

import argparse
import contextlib
import json
import sys

from live_pipeline import predict_dialogue


# Читаем диалог и выводим найденную цену без преобразования её текста.
def main():
    parser = argparse.ArgumentParser(description="Найти максимальную цену покупателя")
    parser.add_argument(
        "--vertical",
        required=True,
        choices=("Goods", "Transport", "Realty", "Services"),
    )
    parser.add_argument(
        "--payload", help="JSON-массив сообщений; без аргумента читается stdin"
    )
    args = parser.parse_args()
    messages = json.loads(
        args.payload if args.payload is not None else sys.stdin.read()
    )
    with contextlib.redirect_stdout(sys.stderr):
        result = predict_dialogue(args.vertical, messages)
    print(result)


if __name__ == "__main__":
    main()
