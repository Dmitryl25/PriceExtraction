"""Выбор полного повторного упоминания цены для очищенной версии."""

import re

from shared import mentions, rejected

# Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")

# Проверяем обозначения валюты или разрядности суммы, разделители и границы фрагмента.
UNIT = re.compile(
    r"\s*(?:т\.?\s*р|р(?:уб(?:лей|ля|ль)?)?|т|тыс(?:яч[аиу]?)?|к|k|млн|миллион(?:а|ов)?|лям|₽)\.?",
    re.IGNORECASE,
)


# При повторении суммы выбираем подходящую запись с единицей.
def prefer_unit(v, messages, scores, choice):
    if not NUMBER.fullmatch(choice):
        return choice, "keep"
    supported = [
        span
        for span, score in scores.items()
        if score >= 0.25
        and span.startswith(choice)
        and UNIT.fullmatch(span[len(choice) :])
    ]
    if not supported:
        return choice, "keep"
    # Both versions must be real occurrences in the buyer's messages.
    spans = [
        m
        for m in mentions(messages, scores)
        if (m.raw == choice or m.raw in supported) and not rejected(m, v)
    ]
    short = [m for m in spans if m.raw == choice]
    if not short:
        return choice, "keep"
    for m in sorted(spans, key=lambda m: m.score, reverse=True):
        if m.raw == choice:
            continue
        # Сопоставляем контекст суммы с шаблонами цены и сопутствующих условий.
        if re.search(
            r"\b(?:разница|вложений|стоил|ремонт|скидка|тратил|доплата|ему цена|цена была)\b",
            m.left[-30:],
        ) or re.match(r"^(?:разниц|дорог|за доставку|[-–]\d)", m.right):
            continue
        # A standalone amount may be a price check. A verb of negotiation or
        # budget in the same turn makes the full wording a stronger candidate.
        # Проверяем признаки бюджета или верхней границы, признаки предложения или согласования цены, единицы измерения, количество или другие неценовые значения.
        if re.search(
            r"\b(?:за|предложить|рассмотрите|предлагаю|располагаю|у меня (?:щас|сейчас)|у меня есть)$",
            m.left,
        ) or re.match(
            r"^(?:готов[аы]? (?:купить|продать|приехать)|продадите|продайте|рассмотрите|если договоримся|денег договоримся)",
            m.right,
        ):
            return m.raw, "offer_unit"
        # Проверяем обозначения валюты или разрядности суммы, разделители и границы фрагмента.
        if (
            m.score >= 0.4
            and re.fullmatch(
                r"\s*(?:млн|миллион(?:а|ов)?)", m.raw[len(choice) :], re.IGNORECASE
            )
            and not m.left
            and not m.right
        ):
            return m.raw, "million_unit"
    return choice, "keep"


if __name__ == "__main__":
    from experiment_runner import run_experiment

    run_experiment("final", "Final Answer.csv")
