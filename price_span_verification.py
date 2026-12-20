"""Проверка предложений и границ цены."""

import re

from shared import (
    NONE,
    PLACEHOLDER,
    amount,
    bare,
    mentions,
    normalize,
    recheck,
    rejected,
    relative,
)

# Обычные и неразрывные пробелы внутри суммы.
SPACE = r"[ \t\u00a0\u202f]"

# Рубли и валютные символы после суммы.
SPAN_CURRENCY = r"(?:руб(?:л(?:ей|я|ь|е))?|р|₽|€|\$)"

# Обозначение миллионов.
MILLION = r"(?:м(?:лн|ил+и+он(?:а|ов)?)?)"

# Обозначение тысяч, включая распространённые опечатки.
THOUSAND = r"(?:т(?:ыс(?:яч[аиу]?)?|ыщ[аиу]?|ис|ищ)?|[кk])"

UNUSUAL = (
    # Multiple separators, apostrophes, or letters substituted for zeros.
    rf"\d{{1,4}}(?:{SPACE}{{2,}}|{SPACE}*[’'.,/]{SPACE}+|{SPACE}+[.,]{SPACE}*|[’'/])\d{{3}}(?:{SPACE}*{SPAN_CURRENCY})?",
    # Число с отдельно записанными нулями и валютой.
    rf"\d{{2,4}}{SPACE}+00{SPACE}*{SPAN_CURRENCY}",
    # Три буквы «о» вместо трёх нулей.
    rf"\d{{1,5}}{SPACE}*[оo]{{3}}(?:{SPACE}*{SPAN_CURRENCY})?",
    # Compound amounts such as '1м 400т.р' and '1 миллион 600 тысяч'.
    rf"\d{{1,3}}{SPACE}*{MILLION}(?:\.{SPACE}*|{SPACE}+)\d{{1,3}}(?:{SPACE}*{THOUSAND}(?:\.?{SPACE}*{SPAN_CURRENCY})?)?",
    # Составная запись миллионов и тысяч с сокращениями.
    rf"\d{{1,3}}{SPACE}*м\.?{SPACE}*\d{{1,3}}т(?:\.?{SPACE}*{SPAN_CURRENCY})?",
    # Нетипичные сокращения и опечатки в единицах суммы.
    rf"\d+(?:[.,]\d+)?{SPACE}*(?:мили+он(?:а|ов)?|милли+ион|кк|тыщ[аиу]?|тысч|тич|тищ|тисч|тиси?ч|тис|тыч|тч|ка|лур|рубле|рэ|\.тыс)(?:{SPACE}*{SPAN_CURRENCY})?",
    # Запись, в которой слово «тысяч» стоит перед числом.
    rf"тысяч[аиу]?{SPACE}+(?:за{SPACE}+)?\d{{1,4}}",
)

# Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
UNCOMMON_PRICE = re.compile(
    r"(?<![\w.,])(?:" + "|".join(UNUSUAL) + r")(?![\w]|[-–]\d)", re.IGNORECASE
)

# Проверяем единицы измерения, количество или другие неценовые значения, разделители и границы фрагмента.
RATE = re.compile(
    r"\s*(?:/\s*(?:кг|час|м[²2]|шт)|за\s+(?:1\s+)?(?:кв\.?\s*м|квадрат))(?!\w)",
    re.IGNORECASE,
)

# Проверяем признаки бюджета или верхней границы, признаки предложения или согласования цены.
OFFER = re.compile(
    r"\b(?:предл[оа]г[аю]|предложить|рас+мотр|отда(?:ди|шь)|договор|готов|возьму|забер|куплю|бюджет|у меня есть|на руках|продад|собрать|рас+матрива|сниму|по рукам|уступите|купить)"
)

# Проверяем разделители и границы фрагмента, упоминания цены или стоимости.
CORRECTION = re.compile(
    r"\b(?:опечатка|ошиб(?:ся|лась|лись)|ошибочно|неверно написал[аи]?|исправляюсь|перепутал[аи]?)(?:[,. ]+(?:я|в цене|хотел[аи]?|имел[аи]? в виду|верно|за|цена)){0,3}[.,: ]*$"
)


# Восстанавливаем целый фрагмент суммы с необычным написанием.
def recover_spelling(messages, scores, choice):
    for message in messages:
        if message["side"]:
            continue
        text = PLACEHOLDER.sub(lambda match: " " * len(match[0]), message["text"])
        for match in UNCOMMON_PRICE.finditer(text):
            raw = match[0]
            if raw == choice or raw != message["text"][match.start() : match.end()]:
                continue
            # Require token boundaries when checking support from a shorter prediction.
            # Проверяем цифры и структуру записи суммы.
            parts = [
                s
                for s in scores
                if re.search(r"(?<!\d)" + re.escape(s) + r"(?!\d)", raw)
            ]
            # Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы, разделители и границы фрагмента.
            if re.match(r"тысяч", raw, re.IGNORECASE) and re.search(
                r"\d\s*$", text[: match.start()]
            ):
                continue
            if not parts:
                continue
            support = max(scores[s] for s in parts)
            context = normalize(text[max(0, match.start() - 70) : match.end() + 65])
            if choice == NONE:
                # Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы.
                if support < 0.19 or not (
                    OFFER.search(context)
                    or re.fullmatch(r"(?:ну )?тысяч[иа]? (?:за )?\d+[.!?]*", context)
                ):
                    continue
            # Проверяем цифры и структуру записи суммы.
            elif choice not in parts or not re.search(r"\d", choice):
                continue
            # Проверяем суммы скидки, доплаты, обмена или доставки, упоминания прошлых цен, рынка или другого предложения, единицы измерения, количество или другие неценовые значения.
            if re.search(
                r"\b(?:уже купил|покупал|продал|пробег|сдал|доплат|залог)", context
            ):
                continue
            # Проверяем цифры и структуру записи суммы.
            if re.search(r"(?:\d/\d|\dка\b)", raw.lower()) and not OFFER.search(
                context
            ):
                continue
            return raw
    return choice


# Уточняем границы выбранной цены в тексте покупателя.
def exact_span(vertical, messages, scores, choice):
    if choice == NONE:
        return choice
    if vertical == "Realty":
        # A bare frequency is usually the billing period rather than part of the price.
        # Проверяем разделители и границы фрагмента.
        choice = re.sub(r"\s+в (?:месяц|сутки)$", "", choice, flags=re.IGNORECASE)
        for option, p in scores.items():
            # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
            if p >= 0.2 and re.fullmatch(
                r"\d+(?:[.,]\d+)?\s*\+\s*" + re.escape(choice), option
            ):
                return option
    for message in messages:
        if message["side"]:
            continue
        text = message["text"]
        # Проверяем цифры и структуру записи суммы.
        for match in re.finditer(r"(?<!\d)" + re.escape(choice) + r"(?!\d)", text):
            right = text[match.end() :]
            left = normalize(text[: match.start()])
            if right.startswith("₽") and choice[-1].isdigit():
                return choice + "₽"
            if vertical in ("Services", "Realty") and (rate := RATE.match(right)):
                return choice + rate[0]
            # Проверяем признаки предложения или согласования цены, обозначения валюты или разрядности суммы, разделители и границы фрагмента.
            if re.search(r"(?:млн|руб)$", choice, re.IGNORECASE) and re.match(
                r"\.\s+(?:отдадите|продадите|договоримся|уступите|согласны|заберу|рассмотрите)\b",
                right,
                re.IGNORECASE,
            ):
                return choice + "."
            # Проверяем разделители и границы фрагмента.
            if (
                vertical == "Realty"
                and re.match(r"/\s+месяц\b", right, re.IGNORECASE)
                and "бюджет" in left
            ):
                # Проверяем разделители и границы фрагмента.
                return choice + re.match(r"/\s+месяц", right, re.IGNORECASE)[0]
    return choice


# Проверяем признаки явного предложения со стороны покупателя.
def firm_offer(m):
    l, r = m.left, m.right
    # Проверяем единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы, разделители и границы фрагмента.
    if re.match(r"^(?:час|дн|лет|мес|км|шт|кг|минут|год|метр|м2|см|[-–]\s*\d)", r):
        return False
    # Сопоставляем контекст суммы с шаблонами цены и сопутствующих условий.
    return bool(
        re.search(
            r"\b(?:могу купить(?: еще)?|смогу отдать сумму|сможем купить|продайте(?: мне)?(?: его)? за|дам|готовы на|готов на|денег|край это|мой бюджет до|рассчитываю на|торг до)$",
            l,
        )
        or re.match(
            r"^(?:это )?(?:край края|последняя цена.{0,12}могу предложить|наличка\b|(?:ни|не) (?:тебе|вам) (?:ни|не) (?:мне|нам)|уложим|готов приехать купить|мб рассмотр|нормальный цен+ик)",
            r,
        )
        or (
            r.startswith(("ни как", "не как", "никак", "не получится", "интересует"))
            and re.search(r"\b(?:за|предложить|до|салам|ассалам)", l)
        )
    )


# Применяем проверку предложений и границ выбранной цены.
def resolve(vertical, messages, scores, baseline):
    selected, reason = recheck(vertical, messages, scores, baseline)
    candidates = [m for m in mentions(messages, scores) if not rejected(m, vertical)]
    current = [m for m in candidates if m.raw == selected]
    if current:
        first = min(m.turn for m in current)
        for m in reversed(candidates):
            if m.turn > first and m.score >= 0.15 and CORRECTION.search(m.left):
                return m.raw, "correction"
        # A question about quantity can also come from the buyer in a separate turn.
        # Проверяем единицы измерения, количество или другие неценовые значения.
        if any(
            (amount(m.raw) or 0) <= 50
            and re.search(
                r"сколько (?:вам )?(?:взять|штук|нужно)", normalize(msg["text"])
            )
            for m in current
            for msg in messages[max(0, m.turn - 2) : m.turn]
        ):
            # Проверяем признаки предложения или согласования цены.
            offers = [
                m
                for m in candidates
                if m.score > 0.25
                and re.search(r"\b(?:готов|заберу|куплю) за$", m.left)
                and (amount(m.raw) or 0) > 100
            ]
            if offers:
                return max(offers, key=lambda m: m.score).raw, "quantity"
    if baseline == NONE:
        # Keep the explicitly stated total when the buyer also itemises the cost.
        for m in candidates:
            # Проверяем признаки предложения или согласования цены.
            if (
                m.score >= 0.12
                and re.search(r"\bитого[ :—-]+$", m.left)
                and re.search(r"готов\w* (?:платить|заплатить)", m.left)
            ):
                return m.raw, "total"
        if vertical == "Realty" and selected == NONE:
            for s, p in scores.items():
                # Проверяем разделители и границы фрагмента.
                short = re.split(r"\s*(?:/\s*мес|\+\s*ку\b)", s, flags=re.IGNORECASE)[0]
                # Проверяем признаки предложения или согласования цены.
                if (
                    short != s
                    and p >= 0.16
                    and any(
                        not m["side"]
                        and s in m["text"]
                        and re.search(
                            r"договориться|рассмотр\w+ ли|сниму|сдадите|готов\w* снять",
                            normalize(m["text"]),
                        )
                        for m in messages
                    )
                ):
                    return short, "rent"
    if vertical == "Services":
        if selected != NONE and any(m.raw == selected and bare(m) for m in current):
            # A third-party quote may be given in a separate message.
            for offer in current:
                earlier = messages[max(0, offer.turn - 4) : offer.turn]
                # Проверяем признаки предложения или согласования цены, единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы.
                if re.fullmatch(
                    r"(?:за )?\d+[.!]?", normalize(messages[offer.turn]["text"])
                ) and any(
                    not msg["side"]
                    and re.search(
                        r"наш(?:ел|ла|ли) .{0,18}(?:выгодн|дешевле)|уже (?:заказал|договорил)",
                        normalize(msg["text"]),
                    )
                    for msg in earlier
                ):
                    return NONE, "other_provider"
        if selected == NONE and baseline == NONE:
            for m in candidates:
                # Проверяем цифры и структуру записи суммы.
                if (
                    m.score > 0.3
                    and not m.left
                    and re.fullmatch(r"\d{3,5}", m.raw)
                    and re.search(
                        r"\b(?:если да|можно) (?:можно |записаться |тогда )?на \d",
                        m.right,
                    )
                ):
                    return m.raw, "booking"
                # Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы.
                if re.search(r"\d(?:руб|р|₽)$", normalize(m.raw)) and re.search(
                    r"интересно\?|работаем\?|возьметесь\?", m.right
                ):
                    next_seller = " ".join(
                        normalize(msg["text"])
                        for msg in messages[m.turn + 1 : m.turn + 4]
                        if msg["side"]
                    )
                    # Проверяем цифры и структуру записи суммы.
                    digits = re.sub(r"\D", "", m.raw)
                    # Сопоставляем контекст суммы с шаблонами цены и сопутствующих условий.
                    if re.search(
                        r"(?<!\d)" + digits + r"\s*(?:р|₽)", next_seller
                    ) and re.search(r"цен|дешев|стоит|заказ|сдела", next_seller):
                        return m.raw, "unit_offer"

    for m in candidates:
        if m.raw == selected:
            continue
        if selected == NONE and baseline == NONE and m.score >= 0.30 and firm_offer(m):
            selected, reason = m.raw, "offer"
        elif (
            current
            and m.turn > max(o.turn for o in current)
            and 1.001 < relative(amount(m.raw), amount(selected)) < 1.6
        ):
            # Проверяем признаки бюджета или верхней границы.
            if re.search(r"\b(?:край|потолок|максимум) (?:это|будет)$", m.left):
                selected, reason = m.raw, "ceiling"
            # Проверяем последующее более высокое предложение и формулировку согласия.
            elif m.score >= 0.15 and (
                firm_offer(m)
                or (
                    m.score >= 0.30
                    and (
                        bare(m)
                        or re.fullmatch(r"здравствуйте[,! ]+еще раз[.!]?", m.left)
                        and m.right == "?"
                    )
                )
            ):
                selected, reason = m.raw, "counteroffer"
    if reason in ("counteroffer", "maximum"):
        # Prefer notation with a unit if the new ceiling repeats an earlier amount.
        for m in candidates:
            # Проверяем обозначения валюты или разрядности суммы, разделители и границы фрагмента.
            if (
                m.score >= 0.4
                and m.raw.startswith(selected)
                and re.fullmatch(
                    r"\s*(?:млн|тыс|тысяч|к|тр)", normalize(m.raw[len(selected) :])
                )
                and abs(relative(amount(m.raw), amount(selected)) - 1) < 1e-6
            ):
                selected = m.raw
                break
    repaired = recover_spelling(messages, scores, selected)
    if repaired != selected:
        return repaired, "spelling"
    formatted = exact_span(vertical, messages, scores, selected)
    return formatted, ("unit" if formatted != selected else reason)


if __name__ == "__main__":
    from experiment_runner import run_experiment

    run_experiment("price", "answer_price_check.csv")
