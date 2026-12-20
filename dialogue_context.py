"""Проверка соседних реплик для очищенной версии."""

import re

from price_span_verification import CORRECTION
from shared import (
    NONE,
    PLACEHOLDER,
    PRICE,
    amount,
    bare,
    mentions,
    normalize,
    rejected,
    relative,
)

# Проверяем признаки бюджета или верхней границы, признаки предложения или согласования цены, упоминания цены или стоимости.
BUDGET = re.compile(
    r"\b(?:бюджет|на как(?:ую сум+у|ие деньги)|сколько (?:вы )?(?:можете |готовы )?предложи"
    r"|ваш[аи] (?:цена|предложения)|назовите (?:свою |минимальную )?(?:цену|сум)"
    r"|рас+читывае|сколько готовы (?:дать|заплатить))"
)

# Проверяем единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы, разделители и границы фрагмента.
UNITS = re.compile(
    r"^(?:шт|чел|метр|час|дня|дней|год|лет|сек|мин|мес|км|кг|тонн|соток|кв\b|м[²2]|%|[-:–]\s*\d)"
)

# Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы, разделители и границы фрагмента.
CURRENCY = re.compile(
    r"(?:₽|\d\s*(?:т\.?\s*р|руб(?:лей|ля)?|р|тыс(?:яч[аиу]?)?|[кk]))\.?$", re.IGNORECASE
)


# Сравниваем числовые значения суммы и цен в тексте.
def same_price(raw, text):
    return any(
        abs(relative(amount(x[0]), amount(raw)) - 1) < 1e-6
        for x in PRICE.finditer(text)
    )


# Собираем соседние реплики указанной стороны диалога.
def surrounding(lines, turn, side, n=4):
    return " ".join(line for s, line in lines[turn + 1 : turn + n + 1] if s == side)


# Определяем, относится ли выбранная сумма к цене покупки.
def exclusion(v, m, lines):
    """Identify non-price uses of a selected span. Check all occurrences before removal."""
    left, right = m.left, m.right
    before = lines[max(0, m.turn - 6) : m.turn]
    prior = " ".join(t for _, t in before)
    later = surrounding(lines, m.turn, False, 15)
    following = surrounding(lines, m.turn, True)
    # Проверяем суммы скидки, доплаты, обмена или доставки, признаки предложения или согласования цены, единицы измерения, количество или другие неценовые значения.
    if re.search(
        r"^(?:(?:готов[аы]?|завтра|сегодня|приехать|могу|вам|еще) ){0,5}доплат(?:ить|ите|а|у|ишь)\b",
        right,
    ) or (
        re.search(r"\bдоплат", prior)
        and re.search(
            r"\b(?:обмен|меняю|менять|доплатите|сколько доплат|машин.{0,30}доплат|доплат.{0,30}машин)",
            " ".join(t for _, t in lines if t),
        )
        and not re.search(
            r"\b(?:налич|куплю|деньг|без обмен|за нал|забер|за вашу|за машину)",
            left + " " + right,
        )
        and (
            bare(m)
            or re.match(r"^(?:можем|давай|готов|согла)", right)
            or re.search(r"\b(?:давайте|давай|могу)(?: хотя бы)?$", left)
        )
    ):
        return "exchange"
    # Проверяем разделители и границы фрагмента.
    if re.match(r"^\+\s*[а-яa-z]", right) and "обмен" in following:
        return "trade_in"
    # Проверяем упоминания прошлых цен, рынка или другого предложения, признаки предложения или согласования цены.
    if bare(m) and re.search(
        r"предложили дешевле|мне предлагали|дешевле (?:нашел|нашла)",
        " ".join(t for s, t in before[-3:] if not s),
    ):
        return "competitor"
    # Проверяем суммы скидки, доплаты, обмена или доставки, упоминания цены или стоимости.
    if (
        re.fullmatch(r"цена[ :]*", left)
        and right.startswith("?")
        and re.search(r"скидк|цена окончательная", later)
        and re.search(r"^да\b|верно", following)
    ):
        return "listing"
    # Проверяем цифры и структуру записи суммы.
    if (
        re.search(r"\b(?:у вас стоял[ао]?|вчера стоил[ао]?) \d", later)
        and re.search("поэтому спросил", later)
        and (bare(m) or left.endswith("за") and right == "?")
        and same_price(m.raw, later)
    ):
        return "listing"
    # Проверяем признаки отказа или неприемлемой цены.
    if (
        bare(m)
        and right.startswith("?")
        and same_price(m.raw, m.previous)
        and re.search(r"\b(?:дороговато|дорого|не потяну)", later)
    ):
        return "echo"
    # Проверяем суммы скидки, доплаты, обмена или доставки, обозначения валюты или разрядности суммы.
    if (
        re.search(r"\b(?:скинете|сбросите)$", left)
        and re.search(r"руб|р$|₽", normalize(m.raw))
        and right.startswith("?")
    ):
        return "discount"
    # Проверяем суммы скидки, доплаты, обмена или доставки, признаки отказа или неприемлемой цены.
    if re.match(
        r"^(?:уступите )?на (?:доставку|транспорт|дорогу|бензин)\b", right
    ) and re.search(r"уступите|скинете", left + " " + right):
        return "discount"
    # Проверяем единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы.
    if (
        v == "Goods"
        and (
            re.match(r"^(?:uk\b|us\b|пачек|упаковок|штук)", right)
            or bare(m)
            and re.search(r"упаков\w* \d+|\d+ ?пачек", prior)
        )
        and m.raw[-1].isdigit()
    ):
        return "quantity"
    if v == "Services":
        # Проверяем упоминания прошлых цен, рынка или другого предложения.
        if re.search(
            r"\b(?:купил[аи]?|приобретал[аи]?|покупал[аи]?) (?:его |ее |себе )?за$",
            left,
        ) or re.match(r"^(?:я )?(?:приобретал|покупал)", right):
            return "past_cost"
        # Проверяем если сумма — часть вопроса о составе или стоимости услуги.
        if re.search(r"\b(?:что (?:я получаю|входит)|это не выйдет дороже)\b", left):
            return "scope"
        # Проверяем единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы.
        if bare(m) and re.search(
            r"какое количество|сколько (?:шт|нужно|человек|лет)|какого числа|на какое число",
            m.previous,
        ):
            return "quantity"
        # Проверяем предварительный вопрос о цене без явного предложения.
        if (
            re.search(r"только узнаю цен|просто приценива", prior)
            and re.search(r"получается|обойдется", left)
            and "?" in right
        ):
            return "estimate"
        # Проверяем упоминание предложения другой скупки.
        if re.search(r"(?:другой скуп|вчера за|есть кто|ест кто)", left) and re.search(
            r"предл(?:ожил|агал)", right
        ):
            return "competitor"
        # Проверяем собственную распродажу и предложение продать вещь.
        if (
            "отдам за" in left
            and re.search(
                r"распродаю|вам не нужен|вам не нужна",
                " ".join(t for s, t in lines[: m.turn + 1] if not s),
            )
            and not re.search(r"выкуп|скуп", prior)
        ):
            return "unsolicited"
    return None


# Ищем пропущенную цену с учётом соседних реплик и оценок моделей.
def recover(v, messages, lines, options):
    """Use a second signal from the dialogue to recover offers below the ensemble threshold."""
    for m in sorted(options, key=lambda m: (m.score, len(m.raw)), reverse=True):
        # Проверяем суммы скидки, доплаты, обмена или доставки, единицы измерения, количество или другие неценовые значения.
        if UNITS.match(m.right) or re.search(
            r"\b(?:скидка|залог|предоплата|пробег|оборот|взнос|обмен|доплата)\b",
            m.left[-30:],
        ):
            continue
        # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
        if not amount(m.raw) and not re.fullmatch(r"\d+\s+м", normalize(m.raw)):
            continue
        following = surrounding(lines, m.turn, True)
        later = surrounding(lines, m.turn, False)
        # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента, упоминания цены или стоимости.
        if (
            v == "Transport"
            and re.fullmatch(r"\d+\s+м", normalize(m.raw))
            and re.search(r"уст[ро]оит|устоит|подойдет", m.right)
            and "налич"
            in " ".join(t for s, t in lines[max(0, m.turn - 4) : m.turn] if not s)
        ):
            return m.raw, "cash_offer"
        # Проверяем условное предложение или формулировку «край края».
        if m.score >= 0.12 and (
            re.search(r"\bесли (?:на|за)$", m.left)
            and re.match(r"^(?:вы )?будете согласн", m.right)
            or re.match(r"^(?:это )?(?:мой )?край края\b", m.right)
        ):
            return m.raw, "conditional_offer"
        # Проверяем признаки бюджета или верхней границы, упоминания цены или стоимости.
        if m.score >= 0.12 and re.search(
            r"\b(?:это (?:мой |наш )?(?:потолок|максимум|предел)|больше этой суммы|это все что есть)",
            later,
        ):
            return m.raw, "ceiling_reply"
        # Проверяем обозначения валюты или разрядности суммы.
        if (
            m.score >= 0.05
            and BUDGET.search(m.previous)
            and re.fullmatch(
                r"(?:ну|примерно|около|порядка|для начала|до|в районе|где то|не более|тысяч)?",
                m.left,
            )
            and (not m.right.strip(".,?! ") or re.match(r"^(?:по |на |за )", m.right))
        ):
            return m.raw, "budget_reply"
        # Проверяем признаки бюджета или верхней границы, цифры и структуру записи суммы, разделители и границы фрагмента.
        if m.score >= 0.09 and re.search(
            r"\b(?:у меня всего|мне бы уложиться в|не больше|не более|мой предел|думал[аи]? уложиться в|оцениваю в \d[\d.,]*[-–])$",
            m.left,
        ):
            return m.raw, "limit"
        # Проверяем бюджет аренды с коммунальными платежами.
        if (
            v == "Realty"
            and m.score >= 0.07
            and re.search(r"\bдо$", m.left)
            and re.match(r"^(?:со всеми |вместе с |с )?(?:коммунальн|ку\b|жк)", m.right)
        ):
            return m.raw, "utilities"
        # Проверяем цифры и структуру записи суммы.
        if (
            v == "Realty"
            and m.score >= 0.1
            and re.search(r"\bдо$", m.left)
            and re.match(r"^\d+ сот", m.right)
            and "млн" in normalize(m.raw)
        ):
            return m.raw, "property_budget"
        if v != "Services" or not CURRENCY.search(m.raw):
            continue
        # Проверяем признаки предложения или согласования цены.
        if (
            re.search(r"\b(?:примете|выкупите|заберете|возьмете) за$", m.left)
            and m.score >= 0.1
        ):
            return m.raw, "buyback"
        # Проверяем признаки предложения или согласования цены, упоминания цены или стоимости.
        if re.search(
            r"\b(?:за (?:данную|эту|такую) цену|нереально по цене|за столько не (?:заберу|возьму))\b",
            following,
        ) and (m.right.strip(" .!?") == "" or re.search(r"интересует", m.left)):
            return m.raw, "quote_reply"
        # Проверяем признаки предложения или согласования цены.
        if (
            re.match(
                r"^(?:хорошо|договорились|соглас(?:ен|на|ны)|давайте|отлично)\b", m.left
            )
            and same_price(m.raw, m.previous)
            and re.match(r"^(?:ок|хорошо|договорились)\b", following)
        ):
            return m.raw, "agreed"
    return NONE, "keep"


# Уточняем ответ с помощью контекста и повторных предложений.
def verify(v, messages, scores, choice):
    """Apply the second pass to the price verification prediction, using only dialogue and cached scores."""
    lines = [(m["side"], normalize(PLACEHOLDER.sub(" ", m["text"]))) for m in messages]
    options = [m for m in mentions(messages, scores) if not rejected(m, v)]
    if choice == NONE:
        return recover(v, messages, lines, options)
    selected = [m for m in options if m.raw == choice]
    if selected:
        reasons = [exclusion(v, m, lines) for m in selected]
        if all(reasons):
            return NONE, reasons[0]
        if v == "Transport":
            for m in options:
                if m.turn <= max(o.turn for o in selected) or m.score < 0.23:
                    continue
                # Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы.
                if (
                    re.fullmatch(r"миллион (?:\d{3}|[а-я]+)", normalize(m.raw))
                    and (bare(m) or m.right.startswith("рассмотрю"))
                    and choice.isdigit()
                    and (int(choice) < 100 or amount(m.raw) == int(choice) * 10)
                ):
                    return m.raw, "million"
                # Проверяем обозначения валюты или разрядности суммы.
                if (
                    re.fullmatch(r"[а-я]+ [а-я]+ тысяч", normalize(m.raw))
                    and m.left.endswith("на руках")
                    and "больше" in m.right
                ):
                    return m.raw, "written_limit"
            # Проверяем цифры и структуру записи суммы.
            if re.fullmatch(r"\d{2,3} 000 [тТ]", choice):
                return choice[:-2], "redundant_unit"
        if v == "Realty":
            for m in options:
                # Проверяем максимальную цену покупки при обсуждении аренды.
                if (
                    m.score >= 0.08
                    and re.match(r"^(?:это )?(?:прям )?край\b", m.right)
                    and CURRENCY.search(m.raw)
                    and any("снимать" in s.right for s in selected)
                ):
                    return m.raw, "purchase_limit"
                # Проверяем предложение наличными после сравнения с другим объектом.
                if (
                    m.score >= 0.25
                    and re.match(r"^в? ?наличн", m.right)
                    and any("как и ваша" in s.right for s in selected)
                ):
                    return m.raw, "cash_offer"
        if v != "Services" and not any(CORRECTION.search(m.left) for m in selected):
            higher = []
            for m in options:
                ratio = relative(amount(m.raw), amount(choice))
                if not (
                    1.001 < ratio <= 1.65
                    and m.turn < min(o.turn for o in selected)
                    and m.score >= 0.23
                ):
                    continue
                # Проверяем суммы скидки, доплаты, обмена или доставки, признаки отказа или неприемлемой цены, упоминания прошлых цен, рынка или другого предложения.
                if re.search(
                    r"\b(?:зачем|если бы|раньше|не|скидк\w*|дорого|предлагали|думал)\b",
                    m.left[-35:],
                ) or UNITS.match(m.right):
                    continue
                # Проверяем признаки предложения или согласования цены.
                if (
                    re.match(
                        r"^(?:продажу )?рассмотрите\?|^(?:готов[аы]? )?(?:забрать|заберу|куплю)\b",
                        m.right,
                    )
                    or re.search(
                        r"\b(?:готов купить за|готов предложить|договориться на|заберу за|куплю за)$",
                        m.left,
                    )
                    or (
                        m.left == "за"
                        and m.right == "?"
                        and all(bare(o) for o in selected)
                    )
                ):
                    higher.append(m)
            if higher:
                return max(
                    higher, key=lambda x: relative(amount(x.raw), amount(choice))
                ).raw, "earlier_offer"
    return choice, "keep"


import re

if __name__ == "__main__":
    from experiment_runner import run_experiment

    run_experiment("context", None)
