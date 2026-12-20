"""Модели и объединение оценок ансамбля."""

import json
import re

import numpy as np
from scipy.special import expit

from shared import OUT, expanded


# Проверяем текст по регулярному выражению без учёта регистра.
def has(pattern, s):
    # Проверяем текст по переданному шаблону без учёта регистра.
    return bool(re.search(pattern, s, re.IGNORECASE))


from shared import best

# Единицы измерения и календарные обозначения после числа.
TIME = r"^(?:см|мм|м2|м²|кв|кг\b|км|час|сотк|чел|минут|проц|шт|месяц|недел|лет|год|дн|этаж|%|:\d|январ|февра|март|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр)"

# Формулировки бюджета, предела или имеющихся денег перед суммой.
BUDGET = r"(?:бюджет(?!н)|рас+чит[ыа]|располагаю|в пределах|на руках|могу предложить|можем позволить|есть в наличии|есть наличн|ищем до|ориентируюсь на|цену вижу|расценк|планировал.{0,6}до)[^\d.!?]{0,20}$"


# Корректируем оценку кандидата по его роли и контексту.
def modify(cat, ms, i, a, b, p):
    text = ms[i]["text"]
    raw = text[a:b]
    l = text[:a].lower().rstrip()
    r = text[b:].lower().lstrip()
    prev = ms[i - 1]["text"].lower()[-180:] if i and ms[i - 1]["side"] else ""
    ms[i + 1]["text"].lower()[:140] if i + 1 < len(ms) and ms[i + 1]["side"] else ""
    # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
    lead = re.sub(r"\d+([.,]\d+)?\s*[-–—]\s*$", "", l).rstrip()
    # Проверяем цифры и структуру записи суммы.
    if (
        has(TIME, r)
        or has(r"м$", raw)
        and has(r"^[2²]", r)
        or has(r"^(?:19|20)\d{2}$", raw)
        and has("год|конца|начал|выпуск|середин", l[-15:])
    ):
        return raw, p * 0.04
    # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
    if has(r"^\s*[-–—]\s*\d", r):
        return raw, p * 0.16
    # Проверяем суммы скидки, доплаты, обмена или доставки, единицы измерения, количество или другие неценовые значения, упоминания цены или стоимости.
    if has(
        r"доплат[аы]?(.{0,6})$|залог(.{0,5})$|скидк\w* на$|пробег.{0,9}$|поднять цену на$",
        l,
    ) or has(r"^доплат", r):
        return raw, p * 0.08
    if cat == "Realty":
        # Сопоставляем контекст суммы с шаблонами цены и сопутствующих условий.
        if has(
            r"за сотку|цена за сотку|агентск|комисси|рассрочк|собственник\w* предлагает|валют|серьезно|фейк|у вас цена|в объявлении|написано|застройщик продавал",
            text,
        ) and not has("готов купить|предложить|рассмотрит", text):
            return raw, p * 0.12
        # Проверяем признаки отказа или неприемлемой цены, признаки предложения или согласования цены.
        if has(
            r"^(?:это )?(?:дорого|не готов|не потяну|много|выходит за рамки|это слишком|входит|мы уже|было)|^.{0,12}верно\?",
            r,
        ):
            return raw, p * 0.12
        # Проверяем признаки предложения или согласования цены.
        if has(r"\b(?:за|до|по)$", lead) and has(
            r"готов\w* купить|(?:смогу|могу|хочу) купить|сдадите|сниму|арендовать|длительный срок|снимать|сдать|снять|продадите|согласны|ищу|ищем",
            text,
        ):
            p = max(p, 0.81)
        # Проверяем признаки бюджета или верхней границы.
        if has(r"\b(?:наличные|у нас|у меня|на руках)$", lead) and (
            has(r"^есть|^наличн", r) or has(r"наличные|есть|на руках", l)
        ):
            p = max(0.86, p)
        # Проверяем разделители и границы фрагмента.
        if has(r"^(?:/мес(?:яц)?|[+]\s*(?:ку\b|к\.у\.))", r):
            # Проверяем разделители и границы фрагмента.
            end = re.match(
                r"\s*(?:/мес(?:яц)?|[+]\s*(?:ку\b|к\.у\.))", text[b:], re.IGNORECASE
            )
            if end:
                raw += end[0]
        # Проверяем цифры и структуру записи суммы.
        if has(r"^\d+$", raw) and has("^(в месяц|в сутки)", r) and has("за$|по$", l):
            # Проверяем разделители и границы фрагмента.
            raw += re.match(r"\s*в (?:месяц|сутки)", text[b:], re.IGNORECASE)[0]
        # Проверяем признаки бюджета или верхней границы, цифры и структуру записи суммы, разделители и границы фрагмента.
        if has(r"^\s*\+\s*\d{4,}\b", text[b:]) and has("максим|бюджет", l):
            # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
            raw += re.match(r"\s*\+\s*\d{4,}\b", text[b:])[0]
        # Проверяем обозначения валюты или разрядности суммы.
        if has(r"млн\. *руб$", raw) and text[b : b + 1] == ".":
            raw += "."
        # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
        if has(r"^\d+[.,]\d+\s*[-–]$", l) and not r:
            p = max(0.7, p)
        # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
        if has(r"^\d+[.,]\d+$", raw) and has(r"^\d+[.,]\d+$", prev) and not l and not r:
            p = max(0.78, p)
    if cat == "Services":
        # Проверяем признаки бюджета или верхней границы, разделители и границы фрагмента.
        if has(r"бюджет на услугу от:?\s*$", lead) and "бюджет на услугу до" in r:
            return raw, 0.0
        # Проверяем признаки отказа или неприемлемой цены, упоминания прошлых цен, рынка или другого предложения, признаки предложения или согласования цены.
        if has(
            r"^(?:дорого|это дорого|много|не готов|получается|выходит|наш[её]л|дороговато|не потяну|дороговато|это за какую)",
            r,
        ) or has(
            r"покупал[аи]? за$|в объявлении|прайсе|указано|правильно (?:я )?пон|платил[аи]? за$|продана за$|ушло за$",
            l[-55:],
        ):
            return raw, p * 0.08
        # Проверяем единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы.
        if (
            has(
                r"сколько лет|какой адрес|метраж|пробег|какой год|какая память|время|какое число",
                prev,
            )
            and raw.isdigit()
        ):
            return raw, p * 0.15
        # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
        if (
            has(r"^[-–]\d|^см|^мм", r)
            or has(r"^\d{1,2}:\d\d", prev)
            and raw.isdigit()
            and int(raw) <= 31
        ):
            return raw, p * 0.1
        # Проверяем признаки бюджета или верхней границы, цифры и структуру записи суммы.
        if has(r"^(\d|один|два|две|три)$", raw) and not has("за$|бюджет|до$", lead):
            return raw, p * 0.1
        # Проверяем признаки бюджета или верхней границы, обозначения валюты или разрядности суммы.
        if (
            has(r"тысяч[аиу]?$", l)
            and raw.isdigit()
            and has("улож|бюджет|максим", text)
        ):
            # Проверяем обозначения валюты или разрядности суммы, разделители и границы фрагмента.
            raw = re.search(r"тысяч[аиу]?\s*$", text[:a], re.IGNORECASE)[0] + raw
        # Сопоставляем контекст суммы с шаблонами цены и сопутствующих условий.
        if has(
            r"^(?:не\s+)?(?:договорим|сдела[еий]|устроит|поедет|сможем договор|готовы взять|(?:не )?возьм[её]те|выкупите|потолок|(?:за|на|ха) сутки|предложили|минимум)|^.{0,3}для (?:этой|текущей) задач",
            r,
        ):
            p = max(0.86, p)
        # Проверяем признаки предложения или согласования цены, разделители и границы фрагмента.
        if has(
            r"(?:предлагаем|предложил|давайте|готов отдать|могу отдать за|куплю|хотел бы за|хотя бы за|крайн[яа]я|край это|предлагаю|могу дать|договорил[аи]сь на|давайте хотя.?бы|хочу по|ближе к|в райо?не|до|хотелось бы.{0,15}более)\s*$",
            lead,
        ):
            p = max(0.84, p)
        # Проверяем признаки бюджета или верхней границы, разделители и границы фрагмента, упоминания цены или стоимости.
        if (
            has(r"^(?:за|по)?\s*$", l)
            and has(
                r"какой.{0,10}бюджет|какую.{0,8}сумму|рас+читыва|крайн.{0,5}цен|за сколько.{0,15}отда|по цене что|за какую сумму",
                prev,
            )
            and len(r) < 22
        ):
            p = max(0.78, p)
        # Проверяем признаки предложения или согласования цены, разделители и границы фрагмента.
        if has(r"за\s*(?:\+-)?$", lead) and has(
            r"собрать|что можете привезти|договор|сможете|поедете|возьмете|выкупите|привезти|куплю|сдела[те]|заказа[ть]|уступк|отвезти",
            text,
        ):
            p = max(0.77, p)
        # Проверяем обозначения валюты или разрядности суммы.
        if has("р$|₽$", raw) and has("интересно|работаем|согласны", text):
            p = max(0.77, p)
        # Проверяем единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы.
        if (
            not l
            and has(r"^\d{3,5}$", raw)
            and has(r"можно (?:завтра|сегодня|на)|записаться", r)
        ):
            p = max(p, 0.7)
        # Проверяем признаки бюджета или верхней границы.
        if has("на сколько|на какой бюджет", prev) and len(r) > 55 and not l:
            return raw, p * 0.05
        # Проверяем упоминания прошлых цен, рынка или другого предложения.
        if has(r"^отдам за$", l) and has(
            r"покупал|возврат", " ".join(m["text"] for m in ms[:i] if not m["side"])
        ):
            p *= 0.25
    # Проверяем признаки бюджета или верхней границы.
    if has(BUDGET, lead) or has(
        r"^(бюджет|уложи|это максимум|максимум\b|могу дать|предлагаю)", r
    ):
        p = max(0.94, p)
    return raw, p


# Собираем оценки компонентов для каждого найденного фрагмента.
def calc(rows, oof=False, base=False, diagnose=False, specialized=False, *, cache=OUT):
    tag = "oof" if oof else "scores"
    cross = {
        (i, s): expit(z)
        for i, s, z in json.loads((OUT / f"cross_encoder_{tag}.json").read_text())
    }
    qa = {
        (i, s): expit(z / 2)
        for i, s, z in json.loads((OUT / f"question_answering_{tag}.json").read_text())
    }
    lr, cat = (
        np.load(OUT / "classic_oof.npy").T
        if oof
        else (np.load(OUT / "lr.npy"), np.load(OUT / "cat.npy"))
    )
    bert = np.load(cache / ("base_hold.npy" if oof else "base.npy")) if base else None
    ids, spans, scores, orig, unadj = [], [], [], [], []
    for idx, (c, _, ms, _) in enumerate(rows):
        for i, a, b, _ in expanded(ms):
            j = len(ids)
            s = ms[i]["text"][a:b]
            p = (
                0.45 * cat[j]
                + 0.2 * lr[j]
                + 0.23 * cross[idx, s]
                + 0.12 * qa.get((idx, s), 0)
            )
            if base:
                p = 0.56 * p + 0.44 * bert[j]
            if base and specialized and c in ("Transport", "Goods"):
                p = 0.5 * bert[j] + 0.35 * cat[j] + 0.15 * lr[j]
            orig.append(s)
            unadj.append(p)
            raw, q = (
                modify(c, ms, i, a, b, p) if c in ("Realty", "Services") else (s, p)
            )
            ids.append(idx)
            spans.append(raw)
            scores.append(q)

    # Выбираем цену по оценке и порогу уверенности.
    def predict(strings, values):
        pred, top = best(rows, (ids, strings), values)
        return np.where(top >= 0.4, pred, "NONE")

    if diagnose:
        return (
            np.array(ids),
            np.array(orig),
            np.array(unadj),
            np.array(spans),
            np.array(scores),
        )
    return predict(orig, unadj), predict(spans, scores)


from collections import defaultdict

from shared import OUT


# Суммируем вероятности одинаковых фрагментов в диалоге.
def dialogue_probs(ids, strings, values):
    # Repeated occurrences compete under one softmax. Sum mass for the same answer.
    totals = defaultdict(float)
    for i, s, p in zip(ids, strings, values, strict=True):
        totals[i, s] += p
    return np.array([totals[i, s] for i, s in zip(ids, strings)])


from shared import NONE, OUT


# Читаем сохранённые оценки извлечённых фрагментов.
def read_scores(name, held, *, cache=OUT):
    path = cache / f"{name}_{'hold' if held else 'scores'}.json"
    return {int(i): scores for i, scores in json.loads(path.read_text()).items()}


# Объединяем оценки классических моделей и языковых моделей.
def build(rows, held, tiny_only=False, *, cache=OUT):
    ids, original, p, spans, q = calc(
        rows, oof=held, base=True, diagnose=True, specialized=True, cache=cache
    )
    suffix = "_hold" if held else ""
    # Cached candidate scores follow the original CSV order. A prefix such as
    # val.csv alone uses the corresponding prefix of the saved predictions.
    tiny = dialogue_probs(
        ids, original, np.load(cache / f"dialogue_tiny{suffix}.npy")[: len(ids)]
    )
    base = dialogue_probs(
        ids, original, np.load(cache / f"dialogue_base{suffix}.npy")[: len(ids)]
    )
    adjusted = np.where(p < 0.05, np.minimum(p, q), q)
    old_scores = 0.55 * adjusted + 0.45 * (0.7 * base + 0.3 * tiny)
    old = defaultdict(dict)
    for i, s, score in zip(ids, spans, old_scores, strict=True):
        old[i][s] = max(score, old[i].get(s, 0))

    reader_tiny = read_scores("span_tiny", held, cache=cache)
    if tiny_only:
        return old, reader_tiny
    reader_base = read_scores("span_base", held, cache=cache)
    qa = {}
    for i in reader_tiny.keys() | reader_base.keys():
        a = reader_tiny.get(i, {})
        b = reader_base.get(i, {})
        qa[i] = {
            s: 0.25 * a.get(s, 0) + 0.75 * b.get(s, 0) for s in a.keys() | b.keys()
        }
    return old, qa


# Выбираем наиболее вероятную цену с учётом модели границ.
def variants(old, qa, n, weight, new_minimum):
    prediction = []
    confidence = []
    for i in range(n):
        old_scores = old.get(i, {})
        qa_scores = qa.get(i, {})
        options = dict(old_scores)
        for span in qa_scores:
            if span == NONE:
                continue
            if span in options or qa_scores[span] >= new_minimum:
                options.setdefault(span, 0)
        scores = {
            s: (1 - weight) * value + weight * qa_scores.get(s, 0)
            if s in old_scores
            else weight * qa_scores[s]
            for s, value in options.items()
        }
        best = max(scores, key=lambda s: (scores[s], s), default=NONE)
        prediction.append(best)
        confidence.append(scores.get(best, 0))
    return np.array(prediction), np.array(confidence)


if __name__ == "__main__":
    from experiment_runner import run_experiment

    run_experiment("ensemble", "answer_ensemble.csv")
