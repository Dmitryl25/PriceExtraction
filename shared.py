"""Data, candidate generation, scoring and linear baseline shared by experiments."""

import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

# Macro-F1 по четырём категориям.
EXPERIMENTS = (
    {"file": "rules_baseline.py", "name": "Правила", "val": 0.69316, "stepik": None},
    {
        "file": "tfidf_baseline.py",
        "name": "TF-IDF + Logistic Regression",
        "val": 0.80806,
        "stepik": None,
    },
    {
        "file": "model_ensemble.py",
        "name": "Ансамбль",
        "val": 0.91841,
        "stepik": 0.88817,
    },
    {
        "file": "price_span_verification.py",
        "name": "Проверка цены и границ",
        "val": 0.94388,
        "stepik": None,
    },
    {
        "file": "repeated_price.py",
        "name": "Контекст и повторная цена",
        "val": 0.95143,
        "stepik": None,
    },
)

VERTICALS = ("Goods", "Transport", "Realty", "Services")
# Число с десятичной частью или группами по три цифры.
NUMBER = r"\d+(?:[ \t\u00a0\u202f]\d{3}(?!\d)|[.,]\d+)*"
# Обозначения тысяч и миллионов после числа.
MULT = r"(?:тысяч(?:и|у|а)?|тыс|т|[kк]|млн|миллион(?:а|ов)?|лям(?:а|ов)?|мил|мл|м)"
# Обозначения рублей и валютные символы.
CUR = r"(?:рублей|рубля|рубль|руб|р|₽|\$|€)"
# Проверяем обозначения валюты или разрядности суммы.
PRICE = re.compile(
    rf"(?P<num>{NUMBER})(?:[ \t\u00a0\u202f]*(?:т\. *р\.?|{MULT}\.? *{CUR}|{MULT}|{CUR})(?![а-яёa-z]))?",
    re.IGNORECASE,
)
# Проверяем служебные подстановки и экранированные символы в тексте.
PLACEHOLDER = re.compile(r"<[^<>]{1,60}>|\\u[0-9a-fA-F]{4}")
# Проверяем признаки бюджета или верхней границы, признаки предложения или согласования цены.
INTENT = re.compile(
    r"\b(?:забер|забра|купл|купить|возьм|отда|отд[аеё]шь|продад|уступ|предло|готов|даю|бюджет|максим|рассмотр|договорим|соглас|предлага)"
)


# Читаем CSV, сохраняя идентификаторы как строки и разбирая сообщения.
def load(name):
    with Path(name).open(encoding="utf-8-sig", newline="") as file:
        return [
            (r["vertical"], r.get("target"), json.loads(r["payload"]), r["chat_id"])
            for r in csv.DictReader(file)
        ]


# Находим числовые фрагменты в сообщениях покупателя.
def candidates(messages):
    for i, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        masked = PLACEHOLDER.sub(lambda m: "_" * len(m[0]), text)
        for match in PRICE.finditer(masked):
            yield i, match.start(), match.end(), match["num"]


# Строим текстовые и структурные признаки кандидатов.
def features(rows, generator=candidates):
    ids, spans, windows, structured, rules = [], [], [], [], []
    for rowid, (vertical, _, messages, _) in enumerate(rows):
        options = list(generator(messages))
        for j, (i, start, end, number) in enumerate(options):
            text = messages[i]["text"]
            span = text[start:end]
            left = text[:start].lower().rstrip()
            right = text[end:].lower().lstrip()
            suffix = span[len(number) :].lower().strip()
            context = left[-45:] + " @ " + right[:45]
            offer = bool(INTENT.search(context))
            # Проверяем предлог «за» непосредственно перед суммой.
            za = bool(re.search(r"\bза$", left))
            # Проверяем признаки бюджета или верхней границы, признаки предложения или согласования цены.
            budget = bool(
                re.search(
                    r"\b(?:до|максимум|бюджет|за|предлагаю|дам|даю|предложить|по)$",
                    left,
                )
            )
            only = not left and not right.strip(" .?!,)")
            # Проверяем обозначения валюты или разрядности суммы.
            currency = bool(re.search(r"[р₽$€]", suffix))
            nd = sum(x.isdigit() for x in number)
            round_number = number.endswith("00")
            windows.append("^" + left[-55:] + " @ " + right[:55] + "$")
            # Проверяем цифры и структуру записи суммы.
            structured.append(
                " ".join(
                    [
                        vertical,
                        "suffix=" + suffix,
                        "len=" + str(min(nd, 9)),
                        "form=" + re.sub(r"\d", "d", number),
                        "n=" + str(min(len(options), 4)),
                        "first" if j == 0 else "later",
                        "last" if j + 1 == len(options) else "more",
                        "only" if only else "phrase",
                        "money" if currency else "nocur",
                        "round" if round_number else "other",
                        "offer" if offer else "neutral",
                        "budget" if budget else "nohint",
                        "short" if len(text) < 30 else "long",
                        "head" if i == 0 else "body",
                        "za" if za else "noza",
                        "big" if nd >= 3 else "small",
                        "unit" if suffix else "bare",
                        "rword"
                        if end < len(text) and text[end].isalpha()
                        else "rspace",
                    ]
                )
            )
            ids.append(rowid)
            spans.append(span)
            rules.append(
                4 * za
                + 3 * offer
                + 2 * budget
                + 2 * only
                + 2 * currency
                + bool(suffix)
                + round_number
                + (nd >= 3)
            )
    return np.array(ids), np.array(spans), windows, structured, np.array(rules)


# Выбираем кандидата с максимальной оценкой для каждого диалога.
def best(rows, features, scores):
    ids, spans = features[:2]
    top = np.full(len(rows), -np.inf)
    pred = np.full(len(rows), "NONE", dtype=object)
    for i, s, p in zip(ids, spans, scores):
        if p >= top[i]:
            pred[i], top[i] = s, p
    return pred, top


# Обучаем TF-IDF и логистическую регрессию и оцениваем кандидатов.
def fit_predict(train, tr, va):
    y = [train[i][1] == s for i, s in zip(*tr[:2])]
    char = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True
    )
    meta = TfidfVectorizer(token_pattern=r"\S+", use_idf=False)
    x_train = hstack([char.fit_transform(tr[2]), meta.fit_transform(tr[3]) * 0.60])
    x_val = hstack([char.transform(va[2]), meta.transform(va[3]) * 0.60])
    model = LogisticRegression(C=8, solver="liblinear", max_iter=300)
    model.fit(x_train, y)
    return model.predict_proba(x_val)[:, 1]


# Подбираем пороги классификации на фолдах обучения.
def cv_thresholds(train, tr):
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    labels = [v + str(t != "NONE") for v, t, _, _ in train]
    groups = [row[3] for row in train]
    scores = np.zeros(len(tr[0]))
    arrays = [np.asarray(col) for col in tr]
    for fold, (a, b) in enumerate(folds.split(train, labels, groups)):
        fit = np.isin(tr[0], a)
        hold = np.isin(tr[0], b)
        scores[hold] = fit_predict(
            train, [x[fit] for x in arrays], [x[hold] for x in arrays]
        )
        print("Completed fold", fold + 1, flush=True)
    pred, top = best(train, tr, scores)
    thresholds = {}
    for v in VERTICALS:
        ix = np.array([a == v for a, *_ in train])
        gold = np.array([t for a, t, *_ in train if a == v])
        correct = (pred[ix] == gold) & (gold != "NONE")
        n = (gold != "NONE").sum()

        # Вычисляем точный F1 для одного набора ответов.
        def f1(th, ix=ix, correct=correct, n=n):
            use = top[ix] >= th
            return 2 * (correct & use).sum() / (n + use.sum())

        thresholds[v] = max([i / 100 for i in range(10, 91, 5)], key=f1)
    return thresholds


OUT = Path("results")
NONE = "NONE"
# Числительные и обозначения разрядов, записанные словами.
WORDS = r"(?:полтора|полторы|полмиллиона|сотку|полтинник|десятку|один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|[а-яё]+надцать|двадцать|тридцать|сорок|[а-яё]+десят|девяносто|сто|двести|триста|четыреста|[а-яё]+сот|миллион(?:а|ов)?|тысяч[аиу]?|лям(?:а|ов)?)"
# Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы, разделители и границы фрагмента.
EXTRA = re.compile(
    rf"(?<!\w){WORDS}(?:\s+{WORDS}){{0,5}}(?:\s+(?:\d+|{CUR}))?(?!\w)|\d+[’']\d+|\d+(?:[.,]\d+)?\s*(?:{MULT}|тыщ|тиш|ть)(?:\s+\d+(?:\s*тыс|\s*т\b)?)?(?!\w)|\d+(?:[.,]\d+)?\s*(?:млн|тыс)\.\s*руб\.?",
    re.IGNORECASE,
)


# Дополняем числовые кандидаты другими вариантами записи цены.
def expanded(messages):
    spans = {(i, a, b): n for i, a, b, n in candidates(messages)}
    for i, m in enumerate(messages):
        if m["side"]:
            continue
        text = PLACEHOLDER.sub(lambda x: "_" * len(x[0]), m["text"])
        for x in EXTRA.finditer(text):
            # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
            if (
                x.start()
                and re.search(r"\d\s*$", text[: x.start()])
                and not x[0][0].isdigit()
            ):
                continue
            # Проверяем числовую часть найденного текстового кандидата.
            spans.setdefault(
                (i, x.start(), x.end()),
                re.split(r"[а-яё]", x[0], flags=re.IGNORECASE)[0].strip(),
            )
    for (i, a, b), n in sorted(spans.items()):
        yield i, a, b, n


# Загружаем обучающую, проверочную и тестовую выборки.
def split_data():
    return tuple(load(f"{s}.csv") for s in ("train", "val", "test"))


# Считаем F1 по категориям и их среднее для готовых ответов.
def evaluate(rows, pred):
    assert len(rows) == len(pred)
    result = {}
    for v in VERTICALS:
        pairs = [(r[1], p) for r, p in zip(rows, pred) if r[0] == v]
        t = sum(int(a != NONE) for a, b in pairs)
        n = sum(int(b != NONE) for a, b in pairs)
        c = sum(int(a == b != NONE) for a, b in pairs)
        result[v] = {"P": n, "T": t, "C": c, "f1": 2 * c / (n + t) if n + t else 0}
    result["macro"] = sum(result[v]["f1"] for v in VERTICALS) / 4
    return result


# Сохраняем метрики и прогнозы val и test в файлы.
def save(name, val, test, pred, extra=None):
    OUT.mkdir(exist_ok=True)
    assert len(pred) == len(val) + len(test)
    stats = evaluate(val, pred[: len(val)])
    print(
        name,
        *(f"{v} {stats[v]['f1']:.4f}" for v in VERTICALS),
        f"macro {stats['macro']:.5f}",
        flush=True,
    )
    stats["details"] = extra or {}
    (OUT / f"{name}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    for split, rows, ps in [
        ("val", val, pred[: len(val)]),
        ("test", test, pred[len(val) :]),
    ]:
        assert len({r[3] for r in rows}) == len(rows)
        with (OUT / f"{name}_{split}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["chat_id", "target_price"])
            for (_, _, ms, key), p in zip(rows, ps):
                assert p and (
                    p == NONE or any(not m["side"] and p in m["text"] for m in ms)
                )
                w.writerow([key, p])


# Выбираем ответы по оценкам и порогу, затем сохраняем их.
def report_scores(name, val, test, feats, scores, threshold):
    pred, top = best(val + test, feats, scores)
    limit = (
        [threshold[r[0]] for r in val + test]
        if isinstance(threshold, dict)
        else threshold
    )
    save(name, val, test, np.where(top >= limit, pred, NONE), {"threshold": threshold})


# Создаём стратифицированные фолды по категориям и наличию цены.
def folds(rows):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    groups = [r[3] for r in rows]
    labels = [r[0] + str(r[1] != NONE) for r in rows]
    return list(splitter.split(rows, labels, groups))


# Общие функции выбора и проверки кандидатов
"""Проверка предложений и точных границ цены для ансамбля."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Mention:
    raw: str
    left: str
    right: str
    previous: str
    turn: int
    score: float


# Приводим текст к нижнему регистру и нормализуем пробелы.
def normalize(s):
    return " ".join(s.casefold().replace("ё", "е").split())


# Извлекаем упоминания цен с контекстом и оценками моделей.
def mentions(messages, scores):
    prev = ""
    indexed = defaultdict(list)
    for i, a, b, _ in expanded(messages):
        indexed[i].append((a, b))
    for i, message in enumerate(messages):
        text = message["text"]
        clean = PLACEHOLDER.sub(lambda m: " " * len(m[0]), text)
        if message["side"]:
            if clean.strip():
                prev = normalize(clean)[-240:]
            continue
        for a, b in indexed[i]:
            raw = text[a:b]
            yield Mention(
                raw,
                normalize(clean[:a])[-150:],
                normalize(clean[b:])[:130],
                prev,
                i,
                scores.get(raw, 0),
            )


# Вычисляем численное значение суммы для сравнения.
def amount(raw):
    """Only for comparisons. Preserve the selected original text for output."""
    s = normalize(raw).replace(" ", "")
    if s in ("лям", "миллион"):
        return 1_000_000
    if s.startswith("миллион") and s[7:].isdigit():
        return 1_000_000 + int(s[7:]) * 1000
    # Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы, разделители и границы фрагмента.
    m = re.fullmatch(
        r"(\d+(?:[.,]\d+)*)(млн|миллион(?:а|ов)?|лям(?:а|ов)?|тыс(?:яч[аиу]?)?|т|к|k)?\.?(?:р(?:уб(?:лей|ля|ль)?)?|₽)?\.?",
        s,
    )
    if not m:
        return None
    num, unit = m.groups()
    # Проверяем разделители и границы фрагмента.
    parts = re.split("[.,]", num)
    if (
        len(parts) == 1
        or all(len(p) == 3 for p in parts[1:])
        and unit not in ("млн", "лям")
    ):
        n = float("".join(parts))
    elif len(parts) == 2:
        n = float(".".join(parts))
    else:
        return None
    if unit:
        n *= 1e6 if unit.startswith(("м", "л")) else 1000
    return n if 0 < n < 1e12 else None


# Сравниваем суммы с учётом возможного пропуска разрядности.
def relative(candidate, current):
    if not candidate or not current:
        return 0
    # In a counteroffer a buyer may drop the unit (e.g. 20 тысяч -> 25).
    ratio = candidate / current
    if ratio < 0.00001:
        ratio *= 1_000_000
    elif ratio > 100_000:
        ratio /= 1_000_000
    elif ratio < 0.01:
        ratio *= 1000
    elif ratio > 100:
        ratio /= 1000
    return ratio


# Определяем, является ли упоминание неподходящей ценой.
def rejected(m, vertical):
    l, r = m.left, m.right
    tail = r.lstrip(" ,.!?()-–—")
    # Проверяем суммы скидки, доплаты, обмена или доставки, признаки бюджета или верхней границы, единицы измерения, количество или другие неценовые значения.
    if re.search(
        r"\b(?:скидк[аиу]|доплат[ауые]?|залог|предоплат[уа]|аванс|сбросить|скинуть|уступите на|скинете на)(?: (?:хотя бы|примерно|будет|можно|в|на|размером|максимум))*[ :–-]*$",
        l,
    ):
        return "fee"
    # Проверяем суммы скидки, доплаты, обмена или доставки, признаки предложения или согласования цены.
    if re.search(
        r"^(?:(?:готов|могу|придется|смогу|хочу) )?доплати(?:ть|те|шь)|^доплат[аыу]\b",
        tail,
    ):
        return "fee"
    # Проверяем суммы скидки, доплаты, обмена или доставки.
    if re.search(r"(?:ценю (?:ее|его|свою) в|плюс|\+)$", l) and re.search(
        r"с меня|доплат|обмен", r
    ):
        return "exchange"
    # Проверяем признаки отказа или неприемлемой цены, признаки предложения или согласования цены.
    if (
        re.search(
            r"^(?:это |для меня |мне |это уже |ну |слишком )*(?:дорог(?:о|овато)|не (?:потяну|готов[аы]? (?:столько |за это )?(?:платить|купить|брать))|не ?интересн[оа]|не тяну|для меня много)\b",
            tail,
        )
        and not re.search(r"\b(?:вам|больше|меньше|дороже|ниже)$", l)
        and "?" not in tail[:25]
    ):
        return "refusal"
    # Проверяем признаки отказа или неприемлемой цены, признаки предложения или согласования цены.
    if re.search(
        r"\b(?:точно не|но не|не готов[аы]? (?:отдать|платить|брать за)|не потяну|не за|не куплю за)$",
        l,
    ):
        return "refusal"
    # Проверяем упоминания прошлых цен, рынка или другого предложения.
    if re.search(
        r"\b(?:уже (?:нашел|нашла|нашли)|наш[е]?л[аи]? за|уже купил[аи]? за|раньше стоил[аи]?|был[ао]? же|продавал[аи]? за|покупал[аи]? (?:его |ее )?за|рынок|на авито стоят .{0,35}до|прайс(?:е)?|платил[аи]? за|брал[аи]? за)$",
        l,
    ):
        return "reference"
    # Проверяем единицы измерения, количество или другие неценовые значения.
    if re.search(
        r"^(?:выставлять буду|(?:уже )?наш(?:ел|ла|ли)\b|за оба или|за (?:штуку|один|оба|комплект) или|это за (?:один|штуку|оба|комплект)\b)",
        tail,
    ):
        return "reference"
    # Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы.
    if (
        re.search(r"^(?:это|то есть|т\.е\.?)$", l)
        and r in ("?", "??", "???")
        and re.search(r"\d", m.previous)
    ):
        return "clarification"
    if vertical == "Services":
        # Проверяем единицы измерения, количество или другие неценовые значения.
        if re.search(r"\bнаш(?:ла|ел|ли) более выгодн", l):
            return "reference"
        # Проверяем упоминания прошлых цен, рынка или другого предложения, признаки предложения или согласования цены.
        if re.search(r"предлагали\b", r[:32]) or re.search(
            r"кто согласится за$|впервые слышу$|в нескольких предложили за$", l
        ):
            return "reference"
        # Проверяем признаки предложения или согласования цены, единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы.
        if (
            re.search(r"^(?:договорились|давайте|тогда|можно)(?: на)?$", l)
            and m.raw.isdigit()
            and int(m.raw) <= 31
            and re.search(r"\b(?:свободн|занят|запис|окошк)|\d:\d", m.previous)
        ):
            return "schedule"
    # Проверяем единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы.
    if (
        vertical == "Goods"
        and re.search(r"стопу|обувь|стельк|сапог|размер", l)
        and re.fullmatch(r"[2345]\d ?р\.?", normalize(m.raw))
    ):
        return "size"
    # Проверяем суммы скидки, доплаты, обмена или доставки, единицы измерения, количество или другие неценовые значения, разделители и границы фрагмента.
    if re.search(
        r"\b(?:пробег|отдам с вашей доплатой|доплатить|разница|скидку в|по цене доставки|доставка обойдется)\s*$",
        l,
    ):
        return "fee"
    return None


# Ищем признаки намерения покупателя предложить или принять цену.
def intent(m):
    """Strong independent signals from the buyer and preceding seller turn."""
    l, r = m.left, m.right
    # Проверяем признаки отказа или неприемлемой цены, признаки предложения или согласования цены.
    if re.search(
        r"\b(?:можно (?:\w+ )?(?:купить|взять)|(?:могу |готов )?добавить|не готов|вы скажете|не поленюсь|максимальный мотор)\b",
        r[:35],
    ):
        return False
    # Проверяем суммы скидки, доплаты, обмена или доставки.
    if re.search(
        r"\b(?:хотят за|если бы|обычно|на авито|скидк\w*|сколько за|уступите|стоил\w*|залог|конкурент\w*|производство|захочет|по типу)\b",
        l[-45:],
    ):
        return False
    # Проверяем единицы измерения, количество или другие неценовые значения.
    if re.search(
        r"размер|сколько штук|количеств|полупояс|рост|какой возраст|какой год|какое время",
        m.previous,
    ) and bare(m):
        return False
    # Проверяем единицы измерения, количество или другие неценовые значения, цифры и структуру записи суммы, разделители и границы фрагмента.
    if re.match(
        r"^(?:лет|год|шт|месяц|мес\b|дн|час|км|квадрат|гб|минут|размер|человек|%|[:–-]\s*\d)",
        r,
    ):
        return False
    # Проверяем признаки бюджета или верхней границы, признаки предложения или согласования цены, обозначения валюты или разрядности суммы.
    if re.search(
        r"(?:\b(?:предлагаю|предложу|могу предложить|готов[аы]? (?:заплатить|платить|дать|купить|забрать)|могу (?:дать|заплатить)|куплю|заберу|возьму|бюджет|мой потолок|опечатка|наскреб|сойдемся|давайте|давай|край|максимум)(?: (?:в|до|за|на|рублей|вот|у меня|примерно|это|всего|по цене))?[ :—-]*)$",
        l,
    ):
        return True
    # Проверяем признаки бюджета или верхней границы, признаки предложения или согласования цены, единицы измерения, количество или другие неценовые значения.
    if re.match(
        r"^[,.!? ]*(?:(?:это|но это|прям|я|сегодня|завтра|сразу|сейчас|готов|готова|готовы|сможем|хотя бы|давайте|давай|меня|может|если) )*(?:максим\w*|потолок|край\b|не больше|куплю|заберу|забрать|возьму|купить|предложить|отдадите|продадите|договоримся|наберу|сделай|устраивает|закажу|могу\b|больше нет|по рукам|устроит|интересно\?|рассмотрите|будет интересн)",
        r,
    ):
        return True
    # Проверяем признаки предложения или согласования цены.
    if re.search(r"\b(?:за|по)$", l) and re.search(
        r"\b(?:возможно|приеду|взять|сниму|арендовать|записаться|хотел бы|купить|забрать|сможете|согласны|договориться)\b",
        l[-48:] + " " + r[:35],
    ):
        return True
    # Проверяем признаки бюджета или верхней границы, упоминания цены или стоимости.
    return bool(
        re.search(
            r"\b(?:бюджет|рассчитываете|какую сумму|сколько предлагаете|ваша цена)",
            m.previous,
        )
        and l in ("", "до", "за")
        and (len(r) < 8 or l == "до")
    )


# Проверяем, состоит ли реплика почти целиком из суммы.
def bare(m):
    # Проверяем, состоит ли контекст только из короткой вводной фразы и суммы.
    return bool(
        re.fullmatch(
            r"(?:(?:ну |а )?(?:за|может|до|по|тогда|давайте|ну|а|у меня|давай)|(?:добрый день|здравствуйте)[,.!]?)?",
            m.left,
        )
        and not m.right.strip(" .?!()")
    )


# Проверяем, поддерживает ли контекст более высокое предложение.
def stronger(m, winner, repeated):
    ratio = relative(amount(m.raw), amount(winner.raw))
    if not 1.001 < ratio <= 1.65 or m.score < 0.21:
        return False
    if m.turn < winner.turn and not repeated:
        return False
    if m.turn == winner.turn and not intent(m):
        return False
    # Проверяем упоминания цены или стоимости.
    if re.search(
        r"\b(?:его|ей|ему|ей реально) цена\b|\b(?:сама?|бы) (?:сказал|сказали)\b",
        m.left,
    ):
        return False
    return (m.score >= 0.35 and bare(m)) or (m.score >= 0.26 and intent(m))


# Переоцениваем выбранную сумму и ищем допустимую замену.
def recheck(vertical, messages, scores, baseline):
    candidates = list(mentions(messages, scores))
    positive = [m for m in candidates if m.raw == baseline]
    reason = None
    if positive and all(rejected(m, vertical) for m in positive):
        reason = rejected(positive[0], vertical)
    allowed = [m for m in candidates if m.score > 0 and not rejected(m, vertical)]
    if reason or baseline == NONE:
        if reason == "refusal":
            for m in allowed:
                # Проверяем цифры и структуру записи суммы, разделители и границы фрагмента.
                if (
                    m.score > 0.15
                    and re.search(r"\d\s*[-–—]$", m.left)
                    and re.match(r"^,? но не", m.right)
                ):
                    return m.raw, "range"
        if reason == "reference":
            for m in allowed:
                # Проверяем признаки предложения или согласования цены, упоминания цены или стоимости.
                if re.search(
                    r"\b(?:вижу цену|готов предложить|моя цена|цена моя|цену вижу)$",
                    m.left,
                ) or re.match(r"^это норм(?:а|ально)\b", m.right):
                    return m.raw, "own_price"
        rescue = [m for m in allowed if amount(m.raw) and m.score >= 0.17 and intent(m)]
        if reason and not rescue:
            return NONE, reason
        if rescue:
            return max(rescue, key=lambda m: m.score).raw, "explicit"
    if positive:
        winner = max(positive, key=lambda m: (intent(m), m.turn))
        counts = Counter(m.raw for m in allowed)
        better = [m for m in allowed if stronger(m, winner, counts[m.raw] > 1)]
        if better:
            best = max(
                better,
                key=lambda m: (relative(amount(m.raw), amount(winner.raw)), m.score),
            )
            return best.raw, "maximum"
    return baseline, "keep"


# Объединяем сохранённые оценки компонентов и выбираем кандидатов.
def ensemble(rows, held, *, cache=OUT):
    from model_ensemble import build, variants

    old, reader = build(rows, held, True, cache=cache)
    spans, confidence = variants(old, reader, len(rows), 0.13, 1)
    pred = np.where(confidence >= 0.4, spans, NONE)
    scores = [
        {
            s: 0.87 * p + 0.13 * reader.get(i, {}).get(s, 0)
            for s, p in old.get(i, {}).items()
        }
        for i in range(len(rows))
    ]
    return pred, scores


# Применяем функцию проверки к диалогам и фиксируем изменения.
def run(rows, baseline, scores, function):
    result = []
    changed = []
    for i, ((v, y, ms, key), p, sc) in enumerate(
        zip(rows, baseline, scores, strict=True)
    ):
        new, why = function(v, ms, sc, p)
        result.append(new)
        if new != p:
            changed.append((i, key, v, p, new, why, y))
    return result, changed
