"""Features calculated without labels. Fit vocabulary separately for each fold."""

import re

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import CountVectorizer

from shared import VERTICALS, expanded

CUES = [
    # Предлог «за» непосредственно перед суммой.
    r"\bза$",
    # Слова предложения или ограничения рядом с суммой.
    r"\b(до|по|дам|даю|могу|предложить|предлагаю|есть|возьму|бюджет|максимум)$",
    # Упоминание бюджета или предела покупателя.
    r"бюджет|рассчитыв|расчет|предел|максим|потолок|располага|улож|выдел|не более|не больше",
    # Намерение купить, предложить цену или договориться.
    r"заб[еи]р|купл|покуп|купить|возьм|взял|готов|даю|предлаг|предлож|отда|отд[аеё]шь|продад|соглас|уступ|договор|рассмотр",
    # Слова о цене, торге и оплате.
    r"торг|цен[ауые]|стоит|стоим|дорог|дешев|сумм|денег|оплат",
    # Скидка, доплата или обмен.
    r"скид|скин|сброс|уступ|минус|сниж|доплат|обмен|бартер",
    # Вопрос о цене или уточнение.
    r"сколько|поч[её]м|какая|какой|подскаж|интересу|уточн",
    # Прошлые покупки и предложения других продавцов.
    r"наш[её]л|брал|покупал|предлагают|продавал|видел|магазин|новый",
    # Доставка и пересылка.
    r"доставк|пересыл|отправк|курьер|авито",
    # Отказ, уступка или согласие.
    r"\b(нет|не могу|мало|отдам|край|последн|миним|устроит|забирай|соглас|дешевле|уступ|дорого)",
    # Разрядность или валюта.
    r"\b(тыс|миллион|руб|тр\b)|₽",
]


# Переводим запись с разрядностью в число для признаков.
def amount(num, suffix):
    # Проверяем цифры и структуру записи суммы.
    parts = re.findall(r"\d+", num)
    if not parts:
        return 0.0
    x = float(parts[0][:12])
    for part in parts[1:4]:
        x = x * 1000 + int(part) if len(part) == 3 else x + float("0." + part[:8])
    # Проверяем обозначение миллионов в суффиксе.
    if re.match("мл|мил|лям", suffix):
        x *= 1e6
    # Проверяем обозначение тысяч в суффиксе.
    elif re.match("ты|т|к|k", suffix):
        x *= 1000
    return x


# Создаём числовые и контекстные признаки кандидатов.
def numeric(rows):
    X = []
    for v, _, ms, _ in rows:
        opts = list(expanded(ms))
        values = [
            amount(n, ms[i]["text"][a + len(n) : b].strip().lower())
            for i, a, b, n in opts
        ]
        for j, (i, a, b, num) in enumerate(opts):
            text = ms[i]["text"]
            l, r = text[:a].lower().rstrip(), text[b:].lower().lstrip()
            raw = text[a:b]
            suf = raw[len(num) :].strip().lower()
            prev = ms[i - 1]["text"].lower() if i else ""
            nxt = ms[i + 1]["text"].lower() if i + 1 < len(ms) else ""
            val = values[j]
            # Проверяем цифры и структуру записи суммы.
            digits = re.sub(r"\D", "", num)
            # Сопоставляем контекст суммы с шаблонами цены и сопутствующих условий.
            x = [v == cat for cat in VERTICALS] + [
                len(ms),
                i,
                len(ms) - i,
                len(opts),
                j,
                len(opts) - j,
                len(text),
                len(l),
                len(r),
                len(raw),
                len(digits),
                len(digits) - len(digits.rstrip("0")),
                np.log1p(val),
                val == max(values),
                sum(o < val for o in values),
                sum(o > val for o in values),
                int(digits[:6] or 0),
                len(suf),
                bool(re.search("[р₽$€]", suf)),
                bool(re.match("ты|т|к|k", suf)),
                "." in num,
                "," in num,
                " " in num,
                raw in prev,
                raw in nxt,
                bool(i and ms[i - 1]["side"]),
                bool(i + 1 < len(ms) and ms[i + 1]["side"]),
                bool(a and text[a - 1].isalpha()),
                bool(b < len(text) and text[b].isalpha()),
                not l and not r.strip(" .?!,)"),
                r.startswith("?"),
                "?" in text,
                bool(
                    re.match(
                        r"^(шт|м2|кв|см|мм|кг|км|час|дн|лет|год|метр|чел|мин|дек|янв|ноя|фев|мар|апр|мая|ию|авг|сен|окт|раз|гб|тон|мес|руб/|%|:)",
                        r,
                    )
                ),
                bool(re.search(r"\d\s*[-–—]\s*$", l)),
                bool(re.match(r"^[-–—]\s*\d", r)),
            ]
            for context in [l[-36:], r[:36], prev[-90:], nxt[:90]]:
                # Проверяем каждый контекст по списку признаков CUES.
                x.extend(bool(re.search(pat, context)) for pat in CUES)
            X.append(x)
    return np.asarray(X, dtype=np.float32)


# Обучаем CatBoost и получаем оценки для отложенных кандидатов.
def cat_scores(x, windows, y, fit, hold):
    vec = CountVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        binary=True,
        max_features=600,
        dtype=np.float32,
    )

    # Создаём признаки выбранной части и обучаем или применяем векторизатор.
    def data(ix, train):
        docs = windows[ix]
        tokens = (vec.fit_transform(docs) if train else vec.transform(docs)).toarray()
        return np.column_stack((x[ix], tokens))

    model = CatBoostClassifier(
        iterations=420,
        depth=6,
        learning_rate=0.09,
        l2_leaf_reg=3,
        random_seed=42,
        thread_count=5,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(data(fit, True), y[fit])
    return model.predict_proba(data(hold, False))[:, 1]
