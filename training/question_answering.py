import re

from price_core.neural import run


# Создаём токенизированные примеры для поиска границ ответа.
def build_samples(ms, target, idx, prefix, enc, context):
    samples = []
    for i, m in enumerate(ms):
        if m["side"]:
            continue
        text = m["text"]
        # Проверяем обозначения валюты или разрядности суммы, цифры и структуру записи суммы.
        if not re.search(
            r"\d|тыс|сот|лям|мил|руб|сто|два|пять|три|семь|десят|полтор|шесть|четыр|восем|две|один|полтин",
            text,
            re.IGNORECASE,
        ):
            continue
        toktext = enc(text)
        pre = prefix + context(i) + [3]
        for k in range(0, len(toktext.ids), 60):
            offs = toktext.offsets[k : k + 76]
            ids = pre + toktext.ids[k : k + 76] + [3]
            label = [0, 0]
            if target and target != "NONE":
                ends = {b: j for j, (_, b) in enumerate(offs)}
                for j, (a, _) in enumerate(offs):
                    end = a + len(target)
                    if text.startswith(target, a) and end in ends:
                        label = [len(pre) + j, len(pre) + ends[end]]
                        break
            samples.append((ids, label, idx, text, (len(pre), offs)))
            if k + 76 >= len(toktext.ids):
                break
    return samples


if __name__ == "__main__":
    run(True, build_samples)
