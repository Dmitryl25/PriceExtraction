from price_core.neural import run
from shared import expanded


# Создаём примеры кандидатов с соседним контекстом для классификатора.
def build_samples(ms, target, idx, prefix, enc, context):
    samples = []
    for i, a, b, _ in expanded(ms):
        text = ms[i]["text"]
        raw = text[a:b]
        after = enc(ms[i + 1]["text"][:80]).ids[:10] if i + 1 < len(ms) else []
        lhs = enc(text[:a][-130:]).ids[-22:]
        rhs = enc(text[b : b + 130]).ids[:22]
        ids = (
            prefix
            + context(i)
            + [3]
            + lhs
            + [4]
            + enc(raw).ids[:12]
            + [4]
            + rhs
            + [3]
            + after
            + [3]
        )
        samples.append((ids, [int(raw == target)], idx, raw, None))
    return samples


if __name__ == "__main__":
    run(False, build_samples)
