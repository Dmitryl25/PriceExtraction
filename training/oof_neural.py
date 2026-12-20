"""Generate held-out scores for the neural components of the ensemble."""

import json

from price_core.neural import prepare, train_predict
from shared import OUT, folds, load
from training.cross_encoder import build_samples as cross_samples
from training.question_answering import build_samples as qa_samples


# Создаём оценки нейросетей на отложенных фолдах.
def run_oof():
    rows = load("train.csv")
    for qa, name in [(False, "cross_encoder"), (True, "question_answering")]:
        samples = prepare(rows, qa, qa_samples if qa else cross_samples)
        preds = []
        for k, (fit, hold) in enumerate(folds(rows)):
            print(name, k, flush=True)
            selected = set(hold)
            a, b = [], []
            for j, s in enumerate(samples):
                (b if s[2] in selected else a).append(j)
            scores = train_predict(samples, a, b, qa, seed=42 + k)
            preds.extend([[i, s, p] for (i, s), p in scores.items()])
        (OUT / f"{name}_oof.json").write_text(json.dumps(preds, ensure_ascii=False))


if __name__ == "__main__":
    run_oof()
