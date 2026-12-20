"""Обучение недостающих компонентов и сохранение весов для новых диалогов."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from price_core.neural import prepare, train_predict
from price_core.trees import cat_scores, numeric
from shared import expanded, features, fit_predict, folds, load
from training.bert_classifier import dataset, train
from training.cross_encoder import build_samples as cross_samples
from training.dialogue_model import fit as fit_dialogue
from training.dialogue_model import prepare as prepare_dialogue
from training.question_answering import build_samples as qa_samples
from training.span_extraction import fit as fit_spans
from training.span_extraction import prepare as prepare_spans

MODELS = Path("runtime_models")


# Сохраняем обученные классические модели вместе с их словарями признаков.
def train_classic(rows):
    data = features(rows, expanded)
    y = np.asarray([rows[i][1] == s for i, s in zip(*data[:2], strict=True)])
    char = TfidfVectorizer(
        analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True
    )
    meta = TfidfVectorizer(token_pattern=r"\S+", use_idf=False)
    x = hstack([char.fit_transform(data[2]), meta.fit_transform(data[3]) * 0.60])
    lr = LogisticRegression(C=8, solver="liblinear", max_iter=300).fit(x, y)
    joblib.dump(
        {"char": char, "meta": meta, "model": lr},
        MODELS / "logistic.joblib",
        compress=3,
    )
    vec = CountVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        binary=True,
        max_features=600,
        dtype=np.float32,
    )
    tokens = vec.fit_transform(data[2]).toarray()
    x = np.column_stack((numeric(rows), tokens))
    cat = CatBoostClassifier(
        iterations=420,
        depth=6,
        learning_rate=0.09,
        l2_leaf_reg=3,
        random_seed=42,
        thread_count=5,
        allow_writing_files=False,
        verbose=False,
    )
    cat.fit(x, y)
    joblib.dump(
        {"vectorizer": vec, "model": cat}, MODELS / "catboost.joblib", compress=3
    )


# Дообучаем компактную модель и сохраняем её веса после обучения.
def train_reader(rows, qa):
    samples = prepare(rows, qa, qa_samples if qa else cross_samples)
    name = "question_answering.pt" if qa else "cross_encoder.pt"
    train_predict(
        samples, list(range(len(samples))), [], qa, save_checkpoint=MODELS / name
    )


# Повторяем обучение большого классификатора с прежним отбором кандидатов.
def train_bert(rows):
    data = features(rows, expanded)
    x = numeric(rows)
    windows = np.asarray(data[2])
    labels = np.asarray([rows[i][1] == s for i, s in zip(*data[:2], strict=True)])
    scores = np.full((len(labels), 2), np.nan)
    for fit_ids, hold_ids in folds(rows):
        fit_mask, hold_mask = np.isin(data[0], fit_ids), np.isin(data[0], hold_ids)
        fit_data = [np.asarray(col)[fit_mask] for col in data]
        hold_data = [np.asarray(col)[hold_mask] for col in data]
        scores[hold_mask, 0] = fit_predict(rows, fit_data, hold_data)
        scores[hold_mask, 1] = cat_scores(x, windows, labels, fit_mask, hold_mask)
    if not np.isfinite(scores).all():
        raise ValueError("Не удалось вычислить OOF-оценки для всех кандидатов")
    samples = dataset(rows)
    if len(samples) != len(scores):
        raise ValueError("Сохранённые OOF-оценки не соответствуют текущему train.csv")
    selected = np.where(scores.max(1) > 0.035)[0].tolist()
    train(samples, selected, [], save_checkpoint=MODELS / "bert_classifier.pt")


# Сохраняем обученную модель выбора цены в диалоге.
def train_dialogue(rows, tiny):
    data, count = prepare_dialogue(rows, tiny)
    name = "dialogue_tiny_full" if tiny else "dialogue_base_full"
    fit_dialogue(data, range(len(rows)), [], count, tiny, 4 if tiny else 2, name)


# Сохраняем обученную модель границ цены.
def train_span(rows):
    data = prepare_spans(rows, True)
    fit_spans(
        rows, data, range(len(rows)), [], True, 4, checkpoint=MODELS / "span_tiny.pt"
    )


# Запускаем обучение выбранного компонента на обучающей выборке.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "component",
        choices=(
            "classic",
            "cross",
            "qa",
            "bert",
            "dialogue_tiny",
            "dialogue_base",
            "span",
        ),
    )
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    rows = load("train.csv")
    if args.component == "classic":
        train_classic(rows)
    elif args.component in ("cross", "qa"):
        train_reader(rows, args.component == "qa")
    elif args.component == "bert":
        train_bert(rows)
    elif args.component in ("dialogue_tiny", "dialogue_base"):
        train_dialogue(rows, args.component == "dialogue_tiny")
    else:
        train_span(rows)


if __name__ == "__main__":
    main()
