"""Предсказание цены для новых диалогов с помощью обученных компонентов."""

from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit

from dialogue_context import verify
from model_ensemble import dialogue_probs, modify, variants
from price_core.neural import prepare as prepare_reader
from price_core.neural import train_predict
from price_core.trees import numeric
from price_span_verification import resolve
from repeated_price import prefer_unit
from shared import NONE, VERTICALS, expanded, features, run
from training.bert_classifier import dataset as bert_dataset
from training.bert_classifier import train as bert_predict
from training.cross_encoder import build_samples as cross_samples
from training.dialogue_model import fit as dialogue_fit
from training.dialogue_model import prepare as prepare_dialogue
from training.question_answering import build_samples as qa_samples
from training.span_extraction import fit as span_fit
from training.span_extraction import prepare as prepare_spans

MODELS = Path("runtime_models")


# Проверяем входные данные и приводим сообщения к формату модели.
def validate_dialogue(vertical, messages):
    if vertical not in VERTICALS:
        raise ValueError(f"vertical должен быть одним из {VERTICALS}")
    if not isinstance(messages, list):
        raise TypeError("messages должен быть списком сообщений")
    for item in messages:
        if (
            not isinstance(item, dict)
            or type(item.get("side")) is not bool
            or not isinstance(item.get("text"), str)
        ):
            raise ValueError(
                "Каждое сообщение должно содержать bool side и строку text"
            )
    return vertical, None, messages, ""


# Загружаем все компоненты, необходимые для нового предсказания.
def check_models():
    files = [
        MODELS / "logistic.joblib",
        MODELS / "catboost.joblib",
        MODELS / "cross_encoder.pt",
        MODELS / "question_answering.pt",
        MODELS / "bert_classifier.pt",
        MODELS / "dialogue_tiny_full.pt",
        MODELS / "dialogue_base_full.pt",
        MODELS / "span_tiny.pt",
    ]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Не найдены обученные компоненты: " + ", ".join(missing)
        )


# Вычисляем оценки для набора новых диалогов без чтения сохранённых оценок val и test.
def predict_rows(rows, *, stage="final"):
    if stage not in ("ensemble", "price", "context", "final"):
        raise ValueError("Неизвестный этап предсказания")
    check_models()
    clean = [validate_dialogue(v, messages) for v, _, messages, _ in rows]
    data = features(clean, expanded)
    ids, spans, windows, structured, _ = data
    if not len(ids):
        return [NONE] * len(clean)
    lr = joblib.load(MODELS / "logistic.joblib")
    cat = joblib.load(MODELS / "catboost.joblib")
    x = hstack([lr["char"].transform(windows), lr["meta"].transform(structured) * 0.60])
    lr_scores = lr["model"].predict_proba(x)[:, 1]
    x = np.column_stack(
        (numeric(clean), cat["vectorizer"].transform(windows).toarray())
    )
    cat_scores = cat["model"].predict_proba(x)[:, 1]

    cross_data = prepare_reader(clean, False, cross_samples)
    cross = train_predict(
        cross_data,
        [],
        list(range(len(cross_data))),
        False,
        checkpoint=MODELS / "cross_encoder.pt",
    )
    qa_data = prepare_reader(clean, True, qa_samples)
    qa = train_predict(
        qa_data,
        [],
        list(range(len(qa_data))),
        True,
        checkpoint=MODELS / "question_answering.pt",
    )

    bert_data = bert_dataset(clean)
    selected = np.flatnonzero(np.maximum(lr_scores, cat_scores) > 0.035).tolist()
    bert = bert_predict(
        bert_data, [], selected, checkpoint=MODELS / "bert_classifier.pt"
    )

    # Индексы и порядок кандидатов совпадают у всех компонентов.
    originals, modified, raw_scores, adjusted_scores = [], [], [], []
    for row_index, (vertical, _, messages, _) in enumerate(clean):
        for turn, a, b, _ in expanded(messages):
            j = len(originals)
            text = messages[turn]["text"][a:b]
            cross_score = expit(cross[(row_index, text)])
            qa_score = (
                expit(qa[(row_index, text)] / 2) if (row_index, text) in qa else 0
            )
            p = (
                0.56
                * (
                    0.45 * cat_scores[j]
                    + 0.2 * lr_scores[j]
                    + 0.23 * cross_score
                    + 0.12 * qa_score
                )
                + 0.44 * bert[j]
            )
            if vertical in ("Goods", "Transport"):
                p = 0.5 * bert[j] + 0.35 * cat_scores[j] + 0.15 * lr_scores[j]
            raw, q = (
                modify(vertical, messages, turn, a, b, p)
                if vertical in ("Realty", "Services")
                else (text, p)
            )
            originals.append(text)
            modified.append(raw)
            raw_scores.append(p)
            adjusted_scores.append(q)
    originals = np.asarray(originals)
    raw_scores = np.asarray(raw_scores)
    adjusted_scores = np.asarray(adjusted_scores)

    dialogue_scores = []
    for tiny, checkpoint in (
        (True, "dialogue_tiny_full.pt"),
        (False, "dialogue_base_full.pt"),
    ):
        prepared, n = prepare_dialogue(clean, tiny)
        if n != len(ids):
            raise ValueError("Несовпадение кандидатов модели диалога")
        _, output = dialogue_fit(
            prepared,
            [],
            range(len(clean)),
            n,
            tiny,
            0,
            "inference",
            checkpoint=MODELS / checkpoint,
        )
        dialogue_scores.append(dialogue_probs(ids, originals, output))
    tiny, base = dialogue_scores
    adjusted = np.where(
        raw_scores < 0.05, np.minimum(raw_scores, adjusted_scores), adjusted_scores
    )
    combined = 0.55 * adjusted + 0.45 * (0.7 * base + 0.3 * tiny)
    old = defaultdict(dict)
    for i, text, score in zip(ids, modified, combined, strict=True):
        old[i][text] = max(score, old[i].get(text, 0))

    spans = prepare_spans(clean, True)
    qa_spans = span_fit(
        clean,
        spans,
        [],
        range(len(clean)),
        True,
        0,
        load_checkpoint=MODELS / "span_tiny.pt",
    )
    prediction, confidence = variants(old, qa_spans, len(clean), 0.13, 1)
    prediction = np.where(confidence >= 0.4, prediction, NONE)
    scores = [
        {
            text: 0.87 * p + 0.13 * qa_spans.get(i, {}).get(text, 0)
            for text, p in old.get(i, {}).items()
        }
        for i in range(len(clean))
    ]
    checks = {
        "ensemble": (),
        "price": (resolve,),
        "context": (resolve, verify),
        "final": (resolve, verify, prefer_unit),
    }
    for check in checks[stage]:
        prediction, _ = run(clean, prediction, scores, check)
    return [str(price) for price in prediction]


# Возвращаем исходный фрагмент цены или NONE для одного нового диалога.
def predict_dialogue(vertical, messages):
    return predict_rows([(vertical, None, messages, "")])[0]
