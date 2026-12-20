"""Бейзлайн TF-IDF и логистическая регрессия."""

import numpy as np

from experiment_runner import write_experiment
from shared import NONE, best, features, fit_predict, split_data


# Обучаем TF-IDF и записываем ответы с выбранным порогом.
def tfidf():
    train, val, test = split_data()
    training_data, prediction_data = features(train), features(val + test)
    scores = fit_predict(train, training_data, prediction_data)
    prices, confidence = best(val + test, prediction_data, scores)
    write_experiment(
        val, test, np.where(confidence >= 0.4, prices, NONE), "answer_tfidf.csv"
    )


if __name__ == "__main__":
    tfidf()
