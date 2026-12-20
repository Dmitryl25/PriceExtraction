"""Бейзлайн на правилах и регулярных выражениях."""

import numpy as np

from experiment_runner import write_experiment
from shared import NONE, best, features, split_data


# Выбираем последнего кандидата с достаточной оценкой правил.
def main():
    _, val, test = split_data()
    data = features(val + test)
    prices, confidence = best(val + test, data, data[4])
    write_experiment(
        val, test, np.where(confidence >= 4, prices, NONE), "answer_rules.csv"
    )


if __name__ == "__main__":
    main()
