import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import make_scorer
from sklearn.model_selection import GroupKFold

REGULARIZE_TO_BASELINE_LAMBDA = 0.2
"""`length_controlled_v1`'s weight of the gamed-baseline rows, split over the
two gamed baselines (each row gets 0.2 / 2)."""

N_SPLITS = 5
"""Folds of `length_controlled_v1`'s cross-validation (GroupKFold)."""


@dataclass(frozen=True)
class GamedRows:
    """AlpacaEval's `df_gamed.csv`: GPT-4 Turbo told to be verbose or concise, judged by GPT-4 Turbo.

    One row per (gamed baseline, instruction), in file order. The official
    length-controlled fit adds them to every model's rows, with a small weight,
    to regularize the length and difficulty coefficients towards the
    baseline's.

    Attributes:
        preference: P(gamed output preferred over the baseline's), in [0, 1].
        index: The instruction's position in the AlpacaEval set.
        std_delta_len: The row's standardized length difference.
        instruction_difficulty: The instruction's difficulty.
        not_gamed_baseline: Whether the row is a model's own (False for every
            row of the file).
    """

    preference: list[float]
    index: list[int]
    std_delta_len: list[float]
    instruction_difficulty: list[float]
    not_gamed_baseline: list[bool]


def parse_gamed_rows(rows: list[dict[str, Any]]) -> GamedRows:
    """Parse `df_gamed.csv` rows (values as read by `csv.DictReader`).

    Args:
        rows: The file's rows, in file order.

    Returns:
        The parsed rows.

    Raises:
        ValueError: If a `not_gamed_baseline` value is neither `True` nor
            `False`.
    """
    flags = {"True": True, "False": False}
    for row in rows:
        if row["not_gamed_baseline"] not in flags:
            raise ValueError(
                f"df_gamed.csv: not_gamed_baseline must be True or False, got "
                f"{row['not_gamed_baseline']!r}"
            )
    return GamedRows(
        preference=[float(row["preference"]) for row in rows],
        index=[int(row["index"]) for row in rows],
        std_delta_len=[float(row["std_delta_len"]) for row in rows],
        instruction_difficulty=[float(row["instruction_difficulty"]) for row in rows],
        not_gamed_baseline=[flags[row["not_gamed_baseline"]] for row in rows],
    )


def instruction_difficulty(gamed: GamedRows, n_instructions: int) -> list[float]:
    """Each instruction's difficulty, as the official code reads it from `df_gamed.csv`.

    The official code keeps each instruction index's first row and looks the
    difficulty up by row position, which is that instruction's row because the
    file's first rows hold indices 0, 1, 2, ... in order. That layout is
    checked, so the lookup can never silently differ from the official one.

    Args:
        gamed: The parsed `df_gamed.csv`.
        n_instructions: Instructions in the AlpacaEval set (805).

    Returns:
        The difficulty of instruction 0, 1, ..., n_instructions - 1.

    Raises:
        ValueError: If the file's first rows are not indices 0, 1, 2, ... in
            order.
    """
    if gamed.index[:n_instructions] != list(range(n_instructions)):
        raise ValueError(
            "df_gamed.csv: its first rows must hold instruction indices 0, 1, 2, ... "
            "in order (the official difficulty lookup relies on it)"
        )
    return gamed.instruction_difficulty[:n_instructions]


def _logloss(
    y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None
) -> float:
    # alpaca_eval's glm_winrate.logloss
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    all_logloss = y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
    if sample_weight is not None:
        all_logloss = all_logloss * sample_weight
    return float(-np.mean(all_logloss))


def _logloss_continuous(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    true_prob: np.ndarray,
    true_sample_weight: np.ndarray | None = None,
) -> float:
    # alpaca_eval's glm_winrate.logloss_continuous: the targets are
    # probabilities, carried as (label, weight) pairs for sklearn
    y_true = np.where(y_true == 1, true_prob, 1 - true_prob)
    return _logloss(y_true, y_pred, sample_weight=true_sample_weight)


def fit_soft_label_logistic_cv(
    features: np.ndarray, target: np.ndarray, sample_weight: np.ndarray
) -> LogisticRegressionCV:
    """Port of alpaca_eval's `fit_LogisticRegressionCV(is_ytrue_proba=True, n_splits=5)`.

    Every row is duplicated, once with label 1 weighted by its probability and
    once with label 0 weighted by one minus it. An L1 logistic regression
    without intercept (liblinear) picks its regularization strength by grouped
    5-fold cross-validation on the continuous log loss, then is refit on all
    rows.

    Args:
        features: Design matrix, one row per training row.
        target: P(label 1) per row, in [0, 1].
        sample_weight: Weight per row.

    Returns:
        The fitted model.
    """
    n = len(target)
    groups = np.concatenate([np.arange(n), np.arange(n)])
    true_prob = np.concatenate([target, 1 - target])
    true_sample_weight = np.concatenate([sample_weight, sample_weight])
    labels = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
    with sklearn.config_context(enable_metadata_routing=True):
        scorer = make_scorer(
            _logloss_continuous,
            response_method="predict_proba",
            greater_is_better=False,
        ).set_score_request(true_sample_weight=True, true_prob=True)
        model = LogisticRegressionCV(
            cv=GroupKFold(n_splits=N_SPLITS),
            scoring=scorer,
            random_state=123,
            dual=False,
            penalty="l1",
            solver="liblinear",
            n_jobs=None,
            fit_intercept=False,
        )
        model.set_fit_request(sample_weight=True)
        model.fit(
            X=np.vstack([features, features]),
            y=labels,
            sample_weight=true_prob * true_sample_weight,
            groups=groups,
            true_sample_weight=true_sample_weight,
            true_prob=true_prob,
        )
    return model


def length_controlled_preferences(
    preference: list[float | None],
    len_reference: list[int],
    len_model: list[int],
    difficulty: list[float],
    gamed: GamedRows,
) -> list[float]:
    """AlpacaEval 2's length-controlled preferences (`glm_winrate.py`, `length_controlled_v1`).

    A port of `get_length_controlled_winrate` for one model against the
    reference, without pandas or patsy. The design matrix is
    `np.tanh(std_delta_len) + instruction_difficulty +
    not_gamed_baseline.astype(float) - 1`:
    - `std_delta_len` is (reference length - model length) in characters,
      divided by its sample standard deviation over every instruction
      (instructions without a verdict included);
    - the model's rows have `not_gamed_baseline` 1 and weight 1, the gamed rows
      0 and weight 0.2 / 2;
    - training rows are the gamed rows, then the model's rows in dataset order,
      then rows without a verdict are dropped. The order matters to the grouped
      folds.

    The prediction sets `std_delta_len` to 0 for every instruction.

    Args:
        preference: Per instruction, P(model's output preferred) in [0, 1], or
            None without a verdict.
        len_reference: Per instruction, the reference output's length in
            characters.
        len_model: Per instruction, the model output's length in characters.
        difficulty: Per instruction, its difficulty (`instruction_difficulty`).
        gamed: The parsed `df_gamed.csv`.

    Returns:
        Per instruction, the predicted P(model's output preferred) at zero
        length difference. Their mean is the length-controlled win rate.
    """
    delta = np.array(len_reference, dtype=float) - np.array(len_model, dtype=float)
    std_delta_len = delta / np.std(delta, ddof=1)
    own = np.column_stack(
        [np.tanh(std_delta_len), np.array(difficulty), np.ones(len(delta))]
    )
    gamed_features = np.column_stack(
        [
            np.tanh(np.array(gamed.std_delta_len)),
            np.array(gamed.instruction_difficulty),
            np.array(gamed.not_gamed_baseline, dtype=float),
        ]
    )
    gamed_flags = np.array(gamed.not_gamed_baseline, dtype=bool)
    gamed_weight = (
        gamed_flags.astype(float)
        + (REGULARIZE_TO_BASELINE_LAMBDA * (~gamed_flags)).astype(float) / 2
    )
    target = np.array([math.nan if p is None else p for p in preference], dtype=float)
    features = np.vstack([gamed_features, own])
    targets = np.concatenate([np.array(gamed.preference), target])
    weights = np.concatenate([gamed_weight, np.ones(len(delta))])
    keep = ~np.isnan(targets)
    model = fit_soft_label_logistic_cv(features[keep], targets[keep], weights[keep])
    test = np.column_stack(
        [np.zeros(len(delta)), np.array(difficulty), np.ones(len(delta))]
    )
    return [float(p) for p in model.predict_proba(test)[:, 1]]
