"""Fit detectors on an earlier prefix and score later account-days once."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .feature_engineering import FEATURES, display_value

MIN_TRAIN, MIN_TEST = 24, 8
TRAIN_PERCENT = 70
CONTAMINATION = 0.05
Z_THRESHOLD = 3.0


@dataclass
class Detection:
    train: pd.DataFrame
    scored: pd.DataFrame
    reason: str = ""


def detect(days):
    matrix = days[list(FEATURES)].dropna()
    cut = len(matrix) * TRAIN_PERCENT // 100
    train, test = matrix.iloc[:cut], matrix.iloc[cut:]
    if len(train) < MIN_TRAIN or len(test) < MIN_TEST:
        return Detection(train, pd.DataFrame(),
                         "Need at least 45 active close dates for warm-up, training and assessment.")
    forest = IsolationForest(n_estimators=160, contamination=CONTAMINATION, random_state=42, n_jobs=1)
    forest.fit(train)
    scored = pd.DataFrame(index=test.index)
    scored["anomaly_score"] = -forest.decision_function(test)
    scored["forest_flag"] = scored.anomaly_score.gt(0)

    # Constant training features: unchanged = 0, a new value = infinite standard deviations.
    mean, std = train.mean(), train.std(ddof=0)
    diff = test.subtract(mean).abs()
    z = diff.divide(std.replace(0, np.nan))
    for col in std.index[std == 0]:
        z[col] = np.where(np.isclose(diff[col], 0, atol=1e-12, rtol=0), 0, np.inf)
    scored["z_flag"] = z.max(axis=1).gt(Z_THRESHOLD)
    scored["z_max"] = z.max(axis=1)
    scored["context"] = [
        " · ".join(f"{FEATURES[c][0]} {display_value(c, test.at[day, c])} "
                   f"(training mean {display_value(c, mean[c])})"
                   for c in z.loc[day].nlargest(2).index)
        for day in test.index
    ]
    return Detection(train, scored)


def evaluate(scored, labels):
    """Both inputs are indexed by the account's date. All scored dates require labels."""
    if scored.empty or labels is None:
        return pd.DataFrame()
    truth = labels.reindex(scored.index)
    if truth.isna().any() or not truth.isin([0, 1]).all():
        raise ValueError("Every assessment date needs a binary simulation label.")
    rows = []
    for name, col in [("Isolation Forest", "forest_flag"), ("Z-score", "z_flag")]:
        pred = scored[col].astype(int)
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        p, r, f, _ = precision_recall_fscore_support(truth, pred, average="binary", zero_division=0)
        rows.append(dict(detector=name, precision=p, recall=r, f1=f, TN=tn, FP=fp, FN=fn, TP=tp))
    return pd.DataFrame(rows).set_index("detector")
