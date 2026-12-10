"""
Step 6 - Final evaluation on the TEST split (opened once), security analyses, explainability
and latency. Every threshold is chosen on the validation split, never on test.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from . import config, models as M


def test_frame(features: list[str]) -> pd.DataFrame:
    cols = list(dict.fromkeys(features + ["Dst Port", "Label", "family", "day"]))
    df = pd.read_parquet(config.PROCESSED_DIR / "test.parquet", columns=cols)
    df["family"], df["Label"] = df["family"].astype(str), df["Label"].astype(str)
    return df


def full_scores(model, X, y) -> dict:
    """Multi-class scores plus threshold-free scores of the binary alert (attack vs Benign)."""
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    y = np.asarray(y)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    attack_score = 1 - proba[:, classes.index("Benign")]
    is_attack = y != "Benign"
    return {**{"macro precision": p, "macro recall": r, "macro-F1": f},
            **{k: v for k, v in M.scores(y, pred).items() if k != "macro-F1"},
            "alert ROC-AUC": roc_auc_score(is_attack, attack_score),
            "alert PR-AUC": average_precision_score(is_attack, attack_score)}, pred, attack_score


def attack_score(model, X) -> np.ndarray:
    return 1 - model.predict_proba(X)[:, list(model.classes_).index("Benign")]


def threshold_at_far(score_benign_val: np.ndarray, far: float) -> float:
    """Alert threshold such that a share `far` of validation Benign flows raise an alert."""
    return float(np.quantile(score_benign_val, 1 - far))


def per_label_recall(y_label, y_family, pred) -> pd.Series:
    """For each fine attack label, the share of flows predicted as their own family."""
    df = pd.DataFrame({"label": y_label, "ok": np.asarray(pred) == np.asarray(y_family)})
    return df.groupby("label")["ok"].mean()


def latency(model, X: pd.DataFrame, n_batch: int = 100_000, n_single: int = 200) -> dict:
    """Throughput on a batch, and the time for one flow at a time (as a live sensor would)."""
    Xb = X.iloc[:n_batch]
    t0 = time.perf_counter(); model.predict(Xb); batch = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(n_single):
        model.predict(X.iloc[i:i + 1])
    single = (time.perf_counter() - t0) / n_single
    return {"flows per second (batch)": len(Xb) / batch, "ms per single flow": 1000 * single}
