"""
Step 5 - IDS models: a baseline and two other model families, each trained on three
training sets (original, + SMOTE flows, + GAN flows).

Models
  LogReg        Logistic Regression (baseline, linear). Needs scaled inputs: signed log, then
                standardisation, both fitted on the training data inside the pipeline.
  RandomForest  bagging ensemble of decision trees.
  LightGBM      gradient-boosted decision trees.

Training sets (the only thing that changes between the three variants is the Web family)
  original  a capped sample of the training split: at most 300,000 Benign flows and 60,000
            flows of each attack family (all 597 Web flows). This keeps training feasible on
            Colab's CPU; Benign stays the majority class, as in real traffic.
  smote     original + N_SYNTHETIC SMOTE Web flows (step 4)
  gan       original + N_SYNTHETIC GAN Web flows (step 4)
  No class weights are used, so that the difference between variants comes from the data only.

Validation uses the full validation split, with its natural class proportions, so precision
and false alarms are measured as they would be in operation.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config, gan

VARIANTS = ("original", "smote", "gan")
CAPS = {"Benign": 300_000}
DEFAULT_CAP = 60_000
N_SYNTHETIC = 10_000

# Small hyperparameter grids, tuned on the validation split (original training set).
GRIDS = {
    "LogReg": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "RandomForest": [{"min_samples_leaf": 1}, {"min_samples_leaf": 5}],
    "LightGBM": [{"num_leaves": 31, "learning_rate": 0.1}, {"num_leaves": 127, "learning_rate": 0.1},
                 {"num_leaves": 31, "learning_rate": 0.05}, {"num_leaves": 127, "learning_rate": 0.05}],
}


def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def make_model(name: str, seed: int = config.SEED, **params):
    if name == "LogReg":
        return make_pipeline(FunctionTransformer(signed_log), StandardScaler(),
                             LogisticRegression(max_iter=300, random_state=seed, **params))
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed, **params)
    if name == "LightGBM":
        # reg_lambda and min_child_weight are XGBoost's defaults. Without them (LightGBM's defaults
        # are 0 and 0.001), a class with a few dozen flows gives leaves with an almost-zero hessian,
        # the boosting steps explode and training fails (macro-F1 0.21 on the training data itself
        # in our local test).
        return LGBMClassifier(n_estimators=300, reg_lambda=1.0, min_child_weight=1.0,
                              n_jobs=-1, random_state=seed, verbose=-1, **params)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def training_set(features: list[str], variant: str = "original", n_synthetic: int = N_SYNTHETIC,
                 seed: int = config.SEED):
    """Capped training sample, plus synthetic Web flows for the 'smote' and 'gan' variants."""
    df = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=features + ["family"])
    df["family"] = df["family"].astype(str)
    parts = [g.sample(min(len(g), CAPS.get(fam, DEFAULT_CAP)), random_state=seed)
             for fam, g in df.groupby("family")]
    if variant != "original":
        pool = pd.read_parquet(gan.pool_path(variant), columns=features + ["family"])
        parts.append(pool.sample(n_synthetic, random_state=seed).astype({"family": str}))
    out = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed)  # shuffle
    return out[features], out["family"]


def split_xy(split: str, features: list[str]):
    df = pd.read_parquet(config.PROCESSED_DIR / f"{split}.parquet", columns=features + ["family"])
    return df[features], df["family"].astype(str)


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def scores(y_true, y_pred) -> dict:
    """Macro-F1 over the 7 families, Web precision/recall/F1, and the two alert-level rates."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=["Web"], zero_division=0)
    benign = y_true == "Benign"
    return {"macro-F1": f1_score(y_true, y_pred, average="macro"),
            "Web precision": p[0], "Web recall": r[0], "Web F1": f[0],
            # attack detection rate: attacks flagged as any attack family
            "detection rate": float(np.mean(y_pred[~benign] != "Benign")),
            # false alarm rate: benign flows flagged as an attack
            "false alarm rate": float(np.mean(y_pred[benign] != "Benign"))}


def model_path(name: str, variant: str):
    return config.MODELS_DIR / f"{name}__{variant}.joblib"


def save_model(model, name: str, variant: str):
    joblib.dump(model, model_path(name, variant))


def load_model(name: str, variant: str):
    return joblib.load(model_path(name, variant))
