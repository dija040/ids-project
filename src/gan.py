"""
Step 4 - Synthetic Web-attack flows: a Vanilla GAN, and SMOTE as the classical reference.

Everything is fitted on the Web flows of the TRAINING split only.

Representation (shared by the GAN and SMOTE, so the comparison is fair)
  flow features are heavy-tailed (durations from 0 to 1.2e8 us, rates up to 1e6/s),
  so each feature goes through a signed log, sign(x) * log(1 + |x|), then a min-max
  scaling to [-0.9, 0.9], inside the range of the generator's tanh output [-1, 1].
  The inverse transform clips generated values to [-0.9, 0.9] and maps them back to
  real units, so every synthetic value lies in the range seen in the real data. The
  margin matters: 36-51% of Web flows carry no payload, so many features sit exactly
  at their minimum (0). A tanh almost never outputs exactly -1, but it easily outputs
  "anything below -0.9", which the clipping turns into that exact minimum. Features with few distinct values (e.g. TCP window sizes, which
  come from the attacking tool's TCP stack) are snapped to the nearest real value, and
  integer features (packet counts, header lengths) are rounded.

Vanilla GAN (Goodfellow et al., 2014)
  Generator      G: noise z ~ N(0, I) -> fake flow
  Discriminator  D: flow -> logit of "this flow is real"
  Both are small multi-layer perceptrons, trained in turns with the binary
  cross-entropy loss. Only standard, documented stabilisers are used: the
  non-saturating generator loss (from the original paper), one-sided label
  smoothing (real target 0.9, Salimans et al., 2016), dropout in D and Adam with
  beta1 = 0.5 (Radford et al., 2016). There is no conditioning, no Wasserstein loss and
  no gradient penalty: it remains a *vanilla* GAN.
  GAN losses do not tell when samples are good, so every `eval_every` epochs we
  generate flows and measure the mean per-feature Wasserstein distance to the real
  training flows; the generator with the lowest distance is kept.

SMOTE (Chawla et al., 2002)
  new flow = x_i + u * (x_nn - x_i), u ~ U(0, 1), where x_nn is one of the k = 5
  nearest Web neighbours of a random real Web flow x_i. It is computed in the same
  scaled space, which is what imbalanced-learn's SMOTE does for one class.
"""
from __future__ import annotations

import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors
from torch import nn

from . import config

TARGET_FAMILY = "Web"


# ---------------------------------------------------------------------------
# Representation
# ---------------------------------------------------------------------------
class FlowTransformer:
    """Signed log + min-max scaling to [-margin, margin]; inverse transform back to real units."""

    def __init__(self, margin: float = 0.9, max_levels: int = 20):
        self.margin, self.max_levels = margin, max_levels

    @staticmethod
    def _log(a):
        return np.sign(a) * np.log1p(np.abs(a))

    @staticmethod
    def _unlog(a):
        return np.sign(a) * np.expm1(np.abs(a))

    def fit(self, X: pd.DataFrame) -> "FlowTransformer":
        self.columns = list(X.columns)
        A = X.to_numpy(np.float64)
        L = self._log(A)
        self.lo, hi = L.min(axis=0), L.max(axis=0)
        self.span = np.where(hi > self.lo, hi - self.lo, 1.0)
        self.integer = np.all(np.isclose(A, np.round(A)), axis=0)
        self.levels = {j: np.unique(A[:, j]) for j in range(A.shape[1])
                       if len(np.unique(A[:, j])) <= self.max_levels}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        L = self._log(X[self.columns].to_numpy(np.float64))
        return (self.margin * (2 * (L - self.lo) / self.span - 1)).astype(np.float32)

    def inverse_transform(self, Z: np.ndarray) -> pd.DataFrame:
        Z = np.clip(np.asarray(Z, dtype=np.float64) / self.margin, -1, 1)
        X = self._unlog((Z + 1) / 2 * self.span + self.lo)
        X[:, self.integer] = np.round(X[:, self.integer])
        for j, lev in self.levels.items():  # snap few-valued features to real values
            X[:, j] = lev[np.abs(X[:, [j]] - lev[None, :]).argmin(axis=1)]
        return pd.DataFrame(X.astype(np.float32), columns=self.columns)

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> "FlowTransformer":
        return pickle.loads(path.read_bytes())


# ---------------------------------------------------------------------------
# Vanilla GAN
# ---------------------------------------------------------------------------
def _mlp(sizes, out_act=None, dropout=0.0):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.LeakyReLU(0.2)]
        if dropout:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class Generator(nn.Module):
    def __init__(self, n_features: int, noise_dim: int = 32, hidden=(128, 128)):
        super().__init__()
        self.n_features, self.noise_dim, self.hidden = n_features, noise_dim, tuple(hidden)
        self.net = _mlp([noise_dim, *hidden, n_features], out_act=nn.Tanh())

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, n_features: int, hidden=(128, 64), dropout: float = 0.3):
        super().__init__()
        self.net = _mlp([n_features, *hidden, 1], dropout=dropout)

    def forward(self, x):
        return self.net(x)  # logit; the sigmoid is inside the loss


def mean_wasserstein(A: np.ndarray, B: np.ndarray) -> float:
    """Average over features of the 1-D Wasserstein distance (both in the scaled space)."""
    return float(np.mean([wasserstein_distance(A[:, j], B[:, j]) for j in range(A.shape[1])]))


def train_gan(Z: np.ndarray, epochs: int = 2000, batch_size: int = 64, noise_dim: int = 32,
              g_hidden=(128, 128), d_hidden=(128, 64), d_dropout: float = 0.3,
              lr: float = 2e-4, real_label: float = 0.9,
              eval_every: int = 25, n_eval: int = 2000, postprocess=None, seed: int = config.SEED):
    """
    Train a vanilla GAN on scaled flows Z (n x d).
    `postprocess` (optional) is applied to generated flows before they are scored, so that
    checkpoints are compared on the flows that will actually be used (after clipping,
    rounding and snapping).
    Returns (best generator, history DataFrame with one row per epoch).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    n, d = Z.shape
    G, D = Generator(d, noise_dim, g_hidden), Discriminator(d, d_hidden, d_dropout)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    data = torch.tensor(Z, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    z_eval = torch.randn(n_eval, noise_dim, generator=gen)  # fixed noise: comparable checkpoints

    history, best_score, best_state = [], np.inf, None
    for epoch in range(1, epochs + 1):
        G.train(); D.train()
        sums = np.zeros(4)
        perm = torch.randperm(n, generator=gen)
        batches = 0
        for i in range(0, n, batch_size):
            real = data[perm[i:i + batch_size]]
            b = len(real)
            # 1) Discriminator: real flows -> 0.9 (smoothed), generated flows -> 0.
            fake = G(torch.randn(b, noise_dim, generator=gen))
            d_real, d_fake = D(real), D(fake.detach())
            loss_d = bce(d_real, torch.full((b, 1), real_label)) + bce(d_fake, torch.zeros(b, 1))
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()
            # 2) Generator: make D answer "real" (non-saturating loss).
            loss_g = bce(D(fake), torch.ones(b, 1))
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
            sums += [loss_d.item(), loss_g.item(),
                     torch.sigmoid(d_real).mean().item(), torch.sigmoid(d_fake).mean().item()]
            batches += 1
        row = dict(zip(["loss_D", "loss_G", "D(real)", "D(fake)"], sums / batches), epoch=epoch)
        if epoch % eval_every == 0 or epoch == epochs:
            G.eval()
            with torch.no_grad():
                S = G(z_eval).numpy()
            if postprocess is not None:
                S = postprocess(S)
            row["wasserstein"] = mean_wasserstein(Z, S)
            if row["wasserstein"] < best_score:
                best_score, best_state = row["wasserstein"], copy.deepcopy(G.state_dict())
                row["best"] = True
        history.append(row)
    G.load_state_dict(best_state)
    G.eval()
    return G, pd.DataFrame(history).set_index("epoch")


def sample_gan(G: Generator, n: int, seed: int = config.SEED) -> np.ndarray:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        return G(torch.randn(n, G.noise_dim, generator=gen)).numpy()


def save_generator(G: Generator, path: Path) -> None:
    torch.save({"state": G.state_dict(), "n_features": G.n_features,
                "noise_dim": G.noise_dim, "hidden": G.hidden}, path)


def load_generator(path: Path) -> Generator:
    ck = torch.load(path, weights_only=True)
    G = Generator(ck["n_features"], ck["noise_dim"], ck["hidden"])
    G.load_state_dict(ck["state"])
    return G.eval()


# ---------------------------------------------------------------------------
# SMOTE (reference oversampler)
# ---------------------------------------------------------------------------
def sample_smote(Z: np.ndarray, n: int, k: int = 5, seed: int = config.SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nn_idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    base = rng.integers(0, len(Z), n)
    neighbour = nn_idx[base, rng.integers(0, k, n)]
    u = rng.random((n, 1))
    return (Z[base] + u * (Z[neighbour] - Z[base])).astype(np.float32)


# ---------------------------------------------------------------------------
# Quality checks of synthetic flows
# ---------------------------------------------------------------------------
def fidelity_table(Z_real: np.ndarray, synth: dict[str, np.ndarray], columns) -> pd.DataFrame:
    """Per feature: Wasserstein distance and Kolmogorov-Smirnov statistic, real vs each generator."""
    rows = []
    for j, c in enumerate(columns):
        row = {"feature": c}
        for name, S in synth.items():
            row[f"W1 {name}"] = wasserstein_distance(Z_real[:, j], S[:, j])
            row[f"KS {name}"] = ks_2samp(Z_real[:, j], S[:, j]).statistic
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature")


def correlation_gap(Z_real: np.ndarray, S: np.ndarray) -> float:
    """Mean absolute difference between the Spearman correlation matrices (dependencies between features)."""
    a = pd.DataFrame(Z_real).corr("spearman").fillna(0).to_numpy()
    b = pd.DataFrame(S).corr("spearman").fillna(0).to_numpy()
    iu = np.triu_indices_from(a, k=1)
    return float(np.mean(np.abs(a - b)[iu]))


def distance_to_closest_record(Z_train: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """For each query flow, the distance to the nearest training flow (memorisation check)."""
    return NearestNeighbors(n_neighbors=1).fit(Z_train).kneighbors(Q)[0][:, 0]


def detection_auc(Z_real: np.ndarray, S: np.ndarray, seed: int = config.SEED) -> float:
    """
    Classifier two-sample test: 5-fold ROC-AUC of a Random Forest that tries to tell real
    from synthetic flows. 0.5 = indistinguishable, 1.0 = trivially fake.
    """
    S = S[np.random.default_rng(seed).choice(len(S), len(Z_real), replace=len(S) < len(Z_real))]
    X = np.vstack([Z_real, S])
    y = np.r_[np.ones(len(Z_real)), np.zeros(len(S))]
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    return float(cross_val_score(rf, X, y, cv=5, scoring="roc_auc").mean())


def nearest_label_share(Z_real: np.ndarray, labels: pd.Series, S: np.ndarray) -> pd.Series:
    """Fine label of the nearest real flow, for each synthetic flow (mode coverage check)."""
    idx = NearestNeighbors(n_neighbors=1).fit(Z_real).kneighbors(S, return_distance=False)[:, 0]
    return pd.Series(np.asarray(labels)[idx]).value_counts(normalize=True)


# ---------------------------------------------------------------------------
# Synthetic pools and augmented training sets
# ---------------------------------------------------------------------------
def pool_path(method: str) -> Path:
    return config.AUGMENTED_DIR / f"web_{method}.parquet"


def save_pool(X: pd.DataFrame, method: str) -> Path:
    df = X.copy()
    df["Label"] = f"Web-{method.upper()}"
    df["family"] = TARGET_FAMILY
    df["synthetic"] = True
    path = pool_path(method)
    df.to_parquet(path, index=False)
    return path


def augmented_train(method: str | None, n_synthetic: int, features: list[str],
                    seed: int = config.SEED) -> pd.DataFrame:
    """
    The training set used by the IDS models (step 5): the real training split (selected
    features) plus `n_synthetic` flows drawn from the GAN or SMOTE pool.
    method=None or n_synthetic=0 returns the original training set.
    """
    real = pd.read_parquet(config.PROCESSED_DIR / "train.parquet",
                           columns=features + ["Label", "family"])
    real["synthetic"] = False
    if not method or n_synthetic == 0:
        return real
    pool = pd.read_parquet(pool_path(method))
    if n_synthetic > len(pool):
        raise ValueError(f"only {len(pool)} synthetic flows in the {method} pool")
    syn = pool.sample(n_synthetic, random_state=seed)[features + ["Label", "family", "synthetic"]]
    out = pd.concat([real, syn], ignore_index=True)
    out["family"] = pd.Categorical(out["family"].astype(str), categories=config.FAMILIES)
    return out
