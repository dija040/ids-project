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
  "anything below -0.9", which the clipping turns into that exact minimum.
  Features with few distinct values (e.g. TCP window sizes, which come from the
  attacking tool's TCP stack) are snapped to the nearest real value, and integer
  features (packet counts, header lengths) are rounded.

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
from scipy.stats import wasserstein_distance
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
    def __init__(self, n_features: int, noise_dim: int = 16, hidden=(64, 64)):
        super().__init__()
        self.n_features, self.noise_dim, self.hidden = n_features, noise_dim, tuple(hidden)
        self.net = _mlp([noise_dim, *hidden, n_features], out_act=nn.Tanh())

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, n_features: int, hidden=(64, 32), dropout: float = 0.3):
        super().__init__()
        self.net = _mlp([n_features, *hidden, 1], dropout=dropout)

    def forward(self, x):
        return self.net(x)  # logit; the sigmoid is inside the loss


def mean_wasserstein(A: np.ndarray, B: np.ndarray) -> float:
    """Average over features of the 1-D Wasserstein distance (both in the scaled space)."""
    return float(np.mean([wasserstein_distance(A[:, j], B[:, j]) for j in range(A.shape[1])]))


def train_gan(Z: np.ndarray, epochs: int = 2000, batch_size: int = 64, noise_dim: int = 16,
              g_hidden=(64, 64), d_hidden=(64, 32), d_dropout: float = 0.3,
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
# Quality check
# ---------------------------------------------------------------------------
def exact_copy_share(Z_train: np.ndarray, S: np.ndarray, decimals: int = 6) -> float:
    """Share of synthetic flows identical to a training flow (memorisation check)."""
    seen = {r.tobytes() for r in np.round(Z_train, decimals)}
    return float(np.mean([r.tobytes() in seen for r in np.round(S, decimals)]))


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
