"""Target functions for the five PATT paper experiments.

Numpy versions are used by PATT/HRUSS/AdaRWM (which use multiprocessing and
need top-level picklable functions).  The fixed target data are constructed at
import time with deterministic seeds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code_official" / "code"))

from exp_german import _A as _GERMAN_A, _B as _GERMAN_B


def _load_blr(csv_name: str, label_col: str):
    data = pd.read_csv(ROOT / "data" / csv_name)
    raw = data.drop(label_col, axis=1)
    n_data = raw.shape[0]
    d_raw = raw.shape[1]
    medium = ((raw - raw.mean()) / raw.std()).to_numpy(dtype=float)
    d = d_raw + (d_raw * (d_raw + 1) // 2) + 1
    feats = np.zeros((n_data, d))
    feats[:, :d_raw] = medium
    col = d_raw
    for i in range(d_raw):
        for j in range(i + 1):
            feats[:, col] = medium[:, i] * medium[:, j]
            col += 1
    feats[:, col] = 1.0
    if label_col == "Outcome":
        labels = 2 * data["Outcome"].to_numpy() - 1
    else:
        labels = np.array(data["quality"].to_numpy() >= 6, dtype=int) - np.array(
            data["quality"].to_numpy() < 6, dtype=int
        )
    return feats, labels


_PIMA_A, _PIMA_B = _load_blr("pima_diabetes.csv", "Outcome")
_WINE_A, _WINE_B = _load_blr("red_wine_quality.csv", "quality")


def _load_gp():
    data = pd.read_csv(ROOT / "data" / "acs2015_county_data.csv")
    removed = [
        "CensusId", "State", "County", "Income", "IncomeErr",
        "IncomePerCap", "IncomePerCapErr",
    ]
    filtered = data.drop(columns=removed)
    n_data = 100
    d = filtered.shape[1]
    sig_sq = 0.01
    prior_rate = 0.1
    inds = np.array([
        15, 54, 77, 141, 170, 182, 194, 274, 350, 395, 475, 504, 513, 547,
        564, 630, 654, 694, 745, 746, 789, 824, 825, 890, 905, 910, 917, 927,
        945, 957, 961, 984, 985, 1062, 1063, 1088, 1092, 1112, 1124, 1180,
        1201, 1229, 1255, 1277, 1308, 1359, 1544, 1623, 1646, 1660, 1662,
        1669, 1675, 1691, 1787, 1806, 1889, 1894, 1903, 1978, 1986, 2018, 2040,
        2049, 2051, 2168, 2176, 2205, 2305, 2307, 2331, 2453, 2466, 2481, 2597,
        2601, 2626, 2644, 2656, 2658, 2661, 2702, 2761, 2775, 2795, 2804, 2893,
        2913, 2956, 2975, 2982, 2989, 3032, 3057, 3058, 3074, 3125, 3144, 3162,
        3209,
    ])
    feats = filtered.to_numpy()[inds]
    tar = data["Income"].to_numpy()[inds]
    a = (feats - np.mean(feats, axis=0)) / np.std(feats, axis=0)
    b = (tar - np.mean(tar, axis=0)) / np.std(tar)
    a_squares = (a.reshape(n_data, 1, d) - a.reshape(1, n_data, d)) ** 2
    return a_squares, b, n_data, d, sig_sq, prior_rate


_GP_A_SQUARES, _GP_B, _GP_N, _GP_D, _GP_SIG_SQ, _GP_PRIOR_RATE = _load_gp()


def _load_mve():
    d = 50
    rng = np.random.default_rng(20261223)
    x_true = rng.normal(scale=np.sqrt(d), size=d)
    m_max = 100
    sigmas = np.array([
        np.full((d, d), m * (m + 1) / d) + (m + 1) / d * np.identity(d)
        for m in range(1, m_max + 1)
    ])
    sigma_invs = np.array([np.linalg.inv(s) for s in sigmas])
    data = np.array([np.sqrt(d) * rng.multivariate_normal(x_true, s) for s in sigmas])
    return data, sigma_invs, d


_MVE_DATA, _MVE_SIGMA_INVS, _MVE_D = _load_mve()


def log_density_german(x):
    return float(-np.sum(x**2) / 200.0 - np.sum(np.log(1 + np.exp(-_GERMAN_B * np.inner(_GERMAN_A, x)))))


def log_density_pima(x):
    return float(-np.sum(x**2) / 200.0 - np.sum(np.log(1 + np.exp(-_PIMA_B * np.inner(_PIMA_A, x)))))


def log_density_wine(x):
    return float(-np.sum(x**2) / 200.0 - np.sum(np.log(1 + np.exp(-_WINE_B * np.inner(_WINE_A, x)))))


def log_density_gp(x):
    beta = np.asarray(x, dtype=float)
    cov = np.exp(-np.inner(_GP_A_SQUARES, 1 / np.exp(2 * beta)) / 2) + _GP_SIG_SQ * np.eye(_GP_N)
    sign, logdet = np.linalg.slogdet(cov)
    inv = np.linalg.inv(cov)
    return float(np.sum(beta) - _GP_PRIOR_RATE * np.sum(np.exp(beta)) - logdet / 2 - np.inner(_GP_B, inv @ _GP_B) / 2)


def log_density_mve(x):
    x = np.asarray(x, dtype=float)
    diff = x - _MVE_DATA
    q = np.einsum("ij,ijk->ik", diff, _MVE_SIGMA_INVS @ diff[:, :, None]).reshape(-1)
    return float(-np.linalg.norm(x) - np.sum(np.sqrt(q)))


DATASETS = {
    "german": {
        "label": "German credit",
        "d": int(_GERMAN_A.shape[1]),
        "log_density": log_density_german,
        "start": lambda rng, n: rng.normal(size=(n, int(_GERMAN_A.shape[1]))),
        "patt_gpss": (1.0, 1.0),
        "hruss_w": 1.0,
        "has_accuracy": True,
    },
    "pima": {
        "label": "Pima diabetes",
        "d": int(_PIMA_A.shape[1]),
        "log_density": log_density_pima,
        "start": lambda rng, n: rng.normal(size=(n, int(_PIMA_A.shape[1]))),
        "patt_gpss": (1.0, 1.0),
        "hruss_w": 1.0,
        "has_accuracy": True,
    },
    "wine": {
        "label": "Red wine quality",
        "d": int(_WINE_A.shape[1]),
        "log_density": log_density_wine,
        "start": lambda rng, n: rng.normal(size=(n, int(_WINE_A.shape[1]))),
        "patt_gpss": (1.0, np.sqrt(int(_WINE_A.shape[1])) / 2),
        "hruss_w": 1.0,
        "has_accuracy": True,
    },
    "gp": {
        "label": "GP census",
        "d": int(_GP_D),
        "log_density": log_density_gp,
        "start": lambda rng, n: np.log(np.abs(rng.normal(scale=10, size=(n, int(_GP_D))))),
        "patt_gpss": (float(_GP_D), float(np.sqrt(_GP_D))),
        "hruss_w": 5.0,
        "has_accuracy": False,
    },
    "mve": {
        "label": "50D multivariate exponential",
        "d": int(_MVE_D),
        "log_density": log_density_mve,
        "start": lambda rng, n: np.mean(_MVE_DATA, axis=0) + rng.normal(size=(n, int(_MVE_D))),
        "patt_gpss": (float(_MVE_D), float(np.sqrt(_MVE_D))),
        "hruss_w": 1.0,
        "has_accuracy": False,
    },
}


# Data access for NumPyro targets.
GERMAN_A, GERMAN_B = _GERMAN_A, _GERMAN_B
PIMA_A, PIMA_B = _PIMA_A, _PIMA_B
WINE_A, WINE_B = _WINE_A, _WINE_B
GP_A_SQUARES, GP_B, GP_N, GP_D, GP_SIG_SQ, GP_PRIOR_RATE = (
    _GP_A_SQUARES, _GP_B, _GP_N, _GP_D, _GP_SIG_SQ, _GP_PRIOR_RATE
)
MVE_DATA, MVE_SIGMA_INVS = _MVE_DATA, _MVE_SIGMA_INVS
