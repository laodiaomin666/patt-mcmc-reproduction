"""Generate report figures from the three lightweight experiments."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_toy_contours():
    z = np.load(ROOT / "results" / "toy_samples.npz")
    s = z["patt-ess_samples"][1:]
    s = s[s.shape[0] // 2 :].reshape(-1, 2)
    # ret["covs"] stores the covariance matrix Sig, not its Cholesky factor L.
    cov_hat = z["patt-ess_L"]
    L = np.linalg.cholesky(cov_hat)
    m = z["patt-ess_m"]
    cov = np.array([[1.0, 0.9], [0.9, 1.0]])
    inv = np.linalg.inv(cov)
    logdet = np.linalg.slogdet(cov)[1]

    def log_target(x):
        return -0.5 * (np.einsum("ni,ij,nj->n", x, inv, x) + logdet)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    gx = np.linspace(-3.5, 3.5, 200)
    gy = np.linspace(-3.5, 3.5, 200)
    X, Y = np.meshgrid(gx, gy)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    Z = log_target(pts).reshape(X.shape)
    levels = np.linspace(Z.max() - 8.0, Z.max() - 0.5, 8)
    axes[0].contour(X, Y, Z, levels=levels, colors="0.7", linewidths=1)
    axes[0].scatter(s[:, 0], s[:, 1], s=2, alpha=0.25, color="tab:blue")
    axes[0].set_title("(a) Original target and PATT samples")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].set_xlim(-3.5, 3.5)
    axes[0].set_ylim(-3.5, 3.5)
    axes[0].set_aspect("equal")

    # latent samples and latent target
    y = np.linalg.solve(L, (s - m).T).T
    gx = np.linspace(-4, 4, 200)
    gy = np.linspace(-4, 4, 200)
    X, Y = np.meshgrid(gx, gy)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    pts_x = pts @ L.T + m
    Z = log_target(pts_x).reshape(X.shape)
    levels = np.linspace(Z.max() - 8.0, Z.max() - 0.5, 8)
    axes[1].contour(X, Y, Z, levels=levels, colors="0.7", linewidths=1)
    axes[1].scatter(y[:, 0], y[:, 1], s=2, alpha=0.25, color="tab:orange")
    axes[1].set_title("(b) Transformed target and latent samples")
    axes[1].set_xlabel("y1")
    axes[1].set_ylabel("y2")
    axes[1].set_xlim(-4, 4)
    axes[1].set_ylim(-4, 4)
    axes[1].set_aspect("equal")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_toy_contours.png", dpi=220)
    plt.close(fig)


def bar_two(ax, labels, values, title, ylabel, log=False):
    colors = ["tab:blue", "tab:orange", "tab:green"][: len(labels)]
    bars = ax.bar(labels, values, color=colors)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}", ha="center", va="bottom", fontsize=9)


def make_toy_metrics():
    df = pd.read_csv(ROOT / "results" / "toy_metrics.csv")
    df["method"] = df["method"].map({"no-att-ess": "No PATT", "patt-ess": "PATT-ESS"})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    bar_two(axes[0], df["method"], df["Mean IAT"], "Mean IAT (lower is better)", "IAT")
    bar_two(axes[1], df["method"], df["TDE/ES"], "TDE per effective sample (lower is better)", "TDE/ES")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_toy_metrics.png", dpi=220)
    plt.close(fig)


def make_german_metrics():
    df = pd.read_csv(ROOT / "results" / "german_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    bar_two(axes[0], df["method"], df["Mean IAT"], "German credit: Mean IAT (lower is better)", "IAT", log=True)
    bar_two(axes[1], df["method"], df["TDE/ES"], "German credit: TDE per effective sample", "TDE/ES", log=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_german_metrics.png", dpi=220)
    plt.close(fig)


def make_shrinkage_metrics():
    df = pd.read_csv(ROOT / "results" / "shrinkage_metrics.csv")
    df["method"] = df["method"].map(
        {"PATT-ESS (sample cov)": "Sample cov", "PATT-ESS (shrinkage)": "Shrinkage"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    bar_two(axes[0], df["method"], df["Mean IAT"], "50D Gaussian: Mean IAT", "IAT")
    bar_two(axes[1], df["method"], df["TDE/ES"], "50D Gaussian: TDE per effective sample", "TDE/ES")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_shrinkage_metrics.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    make_toy_contours()
    make_toy_metrics()
    make_german_metrics()
    make_shrinkage_metrics()
    print("figures written to", FIG_DIR)
