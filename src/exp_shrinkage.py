"""Shrinkage covariance PATT on a synthetic correlated Gaussian.

This is a self-contained minimal PATT implementation using the official
naive GP-ESS base sampler.  It compares:
  * standard PATT (sample covariance)
  * shrinkage PATT (Ledoit-style fixed shrinkage, lambda = 0.1)

Run:
    python src/exp_shrinkage.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code_official" / "code"))

import mcmc_utils as mu
from elliptical_slice_sampling import naive_gp_ess


class GaussianTarget:
    def __init__(self, d: int, seed: int = 123):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(d, d))
        cov = (a @ a.T) / d + 0.1 * np.eye(d)
        self.cov = cov
        self.inv = np.linalg.inv(cov)
        self.logdet = float(np.linalg.slogdet(cov)[1])
        self.d = d

    def log_density(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return float(-0.5 * (x @ self.inv @ x + self.logdet + self.d * np.log(2 * np.pi)))


def cholesky_with_jitter(sigma: np.ndarray) -> np.ndarray:
    jitter = 0.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(sigma + jitter * np.eye(sigma.shape[0]))
        except np.linalg.LinAlgError:
            jitter = 1e-6 if jitter == 0 else jitter * 10
    raise np.linalg.LinAlgError("Cholesky failed after jitter")


def run_patt(
    target: GaussianTarget,
    *,
    shrink: bool,
    lam: float,
    seed: int,
    n_chains: int = 4,
    n_burn: int = 200,
    n_its: int = 2000,
    update_every: int | None = None,
) -> dict:
    d = target.d
    if update_every is None:
        update_every = max(d, 25) * n_chains

    # chain RNGs
    ss = np.random.SeedSequence(seed).spawn(n_chains)
    gens = [np.random.default_rng(s) for s in ss]

    # initial states
    x = np.random.default_rng(seed + 1).normal(size=(n_chains, d))

    samples = np.zeros((n_its + 1, n_chains, d))
    tde = np.zeros((n_its + 1, n_chains), dtype=int)
    runtimes = np.zeros((n_its + 1, n_chains))
    samples[0] = x

    # initialization burn-in, no affine transform
    for j in range(n_chains):
        out = naive_gp_ess(target.log_density, n_burn, x[j], gens[j], bar=False)
        x[j] = out[0][-1]
        tde[0, j] += out[2][-1]
        runtimes[0, j] += np.sum(out[3])
    samples[0] = x

    # transform: alpha(y) = L @ y + m
    L = np.eye(d)
    m = np.zeros(d)

    collected = []

    for start in range(0, n_its, update_every):
        steps = min(update_every, n_its - start)
        for j in range(n_chains):
            y0 = np.linalg.solve(L, x[j] - m)

            def log_density_y(y, _L=L, _m=m):
                return target.log_density(_L @ y + _m)

            out = naive_gp_ess(log_density_y, steps, y0, gens[j], bar=False)
            ys = out[0][1:]
            xs = ys @ L.T + m
            samples[start + 1 : start + 1 + steps, j] = xs
            tde[start + 1 : start + 1 + steps, j] = out[2][1:]
            runtimes[start + 1 : start + 1 + steps, j] = out[3][1:]
            x[j] = xs[-1]
            collected.append(xs)

        all_x = np.concatenate(collected, axis=0)
        m = all_x.mean(axis=0)
        sigma = np.cov(all_x.T)
        if shrink:
            mu_trace = np.trace(sigma) / d
            sigma = (1.0 - lam) * sigma + lam * mu_trace * np.eye(d)
        L = cholesky_with_jitter(sigma)

    return {
        "samples": samples,
        "tde_cnts": tde,
        "runtimes": runtimes,
        "final_m": m,
        "final_L": L,
    }


def summarize(ret: dict, n_chains: int, method: str) -> dict:
    samples = ret["samples"][1:]
    tde = ret["tde_cnts"][1:]
    runtimes = ret["runtimes"][1:]
    half = samples.shape[0] // 2
    s = samples[half:]
    tde = tde[half:]
    runtimes = runtimes[half:]

    mean_iat = float(mu.mean_iat_multi_chain(s, maxl=1000))
    mss = float(mu.mss(s))
    mean_tde = float(mu.mean_tde_list([tde])[0])
    total_time = float(np.mean(np.sum(runtimes, axis=0)))
    n_late = s.shape[0] * n_chains
    samples_per_s = n_late / total_time
    return {
        "method": method,
        "n_chains": n_chains,
        "TDE/it": mean_tde,
        "Samples/s": samples_per_s,
        "Mean IAT": mean_iat,
        "MSS": mss,
        "TDE/ES": mean_tde * mean_iat,
        "ES/s": samples_per_s / mean_iat,
    }


def main():
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)

    d = 50
    target = GaussianTarget(d, seed=20261223)
    n_chains = 4
    n_burn = 200
    n_its = 2000
    seed = 20261224
    lam = 0.1

    rows = []
    t0 = time.time()
    for method, shrink in [("PATT-ESS (sample cov)", False), ("PATT-ESS (shrinkage)", True)]:
        print(f"[shrinkage] running {method} ...", flush=True)
        ret = run_patt(
            target,
            shrink=shrink,
            lam=lam,
            seed=seed,
            n_chains=n_chains,
            n_burn=n_burn,
            n_its=n_its,
        )
        rows.append(summarize(ret, n_chains, method))
        print(
            f"[shrinkage] {method}: IAT={rows[-1]['Mean IAT']:.2f}, "
            f"ES/s={rows[-1]['ES/s']:.2f}, TDE/ES={rows[-1]['TDE/ES']:.2f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "shrinkage_metrics.csv", index=False)
    meta = {
        "d": d,
        "n_chains": n_chains,
        "n_burn": n_burn,
        "n_its": n_its,
        "seed": seed,
        "lambda": lam,
        "target": "N(0, A A^T / d + 0.1 I)",
        "elapsed_seconds": time.time() - t0,
    }
    with open(out_dir / "shrinkage_args.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(df.to_string(index=False))
    print(f"[shrinkage] done in {meta['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
