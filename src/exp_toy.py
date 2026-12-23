"""2D toy experiment: correlated Gaussian, no-PATT vs PATT-ESS.

Run from anywhere:
    python src/exp_toy.py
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
import patt_mcmc as pm
from seed_utils import seeded_call


# Top-level target function is required because the official PATT code uses
# multiprocessing and pickles the target function.
TARGET_COV = np.array([[1.0, 0.9], [0.9, 1.0]], dtype=float)


def log_density_corr_gaussian(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    inv = np.linalg.inv(TARGET_COV)
    sign, logdet = np.linalg.slogdet(TARGET_COV)
    return float(-0.5 * (x @ inv @ x + logdet + x.size * np.log(2.0 * np.pi)))


def summarize_samples(ret: dict, n_chains: int, n_its: int) -> dict:
    samples = ret["samples"][1:]
    tde = ret["tde_cnts"][1:]
    runtimes = ret["runtimes"][1:]

    # Use the latter half of post-burn-in samples for long-run efficiency.
    half = samples.shape[0] // 2
    samples_late = samples[half:]
    tde_late = tde[half:]
    runtimes_late = runtimes[half:]

    mean_iat = float(mu.mean_iat_multi_chain(samples_late, maxl=1000))
    mss = float(mu.mss(samples_late))
    mean_tde = float(mu.mean_tde_list([tde_late])[0])
    total_time = float(np.mean(np.sum(runtimes_late, axis=0)))
    n_late = samples_late.shape[0] * n_chains
    samples_per_s = n_late / total_time
    tde_per_es = mean_tde * mean_iat
    es_per_s = samples_per_s / mean_iat

    return {
        "n_chains": n_chains,
        "n_its": n_its,
        "TDE/it": mean_tde,
        "Samples/s": samples_per_s,
        "Mean IAT": mean_iat,
        "MSS": mss,
        "TDE/ES": tde_per_es,
        "ES/s": es_per_s,
    }


def main() -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)

    n_chains = 4
    n_burn = 500
    n_its = 5000
    seed = 20261223
    gen = np.random.default_rng(seed)
    x0s = gen.normal(size=(n_chains, 2))

    configs = {
        "no-att-ess": {"cen_mode": None, "cov_mode": None},
        "patt-ess": {"cen_mode": "mean", "cov_mode": "cov"},
    }

    rows = []
    saved = {}
    t0 = time.time()
    for name, cfg in configs.items():
        print(f"[toy] running {name} ...", flush=True)
        ret = seeded_call(
            seed,
            pm.patt_ess,
            log_density_corr_gaussian,
            n_chains,
            n_burn,
            n_its,
            x0s,
            cen_mode=cfg["cen_mode"],
            cov_mode=cfg["cov_mode"],
            verbose=False,
            bar=False,
        )
        metrics = summarize_samples(ret, n_chains, n_its)
        metrics["method"] = name
        rows.append(metrics)
        saved[f"{name}_samples"] = ret["samples"]
        if "covs" in ret:
            saved[f"{name}_L"] = ret["covs"][-1]
            saved[f"{name}_m"] = ret["means"][-1]
        else:
            saved[f"{name}_L"] = np.eye(2)
            saved[f"{name}_m"] = np.zeros(2)
        print(f"[toy] {name}: IAT={metrics['Mean IAT']:.3f}, ES/s={metrics['ES/s']:.2f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "toy_metrics.csv", index=False)
    np.savez(out_dir / "toy_samples.npz", **saved)

    meta = {
        "seed": seed,
        "n_chains": n_chains,
        "n_burn": n_burn,
        "n_its": n_its,
        "target_cov": TARGET_COV.tolist(),
        "elapsed_seconds": time.time() - t0,
    }
    with open(out_dir / "toy_args.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(df.to_string(index=False))
    print(f"[toy] done in {meta['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
