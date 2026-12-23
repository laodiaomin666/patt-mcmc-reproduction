"""German credit BLR: PATT-ESS vs HRUSS vs AdaRWM (small-scale reproduction).

Run:
    python src/exp_german.py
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
from hit_and_run_uniform_slice_sampling import parallel_hruss
from random_walk_metropolis import parallel_ada_rwm
from seed_utils import seeded_call


SIG_SQ = 100.0


def load_german_credit():
    path = ROOT / "data" / "german_credit_data_numeric.txt"
    data = pd.read_table(path, header=None, sep=r"\s+")
    data.columns = [f"feature {i+1}" for i in range(data.shape[1] - 1)] + ["label"]
    n_data = data.shape[0]
    features = data.drop("label", axis=1).to_numpy(dtype=float)
    non_ohe = np.array(
        [np.unique(features[:, i]).shape[0] > 2 for i in range(features.shape[1])],
        dtype=float,
    )
    trf_mean = non_ohe * np.mean(features, axis=0) + (1 - non_ohe) * np.min(features, axis=0)
    trf_std = non_ohe * np.std(features, axis=0) + (1 - non_ohe)
    normalized = (features - trf_mean) / trf_std
    a = np.hstack([normalized, np.ones((n_data, 1))])
    b = 2 * data["label"].to_numpy(dtype=float) - 3
    return a, b


# Globals used by the picklable target function.
_A, _B = load_german_credit()


def log_density_german_credit(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(-np.sum(x**2) / (2 * SIG_SQ) - np.sum(np.log(1 + np.exp(-_B * np.inner(_A, x)))))


def summarize(samples, tde, runtimes, n_chains, a, b, method, n_its):
    samples = samples[1:]
    tde = tde[1:]
    runtimes = runtimes[1:]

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
    tde_per_es = mean_tde * mean_iat
    es_per_s = samples_per_s / mean_iat
    post_mean = s.mean(axis=(0, 1))
    accuracy = float(np.mean(np.sign(a @ post_mean) == b))

    return {
        "method": method,
        "n_chains": n_chains,
        "n_its": n_its,
        "TDE/it": mean_tde,
        "Samples/s": samples_per_s,
        "Mean IAT": mean_iat,
        "MSS": mss,
        "TDE/ES": tde_per_es,
        "ES/s": es_per_s,
        "Accuracy": accuracy,
    }


def main():
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)

    n_chains = 4
    total_its = 3000
    n_burn = 300
    n_its_patt = total_its - n_burn
    # Official notebook gives AdaRWM 5x iterations because its per-iteration
    # cost is much lower (one target-density evaluation).
    n_its_rwm = 5 * total_its
    seed = 20261223
    gen = np.random.default_rng(seed)
    d = _A.shape[1]
    x0s = gen.normal(size=(n_chains, d))

    rows = []
    times = {}
    t0 = time.time()

    print("[german] running PATT-ESS ...", flush=True)
    ret = seeded_call(
        seed,
        pm.patt_ess,
        log_density_german_credit,
        n_chains,
        n_burn,
        n_its_patt,
        x0s,
        cen_mode="mean",
        cov_mode="cov",
        verbose=False,
        bar=False,
    )
    rows.append(
        summarize(
            ret["samples"], ret["tde_cnts"], ret["runtimes"],
            n_chains, _A, _B, "PATT-ESS", total_its,
        )
    )
    times["PATT-ESS"] = time.time() - t0
    print(f"[german] PATT-ESS done: {times['PATT-ESS']:.1f}s", flush=True)

    t1 = time.time()
    print("[german] running HRUSS ...", flush=True)
    samples_hruss, tde_hruss, times_hruss = seeded_call(
        seed,
        parallel_hruss,
        log_density_german_credit, n_chains, total_its, x0s, 1.0,
        verbose=False, bar=False,
    )
    rows.append(
        summarize(
            samples_hruss, tde_hruss, times_hruss,
            n_chains, _A, _B, "HRUSS", total_its,
        )
    )
    times["HRUSS"] = time.time() - t1
    print(f"[german] HRUSS done: {times['HRUSS']:.1f}s", flush=True)

    t2 = time.time()
    print("[german] running AdaRWM ...", flush=True)
    samples_rwm, times_rwm, ldv_rwm, means_rwm, covs_rwm = seeded_call(
        seed,
        parallel_ada_rwm,
        log_density_german_credit, n_chains, n_its_rwm, x0s,
        verbose=False, bar=False,
    )
    tde_rwm = np.ones((n_its_rwm + 1, n_chains), dtype=int)
    rows.append(
        summarize(
            samples_rwm, tde_rwm, times_rwm,
            n_chains, _A, _B, "AdaRWM", n_its_rwm,
        )
    )
    times["AdaRWM"] = time.time() - t2
    print(f"[german] AdaRWM done: {times['AdaRWM']:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "german_metrics.csv", index=False)

    meta = {
        "seed": seed,
        "n_chains": n_chains,
        "total_its": total_its,
        "n_burn": n_burn,
        "n_its_patt": n_its_patt,
        "n_its_rwm": n_its_rwm,
        "d": int(d),
        "n_data": int(_A.shape[0]),
        "runtime_seconds": times,
        "elapsed_seconds": time.time() - t0,
    }
    with open(out_dir / "german_args.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(df.to_string(index=False))
    print(f"[german] done in {meta['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
