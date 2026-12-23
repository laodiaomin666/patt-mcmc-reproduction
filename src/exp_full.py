"""Full supplemental PATT experiments (3 seeds, 5 datasets, 5 methods).

Run:
    python src/exp_full.py
Outputs:
    results/full_runs.csv
    results/full_summary.csv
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
sys.path.insert(0, str(ROOT / "src"))

import mcmc_utils as mu
import patt_mcmc as pm
from hit_and_run_uniform_slice_sampling import parallel_hruss
from random_walk_metropolis import parallel_ada_rwm
from seed_utils import seeded_call
import targets_full as tf

DATASETS = ["german", "pima", "wine", "gp", "mve"]
METHODS = ["PATT-ESS", "PATT-GPSS", "HRUSS", "AdaRWM", "NUTS"]
SEEDS = [20261221, 20261222, 20261223]

N_CHAINS = 4
N_ITS = 5000
N_BURN = 500
N_ITS_PATT = N_ITS - N_BURN
N_ITS_RWM = 5 * N_ITS
NUTS_WARMUP = 1000
NUTS_SAMPLES = 2000


def alpha_for(dataset: str, post_mean: np.ndarray):
    if dataset == "german":
        return float(np.mean(np.sign(tf.GERMAN_A @ post_mean) == tf.GERMAN_B))
    if dataset == "pima":
        return float(np.mean(np.sign(tf.PIMA_A @ post_mean) == tf.PIMA_B))
    if dataset == "wine":
        return float(np.mean(np.sign(tf.WINE_A @ post_mean) == tf.WINE_B))
    return float("nan")


def summarize_numpy(samples, tde, runtimes, n_chains, dataset, method):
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
    post_mean = s.mean(axis=(0, 1))
    return {
        "dataset": dataset,
        "dataset_label": tf.DATASETS[dataset]["label"],
        "method": method,
        "n_chains": n_chains,
        "TDE/it": mean_tde,
        "Samples/s": samples_per_s,
        "Mean IAT": mean_iat,
        "MSS": mss,
        "TDE/ES": mean_tde * mean_iat,
        "ES/s": samples_per_s / mean_iat,
        "Accuracy": alpha_for(dataset, post_mean),
    }


def run_patt(dataset, method, seed, x0s):
    spec = tf.DATASETS[dataset]
    common = dict(
        cen_mode="mean",
        cov_mode="cov",
        verbose=False,
        bar=False,
    )
    t0 = time.time()
    if method == "PATT-ESS":
        ret = seeded_call(
            seed, pm.patt_ess, spec["log_density"], N_CHAINS, N_BURN, N_ITS_PATT, x0s, **common
        )
    else:
        w_burn, w_att = spec["patt_gpss"]
        ret = seeded_call(
            seed, pm.patt_gpss, spec["log_density"], N_CHAINS, N_BURN, N_ITS_PATT, x0s,
            w_burn=w_burn, w_att=w_att, **common
        )
    elapsed = time.time() - t0
    row = summarize_numpy(ret["samples"], ret["tde_cnts"], ret["runtimes"], N_CHAINS, dataset, method)
    row["elapsed_seconds"] = elapsed
    return row


def run_hruss(dataset, seed, x0s):
    spec = tf.DATASETS[dataset]
    t0 = time.time()
    samples, tde, runtimes = seeded_call(
        seed, parallel_hruss, spec["log_density"], N_CHAINS, N_ITS, x0s, spec["hruss_w"],
        verbose=False, bar=False,
    )
    elapsed = time.time() - t0
    row = summarize_numpy(samples, tde, runtimes, N_CHAINS, dataset, "HRUSS")
    row["elapsed_seconds"] = elapsed
    return row


def run_adarwm(dataset, seed, x0s):
    spec = tf.DATASETS[dataset]
    t0 = time.time()
    samples, runtimes, ldv, means, covs = seeded_call(
        seed, parallel_ada_rwm, spec["log_density"], N_CHAINS, N_ITS_RWM, x0s,
        verbose=False, bar=False,
    )
    tde = np.ones((N_ITS_RWM + 1, N_CHAINS), dtype=int)
    elapsed = time.time() - t0
    row = summarize_numpy(samples, tde, runtimes, N_CHAINS, dataset, "AdaRWM")
    row["elapsed_seconds"] = elapsed
    return row


def run_nuts(dataset, seed, x0s):
    import numpyro
    numpyro.set_host_device_count(4)
    from numpyro.infer import MCMC, NUTS
    import jax
    import nuts_targets as nt

    t0 = time.time()
    mcmc = MCMC(
        NUTS(nt.MODELS[dataset]),
        num_warmup=NUTS_WARMUP,
        num_samples=NUTS_SAMPLES,
        num_chains=N_CHAINS,
        chain_method="parallel",
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("num_steps",))
    elapsed = time.time() - t0

    samples = np.asarray(mcmc.get_samples(group_by_chain=True)["x"])  # chain, sample, d
    extra = mcmc.get_extra_fields(group_by_chain=True)
    num_steps = np.asarray(extra["num_steps"])  # chain, sample
    # to (sample, chain, d)
    s = samples.transpose(1, 0, 2)
    half = s.shape[0] // 2
    s = s[half:]
    steps = num_steps.transpose(1, 0)[half:]
    mean_iat = float(mu.mean_iat_multi_chain(s, maxl=1000))
    mss = float(mu.mss(s))
    mean_tde = float(np.mean(steps))
    n_late = s.shape[0] * N_CHAINS
    samples_per_s = n_late / elapsed
    post_mean = s.mean(axis=(0, 1))
    return {
        "dataset": dataset,
        "dataset_label": tf.DATASETS[dataset]["label"],
        "method": "NUTS",
        "n_chains": N_CHAINS,
        "TDE/it": mean_tde,
        "Samples/s": samples_per_s,
        "Mean IAT": mean_iat,
        "MSS": mss,
        "TDE/ES": mean_tde * mean_iat,
        "ES/s": samples_per_s / mean_iat,
        "Accuracy": alpha_for(dataset, post_mean),
        "elapsed_seconds": elapsed,
    }


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    rows = []
    t0 = time.time()
    for ds_index, dataset in enumerate(DATASETS):
        spec = tf.DATASETS[dataset]
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 1000 * ds_index)
            x0s = spec["start"](rng, N_CHAINS)
            for method in METHODS:
                print(f"[full] {dataset} | seed={seed} | {method} ...", flush=True)
                if method == "PATT-ESS" or method == "PATT-GPSS":
                    row = run_patt(dataset, method, seed, x0s)
                elif method == "HRUSS":
                    row = run_hruss(dataset, seed, x0s)
                elif method == "AdaRWM":
                    row = run_adarwm(dataset, seed, x0s)
                else:
                    row = run_nuts(dataset, seed, x0s)
                row["seed"] = seed
                rows.append(row)
                print(
                    f"   done {row['elapsed_seconds']:.1f}s | IAT={row['Mean IAT']:.2f} | "
                    f"TDE/ES={row['TDE/ES']:.2f}",
                    flush=True,
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "full_runs.csv", index=False)

    metrics = ["TDE/it", "Samples/s", "Mean IAT", "MSS", "TDE/ES", "ES/s", "Accuracy", "elapsed_seconds"]
    summary = df.groupby(["dataset", "dataset_label", "method"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / "full_summary.csv", index=False)

    meta = {
        "datasets": DATASETS,
        "methods": METHODS,
        "seeds": SEEDS,
        "n_chains": N_CHAINS,
        "n_its": N_ITS,
        "n_burn": N_BURN,
        "n_its_rwm": N_ITS_RWM,
        "nuts_warmup": NUTS_WARMUP,
        "nuts_samples": NUTS_SAMPLES,
        "elapsed_seconds": time.time() - t0,
    }
    with open(out / "full_args.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(summary.to_string(index=False))
    print(f"[full] all done in {meta['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
