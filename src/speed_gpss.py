"""Small PATT-GPSS speed probe on German credit.

Uses the same data/target as exp_german.py, but only measures one run.
Run:
    python src/speed_gpss.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code_official" / "code"))

import patt_mcmc as pm
from exp_german import _A, _B, log_density_german_credit, summarize
from seed_utils import seeded_call


def main():
    n_chains = 4
    n_burn = 300
    n_its = 3000
    seed = 20261225
    rng = np.random.default_rng(seed)
    d = _A.shape[1]
    x0s = rng.normal(size=(n_chains, d))

    print(f"[gpss speed] start: chains={n_chains}, burn={n_burn}, its={n_its}, d={d}", flush=True)
    t0 = time.time()
    ret = seeded_call(
        seed,
        pm.patt_gpss,
        log_density_german_credit,
        n_chains,
        n_burn,
        n_its,
        x0s,
        cen_mode="mean",
        cov_mode="cov",
        w_burn=1.0,
        w_att=1.0,
        verbose=False,
        bar=False,
    )
    elapsed = time.time() - t0
    metrics = summarize(
        ret["samples"], ret["tde_cnts"], ret["runtimes"],
        n_chains, _A, _B, "PATT-GPSS", n_its,
    )
    out = {
        "method": "PATT-GPSS",
        "dataset": "German credit",
        "n_chains": n_chains,
        "n_burn": n_burn,
        "n_its": n_its,
        "d": int(d),
        "elapsed_seconds": elapsed,
        "samples_shape": list(ret["samples"].shape),
        "metrics": metrics,
    }
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "speed_gpss.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
