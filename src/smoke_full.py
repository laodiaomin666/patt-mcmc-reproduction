"""Small smoke test for all datasets/methods before the full run."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import exp_full as ef


def main():
    ef.N_ITS = 300
    ef.N_BURN = 50
    ef.N_ITS_PATT = 250
    ef.N_ITS_RWM = 1500
    ef.NUTS_WARMUP = 100
    ef.NUTS_SAMPLES = 200

    for ds_index, dataset in enumerate(ef.DATASETS):
        spec = ef.tf.DATASETS[dataset]
        rng = np.random.default_rng(123 + 1000 * ds_index)
        x0s = spec["start"](rng, ef.N_CHAINS)
        for method in ef.METHODS:
            if method in ("PATT-ESS", "PATT-GPSS"):
                row = ef.run_patt(dataset, method, 123, x0s)
            elif method == "HRUSS":
                row = ef.run_hruss(dataset, 123, x0s)
            elif method == "AdaRWM":
                row = ef.run_adarwm(dataset, 123, x0s)
            else:
                row = ef.run_nuts(dataset, 123, x0s)
            print(dataset, method, "OK", round(row["elapsed_seconds"], 2))


if __name__ == "__main__":
    main()
