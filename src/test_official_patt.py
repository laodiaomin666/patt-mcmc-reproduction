import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code_official" / "code"))

import patt_mcmc as pm


def log_density_stdnormal(x):
    return -0.5 * np.sum(x * x)


def main():
    d = 2
    gen = np.random.default_rng(0)
    x0s = gen.normal(size=(2, d))
    ret = pm.patt_ess(
        log_density_stdnormal,
        2,
        20,
        100,
        x0s,
        cen_mode="mean",
        cov_mode="cov",
        verbose=False,
        bar=False,
    )
    print("keys:", sorted(ret.keys()))
    print("samples shape:", ret["samples"].shape)
    print("mean:", ret["samples"][-50:].mean(axis=(0, 1)))
    print("cov:", np.cov(ret["samples"][-50:].reshape(-1, d).T))


if __name__ == "__main__":
    main()
