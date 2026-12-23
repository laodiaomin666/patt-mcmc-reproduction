"""NumPyro NUTS feasibility/timing test on German credit.

This is a fallback because PyStan/CmdStan could not be installed/downloaded.
Run:
    python src/speed_nuts.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code_official" / "code"))

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import effective_sample_size
from numpyro.infer import MCMC, NUTS

from exp_german import _A, _B


def model():
    d = _A.shape[1]
    x = numpyro.sample("x", dist.Normal(0.0, 10.0).expand([d]).to_event(1))
    logits = jnp.asarray(_A) @ x
    b = jnp.asarray(_B)
    # Bernoulli-logit log likelihood; b is +/-1.
    numpyro.factor("lik", jnp.sum(-jnp.logaddexp(0.0, -b * logits)))


def main():
    seed = 20261226
    numpyro.set_host_device_count(4)
    mcmc = MCMC(
        NUTS(model),
        num_warmup=500,
        num_samples=1000,
        num_chains=4,
        chain_method="parallel",
        progress_bar=False,
    )
    t0 = time.time()
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("potential_energy",))
    elapsed = time.time() - t0
    samples = mcmc.get_samples(group_by_chain=True)["x"]
    ess = effective_sample_size(samples)
    post_mean = np.asarray(samples).mean(axis=(0, 1))
    accuracy = float(np.mean(np.sign(_A @ post_mean) == _B))
    out = {
        "method": "NumPyro NUTS",
        "dataset": "German credit",
        "num_warmup": 500,
        "num_samples": 1000,
        "num_chains": 4,
        "elapsed_seconds": elapsed,
        "dim": int(_A.shape[1]),
        "mean_ess": float(np.mean(ess)),
        "min_ess": float(np.min(ess)),
        "accuracy": accuracy,
        "samples_shape": list(samples.shape),
    }
    with open(ROOT / "results" / "speed_nuts.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
