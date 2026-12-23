"""JAX/NumPyro target models for NUTS on the five datasets."""
from __future__ import annotations

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

import targets_full as tf


def _improper(d):
    return dist.ImproperUniform(dist.constraints.real, (), (d,))


def _blr_logp(x, a, b):
    logits = jnp.asarray(a) @ x
    return -jnp.sum(x**2) / 200.0 - jnp.sum(jnp.logaddexp(0.0, -jnp.asarray(b) * logits))


def model_german():
    x = numpyro.sample("x", _improper(tf.DATASETS["german"]["d"]))
    numpyro.factor("target", _blr_logp(x, tf.GERMAN_A, tf.GERMAN_B))


def model_pima():
    x = numpyro.sample("x", _improper(tf.DATASETS["pima"]["d"]))
    numpyro.factor("target", _blr_logp(x, tf.PIMA_A, tf.PIMA_B))


def model_wine():
    x = numpyro.sample("x", _improper(tf.DATASETS["wine"]["d"]))
    numpyro.factor("target", _blr_logp(x, tf.WINE_A, tf.WINE_B))


def model_gp():
    d = tf.DATASETS["gp"]["d"]
    beta = numpyro.sample("x", _improper(d))
    # A_squares: (n, n, d); beta: (d,)
    exponent = jnp.tensordot(jnp.asarray(tf.GP_A_SQUARES), 1.0 / jnp.exp(2.0 * beta), axes=([2], [0]))
    cov = jnp.exp(-0.5 * exponent) + tf.GP_SIG_SQ * jnp.eye(tf.GP_N)
    sign, logdet = jnp.linalg.slogdet(cov)
    inv = jnp.linalg.inv(cov)
    b = jnp.asarray(tf.GP_B)
    logp = (
        jnp.sum(beta)
        - tf.GP_PRIOR_RATE * jnp.sum(jnp.exp(beta))
        - 0.5 * logdet
        - 0.5 * jnp.dot(b, inv @ b)
    )
    numpyro.factor("target", logp)


def model_mve():
    d = tf.DATASETS["mve"]["d"]
    x = numpyro.sample("x", _improper(d))
    diff = x[None, :] - jnp.asarray(tf.MVE_DATA)
    q = jnp.einsum("mi,mij,mj->m", diff, jnp.asarray(tf.MVE_SIGMA_INVS), diff)
    logp = -jnp.linalg.norm(x) - jnp.sum(jnp.sqrt(q))
    numpyro.factor("target", logp)


MODELS = {
    "german": model_german,
    "pima": model_pima,
    "wine": model_wine,
    "gp": model_gp,
    "mve": model_mve,
}
