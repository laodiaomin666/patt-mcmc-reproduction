"""Seeding helper for the official PATT code.

The official parallel wrappers call numpy.random.SeedSequence() without an
explicit seed, which makes runs non-reproducible.  This helper temporarily
replaces that call by a fixed-seed SeedSequence while a sampler is invoked.
"""
from __future__ import annotations

import numpy as np
import numpy.random as rnd


def seeded_call(seed: int, fn, *args, **kwargs):
    original_cls = rnd.SeedSequence

    def _fixed_seed(*_args, **_kwargs):
        return original_cls(seed)

    rnd.SeedSequence = _fixed_seed
    try:
        return fn(*args, **kwargs)
    finally:
        rnd.SeedSequence = original_cls
