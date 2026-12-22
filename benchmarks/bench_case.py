"""Benchmark case for accept_gate: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import improvement_gate as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    inc = rng.normal(0.5, 0.1, (n, 5))
    return lambda: tool.gate(inc, inc + rng.normal(0.01, 0.05, (n, 5)), test="signflip", n_flips=2000)
