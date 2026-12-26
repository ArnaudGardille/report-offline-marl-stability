"""False alarms of the drift detector when its calibration set is frozen.

Inductive p-values computed against one fixed calibration set are super-uniform on average
over calibration draws, but not conditionally on the set actually drawn. The same
calibration error then recurs at every step and the test wealth compounds it, so Ville's
bound does not apply. Adding the one-sided Dvoretzky-Kiefer-Wolfowitz margin
``sqrt(ln(1/delta') / 2n)`` to each p-value, and alarming at ``1/(delta - delta')``,
restores the bound for i.i.d. scores. Scores here are i.i.d. and continuous.

Usage::

    uv run python scripts/frozen_calibration_check.py
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from conformal_marl.martingale import run_martingale

DELTA, DELTA_CAL = 0.05, 0.025
STREAMS, HORIZON = 1500, 3000


def first_alarms(rng, n_cal: int, margin: bool, drift: float = 1.0) -> np.ndarray:
    """First alarm step per stream (-1: none). ``drift < 1`` keeps only the top scores."""
    cal = np.sort(rng.random((STREAMS, n_cal)), axis=1)
    scores = 1.0 - drift * rng.random((STREAMS, HORIZON))
    n_ge = n_cal - np.stack([np.searchsorted(c, s, "left") for c, s in zip(cal, scores)])
    p = (1.0 + n_ge) / (n_cal + 1.0)
    level = DELTA
    if margin:
        p = np.minimum(1.0, p + np.sqrt(np.log(1.0 / DELTA_CAL) / (2 * n_cal)))
        level = DELTA - DELTA_CAL
    run = jax.jit(
        jax.vmap(lambda x: run_martingale(x, delta=level, reset_on_alarm=False).first_alarm)
    )
    return np.asarray(run(jnp.asarray(p)))


def main() -> None:
    rng = np.random.default_rng(0)
    print(f"delta={DELTA}, {STREAMS} streams of {HORIZON} steps")
    for n_cal in (128, 320, 960):
        for margin in (False, True):
            null = first_alarms(rng, n_cal, margin)
            rates = [np.mean((null >= 0) & (null < t)) for t in (240, 1000, HORIZON)]
            drift = first_alarms(rng, n_cal, margin, drift=0.1)
            print(
                f"n={n_cal:4d} margin={margin!s:5}: false-alarm rate by step 240/1000/3000 = "
                + "/".join(f"{r:.3f}" for r in rates)
                + f" | drift from step 0: median first alarm {np.median(drift[drift >= 0]) + 1:.0f}, "
                f"detected {np.mean(drift >= 0):.3f}"
            )


if __name__ == "__main__":
    main()
