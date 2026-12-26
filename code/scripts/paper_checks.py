"""Numbers quoted in the paper that have no figure or table of their own.

* ``ville``: how often the grid-mixture martingale ever crosses ``1/delta`` on i.i.d.
  uniform p-values.
* ``weighted``: inductive vs rho-weighted p-values when the test law is shifted.
* ``nexcp``: coverage with uniform vs time-decay weights after a change point.
* ``buffer``: uniform replay on Simultaneous-Attack (N=3) with a small buffer and with two
  that never evict (training stores about 15,000 transitions).
* ``collapse``: what the trained batches contain in runs that collapse under rank selection.

The false alarms caused by a frozen calibration set are in ``frozen_calibration_check.py``.

Usage::

    uv run python scripts/paper_checks.py              # all checks
    uv run python scripts/paper_checks.py ville nexcp  # some of them
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from support_starvation import starvation_config

from conformal_marl.envs.registry import make_env
from conformal_marl.iql import make_train
from conformal_marl.martingale import run_martingale
from conformal_marl.samplers import get_sampler, register_sampler
from conformal_marl.weighted_conformal import nexcp_p_values, weighted_conformal_p_values


def _trials(one_trial, seed: int, trials: int) -> np.ndarray:
    """Run ``one_trial(k1, k2)`` with the same key sequence as the unit tests."""

    def step(key, _):
        key, k1, k2 = jax.random.split(key, 3)
        return key, one_trial(k1, k2)

    return np.asarray(jax.lax.scan(step, jax.random.PRNGKey(seed), None, length=trials)[1])


def ville(streams: int = 20_000, horizon: int = 200) -> None:
    p = jax.random.uniform(jax.random.PRNGKey(0), (streams, horizon), minval=1e-12)
    for delta in (0.1, 0.05):
        crossed = jax.jit(jax.vmap(lambda x: run_martingale(x, delta=delta).crossed))(p)
        print(f"ville    delta={delta}: ever crosses 1/delta with frequency "
              f"{float(jnp.mean(crossed)):.3f}")


def weighted(mu: float = 1.0, n_cal: int = 500, trials: int = 5000) -> None:
    def ratio(x):
        return jnp.exp(mu * x - 0.5 * mu**2)  # N(mu, 1) / N(0, 1)

    def trial(use_ratio):
        def one(k1, k2):
            cal = jax.random.normal(k1, (n_cal,))
            test = mu + jax.random.normal(k2, (1,))
            w_cal, w_test = (ratio(cal), ratio(test)) if use_ratio else (
                jnp.ones_like(cal), jnp.ones_like(test))
            return weighted_conformal_p_values(test, cal, w_cal, w_test)[0]

        return one

    for name, use_ratio, seed in (("inductive", False, 1), ("rho-weighted", True, 0)):
        p = _trials(trial(use_ratio), seed, trials)
        print(f"weighted {name:12s}: mean p {p.mean():.3f}, P(p<=0.05) {np.mean(p <= 0.05):.3f}")


def nexcp(alpha: float = 0.2, n_cal: int = 200, recent: int = 40, shift: float = 2.0,
          trials: int = 6000) -> None:
    def trial(decay):
        def one(k1, k2):
            pre = jax.random.normal(k1, (n_cal - recent,))
            post = shift + jax.random.normal(jax.random.fold_in(k1, 1), (recent,))
            test = shift + jax.random.normal(k2, (1,))
            return nexcp_p_values(test, jnp.concatenate([pre, post]), decay)[0]

        return one

    for name, decay, seed in (("uniform weights", 1.0, 10), ("time decay 0.9", 0.9, 11)):
        cov = np.mean(_trials(trial(decay), seed, trials) > alpha)
        print(f"nexcp    {name:15s}: coverage {cov:.3f} (nominal {1 - alpha:.2f})")


def buffer(seeds: int = 12) -> None:
    env, _ = make_env("simu", num_agents=3)
    for size in (2_000, 50_000, 200_000):
        cfg = starvation_config("uniform")
        cfg.buffer_size = size
        cfg.eval_during_training = False
        rngs = jax.random.split(jax.random.PRNGKey(0), seeds)
        end = np.asarray(jax.jit(jax.vmap(make_train(cfg, env)))(rngs)["end_greedy_return"])
        print(f"buffer   {size:7,d}: {int(np.sum(end > 0.5))}/{seeds} seeds reach the optimum "
              f"(lowest final return {end.min():.2f})")


def collapse(seeds: int = 16, inspected: int = 2) -> None:
    """Agent 0's attack share, and how often both teammates attack (``b_2``), in the batch."""
    env, _ = make_env("simu", num_agents=3)
    keys = jax.random.split(jax.random.PRNGKey(0), seeds)
    for name in ("conformal_policy", "exact_ratio"):
        batches = []

        def logged(buffer, state, rng, ctx, size, inner=get_sampler(name), log=batches):
            batch, weights, info = inner(buffer, state, rng, ctx, size)
            jax.debug.callback(
                lambda a, w: log.append((np.asarray(a), np.asarray(w))),
                batch.actions, weights, ordered=True,
            )
            return batch, weights, info

        register_sampler(f"logged_{name}")(logged)
        train = jax.jit(jax.vmap(make_train(starvation_config(name), env)))
        end = np.asarray(train(keys)["end_greedy_return"])
        cfg = starvation_config(f"logged_{name}")
        cfg.eval_during_training = False
        train_logged = jax.jit(make_train(cfg, env))
        for seed in np.flatnonzero(end < 0.5)[:inspected]:
            batches.clear()
            jax.block_until_ready(train_logged(keys[seed]))
            jax.effects_barrier()
            n = len(batches)
            for label, part in (("first tenth", batches[: n // 10]),
                                ("last quarter", batches[3 * n // 4 :])):
                actions = np.concatenate([a for a, _ in part])
                w = np.concatenate([w for _, w in part])[:, 0]
                attack = actions[:, 0] == 1
                both = (actions[:, 1:] == 1).all(axis=1)
                b2 = [np.sum(w[m] * both[m]) / np.sum(w[m]) if m.any() else np.nan
                      for m in (attack, ~attack)]
                print(f"collapse {name:16s} seed {seed:2d}, {label:12s}: attack share "
                      f"{attack.mean():.4f}, b2 given attack {b2[0]:.3f}, "
                      f"given abstain {b2[1]:.3f}")


CHECKS = {
    "ville": ville, "weighted": weighted, "nexcp": nexcp, "buffer": buffer,
    "collapse": collapse,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checks", nargs="*", metavar="CHECK", help=f"among {', '.join(CHECKS)}")
    names = ap.parse_args().checks or list(CHECKS)
    unknown = sorted(set(names) - set(CHECKS))
    if unknown:
        ap.error(f"unknown check(s): {', '.join(unknown)}")
    for name in names:
        CHECKS[name]()


if __name__ == "__main__":
    main()
