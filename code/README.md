# conformal-marl

JAX / [JaxMARL](https://github.com/FLAIROX/JaxMARL) implementation behind the paper
**"Conformal Replay for Off-Policy Multi-Agent Reinforcement Learning"**. For the research
question and the findings, start with the [root README](../README.md).

- [Setup](#setup)
- [Reproduce the paper](#reproduce-the-paper)
- [How the code fits together](#how-the-code-fits-together)
- [Where things are](#where-things-are)
- [Extending it](#extending-it)
- [Tests](#tests)
- [Why JAX is pinned to 0.4.30](#why-jax-is-pinned-to-0430)

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the versions pinned
in `uv.lock`. From this `code/` directory:

```bash
uv sync                                          # create .venv, install dependencies
uv run pytest -q tests/test_smoke.py             # check JAX + JaxMARL
uv run python scripts/train.py --env simu --seeds 4   # train a first agent
```

On Apple Silicon the project uses JAX on CPU. **Do not install `jax-metal`**: it breaks
JaxMARL. For a GPU, follow [RUN_ON_GPU.md](RUN_ON_GPU.md).

## Reproduce the paper

Run from `code/`. Everything in the paper runs on CPU. Figures go to `results/`
(committed), raw numbers to `outputs/` (gitignored). A script overwrites its own figures.

| In the paper | Command (`uv run python scripts/…`) | Output |
| --- | --- | --- |
| Fig. 1 and 2, Table 1 (first set of 16 seeds) | `support_starvation.py` | `m6_support_starvation_{collapse,iff}.png` |
| Table 1 (second set of 16 seeds) | `support_starvation.py --base-seed 1000` ⚠️ | printed counts |
| Fig. 3, recovery after a partner change | `recovery_benchmark.py --full --seeds 12` | `recovery_MPE_simple_spread_v3_scripted_full.png` |
| Fig. 4, Table 2 (MPE) | `detection_benchmark.py --env mpe` | `m8_detection_mpe.png` |
| Fig. 5, Table 2 (Overcooked) | `detection_benchmark.py --env overcooked` | `m5_detection_vs_aes.png` |
| §4.4, false alarms with a frozen calibration set | `frozen_calibration_check.py` | printed |
| §5.3, p-values on null streams | `calibration_diagnostic.py simu`, then `mpe` | `m_calibration_pvalues_<env>.png` |
| §4.6 and §5.3, collapsed batches, Ville check, corrected p-values, buffer sizes | `paper_checks.py` | printed |

⚠️ This second run also overwrites the figures of the first one. Restore them with
`git checkout results/`, or run it before the first.

Each command takes from a few seconds to about five minutes on an Apple M4. They were all
rerun in December 2026 and give the numbers in the paper. A change to the training code can
move a few seeds, and with 8 to 12 seeds that is enough to move a median: after such a
change, rerun the table and update the paper.

To redraw Fig. 4 or 5 without rerunning the experiment, pass the numbers
stored by your last run:
`detection_benchmark.py --env mpe --replot outputs/m8_detection_mpe.json`.

## How the code fits together

```
 envs/registry.py        make_env(name) -> any supported environment
        │
        ▼
 iql.py ── replay.py     make_train(config, env) -> train(rng): collect, store, learn
        │      │
        │      └── samplers.py       which transitions to replay, with which loss weights
        │               │
        ▼               ▼
 conformal.py            score a transition, rank it against fresh ones -> p-value
        │
        ├── weighted_conformal.py    p-values corrected for a known shift (synthetic checks)
        ▼
 martingale.py           stream of p-values -> alarm at 1/δ
        │
        ▼
 controller.py ── recovery.py        alarm -> flush the buffer; does return recover?
```

- **A low p-value means "stale"**: the current partners would rarely act this way.
- A training run is one pure function, so `jax.vmap` over random keys gives many seeds in
  one call.

## Where things are

### `conformal_marl/`

| Module | Role | Paper |
| --- | --- | --- |
| `envs/registry.py` | `make_env`: single entry point for every environment | §5.1 |
| `envs/simultaneous_attack.py` | the one-step coordination bandit | §5.1, App. C |
| `networks.py` | feed-forward and GRU Q-networks behind one interface | §5.2 |
| `replay.py` | transition format and Flashbax buffer | |
| `iql.py` | Independent Q-Learning loop, with a double-DQN target | §2.2, §5.2 |
| `samplers.py` | uniform replay and rank-based selection | §4.3, Alg. 1 |
| `conformal.py` | non-conformity scores, inductive p-values | §4.1, §4.2 |
| `martingale.py` | drift detector | §4.4, Alg. 2, App. D |
| `weighted_conformal.py` | ρ-weighted and time-decay p-values | §4.5 |
| `controller.py` | alarm channel and drift-rate channel | §5.3 |
| `recovery.py` | return after a partner change, under four replay policies | §5.3 |
| `aes_baseline.py` | detector we built from the AES drift signal | §5.2 |
| [`autoresearch/`](conformal_marl/autoresearch/README.md) | benchmark harness for automated search of replay methods | not in the paper |

### `scripts/`

Scripts used by the paper are in the [table above](#reproduce-the-paper). The others:

| Script | Use |
| --- | --- |
| `train.py` | train IQL on Simultaneous-Attack or MPE from the command line |
| `run_benchmark.py` | one driver for detection and selection, `--smoke` (CPU) or `--full` (GPU) |
| `ablation.py` | earlier learning curves: uniform vs rank selection |
| `drift_demo.py` | short demo: the detector fires after a known swap |
| `closed_loop_demo.py` | earlier TD-error version of the recovery experiment |
| `screen_power_check.py`, `prepare_ai_scientist.py` | tools for `autoresearch/` |

### File names

Prefixes such as `m5_` or `m8_` are the development milestones that produced a figure:
`m3` selection, `m4` detector, `m5` detector vs AES, `m6` selection ablation, `m8` MPE and
GPU runs. `_smoke` marks throwaway runs (gitignored), `_full` complete ones.

## Extending it

**Add a sampler.** Register a function; the training loop does not change.

```python
from conformal_marl.samplers import register_sampler

@register_sampler("my_sampler")
def my_sampler(buffer, buffer_state, rng, ctx, batch_size):
    ...
    return batch, weights, info   # weights multiply each agent's squared TD error
```

Import the module that defines it, then select it with
`IQLConfig(sampler_name="my_sampler")`. `ctx` holds the networks, the current
ε and a fresh calibration batch. Existing samplers:

| Name | Draw | Loss weights |
| --- | --- | --- |
| `uniform` | uniform | none |
| `conformal_policy` | by rank, ratio-free score | p-value |
| `exact_ratio` | by rank, exact score | p-value |
| `policy_floor` | as `conformal_policy`, mixed with a uniform floor | p-value |
| `exact_ratio_floor` | as `exact_ratio`, mixed with a uniform floor | importance ratio ρ |

**Add an environment.** Write a builder in `envs/registry.py` and add it to `_BUILDERS`. The detection benchmark rejects
environments whose legal actions depend on the state, such as SMAX: its scripted swap assumes
a fixed action set.

**Use the detector alone.** `run_martingale(p_values, delta=0.05)` accepts any stream of
p-values. The bound `P(false alarm ever) ≤ δ` requires p-values that are valid *given the
past*. A calibration set drawn once and reused does not ensure this, so δ is only nominal in
the RL experiments; `frozen_calibration_check.py` shows the effect and a margin that fixes it
for i.i.d. scores.

## Tests

```bash
uv run pytest -q            # everything, about 3 minutes
uv run ruff check           # lint
```

Several tests are scientific checks, not only software checks. A failure there means a
result may be wrong:

| Tests | What they protect |
| --- | --- |
| `test_simultaneous_attack.py` | the reward: random play earns 0, full attack earns 1 |
| `test_conformal.py`, `test_weighted_conformal.py` | p-values are valid, and fail when they should |
| `test_martingale.py`, `test_controller.py` | false-alarm control and detection |
| `test_iql_learns.py`, `test_gru_learns.py` | the agents learn |
| `test_support_starvation.py`, `test_uniform_subsample.py` | samplers draw what they claim |
| `test_detection_guard.py` | masked environments are rejected |
| `test_smoke.py` | the JAX pin below |

## Why JAX is pinned to 0.4.30

JaxMARL 0.0.2 calls `jax.tree_map`, which JAX removed in 0.6.0: stepping an environment then
fails with `AttributeError`. JAX 0.4.30 still has it, and `chex` is held below 0.1.91 because
later versions require JAX 0.7. `tests/test_smoke.py` fails if an upgrade breaks this. Exact
versions are in `uv.lock`.
