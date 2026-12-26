# Conformal Replay for Off-Policy Multi-Agent Reinforcement Learning

This repository holds an AAMAS-format research paper and its JAX / [JaxMARL](https://github.com/FLAIROX/JaxMARL)
implementation. It studies the **perceived non-stationarity** that off-policy MARL
agents suffer when their co-learners' policies drift, and treats the *staleness* of a
stored transition as its *conformity* to the other agents' **current** policies —
measured with conformal prediction.

- **Paper (LaTeX):** [`AAMAS_2024_sample.tex`](AAMAS_2024_sample.tex) → [`AAMAS_2024_sample.pdf`](AAMAS_2024_sample.pdf)
- **Code (JAX/JaxMARL):** [`code/`](code/) — see [`code/README.md`](code/README.md) to reproduce the paper and find your way in the code
- **GPU / Colab runbook:** [`code/RUN_ON_GPU.md`](code/RUN_ON_GPU.md)

## The idea in one paragraph

In off-policy MARL each agent perceives the other learners as part of its environment;
as their policies drift, the perceived dynamics become non-stationary and previously
collected transitions turn misleading. The usual remedy — shrinking the replay buffer —
discards the sample efficiency that motivates off-policy learning. We recast a stored
transition's staleness as its *conformity* to the other agents' current policies and
score it with a distribution-free, calibrated non-conformity score: an exact
`−log ρ` importance score when both past and present policies are available, a
ratio-free `−log π_cur` score when only the current policies can be queried, and a
learned model-based surprise score when the policies cannot be queried at all (described
in the paper, not implemented). From that one score, three uses follow.

## What the paper shows

1. **Selection can backfire.** Reweighting replay changes two things: which state-action
   pairs keep support, and which partner behaviour each action is evaluated against
   (Theorem 4.2). Exact importance ratios recover the current partners; a compatibility
   filter in general does not. On Simultaneous-Attack, rank-based selection collapses on
   6-7 of 32 seeds unless a support floor *and* ratio weights are added. Uniform replay
   never collapses. This is a deliberate **negative result**, not a bug.
2. **Valid p-values under a known shift.** Where the importance ratio is available,
   ρ-weighted conformal p-values are valid under the current law; where it is not,
   time-decay (NexCP) weights bound the coverage loss by the total-variation drift. We
   check both on synthetic score streams. They say nothing about the learned value
   function, and no training run uses them.
3. **Detection.** A conformal **test martingale** flags drift of the perceived environment.
   Ville's anytime false-alarm bound needs conditionally valid p-values, which a frozen
   calibration set does not give; the paper states a margin that restores the bound for
   i.i.d. scores. The experiments run without it, so their δ is nominal. After an abrupt
   scripted partner swap:

   | Detector | MPE: detected, median delay | Overcooked: detected, median delay |
   | --- | --- | --- |
   | Martingale, 1/δ = 20 | 8/8, 23 | 8/8, 120.5 |
   | AES-based, tuned in the target env | 5/8, 89 | 6/8, 52 |

   Neither is uniformly faster, and with 8 seeds these numbers are fragile. The martingale's delay grows with the calm period before
   the swap. Flushing the buffer on an alarm did not improve return.

## Environment suite

Implemented on an Independent Q-Learning (IQL) backbone via a central env factory
([`code/conformal_marl/envs/registry.py`](code/conformal_marl/envs/registry.py)):

| Env | Role |
| --- | --- |
| **Simultaneous-Attack** (custom) | diagnostic bandit and null-stream lab; isolates co-learner non-stationarity in a single-state bandit |
| **MPE `simple_spread`** | primary drift-detection testbed (JaxMARL-native): the partner-swap detection and return-recovery studies both run here |
| **SMAX** | action-masked env; supported by the training code, no result reported in the paper — the detection benchmark guards masked envs out (see below) |
| **Overcooked** | second detection testbed, at a smaller training budget |

## Repository layout

```
.
├── AAMAS_2024_sample.tex      # the paper (main deliverable)
├── AAMAS_2024_sample.pdf      # last compiled build (committed)
├── sample.bib                 # bibliography
├── aamas.cls, ACM-Reference-Format.bst   # AAMAS/acmart class + bst (vendored)
├── imgs/                      # figures of the original internship report (not used by the paper)
├── notebooks/colab_gpu.ipynb  # GPU runbook for the heavy benchmarks
├── code/                      # JAX/JaxMARL implementation (a uv project)
│   ├── conformal_marl/        # the package (envs, training, samplers, detector, …)
│   │   └── autoresearch/      # harness for automated search of replay methods (not in the paper)
│   ├── scripts/               # runnable experiments & benchmarks
│   ├── tests/                 # software and scientific validity tests
│   ├── results/               # committed figures (*.png)
│   └── outputs/               # raw run JSON (gitignored; regenerable)
└── sources/                   # reference PDFs (gitignored — bulky/copyrighted)
```

## Building the paper

Requires a TeX distribution (`latexmk`; on macOS the TeX Live binaries live under
`/Library/TeX/texbin`). From the repo root:

```bash
latexmk -f -pdf -interaction=nonstopmode AAMAS_2024_sample.tex
```

This runs pdflatex/bibtex as needed and produces `AAMAS_2024_sample.pdf`. The `-f` (force)
flag lets it finish through benign font warnings. The class is the vendored
`aamas.cls` (acmart-based); no system install of the AAMAS class is needed.

## Running the code

The implementation is a self-contained [uv](https://docs.astral.sh/uv/) project under
[`code/`](code/), pinned to **Python 3.12** and **JAX 0.4.30** (see the constraint note
below). From `code/`:

```bash
uv sync                                    # create .venv and install pinned deps
uv run pytest -q                           # full test suite
uv run python scripts/support_starvation.py   # one experiment: the selection ablation
```

**To reproduce the paper**, see the
[figure-by-figure table](code/README.md#reproduce-the-paper): one command per figure, table
and quoted number.

Everything in the paper runs on CPU. Larger Overcooked sweeps benefit from a GPU: see
[`code/RUN_ON_GPU.md`](code/RUN_ON_GPU.md) and
[`notebooks/colab_gpu.ipynb`](notebooks/colab_gpu.ipynb).

### Why JAX is pinned to 0.4.30 (do not bump)

JaxMARL 0.0.2 calls the `jax.tree_map` alias that was **removed in JAX 0.6.0**, so the
project holds JAX at the last 0.4.x release that still ships it (with `chex < 0.1.91`). A
regression guard in `code/tests/test_smoke.py` fails loudly if a dependency bump pulls JAX
forward again. Full rationale in [`code/README.md`](code/README.md#why-jax-is-pinned-to-0430).

## Status and open work

- The paper is a preprint. The test suite passes.
- **Not done yet:** detection under gradual co-learning drift, standard change-point
  baselines such as CUSUM, and a drift intervention for environments with state-dependent
  legal actions (SMAX).
- **Open question raised by the results:** when does stale replay *help* co-learning agents?

## Citation

If you use this work, please cite the preprint:

```bibtex
@unpublished{conformalreplay_marl,
  title     = {Conformal Replay for Off-Policy Multi-Agent Reinforcement Learning},
  author    = {Gardille, Arnaud and Lahire, Thibault},
  year      = {2026},
  note      = {Preprint}
}
```
