# CLAUDE.md

Guidance for coding agents working in this repository. Read this before editing.
[`AGENTS.md`](AGENTS.md) only points here.

## What this repo is

An AAMAS paper — **"Conformal Replay for Off-Policy Multi-Agent Reinforcement Learning"** —
and its JAX/JaxMARL implementation. The paper is the primary deliverable; the code produces
its figures. See [`README.md`](README.md) for the project overview and
[`code/README.md`](code/README.md) for the module map and the command behind each figure,
table and number of the paper. Keep that table in step with the paper.

- Paper: [`AAMAS_2024_sample.tex`](AAMAS_2024_sample.tex), bib in [`sample.bib`](sample.bib)
- Code: [`code/`](code/) — a `uv` project, package `conformal_marl`

## Conceptual landmines — do not "fix" these

These look like bugs and are not. They are the paper's actual findings.

1. **Conformal *selection* collapsing on Simultaneous-Attack is intentional.** Filtering
   replay by rank toward currently-compatible transitions collapses on 6-7 of 32 seeds,
   while uniform replay never does; it is a finding, not a regression. Do **not** try to make
   `conformal_policy` / `exact_ratio` selection "win" on Simu. Theorem 4.2 explains how
   reweighting can fail (lost support, or a distorted partner law). It is **not** an "iff":
   the exact ratio and a support floor are not each necessary.
2. **The detection benchmark rejecting action-masked envs (SMAX) is by design.** It raises
   `NotImplementedError` for masked envs because the fixed scripted-partner intervention and
   all-ones mask assume a state-independent action set. A mask-aware intervention is future
   work. Don't remove the guard.
3. **The AES baseline is an honest reconstruction, deliberately.** AES (arXiv:2601.19624) is
   an entropy *scheduler* with no change-point detector; we build a detector from its TD-error
   proxy so the comparison exists at all. Don't "correct" it toward a detector AES never had.

If you think one of these is wrong, raise it with the user rather than silently changing it.

## Claims to keep out of the paper and docs

These were checked and are false. Do not reintroduce them.

- "The martingale detects drift faster than AES": on Overcooked the AES-based detector is
  faster (median 52 vs 120.5 steps) on the seeds it detects.
- "Anytime false-alarm guarantee" for the RL experiments: they use a frozen calibration set
  without the margin, so δ is nominal (`code/scripts/frozen_calibration_check.py`).
- "Detection certifies the replay correction" or "certified replay": Lemma 4.3 does not
  show it, and no training run uses the corrected p-values.

## Building the paper

TeX binaries are under `/Library/TeX/texbin` (macOS). From the repo root:

```bash
latexmk -f -pdf -interaction=nonstopmode AAMAS_2024_sample.tex
```

- Use `-f` so it finishes through the benign `T1/zi4/m/it` font warning. `-halt-on-error=0`
  is **not** a valid flag — do not use it.
- The class is the vendored `aamas.cls` (acmart-based); it provides `theorem`/`proposition`/
  `lemma`/`proof` environments. Bib style is the vendored `ACM-Reference-Format.bst` via natbib.
- Custom macros are defined in the preamble (e.g. `\uma \picur \pipast \Qbr \KL \dTV \indic`).
  Reuse them; don't reinvent notation.
- After editing, recompile and confirm: exit 0, no undefined references/citations. The repo
  commits the built `AAMAS_2024_sample.pdf` and `.bbl`.

## Working in the code

- **Always use `uv`** from `code/`: `uv sync`, `uv run pytest -q`, `uv run python scripts/...`.
  Never `pip install` into the system Python.
- **Python is pinned to 3.12; JAX/jaxlib to 0.4.30; `chex < 0.1.91`.** JaxMARL 0.0.2 needs the
  `jax.tree_map` alias removed in JAX 0.6.0. **Do not bump JAX past ~0.5.x** — it breaks
  JaxMARL. `code/tests/test_smoke.py` guards this and will fail loudly if violated.
- macOS/Apple Silicon uses `jax[cpu]`. **Never install `jax-metal`** — it breaks JaxMARL.
- Run the full suite before claiming done: `uv run pytest -q`. Per-milestone tests
  are validity gates (martingale `E[M_t]=1`/Ville, p-value super-uniformity, IQL learns) —
  treat a failure there as a scientific regression, not a flaky test.
- `conformal_marl/autoresearch/` is a separate harness, not part of the paper. During an
  automated search only its `candidate/` package may change; `frozen/` is read-only
  ([guide](code/conformal_marl/autoresearch/README.md)).
- Lint with `uv run ruff check` (line-length 100, target py312).

## Git / PR workflow

- GitHub repo is **private** (`ArnaudGardille/report-offline-marl-stability`); `gh` is authed.
- Convention: branch → PR → review (often with a sub-agent) → **squash-merge** (`gh pr merge
  --squash --delete-branch`). `main` is the integration branch.
- **A parallel implementation session may have uncommitted work in the main working tree.**
  For paper-only PRs, create an isolated worktree off `origin/main`
  (`git worktree add ... origin/main`) so you never touch the active tree; clean up with
  `git worktree remove --force` after merge. Verify you haven't clobbered in-flight code files.
- Only commit/push when the user asks. End commit messages with a
  `Co-Authored-By: <assistant model> <noreply@anthropic.com>` trailer — the harness
  gives you the exact model string to use for the session.

## What is and isn't committed

- **Committed:** the `.tex`/`.bib`/`.pdf`/`.bbl`, the camera-ready figures in
  `code/results/*.png`, the code, and `code/uv.lock`.
- **Gitignored (do not commit):** `sources/` (bulky, partly copyrighted reference PDFs —
  never push these), `code/outputs/` and `*.npz` (regenerable raw run data),
  `code/results/*_smoke.png` (throwaway CPU/CI verification artifacts), and LaTeX build
  artifacts (`.aux`, `.log`, `.fls`, …). See [`.gitignore`](.gitignore).

## Figure naming

The milestone figures are `code/results/m<milestone>_<name>[_<env>_<layout>].png` (env/layout
folded into the name so layouts don't clobber each other). Newer experiment figures append a
scale tag: `_smoke` = throwaway CPU/CI artifact (gitignored), `_full` = camera-ready GPU run,
and may drop the `m<milestone>_` prefix. The paper's `\graphicspath` includes `{code/results/}`.

## Memory

Persistent notes live in
`/Users/arnaud/.claude/projects/-Users-arnaud-Development-report-offline-marl-stability/memory/`
(indexed by `MEMORY.md`). Key entries: the paper direction, the JAX implementation plan, the
results summary, and the research-directions verdicts behind the move
away from selection. Memories are point-in-time — verify file:line claims against current
code before relying on them.
