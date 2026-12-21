<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Beetle-Box contributors
-->
# Beetle-Box

*An experimental program using LLM agents, small from-scratch models, and Lean 4
formal proofs to **operationalize** — not to prove or refute — Ludwig
Wittgenstein's arguments about private language, meaning-as-use, rule-following,
and forms of life.*

> The single most important commitment: **this project does not aim to prove or
> disprove Wittgenstein.** His claims are grammatical, not empirical. The aim is
> to turn his thought experiments into manipulable instruments — intuition pumps
> we can crank — where surprising agent behavior becomes an occasion for
> philosophical work, never a verdict.

The full research-design document lives in [`plan/beetle-box.md`](plan/beetle-box.md).
Read Sections 1–3 there before contributing: they contain the honesty
commitments (grammatical-not-empirical framing, the pretraining confound,
pre-registration discipline) that the code is built to enforce.

## Status

- **All six experiments (E1–E6) are implemented** — each with harness code,
  clean-room and/or rich (frontier) modes, a frozen pre-registration (`prereg/`),
  an approach doc (`docs/`), an executable demonstration notebook (`notebooks/`),
  and a committed exemplary run (`results/exemplary/`). See
  [`docs/README.md`](docs/README.md) for the index and
  [`docs/supplemental_reading.md`](docs/supplemental_reading.md) for the
  consolidated bibliography.
- **Four domain-agnostic libraries have been extracted** into standalone
  Apache-2.0 packages (`reprolog`, `frozenprereg`, `emcomkit`, `agentharness`)
  and consumed via backward-compatible re-export shims.
- **A Lean 4 formal verification layer (`formal/`) is underway** — zero-`sorry`,
  dependency-free proofs for **E3** and **E5** are implemented and checked in CI
  alongside `ruff` and `pytest --cov`.

### Experiments

- **E1 — Convention from use (Lewis signaling game).** The baseline
  (`plan/beetle-box.md` §4.1): from-scratch PyTorch agents learn a shared
  convention over an *invented* (non-natural-language) symbol channel, with
  feedback ablation, structured grid referents (topographic similarity), and
  mid-run agent turnover (testing whether a convention outlives its founders).
  See [`docs/e1_signaling.md`](docs/e1_signaling.md).
- **E2 — The private diarist (§258).** A single agent names a private percept
  stream with self-invented terms under *no external correction*; the **memory
  toggle** (`full` / `windowed` / `none`) is the central manipulation. A full
  diary manufactures "same again" consistency (≈1.0) that absent memory cannot
  (≈0.0) — posing §258's dilemma as a number without settling whether a private
  diary is an independent check or a longer private impression. Clean-room +
  rich modes. See [`docs/e2_diarist.md`](docs/e2_diarist.md).
- **E3 — The beetle-box (§293; centerpiece).** Built as a framework for
  exploration: **three** game designs (`private_referent` discrimination,
  `sensation_matching`, `public_referent_aux`) × **four** box conditions
  (`shared` / `divergent` / `empty` / `noise`), in both **clean-room**
  (from-scratch neural) and **rich** (frontier Anthropic-API, in-context) modes.
  The box is wired as a real input so "the beetle cancels out" is an *earnable*
  result, not an assumption (§3.3). See [`docs/e3_design.md`](docs/e3_design.md).
- **E4 — Quus / rule-following (Kripke).** Two layers. *Behavioral:* seeded
  students trained only on below-bend examples (where `plus` and `quus` agree)
  extrapolate above the bend — converging toward `plus` under a `scalar`
  encoding (shared inductive prior resolving the underdetermination) or diverging
  under `onehot`. *Mechanistic:* a from-scratch transformer **groks** modular
  addition, then its Fourier circuit is read out and compared across seeds —
  which need not learn the same algorithm. The payload is the gap between
  behavioral underdetermination and mechanistic (non-)determinacy. See
  [`docs/e4_quus.md`](docs/e4_quus.md).
- **E5 — Forms of life / grounding (capstone).** The same signaling game run
  *ungrounded* (symbols are pure labels) vs. *grounded* (the receiver acts;
  payoffs carry per-referent stakes). Grounding changes the language's
  character: it becomes **selective** — encoding only the payoff-relevant
  distinction (selectivity gap 1.0, lexicon 4/16) where bare identification
  encodes full identity (gap 0.0, lexicon 15/16) — evidence the form of life is
  load-bearing. See [`docs/e5_forms_of_life.md`](docs/e5_forms_of_life.md).
- **E6 — The reflexive layer (finale).** The meta-example of `plan/beetle-box.md`
  §1 made into a condition: two frontier agents coordinate, then are turned to
  examine whether they share meaning; we measure whether self-examination
  *changes coordination* (control-subtracted, seed-averaged behavioral delta)
  rather than scoring transcripts. Its frozen pre-registration is the strictest
  in the project: reflection transcripts are never admissible evidence. See
  [`docs/e6_reflexive.md`](docs/e6_reflexive.md).

## Formal verification (Lean 4)

Because Wittgenstein's claims are **grammatical (structural/logical)** rather
than empirical (`plan/beetle-box.md` §3.1), Beetle-Box pairs its empirical
experiments with a machine-checked **formal layer** in [`formal/`](formal/)
(pure Lean 4, zero external dependencies, verified in CI via `lake build`).

### Objectives & guardrails

1. **Separate structural necessity from empirical contingency.** Prove what is
   *mathematically forced* by an experiment's game protocol (capacity bounds,
   symmetry, quotient structure) so that any remaining gap observed in PyTorch or
   frontier-LLM runs can be cleanly attributed to optimization dynamics,
   architecture, or pretraining priors.
2. **Turn leak checks into proved architectural invariants.** Empirical ablations
   (such as E3's `channel_ablation` / `drop_message` check after PR #6) verify a
   specific run; Lean proofs establish that the *protocol itself* cannot leak
   under *any* policy.
3. **Keep the honesty commitment intact.** Lean theorems prove properties of the
   **formal game definitions** — never a verdict on Wittgenstein or on whether
   neural networks or LLMs "understand." Training dynamics and stochastic LLM
   behavior remain strictly in the empirical Python layer.

### Current proofs (zero `sorry`s, verified via `#print axioms`)

| Module | Theorems | Structural invariant proved |
|---|---|---|
| [`formal/BeetleBox/E3.lean`](formal/BeetleBox/E3.lean) | `no_leak_drop_message`, `empty_box_at_chance`, `earnable_cancellation_achievable`, `beetle_drops_out_transfer` | Dropping the public symbol or emptying the sender's box forces exact chance (`1/K`); injective boxes achieve `K/K` when `K ≤ V`; `shared` and `divergent` injective boxes admit the exact same set of achievable hit counts (beetle-drop-out symmetry). |
| [`formal/BeetleBox/E5.lean`](formal/BeetleBox/E5.lean) | `grounded_optimal_iff_separates_relevant`, `ungrounded_optimal_iff_injective`, `grounded_minimal_lexicon_exists`, `minimal_grounded_collapses_irrelevant`, `no_ungrounded_optimal_on_minimal_lexicon` | Grounded optimality holds iff the sender separates `attr₀`; ungrounded optimality holds iff the sender is injective on all `A × B` referents; any minimal-lexicon (`Fin A`) grounded-optimal code is forced to be completely invariant to the irrelevant/stakes attribute `b`, while no ungrounded-optimal code exists on `Fin A` for `B ≥ 2`. |

### Planned formalization goals

- **E4 (quus & mechanistic non-determinacy):** Formalize finite-sample
  underdetermination above the bend, and prove on $\mathbb{Z}/p\mathbb{Z}$ that
  *disjoint* non-empty Fourier frequency subsets compute the exact same
  modular-addition classifier ("The Clock and the Pizza").
- **E2 (private diarist metric & relabeling invariants):** Formalize the
  consistency/purity trade-off (showing why neither metric alone captures a
  rule) and latent-type permutation invariance of the ungrounded diary trace.

See [`formal/README.md`](formal/README.md) for the full theorem catalog and
details.

## Install

Requires [`uv`](https://docs.astral.sh/uv/) and Python ≥ 3.11. To build or check
the Lean 4 proofs locally, also install [`elan`](https://github.com/leanprover/elan)
(`brew install elan-init && elan-init -y --default-toolchain stable` on macOS).

```bash
uv sync --extra dev            # library + test tooling
uv sync --extra notebooks      # add the demonstration-notebook tooling
```

## Running experiments

Every experiment writes reproducible logs to `results/<config_hash>/seed<seed>/`
and is scored separately against its frozen pre-registration under `prereg/`.
All runners are Hydra apps and support `--multirun` (`-m`) sweeps.

**E1 (signaling baseline):**

```bash
uv run python experiments/e1_signaling/run.py seed=0
uv run python -m beetlebox.analysis.e1 results/<config_hash>/seed0
```

Manipulations (`feedback` on/off, channel bandwidth `V`/`L`, `env=grid`,
`experiment=e1_turnover`) are Hydra overrides.

**E2 (private diarist):**

```bash
uv run python experiments/e2_diarist/run.py -m diarist=full,windowed,none
uv run python -m beetlebox.analysis.e2 results/<config_hash>/seed0
```

**E3 (beetle-box):**

```bash
# clean-room condition sweep (centerpiece game)
uv run python experiments/e3_beetle_box/run.py -m box=shared,divergent,empty,noise
# score a sweep against the frozen pre-registration (one dir per condition)
uv run python -m beetlebox.analysis.e3 results/<hashA>/seed0 results/<hashB>/seed0 ...
# rich mode (frontier agents; costs API calls — keep small)
uv run python experiments/e3_beetle_box/run.py mode=rich box=shared rich.num_rounds=10
```

**E4 (quus — behavioral):**

```bash
uv run python experiments/e4_quus/run.py -m quus=scalar,onehot
uv run python -m beetlebox.analysis.e4 results/<config_hash>/seed0
```

*(The heavier E4 mechanistic grokking sub-stack lives in `beetlebox.mech`; see
[`docs/e4_quus.md`](docs/e4_quus.md).)*

**E5 (forms of life / grounding):**

```bash
uv run python experiments/e5_forms_of_life/run.py -m experiment=e5_grounded,e5_ungrounded
uv run python -m beetlebox.analysis.e5 results/<config_hash>/seed0
```

**E6 (reflexive layer — rich mode only, costs API calls):**

```bash
uv run python experiments/e6_reflexive/run.py -m intervention=reflect,control
uv run python -m beetlebox.analysis.e6 --reflect results/<r>/seed0 --control results/<c>/seed0
```

## Development, testing & CI

```bash
uv run pytest --cov            # full suite with the coverage gate (fail_under=90; ~96%)
uv run ruff check              # lint
(cd formal && lake build)      # check Lean 4 formal proofs
# verify a demonstration notebook executes end-to-end:
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/e1_signaling.ipynb
```

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs
`ruff check`, `pytest --cov`, and `cd formal && lake build` on pull requests and
pushes to `main`.

All code is held to a documentation + test standard (module/public-API docstrings,
inline *why* comments, unit tests for every public behavior, and the coverage gate);
see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Repository layout

```
.github/workflows/  CI (ruff, pytest --cov, Lean 4 lake build) + Claude PR workflows
configs/            declarative experiment + condition configs (Hydra)
docs/               per-experiment approach docs + consolidated bibliography
prereg/             pre-registered hypotheses & scoring thresholds (frozen, versioned)
src/beetlebox/
  config.py         dataclass config schema (config_hash delegated to reprolog)
  seeding.py        -> reprolog (re-export shim)
  harness/          experiment-specific run managers (built on agentharness)
  agents/           from-scratch neural sender/receiver; Agent/ApiAgent -> agentharness
  memory/           -> agentharness (re-export shim)
  channels/         -> emcomkit (re-export shim)
  envs/             experiment envs (percept/grounded/quus); SignalingEnv -> emcomkit
  runlog/           -> reprolog (re-export shim)
  analysis/         scoring; metrics -> emcomkit, prereg -> frozenprereg
  mech/             mechanistic sub-stack (E4 grokking transformer)
experiments/        one Hydra entrypoint per experiment (E1–E6)
formal/             Lean 4 machine-checked protocol invariants (E3, E5)
notebooks/          executable demonstration notebooks (E1–E6)
results/            run outputs (gitignored), plus committed results/exemplary/
```

## Extracted libraries

Four domain-agnostic components have been extracted into standalone, Apache-2.0,
PyPI-ready libraries; Beetle-Box now consumes them (pinned to their `v0.1.0`
GitHub tags via `[tool.uv.sources]` until they are published to PyPI). Each
attributes Beetle-Box as its origin.

| Library | What it provides |
|---|---|
| [reprolog](https://github.com/stevejohnson15/reprolog) | Reproducible run logging: deterministic seeding, config-hash run keys, append-only JSONL event/manifest logs. |
| [frozenprereg](https://github.com/stevejohnson15/frozenprereg) | Pre-registration + frozen scoring: load versioned criteria that must be fixed before a run. |
| [emcomkit](https://github.com/stevejohnson15/emcomkit) | Emergent-communication toolkit: invented symbol channels, referent generators, compositionality metrics, transcript formatters. |
| [agentharness](https://github.com/stevejohnson15/agentharness) | Multi-agent harness: framework-free `Agent`/`ChoiceAgent`, toggleable memory, a backend registry with an Anthropic frontier backend, and a generic run loop. |

Existing `beetlebox.*` import paths continue to work: the extracted modules are
thin re-export shims over the libraries.

## License & attribution

Beetle-Box is licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE)
and [`NOTICE`](NOTICE). It permits full reuse and requires only proper
attribution.

Several components (the multi-agent harness, the emergent-communication toolkit,
the pre-registration/scoring framework, and the reproducible run-logging layer)
have been extracted into **standalone open-source libraries** — see
[Extracted libraries](#extracted-libraries) above. Each remains Apache-2.0 and
attributes Beetle-Box as its origin.

Every source file carries an `SPDX-License-Identifier: Apache-2.0` header; please
keep these headers on new files. See [`CONTRIBUTING.md`](CONTRIBUTING.md).
