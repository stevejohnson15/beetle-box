<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Beetle-Box contributors
-->
# Formal Layer (Lean 4)

Machine-checked structural ("grammatical") invariants of the Beetle-Box
experiments, built in pure Lean 4 (no external library dependencies) so proofs
compile in seconds locally and in CI.

## Methodological role (`plan/beetle-box.md` §3.1)

These proofs do **not** prove or disprove Wittgenstein, nor do they model
PyTorch training dynamics or frontier LLMs. They formalize what is
**structurally forced by the game protocols themselves**, separating
protocol-level invariants from empirical effects of optimization or pretraining.

## What is proved

### `BeetleBox/E3.lean` — The Beetle-Box (§293)
Mirrors `src/beetlebox/boxes/__init__.py`, `e3_manager.py`, and `rich_e3.py`:

| Theorem | What it proves |
|---|---|
| `no_leak_drop_message` | With the public symbol dropped (`drop_message=true` / `message_zeroed`), *every* discrimination receiver scores exactly `1` hit out of `K` (chance `1/K`). Formalizes the PR #6 leak fix. |
| `empty_box_at_chance` | With an `empty` (constant) sender box, *every* `(sender, receiver)` pair scores exactly `1` out of `K`. |
| `earnable_cancellation_achievable` | Whenever `K ≤ V` and the sender box is injective (`shared` or `divergent`), a joint policy achieves `K/K` (100%). Formalizes earnable cancellation (§3.3). |
| `beetle_drops_out_transfer` | Every joint policy under `shared` has a counterpart under `divergent` with the *exact same* hit count (and vice versa). At the level of expressive policies, the private form of the beetle cancels out by symmetry. |

### `BeetleBox/E5.lean` — Forms of Life / Grounding
Mirrors `src/beetlebox/envs/grounded.py` and `src/beetlebox/analysis/e5.py`:

| Theorem | What it proves |
|---|---|
| `grounded_optimal_iff_separates_relevant` | A sender code admits an optimal grounded receiver *iff* it separates distinct payoff-relevant attributes (`relevant_recoverability = 1`). |
| `ungrounded_optimal_iff_injective` | Bare referent identification admits a 100%-accurate receiver *iff* the sender code is injective on all `A × B` referents. |
| `grounded_minimal_lexicon_exists` | Grounded optimality is achievable with a lexicon of size `A` (e.g., `4` instead of `16`). |
| `minimal_grounded_collapses_irrelevant` | *Every* grounded-optimal code over a minimal lexicon `Fin A` must be completely invariant to the irrelevant/stakes attribute `b` (`irrelevant_recoverability = 0`, `selectivity_gap = 1` when `B ≥ 2`). |
| `no_ungrounded_optimal_on_minimal_lexicon` | When `A ≥ 1` and `B ≥ 2`, no ungrounded-optimal code exists over `Fin A`. |

## Building

Requires [`elan`](https://github.com/leanprover/elan) (Lean 4 toolchain manager):

```bash
cd formal && lake build
```
