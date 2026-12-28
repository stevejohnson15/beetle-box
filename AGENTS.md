<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Beetle-Box contributors
-->
# AGENTS.md — Beetle-Box Project Guide

Beetle-Box operationalizes Ludwig Wittgenstein's arguments on private language,
meaning-as-use, rule-following, and forms of life using from-scratch PyTorch
models, frontier LLM agents, and Lean 4 formal proofs.

Read `plan/beetle-box.md` (§§1–3) and `CONTRIBUTING.md` before making
substantive changes to experiment designs, analysis, or prose claims.

---

## 1. Non-Negotiable Honesty Guardrails

These invariants are core to the repository; do not violate or soften them:

- **Grammatical, not empirical.** No experiment or Lean proof "proves" or
  "disproves" Wittgenstein, nor settles whether models "understand" or "have"
  inner states. Keep code comments, docstrings, and prose strictly operational.
- **Pre-register first; freeze scoring.** Hypotheses, conditions, and scoring
  thresholds live in version-controlled `prereg/eN_<name>.yaml`. Modules in
  `src/beetlebox/analysis/` must load only frozen prereg criteria — never inline
  or invent thresholds in analysis code or notebooks.
- **No post-hoc over-reading of logs.** Coordination, rule-following, and term
  identity are defined in advance. In E6, reflection transcripts are **never**
  admissible evidence — only control-subtracted, seed-averaged behavioral deltas
  count.
- **Earnable cancellation (E3).** Private box signals must remain genuinely
  wired so they *could* affect agent outputs; never bake "the beetle drops out"
  into the architecture.
- **Clean-room vs. rich mode** is a configuration axis, not a code fork. Never
  present a rich-mode (pretrained LLM) result as a clean-room finding.
- **Strict reproducibility.** Every run is seeded and keyed by
  `config_hash` + `seed` (`config_hash` excludes `seed`, `output_dir`, and
  `device`).

---

## 2. Repository Architecture

```text
configs/            Hydra experiment & condition YAMLs
prereg/             Frozen, versioned pre-registrations (e1..e6)
experiments/        Hydra entrypoints (`experiments/eN_<name>/run.py`)
src/beetlebox/      Core Python package (must stay Hydra-independent)
  config.py         Plain dataclass config schemas (`config_hash` via reprolog)
  harness/          Experiment run managers (E1–E6, clean-room + rich)
  agents/           From-scratch neural agents + API agent shims
  boxes/            E3 beetle-box mappings (shared/divergent/empty/noise)
  envs/             Experiment environments (percept, grounded, quus, signaling)
  mech/             E4 mechanistic grokking transformer & Fourier circuit tools
  analysis/         Frozen-prereg scoring & metrics (e1..e6)
  {seeding,memory,channels,runlog,secrets}.py  Re-export shims
formal/             Lean 4 (v4.37.1) zero-dependency protocol invariants
docs/               Per-experiment approach docs + bibliography (`docs/README.md`)
notebooks/          Small, CPU-only executable demo notebooks (`e1..e6`)
results/            Transient runs gitignored; `results/exemplary/` committed
tests/              pytest unit test suite
```

### Key Architectural Boundaries

- **Hydra confinement:** `src/beetlebox/` must remain completely free of
  `hydra` / `omegaconf` imports; consume plain dataclasses from
  `beetlebox.config`. Hydra belongs only in `experiments/*/run.py` and
  `configs/`.
- **Extracted OSS libraries & shims:** Four domain-agnostic components live in
  standalone Apache-2.0 repos (`reprolog`, `frozenprereg`, `emcomkit`,
  `agentharness`), pinned to release tags in `[tool.uv.sources]` inside
  `pyproject.toml`. Thin re-export shims in `src/beetlebox/` preserve legacy
  import paths and `__all__` exports (including internal helpers still covered
  by tests). Check whether a change belongs in `beetlebox` or upstream, and
  keep shims backward-compatible.
- **Formal layer (`formal/`):** Pure Lean 4 (`leanprover/lean4:v4.37.1`) with
  zero external dependencies. Proofs formalize *structural game-protocol
  invariants* (e.g., no-leak bounds, symmetry, quotient structure) — not
  PyTorch optimization dynamics or stochastic LLM behavior. All theorems must
  compile with **zero `sorry`s** and be verified with `#print axioms`.

---

## 3. Common Commands

Environment requires `uv` and Python >= 3.11 (plus `elan` for Lean 4):

```bash
# Install dependencies
uv sync --extra dev
uv sync --extra notebooks          # for Jupyter / nbconvert

# Lint, test, and verify proofs (matches .github/workflows/ci.yml)
uv run ruff check
uv run pytest --cov                # branch coverage gate: fail_under=90 (~96% today)
(cd formal && lake build)          # add $HOME/.elan/bin to PATH if needed

# Verify a demonstration notebook executes top-to-bottom with 0 errors
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<nb>.ipynb

# Run an experiment (Hydra overrides & -m multirun supported)
uv run python experiments/e1_signaling/run.py seed=0
uv run python -m beetlebox.analysis.e1 results/<config_hash>/seed0
```

CI (`.github/workflows/ci.yml`) runs `uv run ruff check`, `uv run pytest --cov`,
and `cd formal && lake build` on self-hosted runners. Always run all three
before considering a change complete (when touching relevant areas).

---

## 4. Coding, Testing & Documentation Standards

- **SPDX license headers (mandatory on every new file):**
  - Python / YAML / TOML:
    ```python
    # SPDX-License-Identifier: Apache-2.0
    # Copyright (c) 2026 Beetle-Box contributors
    ```
  - Markdown:
    ```markdown
    <!--
    SPDX-License-Identifier: Apache-2.0
    Copyright (c) 2026 Beetle-Box contributors
    -->
    ```
  - Lean 4:
    ```lean
    -- SPDX-License-Identifier: Apache-2.0
    -- Copyright (c) 2026 Beetle-Box contributors
    ```
- **Ruff rules:** `line-length = 100`, target `py311`, lint sets
  `E, F, I, W, UP, B` (`notebooks/` and `results/` excluded).
- **Docstrings & comments:**
  - Module docstring on every module explaining its role in the harness.
  - Docstrings on every public class and function (state args/returns/raises
    when non-obvious).
  - Inline comments explain *why*, especially for honesty/no-leak invariants.
- **Testing & coverage:**
  - Test every public behavior: happy path, error/guard paths, and determinism
    from `seed`.
  - Keep `uv run pytest --cov` passing (`fail_under = 90`, branch coverage);
    never lower the threshold and remove dead code instead of leaving it
    untested.
  - Isolate external API wrappers via dependency injection/mocking (see
    `tests/test_api_model.py`, `tests/test_rich_e3.py`). Only thin live-API
    lines may use `# pragma: no cover`.
- **Three-part experiment documentation (`docs/README.md`):** Every experiment
  ships (1) `docs/eN_<name>.md`, (2) a fast, CPU-only executable
  `notebooks/eN_<name>.ipynb`, and (3) a curated `results/exemplary/eN_<name>/`
  write-up, cross-linked to one another. Keep `README.md`, `docs/`, and
  `formal/README.md` in sync when adding experiments or theorems.

---

## 5. Secrets & Paid API Guardrails

- **Never read, print, log, or commit secrets.** `anthropic.key`, `*.key`,
  `*.pem`, and `.env` are gitignored; credentials are loaded through
  `beetlebox.secrets` (re-exported from `agentharness`).
- **Do not trigger live frontier-API calls automatically.** Rich-mode runs
  (`mode=rich` in E2–E4, and all of E6) incur Anthropic API charges. Use mocked
  unit tests during development; only run live rich-mode experiments when the
  user explicitly asks, and keep round counts small.
