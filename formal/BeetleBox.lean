-- SPDX-License-Identifier: Apache-2.0
-- Copyright (c) 2026 Beetle-Box contributors

import BeetleBox.E3
import BeetleBox.E5

/-!
# Beetle-Box Formal Layer (Lean 4)

Machine-checked structural ("grammatical") invariants of the Beetle-Box
experiments. Consistent with `plan/beetle-box.md` §3.1, these theorems prove
properties of the **formal game definitions** — separating what is
mathematically forced by the protocol from what is an empirical property of
optimization or pretraining.

Modules:
- `BeetleBox.E3`: No-leak (dropped-message), empty-box chance bound, earnable
  cancellation, and `shared` ↔ `divergent` beetle-drop-out symmetry.
- `BeetleBox.E5`: Grounded payoff-quotient optimality, ungrounded injectivity,
  and forced irrelevant-attribute collapse under a minimal grounded lexicon.
-/
