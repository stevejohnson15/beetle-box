-- SPDX-License-Identifier: Apache-2.0
-- Copyright (c) 2026 Beetle-Box contributors
/-!
# E5 Formal Invariants — Forms of Life / Grounding

Formalizes the payoff-quotient structure of E5 (`src/beetlebox/envs/grounded.py`,
`src/beetlebox/analysis/e5.py`):

Each referent is a grid cell `(a, b) : Fin A × Fin B` where:
- `a : Fin A` is the **payoff-relevant** attribute (determines the correct action),
- `b : Fin B` is the **irrelevant-to-the-action** attribute (sets positive stakes
  `stake b = b.val + 1`),
- `groundedPayoff (a, b) act = +(stake b)` if `act = a` else `-(stake b)`.

Main theorems:
1. **`grounded_optimal_iff_separates_relevant`**: A sender code admits an optimal
   grounded receiver *iff* it separates distinct relevant attributes (i.e.,
   `relevant_recoverability = 1`).
2. **`ungrounded_optimal_iff_injective`**: A sender code admits a 100%-accurate
   ungrounded identification receiver *iff* it is injective on all `A × B`
   referents.
3. **`grounded_minimal_lexicon_exists`**: Grounded optimality is achievable with
   a lexicon of size `A` (e.g. `4` instead of `16`).
4. **`minimal_grounded_collapses_irrelevant`**: *Every* grounded-optimal code
   over a minimal lexicon `Fin A` must be completely invariant to the irrelevant
   attribute `b` (`∀ a b₁ b₂, S (a, b₁) = S (a, b₂)`). Thus when `B ≥ 2`,
   `irrelevant_recoverability = 0` and `selectivity_gap = 1` are mathematically
   forced.
5. **`no_ungrounded_optimal_on_minimal_lexicon`**: When `A ≥ 1` and `B ≥ 2`, no
   ungrounded-optimal code exists over `Fin A`.
-/

namespace BeetleBox.E5

/-- Grid referent: `(relevant_attribute, stakes_attribute)`. -/
abbrev Referent (A B : Nat) := Fin A × Fin B

/-- Per-referent stake (strictly positive), matching `1 + attr₁` in `grounded.py`. -/
def stake {B : Nat} (b : Fin B) : Nat := b.val + 1

theorem stake_pos {B : Nat} (b : Fin B) : 0 < stake b := Nat.succ_pos b.val

/-- Grounded world payoff: `+stake` for the correct action, `-stake` otherwise. -/
def groundedPayoff {A B : Nat} (r : Referent A B) (act : Fin A) : Int :=
  if act = r.1 then (stake r.2 : Int) else -(stake r.2 : Int)

theorem groundedPayoff_eq_max_iff {A B : Nat} (r : Referent A B) (act : Fin A) :
    groundedPayoff r act = (stake r.2 : Int) ↔ act = r.1 := by
  unfold groundedPayoff
  split
  · rename_i h
    exact ⟨fun _ => h, fun _ => rfl⟩
  · rename_i h
    constructor
    · intro heq
      have hpos : (0 : Int) < (stake r.2 : Int) := by unfold stake; omega
      omega
    · intro heq
      exact absurd heq h

/-- A `(sender, receiver)` pair is grounded-optimal when it achieves maximal
    payoff on every referent. -/
def IsGroundedOptimal {A B : Nat} {Msg : Type}
    (S : Referent A B → Msg) (R : Msg → Fin A) : Prop :=
  ∀ r, groundedPayoff r (R (S r)) = (stake r.2 : Int)

/-- A sender mapping separates the payoff-relevant attribute (`relevant_recoverability = 1`). -/
def SeparatesRelevant {A B : Nat} {Msg : Type} (S : Referent A B → Msg) : Prop :=
  ∀ r₁ r₂, S r₁ = S r₂ → r₁.1 = r₂.1

/-- Search a finite domain `Fin n` for an index mapped to `m`. -/
def findFin {Msg : Type} [DecidableEq Msg] :
    {n : Nat} → (Fin n → Msg) → Msg → Option (Fin n)
  | 0, _, _ => none
  | _ + 1, f, m =>
      if f 0 = m then some 0
      else (findFin (fun i => f i.succ) m).map Fin.succ

theorem findFin_some_eq {Msg : Type} [DecidableEq Msg]
    {n : Nat} {f : Fin n → Msg} {m : Msg} {i : Fin n}
    (h : findFin f m = some i) : f i = m := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
      simp only [findFin] at h
      split at h
      · rename_i h0
        cases h
        exact h0
      · cases hrec : findFin (fun j : Fin n => f j.succ) m with
        | none => simp [hrec] at h
        | some j =>
            simp [hrec] at h
            cases h
            exact ih hrec

theorem findFin_isSome_of_image {Msg : Type} [DecidableEq Msg]
    {n : Nat} (f : Fin n → Msg) (i : Fin n) :
    ∃ j : Fin n, findFin f (f i) = some j := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
      refine Fin.cases ?_ ?_ i
      · exact ⟨0, by simp [findFin]⟩
      · intro i'
        by_cases h0 : f 0 = f i'.succ
        · exact ⟨0, by simp [findFin, h0]⟩
        · obtain ⟨j, hj⟩ := ih (fun k : Fin n => f k.succ) i'
          exact ⟨j.succ, by simp [findFin, h0, hj]⟩

/-- Search a finite grid `Fin A × Fin B` for a referent mapped to `m`. -/
def findGrid {Msg : Type} [DecidableEq Msg] {A B : Nat}
    (S : Referent A B → Msg) (m : Msg) : Option (Referent A B) :=
  match findFin (fun (a : Fin A) => (findFin (fun (b : Fin B) => S (a, b)) m).isSome) true with
  | none => none
  | some a =>
      match findFin (fun (b : Fin B) => S (a, b)) m with
      | none => none
      | some b => some (a, b)

theorem findGrid_some_eq {Msg : Type} [DecidableEq Msg] {A B : Nat}
    {S : Referent A B → Msg} {m : Msg} {r : Referent A B}
    (h : findGrid S m = some r) : S r = m := by
  unfold findGrid at h
  cases ha : findFin (fun a : Fin A => (findFin (fun b : Fin B => S (a, b)) m).isSome) true with
  | none => simp [ha] at h
  | some a =>
      simp only [ha] at h
      cases hb : findFin (fun b : Fin B => S (a, b)) m with
      | none => simp [hb] at h
      | some b =>
          simp only [hb, Option.some.injEq] at h
          cases h
          exact findFin_some_eq hb

theorem findGrid_of_image {Msg : Type} [DecidableEq Msg] {A B : Nat}
    (S : Referent A B → Msg) (r : Referent A B) :
    ∃ r' : Referent A B, findGrid S (S r) = some r' := by
  obtain ⟨b', hb'⟩ := findFin_isSome_of_image (fun b : Fin B => S (r.1, b)) r.2
  have ha_true : (findFin (fun b : Fin B => S (r.1, b)) (S r)).isSome = true := by
    simp [hb']
  let p : Fin A → Bool := fun a => (findFin (fun b : Fin B => S (a, b)) (S r)).isSome
  obtain ⟨a', ha'⟩ := findFin_isSome_of_image p r.1
  have ha'_eq : findFin p true = some a' := by
    simpa [p, ha_true] using ha'
  have hp_a' : p a' = true := findFin_some_eq ha'_eq
  cases hb2 : findFin (fun b : Fin B => S (a', b)) (S r) with
  | none => simp [p, hb2] at hp_a'
  | some b2 =>
      refine ⟨(a', b2), ?_⟩
      unfold findGrid
      simp [p, ha'_eq, hb2]

/-- **Theorem 1 (Grounded optimality ↔ relevant separation).**
    There exists a grounded-optimal receiver for sender `S` if and only if `S`
    separates referents with distinct payoff-relevant attributes. -/
theorem grounded_optimal_iff_separates_relevant {A B : Nat} {Msg : Type} [DecidableEq Msg]
    (hA : 0 < A) (S : Referent A B → Msg) :
    (∃ R : Msg → Fin A, IsGroundedOptimal S R) ↔ SeparatesRelevant S := by
  constructor
  · rintro ⟨R, hopt⟩ r₁ r₂ heq
    have h1 : R (S r₁) = r₁.1 := (groundedPayoff_eq_max_iff r₁ (R (S r₁))).mp (hopt r₁)
    have h2 : R (S r₂) = r₂.1 := (groundedPayoff_eq_max_iff r₂ (R (S r₂))).mp (hopt r₂)
    rw [← h1, heq, h2]
  · intro hsep
    let a0 : Fin A := ⟨0, hA⟩
    let R : Msg → Fin A := fun m =>
      match findGrid S m with
      | some r => r.1
      | none => a0
    refine ⟨R, ?_⟩
    intro r
    rw [groundedPayoff_eq_max_iff]
    obtain ⟨r', hr'⟩ := findGrid_of_image S r
    have hSr' : S r' = S r := findGrid_some_eq hr'
    simp only [R, hr']
    exact hsep r' r hSr'

/-- **Theorem 2 (Ungrounded optimality ↔ injectivity).**
    In bare referent identification (ungrounded E1/E5), a 100%-accurate receiver
    exists if and only if `S` assigns a unique message to every referent. -/
theorem ungrounded_optimal_iff_injective {A B : Nat} {Msg : Type} [DecidableEq Msg]
    (hA : 0 < A) (hB : 0 < B) (S : Referent A B → Msg) :
    (∃ R : Msg → Referent A B, ∀ r, R (S r) = r) ↔ Function.Injective S := by
  constructor
  · rintro ⟨R, hR⟩ r₁ r₂ heq
    have h1 := hR r₁
    have h2 := hR r₂
    rw [← h1, heq, h2]
  · intro hinj
    let r0 : Referent A B := (⟨0, hA⟩, ⟨0, hB⟩)
    let R : Msg → Referent A B := fun m =>
      match findGrid S m with
      | some r => r
      | none => r0
    refine ⟨R, ?_⟩
    intro r
    obtain ⟨r', hr'⟩ := findGrid_of_image S r
    have hSr' : S r' = S r := findGrid_some_eq hr'
    simp only [R, hr']
    exact hinj hSr'

/-- **Theorem 3 (Minimal grounded lexicon).**
    Grounded optimality is achievable using only `A` distinct messages (`Fin A`). -/
theorem grounded_minimal_lexicon_exists {A B : Nat} :
    ∃ (S : Referent A B → Fin A) (R : Fin A → Fin A), IsGroundedOptimal S R := by
  refine ⟨fun r => r.1, id, ?_⟩
  intro r
  simp [groundedPayoff]

/-! ### Finite pigeonhole helper (zero external dependencies) -/

/-- Swap two values in `Fin n` so a function maps `0` to `0` while staying injective. -/
private def swapZero {n : Nat} (y : Fin (n + 1)) (z : Fin (n + 1)) : Fin (n + 1) :=
  if z = 0 then y else if z = y then 0 else z

private theorem swapZero_involutive {n : Nat} (y z : Fin (n + 1)) :
    swapZero y (swapZero y z) = z := by
  unfold swapZero
  by_cases hy : y = 0
  · subst hy
    by_cases hz : z = 0 <;> simp [hz]
  · by_cases hz0 : z = 0
    · subst hz0; simp [hy]
    · by_cases hzy : z = y
      · subst hzy; simp [hy]
      · simp [hz0, hzy]

private theorem swapZero_injective {n : Nat} (y : Fin (n + 1)) :
    Function.Injective (swapZero y) := by
  intro a b h
  have := congrArg (swapZero y) h
  simpa [swapZero_involutive] using this

/-- Every injective function `Fin n → Fin n` is surjective (finite pigeonhole). -/
theorem fin_injective_surjective :
    {n : Nat} → {f : Fin n → Fin n} → Function.Injective f → Function.Surjective f
  | 0, _, _, y => Fin.elim0 y
  | n + 1, f, hinj, y => by
      let g : Fin (n + 1) → Fin (n + 1) := fun x => swapZero (f 0) (f x)
      have hginj : Function.Injective g := (swapZero_injective (f 0)).comp hinj
      have hg0 : g 0 = 0 := by simp [g, swapZero]
      have hgnz : ∀ i : Fin n, g i.succ ≠ 0 := by
        intro i h
        exact Fin.succ_ne_zero i (hginj (h.trans hg0.symm))
      let g' : Fin n → Fin n := fun i => (g i.succ).pred (hgnz i)
      have hg'inj : Function.Injective g' := by
        intro i j hij
        have hpred : g i.succ = g j.succ := by
          have := congrArg Fin.succ hij
          simpa [g', Fin.succ_pred] using this
        exact Fin.succ_inj.mp (hginj hpred)
      let y' := swapZero (f 0) y
      by_cases hy' : y' = 0
      · refine ⟨0, ?_⟩
        have hswap : swapZero (f 0) (f 0) = y' := by rw [hy']; simp [swapZero]
        exact swapZero_injective (f 0) hswap
      · obtain ⟨i, hi⟩ := fin_injective_surjective hg'inj (y'.pred hy')
        refine ⟨i.succ, ?_⟩
        have hgi : g i.succ = y' := by
          have := congrArg Fin.succ hi
          simpa [g', Fin.succ_pred] using this
        exact swapZero_injective (f 0) hgi

/-- **Theorem 4 (Forced irrelevant-attribute collapse).**
    For *any* grounded-optimal sender `S : Fin A × Fin B → Fin A` using a
    minimal lexicon of size `A`, `S` must assign the **exact same message** to
    referents that differ only in the irrelevant/stakes attribute `b`.
    Consequently, whenever `B ≥ 2`, every referent shares its message with
    another referent of a different `attr₁` value (`irrelevant_recoverability = 0`,
    `selectivity_gap = 1`). -/
theorem minimal_grounded_collapses_irrelevant {A B : Nat}
    (S : Referent A B → Fin A) (R : Fin A → Fin A)
    (hopt : IsGroundedOptimal S R) :
    ∀ (a : Fin A) (b₁ b₂ : Fin B), S (a, b₁) = S (a, b₂) := by
  have hsep : SeparatesRelevant S := by
    intro r₁ r₂ heq
    have h1 : R (S r₁) = r₁.1 := (groundedPayoff_eq_max_iff r₁ (R (S r₁))).mp (hopt r₁)
    have h2 : R (S r₂) = r₂.1 := (groundedPayoff_eq_max_iff r₂ (R (S r₂))).mp (hopt r₂)
    rw [← h1, heq, h2]
  intro a b₁ b₂
  let f : Fin A → Fin A := fun x => S (x, b₂)
  have hfinj : Function.Injective f := fun x₁ x₂ h => hsep (x₁, b₂) (x₂, b₂) h
  obtain ⟨a', ha'⟩ := fin_injective_surjective hfinj (S (a, b₁))
  change S (a', b₂) = S (a, b₁) at ha'
  have ha_eq : a' = a := hsep (a', b₂) (a, b₁) ha'
  subst ha_eq
  exact ha'.symm

/-- **Theorem 5 (Ungrounded requires a strictly larger lexicon).**
    Whenever `A ≥ 1` and `B ≥ 2`, no sender over a minimal lexicon `Fin A` can
    support 100%-accurate ungrounded referent identification. -/
theorem no_ungrounded_optimal_on_minimal_lexicon {A B : Nat}
    (hA : 0 < A) (hB : 2 ≤ B)
    (S : Referent A B → Fin A) (R : Fin A → Referent A B) :
    ¬ (∀ r, R (S r) = r) := by
  intro hR
  let a0 : Fin A := ⟨0, hA⟩
  let b0 : Fin B := ⟨0, Nat.lt_of_lt_of_le (by omega) hB⟩
  let b1 : Fin B := ⟨1, Nat.lt_of_lt_of_le (by omega) hB⟩
  have hsep : SeparatesRelevant S := by
    intro r₁ r₂ heq
    have h1 := hR r₁
    have h2 := hR r₂
    have hr : r₁ = r₂ := by rw [← h1, heq, h2]
    exact congrArg Prod.fst hr
  let f : Fin A → Fin A := fun x => S (x, b1)
  have hfinj : Function.Injective f := fun x₁ x₂ h => hsep (x₁, b1) (x₂, b1) h
  obtain ⟨a', ha'⟩ := fin_injective_surjective hfinj (S (a0, b0))
  change S (a', b1) = S (a0, b0) at ha'
  have h1 := hR (a', b1)
  have h2 := hR (a0, b0)
  have heq_ref : (a', b1) = (a0, b0) := by rw [← h1, ha', h2]
  have hb : b1 = b0 := congrArg Prod.snd heq_ref
  have hval : (1 : Nat) = 0 := congrArg Fin.val hb
  omega

end BeetleBox.E5
