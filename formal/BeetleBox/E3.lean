-- SPDX-License-Identifier: Apache-2.0
-- Copyright (c) 2026 Beetle-Box contributors
/-!
# E3 Formal Invariants — The Beetle-Box (§293)

Formalizes the structural properties of E3's `private_referent` discrimination
game (`src/beetlebox/boxes/__init__.py`, `src/beetlebox/harness/e3_manager.py`,
`src/beetlebox/harness/rich_e3.py`):

1. **`no_leak_drop_message`**: With the public symbol dropped (held constant),
   the target-independent discrimination receiver achieves *exact* chance
   accuracy (`1` hit out of `K`). This permanently proves the PR #6 leak fix at
   the protocol level.
2. **`empty_box_at_chance`**: When the sender's box is `empty` (constant across
   referents), any `(sender, receiver)` pair achieves *exact* chance (`1` out
   of `K`).
3. **`earnable_cancellation_achievable`**: When `K ≤ V` and the sender's box is
   injective (`shared` or `divergent`), a joint policy achieves `K` out of `K`
   (100% accuracy) — proving cancellation is *earnable* (`plan/beetle-box.md`
   §3.3).
4. **`beetle_drops_out_symmetry`**: For injective box encodings, the set of
   achievable hit counts under `shared` and `divergent` boxes is identical:
   every `(shared)` policy has a `(divergent)` counterpart with the exact same
   hits, and vice versa. At the level of expressive policies, the private form
   of the beetle literally cancels out by symmetry.
-/

namespace BeetleBox.E3

/-- Count how many indices `i : Fin n` satisfy a boolean predicate `p`. -/
def countTrue : {n : Nat} → (Fin n → Bool) → Nat
  | 0, _ => 0
  | _ + 1, p => (if p 0 then 1 else 0) + countTrue (fun i => p i.succ)

theorem countTrue_false : {n : Nat} → countTrue (fun (_ : Fin n) => false) = 0
  | 0 => rfl
  | n + 1 => by
      simp [countTrue, countTrue_false (n := n)]

theorem countTrue_true : {n : Nat} → countTrue (fun (_ : Fin n) => true) = n
  | 0 => rfl
  | n + 1 => by
      simp [countTrue, countTrue_true (n := n)]
      omega

theorem countTrue_congr {n : Nat} {p q : Fin n → Bool}
    (h : ∀ i, p i = q i) : countTrue p = countTrue q := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [countTrue, h 0]
      have h' : countTrue (fun i : Fin n => p i.succ) = countTrue (fun i : Fin n => q i.succ) :=
        ih (fun i => h i.succ)
      omega

/-- A constant guess `g : Fin K` matches *exactly one* referent out of `K`
    (exact chance accuracy `1 / K`). -/
theorem countTrue_eq_const {K : Nat} (g : Fin K) :
    countTrue (fun r : Fin K => decide (g = r)) = 1 := by
  induction K with
  | zero => exact Fin.elim0 g
  | succ n ih =>
      refine Fin.cases ?_ ?_ g
      · have hzero : (fun i : Fin n => decide ((0 : Fin (n + 1)) = i.succ)) = (fun _ => false) := by
          funext i
          simp [(Fin.succ_ne_zero i).symm]
        simp [countTrue, hzero, countTrue_false]
      · intro g'
        simp [countTrue, Fin.succ_ne_zero, ih g']

/-- Constructive search for a preimage of `b` under `f : Fin K → Box`. -/
def findPreimage {Box : Type} [DecidableEq Box] :
    {K : Nat} → (Fin K → Box) → Box → Option (Fin K)
  | 0, _, _ => none
  | _ + 1, f, b =>
      if f 0 = b then some 0
      else (findPreimage (fun i => f i.succ) b).map Fin.succ

theorem findPreimage_of_injective {Box : Type} [DecidableEq Box]
    {K : Nat} {f : Fin K → Box} (hinj : Function.Injective f) (r : Fin K) :
    findPreimage f (f r) = some r := by
  induction K with
  | zero => exact Fin.elim0 r
  | succ n ih =>
      refine Fin.cases ?_ ?_ r
      · simp [findPreimage]
      · intro r'
        have hne : f 0 ≠ f r'.succ := fun h => absurd (hinj h) (Fin.succ_ne_zero r').symm
        have hinj' : Function.Injective (fun i : Fin n => f i.succ) := fun _ _ h =>
          Fin.succ_inj.mp (hinj h)
        simp [findPreimage, hne, ih hinj' r']

/-- A sender maps its private box signal to a public symbol in `Fin V`. -/
abbrev Sender (V : Nat) (Box : Type) := Box → Fin V

/-- A discrimination receiver maps the public symbol and its *target-independent*
    candidate box table `Fin K → Box` to a referent guess in `Fin K`. -/
abbrev Receiver (K V : Nat) (Box : Type) := Fin V → (Fin K → Box) → Fin K

/-- Exact number of referents (out of `K`) correctly decoded by `(S, R)`. -/
def hits {K V : Nat} {Box : Type}
    (boxS boxR : Fin K → Box) (S : Sender V Box) (R : Receiver K V Box) : Nat :=
  countTrue (fun r => decide (R (S (boxS r)) boxR = r))

/-- **Theorem 1 (No-leak / dropped message).**
    In the discrimination design, if the public message is replaced by any
    constant `m₀` (`drop_message = true` / `message_zeroed`), *every* receiver
    scores exactly `1` hit out of `K` (chance accuracy `1 / K`), regardless of
    what is in the receiver's box table `boxR`. -/
theorem no_leak_drop_message {K V : Nat} {Box : Type}
    (boxR : Fin K → Box) (R : Receiver K V Box) (m₀ : Fin V) :
    countTrue (fun r : Fin K => decide (R m₀ boxR = r)) = 1 :=
  countTrue_eq_const (R m₀ boxR)

/-- **Theorem 2 (Empty box at chance).**
    If the sender's box is `empty` (constant `b₀` for every referent), every
    `(sender, receiver)` pair scores exactly `1` hit out of `K` (chance `1 / K`). -/
theorem empty_box_at_chance {K V : Nat} {Box : Type}
    (b₀ : Box) (boxR : Fin K → Box) (S : Sender V Box) (R : Receiver K V Box) :
    hits (fun _ => b₀) boxR S R = 1 :=
  countTrue_eq_const (R (S b₀) boxR)

/-- **Theorem 3 (Earnable cancellation).**
    Whenever the channel has sufficient bandwidth (`K ≤ V`) and the sender's box
    is informative (`boxS` injective, i.e., `shared` or `divergent`), there
    exists a `(sender, receiver)` pair achieving `K` out of `K` hits (100%
    accuracy). Thus informative boxes can strictly beat the empty-box floor of
    `1` whenever `2 ≤ K ≤ V`. -/
theorem earnable_cancellation_achievable {K V : Nat} {Box : Type} [DecidableEq Box]
    (hK : 0 < K) (hKV : K ≤ V)
    (boxS boxR : Fin K → Box) (hinj : Function.Injective boxS) :
    ∃ (S : Sender V Box) (R : Receiver K V Box), hits boxS boxR S R = K := by
  let r0 : Fin K := ⟨0, hK⟩
  let m0 : Fin V := ⟨0, Nat.lt_of_lt_of_le hK hKV⟩
  let S : Sender V Box := fun b =>
    match findPreimage boxS b with
    | some r => ⟨r.val, Nat.lt_of_lt_of_le r.isLt hKV⟩
    | none => m0
  let R : Receiver K V Box := fun m _ =>
    if hm : m.val < K then ⟨m.val, hm⟩ else r0
  refine ⟨S, R, ?_⟩
  unfold hits
  have hpoint : ∀ r : Fin K, decide (R (S (boxS r)) boxR = r) = true := by
    intro r
    have hpre : findPreimage boxS (boxS r) = some r := findPreimage_of_injective hinj r
    have hr : r.val < K := r.isLt
    simp [S, R, hpre, hr]
  rw [countTrue_congr hpoint, countTrue_true]

/-- **Theorem 4 (Beetle-drop-out symmetry, `shared` ↔ `divergent`).**
    Given any injective sender box encoding `boxS₂`, any joint strategy
    `(S₁, R₁)` on `(boxS₁, boxR₁)` has an exact counterpart `(S₂, R₂)` on
    `(boxS₂, boxR₂)` achieving the **identical** hit count. Applying this in
    both directions proves that `shared` and `divergent` injective boxes have
    the exact same set of achievable coordination accuracies. -/
theorem beetle_drops_out_transfer {K V : Nat} {Box : Type} [DecidableEq Box]
    (hK : 0 < K)
    (boxS₁ boxR₁ boxS₂ boxR₂ : Fin K → Box)
    (hinj₂ : Function.Injective boxS₂)
    (S₁ : Sender V Box) (R₁ : Receiver K V Box) :
    ∃ (S₂ : Sender V Box) (R₂ : Receiver K V Box),
      hits boxS₂ boxR₂ S₂ R₂ = hits boxS₁ boxR₁ S₁ R₁ := by
  let r0 : Fin K := ⟨0, hK⟩
  let S₂ : Sender V Box := fun b =>
    match findPreimage boxS₂ b with
    | some r => S₁ (boxS₁ r)
    | none => S₁ (boxS₁ r0)
  let R₂ : Receiver K V Box := fun m _ => R₁ m boxR₁
  refine ⟨S₂, R₂, ?_⟩
  unfold hits
  apply countTrue_congr
  intro r
  have hpre : findPreimage boxS₂ (boxS₂ r) = some r := findPreimage_of_injective hinj₂ r
  simp [S₂, R₂, hpre]

end BeetleBox.E3
