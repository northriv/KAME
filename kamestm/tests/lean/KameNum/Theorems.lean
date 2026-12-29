import KameNum.Again
import KameLive.Theorems
/-!
# The theorems: no cycle, whatever is inserted at the same time

A person has to read `Model.lean`, and the statements of the theorems here.  To the right of `:=` is the proof, which
Lean checks.

They hold for any number of nodes `n` and of threads `k`, any type `β` of payloads, and any order of the steps (`Run`).
In 69 to 71:

* `h0`: at the start, each child has a larger number than its parent.  Nodes are made without children, so that this is
  so in every program
* `hc`: each commit writes what the C++ does with the numbers (`AllCareful`).  A `SingleTransaction` always does: that
  is theorem 72.  For all others it follows from what `insert()` and the other calls do: that is theorem 78

Theorem 79 is 71 without these two.
-/
namespace KameNum
open KameDag KameLive

variable {n k : Nat} {β : Type} [DecidableEq β] {v : Fin n → Cell β} {K : Fin n → Fin n → Bool}

omit [DecidableEq β] in
/-- **Theorem 69 (a number never decreases).**  `before` is the events up to some moment, and `after` is those since. -/
theorem number_grows {after before : List (Fin k × Event n (Cell β))} (hc : AllCareful ⟨v, K⟩ (after ++ before)) (a : Fin n) :
    (replay ⟨v, K⟩ before).num a ≤ (replay ⟨v, K⟩ (after ++ before)).num a := grow a hc

/-- **Theorem 70 (a child has a larger number than its parent).**  At any time, if `c` is on the list in the current
packet `q` of `p`, the number in the current packet `r` of `c` is larger than that in `q`. -/
theorem child_larger {es : List (Fin k × Event n (Cell β))} {s : State n k (Cell β)} (h : Run v K es s)
    (h0 : Ordered ⟨v, K⟩) (hc : AllCareful ⟨v, K⟩ es) {p c : Fin n} {q r} (hq : Latest s.mem p q) (hr : Latest s.mem c r)
    (hpc : q.kid c = true) : q.val.num < r.val.num := by
  obtain ⟨q', _, h1, h2, h3⟩ := state_eq_replay h p
  obtain ⟨r', _, h4, h5, _⟩ := state_eq_replay h c
  rw [h1 q hq, h2, h4 r hr, h5]
  exact ordered h0 hc p c (by rw [← h3, ← h1 q hq]; exact hpc)

omit [DecidableEq β] in
/-- **Theorem 71 (no cycle).**  At any time, no way down from a child leads back to its parent.  This is one of the
hypotheses of the theorems of `KameLive`. -/
theorem no_cycle {es : List (Fin k × Event n (Cell β))} (h0 : Ordered ⟨v, K⟩) (hc : AllCareful ⟨v, K⟩ es) :
    Acyclic (replay ⟨v, K⟩ es) := fun a c h hb =>
  absurd (ordered h0 hc a c h) (Nat.not_lt.mpr ((ordered h0 hc).below hb))

/-- **Theorem 72 (a value written by a `SingleTransaction` does no harm).** -/
theorem single_careful {w₀ : World n (Cell β)} {es : List (Fin k × Event n (Cell β))} (x : Fin n) (g : β → β) :
    Careful w₀ es (.single x (payload g)) := by
  have : ((replay w₀ es).apply (.single x (payload g))).num = (replay w₀ es).num := by
    funext a
    show (upd (replay w₀ es).val x _ a).num = _
    by_cases h : a = x
    · subst h; rw [upd_same]; rfl
    · rw [upd_ne _ _ h]; rfl
  unfold Careful
  rw [this]; exact .start

/-- In 65c8632df `commit()` compared the payloads, and wrote the number of the snapshot.  It is not a `Part`. -/
theorem old_commit (v : β) (g : β → β) : ¬ ∃ f : Part (Cell β), (∀ now old, f.same now old = decide (now.val = old.val)) ∧
    ∀ now old, f.write now old = ⟨old.num, g old.val⟩ := fun ⟨f, h1, h2⟩ => by
  have := f.ok ⟨0, v⟩ ⟨1, v⟩ (by rw [h1]; simp)
  rw [h2, h2] at this; exact absurd (congrArg Cell.num this) (by simp)

section
omit [DecidableEq β]
variable {w : World n (Cell β)} {kids : Fin n → List (Fin n)}

/-- **Theorem 73 (`raiseNumber()` meets the parent if and only if there would be a cycle).**  `insert()` of `c` into `p`, if
nothing is changed by others meanwhile: `w` is the world as the transaction sees it, and `kids` its lists.  When it meets the
parent (`.found`), `insert()` throws.  (It also throws if `c` is on the list of `p` already, which is not in here.)
1. If the number of `c` is the larger one, `p` is not `c`, nor below it.  There is no need to look.
2. Otherwise `raiseNumber()` ends: it goes no deeper than there are nodes.
3. It meets `p` if and only if `p` is `c` itself or below it.
4. If it does not, the number of `c` is larger than that of `p` afterwards, which is as before, and the numbers are in
order everywhere. -/
theorem insert_right (hw : Ordered w) (hk : ∀ a b, b ∈ kids a ↔ w.kid a b = true) (p c : Fin n) :
    (w.num p < w.num c → ¬ w.below c p) ∧
    raise kids p (n + 1) (w.num p) c w.num ≠ .deep ∧
    (raise kids p (n + 1) (w.num p) c w.num = .found ↔ w.below c p) ∧
    ∀ N', raise kids p (n + 1) (w.num p) c w.num = .ok N' →
      N' p = w.num p ∧ N' p < N' c ∧ ∀ a b, w.kid a b = true → N' a < N' b := by
  have hd : raise kids p (n + 1) (w.num p) c w.num ≠ .deep :=
    raise_deep (N₀ := w.num) (fun a b h => hw a b ((hk a b).mp h)) larger_lt
  have hok : ∀ N', raise kids p (n + 1) (w.num p) c w.num = .ok N' →
      N' p = w.num p ∧ N' p < N' c ∧ ∀ a b, w.kid a b = true → N' a < N' b := fun N' h => by
    obtain ⟨h1, h2⟩ := raise_ok h
    exact ⟨h1.parent, h1.parent ▸ h2, fun a b hab => h1.keep a b ((hk a b).mpr hab) (hw a b hab)⟩
  refine ⟨fun h hb => absurd h (Nat.not_lt.mpr (hw.below hb)), hd,
    ⟨raise_found fun a b h => (hk a b).mp h, fun hb => ?_⟩, hok⟩
  cases hr : raise kids p (n + 1) (w.num p) c w.num with
  | found => rfl
  | deep => exact absurd hr hd
  | ok N' =>
    -- the numbers would be in order, with that of `c` above that of `p`, which is below it
    obtain ⟨_, h2, h3⟩ := hok N' hr
    let w' : World n (Cell β) := ⟨fun a => ⟨N' a, (w.val a).val⟩, w.kid⟩
    have hb' : w'.below c p := by
      obtain ⟨l, h4, h5⟩ := hb
      exact ⟨l, path_kid (w := w) (w' := w') rfl h4, h5⟩
    exact absurd h2 (Nat.not_lt.mpr (Ordered.below (w := w') h3 hb'))
end

omit [DecidableEq β] in
/-- **Theorem 76 (`raiseNumber()` comes to an end).**  Suppose that from some moment on nobody but the transactions
inside `t` changes the numbers of the nodes in `S`, those that `t` looks at.  Then `t` raises them a finite number of times,
however often it fails and tries again: from some step `i0` on, they stay as they are.  `hw`: a try only adds to the pairs
that it has inserted. -/
theorem raises_end {w : Nat → World n (Cell β)} {S : Fin n → Prop} {N : Nat → Fin n → Nat} {K : Nat}
    (hw : ∀ o a c, (w o).kid a c = true → (w (o + 1)).kid a c = true)
    (h : ∀ i, (∀ a, S a → N (i + 1) a = N i a) ∨ Inside w S N K i) : ∃ i0, ∀ i, i0 ≤ i → ∀ a, S a → N i a = N i0 a := by
  obtain ⟨B, hB⟩ := inside_bounded hw h
  obtain ⟨i0, h1⟩ := common (n := n) (P := fun a i => S a → ∀ j, i ≤ j → N j a = N i a) fun a => by
    by_cases ha : S a
    · obtain ⟨i1, h2⟩ := bounded_stops (f := fun i => N i a) (fun i => inside_grows h i a ha) fun i => hB i a ha
      exact ⟨i1, fun i hi _ j hj => (h2 j (Nat.le_trans hi hj)).trans (h2 i hi).symm⟩
    · exact ⟨0, fun _ _ ha' => absurd ha' ha⟩
  exact ⟨i0, fun i hi a ha => h1 a i0 (Nat.le_refl _) ha i hi⟩

/-! ## That the commits write what the C++ does with the numbers follows from the code -/

/-- **Theorem 78 (the hypothesis of 69 to 71 holds).**  In a run where the transactions are made of the calls `set`, `swap`,
`release`, `insert` and `raise` (`AllCoded`), each commit is `Careful`. -/
theorem coded_careful {es : List (Fin k × Event n (Cell β))} {s : State n k (Cell β)} (h : Run v K es s) (hc : AllCoded ⟨v, K⟩ es) :
    AllCareful ⟨v, K⟩ es := by
  induction h with
  | init => trivial
  | @step es s t e s' hr hs ih =>
    cases e with
    | commit tx =>
      refine ⟨?_, ih hc.2⟩
      rcases hc.1 with ⟨x, g, rfl⟩ | ⟨x, g, cs, rfl, h1⟩
      · exact single_careful x g
      · have h2 : Edit ⟨v, K⟩ es ((replay ⟨v, K⟩ es).start x (startCode g)).num ((replay ⟨v, K⟩ es).start x (startCode g)).kid := by
          rw [start_num]; exact .start
        exact calls_edit h2 (code_ran (.step hr hs)) h1
    | _ => exact ih hc

/-- **Theorem 79 (nobody ever makes a cycle).**  Nodes are made without children.  From there on, whatever is inserted and
released, in any number of threads at the same time, no way down from a child leads back to its parent. -/
theorem never_cycle {es : List (Fin k × Event n (Cell β))} {s : State n k (Cell β)} (h : Run v (fun _ _ => false) es s)
    (hc : AllCoded ⟨v, fun _ _ => false⟩ es) : Acyclic (replay ⟨v, fun _ _ => false⟩ es) :=
  no_cycle nofun (coded_careful h hc)

end KameNum

/-! Only the standard axioms of Lean are used (`sorryAx` here would mean a hole in the proof). -/
#print axioms KameNum.number_grows
#print axioms KameNum.child_larger
#print axioms KameNum.no_cycle
#print axioms KameNum.single_careful
#print axioms KameNum.insert_right
#print axioms KameNum.raises_end
#print axioms KameNum.coded_careful
#print axioms KameNum.never_cycle
