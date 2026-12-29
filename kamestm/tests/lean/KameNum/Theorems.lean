import KameNum.Settle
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
    (h : ∀ i, (∀ a, S a → N (i + 1) a = N i a) ∨ Inside w S N K i) : ∃ i0, ∀ i, i0 ≤ i → ∀ a, S a → N i a = N i0 a :=
  rises_end hw fun i => (h i).imp id Inside.rises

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

/-! ## Transactions inside a transaction (74 and 76 together) -/

section
variable {H : History k v K} {ord : Fin n → List (Fin n)} {i0 : Nat}

/-- **Theorem 80 (theorem 74 with the transactions that `insert()` runs inside).**  `t` runs `code` from step `i0` on, and
the threads in `G` do the transactions inside it (`Nests`).  If no transaction of `t` ever ends, there is a node that `t` or
a transaction inside it looks at again and again, and that threads outside write to again and again. -/
theorem nested_or_fought {t : Fin k} {G : Fin k → Prop} {x : Fin n} {code : Closure n β} (h : Nests H ord t G x code i0) (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t)
    (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hs : H.Sane t i0) (hord : ∀ a c, c ∈ ord a) (never : ¬ H.Done t i0) :
    ∃ a, (∀ i, ∃ j, i ≤ j ∧ Fam t G (H.who j) ∧ Touches ord ((H.r j).th (H.who j)).pc (H.ch j) a) ∧
      ∀ i, ∃ j, i ≤ j ∧ ¬ Fam t G (H.who j) ∧ Writes H j a := nests_end h often hac hs hord never

/-- **Theorem 81 (theorem 75 with the transactions that `insert()` runs inside).**  `S` are the threads that run a
transaction at step `i0`, and `G t` are those for the transactions inside that of `t`.  The rule is that of 75, for `t`
together with these: if all that are older than `t` have ended and `t` does not, the threads outside some day stop writing
to the nodes that `t` or a transaction inside it looks at again and again.  Then each thread in `S` ends its
transaction, with a commit or an exception.  If that transaction does not change the shape, it is with a commit. -/
theorem all_nested_end {S : Fin k → Prop} {G : Fin k → Fin k → Prop} {age : Fin k → Nat}
    (runs : ∀ t, S t → ¬ H.Done t i0 → (∀ i, ∃ j, i ≤ j ∧ H.who j = t) ∧
      (((∀ u, ¬ G t u) ∧ ∃ code, H.Runs ord t code i0) ∨ ∃ x code, Nests H ord t (G t) x code i0))
    (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hs : ∀ t, S t → H.Sane t i0) (hord : ∀ a c, c ∈ ord a)
    (rule : ∀ t, S t → ¬ H.Done t i0 → (∀ u, S u → age u < age t → H.Done u i0) →
      ∀ a, (∀ i, ∃ j, i ≤ j ∧ Fam t (G t) (H.who j) ∧ Touches ord ((H.r j).th (H.who j)).pc (H.ch j) a) →
        ∃ i, ∀ j, i ≤ j → ¬ Fam t (G t) (H.who j) → ¬ Writes H j a) :
    ∀ t, S t → ∃ i tx, i0 ≤ i ∧ H.EndsAt t tx i ∧ (Plain tx → H.ev i = .commit tx) := by
  have main : ∀ m t, age t < m → S t → H.Done t i0 := by
    intro m
    induction m with
    | zero => exact fun t h _ => absurd h (Nat.not_lt_zero _)
    | succ m ih =>
      intro t hm ht
      refine Classical.byContradiction fun hn => ?_
      have key : ∃ a, (∀ i, ∃ j, i ≤ j ∧ Fam t (G t) (H.who j) ∧ Touches ord ((H.r j).th (H.who j)).pc (H.ch j) a) ∧
          ∀ i, ∃ j, i ≤ j ∧ ¬ Fam t (G t) (H.who j) ∧ Writes H j a := by
        obtain ⟨often, ⟨hG, code, h⟩ | ⟨x, code, h⟩⟩ := runs t ht hn
        · obtain ⟨a, h1, h2⟩ := looks_or_fought h often hac (hs t ht) hord hn
          refine ⟨a, fun i => ?_, fun i => ?_⟩
          · obtain ⟨j, h3, h4, h5⟩ := h1 i; subst h4; exact ⟨j, h3, .inl rfl, .inl h5⟩
          · obtain ⟨j, h3, h4, h5⟩ := h2 i; exact ⟨j, h3, fun h => h.elim h4 (hG _), h5⟩
        · exact nests_end h often hac (hs t ht) hord hn
      obtain ⟨a, h1, h2⟩ := key
      obtain ⟨i, hi⟩ := rule t ht hn (fun u hu hl => ih u (Nat.lt_of_lt_of_le hl (Nat.le_of_lt_succ hm)) hu) a h1
      obtain ⟨j, hj, h3, h4⟩ := h2 i
      exact hi j hj h3 h4
  intro t ht
  obtain ⟨i, tx, h1, h2⟩ := main _ t (Nat.lt_succ_self _) ht
  exact ⟨i, tx, h1, h2, fun hp => plain_commits_at hp h2⟩
end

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
#print axioms KameNum.nested_or_fought
#print axioms KameNum.all_nested_end
