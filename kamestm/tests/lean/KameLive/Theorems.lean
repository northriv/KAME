import KameLive.Look
/-!
# The theorems: every transaction ends

A person has to read `hit`, `isMine`, `choose`, `collided` and `tick` in `Model.lean`, the words for the statements at
its end, and the statements of the theorems here.  To the right of `:=` is the proof, which Lean checks.

The other threads may have stopped anywhere, also inside `bundle()`, `unbundle()` or a commit.  As long as they do not
move, an attempt of the one that is left ends after a finite number of steps.  The number of nodes and of their
parents, the shape, the values, and the order of the steps before (`Run`) may be any.

Theorems 6 and 7 are about a thread that begins an attempt, and 8, 9 and 13 about one that is anywhere inside.  10 to
12 are about other threads that go on.  In 6 and 7:

* `L` is shared memory `s.mem` with the thread `t`, which is about to begin an attempt (`.snapshot tx`)
* there are three hypotheses: the shape has no cycle, `ord` lists every child, and `L.fresh`, the serial not used yet,
  is not that of any wrapper
* `next ord` is one step of the C++.  It is a function: there is only one way to go on.  `Reach` means that some of
  these steps lead there
-/
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {v : Fin n → α} {K : Fin n → Fin n → Bool}

/-- The shape has no cycle: going down from a child never leads back to the parent. -/
def Acyclic (w : World n α) : Prop := ∀ a c, w.kid a c = true → ¬ w.below c a

/-- **Theorem 6 (a thread alone always gets its `Snapshot`).** -/
theorem snapshot_ends {es : List (Fin k × Event n α)} {s : State n k α} {t : Fin k} {tx : Tx n α} (h : Run v K es s)
    {L : Live n α} (hmem : L.mem = s.mem) (hpc : L.pc = s.pc t) (ht : s.pc t = .snapshot tx)
    (hac : Acyclic (replay ⟨v, K⟩ es))
    {ord : Fin n → List (Fin n)} (hord : ∀ a c, (replay ⟨v, K⟩ es).kid a c = true → c ∈ ord a)
    (hser : ∀ a, L.ser a < L.fresh) :
    ∃ L1 L2 q, Reach ord L L1 ∧ next ord L1 = some (L2, .snapshot tx q) := by
  obtain ⟨g, hm, hp⟩ := run_inv h
  obtain ⟨rk, hrk⟩ := exists_rank hac
  have hS : Start t (replay ⟨v, K⟩ es) tx L := ⟨⟨g, hmem ▸ hm, by rw [hmem, hpc]; exact hp t⟩, hser, hpc.trans ht⟩
  obtain ⟨L1, h1, L2, q, h2, _⟩ := done_all hrk hord _ (Nat.le_refl _) hS
  exact ⟨L1, L2, q, h1, h2⟩

/-- **Theorem 7 (a thread alone always commits).**  Under the same hypotheses, a transaction that does not change the
shape succeeds in its commit after a finite number of steps. -/
theorem commit_ends {es : List (Fin k × Event n α)} {s : State n k α} {t : Fin k} {tx : Tx n α} (h : Run v K es s)
    {L : Live n α} (hmem : L.mem = s.mem) (hpc : L.pc = s.pc t) (ht : s.pc t = .snapshot tx) (hplain : Plain tx)
    (hac : Acyclic (replay ⟨v, K⟩ es))
    {ord : Fin n → List (Fin n)} (hord : ∀ a c, (replay ⟨v, K⟩ es).kid a c = true → c ∈ ord a)
    (hser : ∀ a, L.ser a < L.fresh) :
    ∃ L1 L2 q L3 L4, Reach ord L L1 ∧ next ord L1 = some (L2, .snapshot tx q) ∧
      Reach ord L2 L3 ∧ next ord L3 = some (L4, .commit tx) := by
  obtain ⟨g, hm, hp⟩ := run_inv h
  obtain ⟨rk, hrk⟩ := exists_rank hac
  have hS : Start t (replay ⟨v, K⟩ es) tx L := ⟨⟨g, hmem ▸ hm, by rw [hmem, hpc]; exact hp t⟩, hser, hpc.trans ht⟩
  obtain ⟨L1, h1, L2, q, h2, h3, h4⟩ := done_all hrk hord _ (Nat.le_refl _) hS
  have hb : ∃ nx, (begin tx q).1 = .commit tx q nx .done := by
    cases tx with
    | tree x f ops => have hplain : ops = [] := hplain; subst hplain; exact ⟨_, rfl⟩
    | single x f => exact ⟨_, rfl⟩
  obtain ⟨nx, hb⟩ := hb
  obtain ⟨L3, L4, h5, h6⟩ := commit_alone (ord := ord) ((hS.good.reach h1).next' h2 nofun) (h3.trans hb) h4.1
  exact ⟨L1, L2, q, L3, L4, h1, h2, h5, h6⟩

/-- Theorem 7 in terms of the `Run` of `KameDag` alone: from any state, the run can go on with `t` alone to the
commit. -/
theorem can_commit {es : List (Fin k × Event n α)} {s : State n k α} {t : Fin k} {tx : Tx n α} (h : Run v K es s)
    (ht : s.pc t = .snapshot tx) (hplain : Plain tx) (hac : Acyclic (replay ⟨v, K⟩ es)) :
    ∃ i j q s', Run v K ((t, .commit tx) :: (List.replicate j (t, .silent) ++ (t, .snapshot tx q) :: (List.replicate i (t, .silent) ++ es))) s' ∧
      ∀ t', t' ≠ t → s'.pc t' = s.pc t' := by
  obtain ⟨L1, L2, q, L3, L4, h1, h2, h3, h4⟩ := commit_ends h (L := { mem := s.mem, pc := s.pc t }) rfl rfl ht hplain hac
    (ord := fun _ => List.finRange n) (fun _ c _ => List.mem_finRange c) (fun _ => Nat.one_pos)
  obtain ⟨i, s1, r1, o1, e1⟩ := Of.reach (t := t) (s := s) ⟨rfl, rfl⟩ h h1
  obtain ⟨s2, r2, o2, e2⟩ := o1.next r1 h2
  obtain ⟨j, s3, r3, o3, e3⟩ := o2.reach r2 h3
  obtain ⟨s4, r4, _, e4⟩ := o3.next r3 h4
  exact ⟨i, j, q, s4, r4, fun t' ht => (e4 t' ht).trans ((e3 t' ht).trans ((e2 t' ht).trans (e1 t' ht)))⟩

/-! ## From the middle of an attempt

`s` may be any state that `k` threads have reached, in any order, with any of the steps that `KameDag` allows
(`LRun`).  Then all but `t` stop, and `t` goes on alone with the steps `next ord` of the C++.  Nothing has to be
assumed about the serials and `num_detached`; `LRun` settles them. -/

/-- **Theorem 8 (a thread alone gets its `Snapshot`, wherever it is on the way to it).**  `t` may be anywhere when the
other threads stop, such as in Phase 1 to 4 of `bundle()` or inside `unbundle()`. -/
theorem snapshot_ends_mid {es : List (Fin k × Event n α)} {s : All n k α} (h : LRun v K es s) {t : Fin k} {tx : Tx n α}
    (ht : Trying tx (s.th t).pc) (hac : Acyclic (replay ⟨v, K⟩ es))
    {ord : Fin n → List (Fin n)} (hord : ∀ a c, (replay ⟨v, K⟩ es).kid a c = true → c ∈ ord a) :
    ∃ L1 L2 q, Reach ord (s.at t) L1 ∧ next ord L1 = some (L2, .snapshot tx q) := by
  obtain ⟨rk, hrk⟩ := exists_rank hac
  obtain ⟨L1, h1, L2, q, h2, _⟩ := trying_gets hrk hord (lrun_inv h t) ht
  exact ⟨L1, L2, q, h1, h2⟩

/-- **Theorem 9 (an attempt of any transaction ends if the thread is alone, wherever it is).**  On the way to the
`Snapshot`, in `release()`, in an online insertion, or in the commit.  After `i` steps of the C++, `t` is `idle`.  It
does not say whether the commit succeeded, was lost, or there was an exception; theorem 13 does. -/
theorem any_ends_mid {es : List (Fin k × Event n α)} {s : All n k α} (h : LRun v K es s) (t : Fin k)
    (hac : Acyclic (replay ⟨v, K⟩ es)) {ord : Fin n → List (Fin n)} (hord : ∀ a c, (replay ⟨v, K⟩ es).kid a c = true → c ∈ ord a) :
    ∃ i, (run ord i (s.at t)).1.pc = .idle := by
  obtain ⟨rk, hrk⟩ := exists_rank hac
  exact all_stops hrk hord (lrun_inv h t)

/-- **Theorem 13 (any transaction that a thread alone repeats ends with a commit or an exception).**  It may have any
number of `release()`s and online insertions in any order.  From anywhere inside `tx`, and from `idle` too, repeating
`tx` with `loop` leads to the end of `tx` (`Over`) after a finite number of steps.  A step that loses, and leads to a
retry, is not an end (`Lost`).  It does not lose for ever.  There is an exception when it cannot go on because of what
the transaction does itself (`idle_why`).  A transaction that does not change the shape has none. -/
theorem again_ends {es : List (Fin k × Event n α)} {s : All n k α} (h : LRun v K es s) {t : Fin k} {tx : Tx n α}
    (ht : (s.th t).pc = .idle ∨ (s.th t).pc.tx = some tx) (hac : Acyclic (replay ⟨v, K⟩ es)) (hs : Sound (replay ⟨v, K⟩ es) tx)
    {ord : Fin n → List (Fin n)} (hord : ∀ a c, (replay ⟨v, K⟩ es).kid a c = true → c ∈ ord a) :
    ∃ i L1 e, loop ord tx (reps ord tx i (s.at t)) = some (L1, e) ∧ Over tx (reps ord tx i (s.at t)) (hand ord (reps ord tx i (s.at t))) e L1 := by
  obtain ⟨rk, hrk⟩ := exists_rank hac
  exact comes_reps (comes_over hrk hord hs (lrun_inv h t) ht)

/-! ## When the other threads go on

`H : History k v K` is a run of `k` threads that goes on for ever.  The other threads make any steps that `KameDag`
allows, at any time.  `t` moves again and again (`often`) and repeats `tx` as the C++ does (`H.Loops`).  The shape
never has a cycle (`hac`).  If `t` does not end, there can be only one reason: a node `a` that `t` looks at again and
again (`H.Sees`), and that other threads write to again and again (`H.Hits`).

In other words, if the others some day stop writing to the nodes that `t` keeps looking at, `t` ends.  They may write
to all other nodes for ever.  What the negotiation (the tags for priority) is for is to leave no such `a` when `t` is
the oldest. -/

section
variable {H : History k v K} {t : Fin k} {tx : Tx n α} {ord : Fin n → List (Fin n)} {i0 : Nat}

/-- **Theorem 10.**  If `t` never gets its `Snapshot`, there is a node that `t` looks at again and again, and that
other threads write to again and again. -/
theorem snapshot_or_fought (ht : Trying tx ((H.r i0).th t).pc) (hl : H.Loops ord t tx i0) (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t)
    (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hord : ∀ a c, c ∈ ord a)
    (never : ∀ i, i0 ≤ i → H.who i = t → ∀ q, H.ev i ≠ .snapshot tx q) :
    ∃ a, (∀ i, ∃ j, i ≤ j ∧ H.Sees ord t j a) ∧ ∀ i, ∃ j, i ≤ j ∧ H.Hits t j a := by
  refine Classical.byContradiction fun h => ?_
  obtain ⟨i, h1, h2, _, q, h3⟩ := hist_ends keep_snapshot often hl (fun i hi => by
    obtain ⟨rk, hrk⟩ := exists_rank (hac i)
    exact comes_snapshot hrk (fun a c _ => hord a c) (lrun_inv (hist_run i) t) (hist_trying ht never i hi)) h
  exact never i h1 h2 q h3

/-- **Theorem 11.**  If `tx` never ends, neither with a commit nor with an exception, there is a node that `t` looks
at again and again, and that other threads write to again and again.  `tx` may have `release()`s and online
insertions. -/
theorem ends_or_fought (ht : ((H.r i0).th t).pc = .idle ∨ ((H.r i0).th t).pc.tx = some tx) (hl : H.Loops ord t tx i0)
    (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t) (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hs : ∀ i, Sound (replay ⟨v, K⟩ (H.events i)) tx)
    (hord : ∀ a c, c ∈ ord a) (never : ¬ H.Ends t tx i0) :
    ∃ a, (∀ i, ∃ j, i ≤ j ∧ H.Sees ord t j a) ∧ ∀ i, ∃ j, i ≤ j ∧ H.Hits t j a := by
  exact Classical.byContradiction fun h => never (over_or_fought ht hl often (fun i => exists_rank (hac i)) (fun i _ => hs i) hord h)

/-- A transaction that does not change the shape ends only with a successful commit. -/
theorem plain_commits (hplain : Plain tx) (h : H.Ends t tx i0) : H.Commits t tx i0 := by
  obtain ⟨i, h1, h2, h3⟩ := h
  obtain ⟨m', hs⟩ := hist_mine h2
  refine ⟨i, h1, h2, ?_⟩
  rcases h3 with h3 | h3
  · exact h3
  · exact plain_over hplain (L := (H.r i).at t) (L1 := { (H.r (i + 1)).at t with mem := m' }) (lrun_busy (hist_run i) hplain t) hs (.inr h3)
end

/-- **Theorem 12 (in the long run, all of them end).**  `S` are the threads with a transaction `tx t` that has not
ended at step `i0`; some of these may change the shape.  `age t` is when it was started.  There is only one rule: if
all that are older than `t` have ended and `t` does not, the others some day give way (`Yields`).  Then every
transaction in `S` ends, with a commit or an exception, and those that do not change the shape always with a commit.
-/
theorem all_end {H : History k v K} {ord : Fin n → List (Fin n)} {i0 : Nat} {S : Fin k → Prop} {tx : Fin k → Tx n α} {age : Fin k → Nat}
    (hS : ∀ t, S t → ((H.r i0).th t).pc = .idle ∨ ((H.r i0).th t).pc.tx = some (tx t))
    (runs : ∀ t, S t → ¬ H.Ends t (tx t) i0 → H.Loops ord t (tx t) i0 ∧ ∀ i, ∃ j, i ≤ j ∧ H.who j = t)
    (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hs : ∀ t, S t → ∀ i, Sound (replay ⟨v, K⟩ (H.events i)) (tx t)) (hord : ∀ a c, c ∈ ord a)
    (rule : ∀ t, S t → ¬ H.Ends t (tx t) i0 → (∀ u, S u → age u < age t → H.Ends u (tx u) i0) → H.Yields ord t) :
    ∀ t, S t → H.Ends t (tx t) i0 ∧ (Plain (tx t) → H.Commits t (tx t) i0) := by
  have main : ∀ m t, age t < m → S t → H.Ends t (tx t) i0 := by
    intro m
    induction m with
    | zero => exact fun t h _ => absurd h (Nat.not_lt_zero _)
    | succ m ih =>
      intro t hm ht
      refine Classical.byContradiction fun hn => ?_
      obtain ⟨a, h1, h2⟩ := ends_or_fought (hS t ht) (runs t ht hn).1 (runs t ht hn).2 hac (hs t ht) hord hn
      obtain ⟨i, hi⟩ := rule t ht hn (fun u hu hl => ih u (Nat.lt_of_lt_of_le hl (Nat.le_of_lt_succ hm)) hu) a h1
      obtain ⟨j, hj, hh⟩ := h2 i
      exact hi j hj hh
  exact fun t ht => ⟨main _ t (Nat.lt_succ_self _) ht, fun hp => plain_commits hp (main _ t (Nat.lt_succ_self _) ht)⟩

/-! ## Code that looks before it changes anything

So far `tx` was the same at every try: only the values written could depend on what was read.  Here the code may look at
its `Snapshot` first, and then choose what to insert and release, or not to (`Code.looks`).  It must do the same
whenever its Snapshots show the same.

This is why it ends: once the others do not write any more to the nodes that `t` looks at, all its Snapshots show the
same.  So it chooses the same at every try from there on, and theorem 11 applies. -/

section
variable {H : History k v K} {t : Fin k} {ord : Fin n → List (Fin n)} {i0 : Nat}

/-- **Theorem 74 (theorem 11 for code that chooses).**  If `t` runs `code` from step `i0` on (`H.Runs`), and no
transaction of it ever ends, there is a node that `t` looks at again and again, and that other threads write to again
and again. -/
theorem looks_or_fought {code : Code n α} (hr : H.Runs ord t code i0) (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t)
    (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hs : H.Sane t i0) (hord : ∀ a c, c ∈ ord a) (never : ¬ H.Done t i0) :
    ∃ a, (∀ i, ∃ j, i ≤ j ∧ H.Sees ord t j a) ∧ ∀ i, ∃ j, i ≤ j ∧ H.Hits t j a :=
  Classical.byContradiction fun h => never (looks_ends hr often (fun i => exists_rank (hac i)) hs hord h)

/-- To repeat one transaction (`Loops`) is to run the code that always does this one. -/
theorem loops_run {tx : Tx n α} (ht : ((H.r i0).th t).pc = .idle ∨ ((H.r i0).th t).pc.tx = some tx) (hl : H.Loops ord t tx i0) : H.Runs ord t (.same tx) i0 :=
  fun i hi hw => ⟨fun hc => ⟨tx, hl i hi hw hc⟩, fun tx' q he => by
    obtain ⟨m', h1⟩ := hist_mine hw
    rw [he] at h1
    have h2 := (snapshot_from h1).1
    rcases hist_busy hl ht i hi with h3 | h3 <;> rw [h3] at h2 <;> cases h2; rfl⟩

/-- A transaction that does not change the shape ends only with a successful commit. -/
theorem plain_commits_at {tx : Tx n α} (hplain : Plain tx) {i} (h : H.EndsAt t tx i) : H.ev i = .commit tx := by
  obtain ⟨m', hs⟩ := hist_mine h.1
  exact plain_over hplain (L := (H.r i).at t) (L1 := { (H.r (i + 1)).at t with mem := m' }) (lrun_busy (hist_run i) hplain t) hs h.2
end

/-- **Theorem 75 (theorem 12 for code that chooses).**  `S` are the threads that run a transaction at step `i0`, and
`code t` is what `t` runs.  The rule is the same as in theorem 12.  Then each thread in `S` ends its transaction, with a
commit or an exception.  If that transaction does not change the shape, it is with a commit. -/
theorem all_codes_end {H : History k v K} {ord : Fin n → List (Fin n)} {i0 : Nat} {S : Fin k → Prop} {code : Fin k → Code n α} {age : Fin k → Nat}
    (runs : ∀ t, S t → ¬ H.Done t i0 → H.Runs ord t (code t) i0 ∧ ∀ i, ∃ j, i ≤ j ∧ H.who j = t)
    (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hs : ∀ t, S t → H.Sane t i0) (hord : ∀ a c, c ∈ ord a)
    (rule : ∀ t, S t → ¬ H.Done t i0 → (∀ u, S u → age u < age t → H.Done u i0) → H.Yields ord t) :
    ∀ t, S t → ∃ i tx, i0 ≤ i ∧ H.EndsAt t tx i ∧ (Plain tx → H.ev i = .commit tx) := by
  have main : ∀ m t, age t < m → S t → H.Done t i0 := by
    intro m
    induction m with
    | zero => exact fun t h _ => absurd h (Nat.not_lt_zero _)
    | succ m ih =>
      intro t hm ht
      refine Classical.byContradiction fun hn => ?_
      obtain ⟨a, h1, h2⟩ := looks_or_fought (runs t ht hn).1 (runs t ht hn).2 hac (hs t ht) hord hn
      obtain ⟨i, hi⟩ := rule t ht hn (fun u hu hl => ih u (Nat.lt_of_lt_of_le hl (Nat.le_of_lt_succ hm)) hu) a h1
      obtain ⟨j, hj, hh⟩ := h2 i
      exact hi j hj hh
  intro t ht
  obtain ⟨i, tx, h1, h2⟩ := main _ t (Nat.lt_succ_self _) ht
  exact ⟨i, tx, h1, h2, fun hp => plain_commits_at hp h2⟩

end KameLive

/-! Only the standard axioms of Lean are used.  (`sorryAx` would mean a hole in the proof.) -/
#print axioms KameLive.snapshot_ends
#print axioms KameLive.commit_ends
#print axioms KameLive.can_commit
#print axioms KameLive.snapshot_ends_mid
#print axioms KameLive.any_ends_mid
#print axioms KameLive.again_ends
#print axioms KameLive.snapshot_or_fought
#print axioms KameLive.ends_or_fought
#print axioms KameLive.plain_commits
#print axioms KameLive.all_end
#print axioms KameLive.looks_or_fought
#print axioms KameLive.loops_run
#print axioms KameLive.all_codes_end
