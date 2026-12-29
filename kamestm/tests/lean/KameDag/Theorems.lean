import KameDag.Proof
/-!
# The theorems (nodes with any number of parents, in a tree that changes as it runs)

A person has to read `Model.lean`, `Spec.lean`, and the statements in this file.  What follows each `:=` is the
proof, which Lean checks.

All of them hold for every number of nodes `n`, number of threads `k`, type of values `α`, starting values `v`
and children `K`, for whatever the transactions write and however many there are, and for every order of
inserting and releasing and of the steps (`Run`).  **There are no hypotheses.**  One node may be inserted in any
number of places.  A tree that does not change is the case where every transaction has `ops = []`.

The `es` of `Run v K es s` is the list of the events so far.  Each is a pair of the thread and what it did, and
the latest comes first.
-/
namespace KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {v : Fin n → α} {K : Fin n → Fin n → Bool}

/-- **Theorem 1 (no update, insertion or release is lost or done twice).**
At any time, every node `a` has exactly one current packet.  Its value and its children are the result of running
the commits that have succeeded so far one at a time, each once, in order. -/
theorem state_eq_replay {es : List (Fin k × Event n α)} {s : State n k α} (h : Run v K es s)
    (a : Fin n) : ∃ q, Latest s.mem a q ∧ (∀ q', Latest s.mem a q' → q' = q) ∧
      q.val = (replay ⟨v, K⟩ es).val a ∧ q.kid = (replay ⟨v, K⟩ es).kid a := by
  obtain ⟨g, hm, _⟩ := run_inv h
  obtain ⟨q, h1, h2, h3⟩ := hm.world a
  exact ⟨q, h1, fun q' h => h.det h1, h2, h3⟩

/-- Keeps a statement about snapshots along a whole run. -/
theorem run_hist {es : List (Fin k × Event n α)} {s : State n k α} (h : Run v K es s) (t : Fin k) :
    Hist (replay ⟨v, K⟩) t es s.mem (s.pc t) := by
  induction h with
  | init => trivial
  | @step es s t' e s' hr hs ih =>
    obtain ⟨g, hm, hp⟩ := run_inv hr
    obtain ⟨ch, pc', h, hpc⟩ := hs
    obtain ⟨g', h1, _, h3⟩ := step_ok hm (hp t') ch _ _ _ h
    rw [hpc]
    by_cases ht : t = t'
    · subst ht; rw [upd_same]
      refine (step_hist hm (hp t) (fun hn => ⟨g', ?_⟩) ih h).1
      cases e with
      | commit tx => exact absurd rfl (hn tx)
      | _ => exact h1
    · rw [upd_ne _ _ ht]; exact ih.other ht (hp t) (h3 t ht)

/-- **Theorem 2 (a snapshot is consistent).**
Suppose that thread `t` got the snapshot `q` for the transaction `tx`.  Then there is one moment (the end of
`before`), after `t` started this transaction, at which `q` shows the world: the values, and also which node is
where. -/
theorem snapshot_eq_replay {es : List (Fin k × Event n α)} {s : State n k α} {t : Fin k} {tx q}
    (h : Run v K ((t, .snapshot tx q) :: es) s) :
    ∃ after before, es = after ++ before ∧ (∀ tx', (t, .start tx') ∉ after) ∧ Shows (replay ⟨v, K⟩ before) tx q := by
  cases h with
  | step hr hs =>
    obtain ⟨g, hm, hp⟩ := run_inv hr
    obtain ⟨ch, pc', h, _⟩ := hs
    obtain ⟨g', h1, _⟩ := step_ok hm (hp t) ch _ _ _ h
    exact (step_hist hm (hp t) (fun _ => ⟨g', h1⟩) (run_hist hr t) h).2 _ _ rfl

theorem run_tx {es : List (Fin k × Event n α)} {s : State n k α} (h : Run v K es s) (t : Fin k)
    (tx : Tx n α) (ht : (s.pc t).tx = some tx) : ∃ after before, es = after ++ (t, .start tx) :: before ∧
      ∀ tx', (t, .start tx') ∉ after ∧ (t, .commit tx') ∉ after := by
  induction h generalizing tx with
  | init => cases ht
  | @step es s t' e s' hr hs ih =>
    obtain ⟨ch, pc', h, hpc⟩ := hs
    rw [hpc] at ht
    have keep : (s.pc t).tx = some tx → (∀ tx', (t, .commit tx') ≠ (t', e) ∧ (t, .start tx') ≠ (t', e)) →
        ∃ after before, (t', e) :: es = after ++ (t, .start tx) :: before ∧
          ∀ tx', (t, .start tx') ∉ after ∧ (t, .commit tx') ∉ after := fun h he => by
      obtain ⟨after, before, rfl, h'⟩ := ih tx h
      exact ⟨_ :: after, before, rfl, fun tx' =>
        ⟨fun hin => (List.mem_cons.mp hin).elim (he tx').2 (h' tx').1,
         fun hin => (List.mem_cons.mp hin).elim (he tx').1 (h' tx').2⟩⟩
    by_cases hte : t = t'
    · subst hte; rw [upd_same] at ht
      rcases step_tx h with ⟨tx', rfl, h'⟩ | ⟨tx', h1, h2, h3, h4⟩
      · rw [ht] at h'; cases h'; exact ⟨[], es, rfl, by simp⟩
      · have : tx' = tx := by
          rcases h2 with h2 | h2 <;> rw [ht] at h2 <;> cases h2; rfl
        subst this
        refine keep h1 fun tx' => ⟨fun h => ?_, fun h => h3 tx' (Prod.mk.inj h).2.symm⟩
        have := (h4 tx' (Prod.mk.inj h).2.symm).2; rw [ht] at this; cases this
    · rw [upd_ne _ _ hte] at ht
      exact keep ht fun tx' => ⟨fun h => hte (Prod.mk.inj h).1, fun h => hte (Prod.mk.inj h).1⟩

/-- **Theorem 3 (at most one commit for each transaction started).**
If thread `t` committed `tx`, then `tx` is the transaction that `t` started last, and `t` has committed nothing
else since then. -/
theorem commit_started {es : List (Fin k × Event n α)} {s : State n k α} {t : Fin k} {tx}
    (h : Run v K ((t, .commit tx) :: es) s) : ∃ after before, es = after ++ (t, .start tx) :: before ∧
      ∀ tx', (t, .start tx') ∉ after ∧ (t, .commit tx') ∉ after := by
  cases h with
  | step hr hs =>
    obtain ⟨ch, pc', h, _⟩ := hs
    refine run_tx hr t tx ?_
    rcases step_tx h with ⟨_, h, _⟩ | ⟨tx', h1, _, _, h2⟩
    · cases h
    · rw [(h2 tx rfl).1]; exact h1

/-- **Theorem 4 (null is not used).**  No thread ever stops because it used an empty slot. -/
theorem never_crashed {es : List (Fin k × Event n α)} {s : State n k α} (h : Run v K es s)
    (t : Fin k) : s.pc t ≠ .crashed := fun hc => by
  obtain ⟨_, _, hp⟩ := run_inv h
  have := hp t
  rw [hc] at this; exact this

/-- **Theorem 5 (no thread gets stuck).**  Every thread can take a next step without waiting for another.
(This only says that there is always a step to take, not that a commit succeeds some day.) -/
theorem can_step {es : List (Fin k × Event n α)} {s : State n k α} (h : Run v K es s) (t : Fin k)
    (hi : s.pc t ≠ .idle) : ∃ e s', Step s t e s' := by
  suffices ∃ ch r, step s.mem (s.pc t) ch = some r by
    obtain ⟨ch, ⟨m', pc', e⟩, h⟩ := this
    exact ⟨e, ⟨m', upd s.pc t pc'⟩, ch, pc', h, rfl⟩
  have hc := never_crashed h t
  generalize s.pc t = pc at hi hc ⊢
  cases pc with
  | idle => exact absurd rfl hi
  | crashed => exact absurd rfl hc
  | snapshot tx => refine ⟨.ok, ?_⟩; simp only [step]; split <;> (try split) <;> exact ⟨_, rfl⟩
  | disturbed tx F outer => refine ⟨.ok, ?_⟩; simp only [step]; split <;> exact ⟨_, rfl⟩
  | commit tx old next goal => cases tx <;> cases goal <;> exact ⟨.fail, _, rfl⟩
  | unbundle why es me => refine ⟨.fail, ?_⟩; simp only [step]; split <;> exact ⟨_, rfl⟩
  | _ => exact ⟨.fail, _, rfl⟩

theorem step_commit {m m' : Mem n α} {g : Ghost n k} {t : Fin k} {pc pc' : Pc n α} {ch x f ops} (hp : PcInv t m g pc)
    (h : step m pc ch = some (m', pc', .commit (.tree x f ops))) : ∃ old next, CommitInv m g (.tree x f ops) old next .done ∧ Latest m x old := by
  have hcom : ∀ {tx y next goal}, some (committed m tx y next goal) = some (m', pc', .commit (.tree x f ops)) → goal = .done ∧ tx = .tree x f ops := by
    intro tx y next goal h
    cases goal <;> cases h; exact ⟨rfl, rfl⟩
  cases pc with
  | commit tx old next goal =>
    cases tx <;> cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first
      | (cases h; done)
      | (obtain ⟨h1, h2⟩ := hcom h; cases h1; done)
      | (rename_i h3 h4; cases (hcom h).2; exact ⟨_, _, hp, h4 ▸ .own h3⟩)
  | check why up es todo =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | (cases h; done) | (rename_i h1; exact absurd (Prod.mk.inj (Prod.mk.inj (Option.some.inj h)).2).2 (tx_arrive.2.2 _))
  | unbundle why es me =>
    obtain ⟨h1, h2, _, _, h3, h4⟩ := hp
    cases why with
    | commit tx old next goal =>
      cases tx <;> cases es <;> cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
        first
        | (cases h; done)
        | (obtain ⟨rfl, h6⟩ := hcom h
           cases h6
           have h5 := (h3.2 ‹m.link me.node = me.wrap›).1
           rw [h2, show me.pkt = old from h4] at h5
           exact ⟨_, _, h1, h5⟩)
    | _ => cases es <;> cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> (cases h; done)
  | _ =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | (cases h; done) | exact absurd (Prod.mk.inj (Prod.mk.inj (Option.some.inj h)).2).2 (tx_bundled.2.2 _)

/-- **Theorem 77 (what a transaction that commits has read is right).**  The code of a `Transaction` reads its own packets
now and then, chooses by what it reads, and may end with an exception (`Act.write`).  Suppose that it did not, and that
it commits.  Then its choices are right for the world at the commit, with the changes of its own up to there.  This
includes the nodes that it has inserted online, which are not in its `Snapshot`. -/
theorem code_ran {es : List (Fin k × Event n α)} {s : State n k α} {t : Fin k} {x f ops}
    (h : Run v K ((t, .commit (.tree x f ops)) :: es) s) : Ran x ops ((replay ⟨v, K⟩ es).start x f) := by
  cases h with
  | step hr hs =>
    obtain ⟨g, hm, hp⟩ := run_inv hr
    obtain ⟨ch, pc', h, _⟩ := hs
    obtain ⟨old, next, ⟨hs, R, A, hsh, _, hcl⟩, hq⟩ := step_commit (hp t) h
    exact hsh.ran _ (fits_start hm hq hs.1 hsh (hcl.now hq))

end KameDag

/-! Only the standard axioms of Lean are used (`sorryAx` here would mean a hole in the proof). -/
#print axioms KameDag.state_eq_replay
#print axioms KameDag.snapshot_eq_replay
#print axioms KameDag.commit_started
#print axioms KameDag.never_crashed
#print axioms KameDag.can_step
#print axioms KameDag.code_ran
