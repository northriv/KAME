import KameLive.Crowd
/-!
Proof (29): a transaction that does not change the shape has no exceptions.  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {t : Fin k}

/-! ## Where a transaction that does not change the shape can be -/

/-- On the way to a commit. -/
def Committing (tx : Tx n α) : Pc n α → Prop
  | .commit tx' _ _ goal => tx' = tx ∧ goal = .done
  | .climb why _ | .check why _ _ _ | .unbundle why _ _ => ∃ old nx, why = .commit tx old nx .done
  | _ => False
def Busy (tx : Tx n α) (pc : Pc n α) : Prop := Trying tx pc ∨ Committing tx pc

theorem busy_begin {tx : Tx n α} (hp : Plain tx) {q} : Busy tx (begin tx q).1 := by
  cases tx with
  | tree x f ops => have hp : ops = [] := hp; subst hp; exact .inr ⟨rfl, rfl⟩
  | single x f => exact .inr ⟨rfl, rfl⟩
theorem busy_giveUp {tx : Tx n α} {outer} (h : Caller.snap outer) : Busy tx (giveUp tx outer) := by
  cases outer with
  | snapshot => exact .inl rfl
  | online => exact h.elim
  | bundle F o => exact .inl ⟨rfl, h⟩
theorem busy_bundled {tx : Tx n α} (hp : Plain tx) {outer x wx q} (h : Caller.snap outer) : Busy tx (bundled tx outer x wx q).1 := by
  cases outer with
  | snapshot => exact busy_begin hp
  | online => exact h.elim
  | bundle F o => exact .inl ⟨rfl, h⟩
/-- `why`, the reason for the walk, is one of those allowed. -/
def BusyWhy (tx : Tx n α) (why : Why n α) : Prop := Why.snap tx why ∨ ∃ old nx, why = .commit tx old nx .done
theorem busy_why {tx : Tx n α} {why} : (∀ path, Busy tx (.climb why path) ↔ BusyWhy tx why) ∧ (∀ up es todo, Busy tx (.check why up es todo) ↔ BusyWhy tx why) ∧
    ∀ es me, Busy tx (.unbundle why es me) ↔ BusyWhy tx why := ⟨fun _ => .rfl, fun _ _ _ => .rfl, fun _ _ => .rfl⟩
theorem busy_again {tx : Tx n α} {why} (h : BusyWhy tx why) : Busy tx why.again := by
  rcases h with h | ⟨old, nx, rfl⟩
  · cases why with
    | snapshot | promote => cases h; exact .inl rfl
    | collect => exact .inl h
    | commit | online => exact h.elim
  · exact .inr ⟨rfl, rfl⟩
theorem busy_arrive {tx : Tx n α} (hp : Plain tx) {why es me} (h : BusyWhy tx why) : Busy tx (arrive why es me).1 ∨ ((arrive why es me).1 = .idle ∧ ∀ tx' q, (arrive why es me).2 ≠ .snapshot tx' q) := by
  rcases h with h | ⟨old, nx, rfl⟩
  · cases why with
    | snapshot tx' =>
      cases h; simp only [arrive]; split
      · exact .inl (busy_begin hp)
      · exact .inl (.inl rfl)
    | promote => exact .inl (.inl h)
    | collect => exact .inl (.inl h)
    | commit | online => exact h.elim
  · simp only [arrive]; split
    · exact .inl (.inr ⟨_, _, rfl⟩)
    · exact .inr ⟨rfl, nofun⟩

theorem step_busy {tx : Tx n α} (hp : Plain tx) {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) (hb : Busy tx pc) :
    Busy tx pc' ∨ (pc' = .idle ∧ ∀ tx' q, e ≠ .snapshot tx' q) ∨ pc' = .crashed := by
  have out : Busy tx pc → (Trying tx pc → False) → (Committing tx pc → False) → False := fun h h1 h2 => h.elim h1 h2
  cases pc with
  | idle | crashed | release | unload | gather | attach => exact (out hb id id).elim
  | snapshot tx' =>
    have hb : tx' = tx := hb.resolve_right id
    subst hb
    cases ch <;> simp only [step, reduceCtorEq] at h
    (repeat' split at h) <;> cases h <;> first | exact .inl (busy_begin hp) | exact .inl (.inl rfl) | exact .inl (.inl ⟨rfl, trivial⟩)
  | enter tx' outer x wx =>
    obtain ⟨rfl, ho⟩ : tx' = tx ∧ Caller.snap outer := hb.resolve_right id
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .inl (busy_bundled hp ho) | exact .inl (busy_giveUp ho) | exact .inl (.inl ⟨rfl, ho⟩)
  | collect tx' outer F =>
    obtain ⟨rfl, ho⟩ : tx' = tx ∧ Caller.snap outer := hb.resolve_right id
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> (try split) <;>
      first | exact .inl (busy_giveUp ho) | exact .inl (.inl ⟨rfl, ho⟩)
  | phase3 tx' outer F =>
    obtain ⟨rfl, ho⟩ : tx' = tx ∧ Caller.snap outer := hb.resolve_right id
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .inl (busy_bundled hp ho) | exact .inl (busy_giveUp ho) | exact .inl (.inl ⟨rfl, ho⟩)
  | disturbed tx' F outer =>
    obtain ⟨rfl, ho⟩ : tx' = tx ∧ Caller.snap outer := hb.resolve_right id
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .inl (busy_giveUp ho) | exact .inl (.inl ⟨rfl, ho⟩)
  | commit tx' old nx goal =>
    obtain ⟨rfl, rfl⟩ : tx' = tx ∧ goal = .done := hb.resolve_left id
    cases tx' <;> cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .inr (.inl ⟨rfl, nofun⟩) | exact .inl (.inr ⟨_, _, rfl⟩)
  | climb why path =>
    have hb := (busy_why.1 path).mp hb
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .inl (busy_again hb) | exact .inl hb
  | check why up es todo =>
    have hb := (busy_why.2.1 up es todo).mp hb
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .inl (busy_again hb) | exact .inl hb | exact (busy_arrive hp hb).imp id .inl | exact .inr (.inr rfl)
  | unbundle why es me =>
    have hb := (busy_why.2.2 es me).mp hb
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h
      · split at h
        · split at h <;> cases h
          · rename_i h'
            obtain ⟨s, rfl⟩ := follow_setSup h'
            refine .inl (?_ : BusyWhy tx _)
            rcases hb with hb | ⟨old, nx, rfl⟩
            · cases why <;> first | exact .inl hb | exact hb.elim
            · exact .inr ⟨_, _, rfl⟩
          · exact .inl (busy_again hb)
        · cases h
      · split at h
        · split at h
          · cases h
          · cases h; exact .inl (.inl (by rcases hb with hb | ⟨_, _, hb⟩ <;> first | exact hb | cases hb))
          · rcases hb with hb | ⟨_, _, hb⟩
            · exact hb.elim
            · cases hb; cases h; exact .inr (.inl ⟨rfl, nofun⟩)
          · rcases hb with hb | ⟨_, _, hb⟩
            · exact hb.elim
            · cases hb; cases h; exact .inl (.inr ⟨rfl, rfl⟩)
          · rcases hb with ⟨e1, e2⟩ | ⟨_, _, hb⟩
            · split at h <;> cases h <;> exact .inl (.inl ⟨e1, e2⟩)
            · cases hb
          · rcases hb with hb | ⟨_, _, hb⟩
            · exact hb.elim
            · cases hb
        · cases h
    · split at h <;> cases h
      · exact .inr (.inl ⟨rfl, nofun⟩)
      · exact .inl (busy_again hb)
    · cases why with
      | collect tx' outer F c wc =>
        simp only at h
        rcases hb with ⟨e1, e2⟩ | ⟨_, _, hb⟩
        · split at h <;> cases h; exact .inl (.inl ⟨e1, e2⟩)
        · cases hb
      | _ => cases h

theorem lrun_busy {v : Fin n → α} {K : Fin n → Fin n → Bool} {es : List (Fin k × Event n α)} {s : All n k α} (h : LRun v K es s) {tx : Tx n α} (hp : Plain tx) :
    ∀ t, (s.th t).pc.tx = some tx → Busy tx (s.th t).pc := by
  induction h with
  | init => intro t h; cases h
  | @step es s t e s' hr hl ih =>
    obtain ⟨ch, m', pc', b, hs, rfl⟩ := hl
    intro t' h
    by_cases ht : t' = t
    · subst ht
      dsimp only at h ⊢
      rw [upd_same] at h ⊢
      rw [show (tick (s.at t') ch m' pc').pc = pc' from tick_pc] at h ⊢
      rcases step_tx hs with ⟨tx', h1, h2⟩ | ⟨tx', h1, h2, h3, _⟩
      · -- it has just started
        subst h1
        have h3 := step_start hs
        rw [h3] at hs
        cases ch <;> simp only [step, reduceCtorEq] at hs
        cases hs; cases h; exact .inl rfl
      · have : tx' = tx := by
          rcases h2 with h2 | h2
          · rw [h2] at h; exact Option.some.inj h
          · rw [h2] at h; cases h
        subst this
        rcases step_busy hp hs (ih _ h1) with h4 | h4 | h4
        · exact h4
        · rw [h4.1] at h; cases h
        · rw [h4] at h; cases h
    · dsimp only at h ⊢
      rw [upd_ne _ _ ht] at h ⊢; exact ih _ h

/-- A transaction that does not change the shape has no exception after the `Snapshot`. -/
theorem busy_stuck {tx : Tx n α} {pc : Pc n α} {e} (hb : Busy tx pc) (h : Stuck tx pc e) (he : ∀ tx' q, e ≠ .snapshot tx' q) : False := by
  cases pc with
  | unbundle why es me =>
    rcases hb with hb | ⟨_, _, rfl⟩
    · cases why <;> first | exact hb.elim | (cases es <;> cases e <;> first | exact h | exact he _ _ rfl)
    · cases es <;> cases e <;> first | exact h | exact he _ _ rfl
  | commit =>
    rcases hb with hb | ⟨_, rfl⟩
    · exact hb
    · cases e <;> first | exact h | exact he _ _ rfl
  | _ => cases e <;> first | exact h | exact he _ _ rfl | exact hb.elim id id

/-- If a transaction that does not change the shape has ended, its commit has succeeded. -/
theorem plain_over {tx : Tx n α} (hp : Plain tx) {L L1 : Live n α} {ch e} (hb : L.pc.tx = some tx → Busy tx L.pc)
    (hs : step L.mem L.pc ch = some (L1.mem, L1.pc, e)) (h : Over tx L ch e L1) : e = .commit tx := by
  rcases h with h | ⟨h1, h2, h3⟩
  · exact h
  rw [h1] at hs
  rcases idle_why hs h2 with h | h | ⟨_, h⟩
  · exact h.2
  · exact absurd h.1 h3
  exfalso
  have hb := hb h2
  by_cases he : ∃ tx' q, e = .snapshot tx' q
  · obtain ⟨tx', q, rfl⟩ := he
    have h : (begin tx q).1 = .idle := by cases hpc : L.pc <;> rw [hpc] at h <;> exact h.2
    cases tx with
    | single => cases h
    | tree x f ops => have hp : ops = [] := hp; subst hp; cases h
  · exact busy_stuck hb h fun _ _ e => he ⟨_, _, e⟩
end KameLive
