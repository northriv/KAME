import KameLive.Work
/-!
Proof (23): any transaction ends some day if a thread alone repeats it.  No need to read this; Lean checks it.

From anywhere, the present attempt gets to `idle` (`all_stops`).  Each attempt after that commits, ends with an
exception, or decreases the weight of the gaps (`begin_fin`).  So it does not lose for ever.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-- Going on and on, `E` (the state before the step, the event, the state after) happens some day. -/
inductive Comes (ord : Fin n → List (Fin n)) (t : Fin k) (tx : Tx n α) (E : Live n α → Event n α → Live n α → Prop) : Live n α → Prop
  | now {w L L1 e} : Inv t w L → loop ord tx L = some (L1, e) → E L e L1 → Comes ord t tx E L
  | later {w L L1 e} : Inv t w L → loop ord tx L = some (L1, e) → Comes ord t tx E L1 → Comes ord t tx E L

theorem inv_ne_crashed {L : Live n α} (h : Inv t w L) : L.pc ≠ .crashed := fun e => by
  obtain ⟨g, _, hp⟩ := h.good; rw [e] at hp; exact hp
theorem ne_idle {L L1 : Live n α} {e} (h : next ord L = some (L1, e)) : L.pc ≠ .idle := fun h' => by
  unfold next at h; rw [h'] at h; cases h
theorem loop_eq {tx : Tx n α} {L : Live n α} (h : L.pc ≠ .idle) : loop ord tx L = next ord L := by
  unfold loop; split
  · rename_i h'; exact absurd h' h
  · rfl

theorem committed_start {m : Mem n α} {tx : Tx n α} {x nx} {goal : Goal n α} : ∀ tx', (committed m tx x nx goal).2.2 ≠ .start tx' := by
  cases goal <;> nofun
/-- Only from `idle` can a transaction start. -/
theorem step_start {m m' : Mem n α} {pc pc' : Pc n α} {ch} {tx : Tx n α} (h : step m pc ch = some (m', pc', .start tx)) : pc = .idle := by
  have fin : ∀ {m1 : Mem n α} {p : Pc n α × Event n α}, (∀ tx', p.2 ≠ .start tx') → some (m1, p.1, p.2) = some (m', pc', .start tx) → False :=
    fun h1 h2 => h1 tx (congrArg (·.2.2) (Option.some.inj h2))
  have com : ∀ {m1 : Mem n α} {tx1 x nx goal}, some (committed m1 tx1 x nx goal) = some (m', pc', .start tx) → False :=
    fun h => committed_start tx (congrArg (·.2.2) (Option.some.inj h))
  cases pc with
  | idle => rfl
  | commit tx1 old nx goal =>
    exfalso
    cases tx1 <;> cases ch <;> cases goal <;> simp only [step] at h <;> (repeat' split at h) <;> first | (cases h; done) | exact com h
  | unbundle why es me =>
    exfalso
    cases es <;> cases why <;> cases ch <;> (try rename_i tx1 _ _ _; cases tx1) <;> simp only [step] at h <;> (repeat' split at h) <;>
      first | (cases h; done) | exact com h
  | _ =>
    exfalso
    cases ch <;> simp only [step] at h <;> (repeat' split at h) <;>
      first | (cases h; done) | exact fin tx_bundled.2.1 h | exact fin tx_arrive.2.1 h | (cases congrArg (·.2.2) (Option.some.inj h); done)

/-- After a step it is still inside the same transaction, or `idle`. -/
theorem step_stay {m m' : Mem n α} {pc pc' : Pc n α} {ch e} {tx : Tx n α} (h : step m pc ch = some (m', pc', e)) (ht : pc.tx = some tx) :
    (pc'.tx = some tx ∨ pc' = .idle ∨ pc' = .crashed) ∧ ∀ tx', e = .commit tx' → tx' = tx := by
  rcases step_tx h with ⟨_, h1, _⟩ | ⟨tx2, h1, h2, _, h3⟩
  · subst h1
    rw [step_start h] at ht; cases ht
  · rw [ht] at h1; cases h1
    refine ⟨h2.imp id fun h2 => ?_, fun tx' h => (h3 _ h).1⟩
    cases pc' <;> first | exact .inl rfl | exact .inr rfl | cases h2
theorem next_stay {L L1 : Live n α} {tx : Tx n α} (hi : Inv t w L) (h : next ord L = some (L1, .silent)) (ht : L.pc.tx = some tx) :
    L1.pc.tx = some tx ∨ L1.pc = .idle := by
  obtain ⟨ch, h1⟩ := next_step h
  exact (step_stay h1 ht).1.imp id fun h2 => h2.resolve_right (inv_ne_crashed (hi.next h))
theorem reach_stay {tx : Tx n α} {L L1 : Live n α} (hr : Reach ord L L1) : Inv t w L → L.pc.tx = some tx → L1.pc.tx = some tx ∨ L1.pc = .idle := by
  induction hr with
  | refl => exact fun _ h => .inl h
  | head h1 hr ih =>
    intro hi ht
    rcases next_stay hi h1 ht with h | h
    · exact ih (hi.next h1) h
    · cases hr with
      | refl => exact .inr h
      | head h2 _ => exact absurd h (ne_idle h2)

theorem next_hand {L L1 : Live n α} {e} (h : next ord L = some (L1, e)) : ∃ m' pc', step L.mem L.pc (hand ord L) = some (m', pc', e) := by
  unfold next at h; split at h
  · cases h
  · unfold hand
    cases h1 : step L.mem L.pc (choose ord L) with
    | some r => obtain ⟨m', pc', e'⟩ := r; rw [h1] at h; cases h; exact ⟨m', pc', h1⟩
    | none =>
      rw [h1] at h
      cases h2 : step L.mem L.pc .fail with
      | none => rw [h2] at h; cases h
      | some r => obtain ⟨m', pc', e'⟩ := r; rw [h2] at h; cases h; exact ⟨m', pc', h2⟩
/-- The step that gets the `Snapshot` is not one that lost. -/
theorem snapshot_wins {m m' : Mem n α} {pc pc' : Pc n α} {ch} {tx : Tx n α} {q} (h : step m pc ch = some (m', pc', .snapshot tx q)) : ¬ Lost m pc ch := by
  -- none of the steps that can lose gets a `Snapshot`
  have arr : ∀ {tx1 : Tx n α} {old nx goal l me}, (arrive (.commit tx1 old nx goal) l me).2 ≠ .snapshot tx q := by
    intros; simp only [arrive]; split <;> nofun
  cases pc <;> cases ch <;> first
    | exact id
    | (exfalso; simp only [step, committed] at h <;> (repeat' split at h) <;> cases h; done)
    | (rename_i tx1 _ _ goal; exfalso; cases tx1 <;> cases goal <;> simp only [step, committed] at h <;> (repeat' split at h) <;> cases h; done)
    | (rename_i why _ _ _
       cases why <;> first
         | exact id
         | (exfalso; simp only [step] at h; (repeat' split at h) <;> first | (cases h; done) | exact arr (some_pc h).2.2))
theorem next_snapshot_wins {L L1 : Live n α} {tx : Tx n α} {q} (h : next ord L = some (L1, .snapshot tx q)) : ¬ Lost L.mem L.pc (hand ord L) := by
  obtain ⟨m', pc', h⟩ := next_hand h; exact snapshot_wins h

theorem comes_reach {tx : Tx n α} {E} {L L1 : Live n α} (hr : Reach ord L L1) : Inv t w L → Comes ord t tx E L1 → Comes ord t tx E L := by
  induction hr with
  | refl => exact fun _ h => h
  | head h1 _ ih => exact fun hi h => .later hi ((loop_eq (ne_idle h1)).trans h1) (ih (hi.next h1) h)

section
variable (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a)
include hrk hord

/-- From `idle`.  Induction on the weight of the gaps. -/
theorem comes_idle {tx : Tx n α} (hs : Sound w tx) : ∀ (N : Nat) {L : Live n α}, wgt (txIx tx) L.mem ≤ N → Inv t w L → L.pc = .idle →
    Comes ord t tx (fun L e L1 => Over tx L (hand ord L) e L1) L := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N ih =>
  intro L hN hi hpc
  have hst : step L.mem L.pc (.start tx) = some (L.mem, .snapshot tx, .start tx) := by rw [hpc]; rfl
  refine .later (L1 := tick L (.start tx) L.mem (.snapshot tx)) hi (by unfold loop; rw [hpc]) ?_
  have i0 : Inv t w (tick L (.start tx) L.mem (.snapshot tx)) := by
    refine ⟨?_, hi.loc.step hi.good hst⟩
    obtain ⟨g, hm, _⟩ := hi.good
    exact ⟨g, by rw [tick_mem]; exact hm, by rw [tick_pc]; trivial⟩
  have m0 : (tick L (.start tx) L.mem (.snapshot tx)).mem = L.mem := tick_mem
  obtain ⟨L1, r1, L2, q, h2, h3, h4, h5⟩ := done_all hrk hord _ (Nat.le_refl _) (⟨i0.good, i0.loc.ser.1, tick_pc⟩ : Start t w tx _)
  have i1 := i0.reach r1
  have t1 : L1.pc.tx = some tx := (reach_stay r1 i0 (by rw [tick_pc]; rfl)).resolve_right (ne_idle h2)
  refine comes_reach r1 i0 ?_
  have i2 := i1.nextE h2 nofun
  have h6 : L2.pc = .idle ∨ L2.pc.tx = some tx := by
    obtain ⟨ch, h7⟩ := next_step h2
    exact (step_stay h7 t1).1.symm.imp (fun h => h.resolve_right (inv_ne_crashed i2)) id
  have l1 := (loop_eq (tx := tx) (ne_idle h2)).trans h2
  rcases begin_fin hrk hord hs i2 h3 h4 (fun b hb => (h5 b hb).2) (Nat.le_refl _) with h | ⟨L3, r3, h⟩
  · exact .now i1 l1 (.inr ⟨h, t1, next_snapshot_wins h2⟩)
  · rcases h6 with h6 | h6
    · exact .now i1 l1 (.inr ⟨h6, t1, next_snapshot_wins h2⟩)
    refine .later i1 l1 (comes_reach r3 i2 ?_)
    have i3 := i2.reach r3
    rcases h with ⟨L4, e, h7, h8⟩ | ⟨h7, h8⟩
    · have t3 : L3.pc.tx = some tx := (reach_stay r3 i2 h6).resolve_right (ne_idle h7)
      exact .now i3 ((loop_eq (ne_idle h7)).trans h7) (h8.imp id fun h => ⟨h.1, t3, h.2⟩)
    · have h9 : wgt (txIx tx) L2.mem ≤ wgt (txIx tx) L.mem := wgt_le fun b hb => m0 ▸ (h5 b hb).1
      exact ih _ (by omega) (Nat.le_refl _) i3 h7

/-- From anywhere. -/
theorem comes_over {tx : Tx n α} (hs : Sound w tx) {L : Live n α} (hi : Inv t w L) (hb : L.pc = .idle ∨ L.pc.tx = some tx) :
    Comes ord t tx (fun L e L1 => Over tx L (hand ord L) e L1) L := by
  obtain ⟨i, h⟩ := all_stops hrk hord hi
  induction i generalizing L with
  | zero => exact comes_idle hrk hord hs _ (Nat.le_refl _) hi h
  | succ i ih =>
    rcases hb with hb | hb
    · exact comes_idle hrk hord hs _ (Nat.le_refl _) hi hb
    unfold run at h
    cases hn : next ord L with
    | none => rw [hn] at h; exact comes_idle hrk hord hs _ (Nat.le_refl _) hi h
    | some r =>
      obtain ⟨L1, e⟩ := r
      rw [hn] at h
      have hl := (loop_eq (ord := ord) (tx := tx) (ne_idle hn)).trans hn
      obtain ⟨ch, h4⟩ := next_step hn
      obtain ⟨h5, h6⟩ := step_stay h4 hb
      by_cases he : ∃ tx', e = .commit tx'
      · obtain ⟨tx', rfl⟩ := he; exact .now hi hl (.inl (by rw [h6 _ rfl]))
      · have h3 := hi.nextE hn fun tx' h => he ⟨tx', h⟩
        exact .later hi hl (ih h3 (h5.symm.imp (fun h => h.resolve_right (inv_ne_crashed h3)) id) h)
end
theorem comes_reps {tx : Tx n α} {E} {L : Live n α} (h : Comes ord t tx E L) :
    ∃ i L1 e, loop ord tx (reps ord tx i L) = some (L1, e) ∧ E (reps ord tx i L) e L1 := by
  induction h with
  | now _ h1 h2 => exact ⟨0, _, _, h1, h2⟩
  | @later _ L L1 _ _ h1 _ ih =>
    obtain ⟨i, L2, e, h2, h3⟩ := ih
    have h4 : reps ord tx (i + 1) L = reps ord tx i L1 := by rw [reps, h1]
    exact ⟨i + 1, L2, e, by rw [h4]; exact h2, by rw [h4]; exact h3⟩
end KameLive
