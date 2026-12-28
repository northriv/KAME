import KameLive.Loop
/-!
Proof (17): what every step preserves inside one thread, also when other threads move.  No need to read this; Lean
checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)}

/-- The `bundle()`s in progress (the innermost first). -/
def whyFrames : Why n α → List (Frame n α)
  | .collect _ outer F _ _ => F :: outer.frames
  | _ => []
def framesOf : Pc n α → List (Frame n α)
  | .enter _ outer _ _ => outer.frames
  | .collect _ outer F | .phase3 _ outer F | .disturbed _ F outer => F :: outer.frames
  | .climb why _ | .check why _ _ _ | .unbundle why _ _ => whyFrames why
  | _ => []

def Slots (l : List (Frame n α)) : Prop := ∀ F ∈ l, SlotOK F

structure Loc (L : Live n α) : Prop where
  ser : SerOK L
  news : ∀ v ∈ L.news, v < L.fresh
  marks : L.marks.length = Pc.depth L.pc
  slots : Slots (framesOf L.pc)

theorem Slots.nil : Slots ([] : List (Frame n α)) := fun _ h => (by cases h)
theorem slots_cons {F : Frame n α} {l} : Slots (F :: l) ↔ SlotOK F ∧ Slots l := List.forall_mem_cons

theorem SlotOK.take {F : Frame n α} (h : SlotOK F) {c w} {sl : Slot n α}
    (hw : w.content.parent = some F.node → ∃ s, sl = .pkt s ∧ s.missing = false) : SlotOK (F.take c w sl) := fun d w' h1 h2 => by
  have h1 : upd F.org c (some w) d = some w' := h1
  have h2 : w'.content.parent = some F.node := h2
  show ∃ s, (F.new.set c sl).sub d = .pkt s ∧ _
  by_cases e : d = c
  · subst e; rw [upd_same] at h1; cases h1
    obtain ⟨s, h3, h4⟩ := hw h2; exact ⟨s, by rw [← h3]; exact upd_same _ _ _, h4⟩
  · rw [upd_ne _ _ e] at h1
    obtain ⟨s, h3, h4⟩ := h d w' h1 h2
    exact ⟨s, (upd_ne _ _ e).trans h3, h4⟩

/-! ## The place after a step -/

/-- The `bundle()`s at the place `pc` are fine, and there are at most `i`. -/
def Fine (i : Nat) (pc : Pc n α) : Prop := Slots (framesOf pc) ∧ Pc.depth pc ≤ i

theorem fine_of {i} {pc : Pc n α} (h1 : framesOf pc = []) (h2 : Pc.depth pc = 0) : Fine i pc := ⟨h1 ▸ .nil, by omega⟩

theorem fine_edit {i} {tx : Tx n α} {old} : ∀ {ops new}, Fine i (edit tx old new ops)
  | [], new => fine_of rfl rfl
  | ⟨path, act⟩ :: ops, new => by
    cases act <;> simp only [edit] <;> (repeat' split) <;> first | exact fine_of rfl rfl | exact fine_edit
theorem fine_begin {i} {tx : Tx n α} {q} : Fine i (begin tx q).1 := by
  cases tx <;> first | exact fine_edit | exact fine_of rfl rfl
theorem fine_committed {i} {m : Mem n α} {tx x next goal} : Fine i (committed m tx x next goal).2.1 := by
  cases goal <;> exact fine_of rfl rfl
theorem fine_committed' {i} {m m' : Mem n α} {tx x next goal} {pc' : Pc n α} {e} (h : some (committed m tx x next goal) = some (m', pc', e)) : Fine i pc' := by
  have := fine_committed (i := i) (m := m) (tx := tx) (x := x) (next := next) (goal := goal)
  rw [Option.some.inj h] at this; exact this
theorem fine_gathered {i} {tx : Tx n α} {j w q} : Fine i (gathered tx j w q) := by
  unfold gathered; split <;> exact fine_of rfl rfl
theorem frames_giveUp {tx : Tx n α} {outer} : framesOf (giveUp tx outer) = outer.frames := by cases outer <;> rfl
theorem fine_giveUp {i} {tx : Tx n α} {outer} (h : Slots outer.frames) (hi : depth outer ≤ i) : Fine i (giveUp tx outer) :=
  ⟨by rw [frames_giveUp]; exact h, by rw [depth_giveUp]; exact hi⟩
theorem fine_bundled {i} {tx : Tx n α} {outer x w q} (h : Slots outer.frames) (hw : w.content.parent = none) (hi : depth outer ≤ i) :
    Fine i (bundled tx outer x w q).1 := by
  cases outer with
  | snapshot => exact fine_begin
  | online j => exact fine_of rfl rfl
  | bundle F outer =>
    obtain ⟨h1, h2⟩ := slots_cons.mp h
    exact ⟨slots_cons.mpr ⟨h1.take (fun e => by rw [hw] at e; cases e), h2⟩, hi⟩
theorem fine_again {i} {why : Why n α} (h : Slots (whyFrames why)) (hi : whyDepth why ≤ i) : Fine i why.again := by
  cases why <;> exact ⟨h, hi⟩
theorem fine_unb {i} {why : Why n α} {es me} (h : Slots (whyFrames why)) (hi : whyDepth why ≤ i) : Fine i (.unbundle why es me) :=
  ⟨h, by rw [depth_unbundle]; exact hi⟩
theorem fine_arrive {i} {why : Why n α} {es me} (h : Slots (whyFrames why)) (hi : whyDepth why ≤ i) : Fine i (arrive why es me).1 := by
  cases why <;> simp only [arrive] <;> (repeat' split) <;>
    first | exact fine_begin | exact fine_of rfl rfl | exact fine_unb h hi
theorem fine_follow {why why' : Why n α} {e w} (h : Slots (whyFrames why)) (hf : why.follow e w = some why') :
    Slots (whyFrames why') ∧ whyDepth why' = whyDepth why := by
  cases why with
  | collect tx outer F c wc =>
    simp only [Why.follow] at hf
    obtain ⟨h1, h2⟩ := slots_cons.mp h
    split at hf
    · split at hf <;> cases hf; exact ⟨slots_cons.mpr ⟨h1, h2⟩, rfl⟩
    · cases hf; exact ⟨h, rfl⟩
  | _ => cases hf; exact ⟨h, rfl⟩

/-- No step increases the number of `bundle()`s, except the one from the entry to the collecting. -/
theorem step_fine {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) (hs : Slots (framesOf pc))
    (hst : ∀ why es me, pc = .unbundle why es me → me.node = why.start) :
    Fine (Pc.depth pc) pc' ∨ ∃ tx outer x w F, pc = .enter tx outer x w ∧ pc' = .collect tx outer F ∧ F.node = x ∧ SlotOK F ∧ Slots outer.frames := by
  have hbeg : ∀ {x : Fin n} {w q}, SlotOK (Frame.begin (α := α) x w q) := fun _ _ h => by cases h
  cases pc with
  | idle => left; cases ch <;> simp only [step, reduceCtorEq] at h; cases h; exact fine_of rfl rfl
  | crashed => cases ch <;> simp only [step, reduceCtorEq] at h
  | snapshot tx =>
    left; cases ch <;> simp only [step, reduceCtorEq] at h
    (repeat' split at h) <;> cases h <;> first | exact fine_begin | exact fine_of rfl rfl
  | enter tx outer x w =>
    have hs : Slots outer.frames := hs
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h
      · split at h
        · cases h; exact .inl (fine_bundled hs rfl (Nat.le_refl _))
        · split at h <;> cases h; exact .inr ⟨_, _, _, _, _, rfl, rfl, rfl, hbeg, hs⟩
      · cases h
    · cases h; exact .inl (fine_giveUp hs (Nat.le_refl _))
    · split at h <;> cases h; exact .inr ⟨_, _, _, _, _, rfl, rfl, rfl, hbeg, hs⟩
  | collect tx outer F =>
    left
    obtain ⟨h1, h2⟩ := slots_cons.mp hs
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h <;> cases h; exact ⟨slots_cons.mpr ⟨h1, h2⟩, Nat.le_refl _⟩
    · cases h; exact fine_giveUp h2 (Nat.le_succ _)
    · rename_i c
      split at h
      · split at h
        · cases h; exact ⟨slots_cons.mpr ⟨h1, h2⟩, Nat.le_refl _⟩
        · split at h
          · rename_i q hq
            cases h; split
            · exact ⟨hs, Nat.le_refl _⟩
            · exact ⟨slots_cons.mpr ⟨h1.take (fun e => by rw [hq] at e; cases e), h2⟩, Nat.le_refl _⟩
          · split at h
            · split at h <;> cases h
              · split
                · exact ⟨hs, Nat.le_refl _⟩
                · exact ⟨slots_cons.mpr ⟨h1.take fun _ => ⟨_, rfl, by simp_all⟩, h2⟩, Nat.le_refl _⟩
              · split
                · exact ⟨hs, Nat.le_refl _⟩
                · exact ⟨slots_cons.mpr ⟨h1.take fun _ => ⟨_, rfl, by simp_all⟩, h2⟩, Nat.le_refl _⟩
              · exact ⟨hs, Nat.le_refl _⟩
            · cases h; exact ⟨hs, Nat.le_refl _⟩
      · cases h
  | phase3 tx outer F =>
    left
    obtain ⟨h1, h2⟩ := slots_cons.mp hs
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h <;> cases h; exact fine_bundled h2 (by rw [set_same]; rfl) (Nat.le_succ _)
    · cases h; exact fine_giveUp h2 (Nat.le_succ _)
    · split at h <;> cases h; exact ⟨slots_cons.mpr ⟨h1, h2⟩, Nat.le_refl _⟩
    · split at h <;> cases h; exact ⟨slots_cons.mpr ⟨h1, h2⟩, Nat.le_refl _⟩
    · cases h; exact ⟨slots_cons.mpr ⟨h1, h2⟩, Nat.le_refl _⟩
    · split at h <;> cases h; exact fine_bundled h2 (by rw [set_same]; rfl) (Nat.le_succ _)
  | disturbed tx F outer =>
    left
    cases ch <;> simp only [step, reduceCtorEq] at h
    split at h <;> cases h
    · exact ⟨hs, Nat.le_refl _⟩
    · exact fine_giveUp (slots_cons.mp hs).2 (Nat.le_succ _)
  | release => left; cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> first | exact fine_edit | exact fine_of rfl rfl
  | unload => left; cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> first | exact fine_edit | exact fine_of rfl rfl
  | gather => left; cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> (try split) <;> first | exact fine_edit | exact fine_gathered | exact fine_of rfl rfl
  | attach => left; cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> first | exact fine_edit | exact fine_of rfl rfl
  | commit tx old next goal =>
    left
    cases tx <;> cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | exact fine_committed' h | (cases h; first | exact fine_of rfl rfl | exact fine_edit)
  | climb why path =>
    left
    have hs : Slots (whyFrames why) := hs
    rw [depth_climb]
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact fine_again hs (Nat.le_refl _) | exact ⟨hs, by rw [depth_climb]; exact Nat.le_refl _⟩ | exact ⟨hs, by rw [depth_check]; exact Nat.le_refl _⟩
  | check why up es todo =>
    left
    have hs : Slots (whyFrames why) := hs
    rw [depth_check]
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact fine_again hs (Nat.le_refl _) | exact ⟨hs, by rw [depth_check]; exact Nat.le_refl _⟩ | exact fine_arrive hs (Nat.le_refl _) | exact fine_of rfl rfl
  | unbundle why es me =>
    left
    have hs : Slots (whyFrames why) := hs
    rw [depth_unbundle]
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h
      · split at h
        · split at h <;> cases h
          · rename_i h'; obtain ⟨h1, h2⟩ := fine_follow hs h'; exact fine_unb h1 (Nat.le_of_eq h2)
          · exact fine_again hs (Nat.le_refl _)
        · cases h
      · split at h
        · split at h
          · cases h
          · cases h; exact fine_of rfl rfl
          · exact fine_committed' h
          · cases h; exact fine_of rfl rfl
          · cases h
            have hst := hst _ _ _ rfl
            simp only [Why.start] at hst
            obtain ⟨h1, h2⟩ := slots_cons.mp hs
            split
            · exact ⟨hs, Nat.le_refl _⟩
            · exact ⟨slots_cons.mpr ⟨h1.take (fun e => by rw [← hst, set_same] at e; cases e), h2⟩, Nat.le_refl _⟩
          · cases h; exact fine_gathered
        · cases h
    · split at h <;> cases h
      · exact fine_of rfl rfl
      · exact fine_again hs (Nat.le_refl _)
    · cases why with
      | collect tx outer F c w =>
        simp only at h
        split at h <;> cases h
        rename_i hp
        obtain ⟨h1, h2⟩ := slots_cons.mp hs
        exact ⟨slots_cons.mpr ⟨h1.take fun e => absurd e hp, h2⟩, Nat.le_refl _⟩
      | _ => cases h

theorem pcInv_start {t : Fin k} {m : Mem n α} {g : Ghost n k} {pc : Pc n α} (h : PcInv t m g pc) :
    ∀ why es me, pc = .unbundle why es me → me.node = why.start := fun _ _ _ e => by subst e; exact h.2.1

/-- In every `bundle()` of every thread, if the wrapper remembered says that the child is in this node, its packet is
complete. -/
theorem run_slots {v : Fin n → α} {K : Fin n → Fin n → Bool} {es : List (Fin k × Event n α)} {s : State n k α} (h : Run v K es s) :
    ∀ t, Slots (framesOf (s.pc t)) := by
  induction h with
  | init => exact fun _ => .nil
  | @step es s t' e s' hr hs ih =>
    obtain ⟨g, _, hp⟩ := run_inv hr
    obtain ⟨ch, pc', h, hpc⟩ := hs
    intro t
    rw [hpc]
    by_cases ht : t = t'
    · subst ht; rw [upd_same]
      rcases step_fine h (ih t) (pcInv_start (hp t)) with h1 | ⟨_, _, _, _, F, _, h2, _, h3, h4⟩
      · exact h1.1
      · rw [h2]; exact slots_cons.mpr ⟨h3, h4⟩
    · rw [upd_ne _ _ ht]; exact ih t

theorem headD_lt {l : List Nat} {i} (h : ∀ v ∈ l, v < i) (hi : 0 < i) : l.headD 0 < i := by
  cases l with
  | nil => exact hi
  | cons a l => exact h a (by simp)

theorem renumber_lt {ser : Fin n → Nat} {top i : Nat} (h : ∀ a, ser a < i) (ht : top < i) : ∀ {es : List (Entry n α)}, ∀ v ∈ renumber ser top es, v < i
  | [], v, hv => by cases hv
  | [_], v, hv => by cases hv
  | e :: e' :: es, v, hv => by
    rcases List.mem_cons.mp hv with hv | hv
    · subst hv; split <;> first | exact ht | exact h _
    · exact renumber_lt h ht v hv

/-- After a step, too, the serials are below `fresh`. -/
theorem tick_ser {L : Live n α} {ch m' pc'} (h : SerOK L) (hn : ∀ v ∈ L.news, v < L.fresh) :
    SerOK (tick L ch m' pc') ∧ ∀ v ∈ (tick L ch m' pc').news, v < (tick L ch m' pc').fresh := by
  obtain ⟨h1, h2⟩ := h
  have hu : ∀ a v i, v < i → L.fresh ≤ i → ∀ b, upd L.ser a v b < i := fun a v i hv hi b => by
    by_cases e : b = a
    · subst e; rw [upd_same]; exact hv
    · rw [upd_ne _ _ e]; exact Nat.lt_of_lt_of_le (h1 b) hi
  have h0 : 0 < L.fresh := by omega
  have hn' : ∀ v ∈ L.news, v < L.fresh + 1 := fun v hv => Nat.lt_succ_of_lt (hn v hv)
  have hnt : ∀ v ∈ L.news.tail, v < L.fresh := fun v hv => hn v (List.mem_of_mem_tail hv)
  have hnr : ∀ (e : Entry n α) es, ∀ v ∈ L.ser e.node :: renumber L.ser (L.ser e.node) (e :: es), v < L.fresh := fun e es v hv => by
    rcases List.mem_cons.mp hv with hv | hv
    · subst hv; exact h1 _
    · exact renumber_lt h1 (h1 _) v hv
  unfold tick
  extract_lets A B
  have hB : B.ser = L.ser ∧ B.fresh = L.fresh ∧ B.me = L.me ∧ ∀ v ∈ B.news, v < L.fresh := by
    simp only [B]; split
    · exact ⟨rfl, rfl, rfl, hnr _ _⟩
    · exact ⟨rfl, rfl, rfl, hn⟩
  clear_value B
  obtain ⟨b1, b2, b3, b4⟩ := hB
  have b5 : ∀ v ∈ B.news, v < L.fresh + 1 := fun v hv => Nat.lt_succ_of_lt (b4 v hv)
  have hB : SerOK B := ⟨fun a => by rw [b1, b2]; exact h1 a, by rw [b2, b3]; exact h2⟩
  have b6 : ∀ v ∈ B.news, v < B.fresh := by rw [b2]; exact b4
  have hset : ∀ a, SerOK { B with ser := upd L.ser a L.me } := fun a =>
    ⟨fun b => by show _ < B.fresh; rw [b2]; exact hu a _ _ h2 (Nat.le_refl _) b, hB.2⟩
  have hnew : ∀ a, SerOK { B with ser := upd L.ser a L.fresh, fresh := L.fresh + 1 } := fun a =>
    ⟨hu a _ _ (Nat.lt_succ_self _) (Nat.le_succ _), by show B.me < _; rw [b3]; exact Nat.lt_succ_of_lt h2⟩
  repeat' split
  all_goals first
    | exact ⟨hB, b6⟩
    | exact ⟨hset _, b6⟩
    | exact ⟨hnew _, b5⟩
    | exact ⟨⟨fun a => by show L.ser a < B.fresh; rw [b2]; exact h1 a, hB.2⟩, b6⟩
    | exact ⟨⟨fun b => by show _ < B.fresh; rw [b2]; exact hu _ _ _ (headD_lt hn h0) (Nat.le_refl _) b, hB.2⟩, by show ∀ v ∈ L.news.tail, v < B.fresh; rw [b2]; exact hnt⟩
    | exact ⟨⟨fun a => by show B.ser a < _; rw [b1]; exact Nat.lt_succ_of_lt (h1 a), Nat.lt_succ_self _⟩, b5⟩

/-- After a step, too, there are as many `num_detached_org` as `bundle()`s in progress. -/
theorem tick_marks {L : Live n α} {ch m' pc'} (hl : L.marks.length = Pc.depth L.pc) (h : Pc.depth pc' ≤ Pc.depth L.pc + 1)
    (h2 : (∀ tx outer x w, L.pc ≠ .enter tx outer x w) → Pc.depth pc' ≤ Pc.depth L.pc)
    (h3 : ∀ tx outer F, L.pc = .phase3 tx outer F → ch = .other → Pc.depth pc' = Pc.depth L.pc) (h4 : ∀ tx, L.pc = .snapshot tx → Pc.depth pc' = 0) :
    (tick L ch m' pc').marks.length = Pc.depth pc' := by
  unfold tick
  extract_lets A B
  have hB : Pc.depth pc' ≤ Pc.depth L.pc → B.marks.length = Pc.depth pc' := fun h => by
    simp only [B]; split <;> (simp only [A, List.length_drop, hl]; omega)
  clear_value B
  cases hpc : L.pc with
  | enter tx outer x w =>
    dsimp only
    rw [hpc] at h hB hl
    split
    · show L.marks.length + 1 = _; omega
    · exact hB (by omega)
  | phase3 tx outer F =>
    have h2 := h2 (by rw [hpc]; nofun)
    dsimp only
    split
    any_goals contradiction
    · exact hB h2
    · have h3 := h3 _ _ _ hpc rfl
      have : 0 < L.marks.length := by rw [hl, hpc]; exact Nat.succ_pos _
      show (L.moved :: L.marks.tail).length = _
      rw [List.length_cons, List.length_tail]; omega
    · exact hB h2
    · exact hB h2
  | snapshot tx => exact (h4 _ hpc).symm
  | _ =>
    have h2 := h2 (by rw [hpc]; nofun)
    dsimp only
    repeat' split
    all_goals first | contradiction | exact hB h2

theorem depth_begin {tx : Tx n α} {q} : Pc.depth (begin tx q).1 = 0 := Nat.le_zero.mp (fine_begin (i := 0)).2

theorem Loc.step {t : Fin k} {w : World n α} {L : Live n α} (hg : Good t w L) (h : Loc L) {ch m' pc' e} (hs : step L.mem L.pc ch = some (m', pc', e)) :
    Loc (tick L ch m' pc') := by
  obtain ⟨g, _, hp⟩ := hg
  have h1 := step_fine hs h.slots (pcInv_start hp)
  obtain ⟨s1, s2⟩ := tick_ser (ch := ch) (m' := m') (pc' := pc') h.ser h.news
  refine ⟨s1, s2, ?_, ?_⟩
  · rw [tick_pc]
    refine tick_marks h.marks ?_ (fun hne => ?_) (fun tx outer F e1 e2 => ?_) fun tx e1 => ?_
    · rcases h1 with h1 | ⟨_, _, _, _, _, h2, h3, _⟩
      · exact Nat.le_succ_of_le h1.2
      · rw [h2, h3]; exact Nat.le_refl _
    · rcases h1 with h1 | ⟨_, _, _, _, _, h2, _⟩
      · exact h1.2
      · exact absurd h2 (hne _ _ _ _)
    · rw [e1, e2] at hs; simp only [KameDag.step] at hs; cases hs; rw [e1]; rfl
    · rw [e1] at hs; cases ch <;> simp only [KameDag.step, reduceCtorEq] at hs
      (repeat' split at hs) <;> cases hs <;> first | exact depth_begin | rfl
  · rw [tick_pc]
    rcases h1 with h1 | ⟨_, _, _, _, _, _, h2, _, h3, h4⟩
    · exact h1.1
    · rw [h2]; exact slots_cons.mpr ⟨h3, h4⟩

theorem Loc.next {t : Fin k} {w : World n α} {L L1 : Live n α} {e} (h : Loc L) (hg : Good t w L) (hn : KameLive.next ord L = some (L1, e)) : Loc L1 := by
  unfold KameLive.next at hn
  split at hn
  · cases hn
  · split at hn
    · rename_i h'; cases hn; exact h.step hg h'
    · cases h' : KameDag.step L.mem L.pc .fail with
      | none => rw [h'] at hn; cases hn
      | some r =>
        obtain ⟨m', pc', e'⟩ := r
        rw [h'] at hn; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hn
        obtain ⟨h1, h2⟩ := hn; subst h1; subst h2
        exact h.step hg h'

theorem upd_changed {β : Type} {f : Fin n → β} {a b : Fin n} {v : β} (h : upd f a v b ≠ f b) : b = a :=
  Classical.byContradiction fun e => h (upd_ne _ _ e)
theorem committed_mem {m : Mem n α} {tx : Tx n α} {x nx} {goal : Goal n α} {m' pc' e} (h : committed m tx x nx goal = (m', pc', e)) :
    ∃ c, m' = m.set x c := by
  cases goal <;> (cases h; exact ⟨_, rfl⟩)

/-- **The `m_bundle_serial` of a node changes only with a step that writes its wrapper**, not with one that loses or only
reads. -/
theorem ser_written {L : Live n α} {ch m' pc' e a} (h : step L.mem L.pc ch = some (m', pc', e)) (hs : (tick L ch m' pc').ser a ≠ L.ser a) :
    ∃ c, m' = L.mem.set a c := by
  have goal : ∀ {x c v}, L.mem.set x c = m' → upd L.ser x v a ≠ L.ser a → ∃ c, m' = L.mem.set a c := fun h1 h2 => by
    cases upd_changed h2; exact ⟨_, h1.symm⟩
  revert hs
  unfold tick
  cases hpc : L.pc with
  | unbundle why es me =>
    rw [hpc] at h
    cases es with
    | cons e' es =>
      cases ch <;> (try exact fun hs => absurd rfl hs)
      intro hs
      simp only [step] at h; (repeat' split at h) <;> cases h <;> exact goal rfl hs
    | nil =>
      by_cases hc : ch = .ok
      case neg =>
        cases ch <;> first | exact absurd rfl hc | (cases why <;> first | exact fun hs => absurd rfl hs | (rename_i tx _ _ _; cases tx <;> exact fun hs => absurd rfl hs))
      subst hc
      simp only [step] at h; split at h
      · cases why with
        | commit tx =>
          cases tx
          · obtain ⟨c, h1⟩ := committed_mem (Option.some.inj h); exact goal h1.symm
          · cases h; exact goal rfl
        | collect => cases h; dsimp only; split <;> exact goal rfl
        | snapshot => cases h
        | _ => cases h; exact goal rfl
      · cases h
  | enter tx outer x w =>
    rw [hpc] at h
    dsimp only; split
    · dsimp only; split
      · exact fun hs => absurd rfl hs
      · rename_i hn
        cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> cases h <;> first | exact absurd rfl hn | exact goal rfl
    · exact fun hs => absurd rfl hs
  | commit tx old nx go =>
    rw [hpc] at h
    cases ch <;> (try exact fun hs => absurd rfl hs)
    have h1 : m' = L.mem ∨ ∃ c, m' = L.mem.set tx.node c := by
      cases tx <;> simp only [step] at h <;> (repeat' split at h) <;>
        first | exact .inr (committed_mem (Option.some.inj h)) | (cases h; first | exact .inl rfl | exact .inr ⟨_, rfl⟩)
    dsimp only; split
    · exact fun hs => absurd rfl hs
    · split
      · exact fun hs => absurd rfl hs
      · rename_i hn
        obtain h1 | ⟨c, h1⟩ := h1
        · exact absurd (congrArg Mem.next h1) hn
        · exact goal h1.symm
  | phase3 tx outer F =>
    rw [hpc] at h
    cases outer <;> cases ch <;> (try exact fun hs => absurd rfl hs) <;> simp only [step] at h <;> (repeat' split at h) <;> cases h <;> exact goal rfl
  | _ =>
    rw [hpc] at h
    cases ch <;> (try exact fun hs => absurd rfl hs) <;> simp only [step] at h <;> (repeat' split at h) <;> (try cases h) <;>
      dsimp only <;> (repeat' split) <;> first | exact goal rfl | exact fun hs => absurd rfl hs | (rename_i hn; exact absurd rfl hn)


/-! ## Steps that lead to `idle` -/

/-- `tx` cannot go on because of what it does itself: `edit` returns `idle` for the rest of its changes.  The last two are
where a child that it has inserted online and changed was to be released, and the commit in the middle succeeded. -/
def Stuck (tx : Tx n α) : Pc n α → Event n α → Prop
  -- right after the `Snapshot`
  | _, .snapshot tx' q => tx' = tx ∧ (begin tx q).1 = .idle
  | .release _ old new _ _ _ ops, _ => edit tx old new ops = .idle
  | .unload _ old u, _ => edit tx old u.new u.ops = .idle
  | .gather _ j, _ | .commit _ _ _ (.online j), _ => edit tx j.old j.new j.ops = .idle
  | .attach _ j _ q, _ => ∃ new, j.new.edit (fun r => some (r.set j.c (.pkt q))) j.path = some new ∧ edit tx j.old new j.ops = .idle
  | .commit _ _ _ .raise, _ | .unbundle (.commit _ _ _ .raise) [] _, _ => True
  | _, _ => False

theorem begin_idle {tx : Tx n α} {q} {pc : Pc n α} (h : (begin tx q).1 = .idle) : Stuck tx pc (begin tx q).2 := by
  cases pc <;> exact ⟨rfl, h⟩
theorem bundled_idle {tx : Tx n α} {outer x w q} {pc : Pc n α} (h : (bundled tx outer x w q).1 = .idle) : Stuck tx pc (bundled tx outer x w q).2 := by
  cases outer with
  | snapshot => exact begin_idle h
  | _ => cases h
theorem gathered_ne {tx : Tx n α} {j w q} : gathered tx j w q ≠ .idle := by unfold gathered; split <;> nofun
theorem giveUp_ne {tx : Tx n α} {outer} : giveUp tx outer ≠ .idle := by cases outer <;> nofun
theorem again_ne {why : Why n α} : why.again ≠ .idle := by cases why <;> nofun
theorem some_pc {β γ δ : Type} {m : β} {r : γ × δ} {m' p e} (h : some (m, r.1, r.2) = some (m', p, e)) : m = m' ∧ r.1 = p ∧ r.2 = e := by
  cases h; exact ⟨rfl, rfl, rfl⟩
theorem some_pc' {β γ δ : Type} {m : β} {a : γ} {b : δ} {m' p e} (h : some (m, a, b) = some (m', p, e)) : m = m' ∧ a = p ∧ b = e := by
  cases h; exact ⟨rfl, rfl, rfl⟩

/-- **A step that leads to `idle` is a commit, a loss, or an exception.**  A loss changes nothing in shared memory.  If it
is neither a loss nor a commit, then the transaction cannot go on with the rest of its changes, or it wanted to release
a child that it has inserted online and changed, and its commit in the middle succeeded. -/
theorem idle_why {m m' : Mem n α} {pc : Pc n α} {ch e} {tx : Tx n α} (h : step m pc ch = some (m', .idle, e)) (ht : pc.tx = some tx) :
    (¬ Lost m pc ch ∧ e = .commit tx) ∨ (Lost m pc ch ∧ m' = m ∧ e = .silent) ∨ (¬ Lost m pc ch ∧ Stuck tx pc e) := by
  have done {m1 : Mem n α} {old nx ops} (hl : ¬ Lost m pc ch) (h : some (m1, edit tx old nx ops, Event.silent) = some (m', .idle, e))
      (hs : edit tx old nx ops = .idle → Stuck tx pc .silent) : (¬ Lost m pc ch ∧ e = .commit tx) ∨ (Lost m pc ch ∧ m' = m ∧ e = .silent) ∨ (¬ Lost m pc ch ∧ Stuck tx pc e) := by
    obtain ⟨_, h1, h2⟩ := some_pc' h; subst h2; exact .inr (.inr ⟨hl, hs h1⟩)
  cases pc with
  | idle | crashed => cases ht
  | snapshot =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | exact .inr (.inr ⟨id, (some_pc h).2.2 ▸ begin_idle (some_pc h).2.1⟩)
  | enter =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | exact .inr (.inr ⟨id, (some_pc h).2.2 ▸ bundled_idle (some_pc h).2.1⟩)
      | exact absurd (some_pc' h).2.1 giveUp_ne
  | collect =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | exact absurd (some_pc' h).2.1 giveUp_ne
      | (have := (some_pc' h).2.1; revert this; split <;> nofun)
  | phase3 =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | exact .inr (.inr ⟨id, (some_pc h).2.2 ▸ bundled_idle (some_pc h).2.1⟩)
      | exact absurd (some_pc' h).2.1 giveUp_ne
  | disturbed =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | exact absurd (some_pc' h).2.1 giveUp_ne
  | release tx1 old nx path c keep ops =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | (cases h; exact .inr (.inl ⟨trivial, rfl, rfl⟩))
      | (rename_i s h1 h2; cases h; exact .inr (.inl ⟨⟨⟨s, h1⟩, h2⟩, rfl, rfl⟩))
      | (rename_i h1 _; exact done (fun ⟨⟨s, h2⟩, _⟩ => h1 s h2) h id)
  | unload tx1 old u =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | (cases h; exact .inr (.inl ⟨trivial, rfl, rfl⟩))
      | (rename_i h1; cases h; exact .inr (.inl ⟨h1, rfl, rfl⟩))
      | (rename_i h1; exact done (fun h2 => h2 h1) h id)
  | attach tx1 j w q =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | (cases h; exact .inr (.inl ⟨trivial, rfl, rfl⟩))
      | (rename_i h1; cases h; exact .inr (.inl ⟨h1, rfl, rfl⟩))
      | (rename_i h1 _ _ h3; exact done (fun h2 => h2 h1) h fun h4 => ⟨_, h3, h4⟩)
  | gather tx1 j =>
    cases ht; cases ch with
    | collide => exact done id h id
    | fail => cases h; exact .inr (.inl ⟨trivial, rfl, rfl⟩)
    | ok =>
      simp only [step] at h
      cases hs : j.old.slot j.path j.c with
      | pkt s => rw [hs] at h; exact done (fun h1 => h1.1 s hs) h id
      | _ =>
        rw [hs] at h
        cases hc : (m.link j.c).content with
        | own q => rw [hc] at h; exact absurd (some_pc' h).2.1 gathered_ne
        | ref p keep =>
          rw [hc] at h; dsimp only at h
          split at h
          · rename_i hp
            cases keep with
            | none => cases h; exact .inr (.inl ⟨⟨fun s e => (by rw [hs] at e; cases e), by rw [hc, hp]⟩, rfl, rfl⟩)
            | some q => dsimp only at h; have h := (some_pc' h).2.1; split at h <;> first | (cases h; done) | exact absurd h gathered_ne
          · cases h
    | _ => cases h
  | commit tx1 old nx goal =>
    cases ht
    cases ch with
    | fail =>
      have h : some (m, (Pc.idle : Pc n α), Event.silent) = some (m', Pc.idle, e) := by cases tx <;> cases goal <;> exact h
      cases h; exact .inr (.inl ⟨by cases tx <;> trivial, rfl, rfl⟩)
    | collide =>
      cases tx <;> cases goal <;> first | (cases h; done) | exact done id h id
    | ok =>
      cases tx with
      | tree x f ops =>
        simp only [step] at h
        cases hc : (m.link x).content with
        | ref => rw [hc] at h; cases h
        | own q =>
          rw [hc] at h; dsimp only at h
          split at h
          · rename_i hq; subst hq
            cases goal with
            | done => cases h; exact .inl ⟨fun h => h hc, rfl⟩
            | raise => cases h; exact .inr (.inr ⟨fun h => h hc, trivial⟩)
            | _ => cases h
          · rename_i hq; cases h; exact .inr (.inl ⟨fun e => by rw [hc] at e; cases e; exact hq rfl, rfl, rfl⟩)
      | single x f =>
        simp only [step] at h
        cases hc : (m.link x).content with
        | ref => rw [hc] at h; cases h
        | own q =>
          rw [hc] at h; dsimp only at h
          split at h
          · rename_i hq; cases h; exact .inl ⟨fun h => h q hc hq, rfl⟩
          · rename_i hq; cases h; exact .inr (.inl ⟨fun r e => by rw [hc] at e; cases e; exact hq, rfl, rfl⟩)
    | _ => cases tx <;> cases goal <;> cases h
  | climb =>
    cases ht; cases ch <;> simp only [step] at h <;> (repeat' split at h) <;> first
      | (cases h; done)
      | exact absurd (some_pc' h).2.1 again_ne
  | check why up es todo =>
    cases ht; cases ch with
    | fail => exact absurd (some_pc' h).2.1 again_ne
    | ok =>
      have key : ∀ {l : List (Entry n α)} {me : Level n α}, some (m, (arrive why l me).1, (arrive why l me).2) = some (m', Pc.idle, e) →
          (¬ Lost m (.check why up es todo) .ok ∧ e = .commit why.tx) ∨ (Lost m (.check why up es todo) .ok ∧ m' = m ∧ e = .silent) ∨ (¬ Lost m (.check why up es todo) .ok ∧ Stuck why.tx (.check why up es todo) e) := fun {l me} h => by
        obtain ⟨h1, h2, h3⟩ := some_pc h
        cases why with
        | snapshot tx => simp only [arrive] at h2; split at h2 <;> first | (rename_i h4; rw [← h3]; simp only [arrive]; rw [ite_eq_left h4]; exact .inr (.inr ⟨id, begin_idle h2⟩)) | cases h2
        | commit tx old nx goal => exact .inr (.inl ⟨trivial, h1.symm, by rw [← h3]; simp only [arrive]; split <;> rfl⟩)
        | _ => cases h2
      show (¬ Lost m (.check why up es todo) .ok ∧ e = .commit why.tx) ∨ (Lost m (.check why up es todo) .ok ∧ m' = m ∧ e = .silent) ∨ (¬ Lost m (.check why up es todo) .ok ∧ Stuck why.tx (.check why up es todo) e)
      simp only [step] at h
      (repeat' split at h) <;> first | (cases h; done) | exact absurd (some_pc' h).2.1 again_ne | exact key h
    | _ => cases h
  | unbundle why es me =>
    cases ht; cases ch with
    | fail =>
      cases why <;> cases es <;> first | (cases h; done) | (cases h; exact .inr (.inl ⟨trivial, rfl, rfl⟩))
    | collide =>
      cases why <;> simp only [step] at h <;> (repeat' split at h) <;> cases h
    | ok =>
      cases es with
      | cons e1 es =>
        simp only [step] at h
        (repeat' split at h) <;> first | (cases h; done) | exact absurd (some_pc' h).2.1 again_ne
      | nil =>
        simp only [step] at h
        split at h
        · cases why with
          | commit tx old nx goal =>
            cases tx with
            | single => cases h
            | tree x f ops =>
              cases goal with
              | done => cases h; exact .inl ⟨id, rfl⟩
              | raise => cases h; exact .inr (.inr ⟨id, trivial⟩)
              | _ => cases h
          | collect => have h := (some_pc' h).2.1; split at h <;> cases h
          | online => exact absurd (some_pc' h).2.1 gathered_ne
          | _ => cases h
        · cases h
    | _ => cases h
/-- `pc` with `ops` as the rest of its changes. -/
def withOps (ops : List (Op n α)) : Pc n α → Pc n α
  | .release tx old new path c keep _ => .release tx old new path c keep ops
  | .unload tx old u => .unload tx old { u with ops := ops }
  | .gather tx j => .gather tx { j with ops := ops }
  | .attach tx j w q => .attach tx { j with ops := ops } w q
  | .commit tx old new (.online j) => .commit tx old new (.online { j with ops := ops })
  | pc => pc

theorem withOps_self (pc : Pc n α) : ∃ ops, withOps ops pc = pc := by
  cases pc with
  | release _ _ _ _ _ _ ops => exact ⟨ops, rfl⟩
  | unload _ _ u => exact ⟨u.ops, rfl⟩
  | gather _ j => exact ⟨j.ops, rfl⟩
  | attach _ j _ _ => exact ⟨j.ops, rfl⟩
  | commit _ _ _ goal => cases goal <;> first | exact ⟨[], rfl⟩ | (rename_i j; exact ⟨j.ops, rfl⟩)
  | _ => exact ⟨[], rfl⟩

theorem mem_set_ne {m : Mem n α} {a x} : m.set a x ≠ m := fun h => Nat.succ_ne_self _ (congrArg Mem.next h)

/-- **A loss is a step that leads to `idle`, writes nothing, and is neither a `Snapshot` nor a commit (`.silent`), whatever
the rest of the changes is.**  `.silent` is needed: a step that takes the `Snapshot` and ends with an exception at once also
leads to `idle` and writes nothing.  `Lost` is not on the right side, so for the steps that lead to `idle` the list
follows from the definition of the steps alone: with an exception counted as a loss, or with a loss left out, this
theorem fails.  It speaks only of steps that the model has.  That the model has all that the C++ does is for people to
compare. -/
theorem lost_iff {m m' : Mem n α} {pc : Pc n α} {ch e} {tx : Tx n α} (h : step m pc ch = some (m', .idle, e)) (ht : pc.tx = some tx) :
    Lost m pc ch ↔ ∀ ops, step m (withOps ops pc) ch = some (m, .idle, .silent) := by
  constructor
  · intro hl ops
    have hq : m' = m ∧ e = .silent := by
      rcases idle_why h ht with h1 | h1 | h1
      · exact absurd hl h1.1
      · exact h1.2
      · exact absurd hl h1.1
    obtain ⟨rfl, rfl⟩ := hq
    cases pc with
    | release tx1 old nx path c keep ops1 =>
      cases ch <;> first | exact hl.elim | rfl | skip
      obtain ⟨⟨s, h1⟩, h2⟩ := hl
      simp only [withOps, step]; rw [h1]; exact ite_eq_right h2
    | unload tx1 old u => cases ch <;> first | exact hl.elim | rfl | exact ite_eq_right hl
    | attach tx1 j w q => cases ch <;> first | exact hl.elim | rfl | exact ite_eq_right hl
    | gather tx1 j =>
      cases ch <;> first | exact hl.elim | rfl | skip
      obtain ⟨h1, h2⟩ := hl
      simp only [withOps, step]
      cases hs : j.old.slot j.path j.c with
      | pkt s => exact absurd hs (h1 s)
      | _ => rw [h2]; exact ite_eq_left rfl
    | commit tx1 old nx goal =>
      cases goal with
      | online j =>
        cases tx1 <;> cases ch <;> first | exact hl.elim | rfl | exact h | skip
        · rename_i x f o; simp only [step] at h
          cases hc : (m'.link x).content with
          | ref => rw [hc] at h; cases h
          | own q => have hq : q ≠ old := (fun hq => hl (hq ▸ hc)); simp only [withOps, step]; rw [hc]; exact ite_eq_right hq
        · rename_i x f; simp only [step] at h
          cases hc : (m'.link x).content with
          | ref => rw [hc] at h; cases h
          | own q => simp only [withOps, step]; rw [hc]; exact ite_eq_right (hl q hc)
      | _ => exact h
    | _ => exact h
  · intro hs
    obtain ⟨ops, ho⟩ := withOps_self pc
    have h1 := hs ops; rw [ho, h] at h1; cases h1
    rcases idle_why h ht with h1 | h1 | ⟨h1, h2⟩
    · cases h1.2
    · exact h1.1
    have h3 := hs []
    exfalso
    cases pc with
    | release | unload | gather | attach =>
      cases ch <;> simp only [withOps, step] at h3 <;> (repeat' split at h3) <;> first
        | exact h1 trivial
        | exact absurd (some_pc' h3).2.1 gathered_ne
        | (cases h3; done)
        | exact mem_set_ne (some_pc' h3).1
        | (rename_i h4; exact h1 h4)
        | (rename_i h4 h5; exact h1 ⟨⟨_, h4⟩, h5⟩)
        | (rename_i h4 hp _ h5; subst hp; exact h1 ⟨h4, h5⟩)
        | (rename_i h4 hp h5; subst hp; exact h1 ⟨h4, h5⟩)
        | (rename_i hp h5; subst hp; exact h1 ⟨by assumption, h5⟩)
    | commit tx1 old nx goal =>
      cases goal with
      | done => exact h2
      | online j =>
        cases tx1 <;> cases ch <;> simp only [withOps, step] at h3 <;> (repeat' split at h3) <;> first
          | exact h1 trivial
          | (cases h3; done)
          | exact mem_set_ne (some_pc' h3).1
          | (have h4 := (some_pc h3).2.1; cases h4; done)
          | (rename_i h4 h5; exact h1 fun h6 => by rw [h4] at h6; cases h6; exact h5 rfl)
          | (rename_i h4 h5; exact h1 fun r h6 => by rw [h4] at h6; cases h6; exact h5)
      | raise =>
        cases tx1 <;> cases ch <;> simp only [withOps, step] at h3 <;> (repeat' split at h3) <;> first
          | exact h1 trivial
          | (cases h3; done)
          | exact mem_set_ne (some_pc' h3).1
          | exact mem_set_ne (some_pc h3).1
          | (rename_i h4 h5; exact h1 fun h6 => by rw [h4] at h6; cases h6; exact h5 rfl)
          | (rename_i h4 h5; exact h1 fun r h6 => by rw [h4] at h6; cases h6; exact h5)
      | _ => exact h2
    | unbundle why es me =>
      cases why with
      | commit tx1 old nx goal =>
        cases tx1 <;> cases goal <;> cases es <;> cases ch <;> first
          | exact h2
          | exact h1 trivial
          | (cases h; done)
          | (simp only [step] at h; split at h <;> first
              | (cases h; done)
              | exact absurd (congrArg (fun p => p.1.next) (Option.some.inj h)) (Nat.succ_ne_self _))
      | _ => exact h2
    | _ => exact h2
end KameLive
