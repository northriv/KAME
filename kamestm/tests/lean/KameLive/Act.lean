import KameLive.Pass
/-!
Proof (11): `bundle()` always gets to just before Phase 4, or κ decreases and it gives up.  No need to read this; Lean
checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

theorem idx_inj {F : Frame n α} {c d} (h : c ∈ ord F.node) (e : idx ord F c = idx ord F d) : c = d := by
  unfold idx at e
  have h1 := List.idxOf_lt_length_of_mem h
  have h2 := h1; rw [e] at h2
  have e1 := List.getElem_idxOf h1
  have e2 := List.getElem_idxOf h2
  rw [← e1, ← e2]; congr 1

/-- The beginning of collecting again. -/
theorem MidP.again {S0 Lb Lp pos ms} {L L1 : Live n α} {F : Frame n α} (h : MidP ord rk t w S0 Lb Lp pos ms L F)
    (hg : Good t w L1) (hs : SameBut L L1) (hmk : L1.marks = L.moved :: ms) {pos1 : Nat}
    (hv : ∀ d, w.kid F.node d = true → pos1 ≤ idx ord F d → Seen L F d) :
    Mid ord rk t w S0 Lb L1 pos1 ms L1 { F with done := fun _ => false } := by
  have hEx : ∀ b, Ex w L F b → Ex w L1 { F with done := fun _ => false } b := fun b => by
    unfold Ex; rw [hs.mem]; exact id
  have hfit : ∀ d, Fit L F d → Fit L1 { F with done := fun _ => false } d := fun d => by
    unfold Fit; rw [hs.mem, hs.H]; exact id
  exact {
    good := hg, ser := hs.serOK h.ser, t2 := hs.t2 h.t2, marks := by rw [hmk, hs.moved]
    rel := .refl, rel0 := hg.old, relb0 := h.relb0
    relb := (h.relb.comp (E' := fun _ => False) (E := Ex w L F) h.relb0 (hs.rel (R := rk F.node)) (Nat.le_refl _)
      fun _ b hb => ⟨id, fun e => absurd e hb⟩).weaken hEx
    K0le := by rw [hs.mem]; exact h.relb.kap
    sup := fun _ => by rw [hs.mem]; exact h.sup
    cur := ⟨F.new, by rw [hs.mem]; exact h.cont, fun _ _ => rfl⟩
    tag := by rw [hs.tg]; exact h.tag
    kid := h.kid
    orgOld := fun d w' e => by rw [hs.mem]; exact h.orgOld d w' e
    supOld := by show F.sup.id < _; rw [← h.sup, hs.mem]; exact h.good.old _
    fin := fun _ e => (by cases e)
    seg := fun _ _ _ _ e => (by cases e)
    ag := fun d h1 h2 => hfit d (h.ag d h1 (by rw [← hs.mem]; exact h2))
    tagd := fun d s h1 h2 h3 h4 h5 => by
      rw [hs.tg]; exact h.tagd d s h1 (by rw [← hs.mem]; exact h2) (by rw [← hs.mem]; exact h3) h4 h5
    vis := fun _ _ d h1 h2 => by
      have h2 := h2.resolve_left (fun e => by cases e)
      obtain ⟨⟨w', h3, h4⟩, h5⟩ := hv d h1 h2
      exact ⟨⟨w', h3, by rw [hs.mem, hs.tg]; exact h4⟩, hfit d h5⟩
    late := fun _ _ _ _ e => (by cases e)
    kk := fun e b hb => by
      rw [hs.H] at hb; rw [hs.mem] at e
      rw [hs.mem, hs.tg]
      exact (h.kk e b hb).imp id (Or.imp id .inl) }

/-- How Phase 3 can end. -/
def Out (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (S0 : Fin n → Prop) (Lb Lp : Live n α) (pos : Nat)
    (ms : List Nat) (tx : Tx n α) (outer : Caller n α) (x : Fin n) (L1 : Live n α) : Prop :=
  (∃ F1, Rdy ord rk t w tx outer x ms S0 Lb L1 F1) ∨ Fail rk t w tx outer x ms Lb L1 ∨
  ∃ F1 pos1, L1.pc = .collect tx outer F1 ∧ F1.node = x ∧ Mid ord rk t w S0 Lb L1 pos1 ms L1 F1 ∧
    (mu L1.mem L1.tg < mu Lp.mem Lp.tg ∨ (mu L1.mem L1.tg ≤ mu Lp.mem Lp.tg ∧ pos1 < pos))

theorem phase3 (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) {S0 Lb Lp pos ms} {tx : Tx n α}
    {outer : Caller n α} (hms : ms.length = depth outer) : ∀ (N : Nat) {L : Live n α} {F : Frame n α}, undone F ≤ N →
      MidP ord rk t w S0 Lb Lp pos ms L F → L.pc = .phase3 tx outer F →
      ∃ L1, Reach ord L L1 ∧ Out ord rk t w S0 Lb Lp pos ms tx outer F.node L1 := by
  intro N
  induction N with
  | zero | succ N ih =>
    intro L F hN h hpc
    -- if `μ` has decreased, the position starts over
    have big : mu L.mem L.tg < mu Lp.mem Lp.tg → (L.moved ≠ Lp.moved ∨ ∃ c, Frame.next ord F = some c ∧
        F.org c ≠ some (L.mem.link c) ∧ L.tg c) → ∃ L1, Reach ord L L1 ∧ Out ord rk t w S0 Lb Lp pos ms tx outer F.node L1 := fun hmu hw => by
      obtain ⟨L1, h1, h2, h3, h4⟩ := next_again (ord := ord) hpc h.marks (hw.imp Ne.symm fun ⟨c, a, b, d⟩ => ⟨c, a, b, d, h.sup⟩)
      have hg1 := h.good.next h1
      refine ⟨L1, .one h1, .inr (.inr ⟨_, (ord F.node).length + 1, h3, rfl, h.again hg1 h2 h4 fun d _ hp => ?_, .inl ?_⟩)⟩
      · have : idx ord F d ≤ (ord F.node).length := List.idxOf_le_length
        omega
      · rw [h2.mem, h2.tg]; exact hmu
    by_cases hmv : L.moved = Lp.moved
    · cases hc : Frame.next ord F with
      | none =>
        have hall := next_none (fun c hc => hord _ _ (h.kid ▸ hc)) hc
        have hpl : ∀ d, w.kid F.node d = true → par L.mem d ≠ none ∧ L.H d := fun d hd => h.pl d hd (hall d (h.kid ▸ hd))
        refine ⟨L, .refl, .inl ⟨F, ⟨h.good, h.ser, h.t2, hpc, rfl, hc, hall, by rw [h.marks, hmv], h.sup, h.cont, h.tag, ?_, hpl, ?_⟩⟩⟩
        · exact h.relb.weaken fun b hb => hb.resolve_right fun e => (hpl b e.1).1 e.2.1
        · intro e b hb
          rcases h.kk e b hb with g | g | g
          · exact .inl g
          · exact .inr g
          · subst g; exact .inr fun d hd => (hpl d hd).2
      | some c =>
        obtain ⟨hkc', hdc, hmin⟩ := next_some hc
        have hkc := hkc'; rw [h.kid] at hkc
        by_cases ho : F.org c = some (L.mem.link c)
        · obtain ⟨L1, h1, h2, h3, h4⟩ := place_one hrk hms h hpc hmv hc ho
          have hu := undone_lt (F := F) (F1 := { F with done := upd F.done c true }) rfl rfl hkc' hdc
          first
            | (exfalso; omega)
            | (obtain ⟨L2, r2, h5⟩ := ih (F := { F with done := upd F.done c true }) (by omega) h4 h3
               exact ⟨L2, .head h1 r2, h5⟩)
        · by_cases ht : L.tg c
          · by_cases hk : kap L.mem = kap Lp.mem
            · -- the position moves forward
              obtain ⟨L1, h1, h2, h3, h4⟩ := next_again (ord := ord) hpc h.marks (.inr ⟨c, hc, ho, ht, h.sup⟩)
              have hg1 := h.good.next h1
              refine ⟨L1, .one h1, .inr (.inr ⟨_, idx ord F c, h3, rfl, h.again hg1 h2 h4 fun d hd hp => ?_, .inr ⟨?_, ?_⟩⟩)⟩
              · refine h.vis hk hmv d hd ?_
                cases e : F.done d with
                | false => rfl
                | true =>
                  rcases Nat.lt_or_eq_of_le hp with hp | hp
                  · rw [h.seg d c hd hkc e hp] at hdc; cases hdc
                  · have := idx_inj (hord _ _ hkc) hp
                    subst this; rw [e] at hdc; cases hdc
              · rw [h2.mem, h2.tg]; exact h.rel.mu
              · exact Nat.lt_of_not_le fun hp => ho (h.late hk hmv c hkc hdc hp)
            · exact big (h.rel.mono.mu_of_kap hk) (.inr ⟨c, hc, ho, ht⟩)
          · -- not its own doing: κ has decreased
            have hk : kap L.mem ≠ kap Lp.mem := fun hk => by
              obtain ⟨⟨w', h1, h2⟩, _⟩ := h.vis hk hmv c hkc hdc
              rcases h2 with h2 | h2
              · exact ho (by rw [h1, h2])
              · exact ht h2.1
            obtain ⟨L1, h1, h2, h3, h4⟩ := next_lost hpc (by rw [h.marks, hmv]) hms hc ho fun e => ht e.1
            refine ⟨L1, .one h1, .inr (.inl ⟨h.good.next h1, h2.serOK h.ser, h2.t2 h.t2, h3, h4, ?_, ?_⟩)⟩
            · rw [h2.mem]; have := h.rel.kap; have := h.K0le; omega
            · exact h.relb.toCore.trans h.relb0 (h2.rel (R := rk F.node) (E := fun _ => False)).toCore (Nat.le_refl _)
    · exact big (h.rel.less hmv) (.inl hmv)

/-- One pass after another. -/
theorem passes (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) {S0 Lb ms} {tx : Tx n α}
    {outer : Caller n α} (hms : ms.length = depth outer) {x : Fin n} (act : ∀ c, w.kid x c = true → ActAt ord rk t w c) :
    ∀ (N M : Nat) {Lp : Live n α} {F : Frame n α} {pos : Nat}, mu Lp.mem Lp.tg ≤ N → pos ≤ M → F.node = x →
      Mid ord rk t w S0 Lb Lp pos ms Lp F → Lp.pc = .collect tx outer F →
      ∃ L1, Reach ord Lp L1 ∧ ((∃ F1, Rdy ord rk t w tx outer x ms S0 Lb L1 F1) ∨ Fail rk t w tx outer x ms Lb L1) := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N IHN =>
  intro M
  induction M using Nat.strongRecOn with
  | ind M IHM =>
  intro Lp F pos hN hM hx h hpc
  subst hx
  obtain ⟨L1, r1, h1⟩ := phase1 hrk hms _ (Nat.le_refl _) act h hpc
  rcases h1 with ⟨F1, h1, h2, h3, h4⟩ | h1
  · obtain ⟨L2, r2, h5⟩ := phase2 hrk hord hms h2 h1 h4
    rcases h5 with ⟨F2, h5, h6, h7⟩ | h5
    · obtain ⟨L3, r3, h8⟩ := phase3 hrk hord hms _ (Nat.le_refl _) h6 h5
      rw [h7, h3] at h8
      have hr := (r1.trans r2).trans r3
      rcases h8 with h8 | h8 | ⟨F3, pos3, h9, h10, h11, h12⟩
      · exact ⟨L3, hr, .inl h8⟩
      · exact ⟨L3, hr, .inr h8⟩
      · rcases h12 with h12 | ⟨h12, h13⟩
        · obtain ⟨L4, r4, h14⟩ := IHN (mu L3.mem L3.tg) (by omega) pos3 (Nat.le_refl _) (Nat.le_refl _) h10 h11 h9
          exact ⟨L4, hr.trans r4, h14⟩
        · obtain ⟨L4, r4, h14⟩ := IHM pos3 (by omega) (by omega) (Nat.le_refl _) h10 h11 h9
          exact ⟨L4, hr.trans r4, h14⟩
    · rw [h3] at h5; exact ⟨L2, r1.trans r2, .inr h5⟩
  · exact ⟨L1, r1, .inr h1⟩

theorem und_first {m : Mem n α} {b x : Fin n} (h : Und m b x) : b = x ∨ ∃ y, par m y = some x ∧ ¬ Kept m y ∧ Und m b y := by
  induction h with
  | refl => exact .inl rfl
  | @up a p r h1 h2 _ ih =>
    rcases ih with e | ⟨y, h3, h4, h5⟩
    · subst e; exact .inr ⟨a, h1, h2, .refl⟩
    · exact .inr ⟨y, h3, h4, .up h1 h2 h5⟩

/-- `bundle(x)` always gets to just before Phase 4, or κ decreases and it gives up. -/
theorem act_all (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) :
    ∀ (N : Nat) (x : Fin n), rk x ≤ N → ActAt ord rk t w x := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N IH =>
  intro x hN tx outer ms S0 L q hpc hx htx hmk hms hg hs ht hS
  have act : ∀ c, w.kid x c = true → ActAt ord rk t w c := fun c hc =>
    IH (rk c) (by have := hrk _ _ hc; omega) c (Nat.le_refl _)
  have hxl : Latest L.mem x q := .own hx
  have hM : Mid ord rk t w S0 L L ((ord x).length + 1) ms L (.begin x (L.mem.link x) q) := {
    good := hg, ser := hs, t2 := ht, marks := hmk, rel := .refl, rel0 := hg.old, relb := .refl, relb0 := hg.old, K0le := Nat.le_refl _
    sup := fun _ => rfl, cur := ⟨q, hx, fun _ _ => rfl⟩, tag := htx, kid := hg.kid hxl
    orgOld := fun _ _ e => (by cases e), supOld := hg.old x, fin := fun _ e => (by cases e), seg := fun _ _ _ _ e => (by cases e)
    ag := fun _ _ e => (by cases e), tagd := fun _ _ _ e => (by cases e)
    vis := fun _ _ d _ e => by
      have h1 := e.resolve_left (fun e => by cases e)
      have h2 : idx ord (.begin x (L.mem.link x) q) d ≤ (ord x).length := List.idxOf_le_length
      omega
    late := fun _ _ _ _ e => (by cases e)
    kk := fun _ b hb => (hS b hb).imp id fun hu => .inr (by
      rcases und_first hu with e | ⟨y, h1, h2, h3⟩
      · exact .inl e
      · refine .inr ⟨y, ?_, rfl, h1, h3⟩
        refine Classical.byContradiction fun hk => h2 ⟨x, q, h1, hxl, fun s e => hk ?_⟩
        show w.kid x y = true
        rw [← hg.kid hxl]; exact kid_pkt e) }
  exact passes hrk hord hms act _ _ (Nat.le_refl _) (Nat.le_refl _) rfl hM hpc
end KameLive
