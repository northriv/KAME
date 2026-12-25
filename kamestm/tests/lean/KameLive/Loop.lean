import KameLive.Gather
/-!
Proof (16): from the middle.  From Phase 1 to Phase 3, and one pass after another.  No need to read this; Lean checks
it.

It corresponds to `Pass.lean` and `Act.lean`.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α} {Z : Prop}

theorem Rl.weaken {R E E'} {L L' : Live n α} (h : Rl rk R E L L') (hE : ∀ b, E b → E' b) : Rl rk R E' L L' :=
  { h with same := fun e => ⟨fun r h0 => (h.same e).top r fun h => h0 (hE r h), fun b h0 => (h.same e).put b fun h => h0 (hE b h)⟩ }

/-- Phase 1: collects every child, or gives up. -/
theorem phase1' (hrk : ∀ a c, w.kid a c = true → rk c < rk a) {Lb K pos mk ms} {tx : Tx n α} {outer : Caller n α}
    (hms : ms.length = depth outer) : ∀ (N : Nat) {L : Live n α} {F : Frame n α}, undone F ≤ N → (∀ c, w.kid F.node c = true → Acts ord rk t w c) →
      Md Z ord rk t w Lb K pos mk ms L F → L.pc = .collect tx outer F →
      ∃ L1, Reach ord L L1 ∧ ((∃ F1, L1.pc = .collect tx outer F1 ∧ Md Z ord rk t w Lb K pos mk ms L1 F1 ∧ F1.node = F.node ∧ Frame.next ord F1 = none) ∨
        Fl Z rk t w tx outer F.node ms Lb K L1) := by
  intro N
  induction N with
  | zero =>
    intro L F hN act h hpc
    refine ⟨L, .refl, .inl ⟨F, hpc, h, rfl, ?_⟩⟩
    cases e : Frame.next ord F with
    | none => rfl
    | some c =>
      obtain ⟨h1, h2, _⟩ := next_some e
      have := undone_lt (F := F) (F1 := { F with done := upd F.done c true }) rfl rfl h1 h2
      omega
  | succ N ih =>
    intro L F hN act h hpc
    cases e : Frame.next ord F with
    | none => exact ⟨L, .refl, .inl ⟨F, hpc, h, rfl, e⟩⟩
    | some c =>
      obtain ⟨h1, h2, _⟩ := next_some e
      obtain ⟨L1, r1, h3⟩ := collect_one2 hrk (act c (h.kid ▸ h1)) hms _ (Nat.le_refl _) h hpc e
      rcases h3 with ⟨F1, h3, h4, h5, h6⟩ | h3
      · have := undone_lt (F := F) (F1 := F1) (by rw [h4.kid, h5, h.kid]) h6 h1 h2
        obtain ⟨L2, r2, h7⟩ := ih (F := F1) (by omega) (by rw [h5]; exact act) h4 h3
        rw [h5] at h7; exact ⟨L2, r1.trans r2, h7⟩
      · exact ⟨L1, r1, .inr h3⟩

/-! ## Inside Phase 3 -/

/-- What holds if μ is still that of the beginning of the pass. -/
structure ClP (ord : Fin n → List (Fin n)) (w : World n α) (mk pos : Nat) (L : Live n α) (F : Frame n α) : Prop where
  mv : L.moved = mk
  seg : ∀ c d, w.kid F.node c = true → w.kid F.node d = true → F.done c = true → idx ord F d < idx ord F c → F.done d = true
  vis : ∀ d, w.kid F.node d = true → F.done d = false → Took' L F d
  late : ∀ d, w.kid F.node d = true → F.done d = false → pos ≤ idx ord F d → F.org d = some (L.mem.link d)

structure MdP (Z : Prop) (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (Lb : Live n α) (K pos mk : Nat)
    (ms : List Nat) (L : Live n α) (F : Frame n α) : Prop where
  good : Good t w L
  ser : SerOK L
  marks : L.marks = mk :: ms
  slot : SlotOK F
  le : L.mu ≤ K
  relb : Rl rk (rk F.node) (Ex w L F) Lb L
  relb0 : ∀ a, (Lb.mem.link a).id < Lb.mem.next
  sup : L.mem.link F.node = F.sup
  cont : (L.mem.link F.node).content = .own F.new
  tag : L.tg F.node
  kid : F.new.kid = w.kid F.node
  pl : ∀ d, w.kid F.node d = true → F.done d = true → par L.mem d ≠ none
  cl : L.mu = K → ClP ord w mk pos L F
  tk : Tk rk (rk F.node) Lb L
  tn : Z → Nul L F ∧ Tn Lb L

/-- Phase 2: writes the packets collected.  Gives up if the node itself has changed (then μ has decreased). -/
theorem phase2' (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) {Lb K pos mk ms} {tx : Tx n α}
    {outer : Caller n α} (hms : ms.length = depth outer) {L : Live n α} {F : Frame n α} (h : Md Z ord rk t w Lb K pos mk ms L F)
    (hpc : L.pc = .collect tx outer F) (hn : Frame.next ord F = none) :
    ∃ L1, Reach ord L L1 ∧ ((∃ F1, L1.pc = .phase3 tx outer F1 ∧ MdP Z ord rk t w Lb K pos mk ms L1 F1 ∧ F1.node = F.node) ∨
        Fl Z rk t w tx outer F.node ms Lb K L1) := by
  have hle := h.le
  by_cases hsup : L.mem.link F.node = F.sup
  · have hall := next_none (fun c hc => hord _ _ (h.kid ▸ hc)) hn
    obtain ⟨L1, h1, h2, h3, h4, h5, h6, h7, h8⟩ := next_phase2 hpc hn hsup hall (by rw [h.marks]; simp [hms])
    have hg1 := h.good.next h1
    have hl := h.good.latest
    obtain ⟨qs, hx1, hx2⟩ := h.cur
    have hown : par L.mem F.node = none := par_own hx1
    have hxl : Latest L.mem F.node qs := .own hx1
    have hall' : ∀ d, w.kid F.node d = true → F.done d = true := fun d hd => hall d (h.kid ▸ hd)
    have hkx : ∀ d, w.kid F.node d = true → d ≠ F.node := fun d hd e => by have := hrk _ _ hd; rw [e] at this; omega
    have htx : L1.tg F.node := by unfold Live.tg; rw [h4, upd_same, h6]
    have hts : ∀ b, b ≠ F.node → (L1.tg b ↔ L.tg b) := fun b hb => by unfold Live.tg; rw [h4, upd_ne _ _ hb, h6]
    have hsubs : ∀ b keep, (L.mem.link b).content = .ref F.node keep → (F.new.mark true).sub b = qs.sub b ∨
        ∃ s, Latest L.mem b s ∧ (F.new.mark true).sub b = .pkt s := fun b keep e => by
      obtain ⟨g, hm, hF⟩ := h.good.collect hpc
      cases hk : F.new.kid b with
      | true =>
        obtain ⟨w', _, _, _, _, h9⟩ := hF.took hsup b hk (hall b hk)
        obtain ⟨s, h10, h11⟩ := h9 keep e
        exact .inr ⟨s, h11, h10⟩
      | false =>
        have : qs.kid b = false := by rw [h.good.kid hxl, ← h.kid]; exact hk
        left; rw [mark_sub, kid_false.mp hk, kid_false.mp this]
    have hmono : Mono L.mem L.tg L1.mem L1.tg := by
      rw [h2]
      exact mono_own hxl hsubs (fun b p _ => hl p) (fun _ => htx) hts (.inr htx)
    have hne : ∀ b, b ≠ F.node → L1.mem.link b = L.mem.link b := fun b hb => by rw [h2, set_ne hb]
    have hpar : ∀ b, par L1.mem b = par L.mem b := fun b => by
      by_cases e : b = F.node
      · subst e; rw [h2, par_set, hown]; rfl
      · unfold par; rw [hne b e]
    have hcont : (L1.mem.link F.node).content = .own (F.new.mark true) := by rw [h2, set_same]
    have hrel : Rl rk (rk F.node) (fun b => b = F.node) L L1 := by
      refine ⟨⟨hmono, h6, fun b e => ?_, by omega, fun e => absurd h7 e, fun b q e1 e2 => ⟨q, ?_, rfl⟩⟩, fun _ =>
        ⟨fun r h0 _ _ _ => hne r h0, fun b hb => .inl (hne b hb)⟩⟩
      · refine hts b fun e' => ?_
        subst e'; have := h.good.old F.node; rw [← e, h2, set_same] at this; exact Nat.lt_irrefl _ this
      · rw [hne b fun e => by subst e; omega]; exact e1
    obtain ⟨tk1, tn1⟩ := Tk.own (rk := rk) hmono hcont hne hts (Nat.le_refl _)
    let F1 : Frame n α := { F with sup := L1.mem.link F.node, new := F.new.mark true, done := fun _ => false }
    have hfull : ∀ d, Full F d → Full F1 d := fun d h => h
    refine ⟨L1, .one h1, .inl ⟨F1, h3, ?_, rfl⟩⟩
    exact {
      good := hg1
      ser := ⟨fun b => by
        rw [h4, h5]; by_cases e : b = F.node
        · subst e; rw [upd_same]; exact h.ser.2
        · rw [upd_ne _ _ e]; exact h.ser.1 b, by rw [h5, h6]; exact h.ser.2⟩
      marks := h8.trans h.marks, slot := h.slot, le := Nat.le_trans hrel.toCore.mu hle
      relb := by
        refine h.relb.comp h.relb0 hrel (Nat.le_refl _) (fun b hb => ?_) fun _ b hb => ⟨fun e => hb (.inl e), fun e => ?_⟩
        · rcases hb with e | e
          · exact .inl (.inl e)
          · exact .inr (Nat.le_of_lt (hrk _ _ e.1))
        · rcases e with e | ⟨e1, e2, e3⟩
          · exact absurd (.inl e) hb
          · exact absurd (.inr ⟨e1, (hpar b).trans e2, by show F.org b = _; rw [e3, hne b (hkx b e1)]⟩) hb
      relb0 := h.relb0, sup := rfl, cont := hcont, tag := htx, kid := h.kid, pl := fun _ _ e => (by cases e)
      cl := fun e => by
        have g1 := hrel.toCore.mu
        have C := h.cl (by omega)
        refine ⟨h7.trans C.mv, fun _ _ _ _ e => (by cases e), fun d hd _ => ?_, fun d hd _ hp => ?_⟩
        · obtain ⟨⟨w', h9, h10⟩, h11⟩ := C.vis d hd (.inl (hall' d hd))
          exact ⟨⟨w', h9, h10.imp (hne d (hkx d hd)).trans fun h => ⟨(hts d (hkx d hd)).mpr h.1, by rw [hpar]; exact h.2⟩⟩,
            fun e => hfull d (h11 ((hpar d).symm.trans e))⟩
        · exact (C.late d hd (hall' d hd) hp).trans (by rw [hne d (hkx d hd)])
      tk := h.tk.trans h.relb.toCore tk1 (Nat.le_refl _)
      tn := fun z => ⟨fun d w' hd => by
        obtain ⟨g1, g2⟩ := (h.tn z).1.step hrel.toCore tk1 d w' hd
        exact ⟨g1, fun e e' => g2 e (by rw [← mark_sub]; exact e')⟩, (h.tn z).2.trans tn1 tk1⟩ }
  · obtain ⟨L1, h1, h2, h3, h4⟩ := next_stale hpc hn hsup h.marks hms
    have hmu : L1.mu = L.mu := by unfold Live.mu; rw [h3.mem, h3.tg]
    refine ⟨L1, .one h1, .inr ⟨h.good.next h1, h3.serOK h.ser, h2, h4, ?_, ?_, ?_, ?_, next_col h1 (by rw [hpc]; nofun) (by rw [hpc]; nofun)⟩⟩
    · have : L.mu ≠ K := fun e => hsup (h.cl e).sup
      omega
    · exact h.relb.toCore.trans h.relb0 (h3.rel (R := rk F.node) (E := fun _ => False)).toCore (Nat.le_refl _)
    · exact h.tk.trans h.relb.toCore h3.tk (Nat.le_refl _)
    · exact fun z => (h.tn z).2.trans h3.tn (h3.tk (rk := rk) (R := rk F.node))

/-- Phase 3 has attached the child `c`, or has checked it. -/
theorem MdP.place {Lb K pos mk ms} {L L1 : Live n α} {F : Frame n α} {c : Fin n} (h : MdP Z ord rk t w Lb K pos mk ms L F)
    (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hc : Frame.next ord F = some c) (hg1 : Good t w L1) (hs1 : SerOK L1)
    (hmk : L1.marks = L.marks) (hme : L1.me = L.me) (hmv : L1.moved = L.moved) (hmono : Mono L.mem L.tg L1.mem L1.tg)
    (hne : ∀ b, b ≠ c → L1.mem.link b = L.mem.link b) (hts : ∀ b, b ≠ c → (L1.tg b ↔ L.tg b)) (htc : L1.tg c)
    (hlc : L1.mem.link c = L.mem.link c → (L1.tg c ↔ L.tg c))
    (hput : ∃ p, par L1.mem c = some p ∧ (p = F.node ∨ par L.mem c = some p))
    (hkt : Kept L1.mem c → par L1.mem c = par L.mem c ∧ (Z → L.tg c)) :
    MdP Z ord rk t w Lb K pos mk ms L1 { F with done := upd F.done c true } := by
  obtain ⟨hkc', hdc, hmin⟩ := next_some hc
  have hkc := hkc'; rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hxc : F.node ≠ c := fun e => by rw [← e] at hcx; exact Nat.lt_irrefl _ hcx
  obtain ⟨p, hp1, hp2⟩ := hput
  have hrel : Rl rk (rk F.node) (fun _ => False) L L1 := by
    refine ⟨⟨hmono, hme, fun b e => ?_, by omega, fun e => absurd hmv e, fun b q e1 e2 => ⟨q, ?_, rfl⟩⟩, fun _ =>
      ⟨fun r _ _ _ e3 => hne r ?_, fun b _ => ?_⟩⟩
    · by_cases hb : b = c
      · subst hb; exact hlc e
      · exact hts b hb
    · rw [hne b fun e => by subst e; omega]; exact e1
    · exact fun e => by subst e; omega
    · by_cases hbc : b = c
      · subst hbc; exact .inr ⟨htc, p, hp1, hp2.imp (fun e => by rw [e]; exact Nat.le_refl _) id⟩
      · exact .inl (hne b hbc)
  have hle := h.le; have hmu := hrel.toCore.mu
  have tk1 : Tk rk (rk F.node) L L1 := .low hmono (fun b hb => by
      by_cases e : b = c
      · subst e; exact ⟨(hkt hb).1, fun _ => htc⟩
      · exact ⟨by unfold par; rw [hne b e], (hts b e).mpr⟩) fun r hr => hne r fun e => by subst e; omega
  have tn1 : Z → Tn L L1 := fun z b hb hb' => by
    by_cases e : b = c
    · subst e; exact (hkt hb).2 z
    · exact (hts b e).mp hb'
  exact {
    good := hg1, ser := hs1, marks := hmk.trans h.marks, slot := h.slot, le := by omega, relb0 := h.relb0
    relb := by
      refine h.relb.comp h.relb0 hrel (Nat.le_refl _) (fun b hb => ?_) fun _ b hb => ⟨id, fun e => ?_⟩
      · rcases hb with e | e
        · exact .inl (.inl e)
        · exact .inr (Nat.le_of_lt (hrk _ _ e.1))
      · rcases e with e | ⟨e1, e2, e3⟩
        · exact absurd (.inl e) hb
        · exact ⟨e2, fun e => hb (.inr ⟨e1, by unfold par at e2 ⊢; rw [e]; exact e2, by rw [e]; exact e3⟩)⟩
    sup := (hne _ hxc).trans h.sup, cont := by rw [hne _ hxc]; exact h.cont
    tag := (hts _ hxc).mpr h.tag, kid := h.kid
    pl := fun d e1 e2 => by
      by_cases hd : d = c
      · subst hd; rw [hp1]; nofun
      · have e2 : upd F.done c true d = true := e2
        rw [upd_ne _ _ hd] at e2
        have := h.pl d e1 e2
        unfold par at this ⊢; rw [hne d hd]; exact this
    cl := fun e => by
      have C := h.cl (by omega)
      refine ⟨hmv.trans C.mv, fun c' d e1 e2 e3 e4 => ?_, fun d e3 e4 => ?_, fun d e3 e4 e5 => ?_⟩
      · show upd F.done c true d = true
        by_cases hd : d = c
        · subst hd; rw [upd_same]
        · rw [upd_ne _ _ hd]
          have e3 : upd F.done c true c' = true := e3
          by_cases hc' : c' = c
          · subst hc'
            cases hdd : F.done d with
            | true => rfl
            | false =>
              have := hmin d (h.kid ▸ e2) hdd hd
              have e4 : idx ord F d < idx ord F c' := e4
              omega
          · rw [upd_ne _ _ hc'] at e3; exact C.seg c' d e1 e2 e3 e4
      · have e4 : upd F.done c true d = false := e4
        have hd : d ≠ c := fun e => by subst e; rw [upd_same] at e4; cases e4
        rw [upd_ne _ _ hd] at e4
        obtain ⟨⟨w', e5, e6⟩, e7⟩ := C.vis d e3 e4
        exact ⟨⟨w', e5, e6.imp (hne d hd).trans fun e6 => ⟨(hts d hd).mpr e6.1, by unfold par at e6 ⊢; rw [hne d hd]; exact e6.2⟩⟩,
          fun e => e7 (by unfold par at e ⊢; rw [← hne d hd]; exact e)⟩
      · have e4 : upd F.done c true d = false := e4
        have hd : d ≠ c := fun e => by subst e; rw [upd_same] at e4; cases e4
        rw [upd_ne _ _ hd] at e4
        exact (C.late d e3 e4 e5).trans (by rw [hne d hd])
    tk := h.tk.trans h.relb.toCore tk1 (Nat.le_refl _)
    tn := fun z => ⟨(h.tn z).1.step hrel.toCore tk1, (h.tn z).2.trans (tn1 z) tk1⟩ }

/-- Once around in Phase 3: the child is as it was when collected. -/
theorem place_one2 (hrk : ∀ a c, w.kid a c = true → rk c < rk a) {Lb K pos mk ms} {tx : Tx n α} {outer : Caller n α}
    (hms : ms.length = depth outer) {L : Live n α} {F : Frame n α} {c : Fin n} (h : MdP Z ord rk t w Lb K pos mk ms L F) (hpc : L.pc = .phase3 tx outer F)
    (hmv : L.moved = mk) (hc : Frame.next ord F = some c) (ho : F.org c = some (L.mem.link c)) :
    ∃ L1, next ord L = some (L1, .silent) ∧ L1.pc = .phase3 tx outer { F with done := upd F.done c true } ∧
      MdP Z ord rk t w Lb K pos mk ms L1 { F with done := upd F.done c true } := by
  obtain ⟨hkc', hdc, _⟩ := next_some hc
  have hkc := hkc'; rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hxc : F.node ≠ c := fun e => by rw [← e] at hcx; exact Nat.lt_irrefl _ hcx
  have hxl : Latest L.mem F.node F.new := .own h.cont
  have hl := h.good.latest
  obtain ⟨L1, h1, h2, h3, h4, h5, h6, h7⟩ := next_place hpc (by rw [h.marks, hmv]) hms hc ho hkc' hdc
  have hg1 := h.good.next h1
  refine ⟨L1, h1, h2, ?_⟩
  obtain ⟨g, _, hF⟩ := h.good.phase3 hpc
  obtain ⟨w', k1, k2, _⟩ := hF.kids c hkc'
  rw [ho] at k1; cases k1
  have hser : ∀ {f : Fin n → Nat}, L1.ser = f → (f = L.ser ∨ f = upd L.ser c L.me) → SerOK L1 := fun e e' => by
    refine ⟨fun b => ?_, by rw [h4, h5]; exact h.ser.2⟩
    rw [e, h4]
    rcases e' with e' | e' <;> rw [e']
    · exact h.ser.1 b
    · by_cases hb : b = c
      · subst hb; rw [upd_same]; exact h.ser.2
      · rw [upd_ne _ _ hb]; exact h.ser.1 b
  have hnp : F.new.sub c = .null → ∃ p, par L.mem c = some p := fun a1 => by
    rcases k2 with ⟨_, p, keep, k, _⟩ | ⟨s, k, _⟩
    · exact ⟨p, par_ref k⟩
    · rw [a1] at k; cases k
  rcases h7 with ⟨a1, a2, a3, a4⟩ | ⟨a3, a4⟩
  · -- the slot is null, and the node is tagged already
    have htg : L1.tg = L.tg := by unfold Live.tg; rw [a4, h5]
    obtain ⟨p, hp⟩ := hnp a1
    exact h.place hrk hc hg1 (hser a4 (.inl rfl)) h3 h5 h6 (by rw [a3, htg]; exact .refl) (fun _ _ => by rw [a3]) (fun _ _ => by rw [htg])
      (by rw [htg]; exact a2) (fun _ => by rw [htg]) ⟨p, by rw [a3]; exact hp, .inr hp⟩ fun _ => ⟨by rw [a3], fun _ => a2⟩
  · have htc : L1.tg c := by unfold Live.tg; rw [a4, upd_same, h5]
    have hts : ∀ b, b ≠ c → (L1.tg b ↔ L.tg b) := fun b hb => by unfold Live.tg; rw [a4, upd_ne _ _ hb, h5]
    have hne : ∀ b, b ≠ c → L1.mem.link b = L.mem.link b := fun b hb => by rw [a3, set_ne hb]
    have hlc : L1.mem.link c = L.mem.link c → (L1.tg c ↔ L.tg c) := fun e => by
      rw [a3, set_same] at e
      have := h.good.old c; rw [← e] at this; exact absurd this (Nat.lt_irrefl _)
    by_cases hs : F.new.sub c = .null
    · rw [ite_eq_left hs] at a3
      obtain ⟨p, hp⟩ := hnp hs
      have hmono : Mono L.mem L.tg L1.mem L1.tg := by
        rw [a3]; exact mono_same fun b hb => by
          by_cases e : b = c
          · subst e; exact htc
          · exact (hts b e).mpr hb
      exact h.place hrk hc hg1 (hser a4 (.inr rfl)) h3 h5 h6 hmono hne hts htc hlc ⟨p, by rw [a3]; exact (par_same c).trans hp, .inr hp⟩
        fun hb => ⟨by rw [a3]; exact par_same c, fun z => ((h.tn z).1 c _ ho).2 rfl hs (kept_same.mp (by rw [a3] at hb; exact hb))⟩
    · rw [ite_eq_right hs] at a3
      obtain ⟨s, hsl, hgot⟩ : ∃ s, F.new.sub c = .pkt s ∧ ((L.mem.link c).content = .own s ∨ ∃ keep, (L.mem.link c).content = .ref F.node keep) := by
        rcases k2 with ⟨k, _⟩ | ⟨s, k, _, k'⟩
        · exact absurd k hs
        · exact ⟨s, k, k'⟩
      have hcl : Latest L.mem c s := by
        rcases hgot with k | ⟨keep, k⟩
        · exact .own k
        · exact .inside k hxl hsl
      obtain ⟨hmono, _⟩ := mono_ref (tg := L.tg) (tg' := L1.tg) hcl h.cont hxc hsl (fun b p _ => hl p) ((hts _ hxc).mpr h.tag) hts
      rw [← a3] at hmono
      exact h.place hrk hc hg1 (hser a4 (.inr rfl)) h3 h5 h6 hmono hne hts htc hlc ⟨_, by rw [a3, par_set]; rfl, .inl rfl⟩
        fun hb => absurd rfl ((kept_ref hcl h.cont hxc hsl fun b p _ => hl p).mp (by rw [a3] at hb; exact hb)).2

/-- The beginning of collecting again. -/
theorem MdP.again {Lb K pos mk ms} {L L1 : Live n α} {F : Frame n α} (h : MdP Z ord rk t w Lb K pos mk ms L F)
    (hg : Good t w L1) (hs : SameBut L L1) (hmk : L1.marks = L.moved :: ms) {pos1 : Nat}
    (hv : ∀ d, w.kid F.node d = true → pos1 ≤ idx ord F d → Took' L F d) :
    Md Z ord rk t w Lb L.mu pos1 L.moved ms L1 { F with done := fun _ => false } := by
  have hmu : L1.mu = L.mu := by unfold Live.mu; rw [hs.mem, hs.tg]
  exact {
    good := hg, ser := hs.serOK h.ser, marks := hmk, slot := h.slot, le := by omega, relb0 := h.relb0
    relb := by
      have : Ex w L1 { F with done := fun _ => false } = Ex w L F := by unfold Ex; rw [hs.mem]
      rw [this]
      exact h.relb.comp (E' := fun _ => False) h.relb0 hs.rl (Nat.le_refl _) (fun b hb => .inl hb) fun _ b hb => ⟨id, fun e => absurd e hb⟩
    cur := ⟨F.new, by rw [hs.mem]; exact h.cont, fun _ _ => rfl⟩
    kid := h.kid
    cl := fun _ => ⟨hs.moved, by rw [hs.mem]; exact h.sup, by rw [hs.tg]; exact h.tag, fun _ _ _ _ e => (by cases e), fun d h1 h2 => by
      have h2 := h2.resolve_left (fun e => by cases e)
      have := hv d h1 h2
      unfold Took' at this ⊢; rw [hs.mem, hs.tg]; exact this, fun _ _ e => (by cases e)⟩
    tk := h.tk.trans h.relb.toCore hs.tk (Nat.le_refl _)
    tn := fun z => ⟨(h.tn z).1.step (hs.rel (rk := rk) (R := rk F.node) (E := fun _ => False)).toCore (hs.tk (rk := rk) (R := rk F.node)),
      (h.tn z).2.trans hs.tn (hs.tk (rk := rk) (R := rk F.node))⟩ }

/-- How Phase 3 can end. -/
def Out2 (Z : Prop) (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (Lb : Live n α) (K pos : Nat)
    (ms : List Nat) (tx : Tx n α) (outer : Caller n α) (x : Fin n) (L1 : Live n α) : Prop :=
  (∃ F1, Rd Z ord rk t w tx outer x ms Lb L1 F1) ∨ Fl Z rk t w tx outer x ms Lb K L1 ∨
  ∃ F1 K1 pos1 mk, L1.pc = .collect tx outer F1 ∧ F1.node = x ∧ Md Z ord rk t w Lb K1 pos1 mk ms L1 F1 ∧ (K1 < K ∨ (K1 ≤ K ∧ pos1 < pos))

theorem phase3' (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) {Lb K pos mk ms} {tx : Tx n α}
    {outer : Caller n α} (hms : ms.length = depth outer) : ∀ (N : Nat) {L : Live n α} {F : Frame n α}, undone F ≤ N →
      MdP Z ord rk t w Lb K pos mk ms L F → L.pc = .phase3 tx outer F →
      ∃ L1, Reach ord L L1 ∧ Out2 Z ord rk t w Lb K pos ms tx outer F.node L1 := by
  intro N
  induction N with
  | zero | succ N ih =>
    intro L F hN h hpc
    have hle := h.le
    -- if `μ` has decreased, the position starts over
    have big : L.mu < K → (L.moved ≠ mk ∨ ∃ c, Frame.next ord F = some c ∧
        F.org c ≠ some (L.mem.link c) ∧ L.tg c) → ∃ L1, Reach ord L L1 ∧ Out2 Z ord rk t w Lb K pos ms tx outer F.node L1 := fun hmu hw => by
      obtain ⟨L1, h1, h2, h3, h4⟩ := next_again (ord := ord) hpc h.marks (hw.imp Ne.symm fun ⟨c, a, b, d⟩ => ⟨c, a, b, d, h.sup⟩)
      refine ⟨L1, .one h1, .inr (.inr ⟨_, _, (ord F.node).length + 1, _, h3, rfl, h.again (h.good.next h1) h2 h4 fun d _ hp => ?_, .inl hmu⟩)⟩
      have : idx ord F d ≤ (ord F.node).length := List.idxOf_le_length
      omega
    by_cases hmv : L.moved = mk
    · cases hc : Frame.next ord F with
      | none =>
        have hall := next_none (fun c hc => hord _ _ (h.kid ▸ hc)) hc
        exact ⟨L, .refl, .inl ⟨F, ⟨h.good, h.ser, hpc, rfl, hc, hall, by rw [h.marks, hmv], h.sup, h.cont, h.tag,
          h.relb.weaken fun b hb => hb.resolve_right fun e => h.pl b e.1 (hall b (h.kid ▸ e.1)) e.2.1, h.tk, fun z => (h.tn z).2⟩⟩⟩
      | some c =>
        obtain ⟨hkc', hdc, _⟩ := next_some hc
        have hkc := hkc'; rw [h.kid] at hkc
        by_cases ho : F.org c = some (L.mem.link c)
        · obtain ⟨L1, h1, h3, h4⟩ := place_one2 hrk hms h hpc hmv hc ho
          have hu := undone_lt (F := F) (F1 := { F with done := upd F.done c true }) rfl rfl hkc' hdc
          first
            | (exfalso; omega)
            | (obtain ⟨L2, r2, h5⟩ := ih (F := { F with done := upd F.done c true }) (by omega) h4 h3
               exact ⟨L2, .head h1 r2, h5⟩)
        · by_cases hk : L.mu = K
          · have C := h.cl hk
            have ht : L.tg c := by
              obtain ⟨⟨w', h1, h2⟩, _⟩ := C.vis c hkc hdc
              exact (h2.resolve_left fun h2 => ho (by rw [h1, h2])).1
            -- the position moves forward
            obtain ⟨L1, h1, h2, h3, h4⟩ := next_again (ord := ord) hpc h.marks (.inr ⟨c, hc, ho, ht, h.sup⟩)
            refine ⟨L1, .one h1, .inr (.inr ⟨_, _, idx ord F c, _, h3, rfl, h.again (h.good.next h1) h2 h4 fun d hd hp => ?_, .inr ⟨hle, ?_⟩⟩)⟩
            · refine C.vis d hd ?_
              cases e : F.done d with
              | false => rfl
              | true =>
                rcases Nat.lt_or_eq_of_le hp with hp | hp
                · rw [C.seg d c hd hkc e hp] at hdc; cases hdc
                · have := idx_inj (hord _ _ hkc) hp
                  subst this; rw [e] at hdc; cases hdc
            · exact Nat.lt_of_not_le fun hp => ho (C.late c hkc hdc hp)
          · have hlt : L.mu < K := by omega
            by_cases ht : L.tg c
            · exact big hlt (.inr ⟨c, hc, ho, ht⟩)
            · obtain ⟨L1, h1, h2, h3, h4⟩ := next_lost hpc (by rw [h.marks, hmv]) hms hc ho fun e => ht e.1
              refine ⟨L1, .one h1, .inr (.inl ⟨h.good.next h1, h2.serOK h.ser, h3, h4, ?_, ?_, h.tk.trans h.relb.toCore h2.tk (Nat.le_refl _),
                fun z => (h.tn z).2.trans h2.tn (h2.tk (rk := rk) (R := rk F.node)), next_col h1 (by rw [hpc]; nofun) (by rw [hpc]; nofun)⟩)⟩
              · unfold Live.mu; rw [h2.mem, h2.tg]; exact hlt
              · exact h.relb.toCore.trans h.relb0 (h2.rel (R := rk F.node) (E := fun _ => False)).toCore (Nat.le_refl _)
    · exact big (Nat.lt_of_le_of_ne hle fun e => hmv (h.cl e).mv) (.inl hmv)

theorem Fl.up {tx : Tx n α} {outer : Caller n α} {x ms} {Lb L : Live n α} {K K' : Nat} (h : Fl Z rk t w tx outer x ms Lb K L) (hK : K ≤ K') :
    Fl Z rk t w tx outer x ms Lb K' L := { h with less := Nat.lt_of_lt_of_le h.less hK }

/-- One pass after another. -/
theorem passes' (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a)
    {Lb : Live n α} {ms : List Nat} {tx : Tx n α} {outer : Caller n α} (hms : ms.length = depth outer) {x : Fin n}
    (act : ∀ c, w.kid x c = true → Acts ord rk t w c) :
    ∀ (N M : Nat) {L : Live n α} {F : Frame n α} {K pos mk : Nat}, K ≤ N → pos ≤ M → F.node = x →
      Md Z ord rk t w Lb K pos mk ms L F → L.pc = .collect tx outer F →
      ∃ L1, Reach ord L L1 ∧ ((∃ F1, Rd Z ord rk t w tx outer x ms Lb L1 F1) ∨ Fl Z rk t w tx outer x ms Lb K L1) := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N IHN =>
  intro M
  induction M using Nat.strongRecOn with
  | ind M IHM =>
  intro L F K pos mk hN hM hx h hpc
  subst hx
  obtain ⟨L1, r1, h1⟩ := phase1' hrk hms _ (Nat.le_refl _) act h hpc
  rcases h1 with ⟨F1, h1, h2, h3, h4⟩ | h1
  · obtain ⟨L2, r2, h5⟩ := phase2' hrk hord hms h2 h1 h4
    rcases h5 with ⟨F2, h5, h6, h7⟩ | h5
    · obtain ⟨L3, r3, h8⟩ := phase3' hrk hord hms _ (Nat.le_refl _) h6 h5
      rw [h7, h3] at h8
      have hr := (r1.trans r2).trans r3
      rcases h8 with h8 | h8 | ⟨F3, K3, pos3, mk3, h9, h10, h11, h12⟩
      · exact ⟨L3, hr, .inl h8⟩
      · exact ⟨L3, hr, .inr h8⟩
      · have hK : K3 ≤ K := by omega
        have : ∃ L1, Reach ord L3 L1 ∧ ((∃ F1, Rd Z ord rk t w tx outer F.node ms Lb L1 F1) ∨ Fl Z rk t w tx outer F.node ms Lb K3 L1) := by
          rcases h12 with h12 | ⟨h12, h13⟩
          · exact IHN K3 (by omega) pos3 (Nat.le_refl _) (Nat.le_refl _) h10 h11 h9
          · exact IHM pos3 (by omega) (by omega) (Nat.le_refl _) h10 h11 h9
        obtain ⟨L4, r4, h14⟩ := this
        exact ⟨L4, hr.trans r4, h14.imp id fun h => h.up hK⟩
    · rw [h3] at h5; exact ⟨L2, r1.trans r2, .inr h5⟩
  · exact ⟨L1, r1, .inr h1⟩

/-- `bundle(x)` always gets to just before Phase 4, or μ decreases and it gives up. -/
theorem acts_all (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) :
    ∀ (N : Nat) (x : Fin n), rk x ≤ N → Acts ord rk t w x := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N IH =>
  intro x hN tx outer ms L q hpc hx htx hmk hms hg hs
  have act : ∀ c, w.kid x c = true → Acts ord rk t w c := fun c hc =>
    IH (rk c) (by have := hrk _ _ hc; omega) c (Nat.le_refl _)
  have hM : Md True ord rk t w L L.mu ((ord x).length + 1) L.moved ms L (.begin x (L.mem.link x) q) := {
    good := hg, ser := hs, marks := hmk, slot := fun _ _ e => (by cases e), le := Nat.le_refl _, relb := .refl, relb0 := hg.old
    cur := ⟨q, hx, fun _ _ => rfl⟩, kid := hg.kid (.own hx)
    cl := fun _ => ⟨rfl, rfl, htx, fun _ _ _ _ e => (by cases e), fun d _ e => by
      have h1 := e.resolve_left (fun e => by cases e)
      have h2 : idx ord (.begin x (L.mem.link x) q) d ≤ (ord x).length := List.idxOf_le_length
      omega, fun _ _ e => (by cases e)⟩
    tk := .refl, tn := fun _ => ⟨fun _ _ e => (by cases e), .refl⟩ }
  exact passes' hrk hord hms act _ _ (Nat.le_refl _) (Nat.le_refl _) rfl hM hpc
end KameLive
