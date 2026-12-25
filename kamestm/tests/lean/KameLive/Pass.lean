import KameLive.Collect
/-!
Proof (10): the whole of Phase 1, Phase 2 and Phase 3.  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-- The number of children not done yet. -/
noncomputable def undone (F : Frame n α) : Nat := ((List.finRange n).map fun d => one (F.new.kid d = true ∧ F.done d = false)).sum

theorem undone_lt {F F1 : Frame n α} {c} (h1 : F1.new.kid = F.new.kid) (h2 : F1.done = upd F.done c true) (h3 : F.new.kid c = true)
    (h4 : F.done c = false) : undone F1 < undone F := by
  refine sum_lt (b := c) ?_ (List.mem_finRange c) fun d _ => one_le fun h => ?_
  · show one _ < one _
    rw [one_true (P := F.new.kid c = true ∧ F.done c = false) ⟨h3, h4⟩,
      one_false (P := F1.new.kid c = true ∧ F1.done c = false) fun h => by rw [h2, upd_same] at h; cases h.2]
    exact Nat.one_pos
  · rw [h1, h2] at h
    refine ⟨h.1, ?_⟩
    by_cases e : d = c
    · subst e; exact h4
    · have := h.2; rwa [upd_ne _ _ e] at this

/-- Phase 1: collects every child, or gives up. -/
theorem phase1 (hrk : ∀ a c, w.kid a c = true → rk c < rk a) {S0 Lb Lp pos ms} {tx : Tx n α} {outer : Caller n α}
    (hms : ms.length = depth outer) : ∀ (N : Nat) {L : Live n α} {F : Frame n α}, undone F ≤ N → (∀ c, w.kid F.node c = true → ActAt ord rk t w c) →
      Mid ord rk t w S0 Lb Lp pos ms L F → L.pc = .collect tx outer F →
      ∃ L1, Reach ord L L1 ∧ ((∃ F1, L1.pc = .collect tx outer F1 ∧ Mid ord rk t w S0 Lb Lp pos ms L1 F1 ∧ F1.node = F.node ∧ Frame.next ord F1 = none) ∨
        Fail rk t w tx outer F.node ms Lb L1) := by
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
      obtain ⟨L1, r1, h3⟩ := collect_one hrk (act c (h.kid ▸ h1)) hms _ (Nat.le_refl _) h hpc e
      rcases h3 with ⟨F1, h3, h4, h5, h6⟩ | h3
      · have := undone_lt (F := F) (F1 := F1) (by rw [h4.kid, h5, h.kid]) h6 h1 h2
        obtain ⟨L2, r2, h7⟩ := ih (F := F1) (by omega) (by rw [h5]; exact act) h4 h3
        rw [h5] at h7; exact ⟨L2, r1.trans r2, h7⟩
      · exact ⟨L1, r1, .inr h3⟩

/-! ## Inside Phase 3 -/

structure MidP (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (S0 : Fin n → Prop) (Lb Lp : Live n α) (pos : Nat)
    (ms : List Nat) (L : Live n α) (F : Frame n α) : Prop where
  good : Good t w L
  ser : SerOK L
  t2 : T2 L
  marks : L.marks = Lp.moved :: ms
  rel : Rel rk (rk F.node) (Ex w L F) Lp L
  rel0 : ∀ a, (Lp.mem.link a).id < Lp.mem.next
  relb : Rel rk (rk F.node) (Ex w L F) Lb L
  relb0 : ∀ a, (Lb.mem.link a).id < Lb.mem.next
  K0le : kap Lp.mem ≤ kap Lb.mem
  sup : L.mem.link F.node = F.sup
  cont : (L.mem.link F.node).content = .own F.new
  tag : L.tg F.node
  kid : F.new.kid = w.kid F.node
  orgOld : ∀ d w', F.org d = some w' → w'.id < L.mem.next
  org : ∀ d, w.kid F.node d = true → F.org d ≠ none
  seg : ∀ c d, w.kid F.node c = true → w.kid F.node d = true → F.done c = true → idx ord F d < idx ord F c → F.done d = true
  ag : ∀ d, w.kid F.node d = true → F.org d = some (L.mem.link d) → Fit L F d
  tagd : ∀ d s, w.kid F.node d = true → F.org d = some (L.mem.link d) → par L.mem d = none → F.new.sub d = .pkt s →
    s.missing = true → L.tg d
  pl : ∀ d, w.kid F.node d = true → F.done d = true → par L.mem d ≠ none ∧ L.H d
  vis : kap L.mem = kap Lp.mem → L.moved = Lp.moved → ∀ d, w.kid F.node d = true → F.done d = false → Seen L F d
  late : kap L.mem = kap Lp.mem → L.moved = Lp.moved → ∀ d, w.kid F.node d = true → F.done d = false → pos ≤ idx ord F d →
    F.org d = some (L.mem.link d)
  kk : kap L.mem = kap Lb.mem → ∀ b, L.H b → S0 b ∨ Closed w L.mem L.tg b ∨ b = F.node

/-- Phase 2: writes the packets collected.  Gives up if the node itself has changed (then κ has decreased). -/
theorem phase2 (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) {S0 Lb Lp pos ms} {tx : Tx n α}
    {outer : Caller n α} (hms : ms.length = depth outer) {L : Live n α} {F : Frame n α} (h : Mid ord rk t w S0 Lb Lp pos ms L F)
    (hpc : L.pc = .collect tx outer F) (hn : Frame.next ord F = none) :
    ∃ L1, Reach ord L L1 ∧ ((∃ F1, L1.pc = .phase3 tx outer F1 ∧ MidP ord rk t w S0 Lb Lp pos ms L1 F1 ∧ F1.node = F.node) ∨
        Fail rk t w tx outer F.node ms Lb L1) := by
  by_cases hsup : L.mem.link F.node = F.sup
  · have hall := next_none (fun c hc => hord _ _ (h.kid ▸ hc)) hn
    obtain ⟨L1, h1, h2, h3, h4, h5, h6, h7, h8⟩ := next_phase2 hpc hn hsup hall (by rw [h.marks]; simp [hms])
    have hg1 := h.good.next h1
    have hl := h.good.latest
    obtain ⟨qs, hx1, hx2⟩ := h.cur
    have hxl : Latest L.mem F.node qs := .own hx1
    have hall' : ∀ d, w.kid F.node d = true → F.done d = true := fun d hd => hall d (h.kid ▸ hd)
    have hkx : ∀ d, w.kid F.node d = true → d ≠ F.node := fun d hd e => by have := hrk _ _ hd; rw [e] at this; omega
    have htx : L1.tg F.node := by unfold Live.tg; rw [h4, upd_same, h6]
    have hts : ∀ b, b ≠ F.node → (L1.tg b ↔ L.tg b) := fun b hb => by unfold Live.tg; rw [h4, upd_ne _ _ hb, h6]
    have hts' : ∀ b, L1.tg b ↔ L.tg b := fun b => by
      by_cases hb : b = F.node
      · subst hb; exact ⟨fun _ => h.tag, fun _ => htx⟩
      · exact hts b hb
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
      · subst e; rw [h2, par_set, h.own]; rfl
      · unfold par; rw [hne b e]
    have hcont : (L1.mem.link F.node).content = .own (F.new.mark true) := by rw [h2, set_same]
    have hrel : Rel rk (rk F.node) (fun b => b = F.node) L L1 := by
      refine ⟨⟨hmono, h6, fun b _ => hts' b, by omega, fun e => absurd h7 e, fun b q e1 e2 => ⟨q, ?_, rfl⟩⟩, fun _ =>
        ⟨fun r _ _ e3 => hne r ?_, fun b _ _ _ _ _ => hpar b, fun b hb _ _ => hne b hb, fun _ b hb => .inl (hne b hb)⟩⟩
      · rw [hne b fun e => by subst e; omega]; exact e1
      · exact fun e => by subst e; omega
    let F1 : Frame n α := { F with sup := L1.mem.link F.node, new := F.new.mark true, done := fun _ => false }
    have hR : ∀ {L0 : Live n α}, (∀ a, (L0.mem.link a).id < L0.mem.next) → Rel rk (rk F.node) (Ex w L F) L0 L →
        Rel rk (rk F1.node) (Ex w L1 F1) L0 L1 := fun h0 hr => by
      refine hr.comp h0 hrel (Nat.le_refl _) fun _ b hb => ⟨fun e => hb (.inl e), fun e => ?_⟩
      rcases e with e | ⟨e1, e2, e3⟩
      · exact absurd (.inl e) hb
      · exact absurd (.inr ⟨e1, (hpar b).trans e2, by show F.org b = _; rw [e3, hne b (hkx b e1)]⟩) hb
    have hfit : ∀ d, w.kid F.node d = true → Fit L F d → Fit L1 F1 d := fun d _ hf =>
      ⟨fun e => hf.1 ((hpar d).symm.trans e), fun e => hmono.home _ (hf.2 e)⟩
    have horg : ∀ d, w.kid F.node d = true → F.org d = some (L1.mem.link d) → F.org d = some (L.mem.link d) := fun d hd e => by
      rw [e, hne d (hkx d hd)]
    refine ⟨L1, .one h1, .inl ⟨F1, h3, ?_, rfl⟩⟩
    exact {
      good := hg1, t2 := h.t2.of hmono.home fun a => by
        by_cases e : a = F.node
        · subst e; exact .inr (.inl ((hpar _).trans h.own))
        · exact .inl ⟨hne a e, (hts' a).mp⟩
      ser := ⟨fun b => by
        rw [h4, h5]; by_cases e : b = F.node
        · subst e; rw [upd_same]; exact h.ser.2
        · rw [upd_ne _ _ e]; exact h.ser.1 b, by rw [h5, h6]; exact h.ser.2⟩
      marks := h8.trans h.marks, rel0 := h.rel0, relb0 := h.relb0, K0le := h.K0le, rel := hR h.rel0 h.rel, relb := hR h.relb0 h.relb
      sup := rfl, cont := hcont, tag := htx, kid := h.kid
      orgOld := fun d w' e => Nat.lt_of_lt_of_le (h.orgOld d w' e) hmono.next
      org := fun d hd => h.fin d (hall' d hd)
      seg := fun _ _ _ _ e => (by cases e)
      ag := fun d hd e => hfit d hd (h.ag d hd (horg d hd e))
      tagd := fun d s hd e1 e2 e3 e4 => (hts' d).mpr (h.tagd d s hd (horg d hd e1) ((hpar d).symm.trans e2) e3 e4)
      pl := fun _ _ e => (by cases e)
      vis := fun e1 e2 d hd _ => by
        have g1 := h.rel.kap; have g2 := hmono.kap
        obtain ⟨⟨w', h9, h10⟩, h11⟩ := h.vis (by omega) (h7.symm.trans e2) d hd (.inl (hall' d hd))
        exact ⟨⟨w', h9, h10.imp (fun h => (hne d (hkx d hd)).trans h) fun h => ⟨(hts' d).mpr h.1, by rw [hpar]; exact h.2⟩⟩, hfit d hd h11⟩
      late := fun e1 e2 d hd _ hp => by
        have g1 := h.rel.kap; have g2 := hmono.kap
        exact (h.late (by omega) (h7.symm.trans e2) d hd (hall' d hd) hp).trans (by rw [hne d (hkx d hd)])
      kk := fun e b hb => by
        have g1 := h.rel.kap; have g2 := hmono.kap; have g3 := h.K0le
        have hb' := hmono.home_back (by omega) hpar (fun b _ => (hts' b).mp) hb
        rcases h.kk (by omega) b hb' with g4 | g4 | g4 | ⟨y, g4, g5, _⟩
        · exact .inl g4
        · exact .inr (.inl (g4.mono hmono.home))
        · exact .inr (.inr g4)
        · exact absurd g5 (h.fin y (hall' y g4)) }
  · obtain ⟨L1, h1, h2, h3, h4⟩ := next_stale hpc hn hsup h.marks hms
    refine ⟨L1, .one h1, .inr ⟨h.good.next h1, h3.serOK h.ser, h3.t2 h.t2, h2, h4, ?_, ?_⟩⟩
    · rw [h3.mem]
      have := h.rel.kap; have := h.K0le
      have : kap L.mem ≠ kap Lp.mem := fun e => hsup (h.sup e)
      omega
    · exact h.relb.toCore.trans h.relb0 (h3.rel (R := rk F.node) (E := fun _ => False)).toCore (Nat.le_refl _)
/-- Phase 3 has attached the child `c`, or has checked it. -/
theorem MidP.place {S0 Lb Lp pos ms} {L L1 : Live n α} {F : Frame n α} {c : Fin n} (h : MidP ord rk t w S0 Lb Lp pos ms L F)
    (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hc : Frame.next ord F = some c) (hg1 : Good t w L1) (hs1 : SerOK L1)
    (hmk : L1.marks = L.marks) (hme : L1.me = L.me) (hmv : L1.moved = L.moved) (hmono : Mono L.mem L.tg L1.mem L1.tg)
    (hne : ∀ b, b ≠ c → L1.mem.link b = L.mem.link b) (hts : ∀ b, b ≠ c → (L1.tg b ↔ L.tg b)) (htc : L1.tg c)
    (hlc : L1.mem.link c = L.mem.link c → (L1.tg c ↔ L.tg c) ∧ Fit L F c) (hHc : L1.H c)
    (hput : ∃ p, par L1.mem c = some p ∧ (p = F.node ∨ par L.mem c = some p))
    (hU : par L1.mem c = par L.mem c ∨ par L.mem c = none ∨ par L.mem c = some F.node)
    (hnew : kap L1.mem = kap L.mem → ∀ b, L1.H b → L.H b ∨ Closed w L1.mem L1.tg b) :
    MidP ord rk t w S0 Lb Lp pos ms L1 { F with done := upd F.done c true } := by
  obtain ⟨hkc', hdc, hmin⟩ := next_some hc
  have hkc := hkc'; rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hxc : F.node ≠ c := fun e => by rw [← e] at hcx; exact Nat.lt_irrefl _ hcx
  have hown : par L.mem F.node = none := par_own h.cont
  obtain ⟨p, hp1, hp2⟩ := hput
  have hrel : Rel rk (rk F.node) (fun _ => False) L L1 := by
    refine ⟨⟨hmono, hme, fun b e => ?_, by omega, fun e => absurd hmv e, fun b q e1 e2 => ⟨q, ?_, rfl⟩⟩, fun _ =>
      ⟨fun r _ _ e3 => hne r ?_, fun b r hb e1 e2 e3 => ?_, fun b _ _ e2 => hne b ?_, fun _ b _ => ?_⟩⟩
    · by_cases hb : b = c
      · subst hb; exact (hlc e).1
      · exact hts b hb
    · rw [hne b fun e => by subst e; omega]; exact e1
    · exact fun e => by subst e; omega
    · by_cases hbc : b = c
      · subst hbc
        rcases hU with e | e | e
        · exact e
        · rw [hb.own_eq e] at hcx; omega
        · cases hb with
          | refl => rw [e1] at e; cases e
          | up e4 _ e5 => rw [e] at e4; cases e4; rw [e5.own_eq hown] at e3; omega
      · unfold par; rw [hne b hbc]
    · exact fun e => by subst e; rw [hp1] at e2; cases e2
    · by_cases hbc : b = c
      · subst hbc; exact .inr ⟨htc, p, hp1, hp2.imp (fun e => by rw [e]; exact Nat.le_refl _) id⟩
      · exact .inl (hne b hbc)
  have hR : ∀ {L0 : Live n α}, (∀ a, (L0.mem.link a).id < L0.mem.next) → Rel rk (rk F.node) (Ex w L F) L0 L →
      Rel rk (rk F.node) (Ex w L1 { F with done := upd F.done c true }) L0 L1 := fun h0 hr => by
    refine hr.comp h0 hrel (Nat.le_refl _) fun _ b hb => ⟨id, fun e => ?_⟩
    rcases e with e | ⟨e1, e2, e3⟩
    · exact absurd (.inl e) hb
    · exact ⟨e2, fun e => hb (.inr ⟨e1, by unfold par at e2 ⊢; rw [e]; exact e2, by rw [e]; exact e3⟩)⟩
  have hfit : ∀ d, d ≠ c → Fit L F d → Fit L1 { F with done := upd F.done c true } d := fun d hd hf =>
    ⟨fun e => hf.1 (by unfold par at e ⊢; rw [← hne d hd]; exact e), fun e => hmono.home _ (hf.2 e)⟩
  have hk1 := h.rel.kap; have hk2 := hmono.kap; have hk3 := h.K0le
  exact {
    good := hg1, ser := hs1, marks := hmk.trans h.marks, rel0 := h.rel0, relb0 := h.relb0, K0le := h.K0le
    t2 := h.t2.of hmono.home fun a => by
      by_cases e : a = c
      · subst e; exact .inr (.inr hHc)
      · exact .inl ⟨hne a e, (hts a e).mp⟩
    rel := hR h.rel0 h.rel, relb := hR h.relb0 h.relb
    sup := (hne _ hxc).trans h.sup, cont := by rw [hne _ hxc]; exact h.cont
    tag := (hts _ hxc).mpr h.tag, kid := h.kid
    orgOld := fun d w' e => Nat.lt_of_lt_of_le (h.orgOld d w' e) hmono.next
    org := h.org
    seg := fun c' d e1 e2 e3 e4 => by
      show upd F.done c true d = true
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
        · rw [upd_ne _ _ hc'] at e3; exact h.seg c' d e1 e2 e3 e4
    ag := fun d e1 e2 => by
      by_cases hd : d = c
      · subst hd
        have e3 := link_back (hmono.ids d) (h.orgOld d _ e2) rfl
        obtain ⟨_, hf⟩ := hlc e3.symm
        exact ⟨fun e => hf.1 (by unfold par at e ⊢; rw [e3]; exact e), fun e => hmono.home _ (hf.2 e)⟩
      · exact hfit d hd (h.ag d e1 (by rw [← hne d hd]; exact e2))
    tagd := fun d s e1 e2 e3 e4 e5 => by
      by_cases hd : d = c
      · subst hd; exact htc
      · exact (hts d hd).mpr (h.tagd d s e1 (by rw [← hne d hd]; exact e2) (by unfold par at e3 ⊢; rw [← hne d hd]; exact e3) e4 e5)
    pl := fun d e1 e2 => by
      by_cases hd : d = c
      · subst hd; exact ⟨by rw [hp1]; nofun, hHc⟩
      · have e2 : upd F.done c true d = true := e2
        rw [upd_ne _ _ hd] at e2
        obtain ⟨e3, e4⟩ := h.pl d e1 e2
        exact ⟨by unfold par at e3 ⊢; rw [hne d hd]; exact e3, hmono.home _ e4⟩
    vis := fun e1 e2 d e3 e4 => by
      have e4 : upd F.done c true d = false := e4
      have hd : d ≠ c := fun e => by subst e; rw [upd_same] at e4; cases e4
      rw [upd_ne _ _ hd] at e4
      obtain ⟨⟨w', e5, e6⟩, e7⟩ := h.vis (by omega) (hmv.symm.trans e2) d e3 e4
      exact ⟨⟨w', e5, e6.imp (hne d hd).trans fun e6 => ⟨(hts d hd).mpr e6.1, by unfold par at e6 ⊢; rw [hne d hd]; exact e6.2⟩⟩, hfit d hd e7⟩
    late := fun e1 e2 d e3 e4 e5 => by
      have e4 : upd F.done c true d = false := e4
      have hd : d ≠ c := fun e => by subst e; rw [upd_same] at e4; cases e4
      rw [upd_ne _ _ hd] at e4
      exact (h.late (by omega) (hmv.symm.trans e2) d e3 e4 e5).trans (by rw [hne d hd])
    kk := fun e b hb => by
      rcases hnew (by omega) b hb with e1 | e1
      · exact (h.kk (by omega) b e1).imp id (Or.imp (fun e => e.mono hmono.home) id)
      · exact .inr (.inl e1) }

/-- Once around in Phase 3: the child is as it was when collected. -/
theorem place_one (hrk : ∀ a c, w.kid a c = true → rk c < rk a) {S0 Lb Lp pos ms} {tx : Tx n α} {outer : Caller n α}
    (hms : ms.length = depth outer) {L : Live n α} {F : Frame n α} {c : Fin n} (h : MidP ord rk t w S0 Lb Lp pos ms L F) (hpc : L.pc = .phase3 tx outer F)
    (hmv : L.moved = Lp.moved) (hc : Frame.next ord F = some c) (ho : F.org c = some (L.mem.link c)) :
    ∃ L1, next ord L = some (L1, .silent) ∧ L1.moved = L.moved ∧ L1.pc = .phase3 tx outer { F with done := upd F.done c true } ∧
      MidP ord rk t w S0 Lb Lp pos ms L1 { F with done := upd F.done c true } := by
  obtain ⟨hkc', hdc, hmin⟩ := next_some hc
  have hkc := hkc'; rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hxc : F.node ≠ c := fun e => by rw [← e] at hcx; exact Nat.lt_irrefl _ hcx
  have hown : par L.mem F.node = none := par_own h.cont
  have hxH : L.H F.node := .own hown h.tag
  have hxl : Latest L.mem F.node F.new := .own h.cont
  have hl := h.good.latest
  have hf := h.ag c hkc ho
  obtain ⟨L1, h1, h2, h3, h4, h5, h6, h7⟩ := next_place hpc (by rw [h.marks, hmv]) hms hc ho hkc' hdc
  have hg1 := h.good.next h1
  refine ⟨L1, h1, h6, h2, ?_⟩
  obtain ⟨g, hm, hF⟩ := h.good.phase3 hpc
  obtain ⟨w', k1, k2, k3⟩ := hF.kids c hkc'
  rw [ho] at k1; cases k1
  have hser : ∀ {f : Fin n → Nat}, L1.ser = f → (f = L.ser ∨ f = upd L.ser c L.me) → SerOK L1 := fun e e' => by
    refine ⟨fun b => ?_, by rw [h4, h5]; exact h.ser.2⟩
    rw [e, h4]
    rcases e' with e' | e' <;> rw [e']
    · exact h.ser.1 b
    · by_cases hb : b = c
      · subst hb; rw [upd_same]; exact h.ser.2
      · rw [upd_ne _ _ hb]; exact h.ser.1 b
  rcases h7 with ⟨a1, a2, a3, a4⟩ | ⟨a3, a4⟩
  · -- the slot is null, and the node is tagged already
    have htg : L1.tg = L.tg := by unfold Live.tg; rw [a4, h5]
    have hH : L1.H = L.H := by unfold Live.H; rw [a3, htg]
    have hnp : par L.mem c ≠ none := by
      rcases k2 with ⟨_, p, keep, k, _⟩ | ⟨s, k, _⟩
      · rw [par_ref k]; nofun
      · rw [a1] at k; cases k
    obtain ⟨p, hp⟩ : ∃ p, par L.mem c = some p := by
      cases e : par L.mem c with
      | none => exact absurd e hnp
      | some p => exact ⟨p, rfl⟩
    exact h.place hrk hc hg1 (hser a4 (.inl rfl)) h3 h5 h6 (by rw [a3, htg]; exact .refl) (fun _ _ => by rw [a3]) (fun _ _ => by rw [htg])
      (by rw [htg]; exact a2) (fun _ => ⟨by rw [htg], hf⟩) (by rw [hH]; exact hf.2 a1) ⟨p, by rw [a3]; exact hp, .inr hp⟩ (.inl (by rw [a3]))
      fun _ b hb => .inl (by rw [← hH]; exact hb)
  · have htc : L1.tg c := by unfold Live.tg; rw [a4, upd_same, h5]
    have hts : ∀ b, b ≠ c → (L1.tg b ↔ L.tg b) := fun b hb => by unfold Live.tg; rw [a4, upd_ne _ _ hb, h5]
    have hne : ∀ b, b ≠ c → L1.mem.link b = L.mem.link b := fun b hb => by rw [a3, set_ne hb]
    have hlc : L1.mem.link c = L.mem.link c → (L1.tg c ↔ L.tg c) ∧ Fit L F c := fun e => by
      rw [a3, set_same] at e
      have := h.good.old c; rw [← e] at this; exact absurd this (Nat.lt_irrefl _)
    by_cases hs : F.new.sub c = .null
    · rw [ite_eq_left hs] at a3
      have hnp : ∃ p, par L.mem c = some p := by
        rcases k2 with ⟨_, p, keep, k, _⟩ | ⟨s, k, _⟩
        · exact ⟨p, par_ref k⟩
        · rw [hs] at k; cases k
      obtain ⟨p, hp⟩ := hnp
      have hmono : Mono L.mem L.tg L1.mem L1.tg := by
        rw [a3]; exact mono_same fun b hb => by
          by_cases e : b = c
          · subst e; exact htc
          · exact (hts b e).mpr hb
      have hpar : ∀ b, par L1.mem b = par L.mem b := fun b => by rw [a3]; exact par_same b
      exact h.place hrk hc hg1 (hser a4 (.inr rfl)) h3 h5 h6 hmono hne hts htc hlc (hmono.home _ (hf.2 hs)) ⟨p, (hpar c).trans hp, .inr hp⟩ (.inl (hpar c))
        fun e b hb => .inl (hmono.home_back e hpar (fun b hb hb' => (hts b fun e => by subst e; rw [hp] at hb; cases hb).mp hb') hb)
    · rw [ite_eq_right hs] at a3
      obtain ⟨s, hsl, hgot⟩ : ∃ s, F.new.sub c = .pkt s ∧ ((L.mem.link c).content = .own s ∨ ∃ keep, (L.mem.link c).content = .ref F.node keep) := by
        rcases k2 with ⟨k, _⟩ | ⟨s, k, _, k'⟩
        · exact absurd k hs
        · exact ⟨s, k, k'⟩
      have hcl : Latest L.mem c s := by
        rcases hgot with k | ⟨keep, k⟩
        · exact .own k
        · exact .inside k hxl hsl
      have hU : par L.mem c = none ∨ par L.mem c = some F.node := by
        rcases hgot with k | ⟨keep, k⟩
        · exact .inl (par_own k)
        · exact .inr (par_ref k)
      have hl' : ∀ b p, par L.mem b = some p → ∃ r, Latest L.mem p r := fun b p _ => hl p
      obtain ⟨hmono, hHc⟩ := mono_ref (tg := L.tg) (tg' := L1.tg) hcl h.cont hxc hsl hl' ((hts _ hxc).mpr h.tag) hts
      have hkept := fun b => kept_ref (b := b) hcl h.cont hxc hsl hl'
      rw [← a3] at hmono hHc hkept
      have hp1 : par L1.mem c = some F.node := by rw [a3, par_set]; rfl
      refine h.place hrk hc hg1 (hser a4 (.inr rfl)) h3 h5 h6 hmono hne hts htc hlc hHc ⟨_, hp1, .inl rfl⟩ (.inr hU) fun _ b hb => ?_
      have hparb : ∀ b, b ≠ c → par L1.mem b = par L.mem b := fun b hb => by unfold par; rw [hne b hb]
      by_cases hcH : L.H c
      · left
        induction hb with
        | @own b e1 e2 =>
          have hbc : b ≠ c := fun e => by subst e; rw [hp1] at e1; cases e1
          exact .own ((hparb b hbc).symm.trans e1) ((hts b hbc).mp e2)
        | @up b p e1 e2 _ ih =>
          by_cases hbc : b = c
          · subst hbc; exact hcH
          · exact .up ((hparb b hbc).symm.trans e1) (fun e => e2 ((hkept b).mpr ⟨e, hbc⟩)) ih
      · -- `c` was a node without a tag and with its own packet: that is complete
        have hpn : par L.mem c = none := hU.resolve_right fun e => hcH (.up e (by
          rintro ⟨p, r, g1, g2, g3⟩; rw [e] at g1; cases g1; cases g2.det hxl; exact g3 s hsl) hxH)
        have hsm : s.missing = false := by
          cases e : s.missing with
          | false => rfl
          | true => exact absurd (.own hpn (h.tagd c s hkc ho hpn hsl e)) hcH
        have hcl1 : Latest L1.mem c s := .inside (by rw [a3, set_same]) (.own (by rw [hne _ hxc]; exact h.cont)) hsl
        obtain ⟨g1, hm1, _⟩ := hg1
        have key : L.H b ∨ Und L1.mem b c := by
          clear hHc
          induction hb with
          | @own b e1 e2 =>
            have hbc : b ≠ c := fun e => by subst e; rw [hp1] at e1; cases e1
            exact .inl (.own ((hparb b hbc).symm.trans e1) ((hts b hbc).mp e2))
          | @up b p e1 e2 _ ih =>
            by_cases hbc : b = c
            · subst hbc; exact .inr .refl
            · exact ih.imp (.up ((hparb b hbc).symm.trans e1) fun e => e2 ((hkept b).mpr ⟨e, hbc⟩)) (.up e1 e2)
        exact key.imp id fun hu => closed_of hm1 hcl1 hsm hHc hu
end KameLive
