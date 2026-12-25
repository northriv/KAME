import KameLive.Finish
/-!
Proof (9): collecting one child (once around in Phase 1).  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

theorem SameBut.good {L L1 : Live n α} (_ : SameBut L L1) (hg : Good t w L) (h1 : Reach ord L L1) : Good t w L1 := hg.reach h1

theorem SameBut.stp {L L1 : Live n α} (h : SameBut L L1) (x c : Fin n) (hg : Good t w L1) (hs : SerOK L) (ht : T2 L) :
    Stp rk t w x c L L1 :=
  ⟨hg, h.serOK hs, h.t2 ht, h.rel, fun q h1 => ⟨q, by rw [h.mem]; exact h1, rfl⟩, fun _ _ _ _ _ => .inl (by rw [h.mem]),
    fun _ _ _ _ => by rw [h.mem]⟩

theorem fit_own {L : Live n α} {F : Frame n α} {c q} (h : par L.mem c = none) (hs : F.new.sub c = .pkt q) : Fit L F c :=
  ⟨fun e => (by rw [h] at e; cases e), fun e => (by rw [hs] at e; cases e)⟩

/-- What has to be shown for one child. -/
def Goal1 (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (S0 : Fin n → Prop) (Lb Lp : Live n α) (pos : Nat)
    (ms : List Nat) (tx : Tx n α) (outer : Caller n α) (F : Frame n α) (c : Fin n) (L : Live n α) : Prop :=
  ∃ L1, Reach ord L L1 ∧ ((∃ F1, L1.pc = .collect tx outer F1 ∧ Mid ord rk t w S0 Lb Lp pos ms L1 F1 ∧ F1.node = F.node ∧ F1.done = upd F.done c true) ∨
    Fail rk t w tx outer F.node ms Lb L1)

theorem Goal1.reach {S0 Lb Lp pos ms tx outer F c} {L L1 : Live n α} (h : Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L1) (hr : Reach ord L L1) :
    Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L := by
  obtain ⟨L2, h1, h2⟩ := h; exact ⟨L2, hr.trans h1, h2⟩

/-- `disturbed` of the outer `bundle()`: goes on if its node is as it was, and gives up if it has changed (κ has
decreased). -/
theorem disturbed_goal {S0 Lb Lp pos ms tx outer} {L L1 : Live n α} {F : Frame n α} {c s} (h : Mid ord rk t w S0 Lb Lp pos ms L F)
    (hms : ms.length = depth outer) (hr : Reach ord L L1) (hpc : L1.pc = .disturbed tx { F with sup := s } outer) (hmk : L1.marks = L.marks)
    (hs : SerOK L1) (ht : T2 L1) (hc : Core rk (rk F.node) L L1) (hk : kap L1.mem < kap L.mem ∨ (kap L.mem < kap Lp.mem ∧ L1.mem.link F.node ≠ s))
    (hcur : ∃ qs, (L1.mem.link F.node).content = .own qs ∧ ∀ d, F.done d = false → F.new.sub d = qs.sub d)
    (IH : ∀ L2 F1, Mid ord rk t w S0 Lb Lp pos ms L2 F1 → L2.pc = .collect tx outer F1 → Frame.next ord F1 = Frame.next ord F → F1.node = F.node →
      F1.done = F.done → mu L2.mem L2.tg < mu L.mem L.tg → Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L2) :
    Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L := by
  obtain ⟨L2, h1, h2, h3⟩ := next_disturbed hpc (hmk.trans h.marks) hms
  have hr2 : Reach ord L L2 := hr.trans (.one h1)
  have hg2 := h.good.reach hr2
  have hc2 : Core rk (rk F.node) L L2 := hc.trans h.good.old (h2.rel (R := rk F.node) (E := fun _ => False)).toCore (Nat.le_refl _)
  have hkp := h.rel.kap
  have hk1 := hc.mono.kap
  have e2 : kap L2.mem = kap L1.mem := by rw [h2.mem]
  rcases h3 with ⟨h4, h5, h6⟩ | ⟨h4, h5, h6⟩
  · have hk : kap L1.mem < kap L.mem := hk.resolve_right fun h => h.2 h4
    have hk2 : kap L2.mem < kap L.mem := by omega
    have hM := h.retry (s := s) (L1 := L2) hg2 (h2.serOK hs) (h2.t2 ht) (hc2.rel (E := fun _ => False) (Nat.ne_of_lt hk2)) (Nat.le_refl _) hk2
      (h6.trans hmk) (by rw [h2.mem]; exact h4) (by rw [h2.mem]; exact hcur)
    exact (IH L2 _ hM h5 rfl rfl rfl (hc2.mono.mu_of_kap (Nat.ne_of_lt hk2))).reach hr2
  · refine ⟨L2, hr2, .inr ⟨hg2, h2.serOK hs, h2.t2 ht, h5, h6, ?_, h.relb.toCore.trans h.relb0 hc2 (Nat.le_refl _)⟩⟩
    have := h.K0le
    rcases hk with hk | hk <;> omega

/-- From the entry of the child `c`: ends the inner `bundle(c)` and collects, or tries again, or gives up. -/
theorem enter_act {S0 Lb Lp pos ms tx outer} {L La : Live n α} {F : Frame n α} {c s q} (h : Mid ord rk t w S0 Lb Lp pos ms L F)
    (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (act : ActAt ord rk t w c) (hms : ms.length = depth outer)
    (hc : Frame.next ord F = some c) (hr : Reach ord L La) (hpc : La.pc = .enter tx (.bundle { F with sup := s } outer) c (La.mem.link c))
    (hq : (La.mem.link c).content = .own q) (hmiss : q.missing = true) (hmk : La.marks = L.marks) (hsa : SerOK La)
    (hE : ∀ Le, Good t w Le → SerOK Le → (Le.mem = La.mem.set c (.own q) ∨ (Le.mem = La.mem ∧ La.tg c)) → Le.ser = upd La.ser c La.me →
      Le.fresh = La.fresh → Le.me = La.me → Le.moved = La.moved →
      Stp rk t w F.node c L Le ∧ (kap Le.mem = kap L.mem → ∀ b, Le.H b → (L.H b ∧ ¬ Und L.mem b c) ∨ Und Le.mem b c))
    (hlate : kap L.mem = kap Lp.mem → L.moved = Lp.moved → La.moved = L.moved → idx ord F c < pos)
    (hsup : L.mem.link F.node = F.sup → La.mem.link F.node = s)
    (IH : ∀ L2 F1, Mid ord rk t w S0 Lb Lp pos ms L2 F1 → L2.pc = .collect tx outer F1 → Frame.next ord F1 = Frame.next ord F → F1.node = F.node →
      F1.done = F.done → mu L2.mem L2.tg < mu L.mem L.tg → Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L2) :
    Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L := by
  obtain ⟨hkc, hdc, _⟩ := next_some hc
  rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hne : F.node ≠ c := fun e => by rw [← e] at hcx; exact Nat.lt_irrefl _ hcx
  have hmsl : (Lp.moved :: ms).length = depth outer + 1 := by simp [hms]
  obtain ⟨Le, e1, e2, e3, e4, e5, e6, e7, e8⟩ := next_enter hpc rfl hq hmiss (by rw [hmk, h.marks]; exact hmsl)
  have hre : Reach ord L Le := hr.trans (.one e1)
  have hge := h.good.reach hre
  have hse : SerOK Le := by
    refine ⟨fun a => ?_, by rw [e6, e5]; exact hsa.2⟩
    rw [e4, e5]; by_cases ha : a = c
    · subst ha; rw [upd_same]; exact hsa.2
    · rw [upd_ne _ _ ha]; exact hsa.1 a
  obtain ⟨S, hK⟩ := hE Le hge hse e3 e4 e5 e6 e7
  have hqe : (Le.mem.link c).content = .own q := by
    rcases e3 with e3 | ⟨e3, _⟩
    · rw [e3, set_same]
    · rw [e3]; exact hq
  have htc : Le.tg c := by unfold Live.tg; rw [e4, upd_same, e6]
  have hxe : L.mem.link F.node = F.sup → Le.mem.link F.node = s := fun e => by
    rcases e3 with e3 | ⟨e3, _⟩
    · rw [e3, set_ne hne]; exact hsup e
    · rw [e3]; exact hsup e
  let S1 : Fin n → Prop := fun b => kap Le.mem = kap L.mem → L.H b ∧ ¬ Und L.mem b c
  obtain ⟨L2, r2, h2⟩ := act (S0 := S1) (ms := Lp.moved :: ms) e2 hqe htc (by rw [e8, e7, hmk, h.marks]) hmsl hge hse S.t2 fun b hb => by
    by_cases e : kap Le.mem = kap L.mem
    · exact (hK e b hb).imp (fun h _ => h) id
    · exact .inl fun h => absurd h e
  obtain ⟨qs, hx1, hx2⟩ := h.cur
  obtain ⟨qe, hx3, hx4⟩ := S.subx qs hx1
  have hxH : Le.H F.node := S.rel.mono.home _ h.homeX
  rcases h2 with ⟨G, h2⟩ | h2
  · obtain ⟨L3, q3, r3, f1, f2, f3, f4, f5, f6, f7, f8, f9⟩ := h2.finish hmsl hge.old
    have hpc3 : par L3.mem c = none := par_own f2
    obtain ⟨S3, split⟩ := S.comp h.good.old hcx h.own h.tag f5 f6 f7 f8 hpc3
    refine ⟨L3, (hre.trans r2).trans r3, .inl ⟨_, f1, h.take hrk hc S3 ?_ (by rw [f4, h.marks]) rfl rfl rfl ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_, rfl, rfl⟩⟩
    · intro e b hb
      obtain ⟨g1, g2⟩ := split e
      exact (f9 g2 b hb).symm.imp id fun h => ⟨(h g1).1, fun _ h' => (h g1).2 h'.2⟩
    · exact fun d hd => upd_ne _ _ hd
    · show (F.new.set c (.pkt q3)).kid = _
      rw [set_kid, h.kid]; funext d; by_cases hd : d = c
      · subst hd; rw [upd_same]; exact hkc.symm
      · rw [upd_ne _ _ hd]
    · intro e e'
      obtain ⟨g1, g2⟩ := split e
      exact ((f8.calm g2).top F.node (par_own hx3) (hxH.tag (par_own hx3)) hcx).trans (hxe e')
    · obtain ⟨q', g1, g2⟩ := S3.subx qs hx1
      exact ⟨q', g1, fun d _ hd => (hx2 d hd).trans (congrFun g2 d).symm⟩
    · obtain ⟨g, _, hF⟩ := f5.collect f1; exact hF.old
    · exact fit_own hpc3 (upd_same _ _ _)
    · exact fun _ _ _ _ => f3
    · intro e e'
      left
      have g1 := h.rel.kap; have g2 := S3.rel.kap; have g3 := h.rel.moved; have g4 := S.rel.moved; have g5 := f8.moved
      exact hlate (by omega) (by omega) (by omega)
  · have hc2 : Core rk (rk F.node) L L2 := S.rel.toCore.trans h.good.old h2.core (Nat.le_of_lt hcx)
    refine disturbed_goal h hms (hre.trans r2) h2.pc (h2.marks.trans h.marks.symm) h2.ser h2.t2 hc2 (.inl (Nat.lt_of_lt_of_le h2.less S.rel.kap)) ?_ IH
    obtain ⟨q', g1, g2⟩ := h2.core.subs F.node qe hx3 hcx
    exact ⟨q', g1, fun d hd => (hx2 d hd).trans (congrFun (g2.trans hx4) d).symm⟩
/-- Collected without a change of shared memory. -/
theorem take_same {S0 Lb Lp pos ms tx outer} {L L1 : Live n α} {F : Frame n α} {c} (h : Mid ord rk t w S0 Lb Lp pos ms L F)
    (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hc : Frame.next ord F = some c) (hr : Reach ord L L1) (hsb : SameBut L L1) (hmk : L1.marks = L.marks)
    {F1 : Frame n α} (hpc : L1.pc = .collect tx outer F1) (hnode : F1.node = F.node) (hsup : F1.sup = F.sup)
    (horg : F1.org = upd F.org c (some (L.mem.link c))) (hdone : F1.done = upd F.done c true) (hsub : ∀ d, d ≠ c → F1.new.sub d = F.new.sub d)
    (hslot : F1.new.kid c = true)
    (hnew : ∀ b, L.H b → Closed w L.mem L.tg b ∨ (F.org c = none → ¬ (par L.mem c = some F.node ∧ Und L.mem b c)))
    (hfit : Fit L F1 c) (htd : ∀ s, par L.mem c = none → F1.new.sub c = .pkt s → s.missing = true → L.tg c) :
    Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L := by
  have hg1 := h.good.reach hr
  obtain ⟨hkc, _, _⟩ := next_some hc
  refine ⟨L1, hr, .inl ⟨F1, hpc, h.take hrk hc (hsb.stp F.node c hg1 h.ser h.t2) ?_ hmk hnode (by rw [horg, hsb.mem]) hdone hsub ?_ ?_ ?_ ?_ ?_ ?_ ?_, hnode, hdone⟩⟩
  · intro _ b hb
    rw [hsb.H] at hb; rw [hsb.mem, hsb.tg]
    exact (hnew b hb).imp id fun h => ⟨hb, h⟩
  · rw [← h.kid]; funext d
    by_cases hd : d = c
    · subst hd; rw [hslot, hkc]
    · unfold Packet.kid; rw [hsub d hd]
  · intro _ e; rw [hsb.mem, hsup]; exact e
  · obtain ⟨qs, h1, h2⟩ := h.cur; exact ⟨qs, by rw [hsb.mem]; exact h1, fun d _ => h2 d⟩
  · rw [hsup, hsb.mem]; exact h.supOld
  · unfold Fit at hfit ⊢; rw [hsb.H, hsb.mem]; exact hfit
  · rw [hsb.mem, hsb.tg]; exact htd
  · exact fun _ _ => .inr fun _ _ => by rw [hsb.mem]

theorem step_child {m : Mem n α} {tx : Tx n α} {outer F c} (h1 : F.new.kid c = true) (h2 : F.done c = false) (h3 : F.org c ≠ some (m.link c)) :
    step m (.collect tx outer F) (.child c) = (match (m.link c).content with
          | .own q => some (m, if q.missing then .enter tx (.bundle F outer) c (m.link c) else .collect tx outer (F.take c (m.link c) (.pkt q)), .silent)
          | .ref p keep =>
              if p = F.node then
                match F.new.sub c, keep with
                | .pkt s, _ => some (m, if s.missing then .climb (.collect tx outer F c (m.link c)) [(c, m.link c)]
                    else .collect tx outer (F.take c (m.link c) (.pkt s)), .silent)
                | _, some q => some (m, if q.missing then .climb (.collect tx outer F c (m.link c)) [(c, m.link c)]
                    else .collect tx outer (F.take c (m.link c) (.pkt q)), .silent)
                | _, none => some (m, .disturbed tx F outer, .silent)
              else some (m, .climb (.collect tx outer F c (m.link c)) [(c, m.link c)], .silent)) := by
  simp only [step]
  rw [ite_eq_left ⟨h1, h2⟩, ite_eq_right h3]
  cases (m.link c).content with
  | own q => rfl
  | ref p keep =>
    by_cases hp : p = F.node
    · simp only [ite_eq_left hp]; cases F.new.sub c <;> cases keep <;> rfl
    · simp only [ite_eq_right hp]

theorem SameBut.cutSer {L L1 L2 : Live n α} {D c} (h : SameBut L L1) (h' : CutSer L1 L2 D c) : CutSer L L2 D c where
  off := by have := h'.off; rwa [h.ser] at this
  old := by have := h'.old; rwa [h.fresh] at this
  home := by have := h'.home; rwa [h.H, h.me] at this
theorem SameBut.cutCalm {L L1 L2 : Live n α} {D c} (h : SameBut L L1) (h' : CutCalm L1 L2 D c) : CutCalm L L2 D c where
  calm := by have := h'.calm; rwa [h.mem, h.H, h.me] at this
  und := by have := h'.und; rwa [h.mem] at this

theorem Cut.sub {m m1 : Mem n α} {D : Fin n → Prop} (h : Cut m m1 D) {b q} (h1 : (m.link b).content = .own q) :
    ∃ q', (m1.link b).content = .own q' ∧ q'.sub = q.sub := by
  by_cases hb : D b
  · obtain ⟨q0, q', h2, h3, h4⟩ := h.on b hb
    cases h2.det (.own h1); exact ⟨q', h3, h4⟩
  · exact ⟨q, by rw [h.off b hb]; exact h1, rfl⟩

/-- Taken out only in part (where it gives up). -/
theorem Cut.core {L L1 : Live n α} {D : Fin n → Prop} {R : Nat} (hg : Good t w L) (h : Cut L.mem L1.mem D) (hoff : ∀ b, ¬ D b → (L1.tg b ↔ L.tg b))
    (hon : ∀ b, D b → L.H b → L1.tg b) (hme : L1.me = L.me) (hmv : L1.moved = L.moved) : Core rk R L L1 ∧ (T2 L → T2 L1) := by
  have hm := h.mono hg.latest hon fun b hb => (hoff b hb).mpr
  refine ⟨⟨hm, hme, fun b e => hoff b fun hb => ?_, by omega, fun e => absurd hmv e, fun b q h1 _ => h.sub h1⟩, fun ht => ht.of hm.home fun a => ?_⟩
  · have := h.new b hb; rw [e] at this; have := hg.old b; omega
  · by_cases ha : D a
    · exact .inr (.inl (h.par_on ha))
    · exact .inl ⟨h.off a ha, (hoff a ha).mp⟩

/-- Collects the child `c`. -/
theorem collect_one (hrk : ∀ a c, w.kid a c = true → rk c < rk a) {S0 Lb Lp pos ms} {tx : Tx n α} {outer : Caller n α} {c : Fin n}
    (act : ActAt ord rk t w c) (hms : ms.length = depth outer) :
    ∀ (N : Nat) {L : Live n α} {F : Frame n α}, mu L.mem L.tg ≤ N → Mid ord rk t w S0 Lb Lp pos ms L F → L.pc = .collect tx outer F →
      Frame.next ord F = some c → Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N IHN =>
  intro L F hN h hpc hc
  have IH : ∀ L2 F1, Mid ord rk t w S0 Lb Lp pos ms L2 F1 → L2.pc = .collect tx outer F1 → Frame.next ord F1 = Frame.next ord F → F1.node = F.node →
      F1.done = F.done → mu L2.mem L2.tg < mu L.mem L.tg → Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L2 := fun L2 F1 g1 g2 g3 g4 g5 g6 => by
    have := IHN (mu L2.mem L2.tg) (by omega) (Nat.le_refl _) g1 g2 (g3.trans hc)
    unfold Goal1 at this ⊢; rw [g4, g5] at this; exact this
  obtain ⟨hkc', hdc, _⟩ := next_some hc
  have hkc := hkc'; rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hne : F.node ≠ c := fun e => by rw [← e] at hcx; exact Nat.lt_irrefl _ hcx
  have hml : L.marks.length = depth outer + 1 := by rw [h.marks]; simp [hms]
  have hsubne : ∀ {s : Slot n α} {d}, d ≠ c → (F.take c (L.mem.link c) s).new.sub d = F.new.sub d := fun hd => upd_ne _ _ hd
  by_cases ho : F.org c = some (L.mem.link c)
  · -- as it was when collected before
    have hs : step L.mem (.collect tx outer F) (.child c) = some (L.mem, .collect tx outer { F with done := upd F.done c true }, .silent) := by
      simp only [step]; rw [ite_eq_left ⟨hkc', hdc⟩, ite_eq_left ho]
    obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hs hml rfl
    exact take_same h hrk hc (.one h1) h3 h4 h2 rfl rfl (by
        funext d; by_cases hd : d = c
        · subst hd; rw [upd_same, ho]
        · rw [upd_ne _ _ hd]) rfl (fun _ _ => rfl) hkc' (fun b _ => .inr fun e => by rw [ho] at e; cases e) (h.ag c hkc ho)
      fun s h5 h6 h7 => h.tagd c s hkc ho h5 h6 h7
  · have hstep := step_child (m := L.mem) (tx := tx) (outer := outer) hkc' hdc ho
    obtain ⟨qc, hqc⟩ := h.good.latest c
    obtain ⟨qs, hx1, hx2⟩ := h.cur
    have hxl : Latest L.mem F.node qs := .own hx1
    have hso : F.sup.id < L.mem.next := h.supOld
    -- a child further on is not one collected again
    have early : (Seen L F c → False) → kap L.mem = kap Lp.mem → L.moved = Lp.moved → idx ord F c < pos := fun hn e1 e2 =>
      Nat.lt_of_not_le fun hp => hn (h.vis e1 e2 c hkc (.inr hp))
    have seenH : Seen L F c → L.tg c ∧ par L.mem c ≠ none := fun ⟨⟨w', h1, h2⟩, _⟩ =>
      h2.resolve_left fun e => ho (e ▸ h1)
    cases hcc : (L.mem.link c).content with
    | own q =>
      have hparc : par L.mem c = none := par_own hcc
      rw [hcc] at hstep
      cases hqm : q.missing with
      | false =>
        simp only [hqm, Bool.false_eq_true, ite_false] at hstep
        obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hstep hml rfl
        exact take_same h hrk hc (.one h1) h3 h4 h2 rfl rfl rfl rfl (fun _ hd => hsubne hd) (by show (F.new.set c _).kid c = true; rw [set_kid, upd_same])
          (fun b _ => .inr fun _ h' => by rw [hparc] at h'; cases h'.1) (fit_own hparc (upd_same _ _ _))
          fun s _ h6 h7 => by rw [show (F.take c (L.mem.link c) (.pkt q)).new.sub c = .pkt q from upd_same _ _ _] at h6; cases h6; rw [hqm] at h7; cases h7
      | true =>
        simp only [hqm, ite_true] at hstep
        obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hstep hml rfl
        refine enter_act (s := F.sup) h hrk act hms hc (.one h1) (by rw [h2, h3.mem]) (by rw [h3.mem]; exact hcc) hqm h4 (h3.serOK h.ser) ?_
          (fun e1 e2 _ => early (fun hs => (seenH hs).2 hparc) e1 e2) (fun e => by rw [h3.mem]; exact e) IH
        intro Le g1 g2 g3 g4 g5 g6 g7
        rw [h3.mem] at g3; rw [h3.ser, h3.me] at g4; rw [h3.me] at g6; rw [h3.moved] at g7
        have htc : Le.tg c := by unfold Live.tg; rw [g4, upd_same, g6]
        rcases g3 with g3 | ⟨g3, g3'⟩
        · have hcut : Cut L.mem Le.mem (fun b => b = c) := by rw [g3]; exact (Cut.refl.set (.own hcc) rfl).congr fun b => by simp
          exact hcut.stp h.good g2 g1 h.t2 rfl ⟨fun b hb _ => by rw [g4, upd_ne _ _ hb], fun b hb hb' => absurd hb hb', fun b hb hb' => absurd hb hb'⟩
            ⟨fun _ _ b hb hb' => absurd hb hb', fun _ b hb hb' => absurd hb hb'⟩ hcx h.own h.tag g6 (.inl ⟨g7, htc, .inr hparc⟩)
        · rw [h3.tg] at g3'
          have htg : Le.tg = L.tg := by
            funext b; unfold Live.tg; rw [g4, g6]
            by_cases hb : b = c
            · subst hb; rw [upd_same]; exact propext ⟨fun _ => g3', fun _ => rfl⟩
            · rw [upd_ne _ _ hb]
          have hH : Le.H = L.H := by unfold Live.H; rw [g3, htg]
          refine ⟨⟨g1, g2, by unfold T2; rw [htg, g3, hH]; exact h.t2, ⟨⟨by rw [g3, htg]; exact .refl, g6, fun _ _ => by rw [htg], by omega, fun e => absurd g7 e,
            fun b q h1 _ => ⟨q, by rw [g3]; exact h1, rfl⟩⟩, fun _ => ⟨fun _ _ _ _ => by rw [g3], fun _ _ _ _ _ _ => by rw [g3], fun _ _ _ _ => by rw [g3], fun _ _ _ => .inl (by rw [g3])⟩⟩,
            fun q h1 => ⟨q, by rw [g3]; exact h1, rfl⟩, fun _ _ _ _ _ => .inl (by rw [g3]), fun _ _ _ _ => by rw [g3]⟩, fun _ b hb => ?_⟩
          rw [hH] at hb; rw [g3]
          by_cases hu : Und L.mem b c
          · exact .inr hu
          · exact .inl ⟨hb, hu⟩
    | ref p keep =>
      have hparc : par L.mem c = some p := par_ref hcc
      rw [hcc] at hstep
      -- where it is taken out
      have detach : step L.mem (.collect tx outer F) (.child c) = some (L.mem, .climb (.collect tx outer F c (L.mem.link c)) [(c, L.mem.link c)], .silent) →
          (p = F.node → qc.missing = true ∧ ∀ s, F.new.sub c = .pkt s → s.missing = true) → Goal1 ord rk t w S0 Lb Lp pos ms tx outer F c L := by
        intro hstep hpx
        obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hstep hml rfl
        have hg1 := h.good.next h1
        obtain ⟨L2, r1, r2, r3⟩ := climb_collect (L := L1) hg1 (h3.serOK h.ser) (by rw [h3.mem]; exact hso) (by rw [h2, h3.mem])
          (by rw [h3.mem, hparc]; nofun) (h4 ▸ hml) hne
        have hr2 : Reach ord L L2 := .head h1 r1
        rw [h3.mem] at r3
        rcases r3 with ⟨a1, a2, a3, a4, _⟩ | ⟨s, D, q, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, _⟩ | ⟨a1, s, D, a2, a3, a4, a5, a6, a7, a8, a9, a10, _⟩
        · -- `COLLIDED`
          have a2 := a2 (h3.t2 h.t2)
          rw [h3.H] at a2
          exact take_same h hrk hc hr2 (h3.trans a3) (r2.trans h4) a4 rfl rfl rfl rfl (fun _ hd => hsubne hd) (by show (F.new.set c _).kid c = true; rw [set_kid, upd_same])
            (fun b _ => .inr fun _ h' => a1 h'.1) ⟨fun e => absurd e a1, fun _ => a2⟩ fun s e => by rw [hparc] at e; cases e
        · -- it has been taken out
          rw [h3.H] at a1; rw [h3.fresh] at a8 a9; rw [h3.me] at a10; rw [h3.moved] at a11
          have a4 := h3.cutSer a4; have a5 := h3.cutCalm a5
          have hg2 := h.good.reach hr2
          cases hqc.det a6
          have hs2 : SerOK L2 := by
            refine ⟨fun b => ?_, by rw [a9, a10]; exact Nat.lt_succ_of_lt h.ser.2⟩
            rw [a9]
            by_cases hb : b = c
            · subst hb; rw [a8]; exact Nat.lt_succ_self _
            · by_cases hd : D b
              · exact Nat.lt_succ_of_lt (a4.old b hd hb)
              · rw [a4.off b hd hb]; exact Nat.lt_succ_of_lt (h.ser.1 b)
          have hnt : ¬ L2.tg c := fun e => by
            unfold Live.tg at e; rw [a8, a10] at e; have := h.ser.2; omega
          cases hqm : qc.missing with
          | true =>
            simp only [hqm, ite_true] at a13
            refine enter_act (s := s) h hrk act hms hc hr2 a13 a7 hqm (r2.trans h4) hs2 ?_ (fun e1 e2 e3 => ?_) a12.mp IH
            · intro Le g1 g2 g3 g4 g5 g6 g7
              have g3 := g3.resolve_right fun h => hnt h.2
              have htc : Le.tg c := by unfold Live.tg; rw [g4, upd_same, g6]
              have hcut : Cut L.mem Le.mem D := by
                rw [g3]; exact (a2.set a6 rfl).congr fun b => ⟨fun h => h.elim id fun e => e ▸ a3, .inl⟩
              have hser : ∀ b, b ≠ c → Le.ser b = L2.ser b := fun b hb => by rw [g4, upd_ne _ _ hb]
              refine hcut.stp h.good g2 g1 h.t2 a3 ⟨fun b hb hb' => (hser b hb').trans (a4.off b hb hb'), fun b hb hb' => (hser b hb') ▸ a4.old b hb hb',
                fun b hb hb' hh => (hser b hb').trans (a4.home b hb hb' hh)⟩
                ⟨fun hk hh b hb hb' => (hser b hb') ▸ a5.calm hk hh b hb hb', a5.und⟩ hcx h.own h.tag (g6.trans a10) ?_
              by_cases hpx' : par L.mem c = some F.node
              · rw [ite_eq_left hpx'] at a11; exact .inl ⟨g7.trans a11, htc, .inl hpx'⟩
              · rw [ite_eq_right hpx'] at a11; exact .inr ⟨g7.trans a11, a1.resolve_left hpx', by rw [hparc]; nofun⟩
            · refine early (fun hs => ?_) e1 e2
              obtain ⟨g1, g2⟩ := seenH hs
              rcases a1 with a1 | a1
              · obtain ⟨s', g3, g4⟩ := hs.2.1 a1
                rw [hparc] at a1; cases a1
                rw [(hpx rfl).2 s' g3] at g4; cases g4
              · exact a1 (h.t2 c g1 g2)
          | false =>
            simp only [hqm, Bool.false_eq_true, ite_false] at a13
            have hpx' : par L.mem c ≠ some F.node := fun e => by
              rw [hparc] at e; cases e; rw [(hpx rfl).1] at hqm; cases hqm
            rw [ite_eq_right hpx'] at a11
            have hnH := a1.resolve_left hpx'
            have hpc2 : par L2.mem c = none := par_own a7
            obtain ⟨S, hK⟩ := a2.stp (rk := rk) h.good hs2 hg2 h.t2 a3 a4 a5 hcx h.own h.tag a10 (.inr ⟨a11, hnH, by rw [hparc]; nofun⟩)
            refine ⟨L2, hr2, .inl ⟨_, a13, h.take hrk hc S ?_ (r2.trans h4) rfl rfl rfl (fun _ hd => upd_ne _ _ hd) ?_ (fun _ => a12.mp) ?_ ?_
              (fit_own hpc2 (upd_same _ _ _)) ?_ ?_, rfl, rfl⟩⟩
            · intro e b hb
              rcases hK e b hb with g1 | g1
              · exact .inr ⟨g1.1, fun _ h' => g1.2 h'.2⟩
              · exact absurd ((g1.home_up hb).tag hpc2) hnt
            · show (F.new.set c (.pkt qc)).kid = _
              rw [set_kid, h.kid]; funext d; by_cases hd : d = c
              · subst hd; rw [upd_same]; exact hkc.symm
              · rw [upd_ne _ _ hd]
            · obtain ⟨q', g1, g2⟩ := S.subx qs hx1
              exact ⟨q', g1, fun d _ hd => (hx2 d hd).trans (congrFun g2 d).symm⟩
            · obtain ⟨g, _, hF⟩ := hg2.collect a13; exact hF.old
            · intro s' _ h6 h7
              rw [show (({ F with sup := s } : Frame n α).take c (L2.mem.link c) (.pkt qc)).new.sub c = .pkt qc from upd_same _ _ _] at h6
              cases h6; rw [hqm] at h7; cases h7
            · intro _ e; have := h.rel.moved; omega
        · -- the node's own wrapper had been replaced
          rw [h3.ser] at a5; rw [h3.fresh] at a6; rw [h3.me] at a7; rw [h3.moved] at a8
          have a3 := h3.cutSer a3
          have hoff : ∀ b, ¬ D b → L2.ser b = L.ser b := fun b hb => by
            by_cases e : b = c
            · subst e; exact a5
            · exact a3.off b hb e
          have hDc : ∀ b, D b → b ≠ c := fun b hb e => a4 (e ▸ hb)
          obtain ⟨g1, g2⟩ := a2.core (rk := rk) (R := rk F.node) h.good (fun b hb => by unfold Live.tg; rw [hoff b hb, a7])
            (fun b hb hh => (a3.home b hb (hDc b hb) hh).trans a7.symm) a7 a8
          obtain ⟨q', g3, g4⟩ := a2.sub hx1
          have := h.rel.kap
          refine disturbed_goal h hms hr2 a10 (r2.trans h4) ⟨fun b => ?_, by rw [a6, a7]; exact h.ser.2⟩ (g2 h.t2) g1
            (.inr ⟨Nat.lt_of_le_of_ne this fun e => a1 (h.sup e), a9⟩) ⟨q', g3, fun d hd => (hx2 d hd).trans (congrFun g4 d).symm⟩ IH
          rw [a6]; by_cases hb : D b
          · exact a3.old b hb (hDc b hb)
          · rw [hoff b hb]; exact h.ser.1 b
      by_cases hpx : p = F.node
      · subst hpx
        replace hstep := hstep.trans (ite_eq_left rfl)
        obtain ⟨g, hm, _⟩ := h.good
        rcases hqc.of_ref hcc hxl with h1 | ⟨h1, h2⟩
        · have hsl : F.new.sub c = .pkt qc := (hx2 c hdc).trans h1
          rw [hsl] at hstep
          cases hqm : qc.missing with
          | true =>
            simp only [hqm, ite_true] at hstep
            exact detach hstep fun _ => ⟨hqm, fun s e => by rw [hsl] at e; cases e; exact hqm⟩
          | false =>
            simp only [hqm, Bool.false_eq_true, ite_false] at hstep
            obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hstep hml rfl
            refine take_same h hrk hc (.one h1) h3 h4 h2 rfl rfl rfl rfl (fun _ hd => hsubne hd) (by show (F.new.set c _).kid c = true; rw [set_kid, upd_same])
              (fun b hb => ?_) ⟨fun _ => ⟨qc, upd_same _ _ _, hqm⟩, fun e => ?_⟩ fun s e => by rw [hparc] at e; cases e
            · by_cases hu : Und L.mem b c
              · exact .inl (closed_of hm hqc hqm (hu.home_up hb) hu)
              · exact .inr fun _ h' => hu h'.2
            · rw [show (F.take c (L.mem.link c) (.pkt qc)).new.sub c = .pkt qc from upd_same _ _ _] at e; cases e
        · subst h2
          have hsl : F.new.sub c = .null := slot_null hkc' fun s => by rw [hx2 c hdc]; exact h1 s
          rw [hsl] at hstep
          cases hqm : qc.missing with
          | true =>
            simp only [hqm, ite_true] at hstep
            exact detach hstep fun _ => ⟨hqm, fun s e => by rw [hsl] at e; cases e⟩
          | false =>
            simp only [hqm, Bool.false_eq_true, ite_false] at hstep
            obtain ⟨L1, h3, h4, h5, h6⟩ := next_collect hpc hc hstep hml rfl
            refine take_same h hrk hc (.one h3) h5 h6 h4 rfl rfl rfl rfl (fun _ hd => hsubne hd) (by show (F.new.set c _).kid c = true; rw [set_kid, upd_same])
              (fun b hb => .inr fun _ h' => (h'.2.home_up hb).not_kept ⟨_, _, hparc, hxl, h1⟩) ⟨fun _ => ⟨qc, upd_same _ _ _, hqm⟩, fun e => ?_⟩
              fun s e => by rw [hparc] at e; cases e
            rw [show (F.take c (L.mem.link c) (.pkt qc)).new.sub c = .pkt qc from upd_same _ _ _] at e; cases e
      · exact detach (by rw [hstep]; exact ite_eq_right hpx) fun e => absurd e hpx
end KameLive
