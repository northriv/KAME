import KameLive.Walk
/-!
Proof (7): what holds during one pass of `bundle()`.  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-- The slot of the child `d` can be used as it is. -/
def Fit (L : Live n α) (F : Frame n α) (d : Fin n) : Prop :=
  (par L.mem d = some F.node → ∃ s, F.new.sub d = .pkt s ∧ s.missing = false) ∧ (F.new.sub d = .null → L.H d)

/-- The child `d` has been collected, and if it has changed, then only by becoming `Home`. -/
def Seen (L : Live n α) (F : Frame n α) (d : Fin n) : Prop :=
  (∃ w', F.org d = some w' ∧ (L.mem.link d = w' ∨ (L.tg d ∧ par L.mem d ≠ none))) ∧ Fit L F d

/-- It is below a child not looked at yet. -/
def Wait (w : World n α) (L : Live n α) (F : Frame n α) (b : Fin n) : Prop :=
  b = F.node ∨ ∃ y, w.kid F.node y = true ∧ F.org y = none ∧ par L.mem y = some F.node ∧ Und L.mem b y

/-- The exceptions on the way: the node itself, and the children collected but not attached yet. -/
def Ex (w : World n α) (L : Live n α) (F : Frame n α) (b : Fin n) : Prop :=
  b = F.node ∨ (w.kid F.node b = true ∧ par L.mem b = none ∧ F.org b = some (L.mem.link b))

/-- While collecting.  `Lb`: at the beginning of `bundle()`; `Lp`: at the beginning of this pass; `pos`: from this
position on the children need not be touched; `S0`: what has been `Home` from the beginning. -/
structure Mid (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (S0 : Fin n → Prop) (Lb Lp : Live n α) (pos : Nat)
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
  sup : kap L.mem = kap Lp.mem → L.mem.link F.node = F.sup
  cur : ∃ qs, (L.mem.link F.node).content = .own qs ∧ ∀ d, F.done d = false → F.new.sub d = qs.sub d
  tag : L.tg F.node
  kid : F.new.kid = w.kid F.node
  orgOld : ∀ d w', F.org d = some w' → w'.id < L.mem.next
  supOld : F.sup.id < L.mem.next
  fin : ∀ d, F.done d = true → F.org d ≠ none
  seg : ∀ c d, w.kid F.node c = true → w.kid F.node d = true → F.done c = true → idx ord F d < idx ord F c → F.done d = true
  ag : ∀ d, w.kid F.node d = true → F.org d = some (L.mem.link d) → Fit L F d
  tagd : ∀ d s, w.kid F.node d = true → F.org d = some (L.mem.link d) → par L.mem d = none → F.new.sub d = .pkt s →
    s.missing = true → L.tg d
  vis : kap L.mem = kap Lp.mem → L.moved = Lp.moved → ∀ d, w.kid F.node d = true → (F.done d = true ∨ pos ≤ idx ord F d) → Seen L F d
  late : kap L.mem = kap Lp.mem → L.moved = Lp.moved → ∀ d, w.kid F.node d = true → F.done d = true → pos ≤ idx ord F d →
    F.org d = some (L.mem.link d)
  kk : kap L.mem = kap Lb.mem → ∀ b, L.H b → S0 b ∨ Closed w L.mem L.tg b ∨ Wait w L F b

/-- What may happen while it looks at the child `c`. -/
structure Stp (rk : Fin n → Nat) (t : Fin k) (w : World n α) (x c : Fin n) (L L1 : Live n α) : Prop where
  good : Good t w L1
  ser : SerOK L1
  t2 : T2 L1
  rel : Rel rk (rk x) (fun b => b = x ∨ (b = c ∧ par L1.mem c = none)) L L1
  subx : ∀ q, (L.mem.link x).content = .own q → ∃ q', (L1.mem.link x).content = .own q' ∧ q'.sub = q.sub
  near : kap L1.mem = kap L.mem → L1.moved = L.moved → ∀ d, d ≠ x → d ≠ c → L1.mem.link d = L.mem.link d ∨
    (L1.tg d ∧ ∃ p, par L1.mem d = some p ∧ (p ≠ x ∨ par L.mem d = some x))
  keep : kap L1.mem = kap L.mem → ∀ z, Und L.mem z x → ¬ (Und L.mem z c ∧ par L.mem c = some x) → par L1.mem z = par L.mem z

theorem Mid.own {S0 Lb Lp pos ms L F} (h : Mid ord rk t w S0 Lb Lp pos ms L F) : par L.mem F.node = none := by
  obtain ⟨qs, h, _⟩ := h.cur; exact par_own h
theorem Mid.homeX {S0 Lb Lp pos ms L F} (h : Mid ord rk t w S0 Lb Lp pos ms L F) : L.H F.node := .own h.own h.tag

/-- If it has the same number as an old one, it has not changed. -/
theorem link_back {m m1 : Mem n α} {b} {w' : Wrap n α} (h : m1.link b = m.link b ∨ m.next ≤ (m1.link b).id) (hw : w'.id < m.next)
    (e : m1.link b = w') : m.link b = w' := by
  rcases h with h | h
  · rw [← h]; exact e
  · rw [e] at h; omega

/-- Has collected the child `c`. -/
theorem Mid.take {S0 Lb Lp pos ms L F} (h : Mid ord rk t w S0 Lb Lp pos ms L F) (hrk : ∀ a c, w.kid a c = true → rk c < rk a)
    {c} (hc : Frame.next ord F = some c) {L1 : Live n α} {F1 : Frame n α} (S : Stp rk t w F.node c L L1)
    (hnew : kap L1.mem = kap L.mem → ∀ b, L1.H b → Closed w L1.mem L1.tg b ∨
      (L.H b ∧ (F.org c = none → ¬ (par L.mem c = some F.node ∧ Und L.mem b c))))
    (hmk : L1.marks = L.marks) (hnode : F1.node = F.node) (horg : F1.org = upd F.org c (some (L1.mem.link c)))
    (hdone : F1.done = upd F.done c true) (hsub : ∀ d, d ≠ c → F1.new.sub d = F.new.sub d) (hkid : F1.new.kid = w.kid F.node)
    (hsup : kap L1.mem = kap L.mem → L.mem.link F.node = F.sup → L1.mem.link F.node = F1.sup)
    (hcur : ∃ qs, (L1.mem.link F.node).content = .own qs ∧ ∀ d, d ≠ c → F.done d = false → F.new.sub d = qs.sub d)
    (hso : F1.sup.id < L1.mem.next)
    (hfit : Fit L1 F1 c) (htd : ∀ s, par L1.mem c = none → F1.new.sub c = .pkt s → s.missing = true → L1.tg c)
    (hlate : kap L1.mem = kap Lp.mem → L1.moved = Lp.moved → idx ord F c < pos ∨ ∀ b, b ≠ F.node → L1.mem.link b = L.mem.link b) :
    Mid ord rk t w S0 Lb Lp pos ms L1 F1 := by
  obtain ⟨hkc, hdc, hmin⟩ := next_some hc
  rw [h.kid] at hkc
  have hmin' : ∀ d, w.kid F.node d = true → F.done d = false → d ≠ c → idx ord F c < idx ord F d := fun d h1 h2 h3 =>
    hmin d (by rw [h.kid]; exact h1) h2 h3
  have hold := h.good.old
  have hidx : ∀ d, idx ord F1 d = idx ord F d := fun d => by unfold idx; rw [hnode]
  have hcx : c ≠ F.node := fun e => by have := hrk _ _ hkc; rw [e] at this; omega
  have hkx : ∀ d, w.kid F.node d = true → d ≠ F.node := fun d hd e => by have := hrk _ _ hd; rw [e] at this; omega
  have horg1 : F1.org c = some (L1.mem.link c) := by rw [horg, upd_same]
  have horg2 : ∀ d, d ≠ c → F1.org d = F.org d := fun d hd => by rw [horg, upd_ne _ _ hd]
  -- if the wrapper is the one remembered, it has not changed
  have back : ∀ d, d ≠ c → F1.org d = some (L1.mem.link d) → F.org d = some (L.mem.link d) ∧ L1.mem.link d = L.mem.link d := by
    intro d hd e
    rw [horg2 d hd] at e
    have := link_back (S.rel.mono.ids d) (h.orgOld d _ e) rfl
    exact ⟨by rw [this]; exact e, this.symm⟩
  have parx1 : par L1.mem F.node = none := by obtain ⟨qs, h1, _⟩ := hcur; exact par_own h1
  have tagx1 : L1.tg F.node := (S.rel.mono.home _ h.homeX).tag parx1
  have fit : ∀ d, d ≠ c → L1.mem.link d = L.mem.link d → Fit L F d → Fit L1 F1 d := fun d hd e hf => by
    unfold Fit; rw [hnode, hsub d hd]
    exact ⟨fun h1 => hf.1 (by unfold par at h1 ⊢; rw [← e]; exact h1), fun h1 => S.rel.mono.home _ (hf.2 h1)⟩
  have split : kap L1.mem = kap Lp.mem → kap L.mem = kap Lp.mem ∧ kap L1.mem = kap L.mem := fun e =>
    have h1 := h.rel.kap; have h2 := S.rel.kap; ⟨by omega, by omega⟩
  have splitm : L1.moved = Lp.moved → L.moved = Lp.moved ∧ L1.moved = L.moved := fun e =>
    have h1 := h.rel.moved; have h2 := S.rel.moved; ⟨by omega, by omega⟩
  have R : ∀ {L0 : Live n α}, (∀ a, (L0.mem.link a).id < L0.mem.next) → Rel rk (rk F.node) (Ex w L F) L0 L →
      Rel rk (rk F1.node) (Ex w L1 F1) L0 L1 := fun h0 hr => by
    rw [hnode]
    refine hr.comp h0 S.rel (Nat.le_refl _) fun _ b hb => ⟨fun h1 => hb ?_, fun h1 => ?_⟩
    · rcases h1 with h1 | ⟨rfl, h1⟩
      · exact .inl (by rw [hnode]; exact h1)
      · exact .inr ⟨by rw [hnode]; exact hkc, h1, horg1⟩
    · rcases h1 with h1 | ⟨h1, h2, h3⟩
      · exact absurd (.inl (by rw [hnode]; exact h1)) hb
      · refine ⟨h2, fun e => hb (.inr ⟨by rw [hnode]; exact h1, by unfold par at h2 ⊢; rw [e]; exact h2, ?_⟩)⟩
        by_cases e' : b = c
        · subst e'; exact horg1
        · rw [horg2 b e', e]; exact h3
  refine ⟨S.good, S.ser, S.t2, hmk.trans h.marks, R h.rel0 h.rel, h.rel0, R h.relb0 h.relb, h.relb0, h.K0le, fun e => ?_, ?_, by rw [hnode]; exact tagx1, by rw [hnode]; exact hkid, ?_, hso, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_⟩
  · obtain ⟨h1, h2⟩ := split e
    rw [hnode]; exact hsup h2 (h.sup h1)
  · obtain ⟨qs, h1, h2⟩ := hcur
    refine ⟨qs, by rw [hnode]; exact h1, fun d hd => ?_⟩
    have hdc : d ≠ c := fun e => by subst e; rw [hdone, upd_same] at hd; cases hd
    rw [hdone, upd_ne _ _ hdc] at hd
    rw [hsub d hdc]; exact h2 d hdc hd
  · intro d w' e
    by_cases hd : d = c
    · subst hd; rw [horg1] at e; cases e; exact S.good.old _
    · rw [horg2 d hd] at e; exact Nat.lt_of_lt_of_le (h.orgOld d w' e) S.rel.mono.next
  · intro d hd
    by_cases e : d = c
    · subst e; rw [horg1]; nofun
    · rw [hdone, upd_ne _ _ e] at hd; rw [horg2 d e]; exact h.fin d hd
  · intro c' d h1 h2 h3 h4
    rw [hnode] at h1 h2; rw [hidx, hidx] at h4
    by_cases e : d = c
    · subst e; rw [hdone, upd_same]
    · rw [hdone, upd_ne _ _ e]
      by_cases e' : c' = c
      · subst e'
        cases hd : F.done d with
        | true => rfl
        | false => have := hmin' d h2 hd e; omega
      · rw [hdone, upd_ne _ _ e'] at h3; exact h.seg c' d h1 h2 h3 h4
  · intro d h1 h2
    rw [hnode] at h1
    by_cases e : d = c
    · subst e; exact hfit
    · obtain ⟨h3, h4⟩ := back d e h2; exact fit d e h4 (h.ag d h1 h3)
  · intro d s h1 h2 h3 h4 h5
    rw [hnode] at h1
    by_cases e : d = c
    · subst e; exact htd s h3 h4 h5
    · obtain ⟨h6, h7⟩ := back d e h2
      rw [hsub d e] at h4
      exact (S.rel.tags d h7).mpr (h.tagd d s h1 h6 (by unfold par at h3 ⊢; rw [← h7]; exact h3) h4 h5)
  · intro e1 e2 d h1 h2
    obtain ⟨e3, e4⟩ := split e1; obtain ⟨e5, e6⟩ := splitm e2
    rw [hnode] at h1; rw [hidx] at h2
    by_cases e : d = c
    · subst e; exact ⟨⟨_, horg1, .inl rfl⟩, hfit⟩
    · rw [hdone, upd_ne _ _ e] at h2
      obtain ⟨⟨w', h3, h4⟩, h5⟩ := h.vis e3 e5 d h1 h2
      have h3' : F1.org d = some w' := (horg2 d e).trans h3
      rcases S.near e4 e6 d (hkx d h1) e with h6 | ⟨h6, p, h7, h8⟩
      · exact ⟨⟨w', h3', h4.imp h6.trans fun h4 => ⟨(S.rel.tags d h6).mpr h4.1, by unfold par at h4 ⊢; rw [h6]; exact h4.2⟩⟩, fit d e h6 h5⟩
      · refine ⟨⟨w', h3', .inr ⟨h6, by rw [h7]; nofun⟩⟩, ?_, ?_⟩
        · rw [hnode, hsub d e, h7]; intro e7; cases e7
          exact h5.1 (h8.resolve_left fun h => h rfl)
        · rw [hsub d e]; exact fun h9 => S.rel.mono.home _ (h5.2 h9)
  · intro e1 e2 d h1 h2 h3
    obtain ⟨e3, e4⟩ := split e1; obtain ⟨e5, e6⟩ := splitm e2
    rw [hnode] at h1; rw [hidx] at h3
    by_cases e : d = c
    · subst e; exact horg1
    · rw [hdone, upd_ne _ _ e] at h2
      rw [horg2 d e]
      rcases hlate e1 e2 with h4 | h4
      · exact absurd (h.seg d c h1 hkc h2 (by omega)) (by rw [hdc]; nofun)
      · rw [h4 d (hkx d h1)]; exact h.late e3 e5 d h1 h2 h3
  · intro e1 b hb
    have h1 := h.rel.kap; have h2 := S.rel.kap; have h3 := h.K0le
    have e2 : kap L1.mem = kap L.mem := by omega
    rcases hnew e2 b hb with h4 | ⟨h4, h5⟩
    · exact .inr (.inl h4)
    · rcases h.kk (by omega) b h4 with h6 | h6 | h6 | ⟨y, h6, h7, h8, h9⟩
      · exact .inl h6
      · exact .inr (.inl (h6.mono S.rel.mono.home))
      · exact .inr (.inr (.inl (by rw [hnode]; exact h6)))
      · have hy : y ≠ c := fun e => by subst e; exact h5 h7 ⟨h8, h9⟩
        have hyH : L.H y := h9.home_up h4
        have hyx : Und L.mem y F.node := .up h8 hyH.not_kept .refl
        have key : ∀ z, Und L.mem z y → par L1.mem z = par L.mem z := fun z hz =>
          S.keep e2 z (hz.trans hyx) fun ⟨h10, h11⟩ => hy (hz.unique h10 h.own h8 h11)
        refine .inr (.inr (.inr ⟨y, by rw [hnode]; exact h6, by rw [horg2 y hy]; exact h7, by rw [hnode, key y .refl]; exact h8, ?_⟩))
        clear h4 h5 hb
        induction h9 with
        | refl => exact .refl
        | up h12 h13 h14 ih =>
          exact .up ((key _ (.up h12 h13 h14)).trans h12) (fun h => h13 (S.rel.mono.kept _ h)) (ih h6 h7 h8 hy hyH hyx key)
/-- Failed to collect the child, but the node itself is as it was: κ has decreased.  Once more from the same child. -/
theorem Mid.retry {S0 Lb Lp pos ms L F} (h : Mid ord rk t w S0 Lb Lp pos ms L F) {L1 : Live n α} {s : Wrap n α} {R' E'}
    (hg : Good t w L1) (hser : SerOK L1) (ht : T2 L1) (hr : Rel rk R' E' L L1) (hR : R' ≤ rk F.node) (hk : kap L1.mem < kap L.mem)
    (hmk : L1.marks = L.marks) (hs : L1.mem.link F.node = s)
    (hcur : ∃ qs, (L1.mem.link F.node).content = .own qs ∧ ∀ d, F.done d = false → F.new.sub d = qs.sub d) :
    Mid ord rk t w S0 Lb Lp pos ms L1 { F with sup := s } := by
  have hk' := h.rel.kap; have hK := h.K0le
  have back : ∀ d, F.org d = some (L1.mem.link d) → F.org d = some (L.mem.link d) ∧ L1.mem.link d = L.mem.link d := by
    intro d e
    have := link_back (hr.mono.ids d) (h.orgOld d _ e) rfl
    exact ⟨by rw [this]; exact e, this.symm⟩
  have parx1 : par L1.mem F.node = none := by obtain ⟨qs, h1, _⟩ := hcur; exact par_own h1
  have hne : kap L1.mem ≠ kap Lp.mem := by omega
  have hsup : s.id < L1.mem.next := by rw [← hs]; exact hg.old _
  exact {
    good := hg, ser := hser, t2 := ht, marks := hmk.trans h.marks, rel0 := h.rel0, K0le := hK, cur := hcur, supOld := hsup
    rel := h.rel.comp h.rel0 hr hR fun e => absurd e hne
    relb0 := h.relb0
    relb := h.relb.comp h.relb0 hr hR fun e => absurd e (by omega)
    sup := fun _ => hs
    tag := (hr.mono.home _ h.homeX).tag parx1
    kid := h.kid, fin := h.fin, seg := h.seg
    orgOld := fun d w' e => Nat.lt_of_lt_of_le (h.orgOld d w' e) hr.mono.next
    ag := fun d h1 h2 => by
      obtain ⟨h3, h4⟩ := back d h2
      have := h.ag d h1 h3
      exact ⟨fun h5 => this.1 (by unfold par at h5 ⊢; rw [← h4]; exact h5), fun h5 => hr.mono.home _ (this.2 h5)⟩
    tagd := fun d s h1 h2 h3 h4 h5 => by
      obtain ⟨h6, h7⟩ := back d h2
      exact (hr.tags d h7).mpr (h.tagd d s h1 h6 (by unfold par at h3 ⊢; rw [← h7]; exact h3) h4 h5)
    vis := fun e => absurd e hne
    late := fun e => absurd e hne
    kk := fun e => by omega }

/-! ## When something was taken out -/

/-- Only what is allowed happens when nodes are taken out (and tagged at the entry just after that). -/
theorem Cut.stp {L L1 : Live n α} {D : Fin n → Prop} {x c : Fin n} (hg : Good t w L) (hs1 : SerOK L1) (hg1 : Good t w L1) (ht : T2 L)
    (h : Cut L.mem L1.mem D) (hD : D c) (hS : CutSer L L1 D c) (hC : CutCalm L L1 D c) (hcx : rk c < rk x)
    (hx : par L.mem x = none) (htx : L.tg x) (hme : L1.me = L.me)
    (hcase : (L1.moved = L.moved ∧ L1.tg c ∧ (par L.mem c = some x ∨ par L.mem c = none)) ∨
      (L1.moved = L.moved + 1 ∧ ¬ L.H c ∧ par L.mem c ≠ none)) :
    Stp rk t w x c L L1 ∧ (kap L1.mem = kap L.mem → ∀ b, L1.H b → (L.H b ∧ ¬ Und L.mem b c) ∨ Und L1.mem b c) := by
  have hne : c ≠ x := fun e => by subst e; exact Nat.lt_irrefl _ hcx
  have hl := hg.latest
  have hxH : L.H x := .own hx htx
  have hpc : par L1.mem c = none := h.par_on hD
  have old := hg.old
  have changed : ∀ b, D b → L1.mem.link b ≠ L.mem.link b := fun b hb e => by have := h.new b hb; rw [e] at this; have := old b; omega
  have tgoff : ∀ b, ¬ D b → (L1.tg b ↔ L.tg b) := fun b hb => by
    unfold Live.tg; rw [hS.off b hb fun e => hb (e ▸ hD), hme]
  have hcH : ¬ L.H c ∨ par L.mem c = some x ∨ par L.mem c = none := hcase.elim (fun h => .inr h.2.2) fun h => .inl h.2.1
  have hmono : Mono L.mem L.tg L1.mem L1.tg := h.mono hl (fun b hb hh => by
    by_cases e : b = c
    · subst e; rcases hcase with h1 | h1
      · exact h1.2.1
      · exact absurd hh h1.2.1
    · exact (hS.home b hb e hh).trans hme.symm) fun b hb => (tgoff b hb).mpr
  -- if κ is the same, there is no gap among what was taken out
  have nokept : kap L1.mem = kap L.mem → ∀ b, D b → ¬ Kept L.mem b := fun e b hb hk =>
    ((h.kept hl).mp ((hmono.kept_iff e b).mpr hk)).2 hb
  -- what was taken out above `c` is not `Home`, or is `x`
  have above : kap L1.mem = kap L.mem → ∀ b, D b → b ≠ c → ¬ L.H c ∨ b = x := fun e b hb hbc => by
    rcases hcH with h1 | h1 | h1
    · exact .inl h1
    · have := hC.und (nokept e) b hb hbc
      cases this with
      | refl => exact absurd rfl hbc
      | up h2 _ h3 => rw [h1] at h2; cases h2; exact .inr (h3.own_eq hx).symm
    · exact absurd ((hC.und (nokept e) b hb hbc).own_eq h1).symm hbc
  have aboveH : kap L1.mem = kap L.mem → ∀ b, D b → b ≠ c → L.H b → b = x := fun e b hb hbc hh => by
    rcases above e b hb hbc with h1 | h1
    · exact absurd ((hC.und (nokept e) b hb hbc).home hh) h1
    · exact h1
  have cHome : kap L1.mem = kap L.mem → L.H c → par L.mem c = some x ∨ par L.mem c = none := fun _ hh => hcH.resolve_left fun h => h hh
  have hnew : kap L1.mem = kap L.mem → ∀ b, L1.H b → (L.H b ∧ ¬ Und L.mem b c) ∨ Und L1.mem b c := fun e b hb => by
    refine h.home_new hl (fun b hb hbc hb1 => ?_) (fun b hb => (tgoff b hb).mp) hD hb
    rcases above e b hb hbc with h1 | h1
    · exact absurd (hb1.trans hme) (hC.calm (nokept e) h1 b hb hbc)
    · subst h1; exact ⟨hxH, fun h => hne (h.own_eq hx).symm⟩
  have hsub : ∀ b q, (L.mem.link b).content = .own q → ∃ q', (L1.mem.link b).content = .own q' ∧ q'.sub = q.sub := fun b q h1 => by
    by_cases hb : D b
    · obtain ⟨q0, q', h2, h3, h4⟩ := h.on b hb
      cases h2.det (.own h1); exact ⟨q', h3, h4⟩
    · exact ⟨q, by rw [h.off b hb]; exact h1, rfl⟩
  refine ⟨⟨hg1, hs1, ht.of hmono.home fun a => ?_, ⟨⟨hmono, hme, fun b e => ?_, ?_, fun e => ?_, fun b q h1 _ => ?_⟩, fun e => ⟨?_, ?_, ?_, ?_⟩⟩,
    fun q h1 => ?_, fun e e' d h1 h2 => .inl ?_, fun e z h1 h2 => ?_⟩, hnew⟩
  · by_cases ha : D a
    · exact .inr (.inl (h.par_on ha))
    · exact .inl ⟨h.off a ha, (tgoff a ha).mp⟩
  · exact tgoff b fun hb => changed b hb e
  · rcases hcase with h1 | h1 <;> omega
  · obtain ⟨_, h1, h2⟩ := hcase.resolve_left fun h => e h.1
    exact hmono.mu_lt h2 h1 (.inl hpc)
  · exact hsub b q h1
  · intro r h1 h2 h3
    refine h.off r fun hb => ?_
    have := aboveH e r hb (fun e => by subst e; omega) (.own h1 h2)
    subst this; exact Nat.lt_irrefl _ h3
  · intro b r hb h1 h2 h3
    have hrH : L.H r := .own h1 h2
    by_cases hd : D b
    · by_cases hbc : b = c
      · subst hbc
        rcases cHome e (hb.home hrH) with h4 | h4
        · cases hb with
          | refl => rw [h1] at h4; cases h4
          | up h5 _ h6 => rw [h4] at h5; cases h5; rw [h6.own_eq hx] at h3; exact absurd h3 (Nat.lt_irrefl _)
        · rw [hb.own_eq h4] at hcx; omega
      · have := aboveH e b hd hbc (hb.home hrH)
        subst this; rw [hb.own_eq hx] at h3; exact absurd h3 (Nat.lt_irrefl _)
    · exact h.par_off hd
  · intro b hb h1 h2
    have hbc : b ≠ c := fun e => hb (.inr ⟨e, hpc⟩)
    refine h.off b fun hd => ?_
    rcases above e b hd hbc with h3 | h3
    · exact hC.calm (nokept e) h3 b hd hbc (h1.trans hme)
    · exact hb (.inl h3)
  · intro e' b hb
    have hbc : b ≠ c := fun e => hb (.inr ⟨e, hpc⟩)
    left; refine h.off b fun hd => ?_
    obtain ⟨_, h3, h4⟩ := hcase.resolve_right fun h => by omega
    have := hC.und (nokept e) b hd hbc
    rcases h4 with h4 | h4
    · cases this with
      | refl => exact hbc rfl
      | up h5 _ h6 => rw [h4] at h5; cases h5; exact hb (.inl (h6.own_eq hx).symm)
    · exact hbc (this.own_eq h4).symm
  · exact hsub x q h1
  · refine h.off d fun hd => ?_
    obtain ⟨_, h3, h4⟩ := hcase.resolve_right fun h => by omega
    have := hC.und (nokept e) d hd h2
    rcases h4 with h4 | h4
    · cases this with
      | refl => exact h2 rfl
      | up h5 _ h6 => rw [h4] at h5; cases h5; exact h1 (h6.own_eq hx).symm
    · exact h2 (this.own_eq h4).symm
  · by_cases hd : D z
    · have hzH := h1.home hxH
      by_cases hzc : z = c
      · subst hzc
        rcases cHome e hzH with h3 | h3
        · exact absurd ⟨.refl, h3⟩ h2
        · exact absurd (h1.own_eq h3) hne
      · rw [aboveH e z hd hzc hzH, hx]; exact h.par_on (aboveH e z hd hzc hzH ▸ hd)
    · exact h.par_off hd
theorem Stp.und {x c : Fin n} {L L1 : Live n α} (S : Stp rk t w x c L L1) (e : kap L1.mem = kap L.mem) {z} (h1 : Und L.mem z x)
    (h2 : ¬ (Und L.mem z c ∧ par L.mem c = some x)) : Und L1.mem z x := by
  have hk := S.keep e; have hm := S.rel.mono.kept
  clear S
  induction h1 with
  | refl => exact .refl
  | up h3 h4 h5 ih =>
    exact .up ((hk _ (.up h3 h4 h5) h2).trans h3) (fun h => h4 (hm _ h)) (ih (fun h => h2 ⟨.up h3 h4 h.1, h.2⟩) hk)

/-- Then `c` is bundled. -/
theorem Stp.comp {x c : Fin n} {L L1 L2 : Live n α} (S : Stp rk t w x c L L1) (ho : ∀ a, (L.mem.link a).id < L.mem.next) (hcx : rk c < rk x)
    (hx : par L.mem x = none) (htx : L.tg x) (hg : Good t w L2) (hs : SerOK L2) (ht : T2 L2) (hr : Rel rk (rk c) (fun b => b = c) L1 L2)
    (hp : par L2.mem c = none) : Stp rk t w x c L L2 ∧ (kap L2.mem = kap L.mem → kap L1.mem = kap L.mem ∧ kap L2.mem = kap L1.mem) := by
  have hne : x ≠ c := fun e => by subst e; exact Nat.lt_irrefl _ hcx
  have split : kap L2.mem = kap L.mem → kap L1.mem = kap L.mem ∧ kap L2.mem = kap L1.mem := fun e =>
    have h1 := S.rel.kap; have h2 := hr.kap; ⟨by omega, by omega⟩
  have hx1 : par L1.mem x = none ∧ L1.tg x := by
    obtain ⟨q, h1⟩ := own_of_par hx
    obtain ⟨q', h2, _⟩ := S.subx q h1
    exact ⟨par_own h2, (S.rel.mono.home x (.own hx htx)).tag (par_own h2)⟩
  refine ⟨⟨hg, hs, ht, ?_, fun q h1 => ?_, fun e e' d h1 h2 => ?_, fun e z h1 h2 => ?_⟩, split⟩
  · refine S.rel.comp ho hr (Nat.le_of_lt hcx) fun _ b hb => ⟨fun h => hb (.inr ⟨h, hp⟩), fun h => ?_⟩
    rcases h with h | h
    · exact absurd (.inl h) hb
    · exact absurd (.inr ⟨h.1, hp⟩) hb
  · obtain ⟨q1, h2, h3⟩ := S.subx q h1
    obtain ⟨q2, h4, h5⟩ := hr.subs x q1 h2 hcx
    exact ⟨q2, h4, h5.trans h3⟩
  · obtain ⟨e1, e2⟩ := split e
    have h3 := S.rel.moved; have h4 := hr.moved
    rcases (hr.calm e2).put (by omega) d h2 with h5 | ⟨h5, p, h6, h7⟩
    · rcases S.near e1 (by omega) d h1 h2 with h8 | ⟨h8, p, h9, h10⟩
      · exact .inl (h5.trans h8)
      · exact .inr ⟨(hr.tags d h5).mpr h8, p, by unfold par at h9 ⊢; rw [h5]; exact h9, h10⟩
    · refine .inr ⟨h5, p, h6, ?_⟩
      rcases h7 with h7 | h7
      · exact .inl fun e => by subst e; omega
      · by_cases e3 : p = x
        · subst e3; right
          rcases S.near e1 (by omega) d h1 h2 with h8 | ⟨_, p', h9, h10⟩
          · unfold par at h7 ⊢; rw [← h8]; exact h7
          · rw [h7] at h9; cases h9; exact h10.resolve_left fun h => h rfl
        · exact .inl e3
  · obtain ⟨e1, e2⟩ := split e
    have hz : par L1.mem z = par L.mem z := S.keep e1 z h1 h2
    have hu : Und L1.mem z x := S.und e1 h1 h2
    exact ((hr.calm e2).under z x hu hx1.1 hx1.2 hcx).trans hz
end KameLive
