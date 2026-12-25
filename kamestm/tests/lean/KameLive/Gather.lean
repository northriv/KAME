import KameLive.Same
/-!
Proof (15): from the middle.  What holds during a pass, and collecting one child.  No need to read this; Lean checks
it.

It corresponds to `Collect.lean`.  Everything is said under the condition that μ is still the value `K` of the
beginning of the pass.  For a pass begun before the others stopped, `K` is one larger, so that nothing is assumed.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α} {Z : Prop}

/-- The packet of the child `d` is complete. -/
def Full (F : Frame n α) (d : Fin n) : Prop := ∃ s, F.new.sub d = .pkt s ∧ s.missing = false

/-- If the wrapper remembered says that the child is in `F`, its packet is complete. -/
def SlotOK (F : Frame n α) : Prop := ∀ d w', F.org d = some w' → w'.content.parent = some F.node → Full F d

/-- The child `d` has been collected, and if it has changed, it is tagged and in its parent. -/
def Took' (L : Live n α) (F : Frame n α) (d : Fin n) : Prop :=
  (∃ w', F.org d = some w' ∧ (L.mem.link d = w' ∨ (L.tg d ∧ par L.mem d ≠ none))) ∧ (par L.mem d = some F.node → Full F d)

/-- What holds if μ is still that of the beginning of the pass. -/
structure Cl (ord : Fin n → List (Fin n)) (w : World n α) (mk pos : Nat) (L : Live n α) (F : Frame n α) : Prop where
  mv : L.moved = mk
  sup : L.mem.link F.node = F.sup
  tag : L.tg F.node
  seg : ∀ c d, w.kid F.node c = true → w.kid F.node d = true → F.done c = true → idx ord F d < idx ord F c → F.done d = true
  vis : ∀ d, w.kid F.node d = true → (F.done d = true ∨ pos ≤ idx ord F d) → Took' L F d
  late : ∀ d, w.kid F.node d = true → F.done d = true → pos ≤ idx ord F d → F.org d = some (L.mem.link d)

/-- While collecting.  `Lb`: at the beginning of `bundle()`; `K`: the μ of the beginning of this pass. -/
structure Md (Z : Prop) (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (Lb : Live n α) (K pos mk : Nat)
    (ms : List Nat) (L : Live n α) (F : Frame n α) : Prop where
  good : Good t w L
  ser : SerOK L
  marks : L.marks = mk :: ms
  slot : SlotOK F
  le : L.mu ≤ K
  relb : Rl rk (rk F.node) (Ex w L F) Lb L
  relb0 : ∀ a, (Lb.mem.link a).id < Lb.mem.next
  cur : ∃ qs, (L.mem.link F.node).content = .own qs ∧ ∀ d, F.done d = false → F.new.sub d = qs.sub d
  kid : F.new.kid = w.kid F.node
  cl : L.mu = K → Cl ord w mk pos L F
  tk : Tk rk (rk F.node) Lb L
  /-- How the tags are set.  Said only if `F` is known from the beginning (`Z`). -/
  tn : Z → Nul L F ∧ Tn Lb L

/-- Has collected the child `c`. -/
theorem Md.take {Lb K pos mk ms} {L : Live n α} {F : Frame n α} (h : Md Z ord rk t w Lb K pos mk ms L F) (hrk : ∀ a c, w.kid a c = true → rk c < rk a)
    {c} (hc : Frame.next ord F = some c) {L1 : Live n α} {F1 : Frame n α} (hg : Good t w L1) (hs : SerOK L1)
    (S : Rl rk (rk c) (fun b => b = F.node ∨ (b = c ∧ par L1.mem c = none)) L L1) (T : Tk rk (rk F.node) L L1) (N : Tn L L1)
    (hnul : Z → F1.new.sub c = .null → Kept L1.mem c → L1.tg c) (hmk : L1.marks = L.marks) (hnode : F1.node = F.node) (horg : F1.org = upd F.org c (some (L1.mem.link c)))
    (hdone : F1.done = upd F.done c true) (hsub : ∀ d, d ≠ c → F1.new.sub d = F.new.sub d) (hkid : F1.new.kid = w.kid F.node)
    (hsup : L1.mu = K → L1.mem.link F.node = F1.sup)
    (hfit : par L1.mem c = some F.node → Full F1 c)
    (hlate : L1.mu = K → idx ord F c < pos ∨ ∀ b, b ≠ F.node → L1.mem.link b = L.mem.link b) :
    Md Z ord rk t w Lb K pos mk ms L1 F1 := by
  obtain ⟨hkc, hdc, hmin⟩ := next_some hc
  rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hkx : ∀ d, w.kid F.node d = true → d ≠ F.node := fun d hd e => by have := hrk _ _ hd; rw [e] at this; omega
  have hidx : ∀ d, idx ord F1 d = idx ord F d := fun d => by unfold idx; rw [hnode]
  have horg1 : F1.org c = some (L1.mem.link c) := by rw [horg, upd_same]
  have horg2 : ∀ d, d ≠ c → F1.org d = F.org d := fun d hd => by rw [horg, upd_ne _ _ hd]
  have full : ∀ d, d ≠ c → Full F d → Full F1 d := fun d hd ⟨s, h1, h2⟩ => ⟨s, (hsub d hd).trans h1, h2⟩
  have hle := S.toCore.mu
  have hle0 := h.le
  refine ⟨hg, hs, hmk.trans h.marks, ?_, Nat.le_trans hle hle0, ?_, h.relb0, ?_, by rw [hnode]; exact hkid, fun e => ?_,
    by rw [hnode]; exact h.tk.trans h.relb.toCore T (Nat.le_refl _), fun z => ⟨fun d w' hd => ?_, (h.tn z).2.trans N T⟩⟩
  · intro d w' e1 e2
    rw [hnode] at e2
    by_cases e : d = c
    · subst e; rw [horg1] at e1; cases e1; exact hfit e2
    · rw [horg2 d e] at e1; exact full d e (h.slot d w' e1 e2)
  · rw [hnode]
    refine h.relb.comp h.relb0 S (Nat.le_of_lt hcx) (fun b hb => ?_) fun e b hb => ⟨fun h1 => hb ?_, fun h1 => ?_⟩
    · rcases hb with hb | hb
      · exact .inl (.inl (by rw [hnode]; exact hb))
      · exact .inr (Nat.le_of_lt (hrk _ _ hb.1))
    · rcases h1 with h1 | ⟨rfl, h1⟩
      · exact .inl (by rw [hnode]; exact h1)
      · exact .inr ⟨by rw [hnode]; exact hkc, h1, horg1⟩
    · rcases h1 with h1 | ⟨h1, h2, h3⟩
      · exact absurd (.inl (by rw [hnode]; exact h1)) hb
      · refine ⟨h2, fun e => hb (.inr ⟨by rw [hnode]; exact h1, by unfold par at h2 ⊢; rw [e]; exact h2, ?_⟩)⟩
        by_cases e' : b = c
        · subst e'; exact horg1
        · rw [horg2 b e', e]; exact h3
  · obtain ⟨qs, h1, h2⟩ := h.cur
    obtain ⟨q', h3, h4⟩ := S.subs _ _ h1 hcx
    refine ⟨q', by rw [hnode]; exact h3, fun d hd => ?_⟩
    have hdc : d ≠ c := fun e => by subst e; rw [hdone, upd_same] at hd; cases hd
    rw [hdone, upd_ne _ _ hdc] at hd
    rw [hsub d hdc, h4]; exact h2 d hd
  · have e1 : L.mu = K := by omega
    have e2 : L1.mu = L.mu := by omega
    have C := h.cl e1; have P := S.same e2
    have hx1 : par L1.mem F.node = none := by
      obtain ⟨qs, h1, _⟩ := h.cur; obtain ⟨q', h3, _⟩ := S.subs _ _ h1 hcx; exact par_own h3
    have hx0 : par L.mem F.node = none := by obtain ⟨qs, h1, _⟩ := h.cur; exact par_own h1
    refine ⟨(S.toCore.mv e2).trans C.mv, by rw [hnode]; exact hsup e, by rw [hnode]; exact (S.mono.home _ (.own hx0 C.tag)).tag hx1, ?_, ?_, ?_⟩
    · intro c' d h1 h2 h3 h4
      rw [hnode] at h1 h2; rw [hidx, hidx] at h4
      by_cases e : d = c
      · subst e; rw [hdone, upd_same]
      · rw [hdone, upd_ne _ _ e]
        by_cases e' : c' = c
        · subst e'
          cases hd : F.done d with
          | true => rfl
          | false => have := hmin d (h.kid ▸ h2) hd e; omega
        · rw [hdone, upd_ne _ _ e'] at h3; exact C.seg c' d h1 h2 h3 h4
    · intro d h1 h2
      rw [hnode] at h1; rw [hidx] at h2
      by_cases e : d = c
      · subst e; exact ⟨⟨_, horg1, .inl rfl⟩, by rw [hnode]; exact hfit⟩
      · rw [hdone, upd_ne _ _ e] at h2
        obtain ⟨⟨w', h3, h4⟩, h5⟩ := C.vis d h1 h2
        have h3' : F1.org d = some w' := (horg2 d e).trans h3
        rcases P.put d (fun h => h.elim (hkx d h1) fun h => e h.1) with h6 | ⟨h6, p, h7, h8⟩
        · refine ⟨⟨w', h3', h4.imp h6.trans fun h4 => ⟨(S.tags d h6).mpr h4.1, by unfold par at h4 ⊢; rw [h6]; exact h4.2⟩⟩, fun h7 => full d e (h5 ?_)⟩
          rw [hnode] at h7; unfold par at h7 ⊢; rw [← h6]; exact h7
        · refine ⟨⟨w', h3', .inr ⟨h6, by rw [h7]; nofun⟩⟩, fun h9 => full d e (h5 ?_)⟩
          rw [hnode, h7] at h9; cases h9
          exact h8.resolve_left (by omega)
    · intro d h1 h2 h3
      rw [hnode] at h1; rw [hidx] at h3
      by_cases e : d = c
      · subst e; exact horg1
      · rw [hdone, upd_ne _ _ e] at h2
        rw [horg2 d e]
        rcases hlate (by omega) with h4 | h4
        · exact absurd (C.seg d c h1 hkc h2 (by omega)) (by rw [hdc]; nofun)
        · rw [h4 d (hkx d h1)]; exact C.late d h1 h2 h3
  · by_cases e : d = c
    · subst e; rw [horg1] at hd; cases hd; exact ⟨hg.old d, fun _ => hnul z⟩
    · rw [horg2 d e] at hd; rw [hsub d e]; exact (h.tn z).1.step S.toCore T d w' hd

/-! ## How the inner `bundle()` ends -/

/-- `bundle(x)` with Phase 3 done.  `L0` is just after the entry. -/
structure Rd (Z : Prop) (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (tx : Tx n α) (outer : Caller n α) (x : Fin n) (ms : List Nat)
    (L0 L : Live n α) (F : Frame n α) : Prop where
  good : Good t w L
  ser : SerOK L
  pc : L.pc = .phase3 tx outer F
  node : F.node = x
  nxt : Frame.next ord F = none
  all : F.allDone
  marks : L.marks = L.moved :: ms
  sup : L.mem.link x = F.sup
  cont : (L.mem.link x).content = .own F.new
  tag : L.tg x
  rel : Rl rk (rk x) (fun b => b = x) L0 L
  tk : Tk rk (rk x) L0 L
  tn : Z → Tn L0 L

/-- Gave up and returned to the outer one.  μ is less than `K`. -/
structure Fl (Z : Prop) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (tx : Tx n α) (outer : Caller n α) (x : Fin n) (ms : List Nat) (L0 : Live n α) (K : Nat)
    (L : Live n α) : Prop where
  good : Good t w L
  ser : SerOK L
  pc : L.pc = giveUp tx outer
  marks : L.marks = ms
  less : L.mu < K
  core : Core rk (rk x) L0 L
  tk : Tk rk (rk x) L0 L
  tn : Z → Tn L0 L
  col : L.col = false

/-- If `bundle(x)` moves on from just after the entry, it always gets to just before Phase 4, or μ decreases and it
gives up. -/
def Acts (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (x : Fin n) : Prop :=
  ∀ {tx : Tx n α} {outer : Caller n α} {ms : List Nat} {L : Live n α} {q : Packet n α},
    L.pc = .collect tx outer (.begin x (L.mem.link x) q) → (L.mem.link x).content = .own q → L.tg x → L.marks = L.moved :: ms →
    ms.length = depth outer → Good t w L → SerOK L →
    ∃ L1, Reach ord L L1 ∧ ((∃ F, Rd True ord rk t w tx outer x ms L L1 F) ∨ Fl True rk t w tx outer x ms L L.mu L1)

/-- Phase 4 of the inner `bundle(x)`. -/
theorem Rd.finish_in {tx : Tx n α} {outer : Caller n α} {x : Fin n} {ms} {L0 L : Live n α} {F : Frame n α}
    (h : Rd Z ord rk t w tx outer x ms L0 L F) (hin : outer.inner = true) (hms : ms.length = depth outer) (ho : ∀ a, (L0.mem.link a).id < L0.mem.next) :
    ∃ L1 q, Reach ord L L1 ∧ L1.pc = (bundled tx outer x (L1.mem.link x) q).1 ∧ (L1.mem.link x).content = .own q ∧
      L1.tg x ∧ L1.marks = ms ∧ Good t w L1 ∧ SerOK L1 ∧ Rl rk (rk x) (fun b => b = x) L0 L1 ∧ Tk rk (rk x) L0 L1 ∧ (Z → Tn L0 L1) := by
  obtain ⟨g, hm, hF⟩ := h.good.phase3 h.pc
  have hwf : ∀ c s, F.new.sub c = .pkt s → WF c s := fun c s e => by
    obtain ⟨w', _, h2, _⟩ := hF.kids c (kid_pkt e)
    rcases h2 with ⟨h2, _⟩ | ⟨s', h2, h3, _⟩
    · rw [e] at h2; cases h2
    · rw [e] at h2; cases h2; exact h3
  have hnode := h.node; subst hnode
  obtain ⟨L1, q, e, h1, h2, _, h3, h4, h5, h6, h7, _, h9, h10⟩ := next_phase4 h.pc h.nxt h.all h.marks h.sup fun hp =>
    gate_of (gate_full (q := F.new.mark false) (show F.new.partial = false by simpa [hin] using hp) hwf)
  obtain ⟨h7, h8⟩ := h7 fun e => by subst e; cases hin
  have h1 : KameLive.next ord L = some (L1, Event.silent) := by rw [h1, h5]; cases outer <;> first | rfl | cases hin
  have hts : ∀ b, L1.tg b ↔ L.tg b := fun b => by unfold Live.tg; rw [h6, h8]
  have r1 := own_rl (rk := rk) h.good h.cont h3 h2 h.tag hts h8 h9
  have hc1 : (L1.mem.link F.node).content = .own q := by rw [h3, set_same]
  obtain ⟨tk1, tn1⟩ := Tk.own (rk := rk) r1.mono hc1 (fun b hb => by rw [h3, set_ne hb]) (fun b _ => hts b) (Nat.le_refl _)
  refine ⟨L1, q, .one h1, h4, hc1, (hts _).mpr h.tag, ?_, h.good.next h1, ?_, ?_, h.tk.trans h.rel.toCore tk1 (Nat.le_refl _), fun z => (h.tn z).trans tn1 tk1⟩
  · rw [h10, h4, h.marks]; exact drop_tail (hms.trans (by cases outer <;> first | rfl | cases hin))
  · unfold SerOK; rw [h6, h7, h8]; exact h.ser
  · exact h.rel.comp ho r1 (Nat.le_refl _) (fun b hb => .inl hb) fun _ b hb => ⟨hb, fun h => absurd h hb⟩

/-- Phase 4 of the inner `bundle(x)`. -/
theorem Rd.finish {tx : Tx n α} {G : Frame n α} {outer : Caller n α} {x : Fin n} {ms} {L0 L : Live n α} {F : Frame n α}
    (h : Rd Z ord rk t w tx (.bundle G outer) x ms L0 L F) (hms : ms.length = depth outer + 1) (ho : ∀ a, (L0.mem.link a).id < L0.mem.next) :
    ∃ L1 q, Reach ord L L1 ∧ L1.pc = .collect tx outer (G.take x (L1.mem.link x) (.pkt q)) ∧ (L1.mem.link x).content = .own q ∧
      L1.tg x ∧ L1.marks = ms ∧ Good t w L1 ∧ SerOK L1 ∧ Rl rk (rk x) (fun b => b = x) L0 L1 ∧ Tk rk (rk x) L0 L1 ∧ (Z → Tn L0 L1) :=
  h.finish_in rfl hms ho

/-! ## Collecting one child -/

/-- What has to be shown for one child. -/
def Goal2 (Z : Prop) (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (Lb : Live n α) (K pos mk : Nat)
    (ms : List Nat) (tx : Tx n α) (outer : Caller n α) (F : Frame n α) (c : Fin n) (L : Live n α) : Prop :=
  ∃ L1, Reach ord L L1 ∧ ((∃ F1, L1.pc = .collect tx outer F1 ∧ Md Z ord rk t w Lb K pos mk ms L1 F1 ∧ F1.node = F.node ∧ F1.done = upd F.done c true) ∨
    Fl Z rk t w tx outer F.node ms Lb K L1)

theorem Goal2.reach {Lb K pos mk ms tx outer F c} {L L1 : Live n α} (h : Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L1) (hr : Reach ord L L1) :
    Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L := by
  obtain ⟨L2, h1, h2⟩ := h; exact ⟨L2, hr.trans h1, h2⟩

theorem Good.disturbed {L : Live n α} (h : Good t w L) {tx F outer} (hpc : L.pc = .disturbed tx F outer) :
    ∃ g, MemInv L.mem g w ∧ FrameC t L.mem g F := by
  obtain ⟨g, h1, h2⟩ := h; rw [hpc] at h2; exact ⟨g, h1, h2.1⟩

/-- `disturbed` of the outer `bundle()`: goes on if its node is as it was, and gives up if it has changed.  μ has
decreased. -/
theorem disturbed_goal2 {Lb K pos mk ms tx outer} {L L1 : Live n α} {F : Frame n α} {c s} (h : Md Z ord rk t w Lb K pos mk ms L F)
    (hms : ms.length = depth outer) (hr : Reach ord L L1) (hpc : L1.pc = .disturbed tx { F with sup := s } outer) (hmk : L1.marks = L.marks)
    (hs : SerOK L1) (hc : Core rk (rk F.node) L L1) (hT : Tk rk (rk F.node) L L1) (hN : Tn L L1) (hk : L1.mu < L.mu ∨ (L.mu < K ∧ L1.mem.link F.node ≠ s))
    (IH : ∀ L2 F1, Md Z ord rk t w Lb K pos mk ms L2 F1 → L2.pc = .collect tx outer F1 → Frame.next ord F1 = Frame.next ord F → F1.node = F.node →
      F1.done = F.done → L2.mu < L.mu → Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L2) :
    Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L := by
  obtain ⟨L2, h1, h2, h3⟩ := next_disturbed hpc (hmk.trans h.marks) hms
  have hr2 : Reach ord L L2 := hr.trans (.one h1)
  have hg2 := h.good.reach hr2
  have hc2 : Core rk (rk F.node) L L2 := hc.trans h.good.old (h2.rel (R := rk F.node) (E := fun _ => False)).toCore (Nat.le_refl _)
  have e2 : L2.mu = L1.mu := by unfold Live.mu; rw [h2.mem, h2.tg]
  have hle := h.le; have hle1 := hc.mu; have hleb := h.relb.toCore.mu
  have hcb := h.relb.toCore.trans h.relb0 hc2 (Nat.le_refl _)
  have hT2 := hT.trans hc (h2.tk (rk := rk) (R := rk F.node)) (Nat.le_refl _)
  have hTb := h.tk.trans h.relb.toCore hT2 (Nat.le_refl _)
  have hN2 : Tn L L2 := hN.trans h2.tn (h2.tk (rk := rk) (R := rk F.node))
  rcases h3 with ⟨h4, h5, h6⟩ | ⟨h4, h5, h6⟩
  · have hk : L1.mu < L.mu := hk.resolve_right fun h => h.2 h4
    obtain ⟨g, _, hF⟩ := hg2.collect h5
    obtain ⟨qs, k1, _, _, k4⟩ := hF.own
    have hlk : L2.mem.link F.node = s := by rw [h2.mem]; exact h4
    have hM : Md Z ord rk t w Lb K pos mk ms L2 { F with sup := s } := {
      good := hg2, ser := h2.serOK hs, marks := h6.trans (hmk.trans h.marks), slot := h.slot, le := by omega
      relb := hcb.rl (by omega), relb0 := h.relb0, cur := ⟨qs, by show (L2.mem.link F.node).content = _; rw [hlk]; exact k1, k4⟩
      kid := h.kid, cl := fun e => by omega, tk := hTb, tn := fun z => ⟨(h.tn z).1.step hc2 hT2, (h.tn z).2.trans hN2 hT2⟩ }
    exact (IH L2 _ hM h5 rfl rfl rfl (by omega)).reach hr2
  · exact ⟨L2, hr2, .inr ⟨hg2, h2.serOK hs, h5, h6, by rcases hk with hk | hk <;> omega, hcb, hTb, fun z => (h.tn z).2.trans hN2 hT2, next_col h1 (by rw [hpc]; nofun) (by rw [hpc]; nofun)⟩⟩

/-- From the entry of the child `c`: ends the inner `bundle(c)` and collects, or tries again, or gives up. -/
theorem enter_act2 {Lb K pos mk ms tx outer} {L La : Live n α} {F : Frame n α} {c s q} (h : Md Z ord rk t w Lb K pos mk ms L F)
    (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (act : Acts ord rk t w c) (hms : ms.length = depth outer)
    (hc : Frame.next ord F = some c) (hr : Reach ord L La) (hpc : La.pc = .enter tx (.bundle { F with sup := s } outer) c (La.mem.link c))
    (hq : (La.mem.link c).content = .own q) (hmiss : q.missing = true) (hmk : La.marks = L.marks) (hsa : SerOK La)
    (hE : ∀ Le, Good t w Le → SerOK Le → (Le.mem = La.mem.set c (.own q) ∨ (Le.mem = La.mem ∧ La.tg c)) → Le.ser = upd La.ser c La.me →
      Le.fresh = La.fresh → Le.me = La.me → Le.moved = La.moved → Rl rk (rk c) (fun b => b = F.node ∨ b = c) L Le ∧ Tk rk (rk F.node) L Le ∧ Tn L Le)
    (hlate : ∀ Le, Le.mu = K → Le.moved = La.moved → Rl rk (rk c) (fun b => b = F.node ∨ b = c) L Le → idx ord F c < pos)
    (hsup : L.mem.link F.node = F.sup → La.mem.link F.node = s)
    (IH : ∀ L2 F1, Md Z ord rk t w Lb K pos mk ms L2 F1 → L2.pc = .collect tx outer F1 → Frame.next ord F1 = Frame.next ord F → F1.node = F.node →
      F1.done = F.done → L2.mu < L.mu → Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L2) :
    Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L := by
  obtain ⟨hkc, hdc, _⟩ := next_some hc
  rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hne : F.node ≠ c := fun e => by rw [← e] at hcx; exact Nat.lt_irrefl _ hcx
  have hmsl : (mk :: ms).length = depth outer + 1 := by simp [hms]
  obtain ⟨Le, e1, e2, e3, e4, e5, e6, e7, e8⟩ := next_enter hpc rfl hq hmiss (by rw [hmk, h.marks]; exact hmsl)
  have hre : Reach ord L Le := hr.trans (.one e1)
  have hge := h.good.reach hre
  have hse : SerOK Le := by
    refine ⟨fun a => ?_, by rw [e6, e5]; exact hsa.2⟩
    rw [e4, e5]; by_cases ha : a = c
    · subst ha; rw [upd_same]; exact hsa.2
    · rw [upd_ne _ _ ha]; exact hsa.1 a
  obtain ⟨S, T, N⟩ := hE Le hge hse e3 e4 e5 e6 e7
  have hqe : (Le.mem.link c).content = .own q := by
    rcases e3 with e3 | ⟨e3, _⟩
    · rw [e3, set_same]
    · rw [e3]; exact hq
  have htc : Le.tg c := by unfold Live.tg; rw [e4, upd_same, e6]
  have hxe : L.mem.link F.node = F.sup → Le.mem.link F.node = s := fun e => by
    rcases e3 with e3 | ⟨e3, _⟩
    · rw [e3, set_ne hne]; exact hsup e
    · rw [e3]; exact hsup e
  obtain ⟨L2, r2, h2⟩ := act (ms := mk :: ms) e2 hqe htc (by rw [e8, e7, hmk, h.marks]) hmsl hge hse
  have hle := h.le; have hle1 := S.toCore.mu
  rcases h2 with ⟨G, h2⟩ | h2
  · obtain ⟨L3, q3, r3, f1, f2, f3, f4, f5, f6, f8, f9, f10⟩ := h2.finish hmsl hge.old
    have hpc3 : par L3.mem c = none := par_own f2
    have hle3 := f8.toCore.mu
    have S3 : Rl rk (rk c) (fun b => b = F.node ∨ (b = c ∧ par L3.mem c = none)) L L3 :=
      S.comp h.good.old f8 (Nat.le_refl _) (fun b hb => .inl (hb.imp id fun h => ⟨h, hpc3⟩)) fun _ b hb =>
        ⟨fun e => hb (.inr ⟨e, hpc3⟩), fun h => absurd (h.imp id fun h => ⟨h, hpc3⟩) hb⟩
    refine ⟨L3, (hre.trans r2).trans r3, .inl ⟨_, f1, h.take hrk hc f5 f6 S3 (T.trans S.toCore f9 (Nat.le_of_lt hcx)) (N.trans (f10 trivial) f9) (fun _ _ hk => absurd hpc3 hk.par) (by rw [f4, h.marks]) rfl rfl rfl (fun d hd => upd_ne _ _ hd) ?_ ?_ ?_ ?_, rfl, rfl⟩⟩
    · show (F.new.set c (.pkt q3)).kid = _
      rw [set_kid, h.kid]; funext d; by_cases hd : d = c
      · subst hd; rw [upd_same]; exact hkc.symm
      · rw [upd_ne _ _ hd]
    · intro e
      have g1 : L.mu = K := by omega
      have C := h.cl g1
      obtain ⟨qs, k1, _⟩ := h.cur
      obtain ⟨q', k2, _⟩ := S.subs _ _ k1 hcx
      have htx : Le.tg F.node := (S.mono.home _ (.own (par_own k1) C.tag)).tag (par_own k2)
      exact ((f8.same (by omega)).top F.node hne (par_own k2) htx hcx).trans (hxe C.sup)
    · exact fun e => by rw [hpc3] at e; cases e
    · exact fun e => .inl (hlate Le (by omega) e7 S)
  · have hless := h2.less
    exact disturbed_goal2 h hms (hre.trans r2) h2.pc (h2.marks.trans h.marks.symm) h2.ser
      ((S.toCore.raise (Nat.le_of_lt hcx)).trans h.good.old (h2.core.raise (Nat.le_of_lt hcx)) (Nat.le_refl _))
      (T.trans S.toCore h2.tk (Nat.le_of_lt hcx)) (N.trans (h2.tn trivial) h2.tk) (.inl (by omega)) IH

/-- Collected without a change of shared memory. -/
theorem take_same2 {Lb K pos mk ms tx outer} {L L1 : Live n α} {F : Frame n α} {c} (h : Md Z ord rk t w Lb K pos mk ms L F)
    (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hc : Frame.next ord F = some c) (hr : Reach ord L L1) (hsb : SameBut L L1) (hmk : L1.marks = L.marks)
    {F1 : Frame n α} (hpc : L1.pc = .collect tx outer F1) (hnode : F1.node = F.node) (hsup : F1.sup = F.sup)
    (horg : F1.org = upd F.org c (some (L.mem.link c))) (hdone : F1.done = upd F.done c true) (hsub : ∀ d, d ≠ c → F1.new.sub d = F.new.sub d)
    (hslot : F1.new.kid c = true) (hnul : Z → F1.new.sub c = .null → Kept L.mem c → L.tg c) (hfit : par L.mem c = some F.node → Full F1 c) :
    Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L := by
  have hg1 := h.good.reach hr
  obtain ⟨hkc, _, _⟩ := next_some hc
  have hmu : L1.mu = L.mu := by unfold Live.mu; rw [hsb.mem, hsb.tg]
  refine ⟨L1, hr, .inl ⟨F1, hpc, h.take hrk hc hg1 (hsb.serOK h.ser) hsb.rl hsb.tk hsb.tn (by rw [hsb.mem, hsb.tg]; exact hnul) hmk hnode (by rw [horg, hsb.mem]) hdone hsub ?_ ?_ ?_ ?_, hnode, hdone⟩⟩
  · rw [← h.kid]; funext d
    by_cases hd : d = c
    · subst hd; rw [hslot, hkc]
    · unfold Packet.kid; rw [hsub d hd]
  · intro e; rw [hsb.mem, hsup]; exact (h.cl (by omega)).sup
  · rw [hsb.mem]; exact hfit
  · exact fun _ => .inr fun _ _ => by rw [hsb.mem]

/-- Collects the child `c`. -/
theorem collect_one2 (hrk : ∀ a c, w.kid a c = true → rk c < rk a) {Lb K pos mk ms} {tx : Tx n α} {outer : Caller n α} {c : Fin n}
    (act : Acts ord rk t w c) (hms : ms.length = depth outer) :
    ∀ (N : Nat) {L : Live n α} {F : Frame n α}, L.mu ≤ N → Md Z ord rk t w Lb K pos mk ms L F → L.pc = .collect tx outer F →
      Frame.next ord F = some c → Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N IHN =>
  intro L F hN h hpc hc
  have IH : ∀ L2 F1, Md Z ord rk t w Lb K pos mk ms L2 F1 → L2.pc = .collect tx outer F1 → Frame.next ord F1 = Frame.next ord F → F1.node = F.node →
      F1.done = F.done → L2.mu < L.mu → Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L2 := fun L2 F1 g1 g2 g3 g4 g5 g6 => by
    have := IHN L2.mu (by omega) (Nat.le_refl _) g1 g2 (g3.trans hc)
    unfold Goal2 at this ⊢; rw [g4, g5] at this; exact this
  obtain ⟨hkc', hdc, _⟩ := next_some hc
  have hkc := hkc'; rw [h.kid] at hkc
  have hcx := hrk _ _ hkc
  have hne : F.node ≠ c := fun e => by rw [← e] at hcx; exact Nat.lt_irrefl _ hcx
  have hml : L.marks.length = depth outer + 1 := by rw [h.marks]; simp [hms]
  have hsubne : ∀ {s : Slot n α} {d}, d ≠ c → (F.take c (L.mem.link c) s).new.sub d = F.new.sub d := fun hd => upd_ne _ _ hd
  have hkidc : ∀ {s : Slot n α}, s ≠ .no → (F.take c (L.mem.link c) s).new.kid c = true := fun {s} hs => by
    show (F.new.set c _).kid c = true; rw [set_kid, upd_same]; cases s <;> first | rfl | exact absurd rfl hs
  by_cases ho : F.org c = some (L.mem.link c)
  · -- as it was when collected before
    have hs : step L.mem (.collect tx outer F) (.child c) = some (L.mem, .collect tx outer { F with done := upd F.done c true }, .silent) := by
      simp only [step]; rw [ite_eq_left ⟨hkc', hdc⟩, ite_eq_left ho]
    obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hs hml rfl
    exact take_same2 h hrk hc (.one h1) h3 h4 h2 rfl rfl (by
        funext d; by_cases hd : d = c
        · subst hd; rw [upd_same, ho]
        · rw [upd_ne _ _ hd]) rfl (fun _ _ => rfl) hkc' (fun z => ((h.tn z).1 c _ ho).2 rfl) (h.slot c _ ho)
  · have hstep := step_child (m := L.mem) (tx := tx) (outer := outer) hkc' hdc ho
    obtain ⟨qc, hqc⟩ := h.good.latest c
    obtain ⟨qs, hx1, hx2⟩ := h.cur
    have hxown : par L.mem F.node = none := par_own hx1
    have hxl : Latest L.mem F.node qs := .own hx1
    have hso : F.sup.id < L.mem.next := by obtain ⟨g, _, hF⟩ := h.good.collect hpc; exact hF.old
    have hle := h.le
    -- a child further on is not one collected again
    have early : (L.tg c → par L.mem c ≠ none → (par L.mem c = some F.node → Full F c) → False) → L.mu = K → idx ord F c < pos := fun hn e =>
      Nat.lt_of_not_le fun hp => by
        obtain ⟨⟨w', h1, h2⟩, h3⟩ := (h.cl e).vis c hkc (.inr hp)
        obtain ⟨h4, h5⟩ := h2.resolve_left fun e => ho (e ▸ h1)
        exact hn h4 h5 h3
    cases hcc : (L.mem.link c).content with
    | own q =>
      have hparc : par L.mem c = none := par_own hcc
      rw [hcc] at hstep
      cases hqm : q.missing with
      | false =>
        simp only [hqm, Bool.false_eq_true, ite_false] at hstep
        obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hstep hml rfl
        exact take_same2 h hrk hc (.one h1) h3 h4 h2 rfl rfl rfl rfl (fun _ hd => hsubne hd) (hkidc nofun) (fun _ e => by have e : upd F.new.sub c _ c = _ := e; rw [upd_same] at e; cases e)
          fun e => by rw [hparc] at e; cases e
      | true =>
        simp only [hqm, ite_true] at hstep
        obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hstep hml rfl
        refine enter_act2 (s := F.sup) h hrk act hms hc (.one h1) (by rw [h2, h3.mem]) (by rw [h3.mem]; exact hcc) hqm h4 (h3.serOK h.ser) ?_
          (fun Le e1 _ S => early (fun _ h _ => h hparc) (by have := S.toCore.mu; omega)) (fun e => by rw [h3.mem]; exact e) IH
        intro Le g1 g2 g3 g4 g5 g6 g7
        rw [h3.mem] at g3; rw [h3.ser, h3.me] at g4; rw [h3.me] at g6; rw [h3.moved] at g7
        have htc : Le.tg c := by unfold Live.tg; rw [g4, upd_same, g6]
        rcases g3 with g3 | ⟨g3, g3'⟩
        · have hcut : Cut L.mem Le.mem (fun b => b = c) := by rw [g3]; exact (Cut.refl.set (.own hcc) rfl).congr fun b => by simp
          have S := hcut.rl (rk := rk) (R := rk c) h.good rfl ⟨fun b hb _ => by rw [g4, upd_ne _ _ hb], fun b hb hb' => absurd hb hb', fun b hb hb' => absurd hb hb'⟩
            ⟨fun _ _ b hb hb' => absurd hb hb', fun _ b hb hb' => absurd hb hb'⟩ hxown g6 (.inl ⟨g7, htc, .inr hparc⟩)
          exact ⟨S, Tk.own S.mono (by rw [g3, set_same]) hcut.off (fun b e => by unfold Live.tg; rw [g4, upd_ne _ _ e, g6]) (Nat.le_of_lt hcx)⟩
        · rw [h3.tg] at g3'
          have htg : Le.tg = L.tg := by
            funext b; unfold Live.tg; rw [g4, g6]
            by_cases hb : b = c
            · subst hb; rw [upd_same]; exact propext ⟨fun _ => g3', fun _ => rfl⟩
            · rw [upd_ne _ _ hb]
          exact ⟨⟨⟨by rw [g3, htg]; exact .refl, g6, fun _ _ => by rw [htg], by omega, fun e => absurd g7 e,
            fun b q h1 _ => ⟨q, by rw [g3]; exact h1, rfl⟩⟩, fun _ => ⟨fun _ _ _ _ _ => by rw [g3], fun _ _ => .inl (by rw [g3])⟩⟩,
            .low (by rw [g3, htg]; exact .refl) (fun _ _ => ⟨by rw [g3], by rw [htg]; exact id⟩) (fun _ _ => by rw [g3]),
            fun _ _ => by rw [htg]; exact id⟩
    | ref p keep =>
      have hparc : par L.mem c = some p := par_ref hcc
      rw [hcc] at hstep
      -- where it is taken out
      have detach : step L.mem (.collect tx outer F) (.child c) = some (L.mem, .climb (.collect tx outer F c (L.mem.link c)) [(c, L.mem.link c)], .silent) →
          (p = F.node → qc.missing = true ∧ ∀ s, F.new.sub c = .pkt s → s.missing = true) → Goal2 Z ord rk t w Lb K pos mk ms tx outer F c L := by
        intro hstep hpx
        obtain ⟨L1, h1, h2, h3, h4⟩ := next_collect hpc hc hstep hml rfl
        have hg1 := h.good.next h1
        obtain ⟨L2, r1, r2, r3⟩ := climb_collect (L := L1) hg1 (h3.serOK h.ser) (by rw [h3.mem]; exact hso) (by rw [h2, h3.mem])
          (by rw [h3.mem, hparc]; nofun) (h4 ▸ hml) hne
        have hr2 : Reach ord L L2 := .head h1 r1
        rw [h3.mem] at r3
        rcases r3 with ⟨a1, _, a3, a4, a5⟩ | ⟨s, D, q, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14⟩ | ⟨a1, s, D, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11⟩
        · -- `COLLIDED`
          exact take_same2 h hrk hc hr2 (h3.trans a3) (r2.trans h4) a4 rfl rfl rfl rfl (fun _ hd => hsubne hd) (hkidc nofun) (fun _ _ => by rw [← h3.tg]; exact a5) fun e => absurd e a1
        · -- it has been taken out
          rw [h3.H] at a1; rw [h3.fresh] at a8 a9; rw [h3.me] at a10; rw [h3.moved] at a11
          have a4 := h3.cutSer a4; have a5 := h3.cutCalm a5; have a14 := h3.gap a14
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
            refine enter_act2 (s := s) h hrk act hms hc hr2 a13 a7 hqm (r2.trans h4) hs2 ?_ (fun Le e1 e2 S => ?_) a12.mp IH
            · intro Le g1 g2 g3 g4 g5 g6 g7
              have g3 := g3.resolve_right fun h => hnt h.2
              have htc : Le.tg c := by unfold Live.tg; rw [g4, upd_same, g6]
              have hcut : Cut L.mem Le.mem D := by
                rw [g3]; exact (a2.set a6 rfl).congr fun b => ⟨fun h => h.elim id fun e => e ▸ a3, .inl⟩
              have hser : ∀ b, b ≠ c → Le.ser b = L2.ser b := fun b hb => by rw [g4, upd_ne _ _ hb]
              refine ⟨hcut.rl h.good a3 ⟨fun b hb hb' => (hser b hb').trans (a4.off b hb hb'), fun b hb hb' => (hser b hb') ▸ a4.old b hb hb',
                fun b hb hb' hh => (hser b hb').trans (a4.home b hb hb' hh)⟩
                ⟨fun hk hh b hb hb' => (hser b hb') ▸ a5.calm hk hh b hb hb', a5.und⟩ hxown (g6.trans a10) ?_, hcut.tk h.good (fun b hb => ?_) hxown a14 (Nat.le_refl _)⟩
              rotate_left
              · have e : b ≠ c := fun e => hb (e ▸ a3)
                unfold Live.tg; rw [hser b e, a4.off b hb e, g6, a10]
              by_cases hpx' : par L.mem c = some F.node
              · rw [ite_eq_left hpx'] at a11; exact .inl ⟨g7.trans a11, htc, .inl hpx'⟩
              · rw [ite_eq_right hpx'] at a11; exact .inr ⟨g7.trans a11, a1.resolve_left hpx', by rw [hparc]; nofun⟩
            · have g1 := S.toCore.mu
              have g2 : L.mu = K := by omega
              have g3 := S.toCore.mv (by omega)
              have hpx' : par L.mem c = some F.node := Classical.byContradiction fun h' => by
                rw [ite_eq_right h'] at a11; omega
              refine early (fun _ _ h' => ?_) g2
              obtain ⟨s', g4, g5⟩ := h' hpx'
              rw [hparc] at hpx'; cases hpx'
              rw [(hpx rfl).2 s' g4] at g5; cases g5
          | false =>
            simp only [hqm, Bool.false_eq_true, ite_false] at a13
            have hpx' : par L.mem c ≠ some F.node := fun e => by
              rw [hparc] at e; cases e; rw [(hpx rfl).1] at hqm; cases hqm
            rw [ite_eq_right hpx'] at a11
            have hnH := a1.resolve_left hpx'
            have hpc2 : par L2.mem c = none := par_own a7
            have S := a2.rl (rk := rk) (R := rk c) h.good a3 a4 a5 hxown a10 (.inr ⟨a11, hnH, by rw [hparc]; nofun⟩)
            have hlt : L2.mu < L.mu := S.less (by omega)
            obtain ⟨T, N⟩ := a2.tk (rk := rk) h.good (fun b hb => by
              have e : b ≠ c := fun e => hb (e ▸ a3)
              unfold Live.tg; rw [a4.off b hb e, a10]) hxown a14 (Nat.le_refl _)
            refine ⟨L2, hr2, .inl ⟨_, a13, h.take hrk hc hg2 hs2 (S.toCore.rl (Nat.ne_of_lt hlt)) T N (fun _ _ hk => absurd hpc2 hk.par) (r2.trans h4) rfl rfl rfl (fun _ hd => upd_ne _ _ hd) ?_ ?_ ?_ ?_, rfl, rfl⟩⟩
            · show (F.new.set c (.pkt qc)).kid = _
              rw [set_kid, h.kid]; funext d; by_cases hd : d = c
              · subst hd; rw [upd_same]; exact hkc.symm
              · rw [upd_ne _ _ hd]
            · intro e; omega
            · exact fun e => by rw [hpc2] at e; cases e
            · intro e; omega
        · -- the node's own wrapper had been replaced
          rw [h3.ser] at a5; rw [h3.fresh] at a6; rw [h3.me] at a7; rw [h3.moved] at a8
          have a3 := h3.cutSer a3
          have hoff : ∀ b, ¬ D b → L2.ser b = L.ser b := fun b hb => by
            by_cases e : b = c
            · subst e; exact a5
            · exact a3.off b hb e
          have hDc : ∀ b, D b → b ≠ c := fun b hb e => a4 (e ▸ hb)
          obtain ⟨g1, _⟩ := a2.core (rk := rk) (R := rk F.node) h.good (fun b hb => by unfold Live.tg; rw [hoff b hb, a7])
            (fun b hb hh => (a3.home b hb (hDc b hb) hh).trans a7.symm) a7 a8
          obtain ⟨T, N⟩ := a2.tk (rk := rk) h.good (fun b hb => by unfold Live.tg; rw [hoff b hb, a7]) hxown (h3.gap a11) (Nat.le_refl _)
          refine disturbed_goal2 h hms hr2 a10 (r2.trans h4) ⟨fun b => ?_, by rw [a6, a7]; exact h.ser.2⟩ g1 T N
            (.inr ⟨Nat.lt_of_le_of_ne hle fun e => a1 (h.cl e).sup, a9⟩) IH
          rw [a6]; by_cases hb : D b
          · exact a3.old b hb (hDc b hb)
          · rw [hoff b hb]; exact h.ser.1 b
      by_cases hpx : p = F.node
      · subst hpx
        replace hstep := hstep.trans (ite_eq_left rfl)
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
            exact take_same2 h hrk hc (.one h1) h3 h4 h2 rfl rfl rfl rfl (fun _ hd => hsubne hd) (hkidc nofun) (fun _ e => by have e : upd F.new.sub c _ c = _ := e; rw [upd_same] at e; cases e) fun _ => ⟨qc, upd_same _ _ _, hqm⟩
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
            exact take_same2 h hrk hc (.one h3) h5 h6 h4 rfl rfl rfl rfl (fun _ hd => hsubne hd) (hkidc nofun) (fun _ e => by have e : upd F.new.sub c _ c = _ := e; rw [upd_same] at e; cases e) fun _ => ⟨qc, upd_same _ _ _, hqm⟩
      · exact detach (by rw [hstep]; exact ite_eq_right hpx) fun e => absurd e hpx
end KameLive
