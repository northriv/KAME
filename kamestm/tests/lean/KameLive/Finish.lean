import KameLive.Frame
/-!
Proof (8): Phase 4, and how `bundle()` ends.  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-- `bundle(x)` with Phase 3 done.  `L0` is just after the entry. -/
structure Rdy (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (tx : Tx n α) (outer : Caller n α) (x : Fin n) (ms : List Nat)
    (S0 : Fin n → Prop) (L0 L : Live n α) (F : Frame n α) : Prop where
  good : Good t w L
  ser : SerOK L
  t2 : T2 L
  pc : L.pc = .phase3 tx outer F
  node : F.node = x
  nxt : Frame.next ord F = none
  all : F.allDone
  marks : L.marks = L.moved :: ms
  sup : L.mem.link x = F.sup
  cont : (L.mem.link x).content = .own F.new
  tag : L.tg x
  rel : Rel rk (rk x) (fun b => b = x) L0 L
  kids : ∀ c, w.kid x c = true → par L.mem c ≠ none ∧ L.H c
  kk : kap L.mem = kap L0.mem → ∀ b, L.H b → S0 b ∨ Closed w L.mem L.tg b

/-- Gave up and returned to the outer one.  κ has decreased. -/
structure Fail (rk : Fin n → Nat) (t : Fin k) (w : World n α) (tx : Tx n α) (outer : Caller n α) (x : Fin n) (ms : List Nat) (L0 L : Live n α) : Prop where
  good : Good t w L
  ser : SerOK L
  t2 : T2 L
  pc : L.pc = giveUp tx outer
  marks : L.marks = ms
  less : kap L.mem < kap L0.mem
  core : Core rk (rk x) L0 L

/-- If `bundle(x)` moves on from just after the entry, it always gets to just before Phase 4, or κ decreases and it
gives up. -/
def ActAt (ord : Fin n → List (Fin n)) (rk : Fin n → Nat) (t : Fin k) (w : World n α) (x : Fin n) : Prop :=
  ∀ {tx : Tx n α} {outer : Caller n α} {ms : List Nat} {S0 : Fin n → Prop} {L : Live n α} {q : Packet n α},
    L.pc = .collect tx outer (.begin x (L.mem.link x) q) → (L.mem.link x).content = .own q → L.tg x → L.marks = L.moved :: ms →
    ms.length = depth outer → Good t w L → SerOK L → T2 L → (∀ b, L.H b → S0 b ∨ Und L.mem b x) →
    ∃ L1, Reach ord L L1 ∧ ((∃ F, Rdy ord rk t w tx outer x ms S0 L L1 F) ∨ Fail rk t w tx outer x ms L L1)

/-! ## Writing again with the same slots -/

theorem own_rel {L L1 : Live n α} (hg : Good t w L) {x : Fin n} {q q' : Packet n α} (hx : (L.mem.link x).content = .own q)
    (hm : L1.mem = L.mem.set x (.own q')) (hq : q'.sub = q.sub) (htx : L.tg x) (hts : ∀ b, L1.tg b ↔ L.tg b) (hme : L1.me = L.me)
    (hmv : L1.moved = L.moved) : Rel rk (rk x) (fun b => b = x) L L1 ∧ (∀ b, L1.H b → L.H b) ∧ (T2 L → T2 L1) ∧
      kap L1.mem = kap L.mem := by
  have hl := hg.latest
  have hcut : Cut L.mem L1.mem (fun b => b = x) := by rw [hm]; exact (Cut.refl.set (.own hx) hq).congr fun b => by simp
  have hmono : Mono L.mem L.tg L1.mem L1.tg := hcut.mono hl (fun b e _ => (hts b).mpr (e ▸ htx)) fun b _ => (hts b).mpr
  have hkept : ∀ b, Kept L1.mem b ↔ Kept L.mem b := fun b => (hcut.kept hl).trans
    ⟨fun h => h.1, fun h => ⟨h, fun e => h.par (e ▸ par_own hx)⟩⟩
  have hk : kap L1.mem = kap L.mem := by
    unfold KameLive.kap; congr 1; exact List.map_congr_left fun b _ => by rw [show Kept L1.mem b = Kept L.mem b from propext (hkept b)]
  have hpar : ∀ b, par L1.mem b = par L.mem b := fun b => by
    by_cases e : b = x
    · subst e; rw [hcut.par_on rfl, par_own hx]
    · exact hcut.par_off e
  have hne : ∀ b, b ≠ x → L1.mem.link b = L.mem.link b := fun b hb => hcut.off b hb
  refine ⟨⟨⟨hmono, hme, fun b _ => hts b, by omega, fun e => absurd hmv e, fun b q h1 h2 => ⟨q, ?_, rfl⟩⟩, fun _ =>
    ⟨fun r _ _ h3 => hne r ?_, fun b _ _ _ _ _ => hpar b, fun b hb _ _ => hne b hb, fun _ b hb => .inl (hne b hb)⟩⟩,
    fun b hb => hmono.home_back hk hpar (fun b _ => (hts b).mp) hb,
    fun ht => ht.of hmono.home fun a => ?_, hk⟩
  · rw [hne b fun e => by subst e; omega]; exact h1
  · exact fun e => by subst e; omega
  · by_cases e : a = x
    · subst e; exact .inr (.inl (hcut.par_on rfl))
    · exact .inl ⟨hne a e, (hts a).mp⟩

/-! ## Phase 4 -/

theorem nulls_of {ok : Fin n → Bool} : ∀ q : Packet n α, (∀ l r c, q.get l = some r → r.sub c = .null → ok c = true) → q.nulls ok = true := by
  refine Packet.ind fun q ih h => ?_
  cases q with | mk v m s f =>
  simp only [Packet.nulls, List.all_eq_true]
  intro c _
  rcases slot_cases (f c) with e | e | ⟨q, e⟩
  · rw [e]; rfl
  · rw [e]; exact h [] (.mk v m s f) c (by simp) e
  · rw [e]; exact ih c q e fun l r d h1 h2 => h (c :: l) r d (by rw [get_cons_pkt (show (Packet.mk v m s f).sub c = .pkt q from e)]; exact h1) h2
theorem gate_of {q : Packet n α} {x : Fin n} (h : Gate x q) : q.gate x = true := nulls_of q fun l r c h1 h2 => by
  obtain ⟨l', r', h3, h4⟩ := h l r c h1 h2
  show (q.find c x).isSome = true
  rw [← h4]; exact find_isSome h3

theorem partial_false {q : Packet n α} (h : q.partial = false) (c) : q.sub c = .no ∨ ∃ s, q.sub c = .pkt s ∧ s.missing = false := by
  unfold Packet.partial at h
  have := List.any_eq_false.mp h c (List.mem_finRange c)
  rcases slot_cases (q.sub c) with e | e | ⟨s, e⟩
  · exact .inl e
  · rw [e] at this; simp at this
  · rw [e] at this; exact .inr ⟨s, e, by simpa using this⟩

/-- If every slot is complete, it passes Phase 4. -/
theorem gate_full {q : Packet n α} {x : Fin n} (h : q.partial = false) (hw : ∀ c s, q.sub c = .pkt s → WF c s) : Gate x q := by
  intro l r c h1 h2
  cases l with
  | nil =>
    simp at h1; subst h1
    rcases partial_false h c with e | ⟨s, e, _⟩ <;> rw [h2] at e <;> cases e
  | cons d l =>
    obtain ⟨s, h3, h4⟩ := get_cons_some h1
    rcases partial_false h d with e | ⟨s', e, hf⟩
    · rw [h3] at e; cases e
    · rw [h3] at e; cases e
      obtain ⟨l', r', h5, h6⟩ := (hw d s h3).gate hf l r c h4 h2
      exact ⟨d :: l', r', by rw [get_cons_pkt h3]; exact h5, h6⟩

/-- The step of Phase 4.  The outermost `bundle()` takes another serial. -/
theorem next_phase4 {L : Live n α} {tx : Tx n α} {outer : Caller n α} {F : Frame n α} {ms : List Nat} (hpc : L.pc = .phase3 tx outer F)
    (hn : Frame.next ord F = none) (hall : F.allDone) (hmk : L.marks = L.moved :: ms) (hsup : L.mem.link F.node = F.sup)
    (hg : (outer.inner && F.new.partial) = false → (F.new.mark false).gate F.node = true) : ∃ L1 q e, next ord L = some (L1, e) ∧
      q.sub = F.new.sub ∧ q = (if (outer.inner && F.new.partial) = true then F.new else F.new.mark false) ∧ L1.mem = L.mem.set F.node (.own q) ∧ L1.pc = (bundled tx outer F.node (L1.mem.link F.node) q).1 ∧
      e = (bundled tx outer F.node (L1.mem.link F.node) q).2 ∧ L1.ser = L.ser ∧ (outer ≠ .snapshot → L1.fresh = L.fresh ∧ L1.me = L.me) ∧
      (outer = .snapshot → L1.fresh = L.fresh + 1 ∧ L1.me = L.fresh) ∧ L1.moved = L.moved ∧
      L1.marks = L.marks.drop (L.marks.length - Pc.depth L1.pc) := by
  have hc : choose ord L = if (outer.inner && F.new.partial) = true then .leave else .ok := by
    unfold choose; rw [hpc]; dsimp only
    rw [ite_eq_right (by rw [hmk]; simp)]
    simp only [hn]
    by_cases h : (outer.inner && F.new.partial) = true
    · rw [ite_eq_left h, ite_eq_left h]
    · rw [ite_eq_right h, ite_eq_right h]; exact ite_eq_left (hg (by simpa using h))
  by_cases h : (outer.inner && F.new.partial) = true
  · rw [ite_eq_left h] at hc
    simp only [Bool.and_eq_true] at h
    have hs : step L.mem L.pc (choose ord L) = some (L.mem.set F.node (.own F.new),
        (bundled tx outer F.node ((L.mem.set F.node (.own F.new)).link F.node) F.new).1,
        (bundled tx outer F.node ((L.mem.set F.node (.own F.new)).link F.node) F.new).2) := by
      rw [hc, hpc]; simp only [step]; exact ite_eq_left ⟨hall, hsup, h.1, h.2⟩
    refine ⟨_, F.new, _, next_eq (by rw [hpc]; nofun) hs, rfl, by rw [ite_eq_left (by simp [h.1, h.2])], ?_⟩
    rw [hc]; unfold tick; rw [hpc]
    exact ⟨rfl, rfl, rfl, rfl, fun _ => ⟨rfl, rfl⟩, fun h' => (by subst h'; simp [Caller.inner] at h), rfl, rfl⟩
  · rw [ite_eq_right h] at hc
    have hgt := hg (by simpa using h)
    have hs : step L.mem L.pc (choose ord L) = some (L.mem.set F.node (.own (F.new.mark false)),
        (bundled tx outer F.node ((L.mem.set F.node (.own (F.new.mark false))).link F.node) (F.new.mark false)).1,
        (bundled tx outer F.node ((L.mem.set F.node (.own (F.new.mark false))).link F.node) (F.new.mark false)).2) := by
      rw [hc, hpc]; simp only [step]; exact ite_eq_left ⟨hall, hsup, hgt⟩
    refine ⟨_, F.new.mark false, _, next_eq (by rw [hpc]; nofun) hs, rfl, by rw [ite_eq_right h], ?_⟩
    rw [hc]; unfold tick; rw [hpc]
    cases outer with
    | snapshot => exact ⟨rfl, rfl, rfl, rfl, fun h' => absurd rfl h', fun _ => ⟨rfl, rfl⟩, rfl, rfl⟩
    | _ => exact ⟨rfl, rfl, rfl, rfl, fun _ => ⟨rfl, rfl⟩, nofun, rfl, rfl⟩

theorem Good.phase3 {L : Live n α} (h : Good t w L) {tx outer F} (hpc : L.pc = .phase3 tx outer F) :
    ∃ g, MemInv L.mem g w ∧ FrameP t L.mem g F := by
  obtain ⟨g, h1, h2⟩ := h; rw [hpc] at h2; exact ⟨g, h1, h2.1⟩
theorem Good.collect {L : Live n α} (h : Good t w L) {tx outer F} (hpc : L.pc = .collect tx outer F) :
    ∃ g, MemInv L.mem g w ∧ FrameC t L.mem g F := by
  obtain ⟨g, h1, h2⟩ := h; rw [hpc] at h2; exact ⟨g, h1, h2.1⟩

/-- Phase 4 of the inner `bundle(x)`. -/
theorem Rdy.finish {tx : Tx n α} {G : Frame n α} {outer : Caller n α} {x : Fin n} {ms S0} {L0 L : Live n α} {F : Frame n α}
    (h : Rdy ord rk t w tx (.bundle G outer) x ms S0 L0 L F) (hms : ms.length = depth outer + 1) (ho : ∀ a, (L0.mem.link a).id < L0.mem.next) :
    ∃ L1 q, Reach ord L L1 ∧ L1.pc = .collect tx outer (G.take x (L1.mem.link x) (.pkt q)) ∧ (L1.mem.link x).content = .own q ∧
      L1.tg x ∧ L1.marks = ms ∧ Good t w L1 ∧ SerOK L1 ∧ T2 L1 ∧ Rel rk (rk x) (fun b => b = x) L0 L1 ∧
      (kap L1.mem = kap L0.mem → ∀ b, L1.H b → S0 b ∨ Closed w L1.mem L1.tg b) := by
  obtain ⟨g, hm, hF⟩ := h.good.phase3 h.pc
  have hwf : ∀ c s, F.new.sub c = .pkt s → WF c s := fun c s e => by
    obtain ⟨w', _, h2, _⟩ := hF.kids c (kid_pkt e)
    rcases h2 with ⟨h2, _⟩ | ⟨s', h2, h3, _⟩
    · rw [e] at h2; cases h2
    · rw [e] at h2; cases h2; exact h3
  have hnode := h.node; subst hnode
  obtain ⟨L1, q, e, h1, h2, _, h3, h4, h5, h6, h7, _, h9, h10⟩ := next_phase4 h.pc h.nxt h.all h.marks h.sup fun hp =>
    gate_of (gate_full (q := F.new.mark false) (show F.new.partial = false by simpa [Caller.inner] using hp) hwf)
  obtain ⟨h7, h8⟩ := h7 nofun
  have h1 : KameLive.next ord L = some (L1, Event.silent) := by rw [h1, h5]; rfl
  have hts : ∀ b, L1.tg b ↔ L.tg b := fun b => by unfold Live.tg; rw [h6, h8]
  obtain ⟨r1, r2, r3, r4⟩ := own_rel (rk := rk) h.good h.cont h3 h2 h.tag hts h8 h9
  have hc1 : (L1.mem.link F.node).content = .own q := by rw [h3, set_same]
  refine ⟨L1, q, .one h1, h4, hc1, (hts _).mpr h.tag, ?_, h.good.next h1, ?_, r3 h.t2, ?_, fun e' b hb => ?_⟩
  · rw [h10, h4, h.marks]; exact drop_tail hms
  · unfold SerOK; rw [h6, h7, h8]; exact h.ser
  · refine h.rel.comp ho r1 (Nat.le_refl _) fun _ b hb => ⟨hb, fun h => absurd h hb⟩
  · exact (h.kk (r4.symm.trans e') b (r2 b hb)).imp id fun h => h.mono r1.mono.home
end KameLive
