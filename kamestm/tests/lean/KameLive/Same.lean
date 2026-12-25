import KameLive.Act
/-!
Proof (14): from the middle.  What may happen while μ does not change.  No need to read this; Lean checks it.

After other threads have written, what is tagged need not be `Home` (`T2` cannot be used).  But here only the end of
one attempt has to be shown, so it is enough to see that μ decreases, and κ does not matter.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-- The μ of the attempt. -/
noncomputable abbrev Live.mu (L : Live n α) : Nat := KameLive.mu L.mem L.tg

/-- What may change while μ does not.  `R` is a bound for the rank of the node to attach to, and `E` are the nodes
that are exceptions. -/
structure Same (rk : Fin n → Nat) (R : Nat) (E : Fin n → Prop) (L L' : Live n α) : Prop where
  /-- The nodes in progress of a rank above `R` do not change. -/
  top : ∀ r, ¬ E r → par L.mem r = none → L.tg r → R < rk r → L'.mem.link r = L.mem.link r
  /-- The nodes that changed are in a parent, and tagged. -/
  put : ∀ b, ¬ E b → L'.mem.link b = L.mem.link b ∨
    (L'.tg b ∧ ∃ p, par L'.mem b = some p ∧ (rk p ≤ R ∨ par L.mem b = some p))

structure Rl (rk : Fin n → Nat) (R : Nat) (E : Fin n → Prop) (L L' : Live n α) : Prop extends Core rk R L L' where
  same : L'.mu = L.mu → Same rk R E L L'

theorem Core.mu {R} {L L' : Live n α} (h : Core rk R L L') : L'.mu ≤ L.mu := h.mono.mu
theorem Core.mv {R} {L L' : Live n α} (h : Core rk R L L') (e : L'.mu = L.mu) : L'.moved = L.moved :=
  Classical.byContradiction fun h' => absurd e (Nat.ne_of_lt (h.less h'))

theorem Rl.refl {R E} {L : Live n α} : Rl rk R E L L :=
  ⟨Rel.refl (E := fun _ => False).toCore, fun _ => ⟨fun _ _ _ _ _ => rfl, fun _ _ => .inl rfl⟩⟩

/-- If μ decreases, nothing has to be said. -/
theorem Core.rl {R E} {L L' : Live n α} (h : Core rk R L L') (hk : L'.mu ≠ L.mu) : Rl rk R E L L' :=
  { h with same := fun e => absurd e hk }

theorem SameBut.rl {R E} {L L' : Live n α} (h : SameBut L L') : Rl rk R E L L' :=
  ⟨(h.rel (E := fun _ => False)).toCore, fun _ => ⟨fun _ _ _ _ _ => by rw [h.mem], fun _ _ => .inl (by rw [h.mem])⟩⟩

theorem Core.raise {R R'} {L L' : Live n α} (h : Core rk R L L') (hR : R ≤ R') : Core rk R' L L' :=
  { h with subs := fun b q h1 h2 => h.subs b q h1 (by omega) }

theorem Rl.comp {R R' E0 E' E} {L L1 L2 : Live n α} (ho : ∀ a, (L.mem.link a).id < L.mem.next)
    (h : Rl rk R E0 L L1) (h' : Rl rk R' E' L1 L2) (hR : R' ≤ R) (hl : ∀ b, E0 b → E b ∨ rk b ≤ R)
    (hE : L2.mu = L.mu → ∀ b, ¬ E b → ¬ E' b ∧ (E0 b → par L1.mem b = none ∧ L2.mem.link b ≠ L1.mem.link b)) : Rl rk R E L L2 where
  toCore := h.toCore.trans ho h'.toCore hR
  same e := by
    have g1 := h.toCore.mu; have g2 := h'.toCore.mu
    have e1 : L1.mu = L.mu := by omega
    have e2 : L2.mu = L1.mu := by omega
    have hc := h.same e1; have hc' := h'.same e2
    refine ⟨fun r h0 h1 h2 h3 => ?_, fun b hb => ?_⟩
    · have h4 := hc.top r (fun h => (hl r h).elim h0 (by omega)) h1 h2 h3
      exact (hc'.top r (hE e r h0).1 (by unfold par; rw [h4]; exact h1) ((h.tags r h4).mpr h2) (by omega)).trans h4
    · obtain ⟨h3, h4⟩ := hE e b hb
      rcases hc'.put b h3 with h7 | ⟨h7, p, h8, h9⟩
      · have h10 : ¬ E0 b := fun h => (h4 h).2 h7
        rcases hc.put b h10 with h11 | ⟨h11, p, h12, h13⟩
        · exact .inl (h7.trans h11)
        · exact .inr ⟨(h'.tags b h7).mpr h11, p, by unfold par at h12 ⊢; rw [h7]; exact h12, h13⟩
      · refine .inr ⟨h7, p, h8, ?_⟩
        rcases h9 with h9 | h9
        · exact .inl (by omega)
        · by_cases h10 : E0 b
          · rw [(h4 h10).1] at h9; cases h9
          · rcases hc.put b h10 with h11 | ⟨_, p', h12, h13⟩
            · right; unfold par at h9 ⊢; rw [← h11]; exact h9
            · rw [h12] at h9; cases h9; exact h13

/-! ## When something was taken out -/

/-- Nodes were taken out, and tagged at the entry just after that.  Or one was taken out of another parent (then μ
decreases). -/
theorem Cut.rl {L L1 : Live n α} {D : Fin n → Prop} {x c : Fin n} (hg : Good t w L)
    (h : Cut L.mem L1.mem D) (hD : D c) (hS : CutSer L L1 D c) (hC : CutCalm L L1 D c)
    (hx : par L.mem x = none) (hme : L1.me = L.me) {R : Nat}
    (hcase : (L1.moved = L.moved ∧ L1.tg c ∧ (par L.mem c = some x ∨ par L.mem c = none)) ∨
      (L1.moved = L.moved + 1 ∧ ¬ L.H c ∧ par L.mem c ≠ none)) :
    Rl rk R (fun b => b = x ∨ b = c) L L1 := by
  have hl := hg.latest
  have old := hg.old
  have changed : ∀ b, D b → L1.mem.link b ≠ L.mem.link b := fun b hb e => by have := h.new b hb; rw [e] at this; have := old b; omega
  have tgoff : ∀ b, ¬ D b → (L1.tg b ↔ L.tg b) := fun b hb => by
    unfold Live.tg; rw [hS.off b hb fun e => hb (e ▸ hD), hme]
  have hmono : Mono L.mem L.tg L1.mem L1.tg := h.mono hl (fun b hb hh => by
    by_cases e : b = c
    · subst e; rcases hcase with h1 | h1
      · exact h1.2.1
      · exact absurd hh h1.2.1
    · exact (hS.home b hb e hh).trans hme.symm) fun b hb => (tgoff b hb).mpr
  have hcore : Core rk R L L1 := by
    refine ⟨hmono, hme, fun b e => tgoff b fun hb => changed b hb e, ?_, fun e => ?_, fun b q h1 _ => ?_⟩
    · rcases hcase with h1 | h1 <;> omega
    · obtain ⟨_, h1, h2⟩ := hcase.resolve_left fun h => e h.1
      exact hmono.mu_lt h2 h1 (.inl (h.par_on hD))
    · by_cases hb : D b
      · obtain ⟨q0, q', h2, h3, h4⟩ := h.on b hb
        cases h2.det (.own h1); exact ⟨q', h3, h4⟩
      · exact ⟨q, by rw [h.off b hb]; exact h1, rfl⟩
  rcases hcase with ⟨h1, h2, h3⟩ | ⟨h1, h2, h3⟩
  · refine { hcore with same := fun e => ?_ }
    have nokept : ∀ b, D b → ¬ Kept L.mem b := fun b hb hk =>
      absurd e (Nat.ne_of_lt (hmono.mu_of_drop hk fun h' => ((h.kept hl).mp h').2 hb))
    have hoff : ∀ b, ¬ (b = x ∨ b = c) → L1.mem.link b = L.mem.link b := fun b hb => h.off b fun hd => by
      have hu := hC.und nokept b hd fun e => hb (.inr e)
      rcases h3 with h3 | h3
      · cases hu with
        | refl => exact hb (.inr rfl)
        | up h5 _ h6 => rw [h3] at h5; cases h5; exact hb (.inl (h6.own_eq hx).symm)
      · exact hb (.inr (hu.own_eq h3).symm)
    exact ⟨fun r hr _ _ _ => hoff r hr, fun b hb => .inl (hoff b hb)⟩
  · exact hcore.rl (Nat.ne_of_lt (hmono.mu_lt h3 h2 (.inl (h.par_on hD))))

/-- One node `x` was written again with the same slots (`own_rel`). -/
theorem own_rl {L L1 : Live n α} (hg : Good t w L) {x : Fin n} {q q' : Packet n α} (hx : (L.mem.link x).content = .own q)
    (hm : L1.mem = L.mem.set x (.own q')) (hq : q'.sub = q.sub) (htx : L.tg x) (hts : ∀ b, L1.tg b ↔ L.tg b) (hme : L1.me = L.me)
    (hmv : L1.moved = L.moved) : Rl rk (rk x) (fun b => b = x) L L1 := by
  obtain ⟨h1, _, _, _⟩ := own_rel (rk := rk) hg hx hm hq htx hts hme hmv
  exact { h1.toCore with same := fun _ => ⟨fun r hr _ _ _ => by rw [hm, set_ne hr], fun b hb => .inl (by rw [hm, set_ne hb])⟩ }

/-! ## When the root is replaced -/

/-- If a tagged node with its own packet, above the `bundle()`s in progress (of a rank above `R`), is replaced, there
is one gap without a tag less.  The tag of a gap does not go as long as it is a gap. -/
structure Tk (rk : Fin n → Nat) (R : Nat) (L L' : Live n α) : Prop where
  kept : ∀ b, Kept L'.mem b → Kept L.mem b ∧ par L'.mem b = par L.mem b
  tagk : ∀ b, L.tg b → Kept L'.mem b → L'.tg b
  topk : ∀ r, par L.mem r = none → L.tg r → R < rk r → L'.mem.link r = L.mem.link r ∨ ∃ d, Kept L.mem d ∧ ¬ L.tg d ∧ ¬ Kept L'.mem d
/-- No gap is newly tagged. -/
def Tn (L L' : Live n α) : Prop := ∀ b, Kept L'.mem b → L'.tg b → L.tg b

theorem SameBut.tk {R} {L L' : Live n α} (h : SameBut L L') : Tk rk R L L' :=
  ⟨fun b hb => by rw [h.mem] at hb ⊢; exact ⟨hb, rfl⟩, fun b hb _ => by rw [h.tg]; exact hb, fun r _ _ _ => .inl (by rw [h.mem])⟩
theorem SameBut.tn {L L' : Live n α} (h : SameBut L L') : Tn L L' := fun b _ hb => by rw [h.tg] at hb; exact hb
theorem Tk.refl {R} {L : Live n α} : Tk rk R L L := SameBut.refl.tk
theorem Tn.refl {L : Live n α} : Tn L L := SameBut.refl.tn
theorem Tk.raise {R R'} {L L' : Live n α} (h : Tk rk R L L') (hR : R ≤ R') : Tk rk R' L L' :=
  { h with topk := fun r h1 h2 h3 => h.topk r h1 h2 (by omega) }
theorem Tk.trans {R0 R R'} {L L1 L2 : Live n α} (hc : Core rk R0 L L1) (h : Tk rk R L L1) (h' : Tk rk R' L1 L2) (hR : R' ≤ R) : Tk rk R L L2 where
  kept b hb := by
    obtain ⟨h1, h2⟩ := h'.kept b hb; obtain ⟨h3, h4⟩ := h.kept b h1
    exact ⟨h3, h2.trans h4⟩
  tagk b hb hk := h'.tagk b (h.tagk b hb (h'.kept b hk).1) hk
  topk r h1 h2 h3 := by
    rcases h.topk r h1 h2 h3 with h4 | ⟨d, h4, h5, h6⟩
    · rcases h'.topk r (by unfold par; rw [h4]; exact h1) ((hc.tags r h4).mpr h2) (by omega) with h5 | ⟨d, h5, h6, h7⟩
      · exact .inl (h5.trans h4)
      · exact .inr ⟨d, (h.kept d h5).1, fun h8 => h6 (h.tagk d h8 h5), h7⟩
    · exact .inr ⟨d, h4, h5, fun h7 => h6 (h'.kept d h7).1⟩
theorem Tn.trans {R} {L L1 L2 : Live n α} (h : Tn L L1) (h' : Tn L1 L2) (hk : Tk rk R L1 L2) : Tn L L2 :=
  fun b hb ht => h b (hk.kept b hb).1 (h' b hb ht)

/-- Only nodes up to the rank `R` were written to, and gaps only with the same contents and the same tag. -/
theorem Tk.low {R} {L L' : Live n α} (hm : Mono L.mem L.tg L'.mem L'.tg)
    (h : ∀ b, Kept L'.mem b → par L'.mem b = par L.mem b ∧ (L.tg b → L'.tg b))
    (hl : ∀ r, R < rk r → L'.mem.link r = L.mem.link r) : Tk rk R L L' :=
  ⟨fun b hb => ⟨hm.kept b hb, (h b hb).1⟩, fun b hb hk => (h b hk).2 hb, fun r _ _ h => .inl (hl r h)⟩
/-- Only one node `x` was given its own packet. -/
theorem Tk.own {R} {L L' : Live n α} {x : Fin n} {q} (hm : Mono L.mem L.tg L'.mem L'.tg) (hx : (L'.mem.link x).content = .own q)
    (hl : ∀ b, b ≠ x → L'.mem.link b = L.mem.link b) (ht : ∀ b, b ≠ x → (L'.tg b ↔ L.tg b)) (hR : rk x ≤ R) : Tk rk R L L' ∧ Tn L L' := by
  have hne : ∀ b, Kept L'.mem b → b ≠ x := fun b hb e => by subst e; exact hb.par (par_own hx)
  refine ⟨.low hm (fun b hb => ⟨by unfold KameLive.par; rw [hl b (hne b hb)], (ht b (hne b hb)).mpr⟩) fun r hr => hl r fun e => by subst e; omega,
    fun b hb => (ht b (hne b hb)).mp⟩

theorem SameBut.gap {L L' : Live n α} (h : SameBut L L') {x} {D : Fin n → Prop} (hG : Gap L' x D) : Gap L x D := by
  unfold Gap at hG ⊢; rw [h.mem, h.tg] at hG; exact hG
/-- Something was taken out. -/
theorem Cut.tk {L L1 : Live n α} {D : Fin n → Prop} {x : Fin n} {R : Nat} (hg : Good t w L) (h : Cut L.mem L1.mem D)
    (hoff : ∀ b, ¬ D b → (L1.tg b ↔ L.tg b)) (hx : par L.mem x = none) (hG : Gap L x D) (hR : rk x ≤ R) : Tk rk R L L1 ∧ Tn L L1 := by
  have hk : ∀ b, Kept L1.mem b → Kept L.mem b ∧ ¬ D b := fun b => (h.kept hg.latest).mp
  refine ⟨⟨fun b hb => ⟨(hk b hb).1, h.par_off (hk b hb).2⟩, fun b hb hb' => (hoff b (hk b hb').2).mpr hb, fun r h1 h2 h3 => ?_⟩,
    fun b hb => (hoff b (hk b hb).2).mp⟩
  by_cases hd : D r
  · rcases hG hx r hd h1 h2 with e | ⟨d, h4, h5, h6⟩
    · subst e; omega
    · exact .inr ⟨d, h5, h6, fun h7 => (hk d h7).2 h4⟩
  · exact .inl (h.off r hd)

/-- If a child remembered with a null slot is still a gap, it is tagged. -/
def Nul (L : Live n α) (F : Frame n α) : Prop := ∀ c w', F.org c = some w' →
  w'.id < L.mem.next ∧ (L.mem.link c = w' → F.new.sub c = .null → Kept L.mem c → L.tg c)
theorem Nul.step {R R'} {L L1 : Live n α} {F : Frame n α} (h : Nul L F) (hc : Core rk R L L1) (hk : Tk rk R' L L1) : Nul L1 F := by
  intro c w' ho
  obtain ⟨h1, h2⟩ := h c w' ho
  refine ⟨Nat.lt_of_lt_of_le h1 hc.mono.next, fun e hn hb => ?_⟩
  rcases hc.mono.ids c with e' | e'
  · exact hk.tagk c (h2 (e'.symm.trans e) hn (hk.kept c hb).1) hb
  · rw [e] at e'; omega
end KameLive
