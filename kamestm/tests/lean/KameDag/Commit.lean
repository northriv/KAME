import KameDag.Bundle
/-!
Proof (7): each step of the commit and of `release()`.  No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

theorem KidsOf.renew {x : Fin n} {old : Packet n α} {K i l} (h : KidsOf x (old.renew i l) K) : KidsOf x old K :=
  fun l' r h' => by
    obtain ⟨r', h1⟩ := renew_get' (k := i) (l := l) h'
    obtain ⟨r0, h2, h3⟩ := renew_get h1
    rw [h'] at h2; cases h2
    rw [← h l' r' h1]
    rcases h3 with rfl | ⟨_, _, _, rfl⟩
    · rfl
    · exact renew_kid.symm

theorem SnapOK.renew {x : Fin n} {old : Packet n α} {i l} (h : SnapOK x old) : SnapOK x (old.renew i l) :=
  ⟨renew_missing.trans h.1, h.2.1.renew l, fun l1 l2 r1 r2 h1 h2 hd => by
    obtain ⟨_, h3, _⟩ := renew_get h1
    obtain ⟨_, h4, _⟩ := renew_get h2
    exact h.2.2 _ _ _ _ h3 h4 hd⟩

section
variable {m m' : Mem n α} {g g' : Ghost n k} {w : World n α} {t τ : Fin k}

/-- The released children have their packets left with them (at the moment of the commit). -/
theorem GoneAll.now (hm : MemInv m g w) {x} {old : Packet n α} {R} (h : GoneAll m g x old R) (hq : Latest m x old)
    (hf : old.missing = false) {p c s} (hs : (p, c, s) ∈ R) : ∃ l r s0, dest x l = p ∧ old.get l = some r ∧ Latest m p r ∧
      r.sub c = .pkt s0 ∧ r.stamp ≠ 0 ∧ r.stamp < m.next ∧
      (m.link c).content = .ref p (some s) ∧ g.opn p < (m.link c).id ∧ g.pend c = false := by
  obtain ⟨l, r, rfl, h2, h3, ⟨s0, h5⟩, h6⟩ := h p c s hs
  have h7 := hm.get_latest hq hf _ _ h2
  exact ⟨l, r, s0, rfl, h2, h7, h5, h3.1, h3.2.1, h6 h7⟩

theorem commit_ok [DecidableEq α] (hm : MemInv m g w) {x f total} {old next : Packet n α} {goal}
    (hc : CommitInv m g (.tree x f total) old next goal) (hq : Latest m x old) (hdet : Det m g x) :
    Fine t m g w (some (committed m (.tree x f total) x next goal)) := by
  obtain ⟨hs, hc⟩ := hc
  have hf := hs.1
  have hK : KidsOf x old w.kid := fun l r h => hm.kid (hm.get_latest hq hf l r h)
  cases goal with
  | done =>
    obtain ⟨R, hsh, hgo⟩ := hc
    intro _ _ _ e; cases e
    obtain ⟨h1, h2⟩ := commit_write hm t (z := none) hq hf (hsh.rel m.next w.kid hK) hsh.wf
      (fun p c s h r _ hr _ => by
        obtain ⟨_, _, _, _, _, _, _, _, _, h1, _, h2⟩ := hgo.now hm hq hf h; exact ⟨h1, h2⟩) hdet
      (fun d hd => hsh.out _ _ fun l r h1 h2 => hd ((hm.below_iff hq hf d).mpr ⟨l, r, h1, h2⟩))
    refine ⟨_, ?_, trivial, fun τ _ => h2 (by simp) τ⟩
    rw [hm.view hq hf] at h1; exact h1
  | unload u =>
    obtain ⟨rfl, hwo, hup, done, R, ht, hsh, hgo, hfresh, hst, hpath, r, s, hr, hrs⟩ := hc
    intro _ _ _ e; cases e
    have hpos : 0 < m.next := Nat.lt_of_le_of_lt (Nat.zero_le _) (hm.old x)
    obtain ⟨h1, h2⟩ := commit_write hm t (z := some u.c) (next := next.renew m.next u.path) (R := []) hq hf
      (.of_renew (g := w.val) (K := w.kid) _ fun l r h => ⟨hK l r h, hm.val (hm.get_latest hq hf l r h)⟩) (hs.2.1.renew _)
      (fun p c s h => by cases h) hdet (fun _ _ => rfl)
    simp only [ite_self] at h1
    have hs' : SnapOK x (next.renew m.next u.path) := hs.renew
    have hq' : Latest (m.set x (.own (next.renew m.next u.path))) x (next.renew m.next u.path) :=
      .own (by rw [set_same])
    have hg' := h1.get_latest hq' hs'.1
    have hru := renew_at (k := m.next) hr
    have hLu := hg' _ _ hru
    rw [← hup] at hLu
    have hLr := hm.get_latest hq hf _ _ hr
    rw [← hup] at hLr
    have hrel := h2 (fun c hc => by
      cases hc
      obtain ⟨⟨keep, h3⟩, _⟩ := hm.settled _ r hLr (hup ▸ (hm.inside hq hf _ _ hr).2) _ s hrs
      exact ⟨u.p, r, s, keep, hLr, hrs, h3, fun r' h => by cases h.det hLu; rfl⟩)
    have hcx : u.c ≠ x := hm.not_root hq hf (get_snoc hr hrs)
    -- the stamps in `old` are new, or as they were
    have hstamp : ∀ {l r0 r'}, next.get l = some r0 → r0.stamp ≠ 0 → r0.stamp < m.next →
        (next.renew m.next u.path).get l = some r' → Stamped (m.set x (.own (next.renew m.next u.path))) (dest x l) r' ∧
        ∀ c s, r0.sub c = .pkt s → ∃ s', r'.sub c = .pkt s' := by
      intro l r0 r' h3 h4 h5 h6
      obtain ⟨r1, h7, h8⟩ := renew_get h6
      rw [h3] at h7; cases h7
      have h9 : ∀ q, Latest (m.set x (.own (next.renew m.next u.path))) (dest x l) q → q.stamp = r'.stamp → q = r' :=
        fun q hq _ => hq.det (hg' _ _ h6)
      rcases h8 with rfl | ⟨h8, _, _, rfl⟩
      · exact ⟨⟨h4, Nat.lt_succ_of_lt h5, h9⟩, fun _ s h => ⟨s, h⟩⟩
      · refine ⟨⟨by rw [h8]; omega, by rw [h8]; exact Nat.lt_succ_self _, h9⟩, fun c s h => ?_⟩
        obtain ⟨r3, h10⟩ := renew_get' (k := m.next) (l := _) (get_snoc (l := []) (get_nil (q := r0)) h)
        obtain ⟨s', h11, _⟩ := get_cons_some h10
        exact ⟨s', h11⟩
    refine ⟨_, h1, ⟨hs', Nat.lt_succ_of_lt hwo, hup, ⟨done, R, ht, ?_, fun p c s' hm' => ?_, hfresh, hst, hpath,
      _, s, hru, hrs⟩, ⟨_, hru, ?_⟩, fun hl => ?_⟩, fun τ _ => hrel τ⟩
    · have hview : (next.renew m.next u.path).view x = next.view x := by
        funext d; exact renew_find next x _
      rw [hview]
      exact ⟨fun N K hK => (hsh.rel N K hK.renew).renew hst hpath, hsh.wf, hsh.rwf, hsh.gone, fun K d hd =>
        hsh.out K d fun l r h => by
          obtain ⟨r', h⟩ := renew_get' (k := m.next) (l := u.path) h; exact hd l r' h⟩
    · obtain ⟨l, r0, s0, rfl, h3, h4, h5, h6, h7, h8, h8', h9⟩ := hgo.now hm hq hf hm'
      obtain ⟨r', h10⟩ := renew_get' (k := m.next) (l := u.path) h3
      obtain ⟨h11, h12⟩ := hstamp h3 h6 h7 h10
      refine ⟨l, r', rfl, h10, h11, h12 c s0 h5, fun _ => ?_⟩
      have hcx' : c ≠ x := hm.not_root hq hf (get_snoc h3 h5)
      refine ⟨by rw [set_ne hcx']; exact h8, by rw [set_ne hcx', opn_off]; exact h8', ?_⟩
      have hne : c ≠ u.c := fun e => by
        subst e
        obtain ⟨⟨keep, h3⟩, _⟩ := hm.settled _ r hLr (hup ▸ (hm.inside hq hf _ _ hr).2) _ s hrs
        rw [h8, hup] at h3
        rw [(Content.ref.inj h3).1] at hm'; exact hfresh _ hm'
      simp only [Ghost.write]
      rw [ite_eq_right (by simpa using hne), ite_eq_right hcx']; exact h9
    · refine ⟨show m.next ≠ 0 by omega, Nat.lt_succ_self _, fun q hq _ => hq.det hLu⟩
    · obtain ⟨⟨keep, h3⟩, _⟩ := hm.settled _ r hLr (hup ▸ (hm.inside hq hf _ _ hr).2) _ s hrs
      exact ⟨⟨keep, by rw [set_ne hcx]; exact h3⟩, by simp [Ghost.write], _, s, hLu, hrs⟩

variable [DecidableEq α]

theorem fine_commit (hm : MemInv m g w) {tx : Tx n α} {old next goal}
    (hp : PcInv t m g (.commit tx old next goal)) : ∀ ch, Fine t m g w (step m (.commit tx old next goal) ch) := by
  have climb : ∀ {p keep}, (m.link tx.node).content = .ref p keep →
      Fine t m g w (some (m, .climb (.commit tx old next goal) [(tx.node, m.link tx.node)], .silent)) :=
    fun {p keep} h => fine_same hm ⟨hp, by simp, p, hm.old _, ⟨keep, h⟩, fun s hs => hm.wf _ s hs, rfl⟩ rfl
  intro ch
  cases tx with
  | tree x f total =>
    cases ch <;> try exact fine_none
    · simp only [step]
      split
      · rename_i q hq
        split
        · rename_i he; subst he
          exact commit_ok hm hp (.own hq) (det_own hq)
        · exact fine_same hm trivial rfl
      · rename_i h; exact climb h
    · exact fine_same hm trivial rfl
  | single x f =>
    cases ch <;> try exact fine_none
    · simp only [step]
      split
      · rename_i q hq
        split
        · rename_i he
          have hL : Latest m x q := .own hq
          obtain ⟨h1, h2⟩ := quiet_write hm t (q' := q.setVal (f old.val)) hL (.inr rfl) rfl
            ((hm.latest_wf hL).of_sub rfl id) rfl (det_own hq)
          intro _ _ _ e; cases e
          refine ⟨_, ?_, trivial, fun τ _ => h2 τ⟩
          have : w.setVal x (q.setVal (f old.val)).val = w.after (.commit (.single x f)) := by
            simp only [World.setVal, World.after, World.apply, setVal_val]
            rw [← hm.val hL, he]
          rw [this] at h1; exact h1
        · exact fine_same hm trivial rfl
      · rename_i h; exact climb h
    · exact fine_same hm trivial rfl

theorem fine_release (hm : MemInv m g w) {tx : Tx n α} {old new : Packet n α} {path c keep ops}
    (hp : PcInv t m g (.release tx old new path c keep ops)) :
    ∀ ch, Fine t m g w (step m (.release tx old new path c keep ops) ch) := by
  intro ch
  cases tx with
  | single => exact hp.elim
  | tree x f total =>
    cases ch <;> try exact fine_none
    · simp only [step]
      split
      · exact fine_same hm ⟨hp.1, rfl, hm.old _, rfl, hp.2⟩ rfl
      · exact fine_same hm trivial rfl
    · exact fine_same hm trivial rfl

theorem fine_unload (hm : MemInv m g w) {tx : Tx n α} {old : Packet n α} {u}
    (hp : PcInv t m g (.unload tx old u)) : ∀ ch, Fine t m g w (step m (.unload tx old u) ch) := by
  intro ch
  cases tx with
  | single => exact hp.elim
  | tree x f total =>
    cases ch <;> try exact fine_none
    · simp only [step]
      split
      · rename_i hl
        obtain ⟨hs, _, hup, ⟨done, R, ht, hsh, hgo, _, _, _, r, s, hr, hrs⟩, ⟨r', hr', hst⟩, hpend⟩ := hp
        rw [hr] at hr'; cases hr'
        obtain ⟨⟨k0, h1⟩, h2, r1, s1, h3, h4⟩ := hpend hl
        have hL : Latest m u.c s1 := .inside h1 h3 h4
        have hw := ref_write hm t (keep := some u.keep) hL h3 h4 (.inr ⟨k0, h1⟩)
          (fun s hs => by cases hs; exact hsh.rwf _ _ _ (.head _))
          (hm.settled _ _ hL (.inr ⟨_, _, h1⟩)) (.inr ⟨k0, h1⟩) (fun _ _ => .inr h2)
        refine fine_write ⟨hw.1, hw.2.1⟩ (edit_inv hs ht hsh fun p c s' hm' => ?_) rfl
        rcases List.mem_cons.mp hm' with e | hm'
        · cases e
          exact ⟨u.path, r, rfl, hr, hup ▸ hst.stable (hw.2.1 t), ⟨s, hrs⟩, fun _ =>
            ⟨by rw [set_same, hup], by rw [set_same, opn_off]; exact Nat.lt_of_le_of_lt (hm.opn _) (hm.old _), pend_same⟩⟩
        · exact hgo.stable (hw.2.1 t) p c s' hm'
      · exact fine_same hm trivial rfl
    · exact fine_same hm trivial rfl
end

end KameDag
