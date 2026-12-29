import KameDag.Bundle
/-!
Proof (8): each step of the commit, `release()` and online insertion.  No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

theorem SnapOK.renew {x : Fin n} {old : Packet n α} {i l} (h : SnapOK x old) : SnapOK x (old.renew i l) :=
  ⟨renew_missing.trans h.1, h.2.1.renew l, fun l1 l2 r1 r2 h1 h2 hd => by
    obtain ⟨_, h3, _⟩ := renew_get h1
    obtain ⟨_, h4, _⟩ := renew_get h2
    exact h.2.2 _ _ _ _ h3 h4 hd⟩

section
variable {m m' : Mem n α} {g g' : Ghost n k} {w : World n α} {t τ : Fin k}

/-- The released children have their packets left with them (at the moment of the commit). -/
theorem ClaimAll.now {x} {old : Packet n α} {A} (h : ClaimAll m g x old A) (hq : Latest m x old) : Claims m g x A := by
  cases A with
  | nil => intro _ _ _ h; cases h
  | cons a A => exact (h (by simp)).2 hq

theorem GoneAll.now (hm : MemInv m g w) {x} {old : Packet n α} {R A} (h : GoneAll m g x old R A)
    (hA : ClaimAll m g x old A) (hq : Latest m x old) (hf : old.missing = false) {l c s} (hs : (l, c, s) ∈ R) :
    (m.link c).content = .ref (dest x l) (some s) ∧ g.opn (dest x l) < (m.link c).id ∧ g.pend c = false := by
  rcases h l c s hs with ⟨r, h2, _, _, h6⟩ | ⟨q, h2, _, h3⟩
  · exact h6 (hm.get_latest hq hf _ _ h2)
  · rw [← h3 hq]; exact hA.now hq l c q h2

/-- An intermediate commit: the same contents, with new stamps. -/
theorem stamp_write (hm : MemInv m g w) (t : Fin k) {x} {old : Packet n α} (path) {z} (hq : Latest m x old)
    (hs : SnapOK x old) (hdet : Det m g x) :
    MemInv (m.set x (.own (old.renew m.next path))) (g.commit m x z) w ∧
      ((∀ c, z = some c → ∃ p r s keep, Latest m p r ∧ r.sub c = .pkt s ∧ (m.link c).content = .ref p keep ∧
          ∀ r', Latest (m.set x (.own (old.renew m.next path))) p r' → r'.stamp = m.next) →
        ∀ τ, Rely t τ m g (m.set x (.own (old.renew m.next path))) (g.commit m x z)) :=
  commit_write hm t hq hs.1 renew_swap (hs.2.1.renew _) (fun _ _ _ h => by cases h) (fun _ _ _ h => by cases h) hdet
    (fun l r' h => by
      rcases h with h | ⟨_, _, _, _, h, _⟩
      · obtain ⟨r, h1, h2⟩ := renew_get h
        have h3 := hm.get_latest hq hs.1 _ _ h1
        rcases h2 with rfl | ⟨_, _, _, rfl⟩
        · exact ⟨hm.val h3, hm.kid h3⟩
        · exact ⟨renew_val.trans (hm.val h3), renew_kid.trans (hm.kid h3)⟩
      · cases h)
    fun _ _ => ⟨rfl, rfl⟩

/-- After an intermediate commit, the record of the changes is still right. -/
theorem stamp_keeps (hm : MemInv m g w) {x} {old : Packet n α} {path z R A} (hq : Latest m x old) (hs : SnapOK x old)
    (hdet : Det m g x) (h1 : MemInv (m.set x (.own (old.renew m.next path))) (g.commit m x z) w)
    (hg : GoneAll m g x old R A) (hA : ClaimAll m g x old A) (hz : ∀ l c s, (l, c, s) ∈ R → some c ≠ z)
    (hz' : ∀ l c s, (l, c, s) ∈ A → some c ≠ z) :
    Stamped (m.set x (.own (old.renew m.next path))) x (old.renew m.next path) ∧
      GoneAll (m.set x (.own (old.renew m.next path))) (g.commit m x z) x (old.renew m.next path) R A ∧
      ClaimAll (m.set x (.own (old.renew m.next path))) (g.commit m x z) x (old.renew m.next path) A := by
  have hpos : 0 < m.next := Nat.lt_of_le_of_lt (Nat.zero_le _) (hm.old x)
  have hq' : Latest (m.set x (.own (old.renew m.next path))) x (old.renew m.next path) := .own (by rw [set_same])
  have hg' := h1.get_latest hq' (renew_missing.trans hs.1)
  have hstamp : Stamped (m.set x (.own (old.renew m.next path))) x (old.renew m.next path) :=
    ⟨by rw [renew_stamp]; omega, by rw [renew_stamp]; exact Nat.lt_succ_self _, fun q h _ => h.det hq'⟩
  refine ⟨hstamp, fun l c s hm' => ?_, fun _ => ⟨hstamp, fun _ l c q hm' => ?_⟩⟩
  · obtain ⟨h8, h8', h9⟩ := hg.now hm hA hq hs.1 hm'
    rcases hg l c s hm' with ⟨r0, h3, ⟨h6, h7, _⟩, ⟨s0, h5⟩, _⟩ | ⟨q, h3, _, h4⟩
    case inr => exact .inr ⟨q, h3, hstamp, fun _ => h4 hq⟩
    have h4 := hm.get_latest hq hs.1 _ _ h3
    left
    obtain ⟨r', h10⟩ := renew_get' (k := m.next) (l := path) h3
    obtain ⟨r1, h11, h12⟩ := renew_get h10
    rw [h3] at h11; cases h11
    have h13 : ∀ q, Latest (m.set x (.own (old.renew m.next path))) (dest x l) q → q.stamp = r'.stamp → q = r' :=
      fun q hq _ => hq.det (hg' _ _ h10)
    have hcx : c ≠ x := Pinned.ne ⟨⟨_, h8⟩, h8'⟩ hdet
    refine ⟨r', h10, ⟨?_, ?_, h13⟩, ?_, fun _ => ⟨by rw [set_ne hcx]; exact h8, by rw [set_ne hcx]; exact h8', ?_⟩⟩
    · rcases h12 with rfl | ⟨h12, _⟩
      · exact h6
      · rw [h12]; omega
    · rcases h12 with rfl | ⟨h12, _⟩
      · exact Nat.lt_succ_of_lt h7
      · rw [h12]; exact Nat.lt_succ_self _
    · rcases h12 with rfl | ⟨_, _, _, rfl⟩
      · exact ⟨s0, h5⟩
      · rcases renew_sub (k := m.next) (q := r0) (l := _) c with e | ⟨_, _, _, _, e⟩
        · exact ⟨s0, e.trans h5⟩
        · exact ⟨_, e⟩
    · simp only [Ghost.commit]; rw [ite_eq_right (hz _ _ _ hm'), ite_eq_right hcx]; exact h9
  · obtain ⟨h3, h4, h5⟩ := hA.now hq l c q hm'
    have hcx : c ≠ x := Pinned.ne ⟨⟨_, h3⟩, h4⟩ hdet
    rw [set_ne hcx]; refine ⟨h3, h4, ?_⟩
    simp only [Ghost.commit]; rw [ite_eq_right (hz' _ _ _ hm'), ite_eq_right hcx]; exact h5

theorem view_renew {i path} {old : Packet n α} {x : Fin n} : (old.renew i path).view x = old.view x := by
  funext d; exact renew_find old x _

theorem JobInv.commit (hm : MemInv m g w) {tx : Tx n α} {j : Job n α} {z} (hj : JobInv m g tx j)
    (hq : Latest m tx.node j.old) (hdet : Det m g tx.node)
    (h1 : MemInv (m.set tx.node (.own (j.old.renew m.next []))) (g.commit m tx.node z) w) (hz : z = none) :
    JobInv (m.set tx.node (.own (j.old.renew m.next []))) (g.commit m tx.node z) tx { j with old := j.old.renew m.next [] } := by
  cases tx with
  | single => exact hj
  | tree x f total =>
    obtain ⟨hs, ⟨done, R, A, h2, h3, h4, h5, h5'⟩, h6, h7⟩ := hj
    obtain ⟨_, h8, h9⟩ := stamp_keeps hm hq hs hdet h1 h4 h5 (fun _ _ _ _ => by rw [hz]; nofun)
      (fun _ _ _ _ => by rw [hz]; nofun)
    refine ⟨hs.renew, ⟨done, R, A, h2, ?_, h8, h9, h5'⟩, h6, h7⟩
    rw [show f ((j.old.renew m.next []).view x) = f (j.old.view x) by rw [view_renew]]
    refine h3.renew ⟨_, get_nil⟩ fun l l2 r e hr => ?_
    obtain ⟨rfl, _⟩ := List.append_eq_nil_iff.mp e.symm
    simp at hr; subst hr; exact h6

open Classical in
/-- At the commit, the world is as the packets of the transaction say. -/
theorem fits_start (hm : MemInv m g w) {x} {f : (Fin n → Option α) → Fin n → α} {old new : Packet n α} {ops R A} (hq : Latest m x old)
    (hf : old.missing = false) (hsh : Shape x (f (old.view x)) old new ops R A) (hA : Claims m g x A) :
    Fits x old A (f (old.view x)) (w.start x f) := by
  have hpl := hm.places hq hf hsh.aoff hsh.aat hA
  have hinj := hm.place_inj hq hf hsh.aoff hsh.aat hA
  refine ⟨fun l r h => ⟨by
      rw [hm.view hq hf]; exact ite_eq_left ((hm.below_iff hq hf _).mpr ⟨l, r, h, rfl⟩),
      (hm.kid (hm.get_latest hq hf l r h)).symm⟩, fun l c q h l2 r h' => ?_, hinj⟩
  have hat : At old A (l ++ c :: l2) r := .inr ⟨l, c, q, l2, h, rfl, h'⟩
  obtain ⟨h3, _⟩ := hpl _ _ hat
  have h4 : ¬ w.below x (dest x (l ++ c :: l2)) := fun h5 => by
    obtain ⟨l', r', h6, h7⟩ := (hm.below_iff hq hf _).mp h5
    cases hinj _ _ _ _ (.inl h6) hat h7
    rw [hsh.aoff.not_get h] at h6; cases h6
  rw [dest_append] at h3 h4
  exact ⟨(ite_eq_right h4).trans (hm.val h3).symm, (hm.kid h3).symm⟩

open Classical in
theorem commit_ok [DecidableEq α] (hm : MemInv m g w) {x f total} {old next : Packet n α} {goal}
    (hc : CommitInv m g (.tree x f total) old next goal) (hq : Latest m x old) (hdet : Det m g x) :
    Fine t m g w (some (committed m (.tree x f total) x next goal)) := by
  obtain ⟨hs, hc⟩ := hc
  have hf := hs.1
  cases goal with
  | done =>
    obtain ⟨R, A, hsh, hgo, hcl⟩ := hc
    intro _ _ _ e; cases e
    have hA := hcl.now hq
    obtain ⟨h1, h2⟩ := hsh.world _ (fits_start hm hq hf hsh hA)
    obtain ⟨h3, h4⟩ := commit_write hm t (z := none) hq hf hsh.toSwap hsh.wf hA (fun l c s h => by
        obtain ⟨h1, _, h2⟩ := hgo.now hm hcl hq hf h; exact ⟨h1, h2⟩) hdet h1
      (fun d hd => by
        obtain ⟨h5, h6⟩ := h2 d hd
        refine ⟨h5.trans (ite_eq_right fun h7 => ?_), h6⟩
        obtain ⟨l, r, h8, h9⟩ := (hm.below_iff hq hf _).mp h7
        exact hd l r (.inl h8) h9)
    exact ⟨_, h3, trivial, fun τ _ => h4 (by simp) τ⟩
  | unload u =>
    obtain ⟨rfl, hwo, hup, done, R, A, ht, hsh, hgo, hcl, hfresh, hst, hpath, r, s, hr, hrs⟩ := hc
    intro _ _ _ e; cases e
    obtain ⟨h1, h2⟩ := stamp_write hm t u.path (z := some u.c) hq hs hdet
    have hq' : Latest (m.set x (.own (next.renew m.next u.path))) x (next.renew m.next u.path) :=
      .own (by rw [set_same])
    have hs' : SnapOK x (next.renew m.next u.path) := hs.renew
    have hru := renew_at (k := m.next) hr
    have hLu := h1.get_latest hq' hs'.1 _ _ hru
    have hLr := hm.get_latest hq hf _ _ hr
    have hpin := hm.get_settled hq hf _ _ hr _ _ hrs
    obtain ⟨⟨keep, h3⟩, h3'⟩ := id hpin
    have hcx : u.c ≠ x := Pinned.ne hpin hdet
    have hrel := h2 (fun c hc => by
      cases hc
      exact ⟨dest x u.path, r, s, keep, hLr, hrs, h3, fun r' h => by cases h.det hLu; rfl⟩)
    have hinj := hm.place_inj hq hf hsh.aoff hsh.aat (hcl.now hq)
    have hpl : ∀ {l r1}, At next A l r1 → (∃ s', (m.link u.c).content = .ref (dest x l) (some s')) → u.path = l :=
      fun h6 ⟨_, h7⟩ => by rw [h3] at h7; exact hinj _ _ _ _ (.inl hr) h6 (Content.ref.inj h7).1
    obtain ⟨_, h5, h6⟩ := stamp_keeps hm (path := u.path) hq hs hdet h1
      (fun l c s' hm' => hgo l c s' hm') hcl
      (fun l c s' hm' e => by
        cases e
        obtain ⟨r1, h6⟩ := hsh.rat (.tail _ hm')
        cases hpl h6 ⟨_, (hgo.now hm hcl hq hf hm').1⟩
        exact hfresh _ hm')
      (fun l c q hm' e => by
        cases e
        obtain ⟨r1, h6⟩ := hsh.aat _ _ _ hm'
        cases hpl h6 ⟨_, (hcl.now hq _ _ _ hm').1⟩
        exact hsh.aoff _ _ _ hm' _ (.inl hr) _ hrs)
    refine ⟨_, h1, ⟨hs', Nat.lt_succ_of_lt hwo, hup, ⟨done, R, A, ht, ?_, h5, h6, hfresh, hst, hpath, ?_⟩,
      ⟨_, hru, ?_⟩, fun hl => ?_⟩, fun τ _ => hrel τ⟩
    · rw [view_renew]; exact hsh.renew hpath hst
    · exact ⟨_, s, hru, hrs⟩
    · rw [hup]
      exact ⟨show m.next ≠ 0 from fun e => by have := hm.old x; omega, Nat.lt_succ_self _, fun q hq _ => hq.det hLu⟩
    · rw [hup]
      exact ⟨⟨keep, by rw [set_ne hcx]; exact h3⟩, by simp [Ghost.commit], _, s, hLu, hrs⟩
  | online j =>
    obtain ⟨rfl, rfl, hj⟩ := hc
    intro _ _ _ e; cases e
    obtain ⟨h1, h2⟩ := stamp_write hm t [] (z := none) hq hs hdet
    exact ⟨_, h1, hj.commit hm hq hdet h1 rfl, fun τ _ => h2 (by simp) τ⟩
  | attach j w' q =>
    obtain ⟨rfl, rfl, hj, hno, hfr⟩ := hc
    intro _ _ _ e; cases e
    obtain ⟨h1, h2⟩ := stamp_write hm t [] (z := none) hq hs hdet
    have hr := h2 (by simp)
    have hj' := hj
    obtain ⟨_, ⟨done, R, A, h3, h4, h5, h6, _⟩, _, r', hr', _⟩ := hj
    obtain ⟨r0, h7, _⟩ := h4.src _ _ (.inl hr')
    have hpl := hm.places hq hf h4.aoff h4.aat (h6.now hq)
    -- going down from the root leads to the parent
    have htop : ∀ l r, At j.old A l r → Top (m.set x (.own (j.old.renew m.next []))) (dest x l) x := by
      intro l
      induction l using snoc_ind with
      | h0 => intro _ _; exact .own (by rw [dest_nil, set_same])
      | h1 l c ih =>
        intro r h
        have hp := (hpl _ r h).2.2 l c rfl
        obtain ⟨r1, h8⟩ := At.front h4.aat [c] h
        obtain ⟨⟨_, h9⟩, _⟩ := id hp
        rw [dest_snoc]; exact .up (by rw [set_ne (hp.ne hdet)]; exact h9) (ih r1 h8)
    have hin : dest x j.path = x ∨ Inner m (dest x j.path) := by
      rcases List.eq_nil_or_concat j.path with e | ⟨l', c, e⟩
      · exact .inl (by rw [e]; rfl)
      · rw [List.concat_eq_append] at e
        rw [e] at h7 ⊢; rw [dest_snoc]
        obtain ⟨⟨_, h8⟩, _⟩ := (hpl _ _ h7).2.2 l' c rfl; exact .inr ⟨_, _, h8⟩
    refine ⟨_, h1, ⟨hj'.commit hm hq hdet h1 rfl, fun r s h => ?_, hfr.stable (hr t),
      ⟨by rw [renew_stamp]; have := hm.old x; omega, by rw [renew_stamp]; exact Nat.lt_succ_self _,
        fun q h _ => h.det (.own (by show ((m.set x _).link x).content = _; rw [set_same]))⟩, fun _ _ => ⟨?_, x, htop _ _ h7, ?_⟩⟩,
      fun τ _ => hr τ⟩
    · obtain ⟨r1, h8, h9⟩ := renew_get h
      rcases h9 with rfl | ⟨_, l2, h9, rfl⟩
      · exact hno _ s h8
      · obtain ⟨_, rfl⟩ := List.append_eq_nil_iff.mp h9.symm
        have h8 : j.old.get j.path = some r1 := h8
        rw [renew_nil]; exact hno r1 s h8
    · show _ < (g.commit m x none).born (dest x j.path); rw [born_in hin]; exact hfr.1
    · show _ < ((m.set x _).link x).id; rw [set_same]; exact hfr.1
  | raise =>
    cases hc
    intro _ _ _ e; cases e
    obtain ⟨h1, h2⟩ := stamp_write hm t [] (z := none) hq hs hdet
    exact ⟨_, h1, trivial, fun τ _ => h2 (by simp) τ⟩

variable [DecidableEq α]

theorem job_edit {tx : Tx n α} {j : Job n α} (hj : JobInv m g tx j) : PcInv t m g (edit tx j.old j.new j.ops) := by
  cases tx with
  | single => exact hj.elim
  | tree x f total =>
    obtain ⟨hs, ⟨done, R, A, h1, h2, h3, h4, _⟩, _⟩ := hj
    exact edit_inv hs ⟨done, R, A, h1, h2, h3, h4⟩

theorem fine_commit (hm : MemInv m g w) {tx : Tx n α} {old next goal}
    (hp : PcInv t m g (.commit tx old next goal)) : ∀ ch, Fine t m g w (step m (.commit tx old next goal) ch) := by
  have climb : ∀ {p keep}, (m.link tx.node).content = .ref p keep →
      Fine t m g w (some (m, .climb (.commit tx old next goal) [(tx.node, m.link tx.node)], .silent)) :=
    fun {p keep} h => fine_same hm ⟨hp, by simp, p, hm.old _, ⟨keep, h⟩, fun s hs => hm.wf _ s hs, rfl⟩ rfl
  intro ch
  cases tx with
  | tree x f total =>
    cases ch <;> try (cases goal <;> first | exact fine_none | exact fine_same hm (job_edit hp.2.2.2) rfl) -- also the step without a commit
    · simp only [step]
      split
      · rename_i q hq
        split
        · rename_i he; subst he
          exact commit_ok hm hp (.own hq) (det_own hq)
        · exact fine_same hm trivial rfl
      · rename_i h; exact climb h
    · cases goal <;> exact fine_same hm trivial rfl
  | single x f =>
    cases ch <;> try (cases goal <;> exact fine_none)
    · simp only [step]
      split
      · rename_i q hq
        split
        · rename_i he
          have hL : Latest m x q := .own hq
          obtain ⟨h1, h2⟩ := quiet_write hm t (q' := q.setVal (f.write q.val old.val)) hL (.inr rfl) rfl
            ((hm.latest_wf hL).of_sub rfl id) rfl (det_own hq)
          intro _ _ _ e; cases e
          refine ⟨_, ?_, trivial, fun τ _ => h2 τ⟩
          have : w.setVal x (q.setVal (f.write q.val old.val)).val = w.after (.commit (.single x f)) := by
            simp only [World.setVal, World.after, World.apply, setVal_val]
            rw [← hm.val hL, f.ok _ _ he]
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
    · obtain ⟨hs, hp⟩ := hp
      simp only [step]
      split
      · rename_i s0 h0
        rw [h0] at hp
        split
        · exact fine_same hm ⟨hs, rfl, hm.old _, rfl, hp⟩ rfl
        · exact fine_same hm trivial rfl
      · rename_i h0
        split
        · -- the packet left when it was inserted is still there
          rename_i hl
          have hp : Drop m g x (f (old.view x)) old new path c keep ops total := by
            split at hp
            · rename_i s h; exact absurd h (h0 s)
            · exact hp
          obtain ⟨done, R, A, q, ht, hsh, hgo, hcl, hq⟩ := hp
          have hl : (m.link c).content = .ref (dest x path) (some keep) := by
            unfold Content.left at hl; split at hl
            · rename_i b q' e; simp at hl; rw [e, hl.1, hl.2]; rfl
            · cases hl
          refine fine_same hm (edit_inv hs ⟨done, _, A, ht, hsh, fun l c' s hm' => ?_, hcl⟩) rfl
          rcases List.mem_cons.mp hm' with e | hm'
          · cases e
            refine .inr ⟨q, hq, (hcl (List.ne_nil_of_mem hq)).1, fun h => ?_⟩
            have h1 := (hcl.now h _ _ _ hq).1
            rw [hl] at h1; cases h1; rfl
          · exact hgo l c' s hm'
        · exact fine_same hm ⟨hs, rfl⟩ rfl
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
        obtain ⟨hs, _, hup, ⟨done, R, A, ht, hsh, hgo, hcl, _, _, _, r1, s, hr1, hrs⟩, ⟨r, hr, hst⟩, hpend⟩ := hp
        rw [hr] at hr1; cases hr1
        obtain ⟨⟨k0, h1⟩, h2, r1, s1, h3, h4⟩ := hpend hl
        have hL : Latest m u.c s1 := .inside h1 h3 h4
        have hw := ref_write hm t (keep := some u.keep) hL h3 h4 (fun s hs => by cases hs; exact hsh.rwf _ _ _ (.head _))
          (hm.settled _ _ hL (.inr ⟨_, _, h1⟩)) (.inr ⟨k0, h1⟩) (fun _ _ => .inr h2)
        refine fine_write ⟨hw.1, hw.2.1⟩ (edit_inv hs ⟨done, _, A, ht, hsh, fun l c s' hm' => ?_,
          hcl.stable hm (hw.2.1 t) hs.1 hsh.aoff hsh.aat⟩) rfl
        rcases List.mem_cons.mp hm' with e | hm'
        · cases e
          exact .inl ⟨_, hr, hup ▸ hst.stable (hw.2.1 t), ⟨s, hrs⟩, fun _ =>
            ⟨by rw [set_same, hup], by rw [set_same, opn_off]; exact Nat.lt_of_le_of_lt (hm.opn _) (hm.old _), pend_same⟩⟩
        · exact hgo.stable (hw.2.1 t) l c s' hm'
      · exact fine_same hm trivial rfl
    · exact fine_same hm trivial rfl
/-! ## Online insertion -/

omit [DecidableEq α] in
/-- The packet of the child to insert is found. -/
theorem gathered_inv {tx : Tx n α} {j : Job n α} {w' q} (hj : JobInv m g tx j) (hno : NoSlot j)
    (hw : w'.id < m.next) (hf : q.missing = true → ∃ r, w'.content = .own r)
    (h : q.missing = false → Fresh m g tx.node j w' q) : PcInv t m g (gathered tx j w' q) := by
  unfold gathered; split
  · rename_i hq; exact ⟨⟨rfl, hj, hno⟩, hw, hf hq⟩
  · rename_i hq
    have h := h (by simpa using hq)
    cases tx with
    | single => trivial
    | tree x f total => exact ⟨hj.1, rfl, rfl, hj, hno, h⟩

theorem fine_gather (hm : MemInv m g w) {tx : Tx n α} {j : Job n α} (hp : PcInv t m g (.gather tx j)) :
    ∀ ch, Fine t m g w (step m (.gather tx j) ch) := by
  have hj : JobInv m g tx j := hp
  intro ch
  cases ch <;> try exact fine_none
  · simp only [step]
    split
    · exact fine_same hm (job_edit hj) rfl
    · rename_i q hq hs
      have hno : NoSlot j := fun r s h h' => hs s (by unfold Packet.slot; rw [h]; exact h')
      exact fine_same hm (gathered_inv hj hno (hm.old _) (fun _ => ⟨q, hq⟩) fun hf =>
        ⟨hm.old _, hm.wf _ q (by rw [hq]; rfl), .inl ⟨hq, fun _ => hm.settled _ q (.own hq) (.inl hf)⟩⟩) rfl
    · rename_i p keep hq hs
      have hno : NoSlot j := fun r s h h' => hs s (by unfold Packet.slot; rw [h]; exact h')
      have hdet : PcInv t m g (.climb (.online tx j) [(j.c, m.link j.c)]) :=
        ⟨⟨hj, hno⟩, by simp, p, hm.old _, ⟨keep, hq⟩, fun s hs => hm.wf _ s hs, rfl⟩
      split
      · rename_i hpe
        split
        · rename_i q
          refine fine_same hm ?_ rfl
          split
          · exact hdet
          · rename_i hmi
            exact gathered_inv hj hno (hm.old _) (fun h => absurd h hmi) fun _ =>
              ⟨hm.old _, hm.wf _ q (by rw [hq]; rfl), .inr (by rw [hq, hpe])⟩
        · exact fine_same hm trivial rfl
      · exact fine_same hm hdet rfl
  · exact fine_same hm trivial rfl
  · exact fine_same hm (job_edit hj) rfl

theorem fine_attach (hm : MemInv m g w) {tx : Tx n α} {j : Job n α} {w' q} (hp : PcInv t m g (.attach tx j w' q)) :
    ∀ ch, Fine t m g w (step m (.attach tx j w' q) ch) := by
  obtain ⟨hj, hno, ⟨_, hwf, hw⟩, hst, hown⟩ := hp
  intro ch
  cases ch <;> try exact fine_none
  · simp only [step]
    split
    · rename_i hl
      cases tx with
      | single => exact hj.elim
      | tree x f total =>
        obtain ⟨hs, ⟨done, R, A, ht, hsh, hgo, hcl, hcA, hon⟩, _, r, hr, hrc, hrm⟩ := hj
        obtain ⟨new, he⟩ := edit_some (h := fun r : Packet n α => some (r.set j.c (.pkt q))) hr rfl
        rw [he]
        obtain ⟨r0, hr0, _⟩ := hm.world (dest x j.path)
        have hsh' := hsh.attach he (fun r1 h1 => by rw [hr] at h1; cases h1; exact ⟨hrc, hrm⟩) hno hwf hcA hon
        -- in both cases the child is attached to the parent
        have hwr : MemInv (m.set j.c (.ref (dest x j.path) (some q))) (g.write t j.c m.next false) w ∧
            (∀ τ, Rely t τ m g (m.set j.c (.ref (dest x j.path) (some q))) (g.write t j.c m.next false)) := by
          rcases hw with ⟨hw, hset⟩ | hw
          · obtain ⟨hb, y, hy, hlt⟩ := hown hl hw
            have h := attach_write hm t (a := j.c) (by rw [hl]; exact hw) hr0 (hset hl) hy (by rw [hl]; exact hlt)
              (by rw [hl]; exact hb)
            exact ⟨h.1, h.2.1⟩
          · have h := copy_write hm t (a := j.c) (by rw [hl]; exact hw); exact ⟨h.1, h.2.1⟩
        refine fine_write hwr (edit_inv hs ⟨done, R, _, ht, hsh', fun l c s h => ((hgo.stable (hwr.2 t)) l c s h).imp id
          fun ⟨q, h1, h2⟩ => ⟨q, .tail _ h1, h2⟩, fun _ => ⟨hst.stable (hwr.2 t), fun h l c q' hm' => ?_⟩⟩) rfl
        rcases List.mem_cons.mp hm' with e | hm'
        · cases e
          rw [set_same, opn_off]; exact ⟨rfl, Nat.lt_of_le_of_lt (hm.opn _) (hm.old _), pend_same⟩
        · exact ((hcl.stable hm (hwr.2 t) hs.1 hsh.aoff hsh.aat) fun h => by rw [h] at hm'; cases hm').2 h l c q' hm'
    · exact fine_same hm trivial rfl
  · exact fine_same hm trivial rfl
end

end KameDag
