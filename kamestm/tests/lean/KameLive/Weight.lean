import KameLive.Mid
/-!
Proof (21): the weight by which the loop ends.  No need to read this; Lean checks it.

Even if the commit fails, an online insertion leaves the child in the parent.  Such a gap `b` has the weight `2 ^ (the
index of the change that inserts b first)`.  An attempt that fails because the root was replaced has removed one gap
that it had not inserted yet.  That one weighs more than all that it has inserted before, taken together.  So the sum
of the weights decreases with every failure.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

theorem sum_add {ι : Type} {f g : ι → Nat} {b : ι} {k : Nat} (hb : f b ≤ g b + k) : ∀ {l : List ι}, l.Nodup → (∀ a ∈ l, a ≠ b → f a ≤ g a) →
    (l.map f).sum ≤ (l.map g).sum + k
  | [], _, _ => Nat.zero_le _
  | a :: l, hn, h => by
    simp only [List.map_cons, List.sum_cons]
    rw [List.nodup_cons] at hn
    by_cases e : a = b
    · subst e
      have h1 : (l.map f).sum ≤ (l.map g).sum := sum_le fun c hc => h c (by simp [hc]) fun e => hn.1 (e ▸ hc)
      omega
    · have h1 := sum_add hb hn.2 fun c hc => h c (by simp [hc])
      have h2 := h a (by simp) e
      omega
theorem sum_sub {ι : Type} {f g : ι → Nat} {b : ι} {k : Nat} (hb : f b + k ≤ g b) : ∀ {l : List ι}, b ∈ l → (∀ a ∈ l, f a ≤ g a) →
    (l.map f).sum + k ≤ (l.map g).sum
  | a :: l, hm, h => by
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hm with e | e
    · subst e
      have h1 : (l.map f).sum ≤ (l.map g).sum := sum_le fun c hc => h c (by simp [hc])
      omega
    · have h1 := sum_sub hb e fun c hc => h c (by simp [hc])
      have h2 := h a (by simp)
      omega

open Classical in
/-- The sum of the weights of the gaps. -/
noncomputable def wgt (ix : Fin n → Nat) (m : Mem n α) : Nat := ((List.finRange n).map fun b => if Kept m b then 2 ^ ix b else 0).sum

variable {ix : Fin n → Nat} {m m' : Mem n α}
theorem wgt_le (h : ∀ b, Kept m' b → Kept m b) : wgt ix m' ≤ wgt ix m := sum_le fun b _ => by
  by_cases h1 : Kept m' b
  · rw [ite_eq_left h1, ite_eq_left (h b h1)]; exact Nat.le_refl _
  · rw [ite_eq_right h1]; exact Nat.zero_le _
theorem wgt_add {c} (h : ∀ b, b ≠ c → Kept m' b → Kept m b) : wgt ix m' ≤ wgt ix m + 2 ^ ix c := by
  refine sum_add (b := c) ?_ (List.nodup_finRange n) fun b _ hb => ?_
  · split
    · exact Nat.le_add_left _ _
    · exact Nat.zero_le _
  · by_cases h1 : Kept m' b
    · rw [ite_eq_left h1, ite_eq_left (h b hb h1)]; exact Nat.le_refl _
    · rw [ite_eq_right h1]; exact Nat.zero_le _
theorem wgt_sub {d} (h : ∀ b, Kept m' b → Kept m b) (h1 : Kept m d) (h2 : ¬ Kept m' d) : wgt ix m' + 2 ^ ix d ≤ wgt ix m := by
  refine sum_sub (b := d) ?_ (List.mem_finRange d) fun b _ => ?_
  · rw [ite_eq_right h2, ite_eq_left h1]; omega
  · by_cases h1 : Kept m' b
    · rw [ite_eq_left h1, ite_eq_left (h b h1)]; exact Nat.le_refl _
    · rw [ite_eq_right h1]; exact Nat.zero_le _

/-- The index of the change that inserts `b` online first.  If there is none, the number of changes. -/
def ixOf (ops : List (Op n α)) (b : Fin n) : Nat := ops.findIdx fun op => op.act.isOnline b
theorem isOnline_iff {b : Fin n} {act : KameDag.Act n α} : act.isOnline b = true ↔ act = .online b := by
  cases act <;> simp [KameDag.Act.isOnline]
theorem ix_ge {b : Fin n} : ∀ {done rest : List (Op n α)}, (∀ p, ⟨p, .online b⟩ ∉ done) → done.length ≤ ixOf (done ++ rest) b
  | [], _, _ => Nat.zero_le _
  | op :: done, rest, h => by
    have h1 : op.act.isOnline b = false := by
      cases e : op.act.isOnline b with
      | false => rfl
      | true => obtain ⟨p, act⟩ := op; have := isOnline_iff.mp e; subst this; exact absurd (List.mem_cons_self ..) (h p)
    have h2 := ix_ge (rest := rest) (done := done) fun p hp => h p (List.mem_cons_of_mem _ hp)
    unfold ixOf at h2 ⊢
    rw [List.cons_append, List.findIdx_cons, h1]
    exact Nat.succ_le_succ h2
theorem ix_le {c : Fin n} {p} {rest : List (Op n α)} : ∀ {done : List (Op n α)}, ixOf (done ++ ⟨p, .online c⟩ :: rest) c ≤ done.length
  | [] => by unfold ixOf; rw [List.nil_append, List.findIdx_cons, isOnline_iff.mpr rfl]; exact Nat.le_refl _
  | op :: done => by
    have h2 := ix_le (c := c) (p := p) (rest := rest) (done := done)
    unfold ixOf at h2 ⊢
    rw [List.cons_append, List.findIdx_cons]
    cases op.act.isOnline c
    · exact Nat.succ_le_succ h2
    · exact Nat.zero_le _

/-! ## In the middle of the changes, with the root as it was -/

/-- The changes `done` have been made.  The current packet of the root `x` is `old`. -/
structure Whole (ix : Fin n → Nat) (W0 : Nat) (x : Fin n) (L : Live n α) (old : Packet n α) (done : List (Op n α)) : Prop where
  latest : Latest L.mem x old
  /-- If a child inserted is still a gap, the root has its own packet (there was a commit in the middle). -/
  own : (∃ b, Kept L.mem b ∧ L.tg b) → par L.mem x = none
  /-- If a child inserted already is a gap, it is tagged. -/
  on : ∀ b, Kept L.mem b → (∃ p, ⟨p, .online b⟩ ∈ done) → L.tg b
  /-- A gap that is tagged is where it was inserted. -/
  put : ∀ b, Kept L.mem b → L.tg b → ∃ l, ⟨l, .online b⟩ ∈ done ∧ par L.mem b = some (dest x l)
  wt : wgt ix L.mem + 1 ≤ W0 + 2 ^ done.length

/-- There are no more gaps, and those that stay have the same parent and tag. -/
def Keeps (L L' : Live n α) : Prop := ∀ b, Kept L'.mem b → Kept L.mem b ∧ par L'.mem b = par L.mem b ∧ (L'.tg b ↔ L.tg b)

theorem Keeps.of_same {L L' : Live n α} (h : SameBut L L') : Keeps L L' := fun b hb => by
  rw [h.mem] at hb; exact ⟨hb, by rw [h.mem], by rw [h.tg]⟩
theorem Rx.keeps {x} {L L' : Live n α} (h : Rx x L L') : Keeps L L' := fun b hb =>
  ⟨(h.kept b hb).1, (h.kept b hb).2, ⟨h.tn b hb, fun ht => h.tagk b ht hb⟩⟩

section
variable {W0 : Nat} {x : Fin n} {L L' : Live n α} {old old' : Packet n α} {done done' : List (Op n α)}
theorem Whole.keeps (h : Whole ix W0 x L old done) (hk : Keeps L L') (hl : Latest L'.mem x old')
    (hp : (∃ b, Kept L.mem b ∧ L.tg b) → par L'.mem x = none) : Whole ix W0 x L' old' done where
  latest := hl
  own := fun ⟨b, hb, ht⟩ => hp ⟨b, (hk b hb).1, (hk b hb).2.2.mp ht⟩
  on b hb ho := (hk b hb).2.2.mpr (h.on b (hk b hb).1 ho)
  put b hb ht := by
    obtain ⟨h1, h2, h3⟩ := hk b hb
    rw [h2]; exact h.put b h1 (h3.mp ht)
  wt := Nat.le_trans (Nat.succ_le_succ (wgt_le fun b hb => (hk b hb).1)) h.wt
theorem Whole.same (h : Whole ix W0 x L old done) (hs : SameBut L L') : Whole ix W0 x L' old done :=
  h.keeps (.of_same hs) (by rw [hs.mem]; exact h.latest) (by rw [hs.mem]; exact h.own)

/-- `done'` is `done` with a change added that is no online insertion, or that is the same insertion for the second
time. -/
def Grow (done done' : List (Op n α)) : Prop := done.length ≤ done'.length ∧ ∀ p c, (⟨p, .online c⟩ : Op n α) ∈ done' ↔ ⟨p, .online c⟩ ∈ done
theorem Grow.refl : Grow done done := ⟨Nat.le_refl _, fun _ _ => .rfl⟩
theorem Grow.trans {d1 d2 d3 : List (Op n α)} (h : Grow d1 d2) (h' : Grow d2 d3) : Grow d1 d3 :=
  ⟨Nat.le_trans h.1 h'.1, fun p c => (h'.2 p c).trans (h.2 p c)⟩
theorem Grow.snoc {op : Op n α} (h : ∀ p c, op = ⟨p, .online c⟩ → op ∈ done) : Grow done (done ++ [op]) :=
  ⟨by simp, fun p c => ⟨fun h1 => by
    rcases List.mem_append.mp h1 with h1 | h1
    · exact h1
    · have := List.mem_singleton.mp h1; rw [this]; exact h p c this.symm, fun h1 => List.mem_append_left _ h1⟩⟩
theorem Whole.grow (h : Whole ix W0 x L old done) (hg : Grow done done') : Whole ix W0 x L old done' where
  latest := h.latest
  own := h.own
  on b hb := fun ⟨p, h1⟩ => h.on b hb ⟨p, (hg.2 p b).mp h1⟩
  put b hb ht := by obtain ⟨l, h1, h2⟩ := h.put b hb ht; exact ⟨l, (hg.2 l b).mpr h1, h2⟩
  wt := Nat.le_trans h.wt (Nat.add_le_add_left (Nat.pow_le_pow_right (by omega) hg.1) _)
end

/-- Another commit of the root, with only a new stamp, does not change the gaps. -/
theorem latest_renew {m1 m2 : Mem n α} {x : Fin n} {q : Packet n α} {N l} (h : ∀ b, b ≠ x → m2.link b = m1.link b) (h1 : (m1.link x).content = .own q)
    (h2 : (m2.link x).content = .own (q.renew N l)) {p r'} (hr : Latest m2 p r') : ∃ r, Latest m1 p r ∧ (r' = r ∨ ∃ l, r' = r.renew N l) := by
  induction hr with
  | @own a q' ha =>
    by_cases e : a = x
    · subst e; rw [h2] at ha; cases ha; exact ⟨q, .own h1, .inr ⟨l, rfl⟩⟩
    · exact ⟨q', .own (by rw [← h a e]; exact ha), .inl rfl⟩
  | @inside a p keep r' q' ha _ hs ih =>
    have e : a ≠ x := fun e => by subst e; rw [h2] at ha; cases ha
    obtain ⟨r, h3, h4⟩ := ih
    have ha' : (m1.link a).content = .ref p keep := by rw [← h a e]; exact ha
    rcases h4 with rfl | ⟨l, rfl⟩
    · exact ⟨q', .inside ha' h3 hs, .inl rfl⟩
    · rcases renew_sub (k := N) (q := r) (l := l) a with h5 | ⟨s, l', _, h5, h6⟩
      · exact ⟨q', .inside ha' h3 (h5 ▸ hs), .inl rfl⟩
      · rw [h6] at hs; cases hs; exact ⟨s, .inside ha' h3 h5, .inr ⟨l', rfl⟩⟩
  | @kept a p q' r' ha _ hs ih =>
    have e : a ≠ x := fun e => by subst e; rw [h2] at ha; cases ha
    obtain ⟨r, h3, h4⟩ := ih
    have ha' : (m1.link a).content = .ref p (some q') := by rw [← h a e]; exact ha
    refine ⟨q', .kept ha' h3 fun s hs' => ?_, .inl rfl⟩
    rcases h4 with rfl | ⟨l, rfl⟩
    · exact hs s hs'
    · rcases renew_sub (k := N) (q := r) (l := l) a with h5 | ⟨s, l', _, h5, h6⟩
      · exact hs s (h5.trans hs')
      · exact hs _ h6
theorem kept_renew {m1 m2 : Mem n α} {x : Fin n} {q : Packet n α} {N l} (h : ∀ b, b ≠ x → m2.link b = m1.link b) (h1 : (m1.link x).content = .own q)
    (h2 : (m2.link x).content = .own (q.renew N l)) {b} (hb : Kept m2 b) : Kept m1 b := by
  obtain ⟨p, r', h3, h4, h5⟩ := hb
  have e : b ≠ x := fun e => by subst e; rw [par_own h2] at h3; cases h3
  obtain ⟨r, h6, h7⟩ := latest_renew h h1 h2 h4
  refine ⟨p, r, by unfold par at h3 ⊢; rw [← h b e]; exact h3, h6, fun s hs => ?_⟩
  rcases h7 with rfl | ⟨l, rfl⟩
  · exact h5 s hs
  · rcases renew_sub (k := N) (q := r) (l := l) b with h8 | ⟨s, l', _, _, h8⟩
    · exact h5 s (h8.trans hs)
    · exact h5 _ h8

/-- A commit of the root in the middle does not add gaps. -/
theorem keeps_commit {L L1 L2 : Live n α} {D : Fin n → Prop} {x : Fin n} {old : Packet n α} {N l} (hg : Good t w L) (hcut : Cut L.mem L1.mem D)
    (hq : Latest L.mem x old) (hm : L2.mem = L1.mem.set x (.own (old.renew N l))) (ht : ∀ b, ¬ D b → b ≠ x → (L2.tg b ↔ L.tg b)) : Keeps L L2 := fun b hb => by
  have hc := hcut.set hq (q' := old) rfl
  have h1 : Kept (L1.mem.set x (.own old)) b := kept_renew (x := x) (q := old) (N := N) (l := l) (fun b hb => by rw [hm, set_ne hb, set_ne hb])
    (by rw [set_same]) (by rw [hm, set_same]) hb
  obtain ⟨h2, h3⟩ := (hc.kept hg.latest).mp h1
  have h4 : ¬ D b := fun h => h3 (.inl h)
  have h5 : b ≠ x := fun h => h3 (.inr h)
  exact ⟨h2, by unfold par; rw [hm, set_ne h5, hcut.off b h4], ht b h4 h5⟩


/-- A write that attaches `c` to its parent, or does so again, does not change the gaps other than `c`. -/
theorem kept_side {m : Mem n α} {c p keep} (hl : ∀ a, ∃ q, Latest m a q) (h : ∀ {d r}, Latest m d r → Latest (m.set c (.ref p keep)) d r) {b} (hb : b ≠ c)
    (hk : Kept (m.set c (.ref p keep)) b) : Kept m b := by
  obtain ⟨p', r', h1, h2, h3⟩ := hk
  obtain ⟨r, h4⟩ := hl p'
  cases h2.det (h h4)
  exact ⟨p', r', by unfold par at h1 ⊢; rw [set_ne hb] at h1; exact h1, h4, h3⟩
end KameLive
