import KameDag.Theorems
/-!
# Among the children collected for an online insertion, no value is one that this transaction has just written

The rule `fill` of `KameOwn` (a transaction writes only to its own copies) has a condition.  This is the proof that it
always holds.  To read: `Tx.Pure`, `Packet.Free`, and the statement of the last theorem, `gathered_free`.

Read `α` as the value of a payload with the serials of the payload and of the list of children, and `bad` as "one of
these is the serial of the present transaction".  Other transactions cannot make this serial themselves (`Tx.Pure`).
-/
namespace KameDag
variable {n k : Nat} {α : Type}

/-- Makes no `bad` value by itself: if none of the values it has seen is `bad`, none that it writes is. -/
def Tx.Pure (bad : α → Prop) : Tx n α → Prop
  | .tree _ f ops => (∀ u, (∀ d v, u d = some v → ¬ bad v) → ∀ d, (u d).isSome → ¬ bad (f u d)) ∧
      ∀ op ∈ ops, ∀ S g, op.act = .write S g → ∀ u, (∀ d v, u d = some v → ¬ bad v) → ∀ d, S d = true → ¬ bad (g u d)
  | .single _ f => ∀ v, ¬ bad v → ¬ bad (f.write v v)

/-- Neither `q` nor any packet inside it has a `bad` value. -/
def Packet.Free (bad : α → Prop) (q : Packet n α) : Prop := ∀ l r, q.get l = some r → ¬ bad r.val

namespace Own
variable {bad : α → Prop}

def WOk (bad : α → Prop) (w : World n α) : Prop := ∀ d, ¬ bad (w.val d)

theorem ops_ok {x : Fin n} : ∀ {ops : List (Op n α)} {w : World n α}, WOk bad w →
    (∀ op ∈ ops, ∀ S g, op.act = .write S g → ∀ u, (∀ d v, u d = some v → ¬ bad v) → ∀ d, S d = true → ¬ bad (g u d)) →
    WOk bad (applyOps x ops w) := by
  intro ops
  induction ops with
  | nil => exact fun h _ => h
  | cons op ops ih =>
    intro w hw h
    refine ih (fun d => ?_) fun op' h' => h op' (.tail _ h')
    unfold Op.apply
    cases e : op.act with
    | write S g =>
      dsimp only
      split
      · rename_i hS
        refine h op (.head _) S g e _ (fun d v hv => ?_) d hS
        split at hv
        · cases hv; exact hw d
        · cases hv
      · exact hw d
    | _ => exact hw d

theorem view_ok {w : World n α} (hw : WOk bad w) {x : Fin n} : ∀ d v, w.view x d = some v → ¬ bad v := fun d v h => by
  unfold World.view at h; split at h
  · cases h; exact hw d
  · cases h

open Classical in
theorem write_ok {w : World n α} (hw : WOk bad w) {x : Fin n} {f : (Fin n → Option α) → Fin n → α}
    (hf : ∀ u, (∀ d v, u d = some v → ¬ bad v) → ∀ d, (u d).isSome → ¬ bad (f u d)) :
    WOk bad { w with val := fun d => if w.below x d then f (w.view x) d else w.val d } := fun d => by
  dsimp only; split
  · rename_i h; exact hf _ (view_ok hw) d (by simp [World.view, h])
  · exact hw d

theorem apply_ok {w : World n α} (hw : WOk bad w) {tx : Tx n α} (h : tx.Pure bad) : WOk bad (w.apply tx) := by
  cases tx with
  | tree x f ops => exact ops_ok (write_ok hw h.1) h.2
  | single x f =>
    intro d; show ¬ bad (upd w.val x _ d)
    by_cases e : d = x
    · subst e; rw [upd_same]; exact h _ (hw d)
    · rw [upd_ne _ _ e]; exact hw d

section
variable {m m' : Mem n α} {g : Ghost n k} {w : World n α}

/-- A current packet has no `bad` value. -/
theorem latest_ok (hm : MemInv m g w) (hw : WOk bad w) {a} {q : Packet n α} (h : Latest m a q) (hq : q.missing = false) : q.Free bad :=
  fun l r e => by rw [hm.val (hm.get_latest h hq l r e)]; exact hw _

/-- When a commit in the middle succeeds, every packet at that place is a current one, also inside the children
inserted online. -/
theorem fits_now (hm : MemInv m g w) {x} {f : (Fin n → Option α) → Fin n → α} {old new : Packet n α} {ops R A} (hq : Latest m x old)
    (hf : old.missing = false) (hsh : Shape x (f (old.view x)) old new ops R A) (hA : Claims m g x A) (hw : WOk bad w)
    (hp : ∀ u, (∀ d v, u d = some v → ¬ bad v) → ∀ d, (u d).isSome → ¬ bad (f u d)) :
    ∃ W, WOk bad W ∧ Fits x old A (f (old.view x)) W := by
  classical
  have hpl := hm.places hq hf hsh.aoff hsh.aat hA
  have hinj := hm.place_inj hq hf hsh.aoff hsh.aat hA
  refine ⟨_, write_ok hw hp (x := x), fun l r h => ⟨by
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

/-! ## The packets left with released nodes -/

/-- A packet left with a node in `m'` was there in `m` already, or has no `bad` value. -/
def NoNew (bad : α → Prop) (m m' : Mem n α) : Prop := ∀ c p q, (m'.link c).content = .ref p (some q) → q.missing = false →
  (m.link c).content = .ref p (some q) ∨ q.Free bad

theorem NoNew.refl : NoNew bad m m := fun _ _ _ h _ => .inl h
theorem NoNew.set {a : Fin n} {x : Content n α} (h : ∀ p q, x = .ref p (some q) → q.missing = false → (m.link a).content = .ref p (some q) ∨ q.Free bad) :
    NoNew bad m (m.set a x) := fun c p q h1 h2 => by
  by_cases e : c = a
  · subst e; rw [set_same] at h1; exact h p q h1 h2
  · rw [set_ne e] at h1; exact .inl h1
theorem NoNew.own {a : Fin n} {r : Packet n α} : NoNew bad m (m.set a (.own r)) := .set nofun

/-- If the child to insert still has a packet left in the parent to be, that has no `bad` value. -/
def JobOk (bad : α → Prop) (m : Mem n α) (tx : Tx n α) (j : Job n α) : Prop :=
  (∀ s, j.old.slot j.path j.c ≠ .pkt s) → ∀ q, (m.link j.c).content = .ref (dest tx.node j.path) (some q) → q.missing = false → q.Free bad

theorem JobOk.mono {tx : Tx n α} {j} (h : JobOk bad m tx j) (hn : NoNew bad m m') : JobOk bad m' tx j := fun h1 q h2 h3 =>
  (hn _ _ _ h2 h3).elim (fun h2 => h h1 q h2 h3) id

def GoalOk (bad : α → Prop) : Goal n α → Prop
  | .attach _ _ q => q.Free bad
  | _ => True
def OutOk (bad : α → Prop) (m : Mem n α) (tx : Tx n α) : Caller n α → Prop
  | .snapshot => True
  | .online j => JobOk bad m tx j
  | .bundle _ outer => OutOk bad m tx outer
def WhyOk (bad : α → Prop) (m : Mem n α) : Why n α → Prop
  | .commit _ _ _ goal => GoalOk bad goal
  | .online tx j => JobOk bad m tx j
  | .collect tx outer _ _ _ => OutOk bad m tx outer
  | _ => True
/-- About the thread that makes `bad` values. -/
def Mine (bad : α → Prop) (m : Mem n α) : Pc n α → Prop
  | .enter tx outer _ _ | .collect tx outer _ | .phase3 tx outer _ | .disturbed tx _ outer => OutOk bad m tx outer
  | .gather tx j => JobOk bad m tx j
  | .commit _ _ _ goal => GoalOk bad goal
  | .attach _ _ _ q => q.Free bad
  | .climb why _ | .check why _ _ _ | .unbundle why _ _ => WhyOk bad m why
  | _ => True
/-- About the other threads. -/
def Other (bad : α → Prop) (pc : Pc n α) : Prop :=
  (∀ tx, pc.tx = some tx → tx.Pure bad) ∧ ∀ tx old u, pc = .unload tx old u → u.keep.Free bad

theorem OutOk.mono {tx : Tx n α} (hn : NoNew bad m m') {o : Caller n α} (h : OutOk bad m tx o) : OutOk bad m' tx o := by
  induction o with
  | snapshot => trivial
  | online j => exact JobOk.mono h hn
  | bundle F o ih => exact ih h
theorem WhyOk.mono (hn : NoNew bad m m') {why : Why n α} (h : WhyOk bad m why) : WhyOk bad m' why := by
  cases why <;> first | exact h | exact JobOk.mono h hn | exact OutOk.mono hn h
theorem Mine.mono (hn : NoNew bad m m') {pc : Pc n α} (h : Mine bad m pc) : Mine bad m' pc := by
  cases pc <;> first | exact h | exact JobOk.mono h hn | exact OutOk.mono hn h | exact WhyOk.mono hn h

theorem mine_giveUp {tx : Tx n α} {o : Caller n α} (h : OutOk bad m tx o) : Mine bad m (giveUp tx o) := by cases o <;> exact h
theorem mine_again {why : Why n α} (h : WhyOk bad m why) : Mine bad m why.again := by cases why <;> exact h
theorem mine_gathered {tx : Tx n α} {j w q} (h : JobOk bad m tx j) (hq : q.missing = false → q.Free bad) : Mine bad m (gathered tx j w q) := by
  unfold gathered; split
  · exact h
  · rename_i h'; exact hq (by simpa using h')

variable [DecidableEq α]

theorem mine_edit {tx : Tx n α} {old : Packet n α} : ∀ {ops new}, Mine bad m (edit tx old new ops) := by
  intro ops
  induction ops with
  | nil => intro _; trivial
  | cons op ops ih =>
    intro new
    obtain ⟨path, act⟩ := op
    cases act <;> rw [edit] <;> (repeat' split) <;> first | exact ih | trivial
theorem mine_begin {tx : Tx n α} {q : Packet n α} : Mine bad m (begin tx q).1 := by
  cases tx <;> first | exact mine_edit | trivial
theorem mine_bundled {tx : Tx n α} {o : Caller n α} {x w q} (h : OutOk bad m tx o) (hq : (∃ j, o = .online j) → q.Free bad) :
    Mine bad m (bundled tx o x w q).1 := by
  cases o with
  | snapshot => exact mine_begin
  | online j => exact hq ⟨j, rfl⟩
  | bundle F o => exact h

omit [DecidableEq α] in
theorem slot_renew {q : Packet n α} {i path c} : (q.renew i []).slot path c = q.slot path c := by
  cases q; cases path <;> rfl

omit [DecidableEq α] in
/-- The commit has succeeded. -/
theorem mine_committed (hm : MemInv m g w) (hw : WOk bad w) {x f total} {old next : Packet n α} {goal} (hc : CommitInv m g (.tree x f total) old next goal)
    (hq : Latest m x old) (h : GoalOk bad goal) :
    Mine bad (committed m (.tree x f total) x next goal).1 (committed m (.tree x f total) x next goal).2.1 := by
  cases goal with
  | done => trivial
  | unload u => trivial
  | raise => trivial
  | attach j w' q => exact h
  | online j =>
    obtain ⟨hs, rfl, rfl, _, ⟨done, R, A, _, hsh, _, hcl, _, hon⟩, _⟩ := hc
    intro h1 q h2 h3
    have hcx : j.c ≠ x := fun e => by
      have h2 : ((m.set x (.own (j.old.renew m.next []))).link j.c).content = _ := h2
      rw [e, set_same] at h2; cases h2
    have h2 : (m.link j.c).content = .ref (dest x j.path) (some q) := by rw [← set_ne hcx]; exact h2
    obtain ⟨r, h4, h5⟩ := hsh.onl _ _ hon
    refine latest_ok hm hw (.kept h2 (hm.places hq hs.1 hsh.aoff hsh.aat (hcl.now hq) _ _ h4).1 fun s h6 => ?_) h3
    rcases h5 with h5 | h5
    · exact h5 s h6
    · exact h1 s (by show (j.old.renew m.next []).slot _ _ = _; rw [slot_renew, Packet.slot, h5]; exact h6)

omit [DecidableEq α] in
/-- The packet to leave with the child released. -/
theorem other_committed (hm : MemInv m g w) (hw : WOk bad w) {x f total} {old next : Packet n α} {goal} (hc : CommitInv m g (.tree x f total) old next goal)
    (hq : Latest m x old) (h : (Tx.tree x f total).Pure bad) :
    ∀ tx old' u, (committed m (.tree x f total) x next goal).2.1 = .unload tx old' u → u.keep.Free bad := by
  cases goal with
  | unload u =>
    intro _ _ _ e; cases e
    obtain ⟨hs, rfl, _, _, done, R, A, ht, hsh, _, hcl, _⟩ := hc
    obtain ⟨W, h1, h2⟩ := fits_now hm hq hs.1 hsh (hcl.now hq) hw h.1
    intro l r hr
    rw [((hsh.world W h2).1 (u.path ++ u.c :: l) r (.inr ⟨_, _, _, l, .head _, rfl, hr⟩)).1]
    exact ops_ok h1 (fun op h' => h.2 op (by rw [ht]; exact List.mem_append_left _ h')) _
  | _ => intro _ _ _ e; cases e

theorem step_mem {t : Fin k} (hm : MemInv m g w) (hw : WOk bad w) {pc pc' : Pc n α} {ch e} (hp : PcInv t m g pc)
    (hu : ∀ tx old u, pc = .unload tx old u → u.keep.Free bad) (h : step m pc ch = some (m', pc', e)) : NoNew bad m m' := by
  have hcom : ∀ {tx x next goal}, some (committed m tx x next goal) = some (m', pc', e) → NoNew bad m m' := by
    intro tx x next goal h
    cases goal <;> cases h <;> exact .own
  cases pc with
  | attach tx j w' q =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> try exact .refl
    rename_i hl _ _ _
    obtain ⟨_, _, ⟨_, _, h1⟩, _⟩ := hp
    refine .set fun p q' e hq => ?_
    cases e
    rw [hl]
    rcases h1 with ⟨h1, _⟩ | h1
    · exact .inr (latest_ok hm hw (.own (by rw [hl]; exact h1)) hq)
    · exact .inl h1
  | unload tx old u =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> try exact .refl
    exact .set fun p q' e _ => by cases e; exact .inr (hu _ _ _ rfl)
  | phase3 tx outer F =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .refl | exact .own | skip
    · exact .set fun p q' e _ => .inl e
    · exact .set fun p q' e _ => by cases e
  | commit tx old next goal =>
    cases tx <;> cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | exact hcom h | (cases h; first | exact .refl | exact .own)
  | unbundle why es me =>
    cases es <;> cases why <;> cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | exact hcom h | (cases h; done) | (cases h; first | exact .refl | exact .own)
  | _ =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .refl | exact .own

theorem mine_arrive {why : Why n α} {es} {me : Level n α} (h : WhyOk bad m why) : Mine bad m (arrive why es me).1 := by
  unfold arrive
  cases why <;> simp only <;> (repeat' split) <;> first | exact mine_begin | exact h | trivial

theorem whyOk_follow {why why' : Why n α} {e : Entry n α} {w'} (h : WhyOk bad m why) (hf : why.follow e w' = some why') : WhyOk bad m why' := by
  cases why with
  | collect tx outer F c =>
    simp only [Why.follow] at hf
    split at hf
    · split at hf <;> cases hf; exact h
    · cases hf; exact h
  | _ => cases hf; exact h

omit [DecidableEq α] in
theorem settled_ok (hm : MemInv m g w) (hw : WOk bad w) {a} {q : Packet n α} (h : Latest m a q) (hs : Settled m g a q) : q.Free bad := by
  have : ∀ {l r a} {q : Packet n α}, Latest m a q → Settled m g a q → q.get l = some r → ¬ bad r.val := by
    intro l
    induction l with
    | nil => intro r a q h _ e; simp at e; subst e; rw [hm.val h]; exact hw _
    | cons c l ih =>
      intro r a q h hs e
      obtain ⟨s, h2, h3⟩ := get_cons_some e
      obtain ⟨⟨keep, h4⟩, _⟩ := hs c s h2
      have h5 : Latest m c s := .inside h4 h h2
      exact ih h5 (hm.settled _ _ h5 (.inr ⟨_, _, h4⟩)) h3
  exact fun l r e => this h hs e

omit [DecidableEq α] in
/-- The child to insert was bundled by this thread itself. -/
theorem fresh_ok {t : Fin k} {m0 : Mem n α} {g0 : Ghost n k} (hm : MemInv m g w) (hw : WOk bad w) {tx : Tx n α} {j : Job n α} {x} {q : Packet n α}
    (hx : x = j.c) (hj : JobInv m0 g0 tx j) (hp : PcInv t m g (.commit tx j.old j.old (.attach j (m.link x) q))) (hc : (m.link x).content = .own q) :
    q.Free bad := by
  subst hx
  cases tx with
  | single x f => exact hj.elim
  | tree x f total =>
    obtain ⟨_, _, h1⟩ := hp.2.2.2.2.2
    rcases h1 with ⟨h1, h2⟩ | h1
    · exact settled_ok hm hw (.own h1) (h2 rfl)
    · rw [hc] at h1; cases h1

/-- A step of the thread that makes `bad` values. -/
theorem step_mine {t : Fin k} {g' : Ghost n k} {w' : World n α} (hm : MemInv m g w) (hw : WOk bad w) (hm' : MemInv m' g' w') (hw' : WOk bad w')
    {pc pc' : Pc n α} {ch e} (hp : PcInv t m g pc) (hp' : PcInv t m' g' pc') (hi : Mine bad m pc)
    (hn : (∀ tx old u, pc ≠ .unload tx old u) → NoNew bad m m') (h : step m pc ch = some (m', pc', e)) : Mine bad m' pc' := by
  have here : ∀ {a} {q : Packet n α}, (m.link a).content = .own q → q.missing = false → q.Free bad := fun h => latest_ok hm hw (.own h)
  have here' : ∀ {a} {q : Packet n α}, (m'.link a).content = .own q → q.missing = false → q.Free bad := fun h => latest_ok hm' hw' (.own h)
  cases pc with
  | unload tx old u =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> first | exact mine_edit | trivial
  | idle | crashed | attach tx j w' q | release tx old new path c keep ops =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> first | exact mine_edit | trivial
  | snapshot tx =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> first | exact mine_begin | trivial
  | enter tx outer x w' =>
    have hn' := hn nofun
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact OutOk.mono hn' hi | exact mine_giveUp hi | skip
    rename_i hl hmi
    exact mine_bundled hi fun _ => here (a := x) (by rw [hl]) (by simpa using hmi)
  | collect tx outer F =>
    have hn' := hn nofun
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact OutOk.mono hn' hi | exact mine_giveUp hi
  | disturbed tx F outer =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact hi | exact mine_giveUp hi
  | phase3 tx outer F =>
    have hn' := hn nofun
    have hj : ∀ j, outer = .online j → F.node = j.c := fun j e => by subst e; exact hp.2.1.1
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact OutOk.mono hn' hi | exact mine_giveUp hi | skip
    all_goals
      refine mine_bundled (OutOk.mono hn' hi) ?_
      rintro ⟨j, rfl⟩
      exact fresh_ok hm' hw' (x := F.node) (hj j rfl) hp.2.1.2.1 hp' (by rw [set_same])
  | gather tx j =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact mine_edit | trivial | exact hi | skip
    · rename_i hq _
      exact mine_gathered hi (here hq)
    · rename_i hno hpe _ _ hq _
      exact mine_gathered hi fun h => hi (fun s h' => hno s h') _ (by rw [← hpe]; exact hq) h
  | commit tx old next goal =>
    have hcl : ∀ {l}, Mine bad m (.climb (.commit tx old next goal) l) := hi
    cases tx with
    | single x f =>
      cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
        first | exact hcl | trivial
    | tree x f total =>
      have hc : CommitInv m g (.tree x f total) old next goal := hp
      cases ch <;> try (cases goal <;> simp only [step, reduceCtorEq] at h <;> cases h <;> first | exact mine_edit | trivial)
      simp only [step] at h
      split at h
      · rename_i q hq
        split at h
        · rename_i he
          have := mine_committed hm hw hc (.own (by rw [hq, he])) hi
          rw [Option.some.inj h] at this; exact this
        · cases h; trivial
      · cases h; exact hcl
  | climb why path =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact hi | exact mine_again hi
  | check why up es todo =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact hi | exact mine_again hi | exact mine_arrive hi | trivial
  | unbundle why es me =>
    have hn' := hn nofun
    have hi' : WhyOk bad m' why := WhyOk.mono hn' hi
    cases es with
    | cons e' es =>
      cases ch <;> simp only [step, reduceCtorEq] at h
      · split at h
        · split at h
          · rename_i hf; cases h; exact whyOk_follow hi' hf
          · cases h; exact mine_again hi'
        · cases h
      all_goals (cases why <;> (try simp only [step, reduceCtorEq] at h) <;> (repeat' split at h) <;> cases h <;> first | exact mine_again hi | exact hi | trivial)
    | nil =>
      cases ch <;> simp only [step, reduceCtorEq] at h
      · split at h
        · rename_i hl
          obtain ⟨hw1, hnd, _, _, ht, harr⟩ := hp
          obtain ⟨h4, _⟩ := ht.2 hl
          cases why with
          | snapshot tx => cases h
          | promote tx => cases h; trivial
          | commit tx old next goal =>
            cases tx with
            | tree x f ops =>
              have hnd : me.node = x := hnd
              have harr : me.pkt = old := harr
              rw [hnd, harr] at h4
              have := mine_committed hm hw hw1 h4 hi
              simp only [hnd] at h
              rw [Option.some.inj h] at this; exact this
            | single x f => cases h; exact hi
          | online tx j =>
            cases h
            exact mine_gathered hi' (here' (a := me.node) (by rw [set_same]))
          | collect tx outer F c w' =>
            cases h
            split <;> exact hi'
        · cases h
      all_goals (cases why <;> (try simp only [step, reduceCtorEq] at h) <;> (repeat' split at h) <;> cases h <;> first | exact mine_again hi | exact hi | trivial)

def NoUnload (pc : Pc n α) : Prop := ∀ tx old u, pc ≠ .unload tx old u
theorem nu_edit {tx : Tx n α} {old : Packet n α} : ∀ {ops new}, NoUnload (edit tx old new ops) := by
  intro ops
  induction ops with
  | nil => intro _ _ _ _; nofun
  | cons op ops ih =>
    intro new
    obtain ⟨path, act⟩ := op
    cases act <;> rw [edit] <;> (repeat' split) <;> first | exact ih | exact fun _ _ _ => nofun
theorem nu_begin {tx : Tx n α} {q : Packet n α} : NoUnload (begin tx q).1 := by
  cases tx <;> first | exact nu_edit | exact fun _ _ _ => nofun
theorem nu_bundled {tx : Tx n α} {o : Caller n α} {x w q} : NoUnload (bundled tx o x w q).1 := by
  cases o <;> first | exact nu_begin | exact fun _ _ _ => nofun
theorem nu_arrive {why : Why n α} {es} {me : Level n α} : NoUnload (arrive why es me).1 := by
  unfold arrive
  cases why <;> simp only <;> (repeat' split) <;> first | exact nu_begin | exact fun _ _ _ => nofun
omit [DecidableEq α] in
theorem nu_again {why : Why n α} : NoUnload why.again := by cases why <;> exact fun _ _ _ => nofun
omit [DecidableEq α] in
theorem nu_giveUp {tx : Tx n α} {o : Caller n α} : NoUnload (giveUp tx o) := by cases o <;> exact fun _ _ _ => nofun
omit [DecidableEq α] in
theorem nu_gathered {tx : Tx n α} {j w q} : NoUnload (gathered tx j w q) := by unfold gathered; split <;> exact fun _ _ _ => nofun

/-- A step of another thread. -/
theorem step_other {t : Fin k} (hm : MemInv m g w) (hw : WOk bad w) {pc pc' : Pc n α} {ch e} (hp : PcInv t m g pc) (hi : Other bad pc)
    (hs : ∀ tx, e = .start tx → tx.Pure bad) (h : step m pc ch = some (m', pc', e)) : Other bad pc' := by
  refine ⟨fun tx h1 => ?_, ?_⟩
  · rcases step_tx h with ⟨tx', h2, h3⟩ | ⟨tx', h2, h3, _⟩
    · rw [h3] at h1; cases h1; exact hs _ h2
    · rcases h3 with h3 | h3 <;> rw [h3] at h1 <;> cases h1; exact hi.1 _ h2
  · have nu : NoUnload pc' → ∀ tx old u, pc' = .unload tx old u → u.keep.Free bad := fun h1 tx old u h2 => absurd h2 (h1 tx old u)
    cases pc with
    | commit tx old next goal =>
      cases tx with
      | single x f =>
        refine nu ?_
        cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> exact fun _ _ _ => nofun
      | tree x f total =>
        have hc : CommitInv m g (.tree x f total) old next goal := hp
        cases ch <;> try (refine nu ?_; cases goal <;> simp only [step, reduceCtorEq] at h <;> cases h <;> first | exact nu_edit | exact fun _ _ _ => nofun)
        simp only [step] at h
        split at h
        · rename_i q hq
          split at h
          · rename_i he
            have := other_committed hm hw hc (.own (by rw [hq, he])) (hi.1 _ rfl)
            rw [Option.some.inj h] at this; exact this
          · cases h; exact nu fun _ _ _ => nofun
        · cases h; exact nu fun _ _ _ => nofun
    | unbundle why es me =>
      cases es with
      | cons e' es =>
        refine nu ?_
        cases ch <;> cases why <;> (try simp only [step, reduceCtorEq] at h) <;> (repeat' split at h) <;> cases h <;>
          first | exact nu_again | exact fun _ _ _ => nofun
      | nil =>
        cases ch <;> simp only [step, reduceCtorEq] at h
        · split at h
          · rename_i hl
            obtain ⟨hw1, hnd, _, _, ht, harr⟩ := hp
            obtain ⟨h4, _⟩ := ht.2 hl
            cases why with
            | snapshot tx => cases h
            | promote tx => cases h; exact nu fun _ _ _ => nofun
            | commit tx old next goal =>
              cases tx with
              | tree x f ops =>
                have hnd : me.node = x := hnd
                have harr : me.pkt = old := harr
                rw [hnd, harr] at h4
                have := other_committed hm hw hw1 h4 (hi.1 _ rfl)
                simp only [hnd] at h
                rw [Option.some.inj h] at this; exact this
              | single x f => cases h; exact nu fun _ _ _ => nofun
            | online tx j => cases h; exact nu nu_gathered
            | collect tx outer F c w' => cases h; refine nu ?_; split <;> exact fun _ _ _ => nofun
          · cases h
        all_goals (cases why <;> (try simp only [step, reduceCtorEq] at h) <;> (repeat' split at h) <;> cases h <;> refine nu ?_ <;> first | exact nu_again | exact fun _ _ _ => nofun)
    | _ =>
      refine nu ?_
      cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
        first | exact nu_edit | exact nu_begin | exact nu_bundled | exact nu_arrive | exact nu_again | exact nu_giveUp | exact nu_gathered | exact fun _ _ _ => nofun
end

/-! ## The whole run -/

variable [DecidableEq α] {v : Fin n → α} {K : Fin n → Fin n → Bool}

/-- Before `t0` starts the transaction in question. -/
theorem before {es : List (Fin k × Event n α)} {s : State n k α} (h : Run v K es s) (hv : ∀ a, ¬ bad (v a))
    (hc : ∀ τ tx, (τ, .start tx) ∈ es → tx.Pure bad) : WOk bad (replay ⟨v, K⟩ es) ∧ ∀ t, Other bad (s.pc t) := by
  induction h with
  | init => exact ⟨hv, fun t => ⟨nofun, nofun⟩⟩
  | @step es s t e s' hr hs ih =>
    obtain ⟨h1, h2⟩ := ih fun τ tx h => hc τ tx (.tail _ h)
    obtain ⟨g, hm, hp⟩ := run_inv hr
    obtain ⟨ch, pc', h, hpc⟩ := hs
    refine ⟨?_, fun τ => ?_⟩
    · rw [replay_after]
      cases e with
      | commit tx =>
        rcases step_tx h with ⟨_, h3, _⟩ | ⟨tx', h3, _, _, h4⟩
        · cases h3
        · cases (h4 tx rfl).1; exact apply_ok h1 ((h2 t).1 _ h3)
      | _ => exact h1
    · rw [hpc]
      by_cases e' : τ = t
      · subst e'; rw [upd_same]
        exact step_other hm h1 (hp τ) (h2 τ) (fun tx h => hc τ tx (h ▸ .head _)) h
      · rw [upd_ne _ _ e']; exact h2 τ

/-- After the start.  Holds until `t0` is done with it. -/
def During (bad : α → Prop) (t0 : Fin k) (w : World n α) (s : State n k α) : Prop :=
  WOk bad w ∧ Mine bad s.mem (s.pc t0) ∧ ∀ t, t ≠ t0 → Other bad (s.pc t)

/-- Only a thread that is doing nothing starts. -/
theorem start_step {m m' : Mem n α} {pc pc' : Pc n α} {ch e tx} (h : step m pc ch = some (m', pc', e)) (he : e = .start tx) :
    pc' = .snapshot tx := by
  have hcom : ∀ {tx' x next goal}, some (committed m tx' x next goal) = some (m', pc', e) → pc' = .snapshot tx := by
    intro tx' x next goal h; cases goal <;> cases h <;> cases he
  cases pc with
  | commit tx old next goal =>
    cases tx <;> cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | exact hcom h | (cases h; cases he)
  | unbundle why es me =>
    cases es <;> cases why <;> cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | exact hcom h | (cases h; done) | (cases h; cases he)
  | idle => cases ch <;> simp only [step, reduceCtorEq] at h; cases h; cases he; rfl
  | _ =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | cases he | exact absurd he (tx_bundled.2.1 _) | exact absurd he (tx_arrive.2.1 _)

theorem during {t0 : Fin k} {tx : Tx n α} {before : List (Fin k × Event n α)} (hv : ∀ a, ¬ bad (v a)) :
    ∀ {after : List (Fin k × Event n α)} {s : State n k α}, Run v K (after ++ (t0, .start tx) :: before) s →
    (∀ τ tx', (τ, .start tx') ∈ after ++ before → tx'.Pure bad) → (∀ tx', (t0, .start tx') ∉ after) →
    (s.pc t0).tx = none ∨ During bad t0 (replay ⟨v, K⟩ (after ++ (t0, .start tx) :: before)) s := by
  intro after
  induction after with
  | nil =>
    intro s h hc _
    obtain ⟨m', pcs⟩ := s
    cases h with
    | step hr hs =>
      obtain ⟨h1, h2⟩ := Own.before hr hv hc
      obtain ⟨ch, pc', h, hpc⟩ := hs
      have hpc : pcs = _ := hpc
      subst hpc
      refine .inr ⟨h1, ?_, fun t ht => by dsimp only; rw [upd_ne _ _ ht]; exact h2 t⟩
      dsimp only; rw [upd_same, start_step h rfl]; trivial
  | cons a after ih =>
    intro s h hc hn
    obtain ⟨τ, e⟩ := a
    obtain ⟨m', pcs⟩ := s
    cases h with
    | @step _ s0 _ _ _ hr hs =>
      obtain ⟨ch, pc', h, hpc⟩ := hs
      have hpc : pcs = _ := hpc
      subst hpc
      have h0 := ih hr (fun τ tx' h => hc τ tx' (.tail _ h)) (fun tx' h => hn tx' (.tail _ h))
      obtain ⟨g, hm, hp⟩ := run_inv hr
      have hmv := step_tx h
      dsimp only
      by_cases e' : τ = t0
      · subst e'
        rw [upd_same]
        have hs : ∀ tx', e ≠ .start tx' := fun tx' h => hn tx' (h ▸ .head _)
        rcases hmv with ⟨tx', h1, _⟩ | ⟨tx1, h1, _, _, h2⟩
        · exact absurd h1 (hs tx')
        rcases h0 with h0 | ⟨h3, h4, h5⟩
        · rw [h1] at h0; cases h0
        obtain ⟨g', hm', hp', _⟩ := step_ok hm (hp τ) ch _ _ _ h
        by_cases hcm : ∃ tx', e = .commit tx'
        · obtain ⟨tx', he⟩ := hcm; exact .inl (h2 tx' he).2
        · have hw : ∀ w : World n α, w.after e = w := fun w => by cases e <;> first | rfl | exact absurd ⟨_, rfl⟩ hcm
          rw [hw] at hm'
          refine .inr ⟨?_, ?_, fun t ht => ?_⟩
          · show WOk bad (replay _ ((τ, e) :: _)); rw [replay_after, hw]; exact h3
          · dsimp only; rw [upd_same]
            exact step_mine hm h3 hm' h3 (hp τ) hp' h4 (fun h' => step_mem hm h3 (hp τ) (fun tx old u h => absurd h (h' tx old u)) h) h
          · dsimp only; rw [upd_ne _ _ ht]; exact h5 t ht
      · rw [upd_ne _ _ (Ne.symm e')]
        rcases h0 with h0 | ⟨h3, h4, h5⟩
        · exact .inl h0
        refine .inr ⟨?_, ?_, fun t ht => ?_⟩
        · show WOk bad (replay _ ((τ, e) :: _)); rw [replay_after]
          cases e with
          | commit tx' =>
            rcases hmv with ⟨_, h1, _⟩ | ⟨tx1, h1, _, _, h2⟩
            · cases h1
            · cases (h2 tx' rfl).1; exact apply_ok h3 ((h5 τ e').1 _ h1)
          | _ => exact h3
        · dsimp only; rw [upd_ne _ _ (Ne.symm e')]
          exact h4.mono (step_mem hm h3 (hp τ) (h5 τ e').2 h)
        · dsimp only
          by_cases e2 : t = τ
          · subst e2; rw [upd_same]
            exact step_other hm h3 (hp t) (h5 t ht) (fun tx' h => hc t tx' (h ▸ .head _)) h
          · rw [upd_ne _ _ e2]; exact h5 t ht
end Own

variable [DecidableEq α] {v : Fin n → α} {K : Fin n → Fin n → Bool}

/-- **Theorem 18 (among the children collected, no value is one that this transaction has written).**  Thread `t` has
started its present transaction `tx` (in `after` it does not start another), and has come to where it puts the packet
`q` collected for the child into its own packet (`attach`).  If neither the values at the beginning nor those that any
other transaction writes are `bad`, no value in `q` is `bad`.  `tx` itself may write `bad` values.  The other
transactions include those that never commit, and those that `t` has failed with before. -/
theorem gathered_free {bad : α → Prop} {after before : List (Fin k × Event n α)} {t : Fin k} {tx tx' : Tx n α} {s : State n k α} {j w q}
    (h : Run v K (after ++ (t, .start tx) :: before) s) (hlast : ∀ tx', (t, .start tx') ∉ after)
    (hv : ∀ a, ¬ bad (v a)) (hpure : ∀ τ tx', (τ, .start tx') ∈ after ++ before → tx'.Pure bad)
    (hpc : s.pc t = .attach tx' j w q) : q.Free bad := by
  rcases Own.during hv h hpure hlast with h1 | ⟨_, h1, _⟩
  · rw [hpc] at h1; cases h1
  · rw [hpc] at h1; exact h1

end KameDag

#print axioms KameDag.gathered_free
