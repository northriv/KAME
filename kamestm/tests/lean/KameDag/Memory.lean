import KameDag.Shape
/-!
Proof (3): shared memory.  No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

/-! ## No packet contains itself -/

theorem get_ne_self (q : Packet n α) : ∀ c l, q.get (c :: l) ≠ some q := by
  refine Packet.rec (motive_1 := fun q => ∀ c l, q.get (c :: l) ≠ some q)
    (motive_2 := fun s => ∀ q, s = .pkt q → ∀ c l, q.get (c :: l) ≠ some q) ?_ ?_ ?_ ?_ q
  · intro v m t f ih c l h
    obtain ⟨s, h1, h2⟩ := get_cons_some h
    have h3 : s.get (l ++ [c]) = some s := get_snoc h2 h1
    cases l with
    | nil => exact ih c s h1 c [] h3
    | cons d l => exact ih c s h1 d (l ++ [c]) h3
  · intro q h; cases h
  · intro q h; cases h
  · intro q ih q' h; cases h; exact ih

theorem snoc_ne_self {q : Packet n α} {l c} : q.get (l ++ [c]) ≠ some q := by
  cases l with
  | nil => exact get_ne_self q c []
  | cons d l => exact get_ne_self q d (l ++ [c])

theorem get_snoc_some {q r : Packet n α} {l c} (h : q.get (l ++ [c]) = some r) :
    ∃ r0, q.get l = some r0 ∧ r0.sub c = .pkt r := by
  rw [get_append] at h
  cases h0 : q.get l with
  | none => rw [h0] at h; cases h
  | some r0 =>
    rw [h0] at h
    obtain ⟨s, h1, h2⟩ := get_cons_some (show r0.get (c :: []) = some r from h)
    simp at h2; exact ⟨r0, rfl, h2 ▸ h1⟩

/-! ## The current packet -/

section
variable {m : Mem n α}

theorem Latest.det {a : Fin n} {q q' : Packet n α} (h : Latest m a q) (h' : Latest m a q') : q = q' := by
  induction h generalizing q' with
  | own h =>
    cases h' with
    | own h' => rw [h] at h'; cases h'; rfl
    | inside h' => rw [h] at h'; cases h'
    | kept h' => rw [h] at h'; cases h'
  | inside h _ hs ih =>
    cases h' with
    | own h' => rw [h] at h'; cases h'
    | inside h' hp hs' => rw [h] at h'; cases h'; cases ih hp; rw [hs] at hs'; cases hs'; rfl
    | kept h' hp hs' => rw [h] at h'; cases h'; cases ih hp; exact absurd hs (hs' _)
  | kept h _ hs ih =>
    cases h' with
    | own h' => rw [h] at h'; cases h'
    | inside h' hp hs' => rw [h] at h'; cases h'; cases ih hp; exact absurd hs' (hs _)
    | kept h' hp hs' => rw [h] at h'; cases h'; rfl

/-- No node is in itself. -/
theorem Latest.ne_self {a : Fin n} {q : Packet n α} (h : Latest m a q) : ∀ keep, (m.link a).content ≠ .ref a keep := by
  induction h with
  | own h => intro keep h'; rw [h] at h'; cases h'
  | inside h _ _ ih =>
    intro keep h'
    have e := (Content.ref.inj (h.symm.trans h')).1
    rw [e] at ih; exact ih _ h'
  | kept h _ _ ih =>
    intro keep h'
    have e := (Content.ref.inj (h.symm.trans h')).1
    rw [e] at ih; exact ih _ h'

/-- If all wrappers hold the same, the current packets are the same. -/
theorem Latest.of_content {m' : Mem n α} (he : ∀ b, (m'.link b).content = (m.link b).content) {a : Fin n} {q : Packet n α}
    (h : Latest m a q) : Latest m' a q := by
  induction h with
  | own h => exact .own ((he _).trans h)
  | inside h _ hs ih => exact .inside ((he _).trans h) ih hs
  | kept h _ hs ih => exact .kept ((he _).trans h) ih hs

theorem Latest.of_own {a : Fin n} {q r : Packet n α} (h : Latest m a q) (e : (m.link a).content = .own r) :
    q = r := h.det (.own e)

/-- If the parent's packet is `r`, the packet of a `ref` node is the one in `r` or the one left with it. -/
theorem Latest.of_ref {a p : Fin n} {keep} {q r : Packet n α} (h : Latest m a q)
    (e : (m.link a).content = .ref p keep) (hp : Latest m p r) :
    r.sub a = .pkt q ∨ ((∀ s, r.sub a ≠ .pkt s) ∧ keep = some q) := by
  cases h with
  | own h => rw [e] at h; cases h
  | inside h hp' hs => rw [e] at h; cases h; cases hp.det hp'; exact .inl hs
  | kept h hp' hs => rw [e] at h; cases h; cases hp.det hp'; exact .inr ⟨hs, rfl⟩

theorem Latest.parent {a p : Fin n} {keep} {q : Packet n α} (h : Latest m a q)
    (e : (m.link a).content = .ref p keep) : ∃ r, Latest m p r := by
  cases h with
  | own h => rw [e] at h; cases h
  | inside h hp' _ => rw [e] at h; cases h; exact ⟨_, hp'⟩
  | kept h hp' _ => rw [e] at h; cases h; exact ⟨_, hp'⟩

theorem Latest.wf {a : Fin n} {q : Packet n α} (hw : ∀ a q, (m.link a).content.packet = some q → WF a q)
    (h : Latest m a q) : WF a q := by
  induction h with
  | own h => exact hw _ _ (by rw [h]; rfl)
  | inside _ _ hs ih => exact ih.sub hs
  | kept h _ _ _ => exact hw _ _ (by rw [h]; rfl)

/-- How many parents up a node with its own packet is. -/
inductive Depth (m : Mem n α) : Fin n → Nat → Prop where
  | own {a q} : (m.link a).content = .own q → Depth m a 0
  | up {a p keep d} : (m.link a).content = .ref p keep → Depth m p d → Depth m a (d + 1)

theorem Depth.det {a d d'} (h : Depth m a d) (h' : Depth m a d') : d = d' := by
  induction h generalizing d' with
  | own h => cases h' with
    | own => rfl
    | up h' => rw [h] at h'; cases h'
  | up h _ ih => cases h' with
    | own h' => rw [h] at h'; cases h'
    | up h' hp => rw [h] at h'; cases h'; rw [ih hp]
theorem Latest.depth {a : Fin n} {q : Packet n α} (h : Latest m a q) : ∃ d, Depth m a d := by
  induction h with
  | own h => exact ⟨0, .own h⟩
  | inside h _ _ ih => obtain ⟨d, h1⟩ := ih; exact ⟨_, .up h h1⟩
  | kept h _ _ ih => obtain ⟨d, h1⟩ := ih; exact ⟨_, .up h h1⟩

/-- `y` is the node with its own packet that going up from `a` leads to. -/
inductive Top (m : Mem n α) : Fin n → Fin n → Prop where
  | own {a q} : (m.link a).content = .own q → Top m a a
  | up {a p keep y} : (m.link a).content = .ref p keep → Top m p y → Top m a y

theorem Top.det {a y y'} (h : Top m a y) (h' : Top m a y') : y = y' := by
  induction h generalizing y' with
  | own h => cases h' with
    | own => rfl
    | up h' => rw [h] at h'; cases h'
  | up h _ ih => cases h' with
    | own h' => rw [h] at h'; cases h'
    | up h' hp => rw [h] at h'; cases h'; exact ih hp
theorem Latest.top {a : Fin n} {q : Packet n α} (h : Latest m a q) : ∃ y, Top m a y := by
  induction h with
  | own h => exact ⟨_, .own h⟩
  | inside h _ _ ih => obtain ⟨d, h1⟩ := ih; exact ⟨_, .up h h1⟩
  | kept h _ _ ih => obtain ⟨d, h1⟩ := ih; exact ⟨_, .up h h1⟩

/-! ## A write at one place -/

variable {a : Fin n} {x : Content n α}
theorem set_same : (m.set a x).link a = ⟨m.next, x⟩ := upd_same _ _ _
theorem set_ne {b : Fin n} (h : b ≠ a) : (m.set a x).link b = m.link b := upd_ne _ _ h
theorem next_set : (m.set a x).next = m.next + 1 := rfl

/-- Gives `a` its own packet `q'`.  The others do not change if the slots of the children that point to `a` still
have their current packets. -/
theorem latest_own {q q' : Packet n α} (hq : Latest m a q)
    (hs : ∀ b keep, (m.link b).content = .ref a keep → q'.sub b = q.sub b ∨ ∃ s, Latest m b s ∧ q'.sub b = .pkt s)
    {d r} (h : Latest m d r) (hd : d ≠ a) : Latest (m.set a (.own q')) d r := by
  have ha : Latest (m.set a (.own q')) a q' := .own (by rw [set_same])
  induction h with
  | own h => exact .own (by rw [set_ne hd]; exact h)
  | @inside d p keep r0 r h hp hsub ih =>
    have h' : ((m.set a (.own q')).link d).content = .ref p keep := by rw [set_ne hd]; exact h
    by_cases e : p = a
    · subst e; cases hp.det hq
      rcases hs d keep h with e | ⟨s, h1, h2⟩
      · exact .inside h' ha (e.trans hsub)
      · cases h1.det (.inside h hp hsub); exact .inside h' ha h2
    · exact .inside h' (ih e) hsub
  | @kept d p r r0 h hp hsub ih =>
    have h' : ((m.set a (.own q')).link d).content = .ref p (some r) := by rw [set_ne hd]; exact h
    by_cases e : p = a
    · subst e; cases hp.det hq
      rcases hs d _ h with e | ⟨s, h1, h2⟩
      · exact .kept h' ha (fun s => e ▸ hsub s)
      · cases h1.det (.kept h hp hsub); exact .inside h' ha h2
    · exact .kept h' (ih e) hsub

/-- Makes the wrapper say that the packet is in the parent `p`, which has its own packet with that of `a` in it. -/
theorem latest_ref {q r : Packet n α} {p keep} (hq : Latest m a q) (hp : (m.link p).content = .own r) (hpa : p ≠ a)
    (hr : r.sub a = .pkt q) {d s} (h : Latest m d s) : Latest (m.set a (.ref p keep)) d s := by
  have ha : Latest (m.set a (.ref p keep)) a q :=
    .inside (by rw [set_same]) (.own (by rw [set_ne hpa]; exact hp)) hr
  by_cases hd : d = a
  · subst hd; cases h.det hq; exact ha
  · induction h with
    | own h => exact .own (by rw [set_ne hd]; exact h)
    | @inside d p' keep r0 r h hp hsub ih =>
      refine .inside (by rw [set_ne hd]; exact h) ?_ hsub
      by_cases e : p' = a
      · subst e; cases hp.det hq; exact ha
      · exact ih e
    | @kept d p' r r0 h hp hsub ih =>
      refine .kept (by rw [set_ne hd]; exact h) ?_ hsub
      by_cases e : p' = a
      · subst e; cases hp.det hq; exact ha
      · exact ih e

/-- The own packet `q` of `a` is attached to the parent `p`.  `a` is not above `p`. -/
theorem latest_attach {q r : Packet n α} {p y} (hq : (m.link a).content = .own q) (hp : Latest m p r)
    (hs : ∀ s, r.sub a = .pkt s → s = q) (ht : Top m p y) (hy : y ≠ a) {d s} (h : Latest m d s) :
    Latest (m.set a (.ref p (some q))) d s := by
  -- nothing changes above `p`
  have up : ∀ {d r y}, Latest m d r → Top m d y → y ≠ a → Latest (m.set a (.ref p (some q))) d r := by
    intro d r y h
    induction h with
    | @own d r h =>
      intro ht hy
      cases ht with
      | own => exact .own (by rw [set_ne hy]; exact h)
      | up h' => rw [h] at h'; cases h'
    | @inside d p' keep r0 r h _ hsub ih =>
      intro ht hy
      cases ht with
      | own h' => rw [h] at h'; cases h'
      | up h' ht =>
        rw [h] at h'; cases h'
        have hd : d ≠ a := fun e => by subst e; rw [h] at hq; cases hq
        exact .inside (by rw [set_ne hd]; exact h) (ih ht hy) hsub
    | @kept d p' r r0 h _ hsub ih =>
      intro ht hy
      cases ht with
      | own h' => rw [h] at h'; cases h'
      | up h' ht =>
        rw [h] at h'; cases h'
        have hd : d ≠ a := fun e => by subst e; rw [h] at hq; cases hq
        exact .kept (by rw [set_ne hd]; exact h) (ih ht hy) hsub
  have hp' := up hp ht hy
  have ha : Latest (m.set a (.ref p (some q))) a q := by
    by_cases h : ∃ s, r.sub a = .pkt s
    · obtain ⟨s, h⟩ := h; cases hs s h; exact .inside (by rw [set_same]) hp' h
    · exact .kept (by rw [set_same]) hp' fun s e => h ⟨s, e⟩
  induction h with
  | @own d r h =>
    by_cases hd : d = a
    · subst hd; rw [hq] at h; cases h; exact ha
    · exact .own (by rw [set_ne hd]; exact h)
  | @inside d p' keep r0 r h _ hsub ih =>
    have hd : d ≠ a := fun e => by subst e; rw [h] at hq; cases hq
    exact .inside (by rw [set_ne hd]; exact h) ih hsub
  | @kept d p' r r0 h _ hsub ih =>
    have hd : d ≠ a := fun e => by subst e; rw [h] at hq; cases hq
    exact .kept (by rw [set_ne hd]; exact h) ih hsub

/-- Changes the packet left with a node whose packet is in the parent. -/
theorem latest_keep {q r : Packet n α} {p k0 keep} (ha : (m.link a).content = .ref p k0) (hp : Latest m p r)
    (hr : r.sub a = .pkt q) {d s} (h : Latest m d s) : Latest (m.set a (.ref p keep)) d s := by
  induction h with
  | @own d s h =>
    have hd : d ≠ a := fun e => by subst e; rw [ha] at h; cases h
    exact .own (by rw [set_ne hd]; exact h)
  | @inside d p' keep r0 r h hp' hsub ih =>
    by_cases hd : d = a
    · subst hd; rw [ha] at h; cases h; exact .inside (by rw [set_same]) ih hsub
    · exact .inside (by rw [set_ne hd]; exact h) ih hsub
  | @kept d p' r r0 h hp' hsub ih =>
    by_cases hd : d = a
    · subst hd; rw [ha] at h; cases h; cases hp.det hp'; exact absurd hr (hsub _)
    · exact .kept (by rw [set_ne hd]; exact h) ih hsub
end

/-! ## Ghost variables, and the invariant of shared memory -/

/-- Variables for the proof only.
`opn a`: the number of the last write after which the slots of `a` may be older than the wrappers of the children
(Phase 2 of `bundle()`, and where `unbundle()` sets `missing`).  The slot of a child whose wrapper is newer than
that is up to date.
`oth t a`: the same, counting only the writes of threads other than `t`.
`born a`: the number at the last commit that succeeded anywhere; for a node with its own packet, only the commits
of `a` itself count.
`pend c`: the commit in the middle of `release()` is done for the present wrapper of `c`. -/
structure Ghost (n k : Nat) where
  opn : Fin n → Nat
  oth : Fin k → Fin n → Nat
  born : Fin n → Nat
  pend : Fin n → Bool

/-- Thread `t` wrote the wrapper with number `i` to `a`.  `o`: does this write count for `opn`? -/
def Ghost.write (g : Ghost n k) (t : Fin k) (a : Fin n) (i : Nat) (o : Bool) : Ghost n k where
  opn := fun b => if o = true ∧ b = a then i else g.opn b
  oth := fun τ b => if o = true ∧ b = a ∧ τ ≠ t then i else g.oth τ b
  born := g.born
  pend := fun c => if c = a then false else g.pend c

/-- The packet is in the parent. -/
def Inner (m : Mem n α) (p : Fin n) : Prop := ∃ p' keep, (m.link p).content = .ref p' keep

open Classical in
/-- A commit of `x` succeeds.  `z` is the child whose `release()` has just begun. -/
noncomputable def Ghost.commit (g : Ghost n k) (m : Mem n α) (x : Fin n) (z : Option (Fin n)) : Ghost n k where
  opn := g.opn
  oth := g.oth
  born := fun b => if b = x ∨ Inner m b then m.next else g.born b
  pend := fun c => if some c = z then true else if c = x then false else g.pend c

section
variable {g : Ghost n k} {t τ : Fin k} {a b c : Fin n} {i : Nat} {o : Bool}
theorem opn_ne (h : b ≠ a) : (g.write t a i o).opn b = g.opn b := by simp [Ghost.write, h]
theorem opn_off : (g.write t a i false).opn b = g.opn b := by simp [Ghost.write]
theorem opn_on : (g.write t a i true).opn a = i := by simp [Ghost.write]
theorem oth_ne (h : b ≠ a) : (g.write t a i o).oth τ b = g.oth τ b := by simp [Ghost.write, h]
theorem oth_off : (g.write t a i false).oth τ b = g.oth τ b := by simp [Ghost.write]
theorem oth_self : (g.write t a i o).oth t b = g.oth t b := by simp [Ghost.write]
theorem oth_new (h : τ ≠ t) : (g.write t a i true).oth τ a = i := by simp [Ghost.write, h]
theorem pend_ne (h : c ≠ a) : (g.write t a i o).pend c = g.pend c := by simp [Ghost.write, h]
theorem pend_same : (g.write t a i o).pend a = false := by simp [Ghost.write]
theorem born_commit {m : Mem n α} {x z} : (g.commit m x z).born b = m.next ∨ (g.commit m x z).born b = g.born b := by
  simp only [Ghost.commit]; split
  · exact .inl rfl
  · exact .inr rfl
theorem born_out {m : Mem n α} {x z} (h : ¬ (b = x ∨ Inner m b)) : (g.commit m x z).born b = g.born b := by
  simp only [Ghost.commit]; exact ite_eq_right h
theorem born_in {m : Mem n α} {x z} (h : b = x ∨ Inner m b) : (g.commit m x z).born b = m.next := by
  simp only [Ghost.commit]; exact ite_eq_left h
end

/-- `c` is in `p`, and was written after the slots of `p` were opened. -/
def Pinned (m : Mem n α) (g : Ghost n k) (c p : Fin n) : Prop :=
  (∃ keep, (m.link c).content = .ref p keep) ∧ g.opn p < (m.link c).id

/-- Every packet inside the packet `r` of `p` is up to date. -/
def Settled (m : Mem n α) (g : Ghost n k) (p : Fin n) (r : Packet n α) : Prop :=
  ∀ c s, r.sub c = .pkt s → Pinned m g c p

structure MemInv (m : Mem n α) (g : Ghost n k) (w : World n α) : Prop where
  old : ∀ a, (m.link a).id < m.next
  wf : ∀ a q, (m.link a).content.packet = some q → WF a q
  /-- Every node has a current packet, with the value and the children that `w` says. -/
  world : ∀ a, ∃ q, Latest m a q ∧ q.val = w.val a ∧ q.kid = w.kid a
  /-- If a node is complete, or is in its parent, the packets in its slots are up to date. -/
  settled : ∀ p r, Latest m p r → r.missing = false ∨ Inner m p → Settled m g p r
  opn : ∀ a, g.opn a ≤ (m.link a).id
  oth : ∀ t a, g.oth t a ≤ g.opn a
  born : ∀ a, g.born a ≤ m.next
  /-- If a child has its own packet and the one in the slot is old, the wrapper of the child is newer than the last
commit that had the parent in it. -/
  slot : ∀ p r c s q, Latest m p r → r.sub c = .pkt s → (m.link c).content = .own q → s = q ∨ g.born p ≤ (m.link c).id

section
variable {m : Mem n α} {g : Ghost n k} {w : World n α}

theorem MemInv.latest_wf (hm : MemInv m g w) {a q} (h : Latest m a q) : WF a q := h.wf hm.wf
theorem MemInv.val (hm : MemInv m g w) {a q} (h : Latest m a q) : q.val = w.val a := by
  obtain ⟨q', h1, h2, _⟩ := hm.world a; cases h.det h1; exact h2
theorem MemInv.kid (hm : MemInv m g w) {a q} (h : Latest m a q) : q.kid = w.kid a := by
  obtain ⟨q', h1, _, h2⟩ := hm.world a; cases h.det h1; exact h2

/-- Inside a complete packet, every packet is the current one, and the child is in the node just above. -/
theorem MemInv.inside (hm : MemInv m g w) {x} {q : Packet n α} (h : Latest m x q) (hf : q.missing = false) :
    ∀ l r, q.get l = some r → Latest m (dest x l) r ∧ (r.missing = false ∨ Inner m (dest x l)) := by
  intro l
  induction l using snoc_ind with
  | h0 => intro r h'; simp at h'; subst h'; exact ⟨h, .inl hf⟩
  | h1 l c ih =>
    intro r h'
    obtain ⟨r0, h1, h2⟩ := get_snoc_some h'
    obtain ⟨h3, h4⟩ := ih r0 h1
    obtain ⟨⟨keep, h5⟩, _⟩ := hm.settled _ _ h3 h4 c r h2
    rw [dest_snoc]; exact ⟨.inside h5 h3 h2, .inr ⟨_, _, h5⟩⟩
theorem MemInv.get_latest (hm : MemInv m g w) {x} {q : Packet n α} (h : Latest m x q) (hf : q.missing = false)
    (l r) (e : q.get l = some r) : Latest m (dest x l) r := (hm.inside h hf l r e).1
theorem MemInv.get_settled (hm : MemInv m g w) {x} {q : Packet n α} (h : Latest m x q) (hf : q.missing = false)
    (l r) (e : q.get l = some r) : Settled m g (dest x l) r :=
  hm.settled _ _ (hm.inside h hf l r e).1 (hm.inside h hf l r e).2

/-- The root does not appear again below. -/
theorem MemInv.not_root (hm : MemInv m g w) {x} {q r : Packet n α} (h : Latest m x q) (hf : q.missing = false) {l c}
    (hl : q.get (l ++ [c]) = some r) : c ≠ x := fun e => by
  have := hm.get_latest h hf _ _ hl
  rw [dest_snoc, e] at this
  cases h.det this; exact snoc_ne_self hl

theorem MemInv.once (hm : MemInv m g w) {x} {q : Packet n α} (h : Latest m x q) (hf : q.missing = false) : Once x q := by
  intro l
  induction l using snoc_ind with
  | h0 =>
    intro l' r r' _ h2 hd
    rcases List.eq_nil_or_concat l' with rfl | ⟨l', c, rfl⟩
    · rfl
    · rw [List.concat_eq_append] at *; rw [dest_snoc] at hd; exact absurd hd.symm (hm.not_root h hf h2)
  | h1 l c ih =>
    intro l' r r' h1 h2 hd
    rcases List.eq_nil_or_concat l' with rfl | ⟨l', c', rfl⟩
    · rw [dest_snoc] at hd; exact absurd hd (hm.not_root h hf h1)
    · rw [List.concat_eq_append] at *; rw [dest_snoc, dest_snoc] at hd; subst hd
      obtain ⟨r1, h3, h4⟩ := get_snoc_some h1
      obtain ⟨r2, h5, h6⟩ := get_snoc_some h2
      obtain ⟨⟨_, h7⟩, _⟩ := hm.get_settled h hf _ _ h3 c _ h4
      obtain ⟨⟨_, h8⟩, _⟩ := hm.get_settled h hf _ _ h5 c _ h6
      rw [h7] at h8
      rw [ih l' r1 r2 h3 h5 (Content.ref.inj h8).1]

/-- A complete packet has exactly the nodes that are below it in `w`. -/
theorem MemInv.below_iff (hm : MemInv m g w) {x} {q : Packet n α} (h : Latest m x q) (hf : q.missing = false) (d) :
    w.below x d ↔ ∃ l r, q.get l = some r ∧ dest x l = d := by
  constructor
  · rintro ⟨l, h1, rfl⟩
    induction l using snoc_ind with
    | h0 => exact ⟨[], q, by simp, rfl⟩
    | h1 l c ih =>
      have path : ∀ {l x}, w.path x (l ++ [c]) → w.path x l ∧ w.kid (dest x l) c = true := by
        intro l
        induction l with
        | nil => exact fun h => ⟨trivial, h.1⟩
        | cons a l ih => exact fun h => ⟨⟨h.1, (ih h.2).1⟩, (ih h.2).2⟩
      obtain ⟨h2, h3⟩ := path h1
      obtain ⟨l', r, h4, h5⟩ := ih h2
      rw [← h5, ← hm.kid (hm.get_latest h hf _ _ h4)] at h3
      rw [dest_snoc]
      by_cases hs : ∃ s, r.sub c = .pkt s
      · obtain ⟨s, hs⟩ := hs; exact ⟨l' ++ [c], s, get_snoc h4 hs, dest_snoc⟩
      · exact (hm.latest_wf h).gate hf l' r c h4 (slot_null h3 fun s e => hs ⟨s, e⟩)
  · rintro ⟨l, r, h1, h2⟩
    refine ⟨l, ?_, h2⟩
    clear h2 d
    have : ∀ {l x} {q : Packet n α}, Latest m x q → (q.missing = false ∨ Inner m x) → q.get l = some r → w.path x l := by
      intro l
      induction l with
      | nil => exact fun _ _ _ => trivial
      | cons c l ih =>
        intro x q h hf h1
        obtain ⟨s, h2, h3⟩ := get_cons_some h1
        obtain ⟨⟨_, h4⟩, _⟩ := hm.settled _ _ h hf c s h2
        exact ⟨hm.kid h ▸ kid_pkt h2, ih (.inside h4 h h2) (.inr ⟨_, _, h4⟩) h3⟩
    exact this h (.inl hf) h1

theorem MemInv.view (hm : MemInv m g w) {x} {q : Packet n α} (h : Latest m x q) (hf : q.missing = false) :
    q.view x = w.view x := by
  funext d
  unfold World.view Packet.view
  split
  · rename_i hb
    obtain ⟨l, r, h1, rfl⟩ := (hm.below_iff h hf d).mp hb
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (find_isSome (x := x) h1)
    obtain ⟨l', r', h3, h4, rfl⟩ := find_some q x hv
    rw [hv, hm.val (hm.get_latest h hf l' r' h3), h4]
  · rename_i hb
    cases hv : q.find d x with
    | none => rfl
    | some v =>
      obtain ⟨l, r, h1, h2, _⟩ := find_some q x hv
      exact absurd ((hm.below_iff h hf d).mpr ⟨l, r, h1, h2⟩) hb

/-! ## commit -/

/-- The packet of the root `x` goes from `old` to `new`.  `R`: the children released, `A`: those inserted online. -/
structure Swap (N : Nat) (old new : Packet n α) (R A : List (Item n α)) : Prop where
  src : ∀ l r', At new R l r' → ∃ r, At old A l r ∧ (r' = r ∨ r'.stamp = 0 ∨ r'.stamp = N) ∧
    (∀ c s, r.sub c = .pkt s → (∃ s', r'.sub c = .pkt s') ∨ ∃ k, (l, c, k) ∈ R) ∧
    (∀ c s', r'.sub c = .pkt s' → (∃ s, r.sub c = .pkt s) ∨ ∃ q, (l, c, q) ∈ A)
  keep : ∀ l r, At old A l r → ∃ r', At new R l r'
  roff : Off new R
  rat : ∀ l c k, (l, c, k) ∈ R → ∃ r', At new R l r'
  aoff : Off old A
  aat : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r

theorem Shape.toSwap {N x v0} {old new : Packet n α} {ops R A} (h : Shape x v0 old new ops R A) : Swap N old new R A where
  src l r' hr := by obtain ⟨r, h1, h2, h3⟩ := h.src l r' hr; exact ⟨r, h1, h2.imp id .inl, h3⟩
  keep _ _ hr := h.keeps hr
  roff := h.roff
  rat l c k hm := by obtain ⟨r, h1⟩ := h.rat hm; exact h.keeps h1
  aoff := h.aoff
  aat := h.aat

/-- Only the stamps are renewed. -/
theorem renew_swap {N} {old : Packet n α} {path} : Swap N old (old.renew N path) [] [] where
  src l r' hr := by
    rcases hr with h | ⟨_, _, _, _, h, _⟩
    · obtain ⟨r, h1, h2⟩ := renew_get h
      refine ⟨r, .inl h1, ?_⟩
      rcases h2 with rfl | ⟨_, l2, _, rfl⟩
      · exact ⟨.inl rfl, fun c s h => .inl ⟨s, h⟩, fun c s h => .inl ⟨s, h⟩⟩
      · refine ⟨.inr (.inr renew_stamp), fun c s h => .inl ?_, fun c s h => .inl ?_⟩
        · rcases renew_sub (k := N) (q := r) (l := l2) c with e | ⟨_, _, _, _, e⟩
          · exact ⟨s, by rw [e]; exact h⟩
          · exact ⟨_, e⟩
        · rcases renew_sub (k := N) (q := r) (l := l2) c with e | ⟨_, _, _, e, _⟩
          · exact ⟨s, by rw [← e]; exact h⟩
          · exact ⟨_, e⟩
    · cases h
  keep l r hr := by
    rcases hr with h | ⟨_, _, _, _, h, _⟩
    · obtain ⟨r', h⟩ := renew_get' (k := N) (l := path) h; exact ⟨r', .inl h⟩
    · cases h
  roff _ _ _ h := by cases h
  rat _ _ _ h := by cases h
  aoff _ _ _ h := by cases h
  aat _ _ _ h := by cases h

/-- Every child inserted online is in its parent. -/
def Claims (m : Mem n α) (g : Ghost n k) (x : Fin n) (A : List (Item n α)) : Prop :=
  ∀ l c q, (l, c, q) ∈ A → (m.link c).content = .ref (dest x l) (some q) ∧ g.opn (dest x l) < (m.link c).id ∧
    g.pend c = false

/-- At every place in `old` and `A` is the current packet of the node. -/
theorem MemInv.places (hm : MemInv m g w) {x} {old : Packet n α} {A} (h : Latest m x old) (hf : old.missing = false)
    (ho : Off old A) (ha : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r) (hc : Claims m g x A) :
    ∀ l r, At old A l r → Latest m (dest x l) r ∧ (r.missing = false ∨ Inner m (dest x l)) ∧
      ∀ l' c, l = l' ++ [c] → Pinned m g c (dest x l') := by
  intro l
  induction l using snoc_ind with
  | h0 => intro r h'; cases At.nil.mp h'; exact ⟨h, .inl hf, fun l' c e => by simp at e⟩
  | h1 l c ih =>
    intro r h'
    have pin : Pinned m g c (dest x l) → ∀ l' c', l ++ [c] = l' ++ [c'] → Pinned m g c' (dest x l') := fun h l' c' e => by
      obtain ⟨e1, e2⟩ := List.append_inj' e rfl
      subst e1; have e2 := List.cons.inj e2; rw [← e2.1]; exact h
    rw [dest_snoc]
    rcases At.snoc.mp h' with ⟨r0, h1, h2⟩ | h1
    · obtain ⟨h3, h4, _⟩ := ih r0 h1
      have h5 := hm.settled _ _ h3 h4 c r h2
      obtain ⟨keep, h6⟩ := h5.1
      exact ⟨.inside h6 h3 h2, .inr ⟨_, _, h6⟩, pin h5⟩
    · obtain ⟨h5, h6, _⟩ := hc _ _ _ h1
      obtain ⟨r0, h2⟩ := ha _ _ _ h1
      obtain ⟨h3, _⟩ := ih r0 h2
      exact ⟨.kept h5 h3 (ho _ _ _ h1 _ h2), .inr ⟨_, _, h5⟩, pin ⟨⟨_, h5⟩, h6⟩⟩

section
variable {x : Fin n} {old new : Packet n α} {R A : List (Item n α)} {N : Nat}

/-- The depth of a place. -/
theorem MemInv.place_depth (hm : MemInv m g w) (h : Latest m x old) (hf : old.missing = false)
    (ho : Off old A) (ha : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r) (hc : Claims m g x A) {d} (hd : Depth m x d) :
    ∀ l r, At old A l r → Depth m (dest x l) (d + l.length) := by
  intro l
  induction l using snoc_ind with
  | h0 => intro r _; exact hd
  | h1 l c ih =>
    intro r h'
    obtain ⟨⟨keep, h1⟩, _⟩ := (hm.places h hf ho ha hc _ r h').2.2 l c rfl
    obtain ⟨r0, h2⟩ := At.front ha [c] h'
    rw [dest_snoc]; simpa [Nat.add_assoc] using Depth.up h1 (ih r0 h2)

/-- The root is not below itself. -/
theorem MemInv.not_top (hm : MemInv m g w) (h : Latest m x old) (hf : old.missing = false)
    (ho : Off old A) (ha : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r) (hc : Claims m g x A) {l r}
    (h' : At old A l r) (e : dest x l = x) : l = [] := by
  obtain ⟨d, hd⟩ := h.depth
  have := hm.place_depth h hf ho ha hc hd l r h'
  rw [e] at this
  have := hd.det this
  exact List.length_eq_zero_iff.mp (by omega)

/-- A node is at one place only. -/
theorem MemInv.place_inj (hm : MemInv m g w) (h : Latest m x old) (hf : old.missing = false)
    (ho : Off old A) (ha : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r) (hc : Claims m g x A) :
    ∀ l l' r r', At old A l r → At old A l' r' → dest x l = dest x l' → l = l' := by
  intro l
  induction l using snoc_ind with
  | h0 => intro l' r r' _ h2 e; exact (hm.not_top h hf ho ha hc h2 e.symm).symm
  | h1 l c ih =>
    intro l' r r' h1 h2 e
    rcases List.eq_nil_or_concat l' with rfl | ⟨l', c', rfl⟩
    · exact hm.not_top h hf ho ha hc h1 e
    · rw [List.concat_eq_append] at *
      rw [dest_snoc, dest_snoc] at e; subst e
      obtain ⟨⟨_, h3⟩, _⟩ := (hm.places h hf ho ha hc _ r h1).2.2 l c rfl
      obtain ⟨⟨_, h4⟩, _⟩ := (hm.places h hf ho ha hc _ r' h2).2.2 l' c rfl
      rw [h3] at h4
      obtain ⟨r1, h5⟩ := At.front ha [c] h1
      obtain ⟨r2, h6⟩ := At.front ha [c] h2
      rw [ih l' r1 r2 h5 h6 (Content.ref.inj h4).1]

/-- At every place in the new packet is the new current packet of the node. -/
theorem MemInv.commit_in (hm : MemInv m g w) (h : Latest m x old) (hf : old.missing = false) (hS : Swap N old new R A)
    (hc : Claims m g x A) (hR : ∀ l c k, (l, c, k) ∈ R → (m.link c).content = .ref (dest x l) (some k)) :
    ∀ l r', At new R l r' → Latest (m.set x (.own new)) (dest x l) r' := by
  intro l
  induction l using snoc_ind with
  | h0 => intro r' h'; cases At.nil.mp h'; exact .own (by rw [dest_nil, set_same])
  | h1 l c ih =>
    intro r' h'
    rw [dest_snoc]
    obtain ⟨r, h1, _⟩ := hS.src _ _ h'
    have hcx : c ≠ x := fun e => by
      have := hm.not_top h hf hS.aoff hS.aat hc h1 (by rw [dest_snoc]; exact e); simp at this
    rcases At.snoc.mp h' with ⟨r0', h2, h3⟩ | h2
    · obtain ⟨⟨keep, h4⟩, _⟩ := (hm.places h hf hS.aoff hS.aat hc _ r h1).2.2 l c rfl
      exact .inside (by rw [set_ne hcx]; exact h4) (ih _ h2) h3
    · obtain ⟨r0', h3⟩ := hS.rat _ _ _ h2
      exact .kept (by rw [set_ne hcx]; exact hR _ _ _ h2) (ih _ h3) (hS.roff _ _ _ h2 _ h3)

/-- Nodes that are not inside do not change. -/
theorem MemInv.commit_out (hm : MemInv m g w) (h : Latest m x old) (hf : old.missing = false) (hS : Swap N old new R A)
    (hc : Claims m g x A) (hR : ∀ l c k, (l, c, k) ∈ R → (m.link c).content = .ref (dest x l) (some k)) {d r}
    (hd : Latest m d r) : (∃ l, At old A l r ∧ dest x l = d) ∨ Latest (m.set x (.own new)) d r := by
  have hin := hm.commit_in h hf hS hc hR
  have hpl := hm.places h hf hS.aoff hS.aat hc
  induction hd with
  | @own d r hl =>
    by_cases e : d = x
    · subst e; cases h.of_own hl; exact .inl ⟨[], At.nil.mpr rfl, rfl⟩
    · exact .inr (.own (by rw [set_ne e]; exact hl))
  | @inside d p keep r0 r hl hp hs ih =>
    by_cases e : d = x
    · subst e; cases h.det (.inside hl hp hs); exact .inl ⟨[], At.nil.mpr rfl, rfl⟩
    · rcases ih with ⟨l, h1, h2⟩ | h1
      · subst h2; exact .inl ⟨l ++ [d], At.snoc.mpr (.inl ⟨_, h1, hs⟩), dest_snoc⟩
      · exact .inr (.inside (by rw [set_ne e]; exact hl) h1 hs)
  | @kept d p r r0 hl hp hs ih =>
    by_cases e : d = x
    · subst e; cases h.det (.kept hl hp hs); exact .inl ⟨[], At.nil.mpr rfl, rfl⟩
    · rcases ih with ⟨l, h1, h2⟩ | h1
      · subst h2
        by_cases hA : ∃ q, (l, d, q) ∈ A
        · obtain ⟨q, hA⟩ := hA
          have := (hc _ _ _ hA).1
          rw [hl] at this; cases this
          exact .inl ⟨l ++ [d], At.snoc.mpr (.inr hA), dest_snoc⟩
        · obtain ⟨r', h3⟩ := hS.keep l r0 h1
          refine .inr (.kept (by rw [set_ne e]; exact hl) (hin l r' h3) fun s hs' => ?_)
          obtain ⟨r1, h4, _, _, h5⟩ := hS.src l r' h3
          cases hp.det (hpl l r1 h4).1
          rcases h5 d s hs' with ⟨s1, h6⟩ | h6
          · exact hs _ h6
          · exact hA h6
      · exact .inr (.kept (by rw [set_ne e]; exact hl) h1 hs)
end
end

end KameDag
