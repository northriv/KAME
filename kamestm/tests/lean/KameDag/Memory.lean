import KameDag.Packet
import KameDag.Spec
/-!
Proof (2): shared memory.  No need to read this; Lean checks it.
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

/-- Induction on lists that grow at the end. -/
theorem snoc_ind {β : Type} {P : List β → Prop} (h0 : P []) (h1 : ∀ l c, P l → P (l ++ [c])) (l) : P l := by
  have : ∀ i, ∀ l : List β, l.length = i → P l := by
    intro i
    induction i with
    | zero => intro l h; rw [List.length_eq_zero_iff.mp h]; exact h0
    | succ i ih =>
      intro l h
      rcases List.eq_nil_or_concat l with rfl | ⟨l', c, rfl⟩
      · cases h
      · rw [List.concat_eq_append] at *; exact h1 _ _ (ih _ (by simpa using h))
  exact this _ l rfl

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
`pend c`: the commit in the middle of `release()` is done for the present wrapper of `c`. -/
structure Ghost (n k : Nat) where
  opn : Fin n → Nat
  oth : Fin k → Fin n → Nat
  pend : Fin n → Bool

/-- Thread `t` wrote the wrapper with number `i` to `a`.  `o`: does this write count for `opn`?
`z`: the child whose `release()` has just begun. -/
def Ghost.write (g : Ghost n k) (t : Fin k) (a : Fin n) (i : Nat) (o : Bool) (z : Option (Fin n)) : Ghost n k where
  opn := fun b => if o = true ∧ b = a then i else g.opn b
  oth := fun τ b => if o = true ∧ b = a ∧ τ ≠ t then i else g.oth τ b
  pend := fun c => if some c = z then true else if c = a then false else g.pend c

section
variable {g : Ghost n k} {t τ : Fin k} {a b c : Fin n} {i : Nat} {o : Bool} {z : Option (Fin n)}
theorem opn_ne (h : b ≠ a) : (g.write t a i o z).opn b = g.opn b := by simp [Ghost.write, h]
theorem opn_off : (g.write t a i false z).opn b = g.opn b := by simp [Ghost.write]
theorem opn_on : (g.write t a i true z).opn a = i := by simp [Ghost.write]
theorem oth_ne (h : b ≠ a) : (g.write t a i o z).oth τ b = g.oth τ b := by simp [Ghost.write, h]
theorem oth_off : (g.write t a i false z).oth τ b = g.oth τ b := by simp [Ghost.write]
theorem oth_self : (g.write t a i o z).oth t b = g.oth t b := by simp [Ghost.write]
theorem oth_new (h : τ ≠ t) : (g.write t a i true z).oth τ a = i := by simp [Ghost.write, h]
theorem pend_ne (h : c ≠ a) : (g.write t a i o none).pend c = g.pend c := by simp [Ghost.write, h]
theorem pend_same : (g.write t a i o none).pend a = false := by simp [Ghost.write]
end

/-- Every packet inside the packet `r` of `p` is up to date: the child is in `p`, and was written after the slots
of `p` were opened. -/
def Settled (m : Mem n α) (g : Ghost n k) (p : Fin n) (r : Packet n α) : Prop :=
  ∀ c s, r.sub c = .pkt s → (∃ keep, (m.link c).content = .ref p keep) ∧ g.opn p < (m.link c).id

/-- The packet is in the parent. -/
def Inner (m : Mem n α) (p : Fin n) : Prop := ∃ p' keep, (m.link p).content = .ref p' keep

structure MemInv (m : Mem n α) (g : Ghost n k) (w : World n α) : Prop where
  old : ∀ a, (m.link a).id < m.next
  wf : ∀ a q, (m.link a).content.packet = some q → WF a q
  /-- Every node has a current packet, with the value and the children that `w` says. -/
  world : ∀ a, ∃ q, Latest m a q ∧ q.val = w.val a ∧ q.kid = w.kid a
  /-- If a node is complete, or is in its parent, the packets in its slots are up to date. -/
  settled : ∀ p r, Latest m p r → r.missing = false ∨ Inner m p → Settled m g p r
  opn : ∀ a, g.opn a ≤ (m.link a).id
  oth : ∀ t a, g.oth t a ≤ g.opn a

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

/-- When the packet of the root `x` goes from `old` to `next`, the nodes inside `old` change as `From` says. -/
theorem MemInv.commit_in (hm : MemInv m g w) {x N R v K} {old next : Packet n α} (h : Latest m x old) (hf : old.missing = false)
    (hF : From N R v K x old next)
    (hR : ∀ p c keep, (p, c, keep) ∈ R → ∀ r s, Latest m p r → r.sub c = .pkt s →
      (m.link c).content = .ref p (some keep)) :
    ∀ l r, old.get l = some r → ∃ r', Latest (m.set x (.own next)) (dest x l) r' ∧ From N R v K (dest x l) r r' := by
  intro l
  induction l using snoc_ind with
  | h0 => intro r h'; simp at h'; subst h'; exact ⟨next, .own (by rw [dest_nil, set_same]), hF⟩
  | h1 l c ih =>
    intro r h'
    obtain ⟨r0, h1, h2⟩ := get_snoc_some h'
    obtain ⟨r0', h3, h4⟩ := ih r0 h1
    have hcx := hm.not_root h hf h'
    have hr0 := hm.get_latest h hf _ _ h1
    obtain ⟨⟨keep, hl⟩, _⟩ := hm.get_settled h hf _ _ h1 c r h2
    rw [dest_snoc]
    rcases h4.slot h2 with ⟨s', h5, h6⟩ | ⟨h5, keep', h6, h7⟩
    · exact ⟨s', .inside (by rw [set_ne hcx]; exact hl) h3 h5, h6⟩
    · exact ⟨keep', .kept (by rw [set_ne hcx]; exact hR _ _ _ h6 _ _ hr0 h2) h3 h5, h7⟩

/-- Nodes that are not inside `old` do not change. -/
theorem MemInv.commit_out (hm : MemInv m g w) {x N R v K} {old next : Packet n α} (h : Latest m x old) (hf : old.missing = false)
    (hF : From N R v K x old next)
    (hR : ∀ p c keep, (p, c, keep) ∈ R → ∀ r s, Latest m p r → r.sub c = .pkt s →
      (m.link c).content = .ref p (some keep)) {d r} (hd : Latest m d r) :
    (∃ l, old.get l = some r ∧ dest x l = d) ∨ Latest (m.set x (.own next)) d r := by
  have hin := hm.commit_in h hf hF hR
  induction hd with
  | @own d r hl =>
    by_cases e : d = x
    · subst e; cases h.of_own hl; exact .inl ⟨[], by simp, rfl⟩
    · exact .inr (.own (by rw [set_ne e]; exact hl))
  | @inside d p keep r0 r hl hp hs ih =>
    by_cases e : d = x
    · subst e; cases h.det (.inside hl hp hs); exact .inl ⟨[], by simp, rfl⟩
    · rcases ih with ⟨l, h1, h2⟩ | h1
      · subst h2; exact .inl ⟨l ++ [d], get_snoc h1 hs, dest_snoc⟩
      · exact .inr (.inside (by rw [set_ne e]; exact hl) h1 hs)
  | @kept d p r r0 hl hp hs ih =>
    by_cases e : d = x
    · subst e; cases h.det (.kept hl hp hs); exact .inl ⟨[], by simp, rfl⟩
    · rcases ih with ⟨l, h1, h2⟩ | h1
      · subst h2
        obtain ⟨r', h3, h4⟩ := hin l r0 h1
        exact .inr (.kept (by rw [set_ne e]; exact hl) h3 fun s hs' => by
          obtain ⟨s, h5⟩ := h4.back hs'; exact hs s h5)
      · exact .inr (.kept (by rw [set_ne e]; exact hl) h1 hs)
end

end KameDag
