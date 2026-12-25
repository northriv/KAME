import KameDag.Memory
/-!
Proof (4): what a thread relies on about shared memory, and that the writes of other threads do not break it.
No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

/-! ## What is relied on -/

/-- The packet of `b` is `s`, and it is also inside the parent `p`, which has its own `missing` packet.
The present wrapper of `b` is older than the last time `τ` opened the slots of `p`. -/
def Held (τ : Fin k) (m : Mem n α) (g : Ghost n k) (b p : Fin n) (s : Packet n α) : Prop :=
  ((m.link b).content = .own s ∨ ∃ keep, (m.link b).content = .ref p keep) ∧
  (∃ q, (m.link p).content = .own q ∧ q.missing = true ∧ q.sub b = .pkt s) ∧
  (m.link b).id < g.opn p ∧ ∀ t', t' ≠ τ → (m.link b).id < g.oth t' p

/-- `c` is a child of `p`, as it was when the commit in the middle of `release()` was done. -/
def Pend (m : Mem n α) (g : Ghost n k) (c p : Fin n) : Prop :=
  (∃ keep, (m.link c).content = .ref p keep) ∧ g.pend c = true ∧ ∃ r s, Latest m p r ∧ r.sub c = .pkt s

/-- `a` may be given its own packet: the slots of the parent were opened after the wrapper of `a` was written. -/
def Det (m : Mem n α) (g : Ghost n k) (a : Fin n) : Prop :=
  ∀ p keep, (m.link a).content = .ref p keep → (m.link a).id < g.opn p

/-- If the packet of `p` has the same stamp as `r`, it is `r` itself. -/
def Stamped (m : Mem n α) (p : Fin n) (r : Packet n α) : Prop :=
  r.stamp ≠ 0 ∧ r.stamp < m.next ∧ ∀ q, Latest m p q → q.stamp = r.stamp → q = r

/-- If the packet of `p` is still `r`, the child `c` has the packet `s` that was left at the release. -/
def Gone (m : Mem n α) (g : Ghost n k) (p c : Fin n) (s r : Packet n α) : Prop :=
  Stamped m p r ∧ (∃ s0, r.sub c = .pkt s0) ∧
  (Latest m p r → (m.link c).content = .ref p (some s) ∧ g.opn p < (m.link c).id ∧ g.pend c = false)

/-! ## Nothing is broken -/

/-- A step of thread `t` changed shared memory from `m` to `m'`.  What `τ` relies on is not broken. -/
structure Rely (t τ : Fin k) (m : Mem n α) (g : Ghost n k) (m' : Mem n α) (g' : Ghost n k) : Prop where
  next : m.next ≤ m'.next
  link : ∀ b, m'.link b = m.link b ∨ m.next ≤ (m'.link b).id
  stamp : ∀ p q, Latest m' p q → Latest m p q ∨ q.stamp = 0 ∨ m.next ≤ q.stamp
  mono : ∀ p, g.opn p ≤ g'.opn p ∧ g.born p ≤ g'.born p
  held : τ ≠ t → ∀ b p s, m'.link b = m.link b → Held τ m g b p s → Held τ m' g' b p s
  kept : ∀ b p keep s, m'.link b = m.link b → (m.link b).content = .ref p keep → (m.link b).id < g.opn p →
    Latest m b s → Latest m' b s
  oth : ∀ p, m'.link p = m.link p → g'.oth τ p = g.oth τ p
  opn : ∀ p, m'.link p = m.link p → g'.opn p = g.opn p
  born : ∀ p q, m'.link p = m.link p → (m.link p).content = .own q → g'.born p = g.born p
  ref : τ ≠ t → ∀ p c keep, m'.link c ≠ m.link c → (m'.link c).content = .ref p keep →
    ∃ s, Latest m' c s ∧ Latest m c s ∧
      (((m.link c).content = .own s ∧ ((m.link c).id < g.oth τ p ∨ (m.link c).id < g.born p)) ∨
      ∃ keep', (m.link c).content = .ref p keep')
  /-- A child that is newer than the slots of its parent stays in it. -/
  child : ∀ p c keep, (m.link c).content = .ref p keep → g.opn p < (m.link c).id →
    (∃ keep, (m'.link c).content = .ref p keep) ∧ (m.link c).id ≤ (m'.link c).id ∧
      ((∀ r s, Latest m p r → r.sub c ≠ .pkt s) → (m'.link c).content = (m.link c).content ∧
        (g.pend c = false → g'.pend c = false))
  opens : ∀ p, g'.opn p = g.opn p ∨ ((∀ p1, ¬ Pinned m g p p1) ∧ ∀ r, Latest m' p r → r.stamp = 0)
  top : ∀ p y, Top m p y → ∃ y', Top m' p y' ∧ (m.link y).id ≤ (m'.link y').id
  pend : τ ≠ t → ∀ c p, m'.link c = m.link c → Pend m g c p → Pend m' g' c p
  gone : ∀ p r c s s0, Latest m p r → Latest m' p r → r.stamp ≠ 0 → r.stamp < m.next → r.sub c = .pkt s0 →
    (m.link c).content = .ref p (some s) → g.opn p < (m.link c).id → g.pend c = false →
    (m'.link c).content = .ref p (some s) ∧ g'.opn p < (m'.link c).id ∧ g'.pend c = false

section
variable {m : Mem n α} {g : Ghost n k} {w : World n α}

theorem Rely.refl {t τ : Fin k} : Rely t τ m g m g where
  next := Nat.le_refl _
  link _ := .inl rfl
  stamp _ _ h := .inl h
  mono _ := ⟨Nat.le_refl _, Nat.le_refl _⟩
  held _ _ _ _ _ h := h
  kept _ _ _ _ _ _ _ h := h
  oth _ _ := rfl
  opn _ _ := rfl
  born _ _ _ _ := rfl
  ref _ _ _ _ h := absurd rfl h
  child _ _ _ h _ := ⟨⟨_, h⟩, Nat.le_refl _, fun _ => ⟨rfl, id⟩⟩
  opens _ := .inl rfl
  top _ y h := ⟨y, h, Nat.le_refl _⟩
  pend _ _ _ _ h := h
  gone _ _ _ _ _ _ _ _ _ _ h1 h2 h3 := ⟨h1, h2, h3⟩

theorem link_eq_old {a b : Fin n} {x : Content n α} (hold : ∀ a, (m.link a).id < m.next)
    (h : (m.set a x).link b = m.link b) : b ≠ a := fun e => by
  subst e; rw [set_same] at h
  have := hold b; rw [← h] at this; exact Nat.lt_irrefl _ this

theorem link_set {a : Fin n} {x : Content n α} (b : Fin n) :
    (m.set a x).link b = m.link b ∨ m.next ≤ ((m.set a x).link b).id := by
  by_cases h : b = a
  · subst h; rw [set_same]; exact .inr (Nat.le_refl _)
  · exact .inl (set_ne h)

theorem old_set (hm : MemInv m g w) {a : Fin n} {x : Content n α} (b) : ((m.set a x).link b).id < (m.set a x).next := by
  by_cases hb : b = a
  · subst hb; rw [set_same]; exact Nat.lt_succ_self _
  · rw [set_ne hb]; exact Nat.lt_succ_of_lt (hm.old b)

theorem Held.latest {τ : Fin k} {b p s} (h : Held τ m g b p s) : Latest m b s := by
  obtain ⟨h1 | ⟨_, h1⟩, ⟨q, h2, _, h3⟩, _⟩ := h
  · exact .own h1
  · exact .inside h1 (.own h2) h3

theorem Pinned.not_det {c p : Fin n} (h : Pinned m g c p) : ¬ Det m g c := fun hd => by
  obtain ⟨⟨_, h1⟩, h2⟩ := h; exact Nat.lt_asymm h2 (hd _ _ h1)
theorem Pinned.ne {c p a : Fin n} (h : Pinned m g c p) (hd : Det m g a) : c ≠ a := fun e => by
  subst e; exact h.not_det hd

/-! ### Writing a node's own packet -/

/-- The world with only the value of `a` changed to `v`. -/
def World.setVal (w : World n α) (a : Fin n) (v : α) : World n α := { w with val := upd w.val a v }
theorem World.setVal_same {a : Fin n} {v : α} (h : v = w.val a) : w.setVal a v = w := by
  subst h; unfold World.setVal
  congr 1; funext d; by_cases hd : d = a
  · subst hd; simp
  · rw [upd_ne _ _ hd]

/-- Where going up leads after a node's own packet is written. -/
theorem top_own (hold : ∀ a, (m.link a).id < m.next) {a : Fin n} {q : Packet n α} {p y} (h : Top m p y) :
    ∃ y', Top (m.set a (.own q)) p y' ∧ (m.link y).id ≤ ((m.set a (.own q)).link y').id := by
  have ha : ∀ y, ∃ y', Top (m.set a (.own q)) a y' ∧ (m.link y).id ≤ ((m.set a (.own q)).link y').id := fun y =>
    ⟨a, .own (by rw [set_same]), by rw [set_same]; exact Nat.le_of_lt (hold y)⟩
  induction h with
  | @own p r h =>
    by_cases e : p = a
    · subst e; exact ha _
    · exact ⟨p, .own (by rw [set_ne e]; exact h), by rw [set_ne e]; exact Nat.le_refl _⟩
  | @up p p' keep y h _ ih =>
    by_cases e : p = a
    · subst e; exact ha _
    · obtain ⟨y', h1, h2⟩ := ih; exact ⟨y', .up (by rw [set_ne e]; exact h) h1, h2⟩

/-- Where going up leads after the wrapper of a node in a parent is replaced, with the same parent. -/
theorem top_ref {a p0 : Fin n} {k0 keep} (h0 : (m.link a).content = .ref p0 k0) {p y} (h : Top m p y) :
    ∃ y', Top (m.set a (.ref p0 keep)) p y' ∧ (m.link y).id ≤ ((m.set a (.ref p0 keep)).link y').id := by
  induction h with
  | @own p r h =>
    have e : p ≠ a := fun e => by subst e; rw [h0] at h; cases h
    exact ⟨p, .own (by rw [set_ne e]; exact h), by rw [set_ne e]; exact Nat.le_refl _⟩
  | @up p p' keep' y h _ ih =>
    obtain ⟨y', h1, h2⟩ := ih
    by_cases e : p = a
    · subst e; rw [h0] at h; cases h; exact ⟨y', .up (by rw [set_same]) h1, h2⟩
    · exact ⟨y', .up (by rw [set_ne e]; exact h) h1, h2⟩

/-- Where going up leads after a node with its own packet is attached to another node. -/
theorem top_attach {a p0 y0 : Fin n} {q keep} (h0 : (m.link a).content = .own q) (hy : Top m p0 y0)
    (hlt : (m.link a).id < (m.link y0).id) {p y} (h : Top m p y) :
    ∃ y', Top (m.set a (.ref p0 keep)) p y' ∧ (m.link y).id ≤ ((m.set a (.ref p0 keep)).link y').id := by
  have hne : y0 ≠ a := fun e => by subst e; exact Nat.lt_irrefl _ hlt
  have up : ∀ {p y}, Top m p y → y ≠ a → Top (m.set a (.ref p0 keep)) p y := by
    intro p y h
    induction h with
    | @own p r h => intro e; exact .own (by rw [set_ne e]; exact h)
    | @up p p' keep' y h _ ih =>
      intro hy
      have e : p ≠ a := fun e => by subst e; rw [h0] at h; cases h
      exact .up (by rw [set_ne e]; exact h) (ih hy)
  induction h with
  | @own p r h =>
    by_cases e : p = a
    · subst e
      exact ⟨y0, .up (by rw [set_same]) (up hy hne), by rw [set_ne hne]; exact Nat.le_of_lt hlt⟩
    · exact ⟨p, .own (by rw [set_ne e]; exact h), by rw [set_ne e]; exact Nat.le_refl _⟩
  | @up p p' keep' y h _ ih =>
    obtain ⟨y', h1, h2⟩ := ih
    have e : p ≠ a := fun e => by subst e; rw [h0] at h; cases h
    exact ⟨y', .up (by rw [set_ne e]; exact h) h1, h2⟩

theorem own_write (hm : MemInv m g w) (t : Fin k) {a : Fin n} {q q' : Packet n α} (o : Bool) (hq : Latest m a q)
    (hstamp : q' = q ∨ q'.stamp = 0) (hkid : q'.kid = q.kid) (hwf : WF a q')
    (hs : ∀ b keep, (m.link b).content = .ref a keep → q'.sub b = q.sub b ∨ ∃ s, Latest m b s ∧ q'.sub b = .pkt s)
    (hdet : Det m g a)
    (hopen : o = true → q'.stamp = 0 ∧ ∀ c s, q'.sub c = .pkt s → q'.missing = true)
    (hset : o = false → q'.missing = false → Settled m g a q')
    (hslot : ∀ c s r, q'.sub c = .pkt s → (m.link c).content = .own r → s = r ∨ g.born a ≤ (m.link c).id)
    (hheld : ∀ τ, τ ≠ t → ∀ b s, Held τ m g b a s → q'.missing = true ∧ q'.sub b = .pkt s) :
    MemInv (m.set a (.own q')) (g.write t a m.next o) (w.setVal a q'.val) ∧
      ∀ τ, Rely t τ m g (m.set a (.own q')) (g.write t a m.next o) := by
  have hL : ∀ {d r}, Latest m d r → d ≠ a → Latest (m.set a (.own q')) d r := fun h hd => latest_own hq hs h hd
  have hLa : Latest (m.set a (.own q')) a q' := .own (by rw [set_same])
  have back : ∀ {d r}, Latest (m.set a (.own q')) d r → d ≠ a → Latest m d r := fun {d r} h hd => by
    obtain ⟨r0, h1, _⟩ := hm.world d; cases h.det (hL h1 hd); exact h1
  constructor
  · refine ⟨old_set hm, fun b r h => ?_, fun d => ?_, fun p r h h1 c s hc => ?_, fun b => ?_, fun τ b => ?_,
      fun b => Nat.le_succ_of_le (hm.born b), fun p r c s r1 h h1 h2 => ?_⟩
    · by_cases hb : b = a
      · subst hb; rw [set_same] at h; cases h; exact hwf
      · rw [set_ne hb] at h; exact hm.wf b r h
    · by_cases hd : d = a
      · subst hd; exact ⟨q', hLa, by simp [World.setVal], hkid.trans (hm.kid hq)⟩
      · obtain ⟨r, h1, h2, h3⟩ := hm.world d
        exact ⟨r, hL h1 hd, h2.trans (upd_ne _ _ hd).symm, h3⟩
    · by_cases hp : p = a
      · subst hp; cases h.det hLa
        have h1 : q'.missing = false := h1.resolve_right fun ⟨_, _, h⟩ => by rw [set_same] at h; cases h
        cases o with
        | true => rw [(hopen rfl).2 c s hc] at h1; cases h1
        | false =>
          have h2 := hset rfl h1 c s hc
          unfold Pinned; rw [set_ne (h2.ne hdet), opn_off]; exact h2
      · have h2 := hm.settled p r (back h hp)
          (h1.imp id fun ⟨p', keep, h⟩ => ⟨p', keep, by rwa [set_ne hp] at h⟩) c s hc
        unfold Pinned; rw [set_ne (h2.ne hdet), opn_ne hp]; exact h2
    · by_cases hb : b = a
      · subst hb; rw [set_same]; cases o with
        | true => rw [opn_on]; exact Nat.le_refl _
        | false => rw [opn_off]; exact Nat.le_of_lt (Nat.lt_of_le_of_lt (hm.opn b) (hm.old b))
      · rw [opn_ne hb, set_ne hb]; exact hm.opn b
    · by_cases hb : b = a
      · subst hb; cases o with
        | false => rw [opn_off, oth_off]; exact hm.oth τ b
        | true =>
          rw [opn_on]; by_cases ht : τ = t
          · subst ht; rw [oth_self]
            exact Nat.le_trans (hm.oth τ b) (Nat.le_of_lt (Nat.lt_of_le_of_lt (hm.opn b) (hm.old b)))
          · rw [oth_new ht]; exact Nat.le_refl _
      · rw [opn_ne hb, oth_ne hb]; exact hm.oth τ b
    · by_cases hc : c = a
      · subst hc; rw [set_same]; exact .inr (hm.born p)
      · rw [set_ne hc] at h2 ⊢
        by_cases hp : p = a
        · subst hp; cases h.det hLa; exact hslot c s r1 h1 h2
        · exact hm.slot p r c s r1 (back h hp) h1 h2
  · intro τ
    refine ⟨Nat.le_succ _, link_set, fun p r h => ?_, fun p => ⟨?_, Nat.le_refl _⟩, fun ht b p s h hh => ?_,
      fun b p keep s h _ _ hh => hL hh (link_eq_old hm.old h), fun p h => oth_ne (link_eq_old hm.old h),
      fun p h => opn_ne (link_eq_old hm.old h), fun _ _ _ _ => rfl,
      fun ht p c keep h h' => ?_, fun p c keep h1 h2 => ?_, fun p => ?_, fun p y h => top_own hm.old h, fun ht c p h hh => ?_,
      fun p r c s s0 h1 h2 h3 h4 h5 h6 h7 h8 => ?_⟩
    · by_cases hp : p = a
      · subst hp; cases h.det hLa
        exact hstamp.elim (fun e => .inl (e ▸ hq)) fun e => .inr (.inl e)
      · exact .inl (back h hp)
    · by_cases hp : p = a
      · subst hp; cases o with
        | true => rw [opn_on]; exact Nat.le_of_lt (Nat.lt_of_le_of_lt (hm.opn p) (hm.old p))
        | false => rw [opn_off]; exact Nat.le_refl _
      · rw [opn_ne hp]; exact Nat.le_refl _
    · obtain ⟨h1, ⟨r, h2, h3, h4⟩, h5, h6⟩ := hh
      by_cases hp : p = a
      · subst hp
        refine ⟨by rw [h]; exact h1, ⟨q', by rw [set_same], hheld τ ht b s ⟨h1, ⟨r, h2, h3, h4⟩, h5, h6⟩⟩, ?_, fun t' ht' => ?_⟩
        · rw [h]; cases o with
          | true => rw [opn_on]; exact hm.old b
          | false => rw [opn_off]; exact h5
        · rw [h]; cases o with
          | false => rw [oth_off]; exact h6 t' ht'
          | true => by_cases htt : t' = t
                    · subst htt; rw [oth_self]; exact h6 _ ht'
                    · rw [oth_new htt]; exact hm.old b
      · exact ⟨by rw [h]; exact h1, ⟨r, by rw [set_ne hp]; exact h2, h3, h4⟩, by rw [h, opn_ne hp]; exact h5,
          fun t' ht' => by rw [h, oth_ne hp]; exact h6 t' ht'⟩
    · by_cases hc : c = a
      · subst hc; rw [set_same] at h'; cases h'
      · exact absurd (set_ne hc) h
    · have hc := Pinned.ne ⟨⟨_, h1⟩, h2⟩ hdet
      rw [set_ne hc]; exact ⟨⟨_, h1⟩, Nat.le_refl _, fun _ => ⟨rfl, (pend_ne hc).trans⟩⟩
    · by_cases hp : p = a
      · subst hp; cases o with
        | true => exact .inr ⟨fun p1 h => h.not_det hdet, fun r h => by cases h.det hLa; exact (hopen rfl).1⟩
        | false => exact .inl opn_off
      · exact .inl (opn_ne hp)
    · have hc := link_eq_old hm.old h
      obtain ⟨h1, h2, r, s, h3, h4⟩ := hh
      refine ⟨by rw [h]; exact h1, (pend_ne hc).trans h2, ?_⟩
      by_cases hp : p = a
      · subst hp; cases h3.det hq
        obtain ⟨keep, h1⟩ := h1
        rcases hs c keep h1 with h6 | ⟨s', _, h6⟩
        · exact ⟨q', s, hLa, h6.trans h4⟩
        · exact ⟨q', s', hLa, h6⟩
      · exact ⟨r, s, hL h3 hp, h4⟩
    · have hc := Pinned.ne ⟨⟨_, h6⟩, h7⟩ hdet
      rw [set_ne hc]
      refine ⟨h6, ?_, (pend_ne hc).trans h8⟩
      by_cases hp : p = a
      · subst hp; cases h2.det hLa
        cases o with
        | true => exact absurd (hopen rfl).1 h3
        | false => rw [opn_off]; exact h7
      · rw [opn_ne hp]; exact h7

/-! ### Writing that the packet is in the parent -/

/-- What writes that change no current packet have in common. -/
theorem quiet_ref (hm : MemInv m g w) (t : Fin k) {a p0 : Fin n} {q : Packet n α} {keep : Option (Packet n α)}
    (hq : Latest m a q) (hL : ∀ {d r}, Latest m d r → Latest (m.set a (.ref p0 keep)) d r)
    (hwf : ∀ s, keep = some s → WF a s) (hset : Settled m g a q)
    (hold : ∀ {p}, Pinned m g a p → p = p0)
    (hc : ∀ p, Pinned m g a p → (∀ r s, Latest m p r → r.sub a ≠ .pkt s) → (m.link a).content = .ref p0 keep)
    (href : ∀ τ, τ ≠ t → (((m.link a).content = .own q ∧ ((m.link a).id < g.oth τ p0 ∨ (m.link a).id < g.born p0)) ∨
      ∃ keep', (m.link a).content = .ref p0 keep'))
    (htop : ∀ p y, Top m p y → ∃ y', Top (m.set a (.ref p0 keep)) p y' ∧ (m.link y).id ≤ ((m.set a (.ref p0 keep)).link y').id)
    (hgone : ∀ p r s s0, Latest m p r → r.sub a = .pkt s0 → (m.link a).content = .ref p (some s) →
      g.opn p < (m.link a).id → g.pend a = false → p = p0 ∧ keep = some s) :
    MemInv (m.set a (.ref p0 keep)) (g.write t a m.next false) w ∧
      (∀ τ, Rely t τ m g (m.set a (.ref p0 keep)) (g.write t a m.next false)) ∧
      ∀ {d r}, Latest m d r ↔ Latest (m.set a (.ref p0 keep)) d r := by
  have back : ∀ {d r}, Latest (m.set a (.ref p0 keep)) d r → Latest m d r := fun {d r} h => by
    obtain ⟨r0, h1, _⟩ := hm.world d; cases h.det (hL h1); exact h1
  have pin : ∀ {c p}, Pinned m g c p → Pinned (m.set a (.ref p0 keep)) (g.write t a m.next false) c p := fun {c p} h => by
    unfold Pinned; rw [opn_off]
    by_cases hca : c = a
    · subst hca; cases hold h; rw [set_same]; exact ⟨⟨_, rfl⟩, Nat.lt_trans h.2 (hm.old c)⟩
    · rw [set_ne hca]; exact h
  refine ⟨⟨old_set hm, fun b r h => ?_, fun d => ?_, fun p r h h2 c s hc => ?_, fun b => ?_, fun τ b => ?_,
    fun b => Nat.le_succ_of_le (hm.born b), fun p r c s r1 h h1 h2 => ?_⟩, fun τ => ?_, ⟨hL, back⟩⟩
  · by_cases hb : b = a
    · subst hb; rw [set_same] at h; exact hwf r h
    · rw [set_ne hb] at h; exact hm.wf b r h
  · obtain ⟨r, h1, h2⟩ := hm.world d; exact ⟨r, hL h1, h2⟩
  · have h0 := back h
    refine pin ?_
    by_cases hp : p = a
    · subst hp; cases h0.det hq; exact hset c s hc
    · exact hm.settled p r h0 (h2.imp id fun ⟨p', keep, h⟩ => ⟨p', keep, by rwa [set_ne hp] at h⟩) c s hc
  · rw [opn_off]; by_cases hb : b = a
    · subst hb; rw [set_same]; exact Nat.le_of_lt (Nat.lt_of_le_of_lt (hm.opn b) (hm.old b))
    · rw [set_ne hb]; exact hm.opn b
  · rw [opn_off, oth_off]; exact hm.oth τ b
  · have hca : c ≠ a := fun e => by subst e; rw [set_same] at h2; cases h2
    rw [set_ne hca] at h2 ⊢; exact hm.slot p r c s r1 (back h) h1 h2
  · refine ⟨Nat.le_succ _, link_set, fun p r h => .inl (back h), fun p => ⟨Nat.le_of_eq opn_off.symm, Nat.le_refl _⟩,
      fun ht b p s h hh => ?_, fun b p _ s _ _ _ hh => hL hh, fun p _ => oth_off, fun p _ => opn_off, fun _ _ _ _ => rfl,
      fun ht p c keep' h h' => ?_, fun p c keep' e1 e2 => ?_, fun p => .inl opn_off, htop, fun ht c p h hh => ?_,
      fun p r c s s0 e1 _ _ _ e5 e6 e7 e8 => ?_⟩
    · obtain ⟨e1, ⟨r, e2, e3, e4⟩, e5, e6⟩ := hh
      have hp : p ≠ a := fun e => by
        subst e; cases hq.of_own e2; exact Nat.lt_asymm e5 (hset b s e4).2
      exact ⟨by rw [h]; exact e1, ⟨r, by rw [set_ne hp]; exact e2, e3, e4⟩, by rw [h, opn_off]; exact e5, fun t' ht' => by
        rw [h, oth_off]; exact e6 t' ht'⟩
    · by_cases hc : c = a
      · subst hc; rw [set_same] at h'; cases h'; exact ⟨q, hL hq, hq, href τ ht⟩
      · exact absurd (set_ne hc) h
    · by_cases hca : c = a
      · subst hca; have hp : Pinned m g c p := ⟨⟨_, e1⟩, e2⟩
        have h := hc p hp
        cases hold hp
        rw [set_same]; exact ⟨⟨keep, rfl⟩, Nat.le_of_lt (hm.old c), fun h' => ⟨(h h').symm, fun _ => pend_same⟩⟩
      · rw [set_ne hca]; exact ⟨⟨_, e1⟩, Nat.le_refl _, fun _ => ⟨rfl, (pend_ne hca).trans⟩⟩
    · have hc := link_eq_old hm.old h
      obtain ⟨e1, e2, r, s, e3, e4⟩ := hh
      exact ⟨by rw [h]; exact e1, (pend_ne hc).trans e2, r, s, hL e3, e4⟩
    · by_cases hca : c = a
      · subst hca; obtain ⟨rfl, rfl⟩ := hgone p r s s0 e1 e5 e6 e7 e8
        rw [set_same, opn_off]; exact ⟨rfl, Nat.lt_trans e7 (hm.old c), pend_same⟩
      · rw [set_ne hca, opn_off]; exact ⟨e6, e7, (pend_ne hca).trans e8⟩

theorem ref_write (hm : MemInv m g w) (t : Fin k) {a p0 : Fin n} {q r0 : Packet n α} {keep : Option (Packet n α)}
    (hq : Latest m a q) (hp0 : Latest m p0 r0) (hsub : r0.sub a = .pkt q)
    (hwf : ∀ s, keep = some s → WF a s) (hset : Settled m g a q)
    (h1 : ((m.link a).content = .own q ∧ (m.link p0).content = .own r0 ∧ p0 ≠ a ∧ (m.link a).id < g.opn p0 ∧
        ∀ τ, τ ≠ t → (m.link a).id < g.oth τ p0) ∨ ∃ k', (m.link a).content = .ref p0 k')
    (h3 : ∀ s, (m.link a).content = .ref p0 (some s) → (m.link a).id < g.opn p0 ∨ g.pend a = true) :
    MemInv (m.set a (.ref p0 keep)) (g.write t a m.next false) w ∧
      (∀ τ, Rely t τ m g (m.set a (.ref p0 keep)) (g.write t a m.next false)) ∧
      ∀ {d r}, Latest m d r ↔ Latest (m.set a (.ref p0 keep)) d r := by
  have hself : ∀ {p keep}, (m.link a).content = .ref p keep → p = p0 := fun h => by
    rcases h1 with ⟨h1, _⟩ | ⟨_, h1⟩ <;> rw [h] at h1 <;> cases h1; rfl
  refine quiet_ref hm t hq (fun h => ?_) hwf hset (fun h => hself h.1.choose_spec)
    (fun p hp h => ?_) (fun τ ht => h1.imp (fun h => ⟨h.1, .inl (h.2.2.2.2 τ ht)⟩) id) (fun p y h => ?_)
    fun p r s s0 _ _ e6 e7 e8 => ?_
  · rcases h1 with ⟨_, h1, h2, _⟩ | ⟨k0, h1⟩
    · exact latest_ref hq h1 h2 hsub h
    · exact latest_keep h1 hp0 hsub h
  · cases hself hp.1.choose_spec; exact absurd hsub (h r0 q hp0)
  · rcases h1 with ⟨h1, h2, h4, h5, _⟩ | ⟨k0, h1⟩
    · exact top_attach h1 (.own h2) (Nat.lt_of_lt_of_le h5 (hm.opn p0)) h
    · exact top_ref h1 h
  · cases hself e6
    rcases h3 s e6 with h | h
    · exact absurd h (Nat.lt_asymm e7)
    · rw [h] at e8; cases e8

/-! ### Replacing a wrapper with one of the same contents -/

theorem copy_write (hm : MemInv m g w) (t : Fin k) {a p0 : Fin n} {keep} (ha : (m.link a).content = .ref p0 keep) :
    MemInv (m.set a (.ref p0 keep)) (g.write t a m.next false) w ∧
      (∀ τ, Rely t τ m g (m.set a (.ref p0 keep)) (g.write t a m.next false)) ∧
      ∀ {d r}, Latest m d r ↔ Latest (m.set a (.ref p0 keep)) d r := by
  obtain ⟨q, hq, _⟩ := hm.world a
  refine quiet_ref hm t hq (fun h => h.of_content fun b => ?_) (fun s h => hm.wf a s (by rw [ha]; exact h))
    (hm.settled a q hq (.inr ⟨_, _, ha⟩)) (fun h => ?_) (fun _ _ _ => ha) (fun _ _ => .inr ⟨_, ha⟩)
    (fun p y h => top_ref ha h) fun p r s s0 _ _ e6 _ _ => ?_
  · by_cases hb : b = a
    · subst hb; rw [set_same]; exact ha.symm
    · rw [set_ne hb]
  · obtain ⟨⟨_, h⟩, _⟩ := h; rw [ha] at h; cases h; rfl
  · rw [ha] at e6; cases e6; exact ⟨rfl, rfl⟩

/-! ### Attaching a child inserted online to its parent -/

theorem attach_write (hm : MemInv m g w) (t : Fin k) {a p0 y : Fin n} {q r0 : Packet n α}
    (hq : (m.link a).content = .own q) (hp0 : Latest m p0 r0) (hset : Settled m g a q)
    (hy : Top m p0 y) (hlt : (m.link a).id < (m.link y).id) (hb : (m.link a).id < g.born p0) :
    MemInv (m.set a (.ref p0 (some q))) (g.write t a m.next false) w ∧
      (∀ τ, Rely t τ m g (m.set a (.ref p0 (some q))) (g.write t a m.next false)) ∧
      ∀ {d r}, Latest m d r ↔ Latest (m.set a (.ref p0 (some q))) d r := by
  have hno : ∀ {p keep}, (m.link a).content ≠ .ref p keep := fun h => by rw [hq] at h; cases h
  exact quiet_ref hm t (.own hq) (fun h => latest_attach hq hp0
      (fun s hs => (hm.slot p0 r0 a s q hp0 hs hq).resolve_right (Nat.not_le.mpr hb)) hy
      (fun e => by subst e; exact Nat.lt_irrefl _ hlt) h)
    (fun s h => by cases h; exact hm.wf a q (by rw [hq]; rfl)) hset (fun h => absurd h.1.choose_spec hno)
    (fun p h => absurd h.1.choose_spec hno) (fun _ _ => .inl ⟨hq, .inr hb⟩) (fun p y' h => top_attach hq hy hlt h)
    fun p r s s0 _ _ h => absurd h hno

/-! ### commit -/

theorem commit_write (hm : MemInv m g w) (t : Fin k) {x : Fin n} {old next : Packet n α} {R A} {z : Option (Fin n)}
    {w' : World n α} (hq : Latest m x old) (hf : old.missing = false) (hS : Swap m.next old next R A) (hwf : WF x next)
    (hc : Claims m g x A)
    (hR : ∀ l c s, (l, c, s) ∈ R → (m.link c).content = .ref (dest x l) (some s) ∧ g.pend c = false)
    (hdet : Det m g x)
    (hin : ∀ l r', At next R l r' → r'.val = w'.val (dest x l) ∧ r'.kid = w'.kid (dest x l))
    (hout : ∀ d, (∀ l r, At old A l r → dest x l ≠ d) → w'.val d = w.val d ∧ w'.kid d = w.kid d) :
    MemInv (m.set x (.own next)) (g.commit m x z) w' ∧
      ((∀ c, z = some c → ∃ p r s keep, Latest m p r ∧ r.sub c = .pkt s ∧ (m.link c).content = .ref p keep ∧
          ∀ r', Latest (m.set x (.own next)) p r' → r'.stamp = m.next) →
        ∀ τ, Rely t τ m g (m.set x (.own next)) (g.commit m x z)) := by
  have hR' := fun l c k h => (hR l c k h).1
  have hpl := hm.places hq hf hS.aoff hS.aat hc
  have hnew := hm.commit_in hq hf hS hc hR'
  have hsame : ∀ {d r}, Latest m d r → (∃ l, At old A l r ∧ dest x l = d) ∨ Latest (m.set x (.own next)) d r :=
    fun h => hm.commit_out hq hf hS hc hR' h
  have hx : Latest (m.set x (.own next)) x next := .own (by rw [set_same])
  -- a new current packet is that of a place inside, or as before
  have key : ∀ d r', Latest (m.set x (.own next)) d r' →
      (∃ l, At next R l r' ∧ dest x l = d) ∨ ((∀ l r, At old A l r → dest x l ≠ d) ∧ Latest m d r') := by
    intro d r' h
    obtain ⟨r, h1, _⟩ := hm.world d
    by_cases hd : ∃ l r, At old A l r ∧ dest x l = d
    · obtain ⟨l, r1, h2, rfl⟩ := hd
      obtain ⟨r2, h3⟩ := hS.keep l r1 h2
      cases h.det (hnew l r2 h3); exact .inl ⟨l, h3, rfl⟩
    · refine .inr ⟨fun l r h2 e => hd ⟨l, r, h2, e⟩, ?_⟩
      rcases hsame h1 with ⟨l, h2, h3⟩ | h2
      · exact absurd ⟨l, r, h2, h3⟩ hd
      · cases h.det h2; exact h1
  have fwd : ∀ d r, Latest m d r → (∃ l r', At next R l r' ∧ dest x l = d ∧ At old A l r) ∨
      Latest (m.set x (.own next)) d r := fun d r h => by
    rcases hsame h with ⟨l, h2, h3⟩ | h2
    · obtain ⟨r', h4⟩ := hS.keep l r h2; exact .inl ⟨l, r', h4, h3, h2⟩
    · exact .inr h2
  -- every packet in a slot of a place inside is that of a child in this parent
  have pin : ∀ l r' c s', At next R l r' → r'.sub c = .pkt s' → Pinned m g c (dest x l) := by
    intro l r' c s' h h'
    obtain ⟨r, h1, _, _, h2⟩ := hS.src l r' h
    obtain ⟨h3, h4, _⟩ := hpl l r h1
    rcases h2 c s' h' with ⟨s, h5⟩ | ⟨q, h5⟩
    · exact hm.settled _ _ h3 h4 c s h5
    · obtain ⟨h6, h7, _⟩ := hc _ _ _ h5; exact ⟨⟨_, h6⟩, h7⟩
  have hinner : ∀ l r, At old A l r → l ≠ [] → ∃ p, Pinned m g (dest x l) p := fun l r h hl => by
    obtain ⟨l', c, rfl⟩ := (List.eq_nil_or_concat l).resolve_left hl
    rw [List.concat_eq_append] at *; rw [dest_snoc]; exact ⟨_, (hpl _ r h).2.2 l' c rfl⟩
  constructor
  · refine ⟨old_set hm, fun b r h => ?_, fun d => ?_, fun p r' h h1 c s' hc => ?_, fun b => ?_, hm.oth, fun b => ?_,
      fun p r' c s' q' h h1 h2 => ?_⟩
    · by_cases hb : b = x
      · subst hb; rw [set_same] at h; cases h; exact hwf
      · rw [set_ne hb] at h; exact hm.wf b r h
    · obtain ⟨r, h1, h2, h3⟩ := hm.world d
      by_cases hd : ∃ l r, At old A l r ∧ dest x l = d
      · obtain ⟨l, r1, h4, rfl⟩ := hd
        obtain ⟨r', h5⟩ := hS.keep l r1 h4
        exact ⟨r', hnew l r' h5, hin l r' h5⟩
      · have hd' : ∀ l r, At old A l r → dest x l ≠ d := fun l r h e => hd ⟨l, r, h, e⟩
        rcases hsame h1 with ⟨l, h4, h5⟩ | h4
        · exact absurd h5 (hd' l r h4)
        · exact ⟨r, h4, h2.trans (hout d hd').1.symm, h3.trans (hout d hd').2.symm⟩
    · have h2 : Pinned m g c p := by
        rcases key p r' h with ⟨l, h2, rfl⟩ | ⟨h2, h3⟩
        · exact pin l r' c s' h2 hc
        · refine hm.settled p r' h3 (h1.imp id fun ⟨p', keep, h⟩ => ⟨p', keep, ?_⟩) c s' hc
          rwa [set_ne (show p ≠ x from fun e => h2 [] old (At.nil.mpr rfl) e.symm)] at h
      unfold Pinned; rw [set_ne (h2.ne hdet)]; exact h2
    · show g.opn b ≤ _
      by_cases hb : b = x
      · subst hb; rw [set_same]; exact Nat.le_of_lt (Nat.lt_of_le_of_lt (hm.opn b) (hm.old b))
      · rw [set_ne hb]; exact hm.opn b
    · rcases born_commit (g := g) (m := m) (x := x) (b := b) (z := z) with e | e
      · rw [e]; exact Nat.le_succ _
      · rw [e]; exact Nat.le_succ_of_le (hm.born b)
    · by_cases hcx : c = x
      · subst hcx; rw [set_same]; right
        rcases born_commit (g := g) (m := m) (x := c) (b := p) (z := z) with e | e
        · rw [e]; exact Nat.le_refl _
        · rw [e]; exact hm.born p
      · rw [set_ne hcx] at h2 ⊢
        rcases key p r' h with ⟨l, h3, rfl⟩ | ⟨h3, h4⟩
        · obtain ⟨⟨_, h5⟩, _⟩ := pin l r' c s' h3 h1; rw [h2] at h5; cases h5
        · by_cases hi : p = x ∨ Inner m p
          · have hi := hi.resolve_left fun e => h3 [] old (At.nil.mpr rfl) e.symm
            obtain ⟨⟨_, h5⟩, _⟩ := hm.settled p r' h4 (.inr hi) c s' h1; rw [h2] at h5; cases h5
          · rw [born_out hi]; exact hm.slot p r' c s' q' h4 h1 h2
  · intro hz τ
    refine ⟨Nat.le_succ _, link_set, fun p r' h => ?_, fun p => ⟨Nat.le_refl _, ?_⟩, fun ht b p s h hh => ?_,
      fun b p keep s h h1 h2 hh => ?_, fun p _ => rfl, fun p _ => rfl, fun p q h h1 => ?_, fun ht p c keep' h h' => ?_,
      fun p c keep e1 e2 => ?_, fun p => .inl rfl, fun p y h => top_own hm.old h, fun ht c p h hh => ?_,
      fun p r c s s0 e1 e2 e3 e4 e5 e6 e7 e8 => ?_⟩
    · rcases key p r' h with ⟨l, h2, rfl⟩ | ⟨_, h2⟩
      · obtain ⟨r, h1, h3, _⟩ := hS.src l r' h2
        rcases h3 with rfl | e | e
        · exact .inl (hpl l _ h1).1
        · exact .inr (.inl e)
        · exact .inr (.inr (Nat.le_of_eq e.symm))
      · exact .inl h2
    · rcases born_commit (g := g) (m := m) (x := x) (b := p) (z := z) with e | e
      · rw [e]; exact hm.born p
      · rw [e]; exact Nat.le_refl _
    · obtain ⟨e1, ⟨r, e2, e3, e4⟩, e5, e6⟩ := hh
      have hp : p ≠ x := fun e => by
        subst e; cases hq.of_own e2; rw [hf] at e3; cases e3
      exact ⟨by rw [h]; exact e1, ⟨r, by rw [set_ne hp]; exact e2, e3, e4⟩, by rw [h]; exact e5, fun t' ht' => by
        rw [h]; exact e6 t' ht'⟩
    · have hbx := link_eq_old hm.old h
      rcases fwd b s hh with ⟨l, r', _, h4, h5⟩ | h3
      · obtain ⟨p', ⟨_, h6⟩, h7⟩ := hinner l s h5 fun e => by subst e; exact hbx h4.symm
        rw [h4, h1] at h6; cases h6; rw [h4] at h7; exact absurd h2 (Nat.lt_asymm h7)
      · exact h3
    · refine born_out fun hi => ?_
      obtain ⟨_, _, h2⟩ := hi.resolve_left (link_eq_old hm.old h)
      rw [h1] at h2; cases h2
    · by_cases hc : c = x
      · subst hc; rw [set_same] at h'; cases h'
      · exact absurd (set_ne hc) h
    · have hc := Pinned.ne ⟨⟨_, e1⟩, e2⟩ hdet
      rw [set_ne hc]; refine ⟨⟨_, e1⟩, Nat.le_refl _, fun hno => ⟨rfl, fun e8 => ?_⟩⟩
      simp only [Ghost.commit]; split
      · rename_i hz'
        obtain ⟨p', r', s, _, h1, h3, h2, _⟩ := hz c hz'.symm
        rw [e1] at h2; cases h2; exact absurd h3 (hno r' s h1)
      · first | exact e8 | (rw [ite_eq_right hc]; exact e8)
    · obtain ⟨e1, e2, r, s, e3, e4⟩ := hh
      have hc := link_eq_old hm.old h
      refine ⟨by rw [h]; exact e1, ?_, ?_⟩
      · simp only [Ghost.commit]; split
        · rfl
        · first | exact e2 | (rw [ite_eq_right hc]; exact e2)
      · rcases fwd p r e3 with ⟨l, r', h1, rfl, h2⟩ | h1
        · obtain ⟨r1, h3, _, h4, _⟩ := hS.src l r' h1
          cases (hpl l r1 h3).1.det e3
          rcases h4 c s e4 with ⟨s', h5⟩ | ⟨k, h5⟩
          · exact ⟨r', s', hnew l r' h1, h5⟩
          · have := (hR _ _ _ h5).2; rw [e2] at this; cases this
        · exact ⟨r, s, h1, e4⟩
    · have hc := Pinned.ne ⟨⟨_, e6⟩, e7⟩ hdet
      rw [set_ne hc]
      refine ⟨e6, e7, ?_⟩
      simp only [Ghost.commit]; split
      · rename_i hz'
        obtain ⟨p', r', _, _, _, _, h2, h3⟩ := hz c hz'.symm
        rw [e6] at h2; cases h2
        rw [h3 r e2] at e4; exact absurd e4 (Nat.lt_irrefl _)
      · first | exact e8 | (rw [ite_eq_right hc]; exact e8)
end

end KameDag
