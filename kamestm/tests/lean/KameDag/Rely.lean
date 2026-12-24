import KameDag.Memory
/-!
Proof (3): what a thread relies on about shared memory, and that the writes of other threads do not break it.
No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

/-! ## What is relied on -/

/-- The packet of `b` in that of `p`, if any, need not be up to date: `p` then has its own `missing` packet, and
its slots were opened after the wrapper of `b` was written. -/
def Loose (m : Mem n α) (g : Ghost n k) (b p : Fin n) : Prop :=
  ∀ r s, Latest m p r → r.sub b = .pkt s →
    (∃ q, (m.link p).content = .own q ∧ q.missing = true) ∧ (m.link b).id < g.opn p

/-- The packet of `b` is `s`, and it is also inside the parent `p`, which has its own `missing` packet.
The present wrapper of `b` is older than the last time `τ` opened the slots of `p`. -/
def Held (τ : Fin k) (m : Mem n α) (g : Ghost n k) (b p : Fin n) (s : Packet n α) : Prop :=
  ((m.link b).content = .own s ∨ ∃ keep, (m.link b).content = .ref p keep) ∧
  (∃ q, (m.link p).content = .own q ∧ q.missing = true ∧ q.sub b = .pkt s) ∧
  (m.link b).id < g.opn p ∧ ∀ t', t' ≠ τ → (m.link b).id < g.oth t' p

/-- `b` has the packet `s` from when it was released from `p`. -/
def Out (m : Mem n α) (g : Ghost n k) (b p : Fin n) (s : Packet n α) : Prop :=
  (m.link b).content = .ref p (some s) ∧ Latest m b s ∧ Loose m g b p

/-- `c` is a child of `p`, as it was when the commit in the middle of `release()` was done. -/
def Pend (m : Mem n α) (g : Ghost n k) (c p : Fin n) : Prop :=
  (∃ keep, (m.link c).content = .ref p keep) ∧ g.pend c = true ∧ ∃ r s, Latest m p r ∧ r.sub c = .pkt s

/-- `a` may be given its own packet. -/
def Det (m : Mem n α) (g : Ghost n k) (a : Fin n) : Prop :=
  ∀ p keep, (m.link a).content = .ref p keep → Loose m g a p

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
  held : τ ≠ t → ∀ b p s, m'.link b = m.link b → Held τ m g b p s → Held τ m' g' b p s
  loose : ∀ b p, m'.link b = m.link b → Loose m g b p → Loose m' g' b p
  kept : ∀ b p s, m'.link b = m.link b → Out m g b p s → Latest m' b s
  oth : ∀ p, m'.link p = m.link p → g'.oth τ p = g.oth τ p
  opn : ∀ p, m'.link p = m.link p → g'.opn p = g.opn p
  ref : τ ≠ t → ∀ p c keep, m'.link c ≠ m.link c → (m'.link c).content = .ref p keep →
    ∃ s, Latest m' c s ∧ Latest m c s ∧ (((m.link c).content = .own s ∧ (m.link c).id < g.oth τ p) ∨
      ∃ keep', (m.link c).content = .ref p keep')
  /-- A child whose slot is up to date stays in its parent. -/
  child : ∀ p r c s, Latest m p r → r.sub c = .pkt s → (∃ keep, (m.link c).content = .ref p keep) →
    g.opn p < (m.link c).id → (∃ keep, (m'.link c).content = .ref p keep) ∧ (m.link c).id ≤ (m'.link c).id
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
  held _ _ _ _ _ h := h
  loose _ _ _ h := h
  kept _ _ _ _ h := h.2.1
  oth _ _ := rfl
  opn _ _ := rfl
  ref _ _ _ _ h := absurd rfl h
  child _ _ _ _ _ _ h _ := ⟨h, Nat.le_refl _⟩
  pend _ _ _ _ h := h
  gone _ _ _ _ _ _ _ _ _ _ h1 h2 h3 := ⟨h1, h2, h3⟩

theorem Rely.out {t τ : Fin k} {m' : Mem n α} {g' : Ghost n k} (hr : Rely t τ m g m' g') {b p s}
    (h : m'.link b = m.link b) (ho : Out m g b p s) : Out m' g' b p s :=
  ⟨by rw [h]; exact ho.1, hr.kept b p s h ho, hr.loose b p h ho.2.2⟩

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

theorem Held.loose {τ : Fin k} {b p s} (h : Held τ m g b p s) : Loose m g b p := fun _ _ _ _ => by
  obtain ⟨_, ⟨q, h1, h2, _⟩, h3, _⟩ := h; exact ⟨⟨q, h1, h2⟩, h3⟩
theorem Held.latest {τ : Fin k} {b p s} (h : Held τ m g b p s) : Latest m b s := by
  obtain ⟨h1 | ⟨_, h1⟩, ⟨q, h2, _, h3⟩, _⟩ := h
  · exact .own h1
  · exact .inside h1 (.own h2) h3

theorem Settled.not_loose {p b : Fin n} {r s : Packet n α} (h : Settled m g p r) (hp : Latest m p r)
    (hs : r.sub b = .pkt s) : ¬ Loose m g b p := fun hl => Nat.lt_asymm (hl r s hp hs).2 (h b s hs).2

/-- A node that may be given its own packet is not inside a complete one. -/
theorem Det.free (hm : MemInv m g w) {a p : Fin n} {r s : Packet n α} (h : Det m g a) (hp : Latest m p r)
    (hr : r.missing = false ∨ Inner m p) : r.sub a ≠ .pkt s := fun hs => by
  have h0 := hm.settled p r hp hr
  obtain ⟨⟨keep, h1⟩, _⟩ := h0 a s hs
  exact h0.not_loose hp hs (h p keep h1)

/-! ### Writing a node's own packet -/

/-- The world with only the value of `a` changed to `v`. -/
def World.setVal (w : World n α) (a : Fin n) (v : α) : World n α := { w with val := upd w.val a v }
theorem World.setVal_same {a : Fin n} {v : α} (h : v = w.val a) : w.setVal a v = w := by
  subst h; unfold World.setVal
  congr 1; funext d; by_cases hd : d = a
  · subst hd; simp
  · rw [upd_ne _ _ hd]

theorem own_write (hm : MemInv m g w) (t : Fin k) {a : Fin n} {q q' : Packet n α} (o : Bool) (hq : Latest m a q)
    (hstamp : q' = q ∨ q'.stamp = 0) (hkid : q'.kid = q.kid) (hwf : WF a q')
    (hs : ∀ b keep, (m.link b).content = .ref a keep → q'.sub b = q.sub b ∨ ∃ s, Latest m b s ∧ q'.sub b = .pkt s)
    (hdet : Det m g a)
    (hopen : o = true → ∀ c s, q'.sub c = .pkt s → q'.missing = true ∧ q'.stamp = 0)
    (hset : o = false → q'.missing = false → ∀ c s, q'.sub c = .pkt s →
      c ≠ a ∧ (∃ keep, (m.link c).content = .ref a keep) ∧ g.opn a < (m.link c).id)
    (hloose : o = false → ∀ b s, Loose m g b a → q'.sub b = .pkt s → q'.missing = true ∧ (m.link b).id < g.opn a)
    (hheld : ∀ τ, τ ≠ t → ∀ b s, Held τ m g b a s → q'.missing = true ∧ q'.sub b = .pkt s) :
    MemInv (m.set a (.own q')) (g.write t a m.next o none) (w.setVal a q'.val) ∧
      ∀ τ, Rely t τ m g (m.set a (.own q')) (g.write t a m.next o none) := by
  have hL : ∀ {d r}, Latest m d r → d ≠ a → Latest (m.set a (.own q')) d r := fun h hd => latest_own hq hs h hd
  have hLa : Latest (m.set a (.own q')) a q' := .own (by rw [set_same])
  have back : ∀ {d r}, Latest (m.set a (.own q')) d r → d ≠ a → Latest m d r := fun {d r} h hd => by
    obtain ⟨r0, h1, _⟩ := hm.world d; cases h.det (hL h1 hd); exact h1
  have hchild : ∀ p r c s, Latest m p r → r.sub c = .pkt s → (∃ keep, (m.link c).content = .ref p keep) →
      g.opn p < (m.link c).id → c ≠ a := fun p r c s h1 h2 ⟨keep, h3⟩ h4 e => by
    subst e; exact Nat.lt_asymm h4 (hdet p keep h3 r s h1 h2).2
  constructor
  · refine ⟨old_set hm, fun b r h => ?_, fun d => ?_, fun p r h h1 c s hc => ?_, fun b => ?_, fun τ b => ?_⟩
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
        | true => rw [(hopen rfl c s hc).1] at h1; cases h1
        | false =>
          obtain ⟨h2, h3, h4⟩ := hset rfl h1 c s hc
          rw [set_ne h2, opn_off]; exact ⟨h3, h4⟩
      · have h0 := back h hp
        have h5 : r.missing = false ∨ Inner m p := h1.imp id fun ⟨p', keep, h⟩ => ⟨p', keep, by rwa [set_ne hp] at h⟩
        have hca : c ≠ a := fun e => by subst e; exact hdet.free hm h0 h5 hc
        rw [set_ne hca, opn_ne hp]; exact hm.settled p r h0 h5 c s hc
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
  · intro τ
    refine ⟨Nat.le_succ _, link_set, fun p r h => ?_, fun ht b p s h hh => ?_, fun b p h hh r s hr hsb => ?_,
      fun b p s h hh => hL hh.2.1 (link_eq_old hm.old h), fun p h => oth_ne (link_eq_old hm.old h),
      fun p h => opn_ne (link_eq_old hm.old h),
      fun ht p c keep h h' => ?_, fun p r c s h1 h2 h3 h4 => ?_, fun ht c p h hh => ?_,
      fun p r c s s0 h1 h2 h3 h4 h5 h6 h7 h8 => ?_⟩
    · by_cases hp : p = a
      · subst hp; cases h.det hLa
        exact hstamp.elim (fun e => .inl (e ▸ hq)) fun e => .inr (.inl e)
      · exact .inl (back h hp)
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
    · rw [h]
      by_cases hp : p = a
      · subst hp; cases hr.det hLa
        cases o with
        | true => rw [opn_on]; exact ⟨⟨q', by rw [set_same], (hopen rfl b s hsb).1⟩, hm.old b⟩
        | false =>
          obtain ⟨h1, h2⟩ := hloose rfl b s hh hsb
          rw [opn_off]; exact ⟨⟨q', by rw [set_same], h1⟩, h2⟩
      · rw [set_ne hp, opn_ne hp]; exact hh r s (back hr hp) hsb
    · by_cases hc : c = a
      · subst hc; rw [set_same] at h'; cases h'
      · exact absurd (set_ne hc) h
    · rw [set_ne (hchild p r c s h1 h2 h3 h4)]; exact ⟨h3, Nat.le_refl _⟩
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
    · have hc := hchild p r c s0 h1 h5 ⟨_, h6⟩ h7
      rw [set_ne hc]
      refine ⟨h6, ?_, (pend_ne hc).trans h8⟩
      by_cases hp : p = a
      · subst hp; cases h2.det hLa
        cases o with
        | true => exact absurd (hopen rfl c s0 h5).2 h3
        | false => rw [opn_off]; exact h7
      · rw [opn_ne hp]; exact h7

/-! ### Writing that the packet is in the parent -/

theorem ref_write (hm : MemInv m g w) (t : Fin k) {a p0 : Fin n} {q r0 : Packet n α} {keep : Option (Packet n α)}
    (hq : Latest m a q) (hp0 : Latest m p0 r0) (hsub : r0.sub a = .pkt q)
    (hfrom : ((m.link p0).content = .own r0 ∧ p0 ≠ a) ∨ ∃ k0, (m.link a).content = .ref p0 k0)
    (hwf : ∀ s, keep = some s → WF a s) (hset : Settled m g a q)
    (h1 : ((m.link a).content = .own q ∧ ∀ τ, τ ≠ t → (m.link a).id < g.oth τ p0) ∨
      ∃ k', (m.link a).content = .ref p0 k')
    (h3 : ∀ s, (m.link a).content = .ref p0 (some s) → (m.link a).id < g.opn p0 ∨ g.pend a = true) :
    MemInv (m.set a (.ref p0 keep)) (g.write t a m.next false none) w ∧
      (∀ τ, Rely t τ m g (m.set a (.ref p0 keep)) (g.write t a m.next false none)) ∧
      ∀ {d r}, Latest m d r ↔ Latest (m.set a (.ref p0 keep)) d r := by
  have hL : ∀ {d r}, Latest m d r → Latest (m.set a (.ref p0 keep)) d r := fun h => by
    rcases hfrom with ⟨h1, h2⟩ | ⟨k0, h1⟩
    · exact latest_ref hq h1 h2 hsub h
    · exact latest_keep h1 hp0 hsub h
  have back : ∀ {d r}, Latest (m.set a (.ref p0 keep)) d r → Latest m d r := fun {d r} h => by
    obtain ⟨r0, h1, _⟩ := hm.world d; cases h.det (hL h1); exact h1
  have hself : ∀ {p keep}, (m.link a).content = .ref p keep → p = p0 := fun h => by
    rcases h1 with ⟨h1, _⟩ | ⟨_, h1⟩ <;> rw [h] at h1 <;> cases h1; rfl
  refine ⟨⟨old_set hm, fun b r h => ?_, fun d => ?_, fun p r h h2 c s hc => ?_, fun b => ?_, fun τ b => ?_⟩, fun τ => ?_,
    ⟨hL, back⟩⟩
  · by_cases hb : b = a
    · subst hb; rw [set_same] at h; exact hwf r h
    · rw [set_ne hb] at h; exact hm.wf b r h
  · obtain ⟨r, h1, h2⟩ := hm.world d; exact ⟨r, hL h1, h2⟩
  · have h0 := back h
    rw [opn_off]
    have h4 : (∃ keep, (m.link c).content = .ref p keep) ∧ g.opn p < (m.link c).id := by
      by_cases hp : p = a
      · subst hp; cases h0.det hq; exact hset c s hc
      · exact hm.settled p r h0 (h2.imp id fun ⟨p', keep, h⟩ => ⟨p', keep, by rwa [set_ne hp] at h⟩) c s hc
    by_cases hca : c = a
    · subst hca
      obtain ⟨⟨k', h4⟩, h5⟩ := h4
      rw [set_same]; cases hself h4
      exact ⟨⟨keep, rfl⟩, Nat.lt_trans h5 (hm.old c)⟩
    · rw [set_ne hca]; exact h4
  · rw [opn_off]; by_cases hb : b = a
    · subst hb; rw [set_same]; exact Nat.le_of_lt (Nat.lt_of_le_of_lt (hm.opn b) (hm.old b))
    · rw [set_ne hb]; exact hm.opn b
  · rw [opn_off, oth_off]; exact hm.oth τ b
  · refine ⟨Nat.le_succ _, link_set, fun p r h => .inl (back h), fun ht b p s h hh => ?_, fun b p h hh r s hr hsb => ?_,
      fun b p s h hh => hL hh.2.1, fun p _ => oth_off, fun p _ => opn_off, fun ht p c keep' h h' => ?_,
      fun p r c s e1 e2 e3 e4 => ?_, fun ht c p h hh => ?_, fun p r c s s0 e1 _ _ _ e5 e6 e7 e8 => ?_⟩
    · obtain ⟨e1, ⟨r, e2, e3, e4⟩, e5, e6⟩ := hh
      have hp : p ≠ a := fun e => by
        subst e; cases hq.of_own e2; exact Nat.lt_asymm e5 (hset b s e4).2
      exact ⟨by rw [h]; exact e1, ⟨r, by rw [set_ne hp]; exact e2, e3, e4⟩, by rw [h, opn_off]; exact e5, fun t' ht' => by
        rw [h, oth_off]; exact e6 t' ht'⟩
    · have hr0 := back hr
      have hp : p ≠ a := fun e => by subst e; cases hr0.det hq; exact hset.not_loose hq hsb hh
      rw [h, set_ne hp, opn_off]; exact hh r s hr0 hsb
    · by_cases hc : c = a
      · subst hc; rw [set_same] at h'; cases h'
        exact ⟨q, hL hq, hq, h1.imp (fun h => ⟨h.1, h.2 τ ht⟩) id⟩
      · exact absurd (set_ne hc) h
    · by_cases hc : c = a
      · subst hc; obtain ⟨_, e3⟩ := e3; cases hself e3
        rw [set_same]; exact ⟨⟨keep, rfl⟩, Nat.le_of_lt (hm.old c)⟩
      · rw [set_ne hc]; exact ⟨e3, Nat.le_refl _⟩
    · have hc := link_eq_old hm.old h
      obtain ⟨e1, e2, r, s, e3, e4⟩ := hh
      exact ⟨by rw [h]; exact e1, (pend_ne hc).trans e2, r, s, hL e3, e4⟩
    · have hc : c ≠ a := fun e => by
        subst e; cases hself e6
        rcases h3 s e6 with h | h
        · exact Nat.lt_asymm h e7
        · rw [h] at e8; cases e8
      rw [set_ne hc, opn_off]; exact ⟨e6, e7, (pend_ne hc).trans e8⟩

/-! ### Replacing a wrapper with one of the same contents -/

theorem copy_write (hm : MemInv m g w) (t : Fin k) {a : Fin n} (ha : Inner m a) :
    MemInv (m.set a (m.link a).content) (g.write t a m.next false none) w ∧
      (∀ τ, Rely t τ m g (m.set a (m.link a).content) (g.write t a m.next false none)) ∧
      ∀ {d r}, Latest m d r ↔ Latest (m.set a (m.link a).content) d r := by
  have he : ∀ b, ((m.set a (m.link a).content).link b).content = (m.link b).content := fun b => by
    by_cases hb : b = a
    · subst hb; rw [set_same]
    · rw [set_ne hb]
  have hid : ∀ b, (m.link b).id ≤ ((m.set a (m.link a).content).link b).id := fun b => by
    by_cases hb : b = a
    · subst hb; rw [set_same]; exact Nat.le_of_lt (hm.old b)
    · rw [set_ne hb]; exact Nat.le_refl _
  have hL : ∀ {d r}, Latest m d r → Latest (m.set a (m.link a).content) d r := fun h => h.of_content he
  have back : ∀ {d r}, Latest (m.set a (m.link a).content) d r → Latest m d r := fun h => h.of_content fun b => (he b).symm
  have own : ∀ {p q}, (m.link p).content = .own q → p ≠ a := fun h e => by
    subst e; obtain ⟨_, _, h'⟩ := ha; rw [h] at h'; cases h'
  refine ⟨⟨old_set hm, fun b r h => hm.wf b r (by rwa [he] at h), fun d => ?_, fun p r h h2 c s hc => ?_,
    fun b => ?_, fun τ b => ?_⟩, fun τ => ?_, ⟨hL, back⟩⟩
  · obtain ⟨r, h1, h2⟩ := hm.world d; exact ⟨r, hL h1, h2⟩
  · obtain ⟨h3, h4⟩ := hm.settled p r (back h) (h2.imp id fun ⟨p', keep, h⟩ => ⟨p', keep, by rwa [he] at h⟩) c s hc
    rw [he, opn_off]; exact ⟨h3, Nat.lt_of_lt_of_le h4 (hid c)⟩
  · rw [opn_off]; exact Nat.le_trans (hm.opn b) (hid b)
  · rw [opn_off, oth_off]; exact hm.oth τ b
  · refine ⟨Nat.le_succ _, link_set, fun p r h => .inl (back h), fun ht b p s h hh => ?_, fun b p h hh r s hr hsb => ?_,
      fun b p s h hh => hL hh.2.1, fun p _ => oth_off, fun p _ => opn_off, fun ht p c keep' h h' => ?_,
      fun p r c s e1 e2 e3 e4 => ⟨by rw [he]; exact e3, hid c⟩, fun ht c p h hh => ?_,
      fun p r c s s0 e1 _ _ _ e5 e6 e7 e8 => ?_⟩
    · obtain ⟨e1, ⟨r, e2, e3, e4⟩, e5, e6⟩ := hh
      exact ⟨by rw [h]; exact e1, ⟨r, by rw [he]; exact e2, e3, e4⟩, by rw [h, opn_off]; exact e5, fun t' ht' => by
        rw [h, oth_off]; exact e6 t' ht'⟩
    · rw [h, he, opn_off]; exact hh r s (back hr) hsb
    · rw [he] at h'
      obtain ⟨s, h1, _⟩ := hm.world c
      exact ⟨s, hL h1, h1, .inr ⟨_, h'⟩⟩
    · have hc := link_eq_old hm.old h
      obtain ⟨e1, e2, r, s, e3, e4⟩ := hh
      exact ⟨by rw [h]; exact e1, (pend_ne hc).trans e2, r, s, hL e3, e4⟩
    · rw [he, opn_off]
      refine ⟨e6, Nat.lt_of_lt_of_le e7 (hid c), ?_⟩
      by_cases hc : c = a
      · subst hc; exact pend_same
      · exact (pend_ne hc).trans e8

/-! ### commit -/

open Classical in
theorem commit_write (hm : MemInv m g w) (t : Fin k) {x : Fin n} {old next : Packet n α} {R v K} {z : Option (Fin n)}
    (hq : Latest m x old) (hf : old.missing = false) (hF : From m.next R v K x old next) (hwf : WF x next)
    (hR : ∀ p c s, (p, c, s) ∈ R → ∀ r s', Latest m p r → r.sub c = .pkt s' →
      (m.link c).content = .ref p (some s) ∧ g.pend c = false)
    (hdet : Det m g x)
    (hKout : ∀ d, ¬ w.below x d → K d = w.kid d) :
    MemInv (m.set x (.own next)) (g.write t x m.next false z)
        { val := fun d => if w.below x d then v d else w.val d, kid := K } ∧
      ((∀ c, z = some c → ∃ p r s keep, Latest m p r ∧ r.sub c = .pkt s ∧ (m.link c).content = .ref p keep ∧
          ∀ r', Latest (m.set x (.own next)) p r' → r'.stamp = m.next) →
        ∀ τ, Rely t τ m g (m.set x (.own next)) (g.write t x m.next false z)) := by
  have hR' : ∀ p c s, (p, c, s) ∈ R → ∀ r s', Latest m p r → r.sub c = .pkt s' →
      (m.link c).content = .ref p (some s) := fun p c s h r s' h1 h2 => (hR p c s h r s' h1 h2).1
  have hin := hm.commit_in hq hf hF hR'
  have hout := fun {d r} => @MemInv.commit_out n k α m g w hm x _ R v K old next hq hf hF hR' d r
  have hold := hm.inside hq hf
  have hx : Latest (m.set x (.own next)) x next := .own (by rw [set_same])
  -- the new packet is the one before, or related to it by `From`
  have key : ∀ d r', Latest (m.set x (.own next)) d r' → ∃ r, Latest m d r ∧
      ((∃ l, old.get l = some r ∧ dest x l = d ∧ From m.next R v K d r r') ∨ r' = r) := by
    intro d r' h
    obtain ⟨r, h1, _⟩ := hm.world d
    refine ⟨r, h1, ?_⟩
    rcases hout h1 with ⟨l, h2, rfl⟩ | h2
    · obtain ⟨r2, h3, h4⟩ := hin l r h2
      cases h.det h3; exact .inl ⟨l, h2, rfl, h4⟩
    · exact .inr (h.det h2)
  have fwd : ∀ d r, Latest m d r → ∃ r', Latest (m.set x (.own next)) d r' ∧
      ((∃ l, old.get l = some r ∧ dest x l = d ∧ From m.next R v K d r r') ∨ r' = r) := by
    intro d r h1
    rcases hout h1 with ⟨l, h2, rfl⟩ | h2
    · obtain ⟨r2, h3, h4⟩ := hin l r h2; exact ⟨r2, h3, .inl ⟨l, h2, rfl, h4⟩⟩
    · exact ⟨r, h2, .inr rfl⟩
  have hback : ∀ {d r r' c s'}, ((∃ l, old.get l = some r ∧ dest x l = d ∧ From m.next R v K d r r') ∨ r' = r) →
      r'.sub c = .pkt s' → ∃ s, r.sub c = .pkt s := fun {d r r' c s'} h h' => by
    rcases h with ⟨_, _, _, h⟩ | rfl
    · exact h.back h'
    · exact ⟨s', h'⟩
  have hchild : ∀ p r c s, Latest m p r → r.sub c = .pkt s → (∃ keep, (m.link c).content = .ref p keep) →
      g.opn p < (m.link c).id → c ≠ x := fun p r c s h1 h2 ⟨keep, h3⟩ h4 e => by
    subst e; exact Nat.lt_asymm h4 (hdet p keep h3 r s h1 h2).2
  constructor
  · refine ⟨old_set hm, fun b r h => ?_, fun d => ?_, fun p r' h h1 c s' hc => ?_, fun b => ?_, fun τ b => ?_⟩
    · by_cases hb : b = x
      · subst hb; rw [set_same] at h; cases h; exact hwf
      · rw [set_ne hb] at h; exact hm.wf b r h
    · obtain ⟨r, h1, h2, h3⟩ := hm.world d
      by_cases hd : w.below x d
      · obtain ⟨l, r0, h4, rfl⟩ := (hm.below_iff hq hf d).mp hd
        obtain ⟨r', h5, h6⟩ := hin l r0 h4
        exact ⟨r', h5, h6.val.trans (ite_eq_left hd).symm, h6.kid⟩
      · obtain ⟨r', h5, h6⟩ := fwd d r h1
        rcases h6 with ⟨l, h6, h7, _⟩ | rfl
        · exact absurd ((hm.below_iff hq hf d).mpr ⟨l, r, h6, h7⟩) hd
        · exact ⟨r', h5, h2.trans (ite_eq_right hd).symm, h3.trans (hKout d hd).symm⟩
    · obtain ⟨r, h3, h4⟩ := key p r' h
      have h5 : r.missing = false ∨ Inner m p := by
        rcases h4 with ⟨l, h4, rfl, _⟩ | rfl
        · exact (hold l r h4).2
        · refine h1.imp id fun ⟨p', keep, h⟩ => ?_
          by_cases hp : p = x
          · subst hp; rw [set_same] at h; cases h
          · exact ⟨p', keep, by rwa [set_ne hp] at h⟩
      obtain ⟨s, h6⟩ := hback h4 hc
      have hcx : c ≠ x := fun e => by subst e; exact hdet.free hm h3 h5 h6
      rw [set_ne hcx, opn_off]; exact hm.settled p r h3 h5 c s h6
    · rw [opn_off]; by_cases hb : b = x
      · subst hb; rw [set_same]; exact Nat.le_of_lt (Nat.lt_of_le_of_lt (hm.opn b) (hm.old b))
      · rw [set_ne hb]; exact hm.opn b
    · rw [opn_off, oth_off]; exact hm.oth τ b
  · intro hz τ
    refine ⟨Nat.le_succ _, link_set, fun p r' h => ?_, fun ht b p s h hh => ?_, fun b p h hh r' s' hr hsb => ?_,
      fun b p s h hh => ?_, fun p _ => oth_off, fun p _ => opn_off, fun ht p c keep' h h' => ?_,
      fun p r c s e1 e2 e3 e4 => ?_, fun ht c p h hh => ?_, fun p r c s s0 e1 e2 e3 e4 e5 e6 e7 e8 => ?_⟩
    · obtain ⟨r, h1, ⟨_, _, _, h2⟩ | rfl⟩ := key p r' h
      · rcases h2.stamp with e | e | e
        · exact .inl (e ▸ h1)
        · exact .inr (.inl e)
        · exact .inr (.inr e)
      · exact .inl h1
    · obtain ⟨e1, ⟨r, e2, e3, e4⟩, e5, e6⟩ := hh
      have hp : p ≠ x := fun e => by
        subst e; cases hq.of_own e2; rw [hf] at e3; cases e3
      exact ⟨by rw [h]; exact e1, ⟨r, by rw [set_ne hp]; exact e2, e3, e4⟩, by rw [h, opn_off]; exact e5, fun t' ht' => by
        rw [h, oth_off]; exact e6 t' ht'⟩
    · obtain ⟨r, h1, h2⟩ := key p r' hr
      obtain ⟨s, h3⟩ := hback h2 hsb
      obtain ⟨⟨q0, h4, h5⟩, h6⟩ := hh r s h1 h3
      have hp : p ≠ x := fun e => by
        subst e; cases hq.of_own h4; rw [hf] at h5; cases h5
      rw [h, set_ne hp, opn_off]; exact ⟨⟨q0, h4, h5⟩, h6⟩
    · obtain ⟨e1, e2, e3⟩ := hh
      obtain ⟨r, h1⟩ := e2.parent e1
      obtain ⟨r', h2, h3⟩ := fwd p r h1
      have hl : ((m.set x (.own next)).link b).content = .ref p (some s) := by rw [h]; exact e1
      rcases h3 with ⟨l, h3, rfl, h4⟩ | rfl
      · refine .kept hl h2 fun s' h5 => ?_
        obtain ⟨s0, h6⟩ := h4.back h5
        obtain ⟨⟨q0, h7, h8⟩, _⟩ := e3 r s0 h1 h6
        cases h1.of_own h7
        rcases (hold l r h3).2 with h9 | ⟨_, _, h9⟩
        · rw [h8] at h9; cases h9
        · rw [h7] at h9; cases h9
      · rcases e2.of_ref e1 h1 with h4 | ⟨h4, _⟩
        · exact .inside hl h2 h4
        · exact .kept hl h2 h4
    · by_cases hc : c = x
      · subst hc; rw [set_same] at h'; cases h'
      · exact absurd (set_ne hc) h
    · rw [set_ne (hchild p r c s e1 e2 e3 e4)]; exact ⟨e3, Nat.le_refl _⟩
    · obtain ⟨e1, e2, r, s, e3, e4⟩ := hh
      have hc := link_eq_old hm.old h
      refine ⟨by rw [h]; exact e1, ?_, ?_⟩
      · simp only [Ghost.write]; split
        · rfl
        · first | exact e2 | (rw [ite_eq_right hc]; exact e2)
      · obtain ⟨r', h1, ⟨_, _, _, h2⟩ | rfl⟩ := fwd p r e3
        · rcases h2.slot e4 with ⟨s', h3, _⟩ | ⟨_, s', h3, _⟩
          · exact ⟨r', s', h1, h3⟩
          · have := (hR p c s' h3 r s e3 e4).2; rw [e2] at this; cases this
        · exact ⟨r', s, h1, e4⟩
    · have hc := hchild p r c s0 e1 e5 ⟨_, e6⟩ e7
      rw [set_ne hc, opn_off]
      refine ⟨e6, e7, ?_⟩
      simp only [Ghost.write]; split
      · rename_i hz'
        obtain ⟨p', r', _, _, _, _, h2, h3⟩ := hz c hz'.symm
        rw [e6] at h2; cases h2
        rw [h3 r e2] at e4; exact absurd e4 (Nat.lt_irrefl _)
      · first | exact e8 | (rw [ite_eq_right hc]; exact e8)
end

end KameDag
