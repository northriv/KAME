import KameLive.Detach
/-!
Proof (5): before and after several nodes are taken out together, and what it means to be closed.  No need to read
this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type}

/-- Going up from `a` leads to `r` without a gap. -/
inductive Und (m : Mem n α) : Fin n → Fin n → Prop where
  | refl {a} : Und m a a
  | up {a p r} : par m a = some p → ¬ Kept m a → Und m p r → Und m a r

section
variable {m m1 : Mem n α} {tg tg1 : Fin n → Prop} {D : Fin n → Prop}

theorem Home.und {b} (h : Home m tg b) : ∃ r, Und m b r ∧ par m r = none ∧ tg r := by
  induction h with
  | own h1 h2 => exact ⟨_, .refl, h1, h2⟩
  | up h1 h2 _ ih => obtain ⟨r, h3, h4⟩ := ih; exact ⟨r, .up h1 h2 h3, h4⟩
theorem Und.home {b r} (h : Und m b r) (hr : Home m tg r) : Home m tg b := by
  induction h with
  | refl => exact hr
  | up h1 h2 _ ih => exact .up h1 h2 (ih hr)
theorem Und.home_up {b r} (h : Und m b r) (hb : Home m tg b) : Home m tg r := by
  induction h with
  | refl => exact hb
  | up h1 _ _ ih => exact ih (hb.parent h1)
theorem Und.trans {a b c} (h : Und m a b) (h' : Und m b c) : Und m a c := by
  induction h with
  | refl => exact h'
  | up h1 h2 _ ih => exact .up h1 h2 (ih h')
theorem Und.own_eq {a r} (h : Und m a r) (ha : par m a = none) : a = r := by
  cases h with
  | refl => rfl
  | up h _ _ => rw [ha] at h; cases h
/-- Only one way passes just below an `x` that has its own packet. -/
theorem Und.unique {z y c x} (h : Und m z y) (h' : Und m z c) (hx : par m x = none) (hy : par m y = some x)
    (hc : par m c = some x) : y = c := by
  have key : ∀ {y c}, Und m y c → par m y = some x → par m c = some x → y = c := fun h hy hc => by
    cases h with
    | refl => rfl
    | up h1 _ h3 => rw [hy] at h1; cases h1; have := h3.own_eq hx; subst this; rw [hx] at hc; cases hc
  induction h with
  | refl => exact key h' hy hc
  | up h1 h2 h3 ih =>
    cases h' with
    | refl => exact (key (.up h1 h2 h3) hc hy).symm
    | up h4 _ h5 => rw [h1] at h4; cases h4; exact ih h5 hy
/-- It leads to only one node that has its own packet. -/
theorem Und.top_eq {z r r'} (h : Und m z r) (h' : Und m z r') (hr : par m r = none) (hr' : par m r' = none) : r = r' := by
  induction h with
  | refl => exact h'.own_eq hr
  | up h1 _ _ ih =>
    cases h' with
    | refl => rw [hr'] at h1; cases h1
    | up h4 _ h5 => rw [h1] at h4; cases h4; exact ih h5 hr
theorem Und.under {z c r} (h : Und m z c) (h' : Und m z r) (hr : par m r = none) : Und m c r := by
  induction h with
  | refl => exact h'
  | up h1 _ _ ih =>
    cases h' with
    | refl => rw [hr] at h1; cases h1
    | up h4 _ h5 => rw [h1] at h4; cases h4; exact ih h5

/-- From `m` to `m1`: the nodes in `D` have their own packets, with the same slots, and the others do not change. -/
structure Cut (m m1 : Mem n α) (D : Fin n → Prop) : Prop where
  on : ∀ b, D b → ∃ q q', Latest m b q ∧ (m1.link b).content = .own q' ∧ q'.sub = q.sub
  off : ∀ b, ¬ D b → m1.link b = m.link b
  next : m.next ≤ m1.next
  ids : ∀ b, m1.link b = m.link b ∨ m.next ≤ (m1.link b).id
  new : ∀ b, D b → m.next ≤ (m1.link b).id

theorem Cut.refl : Cut m m (fun _ => False) :=
  ⟨fun _ h => h.elim, fun _ _ => rfl, Nat.le_refl _, fun _ => .inl rfl, fun _ h => h.elim⟩
theorem Cut.set (h : Cut m m1 D) {a q q'} (hq : Latest m a q) (hs : q'.sub = q.sub) :
    Cut m (m1.set a (.own q')) (fun b => D b ∨ b = a) where
  on b hb := by
    by_cases e : b = a
    · subst e; exact ⟨q, q', hq, by rw [set_same], hs⟩
    · rw [set_ne e]; exact h.on b (hb.resolve_right e)
  off b hb := by rw [set_ne fun e => hb (.inr e)]; exact h.off b fun h => hb (.inl h)
  next := by rw [next_set]; exact Nat.le_succ_of_le h.next
  ids b := by
    by_cases e : b = a
    · subst e; rw [set_same]; exact .inr h.next
    · rw [set_ne e]; exact h.ids b
  new b hb := by
    by_cases e : b = a
    · subst e; rw [set_same]; exact h.next
    · rw [set_ne e]; exact h.new b (hb.resolve_right e)
theorem Cut.congr {D' : Fin n → Prop} (h : Cut m m1 D) (e : ∀ b, D b ↔ D' b) : Cut m m1 D' := by
  have : D = D' := funext fun b => propext (e b)
  subst this; exact h

theorem Cut.par_on (h : Cut m m1 D) {b} (hb : D b) : par m1 b = none := by
  obtain ⟨_, _, _, h, _⟩ := h.on b hb; exact par_own h
theorem Cut.par_off (h : Cut m m1 D) {b} (hb : ¬ D b) : par m1 b = par m b := by unfold par; rw [h.off b hb]
theorem Cut.latest (h : Cut m m1 D) {b r} (hb : Latest m b r) (hd : ¬ D b) : Latest m1 b r := by
  induction hb with
  | own h1 => exact .own (by rw [h.off _ hd]; exact h1)
  | @inside a p keep r q h1 h2 h3 ih =>
    by_cases e : D p
    · obtain ⟨q0, q', h4, h5, h6⟩ := h.on p e
      cases h2.det h4; exact .inside (by rw [h.off _ hd]; exact h1) (.own h5) (h6 ▸ h3)
    · exact .inside (by rw [h.off _ hd]; exact h1) (ih e) h3
  | @kept a p q r h1 h2 h3 ih =>
    by_cases e : D p
    · obtain ⟨q0, q', h4, h5, h6⟩ := h.on p e
      cases h2.det h4; exact .kept (by rw [h.off _ hd]; exact h1) (.own h5) fun s => h6 ▸ h3 s
    · exact .kept (by rw [h.off _ hd]; exact h1) (ih e) h3
theorem Cut.kept (h : Cut m m1 D) (hl : ∀ a, ∃ q, Latest m a q) {b} : Kept m1 b ↔ Kept m b ∧ ¬ D b := by
  constructor
  · rintro ⟨p, r, h1, h2, h3⟩
    have hb : ¬ D b := fun e => by rw [h.par_on e] at h1; cases h1
    rw [h.par_off hb] at h1
    obtain ⟨r0, h4⟩ := hl p
    refine ⟨⟨p, r0, h1, h4, ?_⟩, hb⟩
    by_cases e : D p
    · obtain ⟨q0, q', h5, h6, h7⟩ := h.on p e
      cases h4.det h5; cases h2.det (.own h6); exact fun s => h7 ▸ h3 s
    · cases h2.det (h.latest h4 e); exact h3
  · rintro ⟨⟨p, r, h1, h2, h3⟩, hb⟩
    refine ⟨p, ?_⟩
    rw [h.par_off hb]
    by_cases e : D p
    · obtain ⟨q0, q', h5, h6, h7⟩ := h.on p e
      cases h2.det h5; exact ⟨q', h1, .own h6, fun s => h7 ▸ h3 s⟩
    · exact ⟨r, h1, h.latest h2 e, h3⟩
theorem Cut.mono (h : Cut m m1 D) (hl : ∀ a, ∃ q, Latest m a q) (h1 : ∀ b, D b → Home m tg b → tg1 b)
    (h2 : ∀ b, ¬ D b → tg b → tg1 b) : Mono m tg m1 tg1 where
  kept b hb := ((h.kept hl).mp hb).1
  home b hb := by
    induction hb with
    | @own b h3 h4 =>
      by_cases e : D b
      · exact .own (h.par_on e) (h1 b e (.own h3 h4))
      · exact .own ((h.par_off e).trans h3) (h2 b e h4)
    | @up b p h3 h4 h5 ih =>
      by_cases e : D b
      · exact .own (h.par_on e) (h1 b e (.up h3 h4 h5))
      · exact .up ((h.par_off e).trans h3) (fun h' => h4 ((h.kept hl).mp h').1) ih
  own b hb := .inl (by
    by_cases e : D b
    · exact h.par_on e
    · exact (h.par_off e).trans hb)
  drop b h3 h4 := .inl (by
    by_cases e : D b
    · exact h.par_on e
    · exact absurd ((h.kept hl).mpr ⟨h3, e⟩) h4)
  next := h.next
  ids := h.ids

/-- What is `Home` after the taking out was so before, or is below the newly tagged `c`. -/
theorem Cut.home_new (h : Cut m m1 D) (hl : ∀ a, ∃ q, Latest m a q) {c} (h1 : ∀ b, D b → b ≠ c → tg1 b → Home m tg b ∧ ¬ Und m b c)
    (h2 : ∀ b, ¬ D b → tg1 b → tg b) (hc : D c) {b} (hb : Home m1 tg1 b) : (Home m tg b ∧ ¬ Und m b c) ∨ Und m1 b c := by
  induction hb with
  | @own b h3 h4 =>
    by_cases e : b = c
    · subst e; exact .inr .refl
    · by_cases e' : D b
      · exact .inl (h1 b e' e h4)
      · rw [h.par_off e'] at h3
        exact .inl ⟨.own h3 (h2 b e' h4), fun h => e (h.own_eq h3)⟩
  | @up b p h3 h4 h5 ih =>
    have e : ¬ D b := fun e => by rw [h.par_on e] at h3; cases h3
    have h4' : ¬ Kept m b := fun h' => h4 ((h.kept hl).mpr ⟨h', e⟩)
    have h3' := h3; rw [h.par_off e] at h3'
    refine ih.imp (fun ih => ⟨.up h3' h4' ih.1, fun h => ?_⟩) (.up h3 h4)
    cases h with
    | refl => exact e hc
    | up h _ h'' => rw [h3'] at h; cases h; exact ih.2 h''
end

/-! ## Closed -/

/-- All children of `b` are `Home`. -/
def Closed (w : World n α) (m : Mem n α) (tg : Fin n → Prop) (b : Fin n) : Prop := ∀ c, w.kid b c = true → Home m tg c

theorem Closed.mono {w : World n α} {m m' : Mem n α} {tg tg' b} (h : Closed w m tg b) (h' : ∀ c, Home m tg c → Home m' tg' c) :
    Closed w m' tg' b := fun c hc => h' c (h c hc)

section
variable {m : Mem n α} {g : Ghost n k} {w : World n α} {tg : Fin n → Prop}

/-- If the packet of `c` is complete and `c` is `Home`, everything below is closed. -/
theorem closed_of (hm : MemInv m g w) {c q} (hq : Latest m c q) (hf : q.missing = false) (hc : Home m tg c) {b}
    (hb : Und m b c) : Closed w m tg b := by
  have h1 : ∃ l r, q.get l = some r ∧ dest c l = b := by
    induction hb with
    | refl => exact ⟨[], q, by simp, rfl⟩
    | @up b p _ h1 h2 _ ih =>
      obtain ⟨l, r, h3, h4⟩ := ih hq hc
      have h5 := hm.get_latest hq hf l r h3
      rw [h4] at h5
      have : ∃ s, r.sub b = .pkt s := Classical.byContradiction fun h => h2 ⟨p, r, h1, h5, fun s e => h ⟨s, e⟩⟩
      obtain ⟨s, h6⟩ := this
      exact ⟨l ++ [b], s, get_snoc h3 h6, dest_snoc⟩
  have h2 : ∀ l r, q.get l = some r → Home m tg (dest c l) := by
    intro l
    induction l using snoc_ind with
    | h0 => intro r _; exact hc
    | h1 l d ih =>
      intro r h'
      obtain ⟨r0, h1, h2⟩ := get_snoc_some h'
      obtain ⟨h3, h4⟩ := hm.inside hq hf l r0 h1
      obtain ⟨⟨keep, h5⟩, _⟩ := hm.settled _ _ h3 h4 d r h2
      rw [dest_snoc]
      refine .up (par_ref h5) ?_ (ih r0 h1)
      rintro ⟨p, r', h6, h7, h8⟩
      rw [par_ref h5] at h6; cases h6; cases h7.det h3; exact h8 _ h2
  obtain ⟨l, r, h3, h4⟩ := h1
  intro d hd
  have h5 := hm.get_latest hq hf l r h3
  rw [h4] at h5
  rw [← hm.kid h5, kid_iff] at hd
  rcases slot_cases (r.sub d) with e | e | ⟨s, e⟩
  · exact absurd e hd
  · obtain ⟨l', r', h6, h7⟩ := (hm.latest_wf hq).gate hf l r d h3 e
    exact h7 ▸ h2 l' r' h6
  · have := h2 _ _ (get_snoc h3 e); rwa [dest_snoc] at this
end

/-! ## What `bundle()` may do -/

variable {rk : Fin n → Nat}

/-- What a `bundle()` up to the rank `R` may change while the number of gaps stays the same.  `E`: the nodes that are
exceptions. -/
structure Calm (rk : Fin n → Nat) (R : Nat) (E : Fin n → Prop) (L L' : Live n α) : Prop where
  /-- The outer nodes in progress do not change. -/
  top : ∀ r, par L.mem r = none → L.tg r → R < rk r → L'.mem.link r = L.mem.link r
  /-- Nor do the parents of the nodes below them. -/
  under : ∀ b r, Und L.mem b r → par L.mem r = none → L.tg r → R < rk r → par L'.mem b = par L.mem b
  /-- There are no more nodes with a tag and their own packet than before. -/
  tag : ∀ b, ¬ E b → L'.tg b → par L'.mem b = none → L'.mem.link b = L.mem.link b
  /-- If nothing was taken out of another parent, the nodes that changed are in a parent, and tagged. -/
  put : L'.moved = L.moved → ∀ b, ¬ E b → L'.mem.link b = L.mem.link b ∨
    (L'.tg b ∧ ∃ p, par L'.mem b = some p ∧ (rk p ≤ R ∨ par L.mem b = some p))

/-- What always holds. -/
structure Core (rk : Fin n → Nat) (R : Nat) (L L' : Live n α) : Prop where
  mono : Mono L.mem L.tg L'.mem L'.tg
  me : L'.me = L.me
  tags : ∀ b, L'.mem.link b = L.mem.link b → (L'.tg b ↔ L.tg b)
  moved : L.moved ≤ L'.moved
  less : L'.moved ≠ L.moved → mu L'.mem L'.tg < mu L.mem L.tg
  /-- A node of a rank above `R` with its own packet keeps having it, and its slots do not change. -/
  subs : ∀ b q, (L.mem.link b).content = .own q → R < rk b → ∃ q', (L'.mem.link b).content = .own q' ∧ q'.sub = q.sub

structure Rel (rk : Fin n → Nat) (R : Nat) (E : Fin n → Prop) (L L' : Live n α) : Prop extends Core rk R L L' where
  calm : kap L'.mem = kap L.mem → Calm rk R E L L'

theorem Rel.kap {R E} {L L' : Live n α} (h : Rel rk R E L L') : kap L'.mem ≤ kap L.mem := h.mono.kap
theorem Rel.mu {R E} {L L' : Live n α} (h : Rel rk R E L L') : mu L'.mem L'.tg ≤ mu L.mem L.tg := h.mono.mu

/-- No number is used twice, so nothing comes back. -/
theorem ids_back {m m1 m2 : Mem n α} (ho : ∀ a, (m.link a).id < m.next) (hn : m.next ≤ m1.next)
    (h : ∀ b, m1.link b = m.link b ∨ m.next ≤ (m1.link b).id) (h' : ∀ b, m2.link b = m1.link b ∨ m1.next ≤ (m2.link b).id)
    {b} (e : m2.link b = m.link b) : m1.link b = m.link b ∧ m2.link b = m1.link b := by
  have h1 := ho b
  rcases h' b with h2 | h2
  · rcases h b with h3 | h3
    · exact ⟨h3, h2⟩
    · rw [← h2, e] at h3; omega
  · rw [e] at h2; omega

theorem Rel.refl {R E} {L : Live n α} : Rel rk R E L L :=
  ⟨⟨.refl, rfl, fun _ _ => .rfl, Nat.le_refl _, fun h => absurd rfl h, fun _ q h _ => ⟨q, h, rfl⟩⟩, fun _ =>
    ⟨fun _ _ _ _ => rfl, fun _ _ _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ => .inl rfl⟩⟩

theorem Und.keep {R E} {L L' : Live n α} (h : Mono L.mem L.tg L'.mem L'.tg) (hc : Calm rk R E L L') {b r} (hb : Und L.mem b r)
    (h1 : par L.mem r = none) (h2 : L.tg r) (h3 : R < rk r) : Und L'.mem b r := by
  induction hb with
  | refl => exact .refl
  | up h4 h5 h6 ih =>
    exact .up ((hc.under _ _ (.up h4 h5 h6) h1 h2 h3).trans h4) (fun h' => h5 (h.kept _ h')) (ih h1 h2 h3)

theorem Core.trans {R R'} {L L1 L2 : Live n α} (ho : ∀ a, (L.mem.link a).id < L.mem.next)
    (h : Core rk R L L1) (h' : Core rk R' L1 L2) (hR : R' ≤ R) : Core rk R L L2 where
  mono := h.mono.trans h'.mono
  me := h'.me.trans h.me
  tags b e := by
    obtain ⟨h1, h2⟩ := ids_back ho h.mono.next h.mono.ids h'.mono.ids e
    exact (h'.tags b h2).trans (h.tags b h1)
  moved := Nat.le_trans h.moved h'.moved
  less e := by
    by_cases e1 : L1.moved = L.moved
    · exact Nat.lt_of_lt_of_le (h'.less fun e2 => e (e2.trans e1)) h.mono.mu
    · exact Nat.lt_of_le_of_lt h'.mono.mu (h.less e1)
  subs b q h1 h2 := by
    obtain ⟨q1, h3, h4⟩ := h.subs b q h1 h2
    obtain ⟨q2, h5, h6⟩ := h'.subs b q1 h3 (by omega)
    exact ⟨q2, h5, h6.trans h4⟩

theorem Core.rel {R E} {L L' : Live n α} (h : Core rk R L L') (hk : KameLive.kap L'.mem ≠ KameLive.kap L.mem) : Rel rk R E L L' :=
  { h with calm := fun e => absurd e hk }

theorem Rel.comp {R R' E0 E' E} {L L1 L2 : Live n α} (ho : ∀ a, (L.mem.link a).id < L.mem.next)
    (h : Rel rk R E0 L L1) (h' : Rel rk R' E' L1 L2) (hR : R' ≤ R)
    (hE : KameLive.kap L2.mem = KameLive.kap L.mem → ∀ b, ¬ E b → ¬ E' b ∧ (E0 b → par L1.mem b = none ∧ L2.mem.link b ≠ L1.mem.link b)) : Rel rk R E L L2 where
  toCore := h.toCore.trans ho h'.toCore hR
  calm e := by
    have e1 : KameLive.kap L1.mem = KameLive.kap L.mem := Nat.le_antisymm h.kap (e ▸ h'.kap)
    have e2 : KameLive.kap L2.mem = KameLive.kap L1.mem := e.trans e1.symm
    have hc := h.calm e1; have hc' := h'.calm e2
    have top : ∀ r, par L.mem r = none → L.tg r → R < rk r → par L1.mem r = none ∧ L1.tg r := fun r h1 h2 h3 =>
      ⟨by unfold par; rw [hc.top r h1 h2 h3]; exact h1, (h.tags r (hc.top r h1 h2 h3)).mpr h2⟩
    refine ⟨fun r h1 h2 h3 => ?_, fun b r hb h1 h2 h3 => ?_, fun b hb h1 h2 => ?_, fun e3 b hb => ?_⟩
    · obtain ⟨h4, h5⟩ := top r h1 h2 h3
      exact (hc'.top r h4 h5 (by omega)).trans (hc.top r h1 h2 h3)
    · obtain ⟨h4, h5⟩ := top r h1 h2 h3
      exact (hc'.under b r (hb.keep h.mono hc h1 h2 h3) h4 h5 (by omega)).trans (hc.under b r hb h1 h2 h3)
    · obtain ⟨h3, h4⟩ := hE e b hb
      have h5 := hc'.tag b h3 h1 h2
      have h6 : ¬ E0 b := fun h => (h4 h).2 h5
      refine h5.trans (hc.tag b h6 ((h'.tags b h5).mp h1) ?_)
      unfold par at h2 ⊢; rw [← h5]; exact h2
    · obtain ⟨h3, h4⟩ := hE e b hb
      have h5 := h.moved; have h6 := h'.moved
      have m1 : L1.moved = L.moved := by omega
      have m2 : L2.moved = L1.moved := by omega
      rcases hc'.put m2 b h3 with h7 | ⟨h7, p, h8, h9⟩
      · have h10 : ¬ E0 b := fun h => (h4 h).2 h7
        rcases hc.put m1 b h10 with h11 | ⟨h11, p, h12, h13⟩
        · exact .inl (h7.trans h11)
        · exact .inr ⟨(h'.tags b h7).mpr h11, p, by unfold par at h12 ⊢; rw [h7]; exact h12, h13⟩
      · refine .inr ⟨h7, p, h8, ?_⟩
        rcases h9 with h9 | h9
        · exact .inl (by omega)
        · by_cases h10 : E0 b
          · rw [(h4 h10).1] at h9; cases h9
          · rcases hc.put m1 b h10 with h11 | ⟨_, p', h12, h13⟩
            · right; unfold par at h9 ⊢; rw [← h11]; exact h9
            · rw [h12] at h9; cases h9; exact h13

/-- More exceptions are fine. -/
theorem Rel.weaken {R E E'} {L L' : Live n α} (h : Rel rk R E L L') (hE : ∀ b, E b → E' b) : Rel rk R E' L L' :=
  { h with calm := fun e => { (h.calm e) with
      tag := fun b hb => (h.calm e).tag b fun h => hb (hE b h)
      put := fun e' b hb => (h.calm e).put e' b fun h => hb (hE b h) } }
theorem Rel.raise {R R' E} {L L' : Live n α} (h : Rel rk R E L L') (hR : R ≤ R') : Rel rk R' E L L' :=
  { h with
    subs := fun b q h1 h2 => h.subs b q h1 (by omega)
    calm := fun e => { (h.calm e) with
      top := fun r h1 h2 h3 => (h.calm e).top r h1 h2 (by omega)
      under := fun b r hb h1 h2 h3 => (h.calm e).under b r hb h1 h2 (by omega)
      put := fun e' b hb => ((h.calm e).put e' b hb).imp id fun ⟨h1, p, h2, h3⟩ => ⟨h1, p, h2, h3.imp (by omega) id⟩ } }

theorem SameBut.rel [DecidableEq α] {R E} {L L' : Live n α} (h : SameBut L L') : Rel rk R E L L' := by
  refine ⟨⟨by rw [h.mem, h.tg]; exact .refl, h.me, fun _ _ => by rw [h.tg], by rw [h.moved]; exact Nat.le_refl _,
    fun e => absurd h.moved e, fun b q h1 _ => ⟨q, by rw [h.mem]; exact h1, rfl⟩⟩, fun _ => ⟨?_, ?_, ?_, ?_⟩⟩
  · intros; rw [h.mem]
  · intros; rw [h.mem]
  · intros; rw [h.mem]
  · intros; left; rw [h.mem]

/-- With the same κ, parents and tags, no more nodes are `Home`. -/
theorem Mono.home_back {m m' : Mem n α} {tg tg' : Fin n → Prop} (h : Mono m tg m' tg') (e : KameLive.kap m' = KameLive.kap m)
    (hp : ∀ b, par m' b = par m b) (ht : ∀ b, par m b = none → tg' b → tg b) {b} (hb : Home m' tg' b) : Home m tg b := by
  induction hb with
  | own h1 h2 => rw [hp] at h1; exact .own h1 (ht _ h1 h2)
  | up h1 h2 _ ih => rw [hp] at h1; exact .up h1 (fun h' => h2 ((h.kept_iff e _).mpr h')) ih

/-- What is tagged and in a parent is `Home`: how that is preserved. -/
theorem T2.of {L L1 : Live n α} (h : T2 L) (hm : ∀ b, L.H b → L1.H b)
    (hc : ∀ a, (L1.mem.link a = L.mem.link a ∧ (L1.tg a → L.tg a)) ∨ par L1.mem a = none ∨ L1.H a) : T2 L1 := fun a h1 h2 => by
  rcases hc a with ⟨h3, h4⟩ | h3 | h3
  · exact hm a (h a (h4 h1) (by unfold par at h2 ⊢; rw [← h3]; exact h2))
  · exact absurd h3 h2
  · exact h3

end KameLive
