import KameDag.Rely
/-!
Proof (4): the invariant of the local variables of a thread, and that a step of another thread does not break it.
No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

/-! ## `bundle()` -/

/-- The child `c` was collected on seeing the wrapper `w`.  If the slot is null, `c` was in another parent. -/
def Got (F : Frame n α) (c : Fin n) (w : Wrap n α) : Prop :=
  (F.new.sub c = .null ∧ ∃ p keep, w.content = .ref p keep ∧ p ≠ F.node) ∨
  ∃ s, F.new.sub c = .pkt s ∧ WF c s ∧ (w.content = .own s ∨ ∃ keep, w.content = .ref F.node keep)

/-- A child `c` that has been collected. -/
def Took (t : Fin k) (m : Mem n α) (g : Ghost n k) (F : Frame n α) (c : Fin n) : Prop :=
  ∃ w, F.org c = some w ∧ Got F c w ∧ (∀ s, F.new.sub c = .pkt s → m.link c = w → Settled m g c s) ∧
    (m.link c = w ∨ g.oth t F.node < (m.link c).id) ∧
    ∀ keep, (m.link c).content = .ref F.node keep → ∃ s, F.new.sub c = .pkt s ∧ Latest m c s

/-- A `bundle()` that is collecting (Phase 1). -/
structure FrameC (t : Fin k) (m : Mem n α) (g : Ghost n k) (F : Frame n α) : Prop where
  old : F.sup.id < m.next
  orgOld : ∀ c w, F.org c = some w → w.id < m.next
  own : ∃ qs, F.sup.content = .own qs ∧ F.new.val = qs.val ∧ F.new.kid = qs.kid ∧
    ∀ c, F.done c = false → F.new.sub c = qs.sub c
  took : m.link F.node = F.sup → ∀ c, F.new.kid c = true → F.done c = true → Took t m g F c
  again : m.link F.node = F.sup → ∀ c w, F.new.kid c = true → F.done c = false → F.org c = some w →
    m.link c = w → Got F c w ∧ ∀ s, F.new.sub c = .pkt s → Settled m g c s

/-- A `bundle()` that is making the children say that their packets are in the parent (Phase 3). -/
structure FrameP (t : Fin k) (m : Mem n α) (g : Ghost n k) (F : Frame n α) : Prop where
  old : F.sup.id < m.next
  orgOld : ∀ c w, F.org c = some w → w.id < m.next
  own : F.sup.content = .own F.new
  miss : F.new.missing = true
  stamp : F.new.stamp = 0
  kids : ∀ c, F.new.kid c = true → ∃ w, F.org c = some w ∧ Got F c w ∧ ∀ s, F.new.sub c = .pkt s →
    (F.done c = false → m.link c = w → Held t m g c F.node s ∧ Settled m g c s) ∧
    (F.done c = true → m.link F.node = F.sup →
      (∃ keep, (m.link c).content = .ref F.node keep) ∧ F.sup.id < (m.link c).id)

/-- The wrapper `w` of `c`, which is in some parent, was read.  If `w` does not say `F` and `F` is as it was,
`c` is not in `F` yet. -/
def Away (t : Fin k) (m : Mem n α) (g : Ghost n k) (F : Frame n α) (c : Fin n) (w : Wrap n α) : Prop :=
  w.id < m.next ∧ (∃ p keep, w.content = .ref p keep) ∧ (m.link F.node = F.sup →
    (m.link c = w ∨ g.oth t F.node < (m.link c).id) ∧
    (w.content.parent ≠ some F.node → ∀ keep, (m.link c).content ≠ .ref F.node keep))

/-- The calls of `bundle()` around this one, which is bundling `x`. -/
def Stack (t : Fin k) (m : Mem n α) (g : Ghost n k) (tx : Tx n α) : Fin n → List (Frame n α) → Prop
  | x, [] => x = tx.node
  | x, F :: outer => F.new.kid x = true ∧ FrameC t m g F ∧ Stack t m g tx F.node outer

/-! ## Local variables up to the commit -/

/-- `K` is the children of the nodes in `old`. -/
def KidsOf (x : Fin n) (old : Packet n α) (K : Fin n → Fin n → Bool) : Prop :=
  ∀ l r, old.get l = some r → r.kid = K (dest x l)

/-- `new` is `old` with the values `v` written and the changes `ops` done.  `R` is the released children. -/
structure Shape (x : Fin n) (v : Fin n → α) (old new : Packet n α) (ops : List (Op n))
    (R : List (Fin n × Fin n × Packet n α)) : Prop where
  rel : ∀ N K, KidsOf x old K → From N R v (applyOps x ops K) x old new
  wf : WF x new
  rwf : ∀ p c s, (p, c, s) ∈ R → WF c s
  gone : ∀ p c s, (p, c, s) ∈ R → ∀ l r s', dest x l = p → new.get l = some r → r.sub c ≠ .pkt s'
  out : ∀ K d, (∀ l r, old.get l = some r → dest x l ≠ d) → applyOps x ops K d = K d

/-- Every released child has its packet left with it (if the packet of the root is still `old`). -/
def GoneAll (m : Mem n α) (g : Ghost n k) (x : Fin n) (old : Packet n α)
    (R : List (Fin n × Fin n × Packet n α)) : Prop :=
  ∀ p c s, (p, c, s) ∈ R → ∃ l r, dest x l = p ∧ old.get l = some r ∧ Gone m g p c s r

def SnapOK (x : Fin n) (old : Packet n α) : Prop := old.missing = false ∧ WF x old ∧ Once x old

/-- Releasing the child `c` at the end of `path`.  `total` is all the changes, `ops` those still to do. -/
def Rel (m : Mem n α) (g : Ghost n k) (x : Fin n) (v : Fin n → α) (old new : Packet n α)
    (path : List (Fin n)) (c : Fin n) (keep : Packet n α) (ops total : List (Op n)) : Prop :=
  ∃ done R, total = done ++ ops ∧ Shape x v old new done ((dest x path, c, keep) :: R) ∧ GoneAll m g x old R ∧
    (∀ s, (dest x path, c, s) ∉ R) ∧
    (∀ l1 l2 r, path = l1 ++ l2 → new.get l1 = some r → r.stamp = 0) ∧
    (∀ l1 d l2 r, path = l1 ++ d :: l2 → new.get l1 = some r → ∃ s, r.sub d = .pkt s) ∧
    ∃ r s, old.get path = some r ∧ r.sub c = .pkt s

def CommitInv (m : Mem n α) (g : Ghost n k) (tx : Tx n α) (old next : Packet n α) (goal : Goal n α) : Prop :=
  match tx with
  | .single _ _ => True
  | .tree x f total => SnapOK x old ∧ match goal with
    | .done => ∃ R, Shape x (f (old.view x)) old next total R ∧ GoneAll m g x old R
    | .unload u => next = old ∧ u.wrap.id < m.next ∧ u.p = dest x u.path ∧
        Rel m g x (f (old.view x)) old u.new u.path u.c u.keep u.ops total

def UnloadInv (m : Mem n α) (g : Ghost n k) (tx : Tx n α) (old : Packet n α) (u : Unload n α) : Prop :=
  match tx with
  | .single _ _ => False
  | .tree x f total => SnapOK x old ∧ u.wrap.id < m.next ∧ u.p = dest x u.path ∧
      Rel m g x (f (old.view x)) old u.new u.path u.c u.keep u.ops total ∧
      (∃ r, old.get u.path = some r ∧ Stamped m u.p r) ∧
      (m.link u.c = u.wrap → Pend m g u.c u.p)

/-! ## Local variables while walking up the parents -/

def Why.start : Why n α → Fin n
  | .snapshot tx | .promote tx | .commit tx _ _ _ => tx.node
  | .collect _ _ _ c _ => c

def WhyInv (t : Fin k) (m : Mem n α) (g : Ghost n k) : Why n α → Prop
  | .snapshot _ | .promote _ => True
  | .commit tx old next goal => CommitInv m g tx old next goal
  | .collect tx outer F c w => F.new.kid c = true ∧ FrameC t m g F ∧ Stack t m g tx F.node outer ∧ Away t m g F c w

/-- From `p` down, linked by the wrappers read, ending at `z`. -/
def Route (m : Mem n α) (z : Fin n) : Fin n → List (Fin n × Wrap n α) → Prop
  | p, [] => p = z
  | p, (a, w) :: rest => w.id < m.next ∧ (∃ keep, w.content = .ref p keep) ∧
      (∀ s, w.content.packet = some s → WF a s) ∧ Route m z a rest

/-- The level that one step of `check` finds. -/
def found (up : Level n α) (a : Fin n) (w : Wrap n α) : Option (Level n α) :=
  match up.pkt.sub a, w.content with
  | .pkt s, _ => some ⟨a, w, s, false⟩
  | _, .ref _ (some s) => some ⟨a, w, s, true⟩
  | _, _ => none

/-- If the remaining wrappers are all as they were read, every level down to the last is found, and `Φ` holds for
the last. -/
def Walk (m : Mem n α) (g : Ghost n k) (Φ : Level n α → Prop) : Level n α → List (Fin n × Wrap n α) → Prop
  | _, [] => True
  | up, (a, w) :: rest => m.link a = w → ∃ lv, found up a w = some lv ∧
      (lv.root = true → Out m g a up.node lv.pkt) ∧ (rest = [] → Φ lv) ∧ Walk m g Φ lv rest

def Leaf : Why n α → Level n α → Prop
  | .snapshot tx, lv => lv.pkt.missing = false → Once tx.node lv.pkt
  | _, _ => True

def Level.entry (l : Level n α) : Entry n α := ⟨l.node, l.wrap, l.pkt.markKids⟩

/-- `l'` is just below the level `l`. -/
def Under (m : Mem n α) (g : Ghost n k) (l l' : Level n α) : Prop :=
  l'.wrap.id < m.next ∧ (∃ keep, l'.wrap.content = .ref l.node keep) ∧
  (l.pkt.sub l'.node = .pkt l'.pkt ∨ (m.link l'.node = l'.wrap → Out m g l'.node l.node l'.pkt))

def Chain (m : Mem n α) (g : Ghost n k) : Level n α → List (Entry n α) → Level n α → Prop
  | l, [], me => Under m g l me
  | l, e :: es, me => ∃ l', e = l'.entry ∧ Under m g l l' ∧ WF l'.node l'.pkt ∧ Chain m g l' es me

/-- The node of the level `l` may be given its own packet. -/
def Ready (t : Fin k) (m : Mem n α) (g : Ghost n k) (l : Level n α) : Prop :=
  l.wrap.id < m.next ∧ (l.wrap.content = .own l.pkt ∨ ∃ p keep, l.wrap.content = .ref p keep ∧
    (m.link l.node = l.wrap → Held t m g l.node p l.pkt ∨ Out m g l.node p l.pkt))

/-- The CASes still to do, ending with `me`. -/
def Todo (t : Fin k) (m : Mem n α) (g : Ghost n k) : List (Entry n α) → Level n α → Prop
  | [], me => Ready t m g me
  | e :: es, me => ∃ l, e = l.entry ∧ Ready t m g l ∧ WF l.node l.pkt ∧ Chain m g l es me

/-- The CASes still to do when the upper ones are left out: the first is on a released node. -/
def Skip (m : Mem n α) (g : Ghost n k) : List (Entry n α) → Level n α → Prop
  | [], me => me.wrap.id < m.next ∧ ∃ p keep, me.wrap.content = .ref p keep ∧
      (m.link me.node = me.wrap → Out m g me.node p me.pkt)
  | e :: es, me => ∃ l, e = l.entry ∧ (l.wrap.id < m.next ∧ ∃ p keep, l.wrap.content = .ref p keep ∧
      (m.link l.node = l.wrap → Out m g l.node p l.pkt)) ∧ WF l.node l.pkt ∧ Chain m g l es me

def Arrived (me : Level n α) : Why n α → Prop
  | .commit (.tree _ _ _) old _ _ => me.pkt = old
  | _ => True

/-- What holds for the local variables of a thread. -/
def PcInv (t : Fin k) (m : Mem n α) (g : Ghost n k) : Pc n α → Prop
  | .idle => True
  | .snapshot _ => True
  | .enter tx outer x w => Stack t m g tx x outer ∧ w.id < m.next ∧
      ((∃ r, w.content = .own r) ∨ ∃ p r, w.content = .ref p (some r) ∧ (m.link x = w → Out m g x p r))
  | .collect tx outer F => FrameC t m g F ∧ Stack t m g tx F.node outer
  | .phase3 tx outer F => FrameP t m g F ∧ Stack t m g tx F.node outer ∧
      ∀ F2, F2 ∈ outer → F2.node = F.node → m.link F2.node ≠ F2.sup
  | .disturbed tx F outer => FrameC t m g F ∧ Stack t m g tx F.node outer
  | .reinserted tx F outer c w => FrameC t m g F ∧ Stack t m g tx F.node outer ∧ F.new.kid c = true ∧
      F.done c = false ∧ (∀ s, F.new.sub c ≠ .pkt s) ∧ w.id < m.next ∧ ∃ r, w.content = .ref F.node (some r)
  | .release tx old new path c keep ops => match tx with
      | .single _ _ => False
      | .tree x f total => SnapOK x old ∧ Rel m g x (f (old.view x)) old new path c keep ops total
  | .commit tx old next goal => CommitInv m g tx old next goal
  | .unload tx old u => UnloadInv m g tx old u
  | .climb why path => WhyInv t m g why ∧ path ≠ [] ∧ ∃ p, Route m why.start p path
  | .check why up opt req todo => WhyInv t m g why ∧ todo ≠ [] ∧ Route m why.start up.node todo ∧ WF up.node up.pkt ∧
      Todo t m g (opt ++ req) up ∧ (opt ≠ [] → Skip m g req up) ∧ Walk m g (Leaf why) up todo
  | .unbundle why opt req me => WhyInv t m g why ∧ me.node = why.start ∧ WF me.node me.pkt ∧ me.wrap.id < m.next ∧
      Todo t m g (opt ++ req) me ∧ (opt ≠ [] → Skip m g req me) ∧ (me.root = true → req = []) ∧ Arrived me why
  | .crashed => False

/-! ## A step of another thread does not break it -/

section
variable {m m' : Mem n α} {g g' : Ghost n k} {w : World n α} {t τ : Fin k}

/-- If an old wrapper is there, it was there before. -/
theorem Rely.old (hr : Rely t τ m g m' g') {b : Fin n} {w : Wrap n α} (h : m'.link b = w) (hw : w.id < m.next) :
    m.link b = w ∧ m'.link b = m.link b := by
  rcases hr.link b with e | e
  · exact ⟨e ▸ h, e⟩
  · rw [h] at e; exact absurd hw (Nat.not_lt.mpr e)

theorem Rely.lt (hr : Rely t τ m g m' g') {i : Nat} (h : i < m.next) : i < m'.next := Nat.lt_of_lt_of_le h hr.next

/-- The changes to the wrappers of the children are harmless to the `bundle()` of `p`. -/
def RefOK (τ : Fin k) (m : Mem n α) (g : Ghost n k) (m' : Mem n α) (p : Fin n) : Prop :=
  ∀ c keep, m'.link c ≠ m.link c → (m'.link c).content = .ref p keep →
    ∃ s, Latest m' c s ∧ Latest m c s ∧ (((m.link c).content = .own s ∧ (m.link c).id < g.oth τ p) ∨
      ∃ keep', (m.link c).content = .ref p keep')

/-- Packets that are up to date stay so. -/
theorem Settled.stable (hr : Rely t τ m g m' g') {p : Fin n} {r : Packet n α} (hl : m'.link p = m.link p)
    (hp : Latest m p r) (h : Settled m g p r) : Settled m' g' p r := fun c s hc => by
  obtain ⟨h1, h2⟩ := h c s hc
  obtain ⟨h3, h4⟩ := hr.child p r c s hp hc h1 h2
  rw [hr.opn p hl]; exact ⟨h3, Nat.lt_of_lt_of_le h2 h4⟩

/-- The wrapper of `c` has not changed since it was collected, or what changed it is newer than the slots of `p`. -/
theorem Rely.newer (hm : MemInv m g w) (hr : Rely t τ m g m' g') {p c : Fin n} {w' : Wrap n α}
    (hp : m'.link p = m.link p) (h : m.link c = w' ∨ g.oth τ p < (m.link c).id) :
    m'.link c = w' ∨ g'.oth τ p < (m'.link c).id := by
  rw [hr.oth _ hp]
  rcases hr.link c with e | e
  · rw [e]; exact h
  · exact .inr (Nat.lt_of_lt_of_le (Nat.lt_of_le_of_lt (Nat.le_trans (hm.oth τ p) (hm.opn p)) (hm.old p)) e)

theorem Away.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {F : Frame n α} (hF : F.sup.id < m.next)
    (href : m.link F.node = F.sup → m'.link F.node = F.sup → RefOK τ m g m' F.node) {c : Fin n} {w' : Wrap n α}
    (h : Away τ m g F c w') : Away τ m' g' F c w' := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨hr.lt h1, h2, fun hl => ?_⟩
  obtain ⟨hs, hp⟩ := hr.old hl hF
  obtain ⟨h4, h5⟩ := h3 hs
  refine ⟨hr.newer hm hp h4, fun hw keep hk => ?_⟩
  by_cases hc : m'.link c = m.link c
  · exact h5 hw keep (hc ▸ hk)
  · obtain ⟨s, _, _, ⟨h6, h7⟩ | ⟨keep', h6⟩⟩ := href hs hl c keep hc hk
    · rcases h4 with h4 | h4
      · obtain ⟨_, _, h2⟩ := h2; rw [h4, h2] at h6; cases h6
      · exact Nat.lt_asymm h4 h7
    · exact h5 hw keep' h6

theorem FrameC.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {F : Frame n α}
    (href : m.link F.node = F.sup → m'.link F.node = F.sup → RefOK τ m g m' F.node)
    (h : FrameC τ m g F) : FrameC τ m' g' F := by
  refine ⟨hr.lt h.old, fun c w hw => hr.lt (h.orgOld c w hw), h.own, fun hs c hk hd => ?_, fun hs c w hk hd ho hw => ?_⟩
  · obtain ⟨hs', hp⟩ := hr.old hs h.old
    obtain ⟨w, e1, e2, e3, e5, e6⟩ := h.took hs' c hk hd
    obtain ⟨qs, hq, _⟩ := h.own
    have hpo : (m.link F.node).content = .own qs := by rw [hs']; exact hq
    have hpo' : (m'.link F.node).content = .own qs := by rw [hs]; exact hq
    refine ⟨w, e1, e2, fun s h1 h2 => ?_, hr.newer hm hp e5, fun keep hk => ?_⟩
    · obtain ⟨h3, h4⟩ := hr.old h2 (h.orgOld c w e1)
      refine (e3 s h1 h3).stable hr h4 ?_
      rcases e2 with ⟨e2, _⟩ | ⟨s', e2, _, e4 | ⟨keep, e4⟩⟩
      · rw [h1] at e2; cases e2
      · rw [h1] at e2; cases e2; exact .own (by rw [h3]; exact e4)
      · obtain ⟨s2, h5, h6⟩ := e6 keep (by rw [h3]; exact e4)
        rw [h1] at h5; cases h5; exact h6
    · by_cases hc : m'.link c = m.link c
      · have hk0 : (m.link c).content = .ref F.node keep := hc ▸ hk
        obtain ⟨s, h1, h2⟩ := e6 keep hk0
        refine ⟨s, h1, ?_⟩
        rcases h2.of_ref hk0 (.own hpo) with h1 | ⟨h1, rfl⟩
        · exact .inside hk (.own hpo') h1
        · exact .kept hk (.own hpo') h1
      · obtain ⟨s0, h1, h2, h3⟩ := href hs' hs c keep hc hk
        rcases h3 with ⟨h3, h4⟩ | ⟨keep', h3⟩
        · rcases e5 with e5 | e5
          · rw [e5] at h3
            rcases e2 with ⟨_, _, _, e2, _⟩ | ⟨s, e2, _, e4 | ⟨_, e4⟩⟩
            · rw [h3] at e2; cases e2
            · rw [h3] at e4; cases e4; exact ⟨_, e2, h1⟩
            · rw [h3] at e4; cases e4
          · exact absurd h4 (Nat.lt_asymm e5)
        · obtain ⟨s, h4, h5⟩ := e6 keep' h3
          cases h5.det h2; exact ⟨_, h4, h1⟩
  · obtain ⟨hs', _⟩ := hr.old hs h.old
    obtain ⟨h1, h2⟩ := hr.old hw (h.orgOld c w ho)
    obtain ⟨h3, h4⟩ := h.again hs' c w hk hd ho h1
    refine ⟨h3, fun s hs1 => (h4 s hs1).stable hr h2 ?_⟩
    rcases h3 with ⟨h3, _⟩ | ⟨s', h3, _, h5 | ⟨keep, h5⟩⟩
    · rw [hs1] at h3; cases h3
    · rw [hs1] at h3; cases h3; exact .own (by rw [h1]; exact h5)
    · obtain ⟨qs, hq, _, _, h6⟩ := h.own
      exact .inside (by rw [h1]; exact h5) (.own (by rw [hs']; exact hq)) (h6 c hd ▸ hs1)

theorem FrameP.stable (hm : MemInv m g w) (ht : τ ≠ t) (hr : Rely t τ m g m' g') {F : Frame n α} (h : FrameP τ m g F) :
    FrameP τ m' g' F := by
  refine ⟨hr.lt h.old, fun c w hw => hr.lt (h.orgOld c w hw), h.own, h.miss, h.stamp, fun c hk => ?_⟩
  obtain ⟨w, e1, e2, e3⟩ := h.kids c hk
  refine ⟨w, e1, e2, fun s hc => ⟨fun hd hw => ?_, fun hd hs => ?_⟩⟩
  · obtain ⟨h1, h2⟩ := hr.old hw (h.orgOld c w e1)
    obtain ⟨h3, h4⟩ := (e3 s hc).1 hd h1
    exact ⟨hr.held ht _ _ _ h2 h3, h4.stable hr h2 h3.latest⟩
  · obtain ⟨h1, h2⟩ := hr.old hs h.old
    obtain ⟨h3, h4⟩ := (e3 s hc).2 hd h1
    obtain ⟨h5, h6⟩ := hr.child F.node F.new c s (.own (by rw [h1]; exact h.own)) hc h3
      (Nat.lt_of_le_of_lt (h1 ▸ hm.opn F.node) h4)
    exact ⟨h5, Nat.lt_of_lt_of_le h4 h6⟩

theorem Stack.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {tx : Tx n α} {outer : List (Frame n α)} :
    (∀ F, F ∈ outer → m.link F.node = F.sup → m'.link F.node = F.sup → RefOK τ m g m' F.node) →
    ∀ {x}, Stack τ m g tx x outer → Stack τ m' g' tx x outer := by
  induction outer with
  | nil => exact fun _ _ h => h
  | cons F outer ih => exact fun href _ h =>
      ⟨h.1, h.2.1.stable hm hr (href F (.head _)), ih (fun F hF => href F (.tail _ hF)) h.2.2⟩

theorem Rely.refOK (ht : τ ≠ t) (hr : Rely t τ m g m' g') (p : Fin n) : RefOK τ m g m' p :=
  fun c keep h h' => hr.ref ht p c keep h h'

theorem Stamped.stable (hr : Rely t τ m g m' g') {p} {r : Packet n α} (h : Stamped m p r) : Stamped m' p r := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨h1, hr.lt h2, fun q hq he => ?_⟩
  rcases hr.stamp p q hq with e | e | e
  · exact h3 q e he
  · exact absurd (he ▸ e) h1
  · rw [he] at e; exact absurd h2 (Nat.not_lt.mpr e)

theorem Gone.stable (hr : Rely t τ m g m' g') {p c} {s r : Packet n α} (h : Gone m g p c s r) :
    Gone m' g' p c s r := by
  obtain ⟨h1, ⟨s0, h2⟩, h4⟩ := h
  refine ⟨h1.stable hr, ⟨s0, h2⟩, fun hr' => ?_⟩
  rcases hr.stamp p r hr' with e | e | e
  · obtain ⟨h5, h6, h7⟩ := h4 e
    exact hr.gone p r c s s0 e hr' h1.1 h1.2.1 h2 h5 h6 h7
  · exact absurd e h1.1
  · exact absurd h1.2.1 (Nat.not_lt.mpr e)

theorem GoneAll.stable (hr : Rely t τ m g m' g') {x} {old : Packet n α} {R} (h : GoneAll m g x old R) :
    GoneAll m' g' x old R := fun p c s hs => by
  obtain ⟨l, r, h1, h2, h3⟩ := h p c s hs; exact ⟨l, r, h1, h2, h3.stable hr⟩

theorem Rel.stable (hr : Rely t τ m g m' g') {x v} {old new : Packet n α} {path c keep ops total}
    (h : Rel m g x v old new path c keep ops total) : Rel m' g' x v old new path c keep ops total := by
  obtain ⟨done, R, h1, h2, h3, h4⟩ := h; exact ⟨done, R, h1, h2, h3.stable hr, h4⟩

theorem CommitInv.stable (hr : Rely t τ m g m' g') {tx} {old next : Packet n α} {goal}
    (h : CommitInv m g tx old next goal) : CommitInv m' g' tx old next goal := by
  cases tx with
  | single _ _ => trivial
  | tree x f ops => cases goal with
    | done => obtain ⟨h1, R, h2, h3⟩ := h; exact ⟨h1, R, h2, h3.stable hr⟩
    | unload u => exact ⟨h.1, h.2.1, hr.lt h.2.2.1, h.2.2.2.1, h.2.2.2.2.stable hr⟩

theorem UnloadInv.stable (ht : τ ≠ t) (hr : Rely t τ m g m' g') {tx} {old : Packet n α} {u}
    (h : UnloadInv m g tx old u) : UnloadInv m' g' tx old u := by
  cases tx with
  | single _ _ => exact h
  | tree x f ops =>
    obtain ⟨h1, h2, h3, h4, ⟨r, h5, h6⟩, h7⟩ := h
    refine ⟨h1, hr.lt h2, h3, h4.stable hr, ⟨r, h5, h6.stable hr⟩, fun h => ?_⟩
    obtain ⟨h8, h9⟩ := hr.old h h2
    exact hr.pend ht _ _ h9 (h7 h8)

theorem Route.stable (hr : Rely t τ m g m' g') {z : Fin n} {l : List (Fin n × Wrap n α)} :
    ∀ {p}, Route m z p l → Route m' z p l := by
  induction l with
  | nil => exact fun h => h
  | cons a l ih => exact fun h => ⟨hr.lt h.1, h.2.1, h.2.2.1, ih h.2.2.2⟩

theorem Walk.stable (hr : Rely t τ m g m' g') {Φ : Level n α → Prop}
    {z : Fin n} {l : List (Fin n × Wrap n α)} :
    ∀ {up : Level n α} {p}, Route m z p l → Walk m g Φ up l → Walk m' g' Φ up l := by
  induction l with
  | nil => exact fun _ _ => trivial
  | cons a l ih =>
    obtain ⟨a, w⟩ := a
    intro up p hR h hl
    obtain ⟨h1, h2⟩ := hr.old hl hR.1
    obtain ⟨lv, h3, h4, h5, h6⟩ := h h1
    exact ⟨lv, h3, fun e => hr.out h2 (h4 e), h5, ih hR.2.2.2 h6⟩

theorem Under.stable (hr : Rely t τ m g m' g') {l l' : Level n α} (h : Under m g l l') : Under m' g' l l' := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨hr.lt h1, h2, h3.imp id fun h hl => ?_⟩
  obtain ⟨h4, h5⟩ := hr.old hl h1
  exact hr.out h5 (h h4)

theorem Chain.stable (hr : Rely t τ m g m' g') {es : List (Entry n α)} {me : Level n α} :
    ∀ {l}, Chain m g l es me → Chain m' g' l es me := by
  induction es with
  | nil => exact fun h => Under.stable hr h
  | cons e es ih => exact fun ⟨l', h1, h2, h3, h4⟩ => ⟨l', h1, h2.stable hr, h3, ih h4⟩

theorem Ready.stable (ht : τ ≠ t) (hr : Rely t τ m g m' g') {l : Level n α} (h : Ready τ m g l) : Ready τ m' g' l := by
  obtain ⟨h1, h2⟩ := h
  refine ⟨hr.lt h1, h2.imp id ?_⟩
  rintro ⟨p, keep, h3, h4⟩
  refine ⟨p, keep, h3, fun hl => ?_⟩
  obtain ⟨h5, h6⟩ := hr.old hl h1
  exact (h4 h5).imp (hr.held ht _ _ _ h6) (hr.out h6)

theorem Todo.stable (ht : τ ≠ t) (hr : Rely t τ m g m' g') {es : List (Entry n α)} {me : Level n α}
    (h : Todo τ m g es me) : Todo τ m' g' es me := by
  cases es with
  | nil => exact Ready.stable ht hr h
  | cons e es => obtain ⟨l, h1, h2, h3, h4⟩ := h; exact ⟨l, h1, h2.stable ht hr, h3, h4.stable hr⟩

theorem Skip.stable (hr : Rely t τ m g m' g') {es : List (Entry n α)} {me : Level n α}
    (h : Skip m g es me) : Skip m' g' es me := by
  have key : ∀ l : Level n α, (l.wrap.id < m.next ∧ ∃ p keep, l.wrap.content = .ref p keep ∧
      (m.link l.node = l.wrap → Out m g l.node p l.pkt)) → l.wrap.id < m'.next ∧ ∃ p keep, l.wrap.content = .ref p keep ∧
      (m'.link l.node = l.wrap → Out m' g' l.node p l.pkt) := by
    rintro l ⟨h1, p, keep, h3, h4⟩
    refine ⟨hr.lt h1, p, keep, h3, fun hl => ?_⟩
    obtain ⟨h5, h6⟩ := hr.old hl h1
    exact hr.out h6 (h4 h5)
  cases es with
  | nil => exact key me h
  | cons e es => obtain ⟨l, h1, h2, h3, h4⟩ := h; exact ⟨l, h1, key l h2, h3, h4.stable hr⟩

theorem Skip.todo {es : List (Entry n α)} {me : Level n α} (h : Skip m g es me) : Todo t m g es me := by
  have key : ∀ l : Level n α, (l.wrap.id < m.next ∧ ∃ p keep, l.wrap.content = .ref p keep ∧
      (m.link l.node = l.wrap → Out m g l.node p l.pkt)) → Ready t m g l :=
    fun l ⟨h1, p, keep, h3, h4⟩ => ⟨h1, .inr ⟨p, keep, h3, fun h => .inr (h4 h)⟩⟩
  cases es with
  | nil => exact key me h
  | cons e es => obtain ⟨l, h1, h2, h3, h4⟩ := h; exact ⟨l, h1, key l h2, h3, h4⟩

theorem WhyInv.stable (hm : MemInv m g w) (ht : τ ≠ t) (hr : Rely t τ m g m' g') {why : Why n α}
    (h : WhyInv τ m g why) : WhyInv τ m' g' why := by
  cases why with
  | commit tx old next goal => exact CommitInv.stable hr h
  | collect tx outer F c => exact ⟨h.1, h.2.1.stable hm hr fun _ _ => hr.refOK ht _,
      h.2.2.1.stable hm hr fun F _ _ _ => hr.refOK ht _, h.2.2.2.stable hm hr h.2.1.old fun _ _ => hr.refOK ht _⟩
  | _ => trivial

theorem PcInv.stable (hm : MemInv m g w) (ht : τ ≠ t) (hr : Rely t τ m g m' g') {pc : Pc n α}
    (h : PcInv τ m g pc) : PcInv τ m' g' pc := by
  have hst : ∀ {tx : Tx n α} {x outer}, Stack τ m g tx x outer → Stack τ m' g' tx x outer :=
    fun h => h.stable hm hr fun F _ _ _ => hr.refOK ht _
  have hfr : ∀ {F}, FrameC τ m g F → FrameC τ m' g' F := fun h => h.stable hm hr fun _ _ => hr.refOK ht _
  cases pc with
  | idle => trivial
  | snapshot => trivial
  | crashed => exact h
  | enter tx outer x w =>
    refine ⟨hst h.1, hr.lt h.2.1, h.2.2.imp id ?_⟩
    rintro ⟨p, r, h1, h2⟩
    exact ⟨p, r, h1, fun hl => by
      obtain ⟨h3, h4⟩ := hr.old hl h.2.1; exact hr.out h4 (h2 h3)⟩
  | collect tx outer F => exact ⟨hfr h.1, hst h.2⟩
  | disturbed tx F outer => exact ⟨hfr h.1, hst h.2⟩
  | phase3 tx outer F =>
    refine ⟨h.1.stable hm ht hr, hst h.2.1, fun F2 h1 h2 h3 => h.2.2 F2 h1 h2 ?_⟩
    have : ∀ {x} {outer : List (Frame n α)}, Stack τ m g tx x outer → F2 ∈ outer → F2.sup.id < m.next := by
      intro x outer
      induction outer generalizing x with
      | nil => intro _ h; cases h
      | cons F outer ih =>
        intro h h'
        rcases List.mem_cons.mp h' with rfl | h'
        · exact h.2.1.old
        · exact ih h.2.2 h'
    exact (hr.old h3 (this h.2.1 h1)).1
  | reinserted tx F outer c w => exact ⟨hfr h.1, hst h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, hr.lt h.2.2.2.2.2.1, h.2.2.2.2.2.2⟩
  | release tx old new path c keep ops => cases tx with
    | single => exact h
    | tree x f total => exact ⟨h.1, h.2.stable hr⟩
  | commit tx old next goal => exact CommitInv.stable hr h
  | unload tx old u => exact UnloadInv.stable ht hr h
  | climb why path => exact ⟨h.1.stable hm ht hr, h.2.1, h.2.2.imp fun p h => h.stable hr⟩
  | check why up opt req todo =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := h
    exact ⟨h1.stable hm ht hr, h2, h3.stable hr, h4, h5.stable ht hr, fun e => (h6 e).stable hr,
      h7.stable hr h3⟩
  | unbundle why opt req me =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
    exact ⟨h1.stable hm ht hr, h2, h3, hr.lt h4, h5.stable ht hr, fun e => (h6 e).stable hr, h7, h8⟩
end

end KameDag
