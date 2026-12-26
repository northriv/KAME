import KameDag.Rely
/-!
Proof (5): the invariant of a thread's local variables, and that a step of another thread does not break it.
No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

/-! ## Local variables up to the commit -/

/-- Every child released has its packet left with it (as long as the packet of the root is `old`).  For a child
inserted online, the one left when it was inserted will do. -/
def GoneAll (m : Mem n α) (g : Ghost n k) (x : Fin n) (old : Packet n α) (R A : List (Item n α)) : Prop :=
  ∀ l c s, (l, c, s) ∈ R → (∃ r, old.get l = some r ∧ Gone m g (dest x l) c s r) ∨
    ∃ q, (l, c, q) ∈ A ∧ Stamped m x old ∧ (Latest m x old → q = s)

/-- Every child inserted online is in its parent (as long as the packet of the root is `old`). -/
def ClaimAll (m : Mem n α) (g : Ghost n k) (x : Fin n) (old : Packet n α) (A : List (Item n α)) : Prop :=
  A ≠ [] → Stamped m x old ∧ (Latest m x old → Claims m g x A)

def SnapOK (x : Fin n) (old : Packet n α) : Prop := old.missing = false ∧ WF x old ∧ Once x old

/-- In the middle of the changes.  `total` is all of them, `ops` those still to do. -/
def Mid (m : Mem n α) (g : Ghost n k) (x : Fin n) (v : Fin n → α) (old new : Packet n α) (ops total : List (Op n α)) : Prop :=
  ∃ done R A, total = done ++ ops ∧ Shape x v old new done R A ∧ GoneAll m g x old R A ∧ ClaimAll m g x old A

/-- Releasing the child `c` at the end of `path`. -/
def Rel (m : Mem n α) (g : Ghost n k) (x : Fin n) (v : Fin n → α) (old new : Packet n α)
    (path : List (Fin n)) (c : Fin n) (keep : Packet n α) (ops total : List (Op n α)) : Prop :=
  ∃ done R A, total = done ++ ops ∧ Shape x v old new done ((path, c, keep) :: R) A ∧ GoneAll m g x old R A ∧
    ClaimAll m g x old A ∧ (∀ s, (path, c, s) ∉ R) ∧
    (∀ l1 l2 r, path = l1 ++ l2 → new.get l1 = some r → r.stamp = 0) ∧ (∃ r, new.get path = some r) ∧
    ∃ r s, old.get path = some r ∧ r.sub c = .pkt s

/-- Releasing the child `c` that this transaction has inserted online at the end of `path`. -/
def Drop (m : Mem n α) (g : Ghost n k) (x : Fin n) (v : Fin n → α) (old new : Packet n α)
    (path : List (Fin n)) (c : Fin n) (keep : Packet n α) (ops total : List (Op n α)) : Prop :=
  ∃ done R A q, total = done ++ ops ∧ Shape x v old new done ((path, c, keep) :: R) A ∧ GoneAll m g x old R A ∧
    ClaimAll m g x old A ∧ (path, c, q) ∈ A

/-- In the middle of an online insertion, the first one at this place. -/
def Fill (m : Mem n α) (g : Ghost n k) (x : Fin n) (v : Fin n → α) (j : Job n α) (total : List (Op n α)) : Prop :=
  ∃ done R A, total = done ++ j.ops ∧ Shape x v j.old j.new done R A ∧ GoneAll m g x j.old R A ∧ ClaimAll m g x j.old A ∧
    (∀ q, (j.path, j.c, q) ∉ A) ∧ ⟨j.path, .online j.c⟩ ∈ done

/-- In the middle of an online insertion. -/
def JobInv (m : Mem n α) (g : Ghost n k) (tx : Tx n α) (j : Job n α) : Prop :=
  match tx with
  | .single _ _ => False
  | .tree x f total => SnapOK x j.old ∧ Fill m g x (f (j.old.view x)) j total ∧ j.new.stamp = 0 ∧
      ∃ r, j.new.get j.path = some r ∧ r.sub j.c = .null ∧ r.missing = true

/-- The packet at the start has no packet of the child to insert at this place. -/
def NoSlot (j : Job n α) : Prop := ∀ r s, j.old.get j.path = some r → r.sub j.c ≠ .pkt s

/-- The wrapper `w` and the packet `q` collected for the child to insert. -/
def Fresh (m : Mem n α) (g : Ghost n k) (x : Fin n) (j : Job n α) (w : Wrap n α) (q : Packet n α) : Prop :=
  w.id < m.next ∧ WF j.c q ∧ ((w.content = .own q ∧ (m.link j.c = w → Settled m g j.c q)) ∨
    w.content = .ref (dest x j.path) (some q))

def CommitInv (m : Mem n α) (g : Ghost n k) (tx : Tx n α) (old next : Packet n α) (goal : Goal n α) : Prop :=
  match tx with
  | .single _ _ => True
  | .tree x f total => SnapOK x old ∧ match goal with
    | .done => ∃ R A, Shape x (f (old.view x)) old next total R A ∧ GoneAll m g x old R A ∧ ClaimAll m g x old A
    | .unload u => next = old ∧ u.wrap.id < m.next ∧ u.p = dest x u.path ∧
        Rel m g x (f (old.view x)) old u.new u.path u.c u.keep u.ops total
    | .online j => next = old ∧ j.old = old ∧ JobInv m g (.tree x f total) j
    | .attach j w q => next = old ∧ j.old = old ∧ JobInv m g (.tree x f total) j ∧ NoSlot j ∧ Fresh m g x j w q
    | .raise => next = old

def UnloadInv (m : Mem n α) (g : Ghost n k) (tx : Tx n α) (old : Packet n α) (u : Unload n α) : Prop :=
  match tx with
  | .single _ _ => False
  | .tree x f total => SnapOK x old ∧ u.wrap.id < m.next ∧ u.p = dest x u.path ∧
      Rel m g x (f (old.view x)) old u.new u.path u.c u.keep u.ops total ∧
      (∃ r, old.get u.path = some r ∧ Stamped m u.p r) ∧
      (m.link u.c = u.wrap → Pend m g u.c u.p)

def AttachInv (m : Mem n α) (g : Ghost n k) (tx : Tx n α) (j : Job n α) (w : Wrap n α) (q : Packet n α) : Prop :=
  JobInv m g tx j ∧ NoSlot j ∧ Fresh m g tx.node j w q ∧ Stamped m tx.node j.old ∧
    (m.link j.c = w → w.content = .own q → w.id < g.born (dest tx.node j.path) ∧
      ∃ y, Top m (dest tx.node j.path) y ∧ w.id < (m.link y).id)

/-! ## `bundle()` -/

/-- The child `c` was collected on seeing the wrapper `w`.  If the slot is null, `c` was in another parent. -/
def Got (F : Frame n α) (c : Fin n) (w : Wrap n α) : Prop :=
  (F.new.sub c = .null ∧ ∃ p keep, w.content = .ref p keep ∧ p ≠ F.node) ∨
  ∃ s, F.new.sub c = .pkt s ∧ WF c s ∧ (w.content = .own s ∨ ∃ keep, w.content = .ref F.node keep)

/-- The wrapper of `c` has not changed since `w` was read, or the change is newer than the last opening of the slots
of `p` and the last commit with `p` in it. -/
def Since (t : Fin k) (m : Mem n α) (g : Ghost n k) (p c : Fin n) (w : Wrap n α) : Prop :=
  m.link c = w ∨ (g.oth t p < (m.link c).id ∧ g.born p ≤ (m.link c).id)

/-- A child `c` that has been collected. -/
def Took (t : Fin k) (m : Mem n α) (g : Ghost n k) (F : Frame n α) (c : Fin n) : Prop :=
  ∃ w, F.org c = some w ∧ Got F c w ∧ (∀ s, F.new.sub c = .pkt s → m.link c = w → Settled m g c s) ∧
    Since t m g F.node c w ∧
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
    Since t m g F.node c w ∧
    (w.content.parent ≠ some F.node → ∀ keep, (m.link c).content ≠ .ref F.node keep))

/-- The calls of `bundle()` in progress outside. -/
def Caller.frames : Caller n α → List (Frame n α)
  | .bundle F outer => F :: outer.frames
  | _ => []

/-- The callers.  `x` is being bundled now. -/
def Stack (t : Fin k) (m : Mem n α) (g : Ghost n k) (tx : Tx n α) : Fin n → Caller n α → Prop
  | x, .snapshot => x = tx.node
  | x, .online j => x = j.c ∧ JobInv m g tx j ∧ NoSlot j
  | x, .bundle F outer => F.new.kid x = true ∧ FrameC t m g F ∧ Stack t m g tx F.node outer

/-! ## Local variables while walking up the parents -/

def Why.start : Why n α → Fin n
  | .snapshot tx | .promote tx | .commit tx _ _ _ => tx.node
  | .collect _ _ _ c _ => c
  | .online _ j => j.c

def WhyInv (t : Fin k) (m : Mem n α) (g : Ghost n k) : Why n α → Prop
  | .snapshot _ | .promote _ => True
  | .commit tx old next goal => CommitInv m g tx old next goal
  | .collect tx outer F c w => F.new.kid c = true ∧ FrameC t m g F ∧ Stack t m g tx F.node outer ∧ Away t m g F c w
  | .online tx j => JobInv m g tx j ∧ NoSlot j

/-- From `p` down, linked by the wrappers read, ending at `z`. -/
def Route (m : Mem n α) (z : Fin n) : Fin n → List (Fin n × Wrap n α) → Prop
  | p, [] => p = z
  | p, (a, w) :: rest => w.id < m.next ∧ (∃ keep, w.content = .ref p keep) ∧
      (∀ s, w.content.packet = some s → WF a s) ∧ Route m z a rest

/-- The packet that one step of `check` finds. -/
def found (up : Packet n α) (a : Fin n) (w : Wrap n α) : Option (Packet n α) :=
  match up.sub a, w.content with
  | .pkt s, _ => some s
  | _, .ref _ (some s) => some s
  | _, _ => none

/-- If the remaining wrappers are all as they were read, every level down to the last is found, and `Φ` holds for
the last. -/
def Walk (m : Mem n α) (Φ : Packet n α → Prop) : Packet n α → List (Fin n × Wrap n α) → Prop
  | _, [] => True
  | up, (a, w) :: rest => m.link a = w → ∃ q, found up a w = some q ∧ (rest = [] → Φ q) ∧ Walk m Φ q rest

def Leaf : Why n α → Packet n α → Prop
  | .snapshot tx, q => q.missing = false → Once tx.node q
  | _, _ => True

def Level.entry (l : Level n α) : Entry n α := ⟨l.node, l.wrap, l.pkt.renewed⟩

/-- `l'` is just below the level `l`. -/
def Under (m : Mem n α) (l l' : Level n α) : Prop :=
  l'.wrap.id < m.next ∧ ∃ keep, l'.wrap.content = .ref l.node keep ∧
    (l.pkt.sub l'.node = .pkt l'.pkt ∨ ((∀ s, l.pkt.sub l'.node ≠ .pkt s) ∧ keep = some l'.pkt))

def Chain (m : Mem n α) : Level n α → List (Entry n α) → Level n α → Prop
  | l, [], me => Under m l me
  | l, e :: es, me => ∃ l', e = l'.entry ∧ Under m l l' ∧ WF l'.node l'.pkt ∧ Chain m l' es me

/-- The node of the level `l` may be given its own packet. -/
def Ready (m : Mem n α) (g : Ghost n k) (l : Level n α) : Prop :=
  l.wrap.id < m.next ∧ (m.link l.node = l.wrap → Latest m l.node l.pkt ∧ Det m g l.node)

/-- The CASes still to do, ending with `me`. -/
def Todo (m : Mem n α) (g : Ghost n k) : List (Entry n α) → Level n α → Prop
  | [], me => Ready m g me
  | e :: es, me => ∃ l, e = l.entry ∧ Ready m g l ∧ WF l.node l.pkt ∧ Chain m l es me

def Arrived (me : Level n α) : Why n α → Prop
  | .commit (.tree _ _ _) old _ _ => me.pkt = old
  | _ => True

/-- What holds for the local variables of a thread. -/
def PcInv (t : Fin k) (m : Mem n α) (g : Ghost n k) : Pc n α → Prop
  | .idle => True
  | .snapshot _ => True
  | .enter tx outer x w => Stack t m g tx x outer ∧ w.id < m.next ∧ ∃ r, w.content = .own r
  | .collect tx outer F => FrameC t m g F ∧ Stack t m g tx F.node outer
  | .phase3 tx outer F => FrameP t m g F ∧ Stack t m g tx F.node outer ∧
      ∀ F2, F2 ∈ outer.frames → F2.node = F.node → m.link F2.node ≠ F2.sup
  | .disturbed tx F outer => FrameC t m g F ∧ Stack t m g tx F.node outer
  | .release tx old new path c keep ops => match tx with
      | .single _ _ => False
      | .tree x f total => SnapOK x old ∧ match old.slot path c with
          | .pkt _ => Rel m g x (f (old.view x)) old new path c keep ops total
          | _ => Drop m g x (f (old.view x)) old new path c keep ops total
  | .commit tx old next goal => CommitInv m g tx old next goal
  | .unload tx old u => UnloadInv m g tx old u
  | .gather tx j => JobInv m g tx j
  | .attach tx j w q => AttachInv m g tx j w q
  | .climb why path => WhyInv t m g why ∧ path ≠ [] ∧ ∃ p, Route m why.start p path
  | .check why up es todo => WhyInv t m g why ∧ todo ≠ [] ∧ Route m why.start up.node todo ∧ WF up.node up.pkt ∧
      Todo m g es up ∧ Walk m (Leaf why) up.pkt todo
  | .unbundle why es me => WhyInv t m g why ∧ me.node = why.start ∧ WF me.node me.pkt ∧ me.wrap.id < m.next ∧
      Todo m g es me ∧ Arrived me why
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
    ∃ s, Latest m' c s ∧ Latest m c s ∧
      (((m.link c).content = .own s ∧ ((m.link c).id < g.oth τ p ∨ (m.link c).id < g.born p)) ∨
      ∃ keep', (m.link c).content = .ref p keep')

/-- Packets that are up to date stay so. -/
theorem Settled.stable (hr : Rely t τ m g m' g') {p : Fin n} {r : Packet n α} (hl : m'.link p = m.link p)
    (h : Settled m g p r) : Settled m' g' p r := fun c s hc => by
  obtain ⟨⟨keep, h1⟩, h2⟩ := h c s hc
  obtain ⟨h3, h4, _⟩ := hr.child p c keep h1 h2
  unfold Pinned; rw [hr.opn p hl]; exact ⟨h3, Nat.lt_of_lt_of_le h2 h4⟩

theorem Rely.since (hm : MemInv m g w) (hr : Rely t τ m g m' g') {p c : Fin n} {w' : Wrap n α} {q : Packet n α}
    (hp : m'.link p = m.link p) (hq : (m.link p).content = .own q) (h : Since τ m g p c w') : Since τ m' g' p c w' := by
  unfold Since; rw [hr.oth _ hp, hr.born p q hp hq]
  rcases hr.link c with e | e
  · rw [e]; exact h
  · exact .inr ⟨Nat.lt_of_lt_of_le (Nat.lt_of_le_of_lt (Nat.le_trans (hm.oth τ p) (hm.opn p)) (hm.old p)) e,
      Nat.le_trans (hm.born p) e⟩

/-- No online insertion and no Phase 3 of another thread attaches a child to `p` while its slot there is old. -/
theorem Since.eq {p c : Fin n} {w' : Wrap n α} (h : Since τ m g p c w')
    (h' : (m.link c).id < g.oth τ p ∨ (m.link c).id < g.born p) : m.link c = w' := by
  rcases h with h | ⟨h1, h2⟩
  · exact h
  · rcases h' with h' | h'
    · exact absurd h' (Nat.lt_asymm h1)
    · exact absurd h' (Nat.not_lt.mpr h2)

theorem Away.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {F : Frame n α} (hF : FrameC τ m g F)
    (href : m.link F.node = F.sup → m'.link F.node = F.sup → RefOK τ m g m' F.node) {c : Fin n} {w' : Wrap n α}
    (h : Away τ m g F c w') : Away τ m' g' F c w' := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨hr.lt h1, h2, fun hl => ?_⟩
  obtain ⟨hs, hp⟩ := hr.old hl hF.old
  obtain ⟨h4, h5⟩ := h3 hs
  obtain ⟨qs, hq, _⟩ := hF.own
  refine ⟨hr.since hm hp (by rw [hs]; exact hq) h4, fun hw keep hk => ?_⟩
  by_cases hc : m'.link c = m.link c
  · exact h5 hw keep (hc ▸ hk)
  · obtain ⟨s, _, _, ⟨h6, h7⟩ | ⟨keep', h6⟩⟩ := href hs hl c keep hc hk
    · obtain ⟨_, _, h2⟩ := h2; rw [h4.eq h7, h2] at h6; cases h6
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
    refine ⟨w, e1, e2, fun s h1 h2 => ?_, hr.since hm hp hpo e5, fun keep hk => ?_⟩
    · obtain ⟨h3, h4⟩ := hr.old h2 (h.orgOld c w e1)
      exact (e3 s h1 h3).stable hr h4
    · by_cases hc : m'.link c = m.link c
      · have hk0 : (m.link c).content = .ref F.node keep := hc ▸ hk
        obtain ⟨s, h1, h2⟩ := e6 keep hk0
        refine ⟨s, h1, ?_⟩
        rcases h2.of_ref hk0 (.own hpo) with h1 | ⟨h1, rfl⟩
        · exact .inside hk (.own hpo') h1
        · exact .kept hk (.own hpo') h1
      · obtain ⟨s0, h1, h2, h3⟩ := href hs' hs c keep hc hk
        rcases h3 with ⟨h3, h4⟩ | ⟨keep', h3⟩
        · rw [e5.eq h4] at h3
          rcases e2 with ⟨_, _, _, e2, _⟩ | ⟨s, e2, _, e4 | ⟨_, e4⟩⟩
          · rw [h3] at e2; cases e2
          · rw [h3] at e4; cases e4; exact ⟨_, e2, h1⟩
          · rw [h3] at e4; cases e4
        · obtain ⟨s, h4, h5⟩ := e6 keep' h3
          cases h5.det h2; exact ⟨_, h4, h1⟩
  · obtain ⟨hs', _⟩ := hr.old hs h.old
    obtain ⟨h1, h2⟩ := hr.old hw (h.orgOld c w ho)
    obtain ⟨h3, h4⟩ := h.again hs' c w hk hd ho h1
    exact ⟨h3, fun s hs1 => (h4 s hs1).stable hr h2⟩

theorem FrameP.stable (hm : MemInv m g w) (ht : τ ≠ t) (hr : Rely t τ m g m' g') {F : Frame n α} (h : FrameP τ m g F) :
    FrameP τ m' g' F := by
  refine ⟨hr.lt h.old, fun c w hw => hr.lt (h.orgOld c w hw), h.own, h.miss, h.stamp, fun c hk => ?_⟩
  obtain ⟨w, e1, e2, e3⟩ := h.kids c hk
  refine ⟨w, e1, e2, fun s hc => ⟨fun hd hw => ?_, fun hd hs => ?_⟩⟩
  · obtain ⟨h1, h2⟩ := hr.old hw (h.orgOld c w e1)
    obtain ⟨h3, h4⟩ := (e3 s hc).1 hd h1
    exact ⟨hr.held ht _ _ _ h2 h3, h4.stable hr h2⟩
  · obtain ⟨h1, h2⟩ := hr.old hs h.old
    obtain ⟨⟨keep, h3⟩, h4⟩ := (e3 s hc).2 hd h1
    obtain ⟨h5, h6, _⟩ := hr.child F.node c keep h3 (Nat.lt_of_le_of_lt (h1 ▸ hm.opn F.node) h4)
    exact ⟨h5, Nat.lt_of_lt_of_le h4 h6⟩

theorem Rely.refOK (ht : τ ≠ t) (hr : Rely t τ m g m' g') (p : Fin n) : RefOK τ m g m' p :=
  fun c keep h h' => hr.ref ht p c keep h h'

/-- The slots of the parent at this place are not open, as long as the root has `old`. -/
theorem Rely.opn_place (hm : MemInv m g w) (hr : Rely t τ m g m' g') {x} {old : Packet n α} {A}
    (h : Latest m x old) (h' : Latest m' x old) (hst : old.stamp ≠ 0) (hf : old.missing = false)
    (ho : Off old A) (ha : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r) (hc : Claims m g x A) {l r} (hl : At old A l r) :
    g'.opn (dest x l) = g.opn (dest x l) := by
  rcases hr.opens (dest x l) with e | ⟨h1, h2⟩
  · exact e
  · rcases List.eq_nil_or_concat l with rfl | ⟨l', c, rfl⟩
    · exact absurd (h2 old h') hst
    · rw [List.concat_eq_append] at *
      refine absurd ?_ (h1 (dest x l'))
      rw [dest_snoc]; exact (hm.places h hf ho ha hc _ r hl).2.2 l' c rfl

theorem Stamped.stable (hr : Rely t τ m g m' g') {p} {r : Packet n α} (h : Stamped m p r) : Stamped m' p r := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨h1, hr.lt h2, fun q hq he => ?_⟩
  rcases hr.stamp p q hq with e | e | e
  · exact h3 q e he
  · exact absurd (he ▸ e) h1
  · rw [he] at e; exact absurd h2 (Nat.not_lt.mpr e)

theorem Stamped.back (hr : Rely t τ m g m' g') {p} {r : Packet n α} (h : Stamped m p r) (hl : Latest m' p r) :
    Latest m p r := by
  rcases hr.stamp p r hl with e | e | e
  · exact e
  · exact absurd e h.1
  · exact absurd h.2.1 (Nat.not_lt.mpr e)

theorem Gone.stable (hr : Rely t τ m g m' g') {p c} {s r : Packet n α} (h : Gone m g p c s r) :
    Gone m' g' p c s r := by
  obtain ⟨h1, ⟨s0, h2⟩, h4⟩ := h
  refine ⟨h1.stable hr, ⟨s0, h2⟩, fun hr' => ?_⟩
  have e := h1.back hr hr'
  obtain ⟨h5, h6, h7⟩ := h4 e
  exact hr.gone p r c s s0 e hr' h1.1 h1.2.1 h2 h5 h6 h7

theorem GoneAll.stable (hr : Rely t τ m g m' g') {x} {old : Packet n α} {R A} (h : GoneAll m g x old R A) :
    GoneAll m' g' x old R A := fun p c s hs => by
  rcases h p c s hs with ⟨r, h2, h3⟩ | ⟨q, h2, h3, h4⟩
  · exact .inl ⟨r, h2, h3.stable hr⟩
  · exact .inr ⟨q, h2, h3.stable hr, fun h => h4 (h3.back hr h)⟩

theorem ClaimAll.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {x} {old : Packet n α} {A}
    (hf : old.missing = false) (ho : Off old A) (ha : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r)
    (h : ClaimAll m g x old A) : ClaimAll m' g' x old A := fun hA => by
  obtain ⟨h1, h2⟩ := h hA
  refine ⟨h1.stable hr, fun h3 l c q hm' => ?_⟩
  have h4 := h1.back hr h3
  have hc := h2 h4
  obtain ⟨h5, h6, h6'⟩ := hc l c q hm'
  obtain ⟨r, h7⟩ := ha l c q hm'
  obtain ⟨_, h8, h9⟩ := hr.child _ c _ h5 h6
  have hp := (hm.places h4 hf ho ha hc _ r h7).1
  obtain ⟨h9, h9'⟩ := h9 fun r' s h10 => by cases hp.det h10; exact ho _ _ _ hm' _ h7 s
  refine ⟨h9.trans h5, ?_, h9' h6'⟩
  · rw [hr.opn_place hm h4 h3 h1.1 hf ho ha hc h7]; exact Nat.lt_of_lt_of_le h6 h8

theorem Mid.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {x v} {old new : Packet n α} {ops total}
    (hf : old.missing = false) (h : Mid m g x v old new ops total) : Mid m' g' x v old new ops total := by
  obtain ⟨done, R, A, h1, h2, h3, h4⟩ := h
  exact ⟨done, R, A, h1, h2, h3.stable hr, h4.stable hm hr hf h2.aoff h2.aat⟩

theorem Rel.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {x v} {old new : Packet n α} {path c keep ops total}
    (hf : old.missing = false) (h : Rel m g x v old new path c keep ops total) :
    Rel m' g' x v old new path c keep ops total := by
  obtain ⟨done, R, A, h1, h2, h3, h4, h5⟩ := h
  exact ⟨done, R, A, h1, h2, h3.stable hr, h4.stable hm hr hf h2.aoff h2.aat, h5⟩

theorem Drop.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {x v} {old new : Packet n α} {path c keep ops total}
    (hf : old.missing = false) (h : Drop m g x v old new path c keep ops total) :
    Drop m' g' x v old new path c keep ops total := by
  obtain ⟨done, R, A, q, h1, h2, h3, h4, h5⟩ := h
  exact ⟨done, R, A, q, h1, h2, h3.stable hr, h4.stable hm hr hf h2.aoff h2.aat, h5⟩

theorem Fill.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {x v} {j : Job n α} {total}
    (hf : j.old.missing = false) (h : Fill m g x v j total) : Fill m' g' x v j total := by
  obtain ⟨done, R, A, h1, h2, h3, h4, h5⟩ := h
  exact ⟨done, R, A, h1, h2, h3.stable hr, h4.stable hm hr hf h2.aoff h2.aat, h5⟩

theorem JobInv.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {tx} {j : Job n α} (h : JobInv m g tx j) :
    JobInv m' g' tx j := by
  cases tx with
  | single _ _ => exact h
  | tree x f total => exact ⟨h.1, h.2.1.stable hm hr h.1.1, h.2.2⟩

theorem Fresh.stable (hr : Rely t τ m g m' g') {x} {j : Job n α} {w' q} (h : Fresh m g x j w' q) : Fresh m' g' x j w' q := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨hr.lt h1, h2, h3.imp (fun h => ⟨h.1, fun hl => ?_⟩) id⟩
  obtain ⟨h4, h5⟩ := hr.old hl h1; exact (h.2 h4).stable hr h5

theorem CommitInv.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {tx} {old next : Packet n α} {goal}
    (h : CommitInv m g tx old next goal) : CommitInv m' g' tx old next goal := by
  cases tx with
  | single _ _ => trivial
  | tree x f ops => cases goal with
    | done =>
      obtain ⟨h1, R, A, h2, h3, h4⟩ := h
      exact ⟨h1, R, A, h2, h3.stable hr, h4.stable hm hr h1.1 h2.aoff h2.aat⟩
    | unload u => exact ⟨h.1, h.2.1, hr.lt h.2.2.1, h.2.2.2.1, h.2.2.2.2.stable hm hr h.1.1⟩
    | online j => exact ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.stable hm hr⟩
    | attach j w q => exact ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1.stable hm hr, h.2.2.2.2.1, h.2.2.2.2.2.stable hr⟩
    | raise => exact h

theorem UnloadInv.stable (hm : MemInv m g w) (ht : τ ≠ t) (hr : Rely t τ m g m' g') {tx} {old : Packet n α} {u}
    (h : UnloadInv m g tx old u) : UnloadInv m' g' tx old u := by
  cases tx with
  | single _ _ => exact h
  | tree x f ops =>
    obtain ⟨h1, h2, h3, h4, ⟨r, h5, h6⟩, h7⟩ := h
    refine ⟨h1, hr.lt h2, h3, h4.stable hm hr h1.1, ⟨r, h5, h6.stable hr⟩, fun h => ?_⟩
    obtain ⟨h8, h9⟩ := hr.old h h2
    exact hr.pend ht _ _ h9 (h7 h8)

theorem AttachInv.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {tx} {j : Job n α} {w' q}
    (h : AttachInv m g tx j w' q) : AttachInv m' g' tx j w' q := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  refine ⟨h1.stable hm hr, h2, h3.stable hr, h4.stable hr, fun hl hw => ?_⟩
  obtain ⟨h6, y, h7, h8⟩ := h5 (hr.old hl h3.1).1 hw
  obtain ⟨y', h9, h10⟩ := hr.top _ _ h7
  exact ⟨Nat.lt_of_lt_of_le h6 (hr.mono _).2, y', h9, Nat.lt_of_lt_of_le h8 h10⟩

theorem Stack.stable (hm : MemInv m g w) (hr : Rely t τ m g m' g') {tx : Tx n α} {outer : Caller n α} :
    (∀ F, F ∈ outer.frames → m.link F.node = F.sup → m'.link F.node = F.sup → RefOK τ m g m' F.node) →
    ∀ {x}, Stack τ m g tx x outer → Stack τ m' g' tx x outer := by
  induction outer with
  | snapshot => exact fun _ _ h => h
  | online j => exact fun _ _ h => ⟨h.1, h.2.1.stable hm hr, h.2.2⟩
  | bundle F outer ih => exact fun href _ h =>
      ⟨h.1, h.2.1.stable hm hr (href F (.head _)), ih (fun F hF => href F (.tail _ hF)) h.2.2⟩

theorem Stack.old {tx : Tx n α} {outer : Caller n α} {F2} (h' : F2 ∈ outer.frames) :
    ∀ {x}, Stack t m g tx x outer → F2.sup.id < m.next := by
  induction outer with
  | snapshot => cases h'
  | online => cases h'
  | bundle F outer ih =>
    intro x h
    rcases List.mem_cons.mp h' with rfl | h'
    · exact h.2.1.old
    · exact ih h' h.2.2

theorem Route.stable (hr : Rely t τ m g m' g') {z : Fin n} {l : List (Fin n × Wrap n α)} :
    ∀ {p}, Route m z p l → Route m' z p l := by
  induction l with
  | nil => exact fun h => h
  | cons a l ih => exact fun h => ⟨hr.lt h.1, h.2.1, h.2.2.1, ih h.2.2.2⟩

theorem Walk.stable (hr : Rely t τ m g m' g') {Φ : Packet n α → Prop} {z : Fin n} {l : List (Fin n × Wrap n α)} :
    ∀ {up : Packet n α} {p}, Route m z p l → Walk m Φ up l → Walk m' Φ up l := by
  induction l with
  | nil => exact fun _ _ => trivial
  | cons a l ih =>
    obtain ⟨a, w⟩ := a
    intro up p hR h hl
    obtain ⟨q, h3, h5, h6⟩ := h (hr.old hl hR.1).1
    exact ⟨q, h3, h5, ih hR.2.2.2 h6⟩

theorem Chain.stable (hr : Rely t τ m g m' g') {es : List (Entry n α)} {me : Level n α} :
    ∀ {l}, Chain m l es me → Chain m' l es me := by
  induction es with
  | nil => exact fun h => ⟨hr.lt h.1, h.2⟩
  | cons e es ih => exact fun ⟨l', h1, h2, h3, h4⟩ => ⟨l', h1, ⟨hr.lt h2.1, h2.2⟩, h3, ih h4⟩

theorem Det.stable (hr : Rely t τ m g m' g') {a} (hl : m'.link a = m.link a) (h : Det m g a) : Det m' g' a :=
  fun p keep h' => by rw [hl] at h' ⊢; exact Nat.lt_of_lt_of_le (h p keep h') (hr.mono p).1

theorem Ready.stable (hr : Rely t τ m g m' g') {l : Level n α} (h : Ready m g l) : Ready m' g' l := by
  refine ⟨hr.lt h.1, fun hl => ?_⟩
  obtain ⟨h5, h6⟩ := hr.old hl h.1
  obtain ⟨h1, h2⟩ := h.2 h5
  refine ⟨?_, h2.stable hr h6⟩
  cases hc : (m.link l.node).content with
  | own q => cases h1.of_own hc; exact .own (by rw [h6]; exact hc)
  | ref p keep => exact hr.kept _ p keep _ h6 hc (h2 p keep hc) h1

theorem Todo.stable (hr : Rely t τ m g m' g') {es : List (Entry n α)} {me : Level n α}
    (h : Todo m g es me) : Todo m' g' es me := by
  cases es with
  | nil => exact Ready.stable hr h
  | cons e es => obtain ⟨l, h1, h2, h3, h4⟩ := h; exact ⟨l, h1, h2.stable hr, h3, h4.stable hr⟩

theorem WhyInv.stable (hm : MemInv m g w) (ht : τ ≠ t) (hr : Rely t τ m g m' g') {why : Why n α}
    (h : WhyInv τ m g why) : WhyInv τ m' g' why := by
  cases why with
  | commit tx old next goal => exact CommitInv.stable hm hr h
  | collect tx outer F c => exact ⟨h.1, h.2.1.stable hm hr fun _ _ => hr.refOK ht _,
      h.2.2.1.stable hm hr fun F _ _ _ => hr.refOK ht _, h.2.2.2.stable hm hr h.2.1 fun _ _ => hr.refOK ht _⟩
  | online tx j => exact ⟨h.1.stable hm hr, h.2⟩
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
  | enter tx outer x w => exact ⟨hst h.1, hr.lt h.2.1, h.2.2⟩
  | collect tx outer F => exact ⟨hfr h.1, hst h.2⟩
  | disturbed tx F outer => exact ⟨hfr h.1, hst h.2⟩
  | phase3 tx outer F =>
    exact ⟨h.1.stable hm ht hr, hst h.2.1, fun F2 h1 h2 h3 => h.2.2 F2 h1 h2 (hr.old h3 (h.2.1.old h1)).1⟩
  | release tx old new path c keep ops => cases tx with
    | single => exact h
    | tree x f total =>
      refine ⟨h.1, ?_⟩
      have h2 := h.2
      split at h2
      · exact h2.stable hm hr h.1.1
      · exact h2.stable hm hr h.1.1
  | commit tx old next goal => exact CommitInv.stable hm hr h
  | unload tx old u => exact UnloadInv.stable hm ht hr h
  | gather tx j => exact JobInv.stable hm hr h
  | attach tx j w q => exact AttachInv.stable hm hr h
  | climb why path => exact ⟨h.1.stable hm ht hr, h.2.1, h.2.2.imp fun p h => h.stable hr⟩
  | check why up es todo =>
    obtain ⟨h1, h2, h3, h4, h5, h7⟩ := h
    exact ⟨h1.stable hm ht hr, h2, h3.stable hr, h4, h5.stable hr, h7.stable hr h3⟩
  | unbundle why es me =>
    obtain ⟨h1, h2, h3, h4, h5, h8⟩ := h
    exact ⟨h1.stable hm ht hr, h2, h3, hr.lt h4, h5.stable hr, h8⟩
end

end KameDag
