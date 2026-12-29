import KameDag.Theorems
/-!
# The invariants of the paper's TLA+ specs

The invariants of Layer 2 in the paper (arXiv:2608.12024) and its supplementary material, written in terms of
`Model.lean`.  They follow from the theorems in `Theorems.lean` and the invariants in the proof.  All of them hold
for any number of nodes and threads, any shape at the start, and any transactions.

Two of them do **not** hold word for word when nodes have several parents, in the C++ either.  This does no harm.
Here they are in a form that does hold.

* `HardlinkExclusive` (only one parent has the packet of a child): a parent that is `missing` may still have an old
  one.  Among packets that are not `missing` it holds (`hardlinkExclusive`).
* `MissingPropagation`, `NoMissingHole` (nothing inside a complete packet is `missing`): with R → A → C and R → C,
  the packet of A inside that of R may be `missing`.  The packet that A lacks is then elsewhere in that of R
  (`missing_inside`).  With one parent each, it holds word for word (`missingPropagation`).
-/
namespace KameDag
variable {n k : Nat} {α : Type} [DecidableEq α] {v : Fin n → α} {K : Fin n → Fin n → Bool}
  {es : List (Fin k × Event n α)} {s : State n k α}

/-- **SnapshotConsistency**: the node of a null slot has its packet elsewhere in the same packet. -/
theorem snapshotConsistency (h : Run v K es s) {p : Fin n} {q} (hq : (s.mem.link p).content = .own q)
    (hm : q.missing = false) : Gate p q := by
  obtain ⟨g, hi, _⟩ := run_inv h
  exact (hi.wf p q (by rw [hq]; rfl)).gate hm

/-- Every packet inside is the current packet of its node (stronger than the invariants of the paper). -/
theorem inside_latest (h : Run v K es s) {p : Fin n} {q} (hq : (s.mem.link p).content = .own q)
    (hm : q.missing = false) (l r) (e : q.get l = some r) : Latest s.mem (dest p l) r := by
  obtain ⟨g, hi, _⟩ := run_inv h
  exact hi.get_latest (.own hq) hm l r e

/-- In place of **MissingPropagation**: if a packet inside is `missing`, the nodes of the null slots just below it
are inside the outer packet, too. -/
theorem missing_inside (h : Run v K es s) {p : Fin n} {q} (hq : (s.mem.link p).content = .own q)
    (hm : q.missing = false) (l r c) (e : q.get l = some r) (hc : r.sub c = .null) :
    ∃ l' r', q.get l' = some r' ∧ dest p l' = c ∧ Latest s.mem c r' := by
  obtain ⟨l', r', h1, h2⟩ := snapshotConsistency h hq hm l r c e hc
  exact ⟨l', r', h1, h2, h2 ▸ inside_latest h hq hm l' r' h1⟩

/-- With one parent each and no cycles, **MissingPropagation** and **NoMissingHole** hold word for word: inside a
complete packet, every child has its packet. -/
theorem missingPropagation (h : Run v K es s) {p : Fin n} {q} (hq : (s.mem.link p).content = .own q)
    (hm : q.missing = false)
    (h1 : ∀ a b c, (replay ⟨v, K⟩ es).kid a c = true → (replay ⟨v, K⟩ es).kid b c = true → a = b)
    (h2 : ∀ a, (replay ⟨v, K⟩ es).below p a → (replay ⟨v, K⟩ es).kid a p = false)
    (l r c) (e : q.get l = some r) (hc : r.kid c = true) : ∃ r', r.sub c = .pkt r' := by
  obtain ⟨g, hi, _⟩ := run_inv h
  have hkid := fun l r e => hi.kid (hi.get_latest (.own hq) hm l r e)
  rcases slot_cases (r.sub c) with h3 | h3 | h3
  · rw [Packet.kid, h3] at hc; cases hc
  · exfalso
    obtain ⟨l', r', h4, h5⟩ := snapshotConsistency h hq hm l r c e h3
    rw [hkid l r e] at hc
    rcases List.eq_nil_or_concat l' with rfl | ⟨l1, c', rfl⟩
    · have := h2 _ ((hi.below_iff (.own hq) hm _).mpr ⟨l, r, e, rfl⟩)
      cases (show p = c from h5); rw [hc] at this; cases this
    · rw [List.concat_eq_append] at h4 h5
      rw [dest_snoc] at h5; subst h5
      obtain ⟨r1, h6, h7⟩ := get_snoc_iff.mp h4
      have h8 : (replay ⟨v, K⟩ es).kid (dest p l1) c' = true := by rw [← hkid l1 r1 h6]; simp [Packet.kid, h7]
      cases hi.once (.own hq) hm l l1 r r1 e h6 (h1 _ _ _ hc h8)
      rw [e] at h6; cases h6; rw [h3] at h7; cases h7
  · exact h3

/-- Going up from parent to parent leads to a node with its own packet. -/
inductive Rooted (m : Mem n α) : Fin n → Prop
  | own {a q} : (m.link a).content = .own q → Rooted m a
  | ref {a p keep} : (m.link a).content = .ref p keep → Rooted m p → Rooted m a
omit [DecidableEq α] in
theorem Latest.rooted {m : Mem n α} {a q} (h : Latest m a q) : Rooted m a := by
  induction h with
  | own h => exact .own h
  | inside h _ _ ih => exact .ref h ih
  | kept h _ _ ih => exact .ref h ih
/-- **NoPriorityLoss**, **BundleChainValid**: from a node whose packet is in a parent, going up always leads to a
node with its own packet. -/
theorem bundleChainValid (h : Run v K es s) (a : Fin n) : Rooted s.mem a := by
  obtain ⟨q, h, _⟩ := state_eq_replay h a; exact h.rooted

/-- **BundleRefConsistency**: the parent pointed to has the packet, or it was left in the node's own wrapper. -/
theorem bundleRefConsistency (h : Run v K es s) {a p : Fin n} {keep} (e : (s.mem.link a).content = .ref p keep) :
    ∃ r, Latest s.mem p r ∧ ((∃ q, r.sub a = .pkt q) ∨ ∃ q, keep = some q) := by
  obtain ⟨q, h, _⟩ := state_eq_replay h a
  obtain ⟨r, hr⟩ := h.parent e
  exact ⟨r, hr, (h.of_ref e hr).elim (fun h => .inl ⟨q, h⟩) (fun h => .inr ⟨q, h.2⟩)⟩

/-- **HardlinkExclusive**: among packets that are not `missing`, only one has the packet of `c`. -/
theorem hardlinkExclusive (h : Run v K es s) {p1 p2 c : Fin n} {q1 q2 r1 r2}
    (h1 : (s.mem.link p1).content = .own q1) (h2 : (s.mem.link p2).content = .own q2)
    (m1 : q1.missing = false) (m2 : q2.missing = false) (e1 : q1.sub c = .pkt r1) (e2 : q2.sub c = .pkt r2) :
    p1 = p2 := by
  obtain ⟨g, hi, _⟩ := run_inv h
  obtain ⟨⟨_, h3⟩, _⟩ := hi.settled _ _ (.own h1) (.inl m1) c _ e1
  obtain ⟨⟨_, h4⟩, _⟩ := hi.settled _ _ (.own h2) (.inl m2) c _ e2
  rw [h3] at h4; exact (Content.ref.inj h4).1
/-- Inside one packet, too, the packet of a node is at one place at most. -/
theorem hardlinkExclusive_inside (h : Run v K es s) {p : Fin n} {q}
    (h1 : (s.mem.link p).content = .own q) (m1 : q.missing = false) : Once p q := by
  obtain ⟨g, hi, _⟩ := run_inv h; exact hi.once (.own h1) m1

/-! **QuiescentCheck**, **TerminalPayloadCheck**: if all that transactions do is to add 1 to what they read, a value
has grown by the number of writes to that node.  This is so at any time. -/
def Op.isPlusOne (op : Op n Nat) : Prop := match op.act with
  | .write _ g => ∀ r, ∃ v, g r = some v ∧ ∀ d u kid, r d = some (u, kid) → v d = u + 1
  | _ => True
def Tx.isPlusOne : Tx n Nat → Prop
  | .tree _ f ops => (∀ view d u, view d = some u → f view d = u + 1) ∧ ∀ op ∈ ops, op.isPlusOne
  | .single _ f => ∀ u, f.write u u = u + 1
/-- Does `op` write to `a`? -/
def Op.writes (a : Fin n) (op : Op n Nat) : Bool := match op.act with | .write S _ => S a | _ => false
open Classical in
/-- How often `a` was written to.  A `Transaction` writes once to each node seen from its root, and once more for
each `write`, as after an online insertion. -/
noncomputable def hits (w : World n Nat) (a : Fin n) : List (Fin k × Event n Nat) → Nat
  | [] => 0
  | (_, .commit (.tree x _ ops)) :: es =>
      hits w a es + (if (replay w es).below x a then 1 else 0) + ops.countP (Op.writes a)
  | (_, .commit (.single x _)) :: es => hits w a es + if a = x then 1 else 0
  | _ :: es => hits w a es

theorem applyOps_val {x a : Fin n} : ∀ {ops : List (Op n Nat)} {w : World n Nat}, (∀ op ∈ ops, op.isPlusOne) →
    (applyOps x ops w).val a = w.val a + ops.countP (Op.writes a) := by
  intro ops
  induction ops with
  | nil => intro w _; rfl
  | cons op ops ih =>
    intro w hp
    rw [applyOps, ih fun o h => hp o (.tail _ h), List.countP_cons]
    have h0 := hp op (.head _)
    obtain ⟨path, act⟩ := op
    cases act with
    | write S g =>
      cases hS : S a
      · simp only [Op.apply, Op.writes, hS]; split <;> simp [hS]
      · obtain ⟨v, h1, h2⟩ : ∃ v, g (w.reads S) = some v ∧ ∀ d u kid, w.reads S d = some (u, kid) → v d = u + 1 := h0 _
        simp only [Op.apply, Op.writes, hS, h1, ite_true]
        rw [h2 a (w.val a) (w.kid a) (by simp [World.reads, hS])]; omega
    | _ => simp [Op.apply, Op.writes]

theorem payloadCheck {v : Fin n → Nat} {es : List (Fin k × Event n Nat)} {s : State n k Nat} (h : Run v K es s)
    (hf : ∀ t tx, (t, .commit tx) ∈ es → tx.isPlusOne) (a : Fin n) :
    ∃ q, Latest s.mem a q ∧ q.val = v a + hits ⟨v, K⟩ a es := by
  obtain ⟨q, h1, _, h2, hk⟩ := state_eq_replay h a
  refine ⟨q, h1, h2.trans ?_⟩
  clear h h1 h2 hk
  induction es with
  | nil => rfl
  | cons x es ih =>
    have ih := ih fun t tx h => hf t tx (List.mem_cons_of_mem _ h)
    obtain ⟨t, e⟩ := x
    cases e with
    | commit tx =>
      have hp := hf t tx (List.mem_cons_self ..)
      cases tx with
      | tree x f ops =>
        simp only [replay, World.apply, World.start, hits]
        rw [applyOps_val hp.2]
        by_cases hb : (replay ⟨v, K⟩ es).below x a
        · simp only [hb, ite_true]
          rw [hp.1 _ a ((replay ⟨v, K⟩ es).val a) (by simp [World.view, hb]), ih]; omega
        · simp only [hb, ite_false]; rw [ih]; omega
      | single x f =>
        simp only [replay, World.apply, hits, upd]
        split
        · rename_i hb; rw [hp, ← hb, ih]; omega
        · rw [ih]; omega
    | _ => simpa only [replay, hits] using ih

/-- Only two steps write a `bundledBy` with `keep`: the last CAS of `release()` and that of an online insertion. -/
theorem step_keep {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) {a p : Fin n} {q}
    (ha : (m'.link a).content = .ref p (some q)) : (m.link a).content = .ref p (some q) ∨
      (∃ tx old u, pc = .unload tx old u ∧ m.link u.c = u.wrap ∧ a = u.c ∧ p = u.p) ∨
      ∃ tx j w' q', pc = .attach tx j w' q' ∧ a = j.c ∧ p = dest tx.node j.path := by
  have w : ∀ {b x}, ((m.set b x).link a).content = .ref p (some q) → x ≠ .ref p (some q) → (m.link a).content = .ref p (some q) := by
    intro b x h1 h2
    by_cases e : a = b
    · subst e; rw [set_same] at h1; exact absurd h1 h2
    · rwa [set_ne e] at h1
  have hcom : ∀ {tx x next goal}, some (committed m tx x next goal) = some (m', pc', e) → (m.link a).content = .ref p (some q) := by
    intro tx x next goal h
    cases goal <;> simp only [committed] at h <;> cases h <;> exact w ha nofun
  cases pc with
  | unload tx old u =>
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h <;> cases h
      · rename_i hl
        by_cases e : a = u.c
        · subst e; rw [set_same] at ha; cases ha; exact .inr (.inl ⟨_, _, _, rfl, hl, rfl, rfl⟩)
        · rw [set_ne e] at ha; exact .inl ha
      · exact .inl ha
    · cases h; exact .inl ha
  | attach tx j w' q' =>
    cases ch <;> simp only [step, reduceCtorEq] at h
    · (repeat' split at h) <;> cases h <;> try exact .inl ha
      by_cases e : a = j.c
      · subst e; rw [set_same] at ha; cases ha; exact .inr (.inr ⟨_, _, _, _, rfl, rfl, rfl⟩)
      · rw [set_ne e] at ha; exact .inl ha
    · cases h; exact .inl ha
  | phase3 tx outer F =>
    left
    cases ch with
    | child c =>
      simp only [step] at h
      split at h
      · cases h
        by_cases e : a = c
        · subst e; rw [set_same] at ha
          by_cases hn : F.new.sub a = .null
          · simpa only [hn, ite_true] using ha
          · simp only [ite_eq_right hn] at ha; cases ha
        · rwa [set_ne e] at ha
      · cases h
    | _ =>
      simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
        first | (cases h; done) | (cases h; first | exact ha | exact w ha nofun)
  | commit tx old next goal =>
    left
    cases tx <;> cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | exact hcom h | (cases h; first | exact ha | exact w ha nofun)
  | unbundle why es me =>
    left
    cases es <;> cases why <;> cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | (cases h; done) | exact hcom h | (cases h; first | exact ha | exact w ha nofun)
  | _ =>
    left
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | (cases h; done) | (cases h; first | exact ha | exact w ha nofun)

/-- Some transaction that was started inserts `a` into `p` online, whether or not it committed. -/
def Tried (es : List (Fin k × Event n α)) (p a : Fin n) : Prop :=
  ∃ t x f ops path, (t, .start (.tree x f ops)) ∈ es ∧ ⟨path, .online a⟩ ∈ ops ∧ dest x path = p

/-- **BundledByCorrect**: `bundledBy()` points to a parent of the node, or to one that was its parent (after
`release()`), or to one that the node was to be inserted into online (without a commit). -/
theorem bundledByCorrect (h : Run v K es s) : ∀ {a p : Fin n} {keep}, (s.mem.link a).content = .ref p keep →
    (∃ after before, es = after ++ before ∧ (replay ⟨v, K⟩ before).kid p a = true) ∨ Tried es p a := by
  have now : ∀ {es} {s : State n k α}, Run v K es s → ∀ {a p : Fin n} {r q}, Latest s.mem p r → r.sub a = .pkt q →
      (replay ⟨v, K⟩ es).kid p a = true := by
    intro es s h a p r q h1 h2
    obtain ⟨g, hi, _⟩ := run_inv h
    rw [← hi.kid h1]; simp [Packet.kid, h2]
  induction h with
  | init => intro a p keep h; cases h
  | @step es s t e s' hr hs ih =>
    intro a p keep ha
    obtain ⟨r, h1, h2 | ⟨q, rfl⟩⟩ := bundleRefConsistency (hr.step hs) ha
    · exact .inl ⟨[], _, rfl, now (hr.step hs) h1 h2.choose_spec⟩
    · obtain ⟨ch, pc', h, _⟩ := hs
      obtain ⟨g, hi, hp⟩ := run_inv hr
      have hu := hp t
      rcases step_keep h ha with h | ⟨tx, old, u, h5, h2, rfl, rfl⟩ | ⟨tx, j, w', q', h5, rfl, rfl⟩
      · rcases ih h with ⟨x, y, rfl, h⟩ | ⟨t', x, f, ops, path, h, h'⟩
        · exact .inl ⟨_ :: x, y, rfl, h⟩
        · exact .inr ⟨t', x, f, ops, path, .tail _ h, h'⟩
      · rw [h5] at hu
        cases tx with
        | single => exact hu.elim
        | tree x f total =>
          obtain ⟨_, _, _, _, _, hd⟩ := hu
          obtain ⟨_, _, r', q', h3, h4⟩ := hd h2
          exact .inl ⟨[_], es, rfl, now hr h3 h4⟩
      · obtain ⟨after, before, h6, _⟩ := run_tx hr t tx (by rw [h5]; rfl)
        rw [h5] at hu
        cases tx with
        | single => exact hu.1.elim
        | tree x f total =>
          obtain ⟨⟨_, ⟨_, _, _, h7, _, _, _, _, h8⟩, _⟩, _⟩ := hu
          exact .inr ⟨t, x, f, total, j.path, by rw [h6]; simp, by rw [h7]; exact List.mem_append_left _ h8, rfl⟩

/-- **GrandAlwaysPriority**: a node that has never been a child, and that no transaction has tried to insert online,
always has its own packet. -/
theorem grandAlwaysPriority (h : Run v K es s) (a : Fin n)
    (hn : ∀ after before, es = after ++ before → ∀ p, (replay ⟨v, K⟩ before).kid p a = false)
    (ht : ∀ p, ¬ Tried es p a) : ∃ q, (s.mem.link a).content = .own q := by
  cases e : (s.mem.link a).content with
  | own q => exact ⟨q, rfl⟩
  | ref p keep =>
    rcases bundledByCorrect h e with ⟨x, y, h1, h2⟩ | h2
    · rw [hn x y h1 p] at h2; cases h2
    · exact (ht _ h2).elim
end KameDag
#print axioms KameDag.bundledByCorrect
#print axioms KameDag.grandAlwaysPriority
#print axioms KameDag.snapshotConsistency
#print axioms KameDag.missing_inside
#print axioms KameDag.missingPropagation
#print axioms KameDag.hardlinkExclusive_inside
#print axioms KameDag.bundleChainValid
#print axioms KameDag.bundleRefConsistency
#print axioms KameDag.hardlinkExclusive
#print axioms KameDag.payloadCheck
