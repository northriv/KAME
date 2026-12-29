import KameDag.Proof
/-!
# Liveness: which step the C++ takes when no other thread moves

`KameDag/Model.lean` allows everything that can be done at each step: giving up, collecting again, taking a child for
`COLLIDED`.  That is fine for safety, but it includes going around for ever, so nothing can be said to end.  Here
`choose` is the step that the C++ takes when only one thread moves and no CAS fails by chance.  The step itself is
`KameDag.step`, and the invariant proved in `KameDag` holds as it is.

The C++ is KAME as of 253903f72, with R and S in the table of `README.md` fixed: `release()` does not erase serials,
and a transaction keeps a list of what it has inserted online.  Without the fix of R, theorems 11 to 13 are false for
transactions with both an online insertion and a `release()`.  Without that of S, the theorems on safety are.

**Of this file, only `hit`, `isMine`, `choose`, `collided` and `tick` have to be compared with the C++ by a person.**

There are four things that `KameDag` does not have:

* `ser a`   the `m_bundle_serial` of the wrapper of node `a`.  `fresh` is a serial not used yet
            (`SerialGenerator::gen`)
* `me`      the serial of the present attempt.  `Node::snapshot` takes a new one for each, and another when it has the
            `Snapshot`
* `moved`   `num_detached`: how many children this attempt has taken out of another parent
* `marks`   the `num_detached_org` of each `bundle()` in progress (the innermost first)
-/
namespace KameLive
open KameDag

variable {n : Nat} {α : Type} [DecidableEq α]

/-- Shared memory. -/
structure Shared (n : Nat) (α : Type) where
  mem : Mem n α
  ser : Fin n → Nat := fun _ => 0
  fresh : Nat := 1

/-- One thread. -/
structure Th (n : Nat) (α : Type) where
  pc : Pc n α := .idle
  me : Nat := 0
  /-- The serials of the new wrappers of the parents that `unbundle()` replaces, from the top. -/
  news : List Nat := []
  /-- The answer of `snapshotForUnbundle` is `COLLIDED`.  `unbundle()` returns without replacing anything. -/
  col : Bool := false
  moved : Nat := 0
  marks : List Nat := []
  /-- How many times the loops of `bundle()` have gone around.  Counted only to compare with the C++. -/
  passes : Nat := 0

/-- The one thread that moves, with shared memory. -/
structure Live (n : Nat) (α : Type) extends Shared n α, Th n α

/-- The wrapper of `a` has the serial of the present attempt (`a` is tagged). -/
def Live.tag (L : Live n α) (a : Fin n) : Bool := L.ser a = L.me

/-- The list of the parent `q` has a packet in the slot of `c`. -/
def holds (q : Packet n α) (c : Fin n) : Bool := match q.sub c with | .pkt _ => true | _ => false

/-- Does `snapshotForUnbundle` return `COLLIDED`?  `es` are the parents to replace, from the top, and `c` is the child
to take out.  `true` if a level above is tagged.  But if a packet is not found at some level, the tags above that do
not count (it goes on with `SERIAL_NULL`), and the one just below does. -/
def hit (tag : Fin n → Bool) (c : Fin n) : List (Entry n α) → Bool → Bool
  | [], seen => seen
  | e :: es, seen =>
      let next := match es with | [] => c | e' :: _ => e'.node
      hit tag c es (if holds e.new next then seen || tag e.node else tag next)

/-- The serials of the new wrappers of the parents to replace.  They copy the serial `top` of the topmost parent, but
a parent whose packet is not in the one just above (left there by a `release()`) keeps its own. -/
def renumber (ser : Fin n → Nat) (top : Nat) : List (Entry n α) → List Nat
  | [] => []
  | [_] => []
  | e :: e' :: es => (if holds e.new e'.node then top else ser e'.node) :: renumber ser top (e' :: es)

/-- The first child that is not done yet.  `ord` is the order of the children in the C++. -/
def Frame.next (ord : Fin n → List (Fin n)) (F : Frame n α) : Option (Fin n) :=
  (ord F.node).find? fun c => F.new.kid c && !F.done c

/-- The child to insert online is in this transaction already (`is_in_transaction` in the C++).  Not if it has its own
packet: then it is collected. -/
def isMine (m : Mem n α) (tx : Tx n α) (j : Job n α) : Bool :=
  (m.link j.c).content.parent.isSome && ((j.new.find j.c tx.node).isSome || (j.old.find j.c tx.node).isSome)

/-- The step that the C++ takes when nobody interferes. -/
def choose (ord : Fin n → List (Fin n)) (L : Live n α) : Choice n α :=
  match L.pc with
  -- the entry: no CAS if the node is tagged
  | .enter _ _ x _ => if L.tag x then .other else .ok
  -- Phase 1: collects in the order of the list, then Phase 2.  Gives up if the wrapper of the parent is not the one
  -- that it remembers
  | .collect _ _ F => match Frame.next ord F with
    | some c => .child c
    | none => if L.mem.link F.node = F.sup then .ok else .fail
  -- Phase 3
  | .phase3 _ outer F =>
      if L.marks.head? ≠ some L.moved then .other               -- `num_detached != num_detached_org`
      else match Frame.next ord F with
      | some c =>
          if F.org c = some (L.mem.link c) then
            if F.new.sub c = .null ∧ L.tag c then .same c else .child c
          else if L.tag c ∧ L.mem.link F.node = F.sup then .other else .fail
      -- Phase 4
      | none =>
          if outer.inner && F.new.partial then .leave
          else if (F.new.mark false).gate F.node then .ok else .fail
  | .unbundle .. => if L.col then .collide else .ok
  -- does not collect the child to insert online if it is in this transaction already (the slot stays null)
  | .commit tx _ _ (.online j) => if isMine L.mem tx j then .collide else .ok
  -- if `COLLIDED`, comes back here and then leaves the slot null
  | .gather .. => if L.col then .collide else .ok
  | _ => .ok

/-- The number of `bundle()`s in progress. -/
def depth : Caller n α → Nat
  | .bundle _ outer => depth outer + 1
  | _ => 0
def Pc.depth : Pc n α → Nat
  | .enter _ outer _ _ => KameLive.depth outer
  | .collect _ outer _ | .phase3 _ outer _ | .disturbed _ _ outer => KameLive.depth outer + 1
  | .climb (.collect _ outer _ _ _) _ | .check (.collect _ outer _ _ _) _ _ _
  | .unbundle (.collect _ outer _ _ _) _ _ => KameLive.depth outer + 1
  | _ => 0

/-- The child to collect was in another parent, but in this attempt already.  The tags matter only when it is taken
out of another parent (`detect_collision`). -/
def collided (L : Live n α) (why : Why n α) (es : List (Entry n α)) : Bool := match why with
  | .collect _ _ F c w => w.content.parent ≠ some F.node && hit L.tag c es false
  | .online tx j => (L.mem.link j.c).content.parent ≠ some (dest tx.node j.path) && hit L.tag j.c es false
  | _ => false

/-- How the serials and `num_detached` change with the step.  `m'` and `pc'` are shared memory and the place after it.
`ser` changes only when a wrapper is written (`ser_written`), and `m'.next = L.mem.next` means that none was. -/
def tick (L : Live n α) (ch : Choice n α) (m' : Mem n α) (pc' : Pc n α) : Live n α :=
  -- on return from a `bundle()`, its `num_detached_org` goes, too.  `COLLIDED` is used only just after the return
  -- from `unbundle()`
  let L' := { L with
    mem := m', pc := pc', marks := L.marks.drop (L.marks.length - Pc.depth pc')
    col := match L.pc with | .unbundle .. => L.col | _ => false }
  -- the walk up has ended: decides the new serials, and whether it is `COLLIDED`
  let L' := match L.pc, pc' with
    | .check .., .unbundle why (e :: es) _ =>
        { L' with news := L.ser e.node :: renumber L.ser (L.ser e.node) (e :: es), col := collided L why (e :: es) }
    | _, _ => L'
  match L.pc, ch with
  | .enter _ _ x _, _ => if Pc.depth L.pc < Pc.depth pc' then                 -- entered `bundle(x)`
      { L' with ser := if m'.next = L.mem.next then L.ser else upd L.ser x L.me, marks := L.moved :: L.marks, passes := L.passes + 1 } else L'
  | .collect _ _ F, .ok => { L' with ser := upd L.ser F.node L.me }          -- Phase 2
  | .phase3 .., .child c => { L' with ser := upd L.ser c L.me }              -- Phase 3
  | .phase3 .., .other => { L' with marks := L.moved :: L.marks.tail, passes := L.passes + 1 }
  | .phase3 _ .snapshot _, .ok => { L' with me := L.fresh, fresh := L.fresh + 1 }   -- the `Snapshot`: another serial
  | .unbundle _ (e :: _) _, .ok =>
      { L' with ser := upd L.ser e.node (L.news.headD 0), news := L.news.tail }
  | .unbundle (.commit (.tree ..) _ _ _) [] me, .ok => { L' with ser := upd L.ser me.node L.me }
  | .unbundle why [] me, .ok =>
      let L' := { L' with ser := upd L.ser me.node L.fresh, fresh := L.fresh + 1 }
      match why with
      | .collect _ _ F _ w => if w.content.parent ≠ some F.node then { L' with moved := L.moved + 1 } else L'
      | _ => L'
  | .commit tx .., .ok => match pc' with
    | .climb .. => L'
    | _ => if m'.next = L.mem.next then L' else { L' with ser := upd L.ser tx.node L.me }
  | .unload _ _ u, .ok => if m'.next = L.mem.next then L' else { L' with ser := upd L.ser u.c L.fresh, fresh := L.fresh + 1 }
  | .attach _ j _ _, .ok => if m'.next = L.mem.next then L' else { L' with ser := upd L.ser j.c L.me }
  | .snapshot _, _ => { L' with me := L.fresh, fresh := L.fresh + 1, moved := 0, marks := [] }   -- a new attempt
  | _, _ => L'

/-- One step of the C++.  If the CAS cannot succeed, because the wrapper has been replaced, it goes on as after a
failure (`.fail`).  `none` means that it does not move any more. -/
def next (ord : Fin n → List (Fin n)) (L : Live n α) : Option (Live n α × Event n α) :=
  match L.pc with
  | .idle => none
  | _ => match step L.mem L.pc (choose ord L) with
    | some (m', pc', e) => some (tick L (choose ord L) m' pc', e)
    | none => (step L.mem L.pc .fail).map fun (m', pc', e) => (tick L .fail m' pc', e)

/-- The step that `next` makes: `choose`, or `.fail` if that one is not possible. -/
def hand (ord : Fin n → List (Fin n)) (L : Live n α) : Choice n α :=
  if (step L.mem L.pc (choose ord L)).isSome then choose ord L else .fail

/-- Up to `i` steps.  Stops where it cannot move, or at the end (`idle`). -/
def run (ord : Fin n → List (Fin n)) : Nat → Live n α → Live n α × Nat
  | 0, L => (L, 0)
  | i + 1, L => match next ord L with
    | some (L', _) => run ord i L'
    | none => (L, i + 1)

/-! ## Words used in the statements of the theorems -/

/-- The outermost caller is `Node::snapshot`, not a `bundle()` that collects a child to insert online. -/
def Caller.snap : Caller n α → Prop
  | .snapshot => True
  | .online _ => False
  | .bundle _ outer => Caller.snap outer
def Why.snap (tx : Tx n α) : Why n α → Prop
  | .snapshot tx' | .promote tx' => tx' = tx
  | .collect tx' outer _ _ _ => tx' = tx ∧ Caller.snap outer
  | _ => False

/-- On the way to the `Snapshot` of `tx`: at the start, or anywhere inside `bundle()` or `unbundle()`. -/
def Trying (tx : Tx n α) : Pc n α → Prop
  | .snapshot tx' => tx' = tx
  | .enter tx' outer _ _ | .collect tx' outer _ | .phase3 tx' outer _ | .disturbed tx' _ outer => tx' = tx ∧ Caller.snap outer
  | .climb why _ | .check why _ _ _ | .unbundle why _ _ => Why.snap tx why
  | _ => False

/-- Several threads, with shared memory. -/
structure All (n k : Nat) (α : Type) extends Shared n α where
  th : Fin k → Th n α
/-- What thread `t` sees. -/
def All.at {k : Nat} (s : All n k α) (t : Fin k) : Live n α := { toShared := s.toShared, toTh := s.th t }

/-- Thread `t` makes the step `ch`.  The serials and `num_detached` change as `tick` says.
Whether it is `COLLIDED` (`b`) is free: the C++ decides by wrappers that it has read a little before, and if another
thread has replaced them since, the answer may differ from that of `tick`. -/
def LStepBy {k : Nat} (ch : Choice n α) (t : Fin k) (s : All n k α) (e : Event n α) (s' : All n k α) : Prop :=
  ∃ m' pc' b, step s.mem (s.th t).pc ch = some (m', pc', e) ∧
    s' = { toShared := (tick (s.at t) ch m' pc').toShared, th := upd s.th t { (tick (s.at t) ch m' pc').toTh with col := b } }

/-- Thread `t` makes one step, any that `KameDag` allows. -/
def LStep {k : Nat} (t : Fin k) (s : All n k α) (e : Event n α) (s' : All n k α) : Prop := ∃ ch, LStepBy ch t s e s'

/-- The beginning (`KameDag.init`).  Every thread is `idle`. -/
def All.init (k : Nat) (v : Fin n → α) (K : Fin n → Fin n → Bool) : All n k α :=
  { mem := (KameDag.init k v K).mem, th := fun _ => {} }

/-- What several threads have reached by the steps `es`.  Any thread may move at any time. -/
inductive LRun {k : Nat} (v : Fin n → α) (K : Fin n → Fin n → Bool) : List (Fin k × Event n α) → All n k α → Prop where
  | init : LRun v K [] (.init k v K)
  | step {es s t e s'} : LRun v K es s → LStep t s e s' → LRun v K ((t, e) :: es) s'

/-- A transaction that does not change the shape. -/
def Plain : Tx n α → Prop
  | .tree _ _ ops => ops = []
  | .single _ _ => True

/-- It does not try to insert online the root of the transaction, or a node above it.  `w.below c x`: going down from
`c` leads to `x`.  `insert()` of the C++ throws an exception instead of making a cycle; the model in `KameDag` does
not have this exception. -/
def Sound (w : World n α) : Tx n α → Prop
  | .tree x _ ops => ∀ path c, ⟨path, .online c⟩ ∈ ops → ¬ w.below c x
  | .single _ _ => True

/-- A step that loses to another thread, and leads to a retry: one that failed (`.fail`), or one whose CAS or read met
something that had been replaced.  In the C++, this is where `commit()`, `insert()` and `release()` return `false`.  `m`
is shared memory before the step.  It says nothing about steps that do not lead to `idle`.  For those that do,
`lost_iff` (`Local.lean`) proves that this list follows from the definition of the steps alone. -/
def Lost (m : Mem n α) : Pc n α → Choice n α → Prop
  | _, .fail => True
  -- commit, also in the middle: the packet of the root is not that of the `Snapshot`.  `SingleTransaction` compares only the payload
  | .commit (.tree x _ _) old _ _, .ok => (m.link x).content ≠ .own old
  | .commit (.single x f) old _ _, .ok => ∀ q, (m.link x).content = .own q → ¬ f.same q.val old.val
  | .check (.commit ..) _ _ _, .ok => True               -- the root was bundled in a parent
  -- `release()`: the child is no longer in the parent as it was; or it was replaced before its packet was left with it
  | .release tx old _ path c keep _, .ok => (∃ s, old.slot path c = .pkt s) ∧ (m.link c).content.inside (dest tx.node path) keep ≠ true
  | .unload _ _ u, .ok => m.link u.c ≠ u.wrap
  -- online insertion: another thread has inserted it first; or the child was replaced before it was attached
  | .gather tx j, .ok => (∀ s, j.old.slot j.path j.c ≠ .pkt s) ∧ (m.link j.c).content = .ref (dest tx.node j.path) none
  | .attach _ j w _, .ok => m.link j.c ≠ w
  | _, _ => False

/-- The step that ends `tx`: the commit succeeded, or it led from inside `tx` to `idle` without having lost (an
exception).  `idle_why` (`Local.lean`) proves that this is so only when the transaction cannot go on because of what it
does itself. -/
def Over (tx : Tx n α) (L : Live n α) (ch : Choice n α) (e : Event n α) (L1 : Live n α) : Prop :=
  e = .commit tx ∨ (L1.pc = .idle ∧ L.pc.tx = some tx ∧ ¬ Lost L.mem L.pc ch)

/-! ## When the other threads go on -/

/-- The nodes that the next step of `t` looks at: it reads or writes their `Linkage`, or uses the serial of the
wrapper there.  In `bundle()`, the node being bundled and the next child.  Where it goes up through the parents and
checks them, all nodes on that path. -/
def Uses (ord : Fin n → List (Fin n)) (pc : Pc n α) (a : Fin n) : Prop := match pc with
  | .idle | .crashed => False
  | .snapshot tx => a = tx.node
  -- the commit in the middle of an online insertion also looks whether the child is in this transaction (`isMine`)
  | .commit tx _ _ goal => a = tx.node ∨ match goal with | .online j => a = j.c | _ => False
  | .enter _ _ x _ => a = x
  | .collect _ _ F | .phase3 _ _ F => a = F.node ∨ Frame.next ord F = some a
  | .disturbed _ F _ => a = F.node
  | .climb _ path => match path with
    | (_, ⟨_, .ref p _⟩) :: _ => a = p
    | _ => False
  | .check _ up es todo => a = up.node ∨ (∃ e ∈ es, a = e.node) ∨ ∃ x ∈ todo, a = x.1
  | .unbundle _ es me => match es with
    | e :: _ => a = e.node
    | [] => a = me.node
  | .release _ _ _ _ c _ _ => a = c
  | .unload _ _ u => a = u.c
  | .gather _ j | .attach _ j _ _ => a = j.c

/-- The same for the step `ch`, which need not take the next child. -/
def Touches (ord : Fin n → List (Fin n)) (pc : Pc n α) (ch : Choice n α) (a : Fin n) : Prop := Uses ord pc a ∨ ch = .child a ∨ ch = .same a

/-- The loop in the C++: when `tx` has ended, also with a lost commit, starts it again.  Otherwise `next`. -/
def loop (ord : Fin n → List (Fin n)) (tx : Tx n α) (L : Live n α) : Option (Live n α × Event n α) :=
  match L.pc with
  | .idle => some (tick L (.start tx) L.mem (.snapshot tx), .start tx)
  | _ => next ord L

/-- `i` times `loop`. -/
def reps (ord : Fin n → List (Fin n)) (tx : Tx n α) : Nat → Live n α → Live n α
  | 0, L => L
  | i + 1, L => match loop ord tx L with
    | some (L1, _) => reps ord tx i L1
    | none => L

/-- A run that goes on for ever: `r i` is the state after `i` steps, `who i` the thread that moves next, `ch i` the step
it chooses, and `ev i` the event of that step. -/
structure History (k : Nat) (v : Fin n → α) (K : Fin n → Fin n → Bool) where
  r : Nat → All n k α
  who : Nat → Fin k
  ch : Nat → Choice n α
  ev : Nat → Event n α
  start : r 0 = .init k v K
  step : ∀ i, LStepBy (ch i) (who i) (r i) (ev i) (r (i + 1))

section
variable {k : Nat} {v : Fin n → α} {K : Fin n → Fin n → Bool} (H : History k v K)

/-- The events of the first `i` steps, the newest first. -/
def History.events : Nat → List (Fin k × Event n α)
  | 0 => []
  | i + 1 => (H.who i, H.ev i) :: events i

/-- At step `i`, `t` looks at the node `a`. -/
def History.Sees (ord : Fin n → List (Fin n)) (t : Fin k) (i : Nat) (a : Fin n) : Prop :=
  H.who i = t ∧ Uses ord ((H.r i).th t).pc a

/-- At step `i`, a thread other than `t` writes to the node `a`: its wrapper or the serial of that changes. -/
def History.Hits (t : Fin k) (i : Nat) (a : Fin n) : Prop :=
  H.who i ≠ t ∧ ((H.r (i + 1)).mem.link a ≠ (H.r i).mem.link a ∨ (H.r (i + 1)).ser a ≠ (H.r i).ser a)

/-- No other thread has written to the nodes that `t` looks at in step `i` since `t` looked at them last. -/
def History.Calm (ord : Fin n → List (Fin n)) (t : Fin k) (i : Nat) : Prop :=
  ∀ a, H.Sees ord t i a → ∀ j, j < i → H.Hits t j a → ∃ j', j < j' ∧ j' < i ∧ H.Sees ord t j' a

/-- From step `i0` on, `t` repeats `tx`.  While nobody interferes (`Calm`), it takes the steps `loop` of the C++.
Just after another thread has written to a node that it looks at, any step that `KameDag` allows will do (`LStep`). -/
def History.Loops (ord : Fin n → List (Fin n)) (t : Fin k) (tx : Tx n α) (i0 : Nat) : Prop :=
  ∀ i, i0 ≤ i → H.who i = t → H.Calm ord t i → loop ord tx ((H.r i).at t) = some ((H.r (i + 1)).at t, H.ev i) ∧
    (((H.r i).th t).pc ≠ .idle → H.ch i = hand ord ((H.r i).at t))

/-- After step `i0`, `t` succeeds in committing `tx`. -/
def History.Commits (t : Fin k) (tx : Tx n α) (i0 : Nat) : Prop := ∃ i, i0 ≤ i ∧ H.who i = t ∧ H.ev i = .commit tx

/-- After step `i0`, the `tx` of `t` ends: with a commit or an exception. -/
def History.Ends (t : Fin k) (tx : Tx n α) (i0 : Nat) : Prop :=
  ∃ i, i0 ≤ i ∧ H.who i = t ∧ Over tx ((H.r i).at t) (H.ch i) (H.ev i) ((H.r (i + 1)).at t)

/-! ### Code that looks before it changes anything -/

/-- The lists in the `Snapshot` `q` of the node `x`: is `c` on the list of `d`? -/
def _root_.KameDag.Packet.lists (q : Packet n α) (x d c : Fin n) : Prop := ∃ path r, q.get path = some r ∧ dest x path = d ∧ r.kid c = true

/-- The code of a transaction (the closure given to `iterate_commit`), which may do something else at every try. -/
inductive Code (n : Nat) (α : Type) where
  /-- Does `tx` at every try.  A `SingleTransaction` is one of these. -/
  | same (tx : Tx n α)
  /-- A `Transaction` on `x`.  The values that it writes (as a function, see `Tx.tree`), and which nodes it inserts and
  releases and in which order, are a function `f` of all that its `Snapshot` shows: the values (`none` for a node that is
  not in there) and the lists. -/
  | looks (x : Fin n) (f : (Fin n → Option α) → (Fin n → Fin n → Prop) → ((Fin n → Option α) → Fin n → α) × List (Op n α))

/-- What it does if its `Snapshot` is `q`. -/
def Code.does : Code n α → Packet n α → Tx n α
  | .same tx, _ => tx
  | .looks x f, q => .tree x (f (q.view x) (q.lists x)).1 (f (q.view x) (q.lists x)).2

/-- From step `i0` on, `t` runs `code` again and again, as `Loops` says for one transaction.  In the model a transaction
has all that it does from the start, so that this is only said once there is the `Snapshot`: it must be what `code` does
then.  Before that, the steps are the same for all transactions on this node. -/
def History.Runs (ord : Fin n → List (Fin n)) (t : Fin k) (code : Code n α) (i0 : Nat) : Prop := ∀ i, i0 ≤ i → H.who i = t →
  (H.Calm ord t i → ∃ tx, loop ord tx ((H.r i).at t) = some ((H.r (i + 1)).at t, H.ev i) ∧ (((H.r i).th t).pc ≠ .idle → H.ch i = hand ord ((H.r i).at t))) ∧
  ∀ tx q, H.ev i = .snapshot tx q → tx = code.does q

/-- Once `t` has its `Snapshot`, the transaction does not try, now or later, to insert online its own root or a node
above it (`Sound`). -/
def History.Sane (t : Fin k) (i0 : Nat) : Prop := ∀ i j tx, i0 ≤ i → i ≤ j → ((H.r i).th t).pc.tx = some tx → ¬ Trying tx ((H.r i).th t).pc →
  Sound (replay ⟨v, K⟩ (H.events j)) tx

/-- At step `i`, `t` ends the transaction `tx`: with a commit or an exception. -/
def History.EndsAt (t : Fin k) (tx : Tx n α) (i : Nat) : Prop := H.who i = t ∧ Over tx ((H.r i).at t) (H.ch i) (H.ev i) ((H.r (i + 1)).at t)
/-- At step `i0` or later, `t` ends a transaction. -/
def History.Done (t : Fin k) (i0 : Nat) : Prop := ∃ i tx, i0 ≤ i ∧ H.EndsAt t tx i

/-- **The rule of the negotiation, in the long run.**  To a node that `t` looks at again and again, the others some
day stop writing.  How often they write before, and in which order, is left open. -/
def History.Yields (ord : Fin n → List (Fin n)) (t : Fin k) : Prop :=
  ∀ a, (∀ i, ∃ j, i ≤ j ∧ H.Sees ord t j a) → ∃ i, ∀ j, i ≤ j → ¬ H.Hits t j a
end

end KameLive
