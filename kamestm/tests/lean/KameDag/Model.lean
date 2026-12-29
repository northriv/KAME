/-!
# KAME's STM: nodes with any number of parents (hard links), in a tree that changes as it runs

`kamestm/transaction_impl.h` of KAME, as of 253903f72, with one access to shared memory as one step:
no other thread comes in within a step.  One node may be a child of any number of nodes.  Its packet is
then in the slot of one of them, and the others have null in theirs.

* `n`   the number of nodes (any)
* `α`   the type of the payloads (any)

The defects of earlier versions are not in the model; the comments say "before ..." where they were.  Of those
in the table of `README.md`, KAME 8be9434a5 fixed A to D, 7cf0a4c6f F (`Packet.drop`), and 28262837b G to M,
which are about online insertion, `insert(tr, c, true)`.  The model also has the steps that 544e55526 changed
to make a snapshot end (N), and tells what a transaction has inserted online as 253903f72 does (S).
`README.md` also lists what the model leaves out or simplifies.
-/
namespace KameDag

/-! ## Shared memory -/

mutual
/-- `Packet`.  `sub c` is the slot for node `c` (`subnodes()` and `subpackets()`).
`stamp` is a mark that the commit in the middle of `release()` puts on (0: no mark).  The C++ tells such
packets apart by their pointers.  A new packet copied from another has 0 again. -/
inductive Packet (n : Nat) (α : Type) where
  | mk (val : α) (missing : Bool) (stamp : Nat) (sub : Fin n → Slot n α)
/-- What a parent's packet has for one node. -/
inductive Slot (n : Nat) (α : Type) where
  /-- Not a child. -/
  | no
  /-- A child, without its packet (null). -/
  | null
  /-- A child, with its packet. -/
  | pkt (q : Packet n α)
end

/-- What a `PacketWrapper` holds. -/
inductive Content (n : Nat) (α : Type) where
  /-- `hasPriority()`: the node has its own packet. -/
  | own (q : Packet n α)
  /-- `bundledBy()` is `p`: the latest packet is inside the packet of `p`.  If the packet of `p` has none,
  `keep` is the latest (`release()` leaves it there; it is null otherwise). -/
  | ref (p : Fin n) (keep : Option (Packet n α))

/-- `PacketWrapper`.  `id` stands for the pointer: each new wrapper gets a new number. -/
structure Wrap (n : Nat) (α : Type) where
  id : Nat
  content : Content n α

/-- Shared memory: the wrapper that the `Linkage` of each node points to now. -/
structure Mem (n : Nat) (α : Type) where
  link : Fin n → Wrap n α
  /-- The next number to use (for the `id` of a wrapper and the `stamp` of a packet). -/
  next : Nat

/-! ## Operations on packets -/

/-- Changes a function at one place. -/
def upd {ι β : Type} [DecidableEq ι] (f : ι → β) (i : ι) (x : β) : ι → β :=
  fun j => if j = i then x else f j

section
variable {n : Nat} {α : Type}

def Packet.val : Packet n α → α | .mk v _ _ _ => v
/-- `missing()`: some child's packet is not there, or may be old. -/
def Packet.missing : Packet n α → Bool | .mk _ m _ _ => m
def Packet.stamp : Packet n α → Nat | .mk _ _ s _ => s
def Packet.sub : Packet n α → Fin n → Slot n α | .mk _ _ _ f => f

/-- A new packet with `m_missing` set to `b`. -/
def Packet.mark (q : Packet n α) (b : Bool) : Packet n α := .mk q.val b 0 q.sub
/-- A new packet with `s` in the slot for `c`. -/
def Packet.set (q : Packet n α) (c : Fin n) (s : Slot n α) : Packet n α :=
  .mk q.val q.missing 0 (upd q.sub c s)
/-- A new packet with the payload `v`. -/
def Packet.setVal (q : Packet n α) (v : α) : Packet n α := .mk v q.missing 0 q.sub

/-- Is `c` a child? -/
def Packet.kid (q : Packet n α) (c : Fin n) : Bool := match q.sub c with | .no => false | _ => true
/-- `size()` is not 0. -/
def Packet.hasKids (q : Packet n α) : Bool := (List.finRange n).any q.kid

/-- The node that `path` leads to from `x`. -/
def dest (x : Fin n) : List (Fin n) → Fin n
  | [] => x
  | c :: path => dest c path

/-- The packet at the end of `path` (`reverseLookup`). -/
def Packet.get : Packet n α → List (Fin n) → Option (Packet n α)
  | q, [] => some q
  | q, c :: path => match q.sub c with
    | .pkt s => s.get path
    | _ => none

/-- Applies `g` to the packet at the end of `path`.  Every packet on the way is replaced with a copy that is
`missing` (`copy_branch` and `set_missing` of `reverseLookup`).  Before 8be9434a5 the C++ left out `missing`
where the same transaction had made the copy already.  Here it is always set. -/
def Packet.edit (g : Packet n α → Option (Packet n α)) :
    Packet n α → List (Fin n) → Option (Packet n α)
  | q, [] => g q
  | q, c :: path => match q.sub c with
    | .pkt s => (s.edit g path).map fun s' => (q.set c (.pkt s')).mark true
    | _ => none

/-- Puts the stamp `k` on every packet from the root to the end of `path`.  Before 8be9434a5 the C++ renewed
the packet of the root alone. -/
def Packet.renew (k : Nat) : Packet n α → List (Fin n) → Packet n α
  | .mk v m _ f, [] => .mk v m k f
  | .mk v m _ f, c :: path => match f c with
    | .pkt s => .mk v m k (upd f c (.pkt (s.renew k path)))
    | _ => .mk v m k f

variable [DecidableEq α]

mutual
def Packet.dec : (a b : Packet n α) → Decidable (a = b)
  | .mk v m s f, .mk v' m' s' f' =>
    have : Decidable (∀ i, f i = f' i) := @Nat.decidableForallFin n _ (fun i => Slot.dec (f i) (f' i))
    if h : v = v' ∧ m = m' ∧ s = s' ∧ ∀ i, f i = f' i then
      isTrue (by obtain ⟨rfl, rfl, rfl, h⟩ := h; rw [funext h])
    else isFalse (by rintro ⟨⟩; exact h ⟨rfl, rfl, rfl, fun _ => rfl⟩)
def Slot.dec : (a b : Slot n α) → Decidable (a = b)
  | .no, .no => isTrue rfl
  | .null, .null => isTrue rfl
  | .pkt a, .pkt b => match Packet.dec a b with
    | isTrue h => isTrue (by rw [h])
    | isFalse h => isFalse (by rintro ⟨⟩; exact h rfl)
  | .no, .null => isFalse (by rintro ⟨⟩)
  | .no, .pkt _ => isFalse (by rintro ⟨⟩)
  | .null, .no => isFalse (by rintro ⟨⟩)
  | .null, .pkt _ => isFalse (by rintro ⟨⟩)
  | .pkt _, .no => isFalse (by rintro ⟨⟩)
  | .pkt _, .null => isFalse (by rintro ⟨⟩)
end
instance : DecidableEq (Packet n α) := Packet.dec
instance : DecidableEq (Slot n α) := Slot.dec
deriving instance DecidableEq for Content
deriving instance DecidableEq for Wrap

mutual
/-- Sets the payload of every node with a packet here to `g` (`tr[*node] = ...`).  `x` is the node of this
packet.  Where nothing changes, the packet stays the same one. -/
def Packet.write (g : Fin n → α) (x : Fin n) : Packet n α → Packet n α
  | .mk v m s f =>
    if (.mk (g x) m s fun c => (f c).write g c) = Packet.mk v m s f then .mk v m s f
    else .mk (g x) m 0 fun c => (f c).write g c
def Slot.write (g : Fin n → α) (c : Fin n) : Slot n α → Slot n α
  | .no => .no
  | .null => .null
  | .pkt q => .pkt (q.write g c)
end

mutual
/-- Sets the payload of the nodes in `S` alone to `g`.  `x` is the node of this packet. -/
def Packet.put (S : Fin n → Bool) (g : Fin n → α) (x : Fin n) : Packet n α → Packet n α
  | .mk v m s f =>
    if (.mk (if S x then g x else v) m s fun c => (f c).put S g c) = Packet.mk v m s f then .mk v m s f
    else .mk (if S x then g x else v) m 0 fun c => (f c).put S g c
def Slot.put (S : Fin n → Bool) (g : Fin n → α) (c : Fin n) : Slot n α → Slot n α
  | .no => .no
  | .null => .null
  | .pkt q => .pkt (q.put S g c)
end

mutual
/-- The payload of node `d`.  `x` is the node of this packet. -/
def Packet.find (d x : Fin n) : Packet n α → Option α
  | .mk v _ _ f => if d = x then some v else (List.finRange n).findSome? fun c => (f c).find d c
def Slot.find (d c : Fin n) : Slot n α → Option α
  | .pkt q => q.find d c
  | _ => none
end

mutual
/-- The packet of node `d`.  `x` is the node of this packet. -/
def Packet.node (d x : Fin n) : Packet n α → Option (Packet n α)
  | .mk v m s f => if d = x then some (.mk v m s f) else (List.finRange n).findSome? fun c => (f c).node d c
def Slot.node (d c : Fin n) : Slot n α → Option (Packet n α)
  | .pkt q => q.node d c
  | _ => none
end

/-- The payload and the list of each node in `S` (`none` for the others). -/
def Packet.reads (q : Packet n α) (S : Fin n → Bool) (x : Fin n) : Fin n → Option (α × (Fin n → Bool)) :=
  fun d => if S d then (q.node d x).map fun r => (r.val, r.kid) else none

/-- The values a transaction sees; `none` for a node that is not in the packet `q` of `x`. -/
def Packet.view (q : Packet n α) (x : Fin n) : Fin n → Option α := fun d => q.find d x

mutual
/-- At every depth, the nodes of the null slots satisfy `ok`. -/
def Packet.nulls (ok : Fin n → Bool) : Packet n α → Bool
  | .mk _ _ _ f => (List.finRange n).all fun c => (f c).nulls ok c
def Slot.nulls (ok : Fin n → Bool) (c : Fin n) : Slot n α → Bool
  | .no => true
  | .null => ok c
  | .pkt q => q.nulls ok
end

/-- `allSubReachable()`: every node of a null slot has its packet elsewhere in the packet `q` of `x`. -/
def Packet.gate (q : Packet n α) (x : Fin n) : Bool := q.nulls fun c => (q.view x c).isSome

/-- Some child has no packet here, or a `missing` one (the local variable `missing` of `bundle()`). -/
def Packet.partial (q : Packet n α) : Bool := (List.finRange n).any fun c =>
  match q.sub c with | .no => false | .null => true | .pkt s => s.missing

end

/-! ## Transactions -/

/-- A change to a list of children. -/
inductive Act (n : Nat) (α : Type) where
  /-- `insert(tr, c)`: makes `c` a child.  `c` may have a parent already. -/
  | insert (c : Fin n)
  /-- `insert(tr, c, true)` (online insertion): the same, but takes in the packet of `c` as well, so that the
  transaction can go on reading and writing it. -/
  | online (c : Fin n)
  /-- `release(tr, c)`: removes the child `c`. -/
  | release (c : Fin n)
  /-- `swap(tr, x, y)`: changes the order.  The model has no order, so this only sets `missing`. -/
  | swap
  /-- `tr[*node] = ...`, and whatever else the code does with its own packets: reads the nodes in `S`, payloads and
  lists, and writes the values of `g` to all of them.  If one of them cannot be seen, or if `g` gives `none`, this ends
  with an exception.  `path` is not used. -/
  | write (S : Fin n → Bool) (g : (Fin n → Option (α × (Fin n → Bool))) → Option (Fin n → α))

/-- Whose children change, given as the path from the root of the transaction to that node. -/
structure Op (n : Nat) (α : Type) where
  path : List (Fin n)
  act : Act n α

/-- What a `SingleTransaction` does with the contents `α` of its node.  In the C++ a packet has more beside the list
than the payload: the number of the node (`m_number`, from 65c8632df on; see `KameNum`).  `α` is all of that. -/
structure Part (α : Type) where
  /-- The test before the CAS: is the payload in the packet of now, `now`, the one in the snapshot, `old`? -/
  same (now old : α) : Bool
  /-- What is written then.  The payload is made from that in the snapshot; all the rest is that of now. -/
  write (now old : α) : α
  refl : ∀ a, same a a = true
  /-- If the payload is as it was, nothing else that was in the snapshot matters.  In 65c8632df this did not hold: the
  number was that of the snapshot. -/
  ok : ∀ now old, same now old = true → write now old = write now now

/-- If there is nothing but the payload. -/
def Part.all {α : Type} [DecidableEq α] (f : α → α) : Part α where
  same now old := now = old
  write _ old := f old
  refl _ := by simp
  ok _ _ h := by simp only [decide_eq_true_eq] at h; rw [h]

/-- A transaction.  It may write any function of what it reads. -/
inductive Tx (n : Nat) (α : Type) where
  /-- `Transaction`: reads the subtree of `x` (`none` outside it), writes the values of `f` to all of its
  nodes, and then does `ops` in order. -/
  | tree (x : Fin n) (f : (Fin n → Option α) → Fin n → α) (ops : List (Op n α))
  /-- `SingleTransaction` (`trans(x)`): reads and writes the payload of `x` alone. -/
  | single (x : Fin n) (f : Part α)

def Tx.node {n α} : Tx n α → Fin n
  | .tree x _ _ => x
  | .single x _ => x

def Tx.isSingle {n α} : Tx n α → Bool
  | .tree _ _ _ => false
  | .single _ _ => true

/-! ## Threads -/

/-- The local variables of one `bundle()` in progress. -/
structure Frame (n : Nat) (α : Type) where
  /-- The node being bundled (`supernode`). -/
  node : Fin n
  /-- `supscope`: the wrapper its `Linkage` should have. -/
  sup : Wrap n α
  /-- `subwrappers_org`: the wrappers of the children when they were collected. -/
  org : Fin n → Option (Wrap n α)
  /-- `newpacket`: the packet being made. -/
  new : Packet n α
  /-- The children that are done in this phase. -/
  done : Fin n → Bool

/-- In the middle of an online insertion: the child `c` goes to the end of `path` from the root of the transaction.
`old` is `m_oldpacket`, `new` is the packet with a slot for `c` (null) added, `ops` is the changes still to do. -/
structure Job (n : Nat) (α : Type) where
  old : Packet n α
  new : Packet n α
  path : List (Fin n)
  c : Fin n
  ops : List (Op n α)

/-- Who called `bundle()`. -/
inductive Caller (n : Nat) (α : Type) where
  /-- `Node::snapshot`. -/
  | snapshot
  /-- `insert(tr, c, true)`, to collect the child `c` (`bundle_subpacket(0, ...)`). -/
  | online (j : Job n α)
  /-- The next `bundle()` outside. -/
  | bundle (F : Frame n α) (outer : Caller n α)

/-- Is it an inner `bundle()`, not the outermost one called from `Node::snapshot`? -/
def Caller.inner : Caller n α → Bool
  | .snapshot => false
  | _ => true

/-- In the middle of `release()`: taking the child `c` off its parent `p`. -/
structure Unload (n : Nat) (α : Type) where
  p : Fin n
  c : Fin n
  /-- The wrapper of `c` read at the start (`nullsubwrapper`). -/
  wrap : Wrap n α
  /-- The packet to leave with `c` (`newsubwrapper->packet()`). -/
  keep : Packet n α
  /-- The packet without `c` (`newpacket`), and the changes still to do. -/
  new : Packet n α
  ops : List (Op n α)
  /-- The path from the root of the transaction to `p`. -/
  path : List (Fin n)

/-- What to do once the commit has succeeded. -/
inductive Goal (n : Nat) (α : Type) where
  /-- The transaction is over. -/
  | done
  /-- It was the commit in the middle of `release()`: go on with the rest. -/
  | unload (u : Unload n α)
  /-- It was the first commit in the middle of an online insertion: go on to collect the child. -/
  | online (j : Job n α)
  /-- It was the second one: attach the child collected (wrapper `w`, packet `q`) to the parent. -/
  | attach (j : Job n α) (w : Wrap n α) (q : Packet n α)
  /-- Tried to release a child that it had inserted online and changed since.  If the commit in the middle (`renewRoot`
  in `release()`) finds the root as it was, the transaction ends with an exception. -/
  | raise

/-- Why a thread is walking up the parents. -/
inductive Why (n : Nat) (α : Type) where
  /-- To take a snapshot (`walkUpChain()`). -/
  | snapshot (tx : Tx n α)
  /-- To have its own packet first, in order to take a snapshot (`unbundle()` in `Node::snapshot`). -/
  | promote (tx : Tx n α)
  /-- To commit (`unbundle()` in `Node::commit`).  `old` is `m_oldpacket`, `next` is the packet to write. -/
  | commit (tx : Tx n α) (old next : Packet n α) (goal : Goal n α)
  /-- To take the child `c`, which `bundle()` is collecting, out of the parent it is in now (`unbundle()` in
  `bundle_subpacket`).  `w` is the wrapper of `c` read then. -/
  | collect (tx : Tx n α) (outer : Caller n α) (F : Frame n α) (c : Fin n) (w : Wrap n α)
  /-- To take the child that an online insertion is collecting out of the parent it is in now. -/
  | online (tx : Tx n α) (j : Job n α)

/-- One level on the way: the node, the wrapper read, and the latest packet. -/
structure Level (n : Nat) (α : Type) where
  node : Fin n
  wrap : Wrap n α
  pkt : Packet n α

/-- `CASInfo`: replaces the wrapper of `node`, `old`, with one that has its own packet `new`.
Before 8be9434a5 the C++ left a released node's wrapper saying that the packet is in the parent. -/
structure Entry (n : Nat) (α : Type) where
  node : Fin n
  old : Wrap n α
  new : Packet n α

/-- Where a thread is, with its local variables at that point.
`outer` is who called the `bundle()` in progress. -/
inductive Pc (n : Nat) (α : Type) where
  | idle
  /- `Node::snapshot` → `Node::bundle` -/
  | snapshot (tx : Tx n α)
  | enter (tx : Tx n α) (outer : Caller n α) (x : Fin n) (w : Wrap n α)
  | collect (tx : Tx n α) (outer : Caller n α) (F : Frame n α)
  | phase3 (tx : Tx n α) (outer : Caller n α) (F : Frame n α)
  | disturbed (tx : Tx n α) (F : Frame n α) (outer : Caller n α)
  /- `Node::release` → `Node::commit` -/
  | release (tx : Tx n α) (old new : Packet n α) (path : List (Fin n)) (c : Fin n)
      (keep : Packet n α) (ops : List (Op n α))
  | commit (tx : Tx n α) (old next : Packet n α) (goal : Goal n α)
  | unload (tx : Tx n α) (old : Packet n α) (u : Unload n α)
  /- Online insertion in `Node::insert`, then `Node::commit` -/
  | gather (tx : Tx n α) (j : Job n α)
  | attach (tx : Tx n α) (j : Job n α) (w : Wrap n α) (q : Packet n α)
  /- When the packet is in a parent: walk up, check on the way back, then take out from the top down -/
  | climb (why : Why n α) (path : List (Fin n × Wrap n α))
  | check (why : Why n α) (up : Level n α) (es : List (Entry n α)) (todo : List (Fin n × Wrap n α))
  | unbundle (why : Why n α) (es : List (Entry n α)) (me : Level n α)
  /-- The C++ would use a null pointer here.  Proved not to happen. -/
  | crashed

/-- How to take a step.  The model does not say which happens; it allows them all. -/
inductive Choice (n : Nat) (α : Type) where
  | start (tx : Tx n α)
  /-- Go on.  If it is a CAS, it succeeds. -/
  | ok
  /-- Fail.  A CAS may fail even if the pointer matches. -/
  | fail
  /-- Collect the child `c`, or succeed in the CAS on the child `c`. -/
  | child (c : Fin n)
  /-- In `phase3`, only check that the child `c`, whose slot is null, is as it was when collected. -/
  | same (c : Fin n)
  /-- Go on another way (no tagging in `enter`, collecting again in `phase3`). -/
  | other
  /-- The child to collect was already in this thread's own `bundle()` (`COLLIDED`).  The C++ tells by a serial
  number.  Here a thread may conclude so at any time. -/
  | collide
  /-- Finish `phase3` with `missing` still set. -/
  | leave

/-- What can be seen of a step from outside. -/
inductive Event (n : Nat) (α : Type) where
  | silent
  /-- A transaction (or a snapshot) has started. -/
  | start (tx : Tx n α)
  /-- A `Snapshot` was made, with the packet `q`. -/
  | snapshot (tx : Tx n α) (q : Packet n α)
  /-- `commit()` succeeded. -/
  | commit (tx : Tx n α)

/-! ## One step -/

variable {n : Nat} {α : Type} [DecidableEq α]

/-- Writes a new wrapper to the `Linkage` of node `a`. -/
def Mem.set (m : Mem n α) (a : Fin n) (x : Content n α) : Mem n α :=
  { link := upd m.link a ⟨m.next, x⟩, next := m.next + 1 }

/-- The packet in a wrapper (`packet()`). -/
def Content.packet : Content n α → Option (Packet n α)
  | .own q => some q
  | .ref _ keep => keep

/-- `bundledBy()`. -/
def Content.parent : Content n α → Option (Fin n)
  | .own _ => none
  | .ref p _ => some p

/-- All the children are done. -/
def Frame.allDone (F : Frame n α) : Prop := ∀ c, F.new.kid c = true → F.done c = true
instance (F : Frame n α) : Decidable F.allDone := by unfold Frame.allDone; infer_instance

/-- Starts a `bundle()`. -/
def Frame.begin (x : Fin n) (w : Wrap n α) (q : Packet n α) : Frame n α :=
  { node := x, sup := w, org := fun _ => none, new := q, done := fun _ => false }

/-- The child `c` is collected, with the wrapper `w` and the slot `s`. -/
def Frame.take (F : Frame n α) (c : Fin n) (w : Wrap n α) (s : Slot n α) : Frame n α :=
  { F with org := upd F.org c (some w), new := F.new.set c s, done := upd F.done c true }

/-- A packet that is made `missing` if it has children. -/
def Packet.markKids (q : Packet n α) : Packet n α := if q.hasKids then q.mark true else q

/-- The new packet of a parent that a child is taken out of.  It is `missing` if there are children.  It must be a
new one even if there are none: a child that is being inserted online is not in the list of this parent yet.
Before 28262837b the C++ could leave the parent as it was when the child was not in its list (H, M). -/
def Packet.renewed (q : Packet n α) : Packet n α := q.mark q.hasKids

/-- Adds the child `c` (`Node::insert`).  If it is a child already, this ends with an exception (in the C++
from 685d53f86 on; an assertion before). -/
def Packet.add (c : Fin n) (q : Packet n α) : Option (Packet n α) :=
  if q.kid c then none else some ((q.set c .null).mark true)

/-- Removes the child `c` (`Node::release`).  If children remain, the packet becomes `missing`: the packet of
one of them may have been inside `c`.  Before 7cf0a4c6f the C++ did not set it. -/
def Packet.drop (c : Fin n) (q : Packet n α) : Option (Packet n α) :=
  if q.kid c then
    let q := q.set c .no
    some (q.mark q.hasKids)
  else none

/-- The slot for `c` in the packet at the end of `path`. -/
def Packet.slot (q : Packet n α) (path : List (Fin n)) (c : Fin n) : Slot n α :=
  match q.get path with
  | some q => q.sub c
  | none => .no

/-- Is it `insert(tr, c, true)`? -/
def Act.isOnline (c : Fin n) : Act n α → Bool
  | .online d => d = c
  | _ => false

/-- With the changes `rest` still to do, has this transaction already inserted `c` online at the end of `path`?
The C++ keeps a list of them (`m_inserted_online`).  Before 253903f72 it went by the serial of the wrapper of `c`,
and could take a packet that another transaction had left there for one that it had inserted itself. -/
def Tx.placed : Tx n α → List (Op n α) → List (Fin n) → Fin n → Bool
  | .tree _ _ ops, rest, path, c =>
      (ops.take (ops.length - rest.length)).any fun op => op.act.isOnline c && decide (op.path = path)
  | .single _ _, _, _, _ => false

/-- Does `insert()`, `release()` and `swap()` in order, up to where a `release()` reads shared memory.
If the path leads nowhere, this ends with an exception. -/
def edit (tx : Tx n α) (old new : Packet n α) : List (Op n α) → Pc n α
  | [] => .commit tx old new .done
  | ⟨path, .insert c⟩ :: ops =>                           -- `Node::insert`
      match new.edit (Packet.add c) path with
      | some new => edit tx old new ops
      | none => .idle
  | ⟨path, .online c⟩ :: ops =>
      match new.edit (Packet.add c) path with
      | some new =>
          if tx.placed (⟨path, .online c⟩ :: ops) path c then edit tx old new ops -- the second time: stays null
          else .commit tx old old (.online ⟨old, new, path, c, ops⟩) -- commit first
      | none => .idle
  | ⟨_, .write S g⟩ :: ops =>
      if ∀ d, S d = true → (new.find d tx.node).isSome then
        match g (new.reads S tx.node) with
        | some v => edit tx old (new.put S v tx.node) ops
        | none => .idle
      else .idle
  | ⟨path, .swap⟩ :: ops =>                               -- `Node::swap`
      match new.edit (fun q => some (q.mark true)) path with
      | some new => edit tx old new ops
      | none => .idle
  | ⟨path, .release c⟩ :: ops =>                          -- `Node::release`
      match new.edit (Packet.drop c) path, new.slot path c with
      | some new', .pkt keep =>
          match old.slot path c with
          | .pkt _ => .release tx old new'.markKids path c keep ops
          | _ =>                                          -- it, or a node above, was inserted online
              if tx.placed ops path c then .release tx old new'.markKids path c keep ops
              else .idle                                  -- a node above it: ends with an exception
      | some new', _ => edit tx old new'.markKids ops
      | none, _ => .idle

/-- The packet of the snapshot is `q`.  Goes on to the writes and the changes. -/
def begin (tx : Tx n α) (q : Packet n α) : Pc n α × Event n α :=
  (match tx with
   | .tree x f ops => edit tx q (q.write (f (q.view x)) x) ops
   | .single _ _ => .commit tx q q .done,
   .snapshot tx q)

/-- Does the wrapper of `c` that `release()` read at the start still say that `c` is in the parent `p`? -/
def Content.inside (p : Fin n) (keep : Packet n α) : Content n α → Bool
  | .own q => q = keep
  | .ref b _ => b = p

/-- Is it in the parent `p`, with the packet `keep` left in the wrapper? -/
def Content.left (p : Fin n) (keep : Packet n α) : Content n α → Bool
  | .ref b (some q) => b = p ∧ q = keep
  | _ => false

/-- `next` is written to node `x`: the commit succeeded.  In the middle of `release()` or of an online insertion,
the packet written has the same contents and new stamps. -/
def committed (m : Mem n α) (tx : Tx n α) (x : Fin n) (next : Packet n α) :
    Goal n α → Mem n α × Pc n α × Event n α
  | .done => (m.set x (.own next), .idle, .commit tx)
  | .unload u =>
      let next := next.renew m.next u.path
      (m.set x (.own next), .unload tx next u, .silent)
  | .online j =>
      let next := next.renew m.next []
      (m.set x (.own next), .gather tx { j with old := next }, .silent)
  | .attach j w q =>
      let next := next.renew m.next []
      (m.set x (.own next), .attach tx { j with old := next } w q, .silent)
  | .raise => (m.set x (.own (next.renew m.next [])), .idle, .silent)

/-- An online insertion has found the latest packet of the child, `q`.  If it is `missing`, the child is bundled
first. -/
def gathered (tx : Tx n α) (j : Job n α) (w : Wrap n α) (q : Packet n α) : Pc n α :=
  if q.missing then .enter tx (.online j) j.c w else .commit tx j.old j.old (.attach j w q)

/-- `bundle(x)` succeeded.  The outermost one makes the snapshot; an inner one has collected `x`. -/
def bundled (tx : Tx n α) (outer : Caller n α) (x : Fin n) (w : Wrap n α)
    (q : Packet n α) : Pc n α × Event n α :=
  match outer with
  | .snapshot => begin tx q
  | .online j => (.commit tx j.old j.old (.attach j w q), .silent)
  | .bundle F outer => (.collect tx outer (F.take x w (.pkt q)), .silent)

/-- `bundle()` returned `DISTURBED`.  The outermost one starts again. -/
def giveUp (tx : Tx n α) : Caller n α → Pc n α
  | .snapshot => .snapshot tx
  | .online j => .gather tx j
  | .bundle F outer => .disturbed tx F outer

/-- When walking up fails, go back to the start of the loop it was called from. -/
def Why.again : Why n α → Pc n α
  | .snapshot tx => .snapshot tx
  | .promote tx => .snapshot tx
  | .commit tx old next goal => .commit tx old next goal
  | .collect tx outer F _ _ => .disturbed tx F outer
  | .online tx j => .gather tx j

/-- Back at the bottom.  `me` is the level of the node it started from. -/
def arrive (why : Why n α) (es : List (Entry n α)) (me : Level n α) : Pc n α × Event n α :=
  match why with
  | .snapshot tx =>
      if tx.isSingle || !me.pkt.missing then begin tx me.pkt          -- `SnapshotStatus::SUCCESS` or `NODE_MISSING`
      else (.climb (.promote tx) [(me.node, me.wrap)], .silent)        -- `unbundle()`
  | .commit tx old _ _ =>
      if tx.isSingle || me.pkt = old then (.unbundle why es me, .silent)
      else (.idle, .silent)                               -- changed after the snapshot (`SUBVALUE_HAS_CHANGED`)
  | _ => (.unbundle why es me, .silent)

/-- When this thread itself has replaced the wrapper of the parent it is bundling (`supscope_super` in
`unbundle()`).  Gives up if that was not the wrapper it remembers. -/
def Why.follow (why : Why n α) (e : Entry n α) (w : Wrap n α) : Option (Why n α) :=
  match why with
  | .collect tx outer F c wc =>
      if e.node = F.node then
        if F.sup = e.old then some (.collect tx outer { F with sup := w } c wc) else none
      else some why
  | _ => some why

/-- One step of one thread.  `none` means that the choice is not possible. -/
def step (m : Mem n α) : Pc n α → Choice n α → Option (Mem n α × Pc n α × Event n α)

  | .idle, .start tx => some (m, .snapshot tx, .start tx)

  /- ### `Node::snapshot` -/

  | .snapshot tx, .ok =>
      let x := tx.node
      match (m.link x).content with
      | .own q =>
          if tx.isSingle || !q.missing then               -- the snapshot as it is
            let (pc, e) := begin tx q
            some (m, pc, e)
          else some (m, .enter tx .snapshot x (m.link x), .silent) -- to `bundle()`
      | .ref _ _ => some (m, .climb (.snapshot tx) [(x, m.link x)], .silent)     -- `walkUpChain()`

  /- ### `Node::bundle` -/

  -- Entry: use the packet if another thread has completed it, or else replace the wrapper with one's own.
  | .enter tx outer x w, .ok =>
      match m.link x with
      | ⟨i, .own r⟩ =>
          if !r.missing then
            let (pc, e) := bundled tx outer x ⟨i, .own r⟩ r
            some (m, pc, e)
          else if m.link x = w then
            let m' := m.set x (.own r)
            some (m', .collect tx outer (.begin x (m'.link x) r), .silent)
          else none
      | _ => none
  -- The entry CAS is left out if the wrapper has this thread's serial already.
  | .enter tx outer x w, .other =>
      match w.content with
      | .own q => some (m, .collect tx outer (.begin x w q), .silent)
      | .ref _ _ => none
  | .enter tx outer _ _, .fail => some (m, giveUp tx outer, .silent)

  -- Phase 1 (with `bundle_subpacket`): collect the latest packet of the child `c`.
  | .collect tx outer F, .child c =>
      if F.new.kid c = true ∧ F.done c = false then
        let w := m.link c
        if F.org c = some w then                          -- as when it was last collected
          some (m, .collect tx outer { F with done := upd F.done c true }, .silent)
        else
          let take q :=
            if q.missing then .enter tx (.bundle F outer) c w  -- bundle the child first
            else .collect tx outer (F.take c w (.pkt q))  -- collected
          let detach := .climb (.collect tx outer F c w) [(c, w)]
          match w.content with
          | .own q => some (m, take q, .silent)
          | .ref p keep =>
              if p = F.node then
                match F.new.sub c, keep with
                | .pkt s, _ => some (m, if s.missing then detach                 -- `need_for_unbundle`
                    else .collect tx outer (F.take c w (.pkt s)), .silent)       -- as it is
                | _, some q => some (m, if q.missing then detach                 -- re-inserted (J)
                    else .collect tx outer (F.take c w (.pkt q)), .silent)
                | _, none => some (m, .disturbed tx F outer, .silent)            -- `DISTURBED`
              else some (m, detach, .silent)                                     -- in another parent
      else none

  -- The child could not be collected: go on if this node is as it was, stop if it has changed.
  | .disturbed tx F outer, .ok =>
      if m.link F.node = F.sup then some (m, .collect tx outer F, .silent)
      else some (m, giveUp tx outer, .silent)

  -- Phase 2: write the collected packets, still `missing`.
  | .collect tx outer F, .ok =>
      if F.allDone ∧ m.link F.node = F.sup then
        let q := F.new.mark true
        let m' := m.set F.node (.own q)
        some (m', .phase3 tx outer
          { F with sup := m'.link F.node, new := q, done := fun _ => false }, .silent)
      else none
  | .collect tx outer _, .fail => some (m, giveUp tx outer, .silent)

  -- Phase 3: if a child is as it was when collected, make its wrapper say that the packet is in the parent.
  -- A child with a null slot is in another parent: a new wrapper with the same contents replaces its own.
  | .phase3 tx outer F, .child c =>
      if F.new.kid c = true ∧ F.done c = false ∧ F.org c = some (m.link c) then
        some (m.set c (if F.new.sub c = .null then (m.link c).content else .ref F.node none),
          .phase3 tx outer { F with done := upd F.done c true }, .silent)
      else none
  -- A child with a null slot that has the serial of this `bundle()` already is not rewritten (before 544e55526 it
  -- was, for which `bundle()` might not end).  The model does not look at the serial: a thread may do so at any time.
  | .phase3 tx outer F, .same c =>
      if F.new.kid c = true ∧ F.done c = false ∧ F.org c = some (m.link c) ∧ F.new.sub c = .null then
        some (m, .phase3 tx outer { F with done := upd F.done c true }, .silent)
      else none
  -- Collect again.  From 544e55526 on, also if Phase 1 has taken a child out of another parent.
  | .phase3 tx outer F, .other =>
      some (m, .collect tx outer { F with done := fun _ => false }, .silent)

  -- Phase 4: clear `missing` if every node of a null slot is somewhere inside.  Give up otherwise.
  | .phase3 tx outer F, .ok =>
      let q := F.new.mark false
      if F.allDone ∧ m.link F.node = F.sup ∧ q.gate F.node = true then
        let m' := m.set F.node (.own q)
        let (pc, e) := bundled tx outer F.node (m'.link F.node) q
        some (m', pc, e)
      else none
  -- An inner `bundle()` with a child whose packet is not there or `missing` hands it to the outer one, `missing`.
  | .phase3 tx outer F, .leave =>
      if F.allDone ∧ m.link F.node = F.sup ∧ outer.inner ∧ F.new.partial = true then
        let m' := m.set F.node (.own F.new)
        let (pc, e) := bundled tx outer F.node (m'.link F.node) F.new
        some (m', pc, e)
      else none
  | .phase3 tx outer _, .fail => some (m, giveUp tx outer, .silent)

  /- ### `Node::release` -/

  -- Read the wrapper of the child to be released.
  | .release tx old new path c keep ops, .ok =>
      let w := m.link c
      let p := dest tx.node path
      match old.slot path c with
      | .pkt _ =>
          if w.content.inside p keep then
            some (m, .commit tx old old (.unload ⟨p, c, w, keep, new, ops, path⟩), .silent) -- commit first
          else some (m, .idle, .silent)                   -- the commit will fail
      | _ =>                                              -- this transaction has inserted the child online
          if w.content.left p keep then some (m, edit tx old new ops, .silent) -- as inserted: only off the list
          else some (m, .commit tx old old .raise, .silent) -- changed here (an exception), or taken by others
  | .release _ _ _ _ _ _ _, .fail => some (m, .idle, .silent)

  -- Leave the packet with the released child.  If this succeeds, go on with the other changes.
  | .unload tx old u, .ok =>
      if m.link u.c = u.wrap then
        some (m.set u.c (.ref u.p (some u.keep)), edit tx old u.new u.ops, .silent)
      else some (m, .idle, .silent)
  | .unload _ _ _, .fail => some (m, .idle, .silent)

  /- ### Online insertion in `Node::insert` -/

  -- Collect the latest packet of the child to insert (`bundle_subpacket(0, ...)`).  Before 28262837b, this did not
  -- end in the case (G), and the child was collected in the case (K).
  | .gather tx j, .ok =>
      let w := m.link j.c
      let detach := .climb (.online tx j) [(j.c, w)]
      match j.old.slot j.path j.c, w.content with
      | .pkt _, _ => some (m, edit tx j.old j.new j.ops, .silent) -- put back: the slot stays null (K)
      | _, .own q => some (m, gathered tx j w q, .silent)
      | _, .ref p keep =>
          if p = dest tx.node j.path then
            match keep with
            | some q => some (m, if q.missing then detach else gathered tx j w q, .silent)
            | none => some (m, .idle, .silent)            -- another thread has inserted it here (G)
          else some (m, detach, .silent)
  -- The child is elsewhere in the tree of this transaction: the slot stays null, as with an ordinary `insert()`.
  | .gather tx j, .collide => some (m, edit tx j.old j.new j.ops, .silent)
  | .gather _ _, .fail => some (m, .idle, .silent)

  -- Attach the child to the parent, which does not list it yet.  Then go on with the rest of the changes.
  | .attach tx j w q, .ok =>
      if m.link j.c = w then
        match j.new.edit (fun r => some (r.set j.c (.pkt q))) j.path with
        | some new => some (m.set j.c (.ref (dest tx.node j.path) (some q)), edit tx j.old new j.ops, .silent)
        | none => some (m, .crashed, .silent)
      else some (m, .idle, .silent)
  | .attach _ _ _ _, .fail => some (m, .idle, .silent)

  /- ### `Node::commit` -/

  -- The child to insert online is in this transaction already: no commit in the middle either, and the slot stays
  -- null, as with an ordinary `insert()`.
  | .commit (.tree x f ops) _ _ (.online j), .collide => some (m, edit (.tree x f ops) j.old j.new j.ops, .silent)
  | .commit (.tree x f ops) old next goal, .ok =>
      match (m.link x).content with
      | .own q =>
          if q = old then                                 -- as it was at the snapshot
            some (committed m (.tree x f ops) x next goal)
          else some (m, .idle, .silent)                   -- lost to another
      | .ref _ _ => some (m, .climb (.commit (.tree x f ops) old next goal) [(x, m.link x)], .silent)
  | .commit (.single x f) old next goal, .ok =>
      match (m.link x).content with
      | .own q =>
          if f.same q.val old.val then                    -- the payload is as it was
            some (m.set x (.own (q.setVal (f.write q.val old.val))), .idle, .commit (.single x f))
          else some (m, .idle, .silent)
      | .ref _ _ => some (m, .climb (.commit (.single x f) old next goal) [(x, m.link x)], .silent)
  -- Ends without a commit (as when only a snapshot was wanted).
  | .commit _ _ _ _, .fail => some (m, .idle, .silent)

  /- ### Walking up the parents (`walkUpChainImpl`, `snapshotForUnbundle`) -/

  -- Read the parent (`ascendOneLevel`).  If its packet is in its own parent, go further up.
  | .climb why path, .ok =>
      match path with
      | (_, ⟨_, .ref p _⟩) :: _ =>
          let w := m.link p
          match w.content with
          | .own q => some (m, .check why ⟨p, w, q⟩ [] path, .silent)
          | .ref _ _ => some (m, .climb why ((p, w) :: path), .silent)
      | _ => none
  | .climb why _, .fail => some (m, why.again, .silent)

  -- From the top down: check that the wrapper is as it was read, and find the packet in that of the parent
  -- (`findChildSlot`).  Also prepare the CAS that makes the parent `missing` (`CASInfo`).
  | .check why up es todo, .ok =>
      match todo with
      | (a, w) :: rest =>
          if m.link a = w then
            let es := es ++ [⟨up.node, up.wrap, up.pkt.renewed⟩]
            let next q :=
              let me := ⟨a, w, q⟩
              if rest ≠ [] then some (m, .check why me es rest, .silent)
              else let (pc, e) := arrive why es me
                some (m, pc, e)
            match up.pkt.sub a, w.content with
            | .pkt s, _ => next s
            | _, .ref _ (some k) => next k                -- released, or being inserted online
            | _, _ => some (m, .crashed, .silent)
          else some (m, why.again, .silent)
      | [] => none
  | .check why _ _ _, .fail => some (m, why.again, .silent)

  /- ### `Node::unbundle` -/

  | .unbundle why es me, .ok =>
      match es with
      | e :: es =>                                        -- make them `missing`, from the top down
          if m.link e.node = e.old then
            let m' := m.set e.node (.own e.new)
            match why.follow e (m'.link e.node) with
            | some why => some (m', .unbundle why es me, .silent)
            | none => some (m', why.again, .silent)
          else none
      | [] =>                                             -- take out the node itself at last
          if m.link me.node = me.wrap then
            let m' := m.set me.node (.own me.pkt)
            match why with
            | .snapshot _ => none
            | .promote tx => some (m', .snapshot tx, .silent)
            | .commit (.tree x f ops) _ next goal => some (committed m (.tree x f ops) me.node next goal)
            | .commit (.single x f) old next goal => some (m', .commit (.single x f) old next goal, .silent)
            | .collect tx outer F c _ =>
                some (m', if me.pkt.missing then .enter tx (.bundle F outer) c (m'.link c)
                  else .collect tx outer (F.take c (m'.link c) (.pkt me.pkt)), .silent)
            | .online tx j => some (m', gathered tx j (m'.link j.c) me.pkt, .silent)
          else none
  -- The child was in another parent, and that one is in this thread's own `bundle()`: the slot becomes null
  -- (`COLLIDED`).
  | .unbundle (.collect tx outer F c w) _ _, .collide =>
      if w.content.parent ≠ some F.node then some (m, .collect tx outer (F.take c w .null), .silent)
      else none
  | .unbundle why es _, .fail =>
      match why, es with
      | .commit _ _ _ _, [] => some (m, .idle, .silent)   -- `SUBVALUE_HAS_CHANGED`
      | _, _ => some (m, why.again, .silent)

  | _, _ => none

/-! ## The whole: `k` threads -/

structure State (n k : Nat) (α : Type) where
  mem : Mem n α
  pc : Fin k → Pc n α

/-- The start.  The children are as in `K` (`K p c`: `c` is a child of `p`), which may be anything.  Every node
has its own packet, and no packet of a child has been collected yet. -/
def init (k : Nat) (v : Fin n → α) (K : Fin n → Fin n → Bool) : State n k α where
  mem := { link := fun a => ⟨a.val, .own (.mk (v a) ((List.finRange n).any (K a)) 0
    fun c => if K a c then .null else .no)⟩, next := n }
  pc := fun _ => .idle

/-- Thread `t` takes one step, `e` happens, and `s` becomes `s'`. -/
def Step {k : Nat} (s : State n k α) (t : Fin k) (e : Event n α) (s' : State n k α) : Prop :=
  ∃ ch pc', step s.mem (s.pc t) ch = some (s'.mem, pc', e) ∧ s'.pc = upd s.pc t pc'

/-- From the values `v` and the children `K`, the events `es` (who did what, latest first) can lead to `s`. -/
inductive Run {k : Nat} (v : Fin n → α) (K : Fin n → Fin n → Bool) :
    List (Fin k × Event n α) → State n k α → Prop where
  | init : Run v K [] (init k v K)
  | step {es s t e s'} : Run v K es s → Step s t e s' → Run v K ((t, e) :: es) s'

/-- `q` is the current packet of node `a`, found from the wrapper of `a` by following the parents. -/
inductive Latest (m : Mem n α) : Fin n → Packet n α → Prop where
  /-- It has its own packet. -/
  | own {a q} : (m.link a).content = .own q → Latest m a q
  /-- The packet is inside that of the parent. -/
  | inside {a p keep r q} : (m.link a).content = .ref p keep → Latest m p r → r.sub a = .pkt q → Latest m a q
  /-- The parent's packet does not have it: the packet left at the release. -/
  | kept {a p q r} : (m.link a).content = .ref p (some q) → Latest m p r → (∀ s, r.sub a ≠ .pkt s) → Latest m a q

end KameDag
