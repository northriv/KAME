/-!
# KAME's STM: a transaction writes only to its own copies

In `KameDag` and `KameLive` a packet is just a value, and `tr[*node] = …` makes a new one.  The C++ writes **in place**,
without another copy, to what the same transaction has copied before.  It tells such a copy only by its `m_serial` being
the serial of the transaction (`reverseLookup` and what it calls, and `Transaction::operator[]`).  Here the objects have
addresses, to see that this is right.

There are three kinds of objects: `Packet`, `PacketList` (with a serial) and `Payload` (with a serial).

This is `kamestm/transaction_impl.h` as of 253903f72, where `release()` erases no serials (R) and a transaction keeps a
list of what it has inserted online (S; see the table in `README.md`).  `NodeList` (`subnodes()`) is left out: it is
always copied together with the `PacketList`, whatever the serial.  `bundle()`, `unbundle()` and the commits in the
middle of a transaction do not look at the serial either, and write only to what they have just made.  They are one step
here (`make`), which puts down the finished object.
-/
namespace KameOwn

/-- The address of an object (a pointer in the C++). -/
abbrev Addr := Nat

/-- One object.  `V` is the type of what a payload holds, and may be any. -/
inductive Obj (V : Type) where
  /-- `Packet`: `payload()`, `subpackets()` (`none` without children), `m_missing`. -/
  | packet (pay : Addr) (list : Option Addr) (missing : Bool)
  /-- `PacketList`: `m_serial`, and the packet of the `i`-th child (`none` for null, and out of range). -/
  | list (serial : Nat) (sub : Nat → Option Addr)
  /-- `Payload`: `m_serial`, and the user's value. -/
  | payload (serial : Nat) (val : V)

/-- The object that the `i`-th pointer points to. -/
def Obj.ref {V} : Obj V → Nat → Option Addr
  | .packet x _ _, 0 => some x
  | .packet _ l _, 1 => l
  | .packet _ _ _, _ => none
  | .list _ sub, i => sub i
  | .payload _ _, _ => none

/-- `m_serial`.  A `Packet` has none. -/
def Obj.serial {V} : Obj V → Option Nat
  | .packet _ _ _ => none
  | .list s _ => some s
  | .payload s _ => some s

abbrev Heap (V : Type) := Addr → Obj V

/-- Changes a function at one place only. -/
def upd {ι β : Type} [DecidableEq ι] (f : ι → β) (i : ι) (x : β) : ι → β := fun j => if j = i then x else f j

/-- The path `π` (which pointer to follow each time) leads from `a` to `b`. -/
inductive At {V} (h : Heap V) : Addr → List Nat → Addr → Prop where
  | nil {a} : At h a [] a
  | cons {a i b π c} : (h a).ref i = some b → At h b π c → At h a (i :: π) c

/-- A transaction in progress (one attempt). -/
structure Tx where
  /-- `m_serial`.  `none`: it does not look at the serial any more (inside the commit of a `SingleTransaction`). -/
  serial : Option Nat
  /-- `m_packet`. -/
  cur : Addr
  /-- The `m_packet` that it started with. -/
  first : Addr
  /-- Where the lookup is now: at the `i`-th place of the `PacketList` `l`.  `none` is `m_packet` itself. -/
  slot : Option (Addr × Nat)
  /-- The packet that `reverseLookup(…, true, m_serial)` has returned. -/
  held : Option Addr
  /-- The packet that `release()` has taken off the list (`newsubwrapper->packet()`). -/
  gone : Option Addr

/-- What is shared. -/
structure Sh (V : Type) where
  h : Heap V
  /-- The next address to use. -/
  n : Addr
  /-- The next serial to use (`SerialGenerator::gen()`). -/
  g : Nat
  /-- What has ever been in shared memory.  The snapshots of other threads come from here. -/
  out : Addr → Prop

variable {V : Type}

/-- The objects that other threads can see. -/
def Sh.Seen (σ : Sh V) (a : Addr) : Prop := ∃ r π, σ.out r ∧ At σ.h r π a

/-- The packet that the lookup is at (`*foundpacket`). -/
def look (h : Heap V) (x : Tx) : Option Addr :=
  match x.slot with
  | none => some x.cur
  | some (l, i) => (h l).ref i

/-- Replaces what the lookup is at with `p` (`*foundpacket = p`).  In a slot, this writes to the `PacketList` in
place. -/
def put (h : Heap V) (x : Tx) (p : Addr) : Option (Heap V × Tx) :=
  match x.slot with
  | none => some (h, { x with cur := p })
  | some (l, i) => match h l with
    | .list s sub => some (upd h l (.list s (upd sub i (some p))), x)
    | _ => none

/-- A change of the list of children: which place of the old list is the `i`-th of the new one. -/
inductive Edit where
  /-- `insert()`: a null slot is added at the end.  (Out of range is null here, too, so nothing changes.) -/
  | insert
  /-- `release()`: the `j`-th is taken out. -/
  | release (j : Nat)
  /-- `swap()`. -/
  | swap (a b : Nat)

def Edit.from : Edit → Nat → Nat
  | .insert, i => i
  | .release j, i => if i < j then i else i + 1
  | .swap a b, i => if i = a then b else if i = b then a else i

/-- The packet taken out. -/
def Edit.gone (sub : Nat → Option Addr) : Edit → Option Addr
  | .release j => sub j
  | _ => none

/-- With `l` as `subpackets()`, the list is `sub`. -/
def Lists (h : Heap V) (l : Option Addr) (sub : Nat → Option Addr) : Prop :=
  match l with
  | none => sub = fun _ => none
  | some l => ∃ s, h l = .list s sub

/-- One step of one transaction.  `some x`: in progress; `none`: not. -/
inductive Act : Sh V → Option Tx → Sh V → Option Tx → Prop where
  /-- Start: takes a packet that can be seen, as it is, with a new serial (`Node::snapshot`, `Transaction(Snapshot)`).
  -/
  | start {σ a} : σ.Seen a → Act σ none { σ with g := σ.g + 1 } (some ⟨some σ.g, a, a, none, none, none⟩)
  /-- The lookup begins at `m_packet`. -/
  | enter {σ x} : Act σ (some x) σ (some { x with slot := none, held := none })
  /-- If the list has another serial, copies the packet and the list (`reverseLookupWithHint`, `forwardLookup`). -/
  | touch {σ x s p y l m s' sub h' x'} : x.serial = some s → look σ.h x = some p → σ.h p = .packet y (some l) m →
      σ.h l = .list s' sub → s' ≠ s →
      put (upd (upd σ.h σ.n (.list s sub)) (σ.n + 1) (.packet y (some σ.n) m)) x (σ.n + 1) = some (h', x') →
      Act σ (some x) { σ with h := h', n := σ.n + 2 } (some { x' with held := none })
  /-- `set_missing`, in the same two.  The list has the serial of this transaction: writes in place. -/
  | missing {σ x s p y l m sub} : x.serial = some s → look σ.h x = some p → σ.h p = .packet y (some l) m →
      σ.h l = .list s sub → Act σ (some x) { σ with h := upd σ.h p (.packet y (some l) true) } (some x)
  /-- Goes down to the packet of a child.  By now the list has the serial of this transaction. -/
  | down {σ x s p y l m sub i} : x.serial = some s → look σ.h x = some p → σ.h p = .packet y (some l) m →
      σ.h l = .list s sub → sub i ≠ none → Act σ (some x) σ (some { x with slot := some (l, i), held := none })
  /-- Found.  If the payload has another serial, copies the packet before returning it (`reverseLookup`). -/
  | copy {σ x s p y l m s' v h' x'} : x.serial = some s → look σ.h x = some p → σ.h p = .packet y l m →
      σ.h y = .payload s' v → s' ≠ s →
      put (upd σ.h σ.n (.packet y l m)) x σ.n = some (h', x') →
      Act σ (some x) { σ with h := h', n := σ.n + 1 } (some { x' with slot := none, held := some σ.n })
  /-- Found.  If the payload has the serial of this transaction, returns the packet as it is. -/
  | same {σ x s p y l m v} : x.serial = some s → look σ.h x = some p → σ.h p = .packet y l m →
      σ.h y = .payload s v → Act σ (some x) σ (some { x with slot := none, held := some p })
  /-- `tr[*node]`: if the payload has another serial, copies it, and attaches the copy to the packet in place
(`Transaction::operator[]`). -/
  | clone {σ x s p y l m s' v} : x.serial = some s → x.held = some p → σ.h p = .packet y l m →
      σ.h y = .payload s' v → s' ≠ s →
      Act σ (some x) { σ with h := upd (upd σ.h σ.n (.payload s v)) p (.packet σ.n l m), n := σ.n + 1 } (some x)
  /-- `tr[*node] = v`: writes in place to a payload in its own tree that has its serial. -/
  | write {σ x s y π v v'} : x.serial = some s → At σ.h x.cur π y → σ.h y = .payload s v →
      Act σ (some x) { σ with h := upd σ.h y (.payload s v') } (some x)
  /-- `insert()`, `release()`, `swap()`: always copy the list, and attach the copy to the packet in place.  If `e`
  leaves no children, the list may go. -/
  | edit {σ x s p y l m sub} (e : Edit) (b m' : Bool) : x.serial = some s → x.held = some p → σ.h p = .packet y l m →
      Lists σ.h l sub →
      Act σ (some x)
        { σ with h := upd (upd σ.h σ.n (.list s fun i => sub (e.from i))) p (.packet y (if b then some σ.n else none) m'),
                 n := σ.n + 1 }
        (some { x with gone := e.gone sub })
  /-- `release()` makes the root `missing`, too. -/
  | root {σ x p y l m} : x.held = some p → σ.h x.cur = .packet y l m →
      Act σ (some x) { σ with h := upd σ.h x.cur (.packet y l true) } (some x)
  /-- Online insertion: writes the packet `q` collected for the child in place, to the slot just added.  `insert()`
  has given the list its serial before.  Nothing in `q` has the serial of this transaction: theorem `gathered_free` in
  `KameDag/Own.lean`. -/
  | fill {σ x s p y l m sub i q} : x.serial = some s → x.held = some p → σ.h p = .packet y (some l) m →
      σ.h l = .list s sub → sub i = none → σ.Seen q → (∀ π d, At σ.h q π d → (σ.h d).serial ≠ some s) →
      Act σ (some x) { σ with h := upd σ.h l (.list s (upd sub i (some q))) } (some x)
  /-- `release()`: leaves the packet taken out with the child released. -/
  | leave {σ x q} : x.gone = some q →
      Act σ (some x) { σ with out := fun a => σ.out a ∨ a = q } (some { x with slot := none, held := none, gone := none })
  /-- The commit of a `SingleTransaction`: if `m_packet` is not the one that it started with (`isModified()`),
  attaches the present list to it in place. -/
  | adopt {σ x y l m q y' l' m'} : x.cur ≠ x.first → σ.h x.cur = .packet y l m → σ.Seen q → σ.h q = .packet y' l' m' →
      Act σ (some x) { σ with h := upd σ.h x.cur (.packet y l' m') } (some { x with serial := none })
  /-- The commit has succeeded. -/
  | commit {σ x} : Act σ (some x) { σ with out := fun a => σ.out a ∨ a = x.cur } none
  /-- Ends without a commit (also to try again). -/
  | quit {σ x} : Act σ (some x) σ none

/-- Everything: `k` transactions. -/
structure State (V : Type) (k : Nat) where
  sh : Sh V
  tx : Fin k → Option Tx

inductive Step {k : Nat} : State V k → State V k → Prop where
  /-- `t` makes one step. -/
  | act {σ σ' : Sh V} {τ : Fin k → Option Tx} {x' : Option Tx} (t : Fin k) : Act σ (τ t) σ' x' → Step ⟨σ, τ⟩ ⟨σ', upd τ t x'⟩
  /-- Puts down a new object that points only to what can be seen.  Anybody may do so at any time, and the serial may
  be one that has been used (a list copied by `bundle()` keeps the old one). -/
  | make {σ : Sh V} {τ} (o : Obj V) : (∀ i a, o.ref i = some a → σ.Seen a) → (∀ s, o.serial = some s → s ≤ σ.g) →
      Step ⟨σ, τ⟩ ⟨{ h := upd σ.h σ.n o, n := σ.n + 1, g := σ.g + 1, out := fun a => σ.out a ∨ a = σ.n }, τ⟩

/-- What can be reached, beginning with nothing. -/
inductive Run {k : Nat} : State V k → Prop where
  | init {h : Heap V} : Run ⟨⟨h, 0, 0, fun _ => False⟩, fun _ => none⟩
  | step {s s'} : Run s → Step s s' → Run s'

end KameOwn
