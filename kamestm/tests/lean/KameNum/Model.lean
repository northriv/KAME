import KameDag.Theorems
/-!
# The numbers that keep cycles out (`Packet::m_number`, KAME from 65c8632df on, as of 7c1caa38e)

Each packet has a number.  `insert()` lets a child in only if its number is larger than that of the parent, and
raises it first if needed (`raiseNumber()`).  The number is in the packet, beside the list, so that the contents
`α` of a node in `KameDag` are the payload together with the number here (`Cell`), and all that is proved there
holds for the numbers as well: to raise one is to write to that node.

This file says what the C++ does with the numbers.  `Theorems.lean` has what follows from it.  To compare with the C++:
`payload`, `raise`, all from `Own` to `startCode`, `Saw`, and `Inside`.  `Edit`, `Careful` and `AllCareful` are only a step
of the proof of theorem 79.
-/
namespace KameNum
open KameDag

/-- What a packet has beside the list. -/
structure Cell (β : Type) where
  /-- `m_number`.  At first it is the time when the node was made. -/
  num : Nat
  /-- `payload()`. -/
  val : β
deriving DecidableEq

variable {n k : Nat} {β : Type}

/-- The number of node `a`. -/
def _root_.KameDag.World.num (w : World n (Cell β)) (a : Fin n) : Nat := (w.val a).num

/-- A `SingleTransaction` that makes the payload `g v` from `v`.  `commit()` compares the payloads alone, and takes the
number, like the list, from the packet of now.  With `old.num` instead, as in 65c8632df, `ok` can not be proved. -/
def payload [DecidableEq β] (g : β → β) : Part (Cell β) where
  same now old := now.val = old.val
  write now old := ⟨now.num, g old.val⟩
  refl _ := by simp
  ok _ _ h := by simp only [decide_eq_true_eq] at h; rw [h]

/-! ## `raiseNumber()` -/

/-- How `raiseNumber()` ends. -/
inductive Res (n : Nat) where
  /-- It has met the parent: `std::invalid_argument`. -/
  | found
  /-- The numbers afterwards. -/
  | ok (N : Fin n → Nat)
  /-- Not in the C++: the recursion was deeper than the first argument of `raise` allows. -/
  | deep

/-- `raiseNumber(tr, parent, number)` of the node `x`.  `kids` is the lists, in any order, and `N` is the numbers,
both as the transaction sees them: those of its own packets for the nodes in its tree, and those of now for the
others.  (The C++ writes the number of `x` after those below.  With no cycle, that comes to the same.) -/
def raise (kids : Fin n → List (Fin n)) (parent : Fin n) : Nat → Nat → Fin n → (Fin n → Nat) → Res n
  | 0, _, _, _ => .deep
  | depth + 1, number, x, N =>
      if x = parent then .found
      else if number < N x then .ok N
      else (kids x).foldl (fun r c => match r with
          | .ok N => raise kids parent depth (number + 1) c N
          | r => r) (.ok (upd N x (number + 1)))

/-! ## The code of a transaction

What the C++ does with its own packets, as `Act.write` of `KameDag`: it reads the payloads, numbers and lists of the nodes
in `S`, and writes to them.  `r a` is what it reads of node `a`, and is `none` if `a` is not in `S`. -/

/-- What is read. -/
abbrev Own (n : Nat) (β : Type) := Fin n → Option (Cell β × (Fin n → Bool))

/-- The numbers as `packetSeenBy()` gives them: that of its own packet, or `live a` if `a` is not in there. -/
def Own.num (r : Own n β) (live : Fin n → Nat) (a : Fin n) : Nat := match r a with
  | some (c, _) => c.num
  | none => live a

/-- The lists in its own packets.  (`raiseNumber()` leaves the nodes below any other node to a transaction inside.) -/
def Own.kids (r : Own n β) (a : Fin n) : List (Fin n) := match r a with
  | some (_, K) => (List.finRange n).filter K
  | none => []

/-- `tr[*node] = ...`: new payloads, made from all that is read, or an exception.  The numbers stay as they are. -/
def setCode (g : Own n β → Option (Fin n → β)) (r : Own n β) : Option (Fin n → Cell β) :=
  (g r).map fun v a => ⟨r.num (fun _ => 0) a, v a⟩

/-- `raiseNumber(tr, p, above, number)` of the node `y`.  A node that is not in the packets of the transaction is raised by
a transaction inside, at once, and `live` is the number after that.  So `raise` finds nothing to do there: otherwise this
is not how the C++ goes on, and the model gives up (`none`).  (`d` is for the nodes that are not written.) -/
def raiseCode (live : Fin n → Nat) (p : Fin n) (number : Nat) (y : Fin n) (d : β) (r : Own n β) : Option (Fin n → Cell β) :=
  match raise r.kids p (n + 1) number y (r.num live) with
  | .ok N => if ∀ a, (r a).isNone = true → N a = live a then some fun a => ⟨N a, match r a with | some (c, _) => c.val | none => d⟩ else none
  | _ => none

/-- `insert()` of `c` into `p`, up to where it makes the slot. -/
def insertCode (live : Fin n → Nat) (p c : Fin n) (r : Own n β) : Option (Fin n → Cell β) := match r p with
  | some (q, _) => raiseCode live p q.num c q.val r
  | none => none

/-- `raiseNumber()` of `y`, the root of a transaction inside. -/
def insideCode (live : Fin n → Nat) (p : Fin n) (number : Nat) (y : Fin n) (r : Own n β) : Option (Fin n → Cell β) := match r y with
  | some (q, _) => raiseCode live p number y q.val r
  | none => none

/-- What a program can do with a `Transaction`.  `path` is the path from its root to the node of the call. -/
inductive Call (n : Nat) (β : Type) where
  /-- `tr[*node] = ...`, for the nodes in `S`. -/
  | set (S : Fin n → Bool) (g : Own n β → Option (Fin n → β))
  | swap (path : List (Fin n))
  | release (path : List (Fin n)) (c : Fin n)
  /-- `insert(tr, c, online)`.  `S` is nodes in the packets of the transaction, and `live a` is the number of any other
  node `a` when `insert()` looked for the last time. -/
  | insert (path : List (Fin n)) (c : Fin n) (online : Bool) (S : Fin n → Bool) (live : Fin n → Nat)
  /-- `raiseNumber(tr, p, above, number)` of the root.  Only `insert()` does this, in a transaction inside. -/
  | raise (p : Fin n) (number : Nat) (S : Fin n → Bool) (live : Fin n → Nat)
  /-- `raiseNumber(tr, p, above, number)` of a node `y` in the packets, in the course of an `insert()` into `p` that then threw
  an exception, which the program has caught.  To the transaction, such an `insert()` is one `tried` for each of these that has
  come to its end, but for those called by another one of them. -/
  | tried (y p : Fin n) (number : Nat) (S : Fin n → Bool) (live : Fin n → Nat)

/-- The same in the model `KameDag`.  `x` is the root of the transaction. -/
def Call.ops (x : Fin n) : Call n β → List (Op n (Cell β))
  | .set S g => [⟨[], .write S (setCode g)⟩]
  | .swap path => [⟨path, .swap⟩]
  | .release path c => [⟨path, .release c⟩]
  | .insert path c online S live => [⟨path, .write S (insertCode live (dest x path) c)⟩, ⟨path, if online then .online c else .insert c⟩]
  | .raise p number S live => [⟨[], .write S (insideCode live p number x)⟩]
  | .tried y p number S live => [⟨[], .write S (insideCode live p number y)⟩]

/-- The number of a node that is not in the packets of the transaction, as this call saw it. -/
def Call.saw : Call n β → Fin n → Option Nat
  | .insert _ _ _ S live, a | .raise _ _ S live, a | .tried _ _ _ S live, a => if S a then none else some (live a)
  | _, _ => none

/-- The payloads that the transaction writes first (`f` of `Tx.tree`).  The numbers stay as they are. -/
def startCode (g : (Fin n → Option (Cell β)) → Fin n → β) (view : Fin n → Option (Cell β)) (a : Fin n) : Cell β :=
  ⟨((view a).map Cell.num).getD 0, g view a⟩

/-! ## What the commits write

`w₀` is the world at the start, and `es` is the events so far, the latest first, as in `KameDag`. -/

variable {w₀ : World n (Cell β)} {es : List (Fin k × Event n (Cell β))}

/-- At some moment up to now, node `b` had the number `m` or a larger one. -/
def Seen (w₀ : World n (Cell β)) (es : List (Fin k × Event n (Cell β))) (b : Fin n) (m : Nat) : Prop :=
  ∃ after before, es = after ++ before ∧ m ≤ (replay w₀ before).num b

/-- The numbers seen outside are right.  `packetSeenBy()` gives the number that the node had at some moment (it reads the
`Linkage`, or takes a `Snapshot`), or, if this transaction has released the node, the one in the packet that it has left for
it.  `w` is the world with what the transaction has done so far. -/
def Saw (w₀ : World n (Cell β)) (es : List (Fin k × Event n (Cell β))) (x : Fin n) : List (Call n β) → World n (Cell β) → Prop
  | [], _ => True
  | c :: cs, w => (∀ a m, c.saw a = some m → Seen w₀ es a m ∨ m = w.num a) ∧ Saw w₀ es x cs (applyOps x (c.ops x) w)

/-- `tx`, committed after `es`, is a `SingleTransaction` that writes a payload, or a `Transaction` made of calls. -/
def Coded [DecidableEq β] (w₀ : World n (Cell β)) (es : List (Fin k × Event n (Cell β))) (tx : Tx n (Cell β)) : Prop :=
  (∃ x g, tx = .single x (payload g)) ∨
  ∃ x g cs, tx = .tree x (startCode g) (cs.flatMap (Call.ops x)) ∧ Saw w₀ es x cs ((replay w₀ es).start x (startCode g))

/-- So are all the transactions committed in a run. -/
def AllCoded [DecidableEq β] (w₀ : World n (Cell β)) : List (Fin k × Event n (Cell β)) → Prop
  | [] => True
  | (_, .commit tx) :: es => Coded w₀ es tx ∧ AllCoded w₀ es
  | _ :: es => AllCoded w₀ es

/-! ## What is needed of the commits

This is weaker than `AllCoded`, which implies it (theorem 78). -/

/-- What the numbers `N` and the lists `K` can be in the packets of a transaction, which is to be committed after
`es`.  (`N a` and `K a` for a node `a` that is not in its tree: those of now.) -/
inductive Edit (w₀ : World n (Cell β)) (es : List (Fin k × Event n (Cell β))) :
    (Fin n → Nat) → (Fin n → Fin n → Bool) → Prop where
  /-- As in the snapshot, which is still that of now at the commit. -/
  | start : Edit w₀ es (replay w₀ es).num (replay w₀ es).kid
  /-- `release()`.  Also `swap()` and `tr[*node] = ...`, which leave the numbers and the shape as they are. -/
  | unlink {N K K'} : Edit w₀ es N K → (∀ a b, K' a b = true → K a b = true) → Edit w₀ es N K'
  /-- `raiseNumber()`.  `T` is the tree of the transaction.  What is not in there is raised at once, by a transaction
  inside this one (another one in the model): `M' a` is its number after that. -/
  | raise {N K} (T : Fin n → Bool) {kids parent depth number x M M'} : Edit w₀ es N K →
      (∀ a, T a = true → M a = N a ∧ ∀ b, K a b = true → b ∈ kids a) →
      raise kids parent depth number x M = .ok M' →
      (∀ a, T a = false → Seen w₀ es a (M' a) ∨ M' a = N a) →
      Edit w₀ es (fun a => if T a then M' a else N a) K
  /-- `insert()` puts `c` on the list of `p`, if the number of `c` is the larger one.  It is that in the tree of the
  transaction, or if `c` is not in there, the one that `c` had when `insert()` looked. -/
  | link {N K p c} : Edit w₀ es N K → N p < N c ∨ (∃ m, N p < m ∧ Seen w₀ es c m) →
      Edit w₀ es N (upd K p (upd (K p) c true))

/-- The commit of `tx` after `es` writes nothing but what the C++ does. -/
def Careful (w₀ : World n (Cell β)) (es : List (Fin k × Event n (Cell β))) (tx : Tx n (Cell β)) : Prop :=
  Edit w₀ es ((replay w₀ es).apply tx).num ((replay w₀ es).apply tx).kid

/-- So do all the commits of a run. -/
def AllCareful (w₀ : World n (Cell β)) : List (Fin k × Event n (Cell β)) → Prop
  | [] => True
  | (_, .commit tx) :: es => Careful w₀ es tx ∧ AllCareful w₀ es
  | _ :: es => AllCareful w₀ es

/-- Each child has a larger number than its parent. -/
def Ordered (w : World n (Cell β)) : Prop := ∀ p c, w.kid p c = true → w.num p < w.num c

/-! ## A transaction that fails again and again

`raiseNumber()` raises a node that is not in the tree of the transaction at once, by a transaction inside this one.
That stays, even if the outer one fails.  Below that node there may be others that are in the tree as well.  Then the
outer one does fail, by its own doing, and the next try starts from the numbers raised before. -/

/-- At step `i`, a transaction inside `t` raises the node `x` and what is below, for the call of `insert()` that is the
`o`-th thing (`o ≤ K`) that this try of `t` does.  `N i` is the numbers of now at step `i`.  `w o` is the lists that the
C++ can see at that call, in whichever try: those of now, and in addition all pairs that the try has inserted up to there,
this one included, even if released since (`Transaction::m_inserted`).  What `t` inserts later in the same try is not in
there.  `S` is the nodes that `t` and the transactions inside it look at. -/
def Inside (w : Nat → World n (Cell β)) (S : Fin n → Prop) (N : Nat → Fin n → Nat) (K i : Nat) : Prop :=
  ∃ o kids parent q x number, o ≤ K ∧ raise kids parent (n + 1) number x (N i) = .ok (N (i + 1)) ∧
    (∀ a c, c ∈ kids a → (w o).kid a c = true) ∧
    -- `number` is that of `q`, which has `x` on its list, in the packets of `t`.  It is that of the `Snapshot`, or has been
    -- raised since from that of a node `b` above `q`, by 1 at each node on the way.  One try does so `K` times at most.
    -- `j`: when `t` read the number of `b`.
    (∃ j b, j ≤ i ∧ S b ∧ number ≤ N j b + K ∧ (w o).below b q) ∧
    -- Or else `insert()` throws: `leadsBackTo()`
    (w o).kid q x = true ∧ ¬ (w o).below x q

end KameNum
