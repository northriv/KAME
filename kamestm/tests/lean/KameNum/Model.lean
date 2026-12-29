import KameDag.Theorems
/-!
# The numbers that keep cycles out (`Packet::m_number`, KAME from 65c8632df on, as of 7a8713dd3)

Each packet has a number.  `insert()` lets a child in only if its number is larger than that of the parent, and
raises it first if needed (`raiseNumber()`).  The number is in the packet, beside the list, so that the contents
`α` of a node in `KameDag` are the payload together with the number here (`Cell`), and all that is proved there
holds for the numbers as well: to raise one is to write to that node.

This file says what the C++ does with the numbers.  `Theorems.lean` has what follows from it.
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
others. -/
def raise (kids : Fin n → List (Fin n)) (parent : Fin n) : Nat → Nat → Fin n → (Fin n → Nat) → Res n
  | 0, _, _, _ => .deep
  | depth + 1, number, x, N =>
      if x = parent then .found
      else if number < N x then .ok N
      else (kids x).foldl (fun r c => match r with
          | .ok N => raise kids parent depth (number + 1) c N
          | r => r) (.ok (upd N x (number + 1)))

/-! ## What a transaction does before its commit

`w₀` is the world at the start, and `es` is the events so far, the latest first, as in `KameDag`. -/

variable {w₀ : World n (Cell β)} {es : List (Fin k × Event n (Cell β))}

/-- At some moment up to now, node `b` had the number `m` or a larger one. -/
def Seen (w₀ : World n (Cell β)) (es : List (Fin k × Event n (Cell β))) (b : Fin n) (m : Nat) : Prop :=
  ∃ after before, es = after ++ before ∧ m ≤ (replay w₀ before).num b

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
      (∀ a, T a = false → Seen w₀ es a (M' a)) →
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

/-- At step `i`, a transaction inside `t` raises the node `x` and what is below, at a try of `t` whose `Snapshot` was
taken at step `j`.  `N i` is the numbers of now at step `i`.  `w` is the lists: those of now, and in addition all pairs
that `t` inserts.  `S` is the nodes that `t` and the transactions inside it look at. -/
def Inside (w : World n (Cell β)) (S : Fin n → Prop) (N : Nat → Fin n → Nat) (K i : Nat) : Prop :=
  ∃ kids parent q x number, raise kids parent (n + 1) number x (N i) = .ok (N (i + 1)) ∧
    (∀ a c, c ∈ kids a → w.kid a c = true) ∧
    -- `number` is that of `q`, which has `x` on its list, in the packets of `t`.  It is that of the `Snapshot`, or has been
    -- raised since from that of a node `b` above `q`, by 1 at each node on the way.  One try does so `K` times at most.
    (∃ j b, j ≤ i ∧ S b ∧ number ≤ N j b + K ∧ w.below b q) ∧
    -- Or else `insert()` throws: `leadsBackTo()`
    w.kid q x = true ∧ ¬ w.below x q

end KameNum
