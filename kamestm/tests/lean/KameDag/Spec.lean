import KameDag.Model
/-!
# The specification: what happens if the transactions run one at a time

There is no shared memory here and there are no threads.  The theorems (`KameDag/Theorems.lean`) say that
what `Model.lean` does is the same as this.
-/
namespace KameDag

/-- The payload of each node, and the children (`kid p c`: `c` is a child of `p`). -/
structure World (n : Nat) (α : Type) where
  val : Fin n → α
  kid : Fin n → Fin n → Bool

variable {n : Nat} {α : Type}

/-- `l` is a path from `x`, going from parent to child. -/
def World.path (w : World n α) : Fin n → List (Fin n) → Prop
  | _, [] => True
  | x, c :: l => w.kid x c = true ∧ w.path c l

/-- `d` is in the subtree of `x` (`x` itself is). -/
def World.below (w : World n α) (x d : Fin n) : Prop := ∃ l, w.path x l ∧ dest x l = d

open Classical in
/-- The values seen from `x`; `none` outside its subtree. -/
noncomputable def World.view (w : World n α) (x : Fin n) : Fin n → Option α :=
  fun d => if w.below x d then some (w.val d) else none

/-- The payload and the list of each node in `S`. -/
def World.reads (w : World n α) (S : Fin n → Bool) : Fin n → Option (α × (Fin n → Bool)) :=
  fun d => if S d then some (w.val d, w.kid d) else none

/-- The result of one change.  `x` is the root of the transaction. -/
def Op.apply (x : Fin n) (op : Op n α) (w : World n α) : World n α :=
  let p := dest x op.path
  match op.act with
  | .insert c | .online c => { w with kid := upd w.kid p (upd (w.kid p) c true) }
  | .release c => { w with kid := upd w.kid p (upd (w.kid p) c false) }
  | .swap => w
  | .write S g => match g (w.reads S) with
    | some v => { w with val := fun d => if S d then v d else w.val d }
    | none => w                                           -- an exception: never at a commit (`Ran`, theorem 77)

/-- The result of the changes, done in order. -/
def applyOps (x : Fin n) : List (Op n α) → World n α → World n α
  | [], w => w
  | op :: ops, w => applyOps x ops (op.apply x w)

/-- None of the changes, done in order from `w`, ends with an exception because of what the code reads. -/
def Ran (x : Fin n) : List (Op n α) → World n α → Prop
  | [], _ => True
  | op :: ops, w => (∀ S g, op.act = .write S g → (g (w.reads S)).isSome = true) ∧ Ran x ops (op.apply x w)

open Classical in
/-- The first thing that a `Transaction` on `x` does: writes the values of `f` to all nodes of the subtree. -/
noncomputable def World.start (w : World n α) (x : Fin n) (f : (Fin n → Option α) → Fin n → α) : World n α :=
  { w with val := fun d => if w.below x d then f (w.view x) d else w.val d }

/-- The result of one transaction. -/
noncomputable def World.apply (w : World n α) : Tx n α → World n α
  | .tree x f ops => applyOps x ops (w.start x f)
  | .single x f => { w with val := upd w.val x (f.write (w.val x) (w.val x)) }

/-! ## A whole run -/

/-- The result of running the successful commits one at a time, in the order they happened, starting from `w`.
`es` has the latest first. -/
noncomputable def replay {k : Nat} (w : World n α) : List (Fin k × Event n α) → World n α
  | [] => w
  | (_, .commit tx) :: es => (replay w es).apply tx
  | _ :: es => replay w es

/-- The packet `q` shows the world `w`.  For a `Transaction`: every value seen from the root of `tx` is that of
`w`, and so are the children of every node that has a packet in `q`.  For a `SingleTransaction`: the value and the
children of that node are those of `w`. -/
def Shows (w : World n α) : Tx n α → Packet n α → Prop
  | .tree x _ _, q => q.view x = w.view x ∧ ∀ l r, q.get l = some r → r.kid = w.kid (dest x l)
  | .single x _, q => q.val = w.val x ∧ q.kid = w.kid x

end KameDag
