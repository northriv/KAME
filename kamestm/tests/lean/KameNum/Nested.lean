import KameNum.Model
import KameLive.Model
/-!
# Transactions inside a transaction: how `insert()` uses them

`raiseNumber()` raises a node that is not in the packets of the transaction `t` by another transaction, which starts and
commits while `t` stands still.  In the model it is one of another thread.  So is each look at a node outside, by
`packetSeenBy()` or `leadsBackTo()`, which is a `Snapshot` of that node only.  This file says which transactions there
are inside `t`, and what they do.  Theorem 80 is about these.

To compare with the C++: all of this file.  `insert()` is as of ed8d93f2e, from which on `raiseNumber()` always asks
`leadsBackTo()` before it raises a node by a transaction inside (defect AD).
-/
namespace KameNum
open KameDag KameLive

variable {n k : Nat} {β : Type}

/-- What a packet of a node shows: its contents and its list. -/
abbrev Shown (n : Nat) (β : Type) := Cell β × (Fin n → Bool)

/-- Which node `insert()` inserts where. -/
def Call.pair (x : Fin n) : Call n β → Option (Fin n × Fin n)
  | .insert path c _ _ _ => some (dest x path, c)
  | _ => none

/-! ## What `t` does in one try -/

/-- The code of `t`: the payloads that it writes first, and its calls.  It is a function of what its `Snapshot` shows (the
contents, and the lists), and of what it sees later in the same try: `out m a` is what it sees when it looks at the node
`a` for the `m`-th time, by a `Snapshot` inside, or in a packet collected for an online insertion. -/
abbrev Closure (n : Nat) (β : Type) := (Fin n → Option (Cell β)) → (Fin n → Fin n → Prop) → (Nat → Fin n → Shown n β) →
  ((Fin n → Option (Cell β)) → Fin n → β) × List (Call n β)

/-- The same in the model `KameDag`, if the `Snapshot` is `q`. -/
def Closure.does (code : Closure n β) (x : Fin n) (q : Packet n (Cell β)) (out : Nat → Fin n → Shown n β) : Tx n (Cell β) :=
  .tree x (startCode (code (q.view x) (q.lists x) out).1) ((code (q.view x) (q.lists x) out).2.flatMap (Call.ops x))

/-- Which nodes the program inserts where, and in which order, depends on payloads and lists only.  A program cannot read the
numbers.  But they decide whether `insert()` throws, if it is a link released in this try that leads back.  Code that catches
this exception, and then inserts something else, is therefore not `Blind`, and may never end. -/
def Closure.Blind (x : Fin n) (code : Closure n β) : Prop := ∀ view view' lists out out',
  (∀ a, (view a).map Cell.val = (view' a).map Cell.val) → (∀ m a, (out m a).1.val = (out' m a).1.val ∧ (out m a).2 = (out' m a).2) →
  (code view lists out).2.map (Call.pair x) = (code view' lists out').2.map (Call.pair x)

/-! ## What happens in a run -/

section
variable [DecidableEq β] {v : Fin n → Cell β} {K : Fin n → Fin n → Bool} (H : History k v K)

/-- `t` and the transactions inside it, which are those of the threads in `G`. -/
def Fam (t : Fin k) (G : Fin k → Prop) (u : Fin k) : Prop := u = t ∨ G u

/-- Step `i` is in the try of `t` that starts with step `b`. -/
def InTry (t : Fin k) (b i : Nat) : Prop := b < i ∧ ((H.r b).th t).pc = .idle ∧ ∀ m, b < m → m ≤ i → ((H.r m).th t).pc ≠ .idle

/-- Step `i` writes to the node `a`: its wrapper or the serial of that changes. -/
def Writes (i : Nat) (a : Fin n) : Prop := (H.r (i + 1)).mem.link a ≠ (H.r i).mem.link a ∨ (H.r (i + 1)).ser a ≠ (H.r i).ser a

/-- In the steps `P`, no thread outside writes to a node that `t` or a transaction inside it looks at in these steps.  And no access
fails: `ok m` says so for the step `m`.  In this model an access is one step and cannot fail, so that this holds always; it is there
for a model where it can. -/
def Undisturbed (ord : Fin n → List (Fin n)) (t : Fin k) (G : Fin k → Prop) (P : Nat → Prop) (ok : Nat → Prop := fun _ => True) : Prop :=
  (∀ m, P m → ok m) ∧ ∀ m m' a, P m → P m' → ¬ Fam t G (H.who m) → Fam t G (H.who m') → Touches ord ((H.r m').th (H.who m')).pc (H.ch m') a → ¬ Writes H m a

/-- `Reads H u i a s`: at step `i`, the thread `u` gets a packet that shows `s` for the node `a`. -/
inductive Reads (u : Fin k) : Nat → Fin n → Shown n β → Prop where
  /-- In a `Snapshot` of this node only. -/
  | single {i a f q} : H.who i = u → H.ev i = .snapshot (.single a f) q → Reads u i a (q.val, q.kid)
  /-- In a `Snapshot` of this node or of one above it, `x`. -/
  | tree {i x f ops q l r c} : H.who i = u → H.ev i = .snapshot (.tree x f ops) q → q.view x (dest x l) = some c → q.get l = some r →
      Reads u i (dest x l) (c, r.kid)
  /-- In an online insertion of this node or of one above it, `j.c`, when the packet `q` of that is attached. -/
  | own {i tx j w q l r} : H.who i = u → ((H.r i).th u).pc = .attach tx j w q → (H.r i).mem.link j.c = w → w.content = .own q → q.get l = some r →
      Reads u i (dest j.c l) (r.val, r.kid)
  /-- The same, if it is a packet that a `release()` has left with the parent.  In this try, `u` got the parent without `j.c`
  on its list. -/
  | kept {i tx j w q l r b m s} : H.who i = u → ((H.r i).th u).pc = .attach tx j w q → (H.r i).mem.link j.c = w → q.missing = false → q.get l = some r →
      InTry H u b i → InTry H u b m → m < i → Reads u m (dest tx.node j.path) s → s.2 j.c = false → Reads u i (dest j.c l) (r.val, r.kid)

/-- In the try from step `b` and before step `i`, the thread `u` has got a packet that shows `s` for the node `a`. -/
def Got (t : Fin k) (b i : Nat) (u : Fin k) (a : Fin n) (s : Shown n β) : Prop := ∃ m, InTry H t b m ∧ m < i ∧ Reads H u m a s

/-- `raiseNumber(tr, p, q, number)` of the node `z`, called in the course of `insert(tr, c)` into `p`, where `number` is that
of `p` and `d` more.  `V` is the lists in the packets of `t`, and `T` the nodes that have one.  The first call is
that of `c`.  If `z` is in the packets, there is one for each child of `z`. -/
inductive Way (V : World n (Cell β)) (T : Fin n → Prop) (p c : Fin n) : Nat → Fin n → Fin n → Prop where
  | first : T p → Way V T p c 0 p c
  | next {d q z b} : Way V T p c d q z → T z → V.kid z b = true → Way V T p c (d + 1) z b

/-- `raiseNumber()` commits `tx'` at step `i`, by a transaction inside `t`.  `G` is the threads for these, `x` the root of
`t`, and `cs` the calls of `t` in this try, which starts with step `b`.  It raises the node `z`, for the call `o` of `cs`,
which is an `insert()` of `c`. -/
def Raises (t : Fin k) (G : Fin k → Prop) (x : Fin n) (cs : List (Call n β)) (b i : Nat) (tx' : Tx n (Cell β)) : Prop :=
  ∃ o path c online S live, cs[o]? = some (.insert path c online S live) ∧
  -- `T`: the nodes that have been in the packets of `t` in this try.  `V₀`: what these showed when `t` got them.  The
  -- calls before were for them only, and none was a `raise`, which only `insert()` uses.  Nor was any a `tried`: a try that
  -- goes on after an exception of `insert()` is not covered.
  ∃ (T : Fin n → Prop) (V₀ : World n (Cell β)),
    (∀ a, T a → ∃ s, Got H t b i t a s ∧ s.1.num = V₀.num a ∧ s.2 = V₀.kid a) ∧
    (∀ e ∈ cs.take o, match e with | .insert _ _ _ S _ => ∀ a, S a = true → T a | .raise .. | .tried .. => False | _ => True) ∧
  -- `V`: what they show now, after the calls before.
  ∃ (V : World n (Cell β)) (p : Fin n), V = applyOps x ((cs.take o).flatMap (Call.ops x)) V₀ ∧ p = dest x path ∧
  -- `raiseNumber()` has come to `z` from `q`, going no deeper than there are nodes.
  ∃ d q z number, Way V T p c d q z ∧ d ≤ n ∧ number = V.num p + d ∧
  -- `packetSeenBy()`: the number of `z` was not larger.  (It looks outside, or at a packet that `t` has released.)
    (∃ u s, Fam t G u ∧ Got H t b i u z s ∧ s.1.num ≤ number) ∧
  -- `leadsBackTo()` has not found `q`.  `R`: the nodes where it was.  It goes on to all on their lists, and also to all that
  -- this try has inserted there, `c` included.
    (∃ R : Fin n → Prop, R z ∧ ¬ R q ∧ ∀ a, R a → (∃ u s, G u ∧ Got H t b i u a s ∧ ∀ b, s.2 b = true → R b) ∧
      ∀ b, some (a, b) ∈ (cs.take (o + 1)).map (Call.pair x) → R b) ∧
  -- The transaction inside: `raiseNumber(tr_here, p, q, number)` of its root `z`.  It writes no payload.
    ∃ S' live' g, tx' = .tree z (startCode g) ((Call.raise p number S' live').ops z) ∧ ∀ view a s, view a = some s → g view a = s.val

/-- From step `i0` on, `t` runs the transaction `code` on the node `x` again and again until it ends, and the threads in `G` do
the transactions inside it, which are those of `insert()`.  As in `Runs`, what the C++ does is only said where no thread
outside interferes. -/
structure Nests (ord : Fin n → List (Fin n)) (t : Fin k) (G : Fin k → Prop) (x : Fin n) (code : Closure n β) (i0 : Nat)
    (ok : Nat → Prop := fun _ => True) : Prop where
  /-- `t` begins at `i0`. -/
  idle : ((H.r i0).th t).pc = .idle
  /-- `t` takes the steps of the C++, as in `Runs` (theorem 74). -/
  steps : ∀ i, i0 ≤ i → H.who i = t → H.Calm ord t i → ok i →
    ∃ tx, loop ord tx ((H.r i).at t) = some ((H.r (i + 1)).at t, H.ev i) ∧ (((H.r i).th t).pc ≠ .idle → H.ch i = hand ord ((H.r i).at t))
  /-- When `t` has its `Snapshot`, at step `j`, it does what `code` says. -/
  does : ∀ b j tx q, i0 ≤ b → InTry H t b j → H.who j = t → H.ev j = .snapshot tx q → Undisturbed H ord t G (InTry H t b) ok →
    ∃ out, tx = code.does x q out ∧
    -- `R`: where it looks outside.  What `out` is elsewhere does not matter.
    (∃ R : Nat → Fin n → Prop, (∀ out', (∀ m a, R m a → out' m a = out m a) → code (q.view x) (q.lists x) out' = code (q.view x) (q.lists x) out) ∧
      -- What it sees is what a packet shows, got in this try.  (After a transaction inside, the number may be another one.)
      ∀ m a, R m a → ∃ i u s, Fam t G u ∧ Got H t b i u a s ∧ (out m a).1.val = s.1.val ∧ (out m a).2 = s.2 ∧
        ((out m a).1.num = s.1.num ∨ ∃ i' tx', InTry H t b i' ∧ G (H.who i') ∧ H.ev i' = .commit tx')) ∧
    -- What the transactions inside commit.
    ∀ i tx', InTry H t b i → G (H.who i) → H.ev i = .commit tx' → Raises H t G x (code (q.view x) (q.lists x) out).2 b i tx'
  /-- A program does not choose by the numbers. -/
  blind : code.Blind x
  /-- The threads in `G` move only while `t` is in the middle of its code, after its `Snapshot`, … -/
  within : ∀ i, i0 ≤ i → G (H.who i) → ∃ b j tx q, i0 ≤ b ∧ InTry H t b i ∧ InTry H t b j ∧ j < i ∧ H.who j = t ∧ H.ev j = .snapshot tx q
  /-- … and have finished when `t` goes on. -/
  still : ∀ i, i0 ≤ i → H.who i = t → ∀ u, G u → ((H.r i).th u).pc = .idle
  /-- If a transaction inside writes to shared memory, one commits in this try.  (Otherwise there was nothing to raise.)
  Looking outside writes nothing. -/
  commits : ∀ b i a, i0 ≤ b → InTry H t b i → Undisturbed H ord t G (InTry H t b) ok → G (H.who i) → Writes H i a →
    ∃ i' tx', InTry H t b i' ∧ G (H.who i') ∧ H.ev i' = .commit tx'
  /-- There is an end to what `code` does in one try: it makes a finite number of calls, and each transaction inside ends
  (theorem 74). -/
  finite : ∀ b i1, i0 ≤ b → (∀ i, b < i → InTry H t b i) → Undisturbed H ord t G (i1 ≤ ·) ok → ∃ i2, ∀ m, i2 ≤ m → ¬ G (H.who m)
end
end KameNum
