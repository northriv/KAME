import KameDag.Model
import Std.Data.HashSet
/-!
Runs `KameDag.step` itself and counts every state it can reach, to be compared with the count of TLC.

* The first argument is the tree at the start: the parents of the nodes 0, 1, 2, ..., separated by commas (`-` for
  none, `12` for 1 and 2).  `-,0,0,12` is a diamond.  No packet of a child has been collected yet.
* Then one argument for each thread, its transactions separated by `/`.  `t0` adds 1 to every node seen from node 0,
  `m0` writes nothing, `s2` adds 1 to node 2 alone.  `t0` and `m0` take changes after dots:
  `r12` releases the child 2 of 0 → 1, `i12` inserts 2 under 0 → 1, `o12` does the same online,
  `w1` reorders the children of 0 → 1, `p23` adds 1 to the nodes 2 and 3 (and fails if one of them cannot be seen).
  The path does not name the root of the transaction (`t0.r1` releases the child 1 of 0).
* Numbers (the `id` of a wrapper and the `stamp` of a packet) are only ever compared for equality, so states are
  counted with each number replaced by its rank among those in the state.
* At every step it also checks that values and children change only at a commit, and as the specification says.
-/
open KameDag

variable {n k : Nat}

structure Tab (n : Nat) (β : Type) where
  size : Nat
  get : Fin n → β
@[noinline] def mkTab {β : Type} (f : Fin n → β) : Tab n β :=
  let a := Array.ofFn f
  ⟨a.size, fun i => a[i.val]'(by simp [a])⟩
/-- Turns a function into an array again (so as not to go through the history of its changes). -/
local notation "tab" f:max => Tab.get (mkTab f)

mutual
def tabQ : Packet n Nat → Packet n Nat
  | .mk v m s f =>
    let t := mkTab fun c => tabS (f c)
    .mk v m s t.get
def tabS : Slot n Nat → Slot n Nat
  | .no => .no
  | .null => .null
  | .pkt q => .pkt (tabQ q)
end
def tabC : Content n Nat → Content n Nat
  | .own q => .own (tabQ q)
  | .ref p o => .ref p (o.map tabQ)
def tabW (w : Wrap n Nat) : Wrap n Nat := { w with content := tabC w.content }
def tabF (F : Frame n Nat) : Frame n Nat :=
  { F with sup := tabW F.sup, org := tab (fun c => (F.org c).map tabW), new := tabQ F.new, done := tab F.done }
def tabJ (j : Job n Nat) : Job n Nat := { j with old := tabQ j.old, new := tabQ j.new }
def tabO : Caller n Nat → Caller n Nat
  | .snapshot => .snapshot
  | .online j => .online (tabJ j)
  | .bundle F o => .bundle (tabF F) (tabO o)
def tabL (l : List (Fin n × Wrap n Nat)) := l.map fun (a, w) => (a, tabW w)
def tabU (u : Unload n Nat) : Unload n Nat :=
  { u with wrap := tabW u.wrap, keep := tabQ u.keep, new := tabQ u.new }
def tabG : Goal n Nat → Goal n Nat
  | .done => .done
  | .unload u => .unload (tabU u)
  | .online j => .online (tabJ j)
  | .attach j w q => .attach (tabJ j) (tabW w) (tabQ q)
  | .raise => .raise
def tabY : Why n Nat → Why n Nat
  | .snapshot tx => .snapshot tx
  | .promote tx => .promote tx
  | .commit tx o x g => .commit tx (tabQ o) (tabQ x) (tabG g)
  | .collect tx o F c w => .collect tx (tabO o) (tabF F) c (tabW w)
  | .online tx j => .online tx (tabJ j)
def tabV (l : Level n Nat) : Level n Nat := { l with wrap := tabW l.wrap, pkt := tabQ l.pkt }
def tabE (l : List (Entry n Nat)) := l.map fun e => { e with old := tabW e.old, new := tabQ e.new }
def tabPc : Pc n Nat → Pc n Nat
  | .enter tx o x w => .enter tx (tabO o) x (tabW w)
  | .collect tx o F => .collect tx (tabO o) (tabF F)
  | .phase3 tx o F => .phase3 tx (tabO o) (tabF F)
  | .disturbed tx F o => .disturbed tx (tabF F) (tabO o)
  | .gather tx j => .gather tx (tabJ j)
  | .attach tx j w q => .attach tx (tabJ j) (tabW w) (tabQ q)
  | .release tx o x p c q l => .release tx (tabQ o) (tabQ x) p c (tabQ q) l
  | .commit tx o x g => .commit tx (tabQ o) (tabQ x) (tabG g)
  | .unload tx o u => .unload tx (tabQ o) (tabU u)
  | .climb y p => .climb (tabY y) (tabL p)
  | .check y u r t => .check (tabY y) (tabV u) (tabE r) (tabL t)
  | .unbundle y r u => .unbundle (tabY y) (tabE r) (tabV u)
  | pc => pc

abbrev Node (n k : Nat) := State n k Nat × (Fin k → Nat)

def tabNode (x : Node n k) : Node n k :=
  ({ mem := { x.1.mem with link := tab (fun a => tabW (x.1.mem.link a)) },
     pc := tab (fun t => tabPc (x.1.pc t)) }, tab x.2)

/-! A state as a list of numbers.  Those that stand for identities are marked, and replaced by ranks later. -/

inductive Tok where
  | id (i : Nat)
  | stamp (i : Nat)
  | num (i : Nat)

abbrev Out := Array Tok → Array Tok
def fins (n : Nat) : List (Fin n) := List.finRange n
def num (i : Nat) : Out := (·.push (.num i))
def each {β} (l : List β) (f : β → Out) : Out := fun a => l.foldl (fun a x => f x a) a
def many {β} (l : List β) (f : β → Out) : Out := num l.length ∘ each l f

mutual
def tQ : Packet n Nat → Out
  | .mk v m s f => each (fins n) (fun c => tS (f c)) ∘ num m.toNat ∘ num v ∘ (·.push (.stamp s))
def tS : Slot n Nat → Out
  | .no => num 0
  | .null => num 1
  | .pkt q => tQ q ∘ num 2
end
def tC : Content n Nat → Out
  | .own q => tQ q ∘ num 0
  | .ref p none => num p ∘ num 1
  | .ref p (some q) => tQ q ∘ num p ∘ num 2
def tW (w : Wrap n Nat) : Out := tC w.content ∘ (·.push (.id w.id))
def tF (F : Frame n Nat) : Out :=
  each (fins n) (fun c => num (F.done c).toNat)
  ∘ each (fins n) (fun c => match F.org c with | none => num 0 | some w => tW w ∘ num 1)
  ∘ tQ F.new ∘ tW F.sup ∘ num F.node
def tL (l : List (Fin n × Wrap n Nat)) : Out := many l fun (a, w) => tW w ∘ num a
def tOps (l : List (Op n Nat)) : Out := num l.length
def tJ (j : Job n Nat) : Out := many j.path (fun a => num a) ∘ tOps j.ops ∘ num j.c ∘ tQ j.new ∘ tQ j.old
def tO : Caller n Nat → Out
  | .snapshot => num 0
  | .online j => tJ j ∘ num 1
  | .bundle F o => tO o ∘ tF F ∘ num 2
def tU (u : Unload n Nat) : Out := many u.path (fun a => num a) ∘ tOps u.ops ∘ tQ u.new ∘ tQ u.keep ∘ tW u.wrap ∘ num u.c ∘ num u.p
def tG : Goal n Nat → Out
  | .done => num 0
  | .unload u => tU u ∘ num 1
  | .online j => tJ j ∘ num 2
  | .attach j w q => tQ q ∘ tW w ∘ tJ j ∘ num 3
  | .raise => num 4
def tY : Why n Nat → Out
  | .snapshot _ => num 0
  | .promote _ => num 1
  | .commit _ o x g => tG g ∘ tQ x ∘ tQ o ∘ num 2
  | .collect _ o F c w => tW w ∘ num c ∘ tF F ∘ tO o ∘ num 3
  | .online _ j => tJ j ∘ num 4
def tV (l : Level n Nat) : Out := tQ l.pkt ∘ tW l.wrap ∘ num l.node
def tE (l : List (Entry n Nat)) : Out := many l fun e => tQ e.new ∘ tW e.old ∘ num e.node
def tPc : Pc n Nat → Out
  | .idle => num 0
  | .snapshot _ => num 1
  | .enter _ o x w => tW w ∘ num x ∘ tO o ∘ num 2
  | .collect _ o F => tF F ∘ tO o ∘ num 3
  | .phase3 _ o F => tF F ∘ tO o ∘ num 4
  | .disturbed _ F o => tF F ∘ tO o ∘ num 5
  | .release _ o x p c q l => tOps l ∘ tQ q ∘ num c ∘ many p (fun a => num a) ∘ tQ x ∘ tQ o ∘ num 6
  | .commit _ o x g => tG g ∘ tQ x ∘ tQ o ∘ num 7
  | .unload _ o u => tU u ∘ tQ o ∘ num 8
  | .climb y p => tL p ∘ tY y ∘ num 9
  | .check y u r t => tL t ∘ tE r ∘ tV u ∘ tY y ∘ num 10
  | .unbundle y r u => tV u ∘ tE r ∘ tY y ∘ num 11
  | .crashed => num 12
  | .gather _ j => tJ j ∘ num 13
  | .attach _ j w q => tQ q ∘ tW w ∘ tJ j ∘ num 14

/-- A number in a form that shows where it ends (7 bits to a byte), so that a large one is not taken for another. -/
def put (out : ByteArray) (i : Nat) : ByteArray :=
  if i < 128 then out.push i.toUInt8 else put (out.push (i % 128 + 128).toUInt8) (i / 128)

def key (x : Node n k) : ByteArray := Id.run do
  let toks := (each (fins n) (fun a => tW (x.1.mem.link a)) #[] : Array Tok)
  let toks := each (fins k) (fun t => num (x.2 t) ∘ tPc (x.1.pc t)) toks
  let mut ids : Array Nat := #[]
  let mut sts : Array Nat := #[]
  for t in toks do
    match t with
    | .id i => if !ids.contains i then ids := ids.push i
    | .stamp i => if i ≠ 0 && !sts.contains i then sts := sts.push i
    | _ => pure ()
  let mut out := ByteArray.empty
  for t in toks do
    match t with
    | .id i => out := put out (ids.foldl (fun a j => if j < i then a + 1 else a) 0)
    | .stamp i => out := put out (if i = 0 then 0 else sts.foldl (fun a j => if j < i then a + 1 else a) 1)
    | .num i => out := put out i
  return out

/-! ## Checking against the specification -/

/-- The current packet of node `a` (`Latest`). -/
def look (m : Mem n Nat) : Nat → Fin n → Option (Packet n Nat)
  | 0, _ => none
  | i + 1, a => match (m.link a).content with
    | .own q => some q
    | .ref p keep => (look m i p).bind fun r => match r.sub a with | .pkt q => some q | _ => keep

mutual
/-- The children of node `d`.  `x` is the node of this packet. -/
def _root_.KameDag.Packet.kids (d x : Fin n) : Packet n Nat → Option (Array Bool)
  | .mk v m s f => if d = x then some ((fins n).map (Packet.mk v m s f).kid).toArray
    else (fins n).findSome? fun c => (f c).kids d c
def _root_.KameDag.Slot.kids (d c : Fin n) : Slot n Nat → Option (Array Bool)
  | .pkt q => q.kids d c
  | _ => none
end

structure World (n : Nat) where
  val : Array Nat
  kid : Array (Array Bool)
  deriving BEq

def world (m : Mem n Nat) : Option (World n) := do
  let qs ← (fins n).mapM (look m n)
  return ⟨(qs.map (·.val)).toArray, (qs.map fun q => ((fins n).map q.kid).toArray).toArray⟩

def World.has (w : World n) (p c : Fin n) : Bool := w.kid[p.val]![c.val]!
def World.under (w : World n) (x d : Fin n) : Nat → Bool
  | 0 => false
  | i + 1 => x = d || (fins n).any fun c => w.has x c && w.under c d i
def World.put (w : World n) (p c : Fin n) (b : Bool) : World n :=
  { w with kid := w.kid.modify p.val (·.set! c.val b) }

/-- The specification: the result of a transaction. -/
def World.apply (w : World n) : Tx n Nat → World n
  | .single x f => { w with val := w.val.modify x.val fun u => f.write u u }
  | .tree x f ops =>
    let see := fun d : Fin n => if w.under x d n then some w.val[d.val]! else none
    let w' : World n := { w with val := ((fins n).map fun d => if (see d).isSome then f see d else w.val[d.val]!).toArray }
    ops.foldl (init := w') fun w op =>
      let p := dest x op.path
      match op.act with
      | .swap => w
      | .release c => w.put p c false
      | .insert c | .online c => w.put p c true
      | .write S g =>
        let see := fun d => if S d then some (w.val[d.val]!, w.has d) else none
        match g see with
        | some v => { w with val := ((fins n).map fun d => if S d then v d else w.val[d.val]!).toArray }
        | none => w

/-- For a node with a complete packet: a child whose packet is in its slot says that it is in the parent, and any
other child is elsewhere in the packet. -/
def settled (m : Mem n Nat) : Bool := (fins n).all fun p => match look m n p with
  | some q => q.missing || (fins n).all fun c => match q.sub c with
      | .no => true
      | .null => (q.find c p).isSome
      | .pkt _ => match (m.link c).content with | .ref b _ => b = p | _ => false
  | none => false

/-- `now`: was the snapshot taken without walking up the parents?  (If it was not, it may be of a moment a little
earlier.) -/
def judge (now : Bool) (m m' : Mem n Nat) (e : Event n Nat) : Bool :=
  settled m' && match world m, world m' with
  | some w, some w' => match e with
    | .commit tx => w' == w.apply tx
    | .snapshot tx q =>
      -- the snapshot has the current values and children
      w' == w && (!now || (fins n).all fun d => if tx.isSingle then d ≠ tx.node || q.val = w.val[d.val]!
        else if w.under tx.node d n then
          q.find d tx.node = some w.val[d.val]! && (q.kids d tx.node) = some w.kid[d.val]!
        else q.find d tx.node = none)
    | _ => w' == w
  | _, _ => false

def showPc : Pc n Nat → String
  | .idle => "idle" | .snapshot _ => "snapshot" | .enter .. => "enter" | .collect .. => "collect"
  | .phase3 .. => "phase3" | .disturbed .. => "disturbed" | .gather .. => "gather" | .attach .. => "attach" | .release .. => "release" | .commit _ _ _ .done => "commit"
  | .commit _ _ _ (.unload _) => "commit(release)" | .commit .. => "commit(online)" | .unload .. => "unload" | .climb .. => "climb" | .check .. => "check"
  | .unbundle .. => "unbundle" | .crashed => "crashed"
def showCh : Choice n Nat → String
  | .start _ => "start" | .ok => "ok" | .fail => "fail" | .child c => s!"child {c}" | .same c => s!"same {c}" | .other => "other" | .collide => "collide"
  | .leave => "leave"
mutual
partial def showQ : Packet n Nat → String
  | .mk v m s f => s!"{v}{if m then "?" else ""}{if s = 0 then "" else s!"#{s}"}" ++
    let l := (fins n).filterMap fun c => match f c with | .no => none | .null => some s!"{c}:null" | .pkt q => some s!"{c}:{showQ q}"
    if l.isEmpty then "" else "(" ++ ", ".intercalate l ++ ")"
end
def showW (w : Wrap n Nat) : String := match w.content with
  | .own q => s!"own {showQ q}" | .ref p none => s!"in {p}" | .ref p (some q) => s!"in {p} keep {showQ q}"

instance : Inhabited (Pc n Nat) := ⟨.idle⟩
instance : Inhabited (Node n k) := ⟨(KameDag.init k (fun _ => 0) (fun _ _ => false), fun _ => 0)⟩

def explore (kids : Fin n → Fin n → Bool) (progs : Array (Array (Tx n Nat))) (limit : Nat) (trace : Bool) : IO UInt32 := do
  let k := progs.size
  let s0 := KameDag.init k (fun _ => 0) kids
  let x0 : Node n k := tabNode ({ s0 with mem := { s0.mem with next := n + 1 } }, fun _ => 0)
  let mut seen : Std.HashSet ByteArray := {}
  seen := seen.insert (key x0)
  let mut all : Array (Node n k × Nat × String) := #[(x0, 0, "init")]
  let mut lo := 0
  let mut depth := 0
  let mut bad := 0
  while lo < all.size && seen.size < limit do
    depth := depth + 1
    let hi := all.size
    for i in [lo:hi] do
      let x := all[i]!.1
      for t in fins k do
        let prog := progs[t.val]!
        let starts := match prog[x.2 t]? with | some tx => [Choice.start tx] | none => []
        for ch in starts ++ [.ok, .fail, .other, .collide, .leave] ++ (fins n).map .child ++ (fins n).map .same do
          if let some (m', pc', e) := step x.1.mem (x.1.pc t) ch then
            let good := judge (match x.1.pc t with | .check .. => false | _ => true) x.1.mem m' e
            let i' := match e with | .commit _ => upd x.2 t (x.2 t + 1) | _ => x.2
            let y : Node n k := tabNode ({ mem := m', pc := upd x.1.pc t pc' }, i')
            let wrong := !good || (match pc' with | .crashed => true | _ => false)
            let say := if trace then s!"{t}: {showPc (x.1.pc t)} --{showCh ch}--> {showPc pc'}{match e with | .commit _ => "  COMMIT" | _ => ""}" else ""
            if wrong then
              bad := bad + 1
              if trace && bad = 1 then
                let mut j := i
                let mut lines := [say ++ "   | " ++ "  ".intercalate ((fins n).map fun a => s!"{a}: {showW (m'.link a)}")]
                while j ≠ 0 do
                  let (z, j', s) := all[j]!
                  lines := (s ++ "   | " ++ "  ".intercalate ((fins n).map fun a => s!"{a}: {showW (z.1.mem.link a)}")) :: lines
                  j := j'
                for l in lines do IO.println l
                return 1
              continue
            let ky := key y
            if !seen.contains ky then
              seen := seen.insert ky
              all := all.push (y, i, say)
    if !trace then
      -- states already gone through are dropped
      all := all.extract hi all.size
      lo := 0
      if all.isEmpty then break
    else lo := hi
  let cut := if seen.size < limit then "" else " (stopped at the limit)"
  IO.println s!"distinct {seen.size} depth {depth} violations {bad}{cut}"
  return if bad == 0 then 0 else 1

def digits (n : Nat) (l : List Char) : Option (List (Fin n)) := l.mapM fun c =>
  let x := c.toNat - '0'.toNat
  if h : x < n then some ⟨x, h⟩ else none

def parseOp (n : Nat) (s : String) : Option (Op n Nat) := do
  let c :: r := s.toList | none
  let l ← digits n r
  if c = 'w' then return ⟨l, .swap⟩
  let d ← l.getLast?
  if c = 'r' then return ⟨l.dropLast, .release d⟩
  if c = 'i' then return ⟨l.dropLast, .insert d⟩
  if c = 'o' then return ⟨l.dropLast, .online d⟩
  if c = 'p' then return ⟨[], .write l.contains fun v => some fun d => ((v d).map (·.1)).getD 0 + 1⟩
  none

def parseTx (n : Nat) (s : String) : Option (Tx n Nat) := do
  let h :: ops := s.splitOn "." | none
  let c :: r := h.toList | none
  let [x] ← digits n r | none
  let ops ← ops.mapM (parseOp n)
  if c = 't' then return .tree x (fun v d => (v d).getD 0 + 1) ops
  if c = 'm' then return .tree x (fun v d => (v d).getD 0) ops
  if c = 's' && ops.isEmpty then return .single x (.all (· + 1))
  none

def main (args : List String) : IO UInt32 := do
  let (trace, args) := if args.head? = some "-v" then (true, args.tail) else (false, args)
  let limit := ((← IO.getEnv "LIMIT").bind String.toNat?).getD 40000000
  let usage := do IO.eprintln "usage: exploreDag [-v] <parents, e.g. -,0,0,12> <t0.r13|s2|m0.r13/t0> ..."; return 2
  match args with
  | tr :: ps =>
      let a := (tr.splitOn ",").toArray
      let kids : Fin a.size → Fin a.size → Bool := fun p c => a[c].toList.any fun d => d ≠ '-' && d.toNat - '0'.toNat = p.val
      match ps.mapM (fun p => (p.splitOn "/").mapM (parseTx a.size)) with
      | some ps => explore kids (ps.map List.toArray).toArray limit trace
      | none => usage
  | _ => usage
