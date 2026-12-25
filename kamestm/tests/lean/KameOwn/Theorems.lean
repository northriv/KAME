import KameOwn.Proof
/-!
# The theorems (a transaction writes only to its own copies)

A person has to read `Model.lean` and the statements of the theorems here.  To the right of `:=` is the proof, which Lean
checks.

They hold for any number `k` of transactions, any type `V` of values, and any order of the steps (`Run`), and have no
hypotheses.  But the rule `fill` in `Model.lean` (online insertion) has the condition that nothing in the packet collected
for the child has the serial of this transaction.  Theorem `gathered_free` in `KameDag/Own.lean` is the reason.
-/
namespace KameOwn
variable {V : Type} {k : Nat}

/-- Some steps lead from `s` to `s'`. -/
inductive Later : State V k → State V k → Prop where
  | refl {s} : Later s s
  | step {s s1 s2} : Later s s1 → Step s1 s2 → Later s s2

theorem Run.later {s s' : State V k} (h : Run s) (hl : Later s s') : Run s' := by
  induction hl with
  | refl => exact h
  | step _ hs ih => exact ih.step hs

/-- **Theorem 14 (what other threads can see never changes).**  An object that can be reached from shared memory, or
from the snapshot of another thread, keeps its contents and stays visible, whatever steps follow. -/
theorem seen_fixed {s s' : State V k} (h : Run s) (hl : Later s s') {a : Addr} (ha : s.sh.Seen a) :
    s'.sh.h a = s.sh.h a ∧ s'.sh.Seen a := by
  induction hl with
  | refl => exact ⟨rfl, ha⟩
  | @step s1 s2 hl hs ih =>
    obtain ⟨h1, h2⟩ := (h.later hl).step_seen hs ih.2
    exact ⟨h1.trans ih.1, h2⟩

/-- **Theorem 15 (nor do the unfinished packets of other transactions).**  A step of `t` does not change any object
that can be reached from the `m_packet` of another transaction `u`. -/
theorem others_fixed {s : State V k} (h : Run s) {t u : Fin k} (hu : u ≠ t) {σ' x' x} (ha : Act s.sh (s.tx t) σ' x')
    (hx : s.tx u = some x) {π a} (hp : At s.sh.h x.cur π a) : σ'.h a = s.sh.h a := by
  obtain ⟨o, par, hb, hi⟩ := h.inv
  obtain ⟨c, hg⟩ := (hi u).2 x hx
  obtain ⟨o', par', c', _, hf, _⟩ := act_after hb (hi t) ha
  rcases hp.closed (P := fun a => o a = .of u ∨ c a) (fun a i b h1 h2 => hg.child h1 h2) hg.cur with h1 | h1
  · exact ((hf.of u (fun e => hu (Option.some.inj e)) a).1 h1).1
  · exact (hf.pub a (hg.cpub a h1)).2

/-- **Theorem 16 (the serial tells rightly).**  What can be reached from `m_packet` and has the serial of this
transaction is not visible to anybody else yet. -/
theorem serial_private {s : State V k} (h : Run s) {t : Fin k} {x n0} (hx : s.tx t = some x) (hn : x.serial = some n0)
    {π a} (hp : At s.sh.h x.cur π a) (ha : (s.sh.h a).serial = some n0) : ¬ s.sh.Seen a := fun hs => by
  obtain ⟨o, par, hb, hi⟩ := h.inv
  obtain ⟨c, hg⟩ := (hi t).2 x hx
  have := hg.own_of_ser hn (hp.closed (P := fun a => o a = .of t ∨ c a) (fun a i b h1 h2 => hg.child h1 h2) hg.cur) ha
  rw [hs.pub hb] at this; cases this

/-- **Theorem 17 (a write at one place changes one place).**  If a step of `t` changes the contents of an object `a`
that is there already, `a` is at one place only in the `m_packet` of `t`. -/
theorem written_once {s : State V k} (h : Run s) {t : Fin k} {x σ' x'} (hx : s.tx t = some x) (ha : Act s.sh (s.tx t) σ' x')
    {a} (hn : a < s.sh.n) (hc : σ'.h a ≠ s.sh.h a) {π π'} (hp : At s.sh.h x.cur π a) (hp' : At s.sh.h x.cur π' a) : π = π' := by
  obtain ⟨o, par, hb, hi⟩ := h.inv
  obtain ⟨c, hg⟩ := (hi t).2 x hx
  obtain ⟨o', par', c', _, _, _, _, hw⟩ := act_after hb (hi t) ha
  exact hg.unique (hw a hn hc) hp hp'

end KameOwn

/-! Only the standard axioms of Lean are used.  (`sorryAx` would mean a hole in the proof.) -/
#print axioms KameOwn.seen_fixed
#print axioms KameOwn.others_fixed
#print axioms KameOwn.serial_private
#print axioms KameOwn.written_once
