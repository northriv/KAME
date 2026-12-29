import KameLive.Again
/-!
Proof (24): what is done with packets is the same when their stamps are renamed.  No need to read this; Lean checks
it.

A commit in the middle of a transaction puts the `mem.next` of that moment on the packet as a stamp.  When other
threads move, `mem.next` advances, and the stamps are not those of a thread alone.  They are only compared for
equality, so it is the same when `ρ` renames them (`ρ 0 = 0`: no stamp stays no stamp).
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type}

section
variable (ρ : Nat → Nat)
mutual
def rK : Packet n α → Packet n α
  | .mk v m s f => .mk v m (ρ s) fun c => rS (f c)
def rS : Slot n α → Slot n α
  | .no => .no
  | .null => .null
  | .pkt q => .pkt (rK q)
end
end

section
variable {ρ : Nat → Nat}
theorem rK_val {q : Packet n α} : (rK ρ q).val = q.val := by cases q; simp only [rK, Packet.val]
theorem rK_missing {q : Packet n α} : (rK ρ q).missing = q.missing := by cases q; simp only [rK, Packet.missing]
theorem rK_stamp {q : Packet n α} : (rK ρ q).stamp = ρ q.stamp := by cases q; simp only [rK, Packet.stamp]
theorem rK_sub {q : Packet n α} {c} : (rK ρ q).sub c = rS ρ (q.sub c) := by cases q; simp only [rK, Packet.sub]
theorem rK_subs {q : Packet n α} : (rK ρ q).sub = fun c => rS ρ (q.sub c) := funext fun _ => rK_sub
theorem rS_no {s : Slot n α} : rS ρ s = .no ↔ s = .no := by cases s <;> simp [rS]
theorem rS_null {s : Slot n α} : rS ρ s = .null ↔ s = .null := by cases s <;> simp [rS]
theorem rS_pkt {s : Slot n α} {q} : rS ρ s = .pkt q ↔ ∃ q', s = .pkt q' ∧ q = rK ρ q' := by
  cases s <;> simp [rS, eq_comm]

mutual
theorem rK_inj' (h : Function.Injective ρ) : ∀ {q q' : Packet n α}, rK ρ q = rK ρ q' → q = q'
  | .mk v m s f, .mk v' m' s' f', e => by
    simp only [rK, Packet.mk.injEq] at e
    obtain ⟨rfl, rfl, e1, e2⟩ := e
    rw [h e1, funext fun c => rS_inj' h (q' := f' c) (congrFun e2 c)]
theorem rS_inj' (h : Function.Injective ρ) : ∀ {q q' : Slot n α}, rS ρ q = rS ρ q' → q = q'
  | .no, q', e => by rw [rS] at e; exact (rS_no.mp e.symm).symm
  | .null, q', e => by rw [rS] at e; exact (rS_null.mp e.symm).symm
  | .pkt q, .pkt q', e => by
    simp only [rS, Slot.pkt.injEq] at e; rw [rK_inj' h e]
  | .pkt q, .no, e => by simp only [rS] at e; cases e
  | .pkt q, .null, e => by simp only [rS] at e; cases e
end
theorem rK_inj (h : Function.Injective ρ) {q q' : Packet n α} : rK ρ q = rK ρ q' ↔ q = q' := ⟨rK_inj' h, fun e => e ▸ rfl⟩

theorem rK_kid {q : Packet n α} {c} : (rK ρ q).kid c = q.kid c := by
  unfold Packet.kid; rw [rK_sub]; cases q.sub c <;> rfl
theorem rK_kids {q : Packet n α} : (rK ρ q).kid = q.kid := funext fun _ => rK_kid
theorem rK_hasKids {q : Packet n α} : (rK ρ q).hasKids = q.hasKids := by unfold Packet.hasKids; rw [rK_kids]
theorem rK_get {q : Packet n α} {l} : (rK ρ q).get l = (q.get l).map (rK ρ) := by
  induction l generalizing q with
  | nil => rw [get_nil, get_nil]; rfl
  | cons c l ih =>
    rw [get_cons, get_cons, rK_sub]
    cases q.sub c with
    | pkt s => exact ih
    | _ => rfl
theorem rK_slot {q : Packet n α} {l c} : (rK ρ q).slot l c = rS ρ (q.slot l c) := by
  unfold Packet.slot; rw [rK_get]; cases q.get l with
  | none => rfl
  | some r => exact rK_sub
theorem rK_partial {q : Packet n α} : (rK ρ q).partial = q.partial := by
  unfold Packet.partial; congr 1; funext c; rw [rK_sub]
  cases q.sub c with
  | pkt s => exact rK_missing
  | _ => rfl

theorem rS_upd {f : Fin n → Slot n α} {c s} : upd (fun c => rS ρ (f c)) c (rS ρ s) = fun d => rS ρ (upd f c s d) := by
  funext d; unfold upd; split <;> rfl
theorem mk_eq {v v' : α} {m m' s s'} {f f' : Fin n → Slot n α} (h1 : v = v') (h2 : m = m') (h3 : s = s') (h4 : f = f') :
    Packet.mk v m s f = .mk v' m' s' f' := by rw [h1, h2, h3, h4]
section
variable (h0 : ρ 0 = 0)
include h0
theorem rK_mark {q : Packet n α} {b} : (rK ρ q).mark b = rK ρ (q.mark b) := by
  cases q; simp only [rK, Packet.mark, Packet.val, Packet.sub, h0]
theorem rK_set {q : Packet n α} {c s} : (rK ρ q).set c (rS ρ s) = rK ρ (q.set c s) := by
  cases q; simp only [rK, Packet.set, Packet.val, Packet.missing, Packet.sub, h0, rS_upd]
theorem rK_setVal {q : Packet n α} {v} : (rK ρ q).setVal v = rK ρ (q.setVal v) := by
  cases q; simp only [rK, Packet.setVal, Packet.missing, Packet.sub, h0]
theorem rK_edit {g g' : Packet n α → Option (Packet n α)} (hg : ∀ q, g' (rK ρ q) = (g q).map (rK ρ)) {l} :
    ∀ {q : Packet n α}, (rK ρ q).edit g' l = (q.edit g l).map (rK ρ) := by
  induction l with
  | nil => intro q; rw [edit_nil, edit_nil]; exact hg q
  | cons c l ih =>
    intro q
    rw [Packet.edit, Packet.edit, rK_sub]
    cases q.sub c with
    | pkt s =>
      show ((rK ρ s).edit g' l).map _ = ((s.edit g l).map _).map _
      rw [ih]
      cases s.edit g l with
      | none => rfl
      | some r => exact congrArg some (by dsimp only; rw [show Slot.pkt (rK ρ r) = rS ρ (.pkt r) by simp only [rS], rK_set h0, rK_mark h0])
    | _ => rfl
theorem rK_markKids {q : Packet n α} : (rK ρ q).markKids = rK ρ q.markKids := by
  unfold Packet.markKids; rw [rK_hasKids, rK_mark h0]; split <;> rfl
theorem rK_renewed {q : Packet n α} : (rK ρ q).renewed = rK ρ q.renewed := by unfold Packet.renewed; rw [rK_hasKids, rK_mark h0]
theorem rK_add {q : Packet n α} {c} : (rK ρ q).add c = (q.add c).map (rK ρ) := by
  unfold Packet.add; rw [rK_kid]; split
  · rfl
  · rw [show (Slot.null : Slot n α) = rS ρ .null by simp only [rS], rK_set h0, rK_mark h0, show rS ρ (.null : Slot n α) = .null by simp only [rS]]; rfl
theorem rK_drop {q : Packet n α} {c} : (rK ρ q).drop c = (q.drop c).map (rK ρ) := by
  unfold Packet.drop; rw [rK_kid]; split
  · dsimp only
    rw [show (rK ρ q).set c .no = rK ρ (q.set c .no) by rw [← rK_set h0]; simp only [rS], rK_hasKids, rK_mark h0]; rfl
  · rfl
end

theorem renew_re {N} : ∀ {l} {q : Packet n α}, (rK ρ q).renew (ρ N) l = rK ρ (q.renew N l)
  | [], .mk v m s f => by simp only [rK, Packet.renew]
  | c :: l, .mk v m s f => by
    simp only [rK, Packet.renew]
    cases f c with
    | pkt r =>
      simp only [rS]
      rw [renew_re (l := l) (q := r), show Slot.pkt (rK ρ (r.renew N l)) = rS ρ (.pkt (r.renew N l)) by simp only [rS], rS_upd]
      simp only [rK]
    | _ => simp only [rS, rK]

mutual
theorem find_re {d : Fin n} : ∀ {q : Packet n α} {x}, (rK ρ q).find d x = q.find d x
  | .mk v m s f, x => by
    rw [rK, Packet.find, Packet.find]
    rw [show (fun c => (rS ρ (f c)).find d c) = fun c => (f c).find d c from funext fun c => findS_re (s := f c)]
theorem findS_re {d : Fin n} : ∀ {s : Slot n α} {x}, (rS ρ s).find d x = s.find d x
  | .no, _ => by rw [rS]
  | .null, _ => by rw [rS]
  | .pkt q, x => by rw [rS, Slot.find, Slot.find]; exact find_re (q := q)
end
theorem view_re {q : Packet n α} {x} : (rK ρ q).view x = q.view x := funext fun _ => find_re
theorem findSome_map {β γ δ : Type} {f : β → Option γ} {g : γ → δ} : ∀ l : List β, l.findSome? (fun c => (f c).map g) = (l.findSome? f).map g
  | [] => rfl
  | a :: l => by
    rw [List.findSome?_cons, List.findSome?_cons]
    cases f a with
    | none => exact findSome_map l
    | some _ => rfl
mutual
theorem node_re {d : Fin n} : ∀ {q : Packet n α} {x}, (rK ρ q).node d x = (q.node d x).map (rK ρ)
  | .mk v m s f, x => by
    rw [rK, Packet.node, Packet.node]
    rw [show (fun c => (rS ρ (f c)).node d c) = fun c => ((f c).node d c).map (rK ρ) from funext fun c => nodeS_re (s := f c), findSome_map]
    split
    · show some _ = some _; rw [rK]
    · rfl
theorem nodeS_re {d : Fin n} : ∀ {s : Slot n α} {x}, (rS ρ s).node d x = (s.node d x).map (rK ρ)
  | .no, _ => by rw [rS]; rfl
  | .null, _ => by rw [rS]; rfl
  | .pkt q, x => by rw [rS, Slot.node, Slot.node]; exact node_re (q := q)
end
theorem reads_re {q : Packet n α} {S : Fin n → Bool} {x} : (rK ρ q).reads S x = q.reads S x := funext fun d => by
  unfold Packet.reads; rw [node_re]
  split
  · cases q.node d x with
    | none => rfl
    | some r =>
      cases r
      exact congrArg some (Prod.ext (by rw [rK]; rfl) (funext fun _ => rK_kid))
  · rfl
mutual
theorem nulls_re {ok : Fin n → Bool} : ∀ {q : Packet n α}, (rK ρ q).nulls ok = q.nulls ok
  | .mk v m s f => by
    rw [rK, Packet.nulls, Packet.nulls]
    rw [show (fun c => (rS ρ (f c)).nulls ok c) = fun c => (f c).nulls ok c from funext fun c => nullsS_re (s := f c)]
theorem nullsS_re {ok : Fin n → Bool} : ∀ {s : Slot n α} {c}, (rS ρ s).nulls ok c = s.nulls ok c
  | .no, _ => by rw [rS]
  | .null, _ => by rw [rS]
  | .pkt q, x => by rw [rS, Slot.nulls, Slot.nulls]; exact nulls_re (q := q)
end
theorem gate_re {q : Packet n α} {x} : (rK ρ q).gate x = q.gate x := by unfold Packet.gate; rw [view_re, nulls_re]

variable [DecidableEq α]
section
variable (hi : Function.Injective ρ) (h0 : ρ 0 = 0)
include hi h0
theorem ite_rK {c c' : Prop} [Decidable c] [Decidable c'] (h : c' ↔ c) {a b a' b' : Packet n α} (h1 : a' = rK ρ a) (h2 : b' = rK ρ b) :
    (if c' then a' else b') = rK ρ (if c then a else b) := by
  by_cases hc : c
  · rw [ite_eq_left hc, ite_eq_left (h.mpr hc)]; exact h1
  · rw [ite_eq_right hc, ite_eq_right (fun h' => hc (h.mp h'))]; exact h2
mutual
theorem write_re {g : Fin n → α} : ∀ {q : Packet n α} {x}, (rK ρ q).write g x = rK ρ (q.write g x)
  | .mk v m s f, x => by
    have hf : (fun c => (rS ρ (f c)).write g c) = fun c => rS ρ ((f c).write g c) := funext fun c => writeS_re (s := f c)
    rw [rK, Packet.write, Packet.write, hf]
    refine ite_rK hi h0 ?_ (by rw [rK]) (by rw [rK, h0])
    refine Iff.trans ?_ (rK_inj hi)
    rw [rK, rK]
theorem writeS_re {g : Fin n → α} : ∀ {s : Slot n α} {c}, (rS ρ s).write g c = rS ρ (s.write g c)
  | .no, _ => by rw [rS, Slot.write, rS]
  | .null, _ => by rw [rS, Slot.write, rS]
  | .pkt q, x => by rw [rS, Slot.write, Slot.write, rS, write_re (q := q)]
end
mutual
theorem put_re {S : Fin n → Bool} {g : Fin n → α} : ∀ {q : Packet n α} {x}, (rK ρ q).put S g x = rK ρ (q.put S g x)
  | .mk v m s f, x => by
    have hf : (fun c => (rS ρ (f c)).put S g c) = fun c => rS ρ ((f c).put S g c) := funext fun c => putS_re (s := f c)
    rw [rK, Packet.put, Packet.put, hf]
    refine ite_rK hi h0 ?_ (by rw [rK]) (by rw [rK, h0])
    refine Iff.trans ?_ (rK_inj hi)
    rw [rK, rK]
theorem putS_re {S : Fin n → Bool} {g : Fin n → α} : ∀ {s : Slot n α} {c}, (rS ρ s).put S g c = rS ρ (s.put S g c)
  | .no, _ => by rw [rS, Slot.put, rS]
  | .null, _ => by rw [rS, Slot.put, rS]
  | .pkt q, x => by rw [rS, Slot.put, Slot.put, rS, put_re (q := q)]
end
end
end
end KameLive
