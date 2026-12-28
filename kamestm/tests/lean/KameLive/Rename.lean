import KameLive.Stamp
/-!
Proof (25): a step is the same under other numbers.  No need to read this; Lean checks it.

When other threads move, `mem.next` and `fresh` advance, and `t` uses other numbers than it would alone.  Numbers are
only compared for equality.  So `t` makes the same steps if they are renamed, by `ρ` (the numbers of the wrappers and
the stamps of the packets) and `σ` (`m_bundle_serial`).
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)}

section
variable (ρ σ : Nat → Nat)

def rO : Content n α → Content n α
  | .own q => .own (rK ρ q)
  | .ref p keep => .ref p (keep.map (rK ρ))
def rW (w : Wrap n α) : Wrap n α := ⟨ρ w.id, rO ρ w.content⟩
def rF (F : Frame n α) : Frame n α := { F with sup := rW ρ F.sup, org := fun c => (F.org c).map (rW ρ), new := rK ρ F.new }
def rJ (j : Job n α) : Job n α := { j with old := rK ρ j.old, new := rK ρ j.new }
def rU (u : Unload n α) : Unload n α := { u with wrap := rW ρ u.wrap, keep := rK ρ u.keep, new := rK ρ u.new }
def rG : Goal n α → Goal n α
  | .done => .done
  | .unload u => .unload (rU ρ u)
  | .online j => .online (rJ ρ j)
  | .attach j w q => .attach (rJ ρ j) (rW ρ w) (rK ρ q)
  | .raise => .raise
def rC : Caller n α → Caller n α
  | .snapshot => .snapshot
  | .online j => .online (rJ ρ j)
  | .bundle F outer => .bundle (rF ρ F) (rC outer)
def rY : Why n α → Why n α
  | .snapshot tx => .snapshot tx
  | .promote tx => .promote tx
  | .commit tx old nx goal => .commit tx (rK ρ old) (rK ρ nx) (rG ρ goal)
  | .collect tx outer F c w => .collect tx (rC ρ outer) (rF ρ F) c (rW ρ w)
  | .online tx j => .online tx (rJ ρ j)
def rL (l : Level n α) : Level n α := { l with wrap := rW ρ l.wrap, pkt := rK ρ l.pkt }
def rE (e : Entry n α) : Entry n α := { e with old := rW ρ e.old, new := rK ρ e.new }
def rP (x : Fin n × Wrap n α) : Fin n × Wrap n α := (x.1, rW ρ x.2)
def rPc : Pc n α → Pc n α
  | .idle => .idle
  | .crashed => .crashed
  | .snapshot tx => .snapshot tx
  | .enter tx outer x w => .enter tx (rC ρ outer) x (rW ρ w)
  | .collect tx outer F => .collect tx (rC ρ outer) (rF ρ F)
  | .phase3 tx outer F => .phase3 tx (rC ρ outer) (rF ρ F)
  | .disturbed tx F outer => .disturbed tx (rF ρ F) (rC ρ outer)
  | .release tx old nx path c keep ops => .release tx (rK ρ old) (rK ρ nx) path c (rK ρ keep) ops
  | .commit tx old nx goal => .commit tx (rK ρ old) (rK ρ nx) (rG ρ goal)
  | .unload tx old u => .unload tx (rK ρ old) (rU ρ u)
  | .gather tx j => .gather tx (rJ ρ j)
  | .attach tx j w q => .attach tx (rJ ρ j) (rW ρ w) (rK ρ q)
  | .climb why path => .climb (rY ρ why) (path.map (rP ρ))
  | .check why up es todo => .check (rY ρ why) (rL ρ up) (es.map (rE ρ)) (todo.map (rP ρ))
  | .unbundle why es me => .unbundle (rY ρ why) (es.map (rE ρ)) (rL ρ me)
def rV : Event n α → Event n α
  | .silent => .silent
  | .start tx => .start tx
  | .snapshot tx q => .snapshot tx (rK ρ q)
  | .commit tx => .commit tx
/-- Shared memory renamed.  The next number to use becomes `N`. -/
def rM (N : Nat) (m : Mem n α) : Mem n α := ⟨fun a => rW ρ (m.link a), N⟩
def rLive (L : Live n α) : Live n α :=
  { mem := rM ρ (ρ L.mem.next) L.mem, ser := fun a => σ (L.ser a), fresh := σ L.fresh, pc := rPc ρ L.pc, me := σ L.me, news := L.news.map σ,
    col := L.col, moved := L.moved, marks := L.marks, passes := L.passes }
/-- The next number of the renamed one, when a step has led from `m` to `m'`. -/
def nx (m m' : Mem n α) : Nat := if m'.next = m.next then ρ m.next else ρ m.next + 1
def rR (m : Mem n α) (r : Mem n α × Pc n α × Event n α) : Mem n α × Pc n α × Event n α := (rM ρ (nx ρ m r.1) r.1, rPc ρ r.2.1, rV ρ r.2.2)
end

section
variable {ρ σ : Nat → Nat}

theorem rO_parent {c : Content n α} : (rO ρ c).parent = c.parent := by cases c <;> rfl
theorem rO_inj (h : Function.Injective ρ) {c c' : Content n α} : rO ρ c = rO ρ c' ↔ c = c' := by
  refine ⟨fun e => ?_, fun e => e ▸ rfl⟩
  cases c <;> cases c' <;> simp only [rO, Content.own.injEq, Content.ref.injEq, reduceCtorEq] at e
  · rw [rK_inj' h e]
  · rename_i p k p' k'
    obtain ⟨rfl, e⟩ := e
    cases k <;> cases k' <;> simp only [Option.map_none, Option.map_some, Option.some.injEq, reduceCtorEq] at e
    · rfl
    · rw [rK_inj' h e]
theorem rW_inj (h : Function.Injective ρ) {w w' : Wrap n α} : rW ρ w = rW ρ w' ↔ w = w' := by
  constructor
  · intro e
    cases w; cases w'
    simp only [rW, Wrap.mk.injEq] at e
    rw [h e.1, (rO_inj h).mp e.2]
  · exact fun e => e ▸ rfl
theorem rW_opt (h : Function.Injective ρ) {o : Option (Wrap n α)} {w : Wrap n α} : o.map (rW ρ) = some (rW ρ w) ↔ o = some w := by
  cases o with
  | none => simp
  | some v => simp only [Option.map_some, Option.some.injEq]; exact rW_inj h
theorem rO_inside (h : Function.Injective ρ) {c : Content n α} {p keep} : (rO ρ c).inside p (rK ρ keep) = c.inside p keep := by
  cases c with
  | own q => exact decide_eq_decide.mpr (rK_inj h)
  | ref => rfl
theorem rO_left (h : Function.Injective ρ) {c : Content n α} {p keep} : (rO ρ c).left p (rK ρ keep) = c.left p keep := by
  cases c with
  | own q => rfl
  | ref b o =>
    cases o with
    | none => rfl
    | some q => exact decide_eq_decide.mpr (and_congr .rfl (rK_inj h))

theorem nx_self {m : Mem n α} : nx ρ m m = ρ m.next := ite_eq_left rfl
theorem nx_set {m : Mem n α} {a x} : nx ρ m (m.set a x) = ρ m.next + 1 := ite_eq_right (fun h => absurd h (Nat.succ_ne_self _))
theorem rM_set {m : Mem n α} {a x} : (rM ρ (ρ m.next) m).set a (rO ρ x) = rM ρ (nx ρ m (m.set a x)) (m.set a x) := by
  rw [nx_set]
  unfold rM Mem.set
  simp only [Mem.mk.injEq, and_true]
  funext b
  unfold upd; split <;> rfl

section
variable (hi : Function.Injective ρ) (h0 : ρ 0 = 0)

theorem rF_begin {x w q} : Frame.begin x (rW ρ w) (rK ρ q) = rF ρ (Frame.begin (n := n) (α := α) x w q) := rfl
theorem giveUp_re {tx : Tx n α} {outer} : giveUp tx (rC ρ outer) = rPc ρ (giveUp tx outer) := by cases outer <;> rfl
theorem again_re {why : Why n α} : (rY ρ why).again = rPc ρ why.again := by cases why <;> rfl
theorem start_re {why : Why n α} : (rY ρ why).start = why.start := by cases why <;> rfl
theorem inner_re {outer : Caller n α} : (rC ρ outer).inner = outer.inner := by cases outer <;> rfl
theorem next_re {F : Frame n α} : Frame.next ord (rF ρ F) = Frame.next ord F := by
  unfold Frame.next; show List.find? (fun c => (rK ρ F.new).kid c && !F.done c) _ = _; rw [rK_kids]; rfl
theorem allDone_re {F : Frame n α} : (rF ρ F).allDone ↔ F.allDone := by
  unfold Frame.allDone; show (∀ c, (rK ρ F.new).kid c = true → _) ↔ _; rw [rK_kids]; exact .rfl
theorem gathered_re {tx : Tx n α} {j w q} : gathered tx (rJ ρ j) (rW ρ w) (rK ρ q) = rPc ρ (gathered tx j w q) := by
  unfold gathered; rw [rK_missing]; split <;> rfl

theorem ite_re {β γ : Type} {f : β → γ} {c c' : Prop} [Decidable c] [Decidable c'] (h : c' ↔ c) {a b : β} {a' b' : γ}
    (h1 : c → a' = f a) (h2 : ¬ c → b' = f b) : (if c' then a' else b') = f (if c then a else b) := by
  by_cases hc : c
  · rw [ite_eq_left hc, ite_eq_left (h.mpr hc)]; exact h1 hc
  · rw [ite_eq_right hc, ite_eq_right (fun h' => hc (h.mp h'))]; exact h2 hc
theorem pair_re {c c' : Prop} [Decidable c] [Decidable c'] (h : c' ↔ c) {a b a' b' : Pc n α × Event n α} (h1 : a' = (rPc ρ a.1, rV ρ a.2)) (h2 : b' = (rPc ρ b.1, rV ρ b.2)) :
    (if c' then a' else b') = (rPc ρ (if c then a else b).1, rV ρ (if c then a else b).2) :=
  ite_re (f := fun p : Pc n α × Event n α => (rPc ρ p.1, rV ρ p.2)) h (fun _ => h1) fun _ => h2

include hi in
theorem follow_re {why : Why n α} {e w} : (rY ρ why).follow (rE ρ e) (rW ρ w) = (why.follow e w).map (rY ρ) := by
  cases why with
  | collect tx outer F c wc =>
    simp only [rY, Why.follow, rE, rF, rW_inj hi]
    split
    · split <;> rfl
    · rfl
  | _ => rfl

include h0
theorem rF_take {F : Frame n α} {c w s} : (rF ρ F).take c (rW ρ w) (rS ρ s) = rF ρ (F.take c w s) := by
  unfold rF Frame.take
  simp only [Frame.mk.injEq, true_and, and_true]
  exact ⟨by funext d; unfold upd; split <;> rfl, rK_set h0⟩
theorem rF_take' {F : Frame n α} {c w q} : (rF ρ F).take c (rW ρ w) (.pkt (rK ρ q)) = rF ρ (F.take c w (.pkt q)) := by
  rw [← rF_take h0]; simp only [rS]
theorem rF_takeN {F : Frame n α} {c w} : (rF ρ F).take c (rW ρ w) .null = rF ρ (F.take c w .null) := by
  rw [← rF_take h0]; simp only [rS]

include hi
theorem edit_re {tx : Tx n α} {old} : ∀ {ops new}, rPc ρ (edit tx old new ops) = edit tx (rK ρ old) (rK ρ new) ops
  | [], new => rfl
  | ⟨path, act⟩ :: ops, new => by
    have ed : ∀ {g g' : Packet n α → Option (Packet n α)}, (∀ q, g' (rK ρ q) = (g q).map (rK ρ)) → (rK ρ new).edit g' path = (new.edit g path).map (rK ρ) :=
      fun h => rK_edit h0 h
    cases act with
    | insert c =>
      simp only [edit]; rw [ed (g := Packet.add c) fun q => rK_add h0]
      cases new.edit (Packet.add c) path with
      | none => rfl
      | some q => exact edit_re
    | online c =>
      simp only [edit]; rw [ed (g := Packet.add c) fun q => rK_add h0]
      cases new.edit (Packet.add c) path with
      | none => rfl
      | some q => simp only [Option.map_some]; split <;> first | exact edit_re | rfl
    | swap =>
      simp only [edit]; rw [ed (g := fun q => some (q.mark true)) (g' := fun q => some (q.mark true)) fun q => congrArg some (rK_mark h0)]
      cases new.edit (fun q => some (q.mark true)) path with
      | none => rfl
      | some q => exact edit_re
    | write S g =>
      simp only [edit]
      rw [show (fun d => if S d then (rK ρ new).find d tx.node else none) = fun d => if S d then new.find d tx.node else none from funext fun d => by rw [find_re],
        put_re hi h0]
      exact (ite_re (f := rPc ρ) (forall_congr' fun d => by rw [find_re]) (fun _ => edit_re.symm) fun _ => rfl).symm
    | release c =>
      simp only [edit]; rw [ed (g := Packet.drop c) fun q => rK_drop h0, rK_slot, rK_slot]
      cases new.edit (Packet.drop c) path with
      | none => rfl
      | some q =>
        simp only [Option.map_some]
        cases new.slot path c with
        | no | null => simp only [rS]; rw [rK_markKids h0]; exact edit_re
        | pkt keep =>
          simp only [rS]
          cases old.slot path c with
          | pkt s => simp only [rS]; rw [rK_markKids h0]; rfl
          | no | null => simp only [rS]; rw [rK_markKids h0]; split <;> rfl
theorem begin_re {tx : Tx n α} {q} : begin tx (rK ρ q) = (rPc ρ (begin tx q).1, rV ρ (begin tx q).2) := by
  cases tx with
  | tree x f ops => unfold begin; dsimp only; rw [edit_re hi h0, view_re, write_re hi h0]; rfl
  | single => rfl
theorem bundled_re {tx : Tx n α} {outer x w q} :
    bundled tx (rC ρ outer) x (rW ρ w) (rK ρ q) = (rPc ρ (bundled tx outer x w q).1, rV ρ (bundled tx outer x w q).2) := by
  cases outer with
  | snapshot => simp only [rC, bundled]; exact begin_re hi h0
  | online => rfl
  | bundle F outer => simp only [rC, bundled, rPc]; rw [rF_take' h0]; rfl
theorem arrive_re {why : Why n α} {es me} :
    arrive (rY ρ why) (es.map (rE ρ)) (rL ρ me) = (rPc ρ (arrive why es me).1, rV ρ (arrive why es me).2) := by
  cases why with
  | snapshot tx =>
    exact pair_re (by show (_ || !(rK ρ me.pkt).missing) = true ↔ _; rw [rK_missing]) (begin_re hi h0) rfl
  | commit tx old nx goal =>
    have h : (tx.isSingle || decide (rK ρ me.pkt = rK ρ old)) = true ↔ (tx.isSingle || decide (me.pkt = old)) = true := by
      rw [decide_eq_decide.mpr (rK_inj hi)]
    show (if (tx.isSingle || decide (rK ρ me.pkt = rK ρ old)) = true then (_, _) else (_, _)) =
      (rPc ρ (if (tx.isSingle || decide (me.pkt = old)) = true then ((_, _) : Pc n α × Event n α) else (_, _)).1, rV ρ (if (tx.isSingle || decide (me.pkt = old)) = true then ((_, _) : Pc n α × Event n α) else (_, _)).2)
    by_cases hc : (tx.isSingle || decide (me.pkt = old)) = true
    · rw [ite_eq_left hc, ite_eq_left (h.mpr hc)]; rfl
    · rw [ite_eq_right hc, ite_eq_right (fun h' => hc (h.mp h'))]; rfl
  | _ => rfl
omit hi h0 in
theorem committed_re {m : Mem n α} {tx : Tx n α} {x next goal} :
    committed (rM ρ (ρ m.next) m) tx x (rK ρ next) (rG ρ goal) = rR ρ m (committed m tx x next goal) := by
  have hs : ∀ q, (rM ρ (ρ m.next) m).set x (.own (rK ρ q)) = rM ρ (nx ρ m (m.set x (.own q))) (m.set x (.own q)) := fun q => rM_set (x := .own q)
  cases goal with
  | done => show (_, _, _) = _; rw [hs]; rfl
  | unload u =>
    show ((rM ρ (ρ m.next) m).set x (.own ((rK ρ next).renew (ρ m.next) u.path)), Pc.unload tx ((rK ρ next).renew (ρ m.next) u.path) (rU ρ u), Event.silent) = _
    rw [renew_re, hs]; rfl
  | online j =>
    show ((rM ρ (ρ m.next) m).set x (.own ((rK ρ next).renew (ρ m.next) [])), Pc.gather tx { rJ ρ j with old := (rK ρ next).renew (ρ m.next) [] }, Event.silent) = _
    rw [renew_re, hs]; rfl
  | attach j w q =>
    show ((rM ρ (ρ m.next) m).set x (.own ((rK ρ next).renew (ρ m.next) [])), Pc.attach tx { rJ ρ j with old := (rK ρ next).renew (ρ m.next) [] } (rW ρ w) (rK ρ q), Event.silent) = _
    rw [renew_re, hs]; rfl
  | raise =>
    show ((rM ρ (ρ m.next) m).set x (.own ((rK ρ next).renew (ρ m.next) [])), Pc.idle, Event.silent) = _
    rw [renew_re, hs]; rfl

omit hi h0 in
/-- A step uses at most one new number. -/
theorem step_one {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) : m'.next = m.next ∨ m'.next = m.next + 1 := by
  have hc : ∀ {tx : Tx n α} {x next goal}, some (committed m tx x next goal) = some (m', pc', e) → m'.next = m.next ∨ m'.next = m.next + 1 := fun {tx x next goal} h => by
    cases goal <;> cases h <;> exact .inr rfl
  revert h
  cases pc <;> cases ch <;> simp only [step] <;> (repeat' split) <;> intro h <;>
    first | exact hc h | (cases h; done) | (cases h; exact .inl rfl) | (cases h; exact .inr rfl)

/-- A step is the same when renamed. -/
theorem step_re {m : Mem n α} {pc : Pc n α} (ch) : step (rM ρ (ρ m.next) m) (rPc ρ pc) ch = (step m pc ch).map (rR ρ m) := by
  have hl : ∀ a, (rM ρ (ρ m.next) m).link a = rW ρ (m.link a) := fun _ => rfl
  have hc : ∀ w : Wrap n α, (rW ρ w).content = rO ρ w.content := fun _ => rfl
  have hm : rM ρ (ρ m.next) m = rM ρ (nx ρ m m) m := by rw [nx_self]
  have same : ∀ {p1 p2 : Pc n α} {e : Event n α}, p1 = rPc ρ p2 → some (rM ρ (ρ m.next) m, p1, rV ρ e) = (some (m, p2, e)).map (rR ρ m) :=
    fun h => by rw [h, hm]; rfl
  have sil : ∀ {p1 p2 : Pc n α}, p1 = rPc ρ p2 → some (rM ρ (ρ m.next) m, p1, Event.silent) = (some (m, p2, Event.silent)).map (rR ρ m) := fun h => same (e := .silent) h
  have some_re : ∀ {m1 m2 : Mem n α} {p1 p2 : Pc n α}, m1 = rM ρ (nx ρ m m2) m2 → p1 = rPc ρ p2 →
      some (m1, p1, Event.silent) = (some (m2, p2, Event.silent)).map (rR ρ m) := fun h1 h2 => by rw [h1, h2]; rfl
  have pair : ∀ {m1 m2 : Mem n α} {p1 p2 : Pc n α × Event n α}, m1 = rM ρ (nx ρ m m2) m2 → p1 = (rPc ρ p2.1, rV ρ p2.2) →
      some (m1, p1.1, p1.2) = (some (m2, p2.1, p2.2)).map (rR ρ m) := fun h1 h2 => by rw [h1, h2]; rfl
  have hset : ∀ a x, (rM ρ (ρ m.next) m).set a (rO ρ x) = rM ρ (nx ρ m (m.set a x)) (m.set a x) := fun _ _ => rM_set
  have hown : ∀ a q, (rM ρ (ρ m.next) m).set a (.own (rK ρ q)) = rM ρ (nx ρ m (m.set a (.own q))) (m.set a (.own q)) := fun _ q => rM_set (x := .own q)
  have hl' : ∀ N (m : Mem n α) a, (rM ρ N m).link a = rW ρ (m.link a) := fun _ _ _ => rfl
  have com : ∀ {tx : Tx n α} {x nx goal}, some (committed (rM ρ (ρ m.next) m) tx x (rK ρ nx) (rG ρ goal)) = (some (committed m tx x nx goal)).map (rR ρ m) :=
    fun {_ _ _ _} => congrArg some committed_re
  cases pc with
  | idle => cases ch <;> simp only [rPc, step, Option.map_none]; exact same (p2 := .snapshot _) (e := .start _) rfl
  | crashed => cases ch <;> simp only [rPc, step, Option.map_none]
  | snapshot tx =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    rw [hl, hc]
    cases (m.link tx.node).content with
    | own q =>
      simp only [rO]
      exact ite_re (by rw [rK_missing]) (fun _ => pair hm (begin_re hi h0)) fun _ => sil rfl
    | ref => exact sil rfl
  | enter tx outer x wx =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · rw [hl]
      cases hx : m.link x with
      | mk i c =>
        cases c with
        | own r =>
          refine ite_re (by rw [rK_missing]) (fun _ => pair hm (bundled_re hi h0 (w := ⟨i, .own r⟩))) fun _ =>
            ite_re (rW_inj hi (w := ⟨i, .own r⟩)) (fun _ => some_re (hown _ _) (by rw [hown]; rfl)) fun _ => rfl
        | ref => rfl
    · exact sil giveUp_re
    · rw [hc]
      cases wx.content with
      | own q => exact sil rfl
      | ref => rfl
  | collect tx outer F =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · refine ite_re (and_congr allDone_re (rW_inj hi)) (fun _ => ?_) fun _ => rfl
      have e : (rM ρ (ρ m.next) m).set F.node (.own ((rK ρ F.new).mark true)) = rM ρ (nx ρ m (m.set F.node (.own (F.new.mark true)))) (m.set F.node (.own (F.new.mark true))) := by
        rw [rK_mark h0]; exact hown _ _
      refine some_re e ?_
      show Pc.phase3 _ _ _ = Pc.phase3 _ _ _
      congr 1
      show ({ node := F.node, sup := _, org := fun c => (F.org c).map (rW ρ), new := (rK ρ F.new).mark true, done := fun _ => false } : Frame n α) = _
      rw [rK_mark h0]
      show ({ node := F.node, sup := ((rM ρ (ρ m.next) m).set F.node (.own ((rK ρ F.new).mark true))).link F.node, org := _, new := _, done := _ } : Frame n α) = _
      rw [e]; rfl
    · exact sil giveUp_re
    · rename_i c
      refine ite_re (and_congr (by show (rK ρ F.new).kid c = true ↔ _; rw [rK_kid]) .rfl) (fun _ => ite_re (rW_opt hi) (fun _ => sil rfl) fun _ => ?_) fun _ => rfl
      have take : ∀ q : Packet n α, (if (rK ρ q).missing then Pc.enter tx (.bundle (rF ρ F) (rC ρ outer)) c (rW ρ (m.link c)) else .collect tx (rC ρ outer) ((rF ρ F).take c (rW ρ (m.link c)) (.pkt (rK ρ q))))
          = rPc ρ (if q.missing then .enter tx (.bundle F outer) c (m.link c) else .collect tx outer (F.take c (m.link c) (.pkt q))) := fun q =>
        ite_re (by rw [rK_missing]) (fun _ => rfl) fun _ => by rw [rF_take' h0]; rfl
      have take2 : ∀ q : Packet n α, (if (rK ρ q).missing then Pc.climb (.collect tx (rC ρ outer) (rF ρ F) c (rW ρ (m.link c))) [(c, rW ρ (m.link c))] else .collect tx (rC ρ outer) ((rF ρ F).take c (rW ρ (m.link c)) (.pkt (rK ρ q))))
          = rPc ρ (if q.missing then .climb (.collect tx outer F c (m.link c)) [(c, m.link c)] else .collect tx outer (F.take c (m.link c) (.pkt q))) := fun q =>
        ite_re (by rw [rK_missing]) (fun _ => rfl) fun _ => by rw [rF_take' h0]; rfl
      rw [hl, hc]
      cases (m.link c).content with
      | own q => exact sil (take q)
      | ref p keep =>
        refine ite_re .rfl (fun _ => ?_) fun _ => sil rfl
        show (match (rK ρ F.new).sub c, keep.map (rK ρ) with
          | .pkt s, _ => _
          | _, some q => _
          | _, none => _) = _
        rw [rK_sub]
        cases F.new.sub c with
        | pkt s => simp only [rS]; exact sil (take2 s)
        | no | null =>
          simp only [rS]
          cases keep with
          | none => exact sil rfl
          | some q => exact sil (take2 q)
  | phase3 tx outer F =>
    have kid : ∀ c, (rF ρ F).new.kid c = true ↔ F.new.kid c = true := fun c => by show (rK ρ F.new).kid c = true ↔ _; rw [rK_kid]
    have nul : ∀ c, (rF ρ F).new.sub c = .null ↔ F.new.sub c = .null := fun c => by show (rK ρ F.new).sub c = .null ↔ _; rw [rK_sub]; exact rS_null
    cases ch <;> simp only [rPc, step, Option.map_none]
    · refine ite_re (and_congr allDone_re (and_congr (rW_inj hi) ?_)) (fun _ => ?_) fun _ => rfl
      · show ((rK ρ F.new).mark false).gate F.node = true ↔ _
        rw [rK_mark h0, gate_re]
      · show some ((rM ρ (ρ m.next) m).set F.node (.own ((rK ρ F.new).mark false)), (bundled tx (rC ρ outer) F.node (((rM ρ (ρ m.next) m).set F.node (.own ((rK ρ F.new).mark false))).link F.node) ((rK ρ F.new).mark false)).1,
          (bundled tx (rC ρ outer) F.node (((rM ρ (ρ m.next) m).set F.node (.own ((rK ρ F.new).mark false))).link F.node) ((rK ρ F.new).mark false)).2) = _
        rw [rK_mark h0, hown]; exact pair rfl (bundled_re hi h0)
    · exact sil giveUp_re
    · rename_i c
      refine ite_re (and_congr (kid c) (and_congr .rfl (rW_opt hi))) (fun _ => some_re ?_ rfl) fun _ => rfl
      rw [← hset]; congr 1
      exact ite_re (f := rO ρ) (nul c) (fun _ => rfl) fun _ => rfl
    · rename_i c
      exact ite_re (and_congr (kid c) (and_congr .rfl (and_congr (rW_opt hi) (nul c)))) (fun _ => sil rfl) fun _ => rfl
    · exact sil rfl
    · refine ite_re (and_congr allDone_re (and_congr (rW_inj hi) (and_congr (by rw [inner_re]) (by show (rK ρ F.new).partial = true ↔ _; rw [rK_partial])))) (fun _ => ?_) fun _ => rfl
      show some ((rM ρ (ρ m.next) m).set F.node (.own (rK ρ F.new)), (bundled tx (rC ρ outer) F.node (((rM ρ (ρ m.next) m).set F.node (.own (rK ρ F.new))).link F.node) (rK ρ F.new)).1,
          (bundled tx (rC ρ outer) F.node (((rM ρ (ρ m.next) m).set F.node (.own (rK ρ F.new))).link F.node) (rK ρ F.new)).2) = _
      rw [hown]; exact pair rfl (bundled_re hi h0)
  | disturbed tx F outer =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    exact ite_re (rW_inj hi) (fun _ => sil rfl) fun _ => sil giveUp_re
  | release tx old new path c keep ops =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · rw [rK_slot, hl, hc]
      cases old.slot path c with
      | pkt s => simp only [rS]; rw [rO_inside hi]; exact ite_re .rfl (fun _ => sil rfl) fun _ => sil rfl
      | no | null => simp only [rS]; rw [rO_left hi]; exact ite_re .rfl (fun _ => sil (edit_re hi h0).symm) fun _ => sil rfl
    · exact sil rfl
  | unload tx old u =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · exact ite_re (rW_inj hi) (fun _ => some_re (hset _ (.ref u.p (some u.keep))) (edit_re hi h0).symm) fun _ => sil rfl
    · exact sil rfl
  | gather tx j =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · rw [show (rJ ρ j).old.slot (rJ ρ j).path (rJ ρ j).c = rS ρ (j.old.slot j.path j.c) from rK_slot, show (rJ ρ j).c = j.c from rfl, hl, hc]
      have tl : (match rO ρ (m.link j.c).content with
          | .own q => some (rM ρ (ρ m.next) m, gathered tx (rJ ρ j) (rW ρ (m.link j.c)) q, Event.silent)
          | .ref p keep => if p = dest tx.node (rJ ρ j).path then
              match keep with
              | some q => some (rM ρ (ρ m.next) m, if q.missing then Pc.climb (.online tx (rJ ρ j)) [(j.c, rW ρ (m.link j.c))] else gathered tx (rJ ρ j) (rW ρ (m.link j.c)) q, Event.silent)
              | none => some (rM ρ (ρ m.next) m, .idle, Event.silent)
              else some (rM ρ (ρ m.next) m, .climb (.online tx (rJ ρ j)) [(j.c, rW ρ (m.link j.c))], Event.silent)) =
          (match (m.link j.c).content with
          | .own q => some (m, gathered tx j (m.link j.c) q, Event.silent)
          | .ref p keep => if p = dest tx.node j.path then
              match keep with
              | some q => some (m, if q.missing then Pc.climb (.online tx j) [(j.c, m.link j.c)] else gathered tx j (m.link j.c) q, Event.silent)
              | none => some (m, .idle, Event.silent)
              else some (m, .climb (.online tx j) [(j.c, m.link j.c)], Event.silent)).map (rR ρ m) := by
        cases (m.link j.c).content with
        | own q => exact sil gathered_re
        | ref p keep =>
          refine ite_re .rfl (fun _ => ?_) fun _ => sil rfl
          cases keep with
          | none => exact sil rfl
          | some q => exact sil (ite_re (c := q.missing = true) (by rw [rK_missing]) (fun _ => rfl) fun _ => gathered_re)
      cases j.old.slot j.path j.c with
      | pkt s => simp only [rS]; exact sil (edit_re hi h0).symm
      | no | null =>
        simp only [rS]
        refine Eq.trans ?_ (tl.trans ?_)
        · cases (m.link j.c).content <;> rfl
        · cases (m.link j.c).content <;> rfl
    · exact sil rfl
    · exact sil (edit_re hi h0).symm
  | attach tx j w q =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · refine ite_re (rW_inj hi) (fun _ => ?_) fun _ => sil rfl
      have e : (rK ρ j.new).edit (fun r => some (r.set j.c (.pkt (rK ρ q)))) j.path = (j.new.edit (fun r => some (r.set j.c (.pkt q))) j.path).map (rK ρ) :=
        rK_edit h0 fun r => congrArg some (by rw [← rK_set h0]; simp only [rS])
      show (match (rK ρ j.new).edit (fun r => some (r.set j.c (.pkt (rK ρ q)))) j.path with
        | some new => some ((rM ρ (ρ m.next) m).set j.c (.ref (dest tx.node j.path) (some (rK ρ q))), edit tx (rK ρ j.old) new j.ops, Event.silent)
        | none => some (rM ρ (ρ m.next) m, .crashed, Event.silent)) = _
      rw [e]
      cases j.new.edit (fun r => some (r.set j.c (.pkt q))) j.path with
      | none => exact sil rfl
      | some r => exact some_re (hset _ (.ref _ (some q))) (edit_re hi h0).symm
    · exact sil rfl
  | commit tx old nx goal =>
    cases tx with
    | single x f =>
      cases ch <;> simp only [rPc, step, Option.map_none]
      · rw [hl, hc]
        cases (m.link _).content with
        | own q =>
          simp only [rO, rK_val]
          exact ite_re .rfl (fun _ => by rw [rK_setVal h0, hown]; rfl) fun _ => sil rfl
        | ref => exact sil rfl
      · exact sil rfl
    | tree x f ops =>
      have hok : step (rM ρ (ρ m.next) m) (rPc ρ (.commit (.tree x f ops) old nx goal)) .ok = (step m (.commit (.tree x f ops) old nx goal) .ok).map (rR ρ m) := by
        simp only [rPc, step]
        rw [hl, hc]
        cases (m.link _).content with
        | own q => exact ite_re (rK_inj hi) (fun _ => com) fun _ => sil rfl
        | ref => exact sil rfl
      cases ch with
      | ok => exact hok
      | fail => cases goal <;> exact sil rfl
      | collide => cases goal <;> first | rfl | exact sil (edit_re hi h0).symm
      | _ => cases goal <;> rfl
  | climb why path =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · cases path with
      | nil => rfl
      | cons x rest =>
        obtain ⟨a, i, c⟩ := x
        cases c with
        | own => rfl
        | ref p keep =>
          simp only [List.map_cons, rP, rW, rO, hl]
          cases hw : m.link p with
          | mk j c2 => cases c2 <;> exact sil rfl
    · exact sil again_re
  | check why up es todo =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · cases todo with
      | nil => rfl
      | cons x rest =>
        obtain ⟨a, wa⟩ := x
        refine ite_re (rW_inj hi) (fun _ => ?_) fun _ => sil again_re
        have hes : es.map (rE ρ) ++ [(⟨up.node, rW ρ up.wrap, (rK ρ up.pkt).renewed⟩ : Entry n α)] = (es ++ [(⟨up.node, up.wrap, up.pkt.renewed⟩ : Entry n α)]).map (rE ρ) := by
          rw [List.map_append, rK_renewed h0]; rfl
        have key : ∀ q : Packet n α, (if rest.map (rP ρ) ≠ [] then some (rM ρ (ρ m.next) m, Pc.check (rY ρ why) (rL ρ ⟨a, wa, q⟩) (es.map (rE ρ) ++ [⟨up.node, rW ρ up.wrap, (rK ρ up.pkt).renewed⟩]) (rest.map (rP ρ)), Event.silent)
            else some (rM ρ (ρ m.next) m, (arrive (rY ρ why) (es.map (rE ρ) ++ [⟨up.node, rW ρ up.wrap, (rK ρ up.pkt).renewed⟩]) (rL ρ ⟨a, wa, q⟩)).1, (arrive (rY ρ why) (es.map (rE ρ) ++ [⟨up.node, rW ρ up.wrap, (rK ρ up.pkt).renewed⟩]) (rL ρ ⟨a, wa, q⟩)).2))
            = Option.map (rR ρ m) (if rest ≠ [] then some (m, Pc.check why ⟨a, wa, q⟩ (es ++ [⟨up.node, up.wrap, up.pkt.renewed⟩]) rest, Event.silent)
            else some (m, (arrive why (es ++ [⟨up.node, up.wrap, up.pkt.renewed⟩]) ⟨a, wa, q⟩).1, (arrive why (es ++ [⟨up.node, up.wrap, up.pkt.renewed⟩]) ⟨a, wa, q⟩).2)) := fun q => by
          rw [hes]
          exact ite_re (not_congr List.map_eq_nil_iff) (fun _ => sil rfl) fun _ => pair hm (arrive_re hi h0)
        show (match (rK ρ up.pkt).sub a, rO ρ wa.content with
          | .pkt s, _ => _
          | _, .ref _ (some k) => _
          | _, _ => _) = _
        rw [rK_sub]
        cases up.pkt.sub a with
        | pkt s => simp only [rS]; exact key s
        | no | null =>
          simp only [rS]
          cases wa.content with
          | own => exact sil rfl
          | ref p o =>
            cases o with
            | none => exact sil rfl
            | some q => exact key q
    · exact sil again_re
  | unbundle why es me =>
    cases ch <;> simp only [rPc, step, Option.map_none]
    · cases es with
      | cons e es =>
        refine ite_re (rW_inj hi) (fun _ => ?_) fun _ => rfl
        have h1 : (rY ρ why).follow (rE ρ e) (((rM ρ (ρ m.next) m).set e.node (.own (rK ρ e.new))).link e.node) = (why.follow e ((m.set e.node (.own e.new)).link e.node)).map (rY ρ) := by
          rw [hown]; exact follow_re hi
        show (match (rY ρ why).follow (rE ρ e) (((rM ρ (ρ m.next) m).set e.node (.own (rK ρ e.new))).link e.node) with
          | some why => some ((rM ρ (ρ m.next) m).set e.node (.own (rK ρ e.new)), Pc.unbundle why (es.map (rE ρ)) (rL ρ me), Event.silent)
          | none => some ((rM ρ (ρ m.next) m).set e.node (.own (rK ρ e.new)), (rY ρ why).again, Event.silent)) = _
        rw [h1, hown]
        cases why.follow e ((m.set e.node (.own e.new)).link e.node) with
        | some why => rfl
        | none => exact some_re rfl again_re
      | nil =>
        refine ite_re (rW_inj hi) (fun _ => ?_) fun _ => rfl
        have hme : (rM ρ (ρ m.next) m).set (rL ρ me).node (.own (rL ρ me).pkt) = rM ρ (nx ρ m (m.set me.node (.own me.pkt))) (m.set me.node (.own me.pkt)) := hown _ _
        cases why with
        | snapshot => rfl
        | promote => exact some_re hme rfl
        | commit tx old nx goal =>
          cases tx
          · exact com
          · exact some_re hme rfl
        | collect tx outer F c w =>
          refine some_re hme ?_
          rw [hme]
          refine ite_re (by show (rK ρ me.pkt).missing = true ↔ _; rw [rK_missing]) (fun _ => rfl) fun _ => ?_
          show Pc.collect tx (rC ρ outer) ((rF ρ F).take c (rW ρ _) (.pkt (rK ρ me.pkt))) = _
          rw [rF_take' h0]; rfl
        | online tx j =>
          refine some_re hme ?_
          rw [hme]; exact gathered_re
    · cases why <;> cases es <;> first | exact sil again_re | exact sil rfl
    · cases why with
      | collect tx outer F c w =>
        refine ite_re (by rw [show (rW ρ w).content = rO ρ w.content from rfl, rO_parent]; exact .rfl) (fun _ => sil ?_) fun _ => rfl
        rw [rF_takeN h0]; rfl
      | _ => rfl
end

/-! ## The numbers, and the step that it chooses -/

theorem depth_rC {outer : Caller n α} : depth (rC ρ outer) = depth outer := by
  induction outer with
  | bundle F o ih => exact congrArg (· + 1) ih
  | _ => rfl
theorem depth_rPc {pc : Pc n α} : Pc.depth (rPc ρ pc) = Pc.depth pc := by
  cases pc with
  | enter | collect | phase3 | disturbed => simp only [rPc, Pc.depth, depth_rC]
  | climb why | check why | unbundle why => cases why <;> simp only [rPc, rY, Pc.depth, depth_rC]
  | _ => rfl
theorem upd_re {ser : Fin n → Nat} {a v} : upd (fun a => σ (ser a)) a (σ v) = fun b => σ (upd ser a v b) := by
  funext b; unfold upd; split <;> rfl
theorem tag_re (hi : Function.Injective σ) {L : Live n α} {a} : (rLive ρ σ L).tag a = L.tag a := by
  unfold Live.tag; exact decide_eq_decide.mpr ⟨fun h => hi h, fun h => congrArg σ h⟩
theorem holds_re {q : Packet n α} {c} : holds (rK ρ q) c = holds q c := by unfold holds; rw [rK_sub]; cases q.sub c <;> rfl
theorem hit_re {tag : Fin n → Bool} {c} : ∀ {es : List (Entry n α)} {b}, hit tag c (es.map (rE ρ)) b = hit tag c es b
  | [], _ => rfl
  | [e], b => by
    show (if holds (rK ρ e.new) c then _ else _) = if holds e.new c then _ else _
    rw [holds_re]; rfl
  | e :: e' :: es, b => by
    show hit tag c ((e' :: es).map (rE ρ)) (if holds (rK ρ e.new) e'.node then _ else _) = hit tag c (e' :: es) (if holds e.new e'.node then _ else _)
    rw [holds_re]; exact hit_re
theorem renumber_re {ser : Fin n → Nat} {top} : ∀ {es : List (Entry n α)}, renumber (fun a => σ (ser a)) (σ top) (es.map (rE ρ)) = (renumber ser top es).map σ
  | [] => rfl
  | [_] => rfl
  | e :: e' :: es => by
    show (if holds (rK ρ e.new) e'.node then σ top else σ (ser e'.node)) :: renumber _ _ ((e' :: es).map (rE ρ)) = _
    rw [renumber_re, holds_re]
    simp only [renumber, List.map_cons]
    split <;> rfl
theorem collided_re (hi : Function.Injective σ) {L : Live n α} {why es} : collided (rLive ρ σ L) (rY ρ why) (es.map (rE ρ)) = collided L why es := by
  have h1 : (rLive ρ σ L).tag = L.tag := funext fun _ => tag_re hi
  cases why with
  | collect tx outer F c w =>
    show ((rO ρ w.content).parent ≠ some F.node && hit (rLive ρ σ L).tag c (es.map (rE ρ)) false) = (_ && hit L.tag c es false)
    rw [hit_re, h1, rO_parent]
  | online tx j =>
    show ((rO ρ (L.mem.link j.c).content).parent ≠ some (dest tx.node j.path) && hit (rLive ρ σ L).tag j.c (es.map (rE ρ)) false) = (_ && hit L.tag j.c es false)
    rw [hit_re, h1, rO_parent]
  | _ => rfl
theorem headD_re (h0 : σ 0 = 0) {l : List Nat} : (l.map σ).headD 0 = σ (l.headD 0) := by cases l <;> first | exact h0.symm | rfl
theorem isMine_re {m : Mem n α} {N tx j} : isMine (rM ρ N m) tx (rJ ρ j) = isMine m tx j := by
  show ((rO ρ (m.link j.c).content).parent.isSome && (((rK ρ j.new).find j.c tx.node).isSome || ((rK ρ j.old).find j.c tx.node).isSome)) = _
  rw [rO_parent, find_re, find_re]; rfl
theorem rLive_ext {L M : Live n α} (h1 : L.mem = M.mem) (h2 : L.ser = M.ser) (h3 : L.fresh = M.fresh) (h4 : L.toTh = M.toTh) : L = M := by
  obtain ⟨⟨a, b, c⟩, d⟩ := L; obtain ⟨⟨a', b', c'⟩, d'⟩ := M
  cases h1; cases h2; cases h3; cases h4; rfl

/-- `news` and `col` after `tick`. -/
def newsAt (L : Live n α) (pc' : Pc n α) : List Nat := match L.pc, pc' with
  | .check .., .unbundle _ (e :: es) _ => L.ser e.node :: renumber L.ser (L.ser e.node) (e :: es)
  | _, _ => L.news
def colAt (L : Live n α) (pc' : Pc n α) : Bool := match L.pc, pc' with
  | .check .., .unbundle why (e :: es) _ => collided L why (e :: es)
  | .unbundle .., _ => L.col
  | _, _ => false
/-- The first half of `tick`. -/
def mid (L : Live n α) (m' : Mem n α) (pc' : Pc n α) : Live n α :=
  { L with mem := m', pc := pc', marks := L.marks.drop (L.marks.length - Pc.depth pc'), news := newsAt L pc', col := colAt L pc' }
/-- The second half of `tick`. -/
def fin (L : Live n α) (ch : Choice n α) (pc' : Pc n α) (L' : Live n α) : Live n α :=
  match L.pc, ch with
  | .enter _ _ x _, _ => if Pc.depth L.pc < Pc.depth pc' then
      { L' with ser := if L'.mem.next = L.mem.next then L.ser else upd L.ser x L.me, marks := L.moved :: L.marks, passes := L.passes + 1 } else L'
  | .collect _ _ F, .ok => { L' with ser := upd L.ser F.node L.me }
  | .phase3 .., .child c => { L' with ser := upd L.ser c L.me }
  | .phase3 .., .other => { L' with marks := L.moved :: L.marks.tail, passes := L.passes + 1 }
  | .phase3 _ .snapshot _, .ok => { L' with me := L.fresh, fresh := L.fresh + 1 }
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
    | _ => if L'.mem.next = L.mem.next then L' else { L' with ser := upd L.ser tx.node L.me }
  | .unload _ _ u, .ok => if L'.mem.next = L.mem.next then L' else { L' with ser := upd L.ser u.c L.fresh, fresh := L.fresh + 1 }
  | .attach _ j _ _, .ok => if L'.mem.next = L.mem.next then L' else { L' with ser := upd L.ser j.c L.me }
  | .snapshot _, _ => { L' with me := L.fresh, fresh := L.fresh + 1, moved := 0, marks := [] }
  | _, _ => L'
theorem tick_eq {L : Live n α} {ch m' pc'} : tick L ch m' pc' = fin L ch pc' (mid L m' pc') := by
  have h : (match L.pc, pc' with
      | .check .., .unbundle why (e :: es) _ =>
          ({ L with mem := m', pc := pc', marks := L.marks.drop (L.marks.length - Pc.depth pc'), col := collided L why (e :: es),
                    news := L.ser e.node :: renumber L.ser (L.ser e.node) (e :: es) } : Live n α)
      | _, _ => { L with mem := m', pc := pc', marks := L.marks.drop (L.marks.length - Pc.depth pc'),
                         col := (match L.pc with | .unbundle .. => L.col | _ => false) }) = mid L m' pc' := by
    unfold mid newsAt colAt
    cases L.pc <;> first | rfl | (cases pc' <;> first | rfl | (rename_i es _; cases es <;> rfl))
  rw [← h]; unfold fin tick; dsimp only
  cases L.pc <;> first | rfl | (cases pc' <;> first | rfl | (cases ch <;> rfl) | (rename_i es _; cases es <;> first | rfl | (cases ch <;> rfl)))

theorem newsAt_re {L : Live n α} {pc'} : newsAt (rLive ρ σ L) (rPc ρ pc') = (newsAt L pc').map σ := by
  show (match rPc ρ L.pc, rPc ρ pc' with
    | .check .., .unbundle _ (e :: es) _ => σ (L.ser e.node) :: renumber (fun a => σ (L.ser a)) (σ (L.ser e.node)) (e :: es)
    | _, _ => L.news.map σ) = _
  unfold newsAt
  cases L.pc <;> first | rfl | skip
  cases pc' <;> first | rfl | skip
  rename_i es _
  cases es with
  | nil => rfl
  | cons e es => exact congrArg (σ (L.ser e.node) :: ·) (renumber_re (es := e :: es))
theorem colAt_re (hi : Function.Injective σ) {L : Live n α} {pc'} : colAt (rLive ρ σ L) (rPc ρ pc') = colAt L pc' := by
  show (match rPc ρ L.pc, rPc ρ pc' with
    | .check .., .unbundle why (e :: es) _ => collided (rLive ρ σ L) why (e :: es)
    | .unbundle .., _ => L.col
    | _, _ => false) = _
  unfold colAt
  cases L.pc <;> first | rfl | skip
  cases pc' <;> first | rfl | skip
  rename_i es _
  cases es with
  | nil => rfl
  | cons e es => exact collided_re hi (es := e :: es)
theorem mid_re (hi : Function.Injective σ) {L : Live n α} {m' pc'} : mid (rLive ρ σ L) (rM ρ (ρ m'.next) m') (rPc ρ pc') = rLive ρ σ (mid L m' pc') := by
  refine rLive_ext rfl rfl rfl ?_
  show ({ pc := _, me := _, news := newsAt (rLive ρ σ L) (rPc ρ pc'), col := colAt (rLive ρ σ L) (rPc ρ pc'), moved := _, marks := L.marks.drop (L.marks.length - Pc.depth (rPc ρ pc')), passes := _ } : Th n α) = _
  rw [newsAt_re, colAt_re hi, depth_rPc]; rfl

theorem fin_re (hr : Function.Injective ρ) (h0 : σ 0 = 0) {L M : Live n α} (hs : σ (L.fresh + 1) = σ L.fresh + 1) {ch pc'} :
    fin (rLive ρ σ L) ch (rPc ρ pc') (rLive ρ σ M) = rLive ρ σ (fin L ch pc' M) := by
  have hf : (rLive ρ σ L).fresh + 1 = σ (L.fresh + 1) := hs.symm
  have hu : ∀ a v, upd (rLive ρ σ L).ser a (σ v) = fun b => σ (upd L.ser a v b) := fun _ _ => upd_re
  have hn : (rLive ρ σ L).news.headD 0 = σ (L.news.headD 0) := headD_re h0
  have ht : (rLive ρ σ L).news.tail = L.news.tail.map σ := List.map_tail.symm
  have hp : (rLive ρ σ L).pc = rPc ρ L.pc := rfl
  have hx : (rLive ρ σ M).mem.next = (rLive ρ σ L).mem.next ↔ M.mem.next = L.mem.next := ⟨fun h => hr h, fun h => congrArg ρ h⟩
  unfold fin
  rw [hp]
  cases hpc : L.pc with
  | enter tx outer x w =>
    have e1 : Pc.depth (.enter tx (rC ρ outer) x (rW ρ w)) = Pc.depth (.enter tx outer x w) := depth_rPc (ρ := ρ) (pc := .enter tx outer x w)
    refine ite_re (f := rLive ρ σ) (c := Pc.depth (.enter tx outer x w) < Pc.depth pc') ?_
      (fun _ => rLive_ext rfl (ite_re (f := fun (s : Fin n → Nat) b => σ (s b)) hx (fun _ => rfl) fun _ => hu _ _) rfl rfl) fun _ => rfl
    show Pc.depth (.enter tx (rC ρ outer) x (rW ρ w)) < Pc.depth (rPc ρ pc') ↔ _
    rw [depth_rPc, e1]
  | collect tx outer F => cases ch <;> first | rfl | exact rLive_ext rfl (hu _ _) rfl rfl
  | phase3 tx outer F => cases outer <;> cases ch <;> first | rfl | exact rLive_ext rfl (hu _ _) rfl rfl | exact rLive_ext rfl rfl hf rfl
  | unbundle why es me =>
    cases es with
    | cons e es =>
      cases ch <;> first | rfl | skip
      dsimp only [rPc, List.map_cons]
      rw [hn, ht]; exact rLive_ext rfl (hu _ _) rfl rfl
    | nil =>
      cases why with
      | collect tx outer F c w =>
        cases ch <;> first | rfl | skip
        exact ite_re (f := rLive ρ σ) (by show ((rO ρ w.content).parent ≠ some F.node) ↔ _; rw [rO_parent]) (fun _ => rLive_ext rfl (hu _ _) hf rfl) fun _ => rLive_ext rfl (hu _ _) hf rfl
      | commit tx => cases tx <;> cases ch <;> first | rfl | exact rLive_ext rfl (hu _ _) rfl rfl | exact rLive_ext rfl (hu _ _) hf rfl
      | _ => cases ch <;> first | rfl | exact rLive_ext rfl (hu _ _) hf rfl
  | commit tx old nx goal =>
    cases ch <;> first | rfl | skip
    cases pc' <;> first | rfl | exact ite_re (f := rLive ρ σ) hx (fun _ => rfl) fun _ => rLive_ext rfl (hu _ _) rfl rfl
  | unload tx old u => cases ch <;> first | rfl | exact ite_re (f := rLive ρ σ) hx (fun _ => rfl) fun _ => rLive_ext rfl (hu _ _) hf rfl
  | attach tx j w q => cases ch <;> first | rfl | exact ite_re (f := rLive ρ σ) hx (fun _ => rfl) fun _ => rLive_ext rfl (hu _ _) rfl rfl
  | snapshot tx => exact rLive_ext rfl rfl hf rfl
  | _ => rfl
theorem tick_re (hr : Function.Injective ρ) (hi : Function.Injective σ) (h0 : σ 0 = 0) {L : Live n α} (hs : σ (L.fresh + 1) = σ L.fresh + 1) {ch m' pc'} :
    tick (rLive ρ σ L) ch (rM ρ (ρ m'.next) m') (rPc ρ pc') = rLive ρ σ (tick L ch m' pc') := by
  rw [tick_eq, tick_eq, mid_re hi, fin_re hr h0 hs]
theorem choose_re (h1 : Function.Injective ρ) (h2 : Function.Injective σ) (h0 : ρ 0 = 0) {L : Live n α} : choose ord (rLive ρ σ L) = choose ord L := by
  have ht : ∀ a, (rLive ρ σ L).tag a = L.tag a := fun _ => tag_re h2
  have hp : (rLive ρ σ L).pc = rPc ρ L.pc := rfl
  have hl : ∀ a, (rLive ρ σ L).mem.link a = rW ρ (L.mem.link a) := fun _ => rfl
  unfold choose
  rw [hp]
  cases hpc : L.pc with
  | enter tx outer x w => dsimp only [rPc]; rw [ht]
  | collect tx outer F =>
    dsimp only [rPc]; rw [next_re]
    split
    · rfl
    · exact ite_re (f := id) (rW_inj h1) (fun _ => rfl) fun _ => rfl
  | phase3 tx outer F =>
    dsimp only [rPc]; rw [next_re, inner_re]
    refine ite_re (f := id) .rfl (fun _ => rfl) fun _ => ?_
    split
    · rename_i c _
      refine ite_re (f := id) (rW_opt h1) (fun _ => ?_) fun _ => ?_
      · rw [ht]; exact ite_re (f := id) (and_congr (by show (rK ρ F.new).sub c = .null ↔ _; rw [rK_sub]; exact rS_null) .rfl) (fun _ => rfl) fun _ => rfl
      · rw [ht]; exact ite_re (f := id) (and_congr .rfl (rW_inj h1)) (fun _ => rfl) fun _ => rfl
    · show (if (outer.inner && (rK ρ F.new).partial) = true then _ else if ((rK ρ F.new).mark false).gate F.node = true then _ else _) = _
      rw [rK_partial, rK_mark h0, gate_re]; rfl
  | commit tx old nx goal =>
    cases goal with
    | online j =>
      show (if isMine (rM ρ _ L.mem) tx (rJ ρ j) = true then _ else _) = _
      rw [isMine_re]
    | _ => rfl
  | _ => rfl

/-- A step of the loop is the same when renamed. -/
theorem loop_re (h1 : Function.Injective ρ) (h10 : ρ 0 = 0) (h2 : Function.Injective σ) (h0 : σ 0 = 0) {L : Live n α} (h3 : ρ (L.mem.next + 1) = ρ L.mem.next + 1)
    (h4 : σ (L.fresh + 1) = σ L.fresh + 1) {tx : Tx n α} :
    loop ord tx (rLive ρ σ L) = (loop ord tx L).map fun r => (rLive ρ σ r.1, rV ρ r.2) := by
  have hp : (rLive ρ σ L).pc = rPc ρ L.pc := rfl
  have nxt : ∀ {pc' ch m' e}, step L.mem L.pc ch = some (m', pc', e) → nx ρ L.mem m' = ρ m'.next := fun {pc' ch m' e} h => by
    have h5 : m'.next = L.mem.next ∨ m'.next = L.mem.next + 1 := step_one h
    unfold nx
    rcases h5 with h5 | h5
    · rw [ite_eq_left h5, h5]
    · rw [ite_eq_right (by omega), h5, h3]
  have st : ∀ ch, step (rLive ρ σ L).mem (rPc ρ L.pc) ch = (step L.mem L.pc ch).map (rR ρ L.mem) := fun ch => step_re h1 h10 ch
  by_cases hz : L.pc = .idle
  · unfold loop
    rw [hp, hz]
    show some (tick (rLive ρ σ L) (.start tx) (rM ρ _ L.mem) (rPc ρ (.snapshot tx)), Event.start tx) = _
    rw [tick_re h1 h2 h0 h4]; rfl
  · have ne' : (rLive ρ σ L).pc ≠ .idle := by
      rw [hp]; intro e; cases h : L.pc <;> rw [h] at e hz <;> first | exact hz rfl | cases e
    have lp : ∀ {M : Live n α}, M.pc ≠ .idle → loop ord tx M = match step M.mem M.pc (choose ord M) with
        | some (m', pc', e) => some (tick M (choose ord M) m' pc', e)
        | none => (step M.mem M.pc .fail).map fun (m', pc', e) => (tick M .fail m' pc', e) := fun {M} h => by
      unfold loop next; split
      · rename_i h'; exact absurd h' h
      · split
        · rename_i h'; exact absurd h' h
        · rfl
    rw [lp hz, lp ne', choose_re h1 h2 h10, hp, st, st]
    cases h5 : step L.mem L.pc (choose ord L) with
    | some r => simp only [Option.map_some, rR]; rw [nxt h5, tick_re h1 h2 h0 h4]
    | none =>
      simp only [Option.map_none]
      cases h6 : step L.mem L.pc .fail with
      | some r => simp only [Option.map_some, rR]; rw [nxt h6, tick_re h1 h2 h0 h4]
      | none => rfl
end
end KameLive
