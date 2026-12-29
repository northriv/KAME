import KameLive.Near
/-!
Proof (27): even if the other threads go on, `t` makes the same steps as if it were alone.  No need to read this; Lean
checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {t : Fin k} {w : World n α}

/-! ## Choosing the numbers again -/

/-- `ρ` before `a`, and `b`, `b + 1`, … from there on. -/
def ext (ρ : Nat → Nat) (a b : Nat) (i : Nat) : Nat := if i < a then ρ i else b + (i - a)

section
variable {ρ : Nat → Nat} {a b : Nat}
theorem ext_lt {i} (h : i < a) : ext ρ a b i = ρ i := ite_eq_left h
theorem ext_ge {i} (h : a ≤ i) : ext ρ a b i = b + (i - a) := ite_eq_right (by omega)
theorem ext_inj (h1 : Function.Injective ρ) (h2 : ∀ i, i < a → ρ i < b) : Function.Injective (ext ρ a b) := by
  intro i j h
  by_cases hi : i < a <;> by_cases hj : j < a
  · rw [ext_lt hi, ext_lt hj] at h; exact h1 h
  · rw [ext_lt hi, ext_ge (by omega)] at h; have := h2 _ hi; omega
  · rw [ext_ge (by omega), ext_lt hj] at h; have := h2 _ hj; omega
  · rw [ext_ge (by omega), ext_ge (by omega)] at h; omega
theorem ext_self : ext ρ a b a = b := by rw [ext_ge (Nat.le_refl _)]; omega
theorem ext_succ : ext ρ a b (a + 1) = ext ρ a b a + 1 := by rw [ext_ge (by omega), ext_ge (by omega)]; omega
theorem ext_mono (h2 : ∀ i, i < a → ρ i < b) {i j} (h : i < j) (hj : a ≤ j) : ext ρ a b i < ext ρ a b j := by
  rw [ext_ge hj]
  by_cases hi : i < a
  · rw [ext_lt hi]; have := h2 _ hi; omega
  · rw [ext_ge (by omega)]; omega
end

/-! ## All numbers in use are old

Two renamings that agree below `mem.next` have the same result.  This is how it is said here, instead of listing the
numbers. -/

/-- A renaming: different numbers stay different, and 0 (no stamp) stays 0. -/
structure Map (ρ : Nat → Nat) : Prop where
  inj : Function.Injective ρ
  zero : ρ 0 = 0
/-- All numbers in `m` are below `N`. -/
def OldM (N : Nat) (m : Mem n α) : Prop := ∀ ρ ρ', Map ρ → Map ρ' → (∀ i, i < N → ρ i = ρ' i) → ∀ a, rW ρ (m.link a) = rW ρ' (m.link a)
/-- All numbers in `pc` are below `N`. -/
def OldP (N : Nat) (pc : Pc n α) : Prop := ∀ ρ ρ', Map ρ → Map ρ' → (∀ i, i < N → ρ i = ρ' i) → rPc ρ pc = rPc ρ' pc

theorem OldP.mono {N N'} {pc : Pc n α} (h : OldP N pc) (hN : N ≤ N') : OldP N' pc := fun ρ ρ' h1 h2 h3 => h ρ ρ' h1 h2 fun i hi => h3 i (by omega)

/-- A step that uses no new number does not depend on which one is next. -/
theorem step_still {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) (hn : m'.next = m.next) (N : Nat) :
    step { m with next := N } pc ch = some ({ m' with next := N }, pc', e) := by
  have key : m' = m := by
    have hc : ∀ {tx : Tx n α} {x next goal}, some (committed m tx x next goal) = some (m', pc', e) → m' = m := fun {tx x next goal} h => by
      cases goal <;> cases h <;> exact absurd hn (Nat.succ_ne_self _)
    revert h
    cases pc with
    | commit tx old nx goal =>
      cases tx <;> cases ch <;> cases goal <;> simp only [step] <;> (repeat' split) <;> intro h <;>
        first | exact hc h | (cases h; done) | (cases h; rfl) | (cases h; exact absurd hn (Nat.succ_ne_self _))
    | _ =>
    cases ch <;> simp only [step] <;> (repeat' split) <;> intro h <;>
      first | exact hc h | (cases h; done) | (cases h; rfl) | (cases h; exact absurd hn (Nat.succ_ne_self _))
  subst key
  have hc : ∀ {tx : Tx n α} {x next goal}, some (committed m' tx x next goal) = some (m', pc', e) → False := fun {tx x next goal} h => by
    cases goal <;> exact absurd (congrArg (fun r => r.1.next) (Option.some.inj h)) (Nat.succ_ne_self _)
  have hs : ∀ {a x} {p : Pc n α × Event n α}, some (m'.set a x, p) = some (m', pc', e) → False := fun {a x p} h =>
    absurd (congrArg (fun r => r.1.next) (Option.some.inj h)) (Nat.succ_ne_self _)
  revert h
  cases pc with
  | commit tx old nx goal =>
    cases tx <;> cases ch <;> cases goal <;> simp only [step] <;> (repeat' split) <;> intro h <;>
      first | exact (hc h).elim | (cases h; done) | exact (hs h).elim | (cases h; rfl)
  | _ =>
  cases ch <;> simp only [step] <;> (repeat' split) <;> intro h <;>
    first | exact (hc h).elim | (cases h; done) | exact (hs h).elim | (cases h; rfl)

theorem old_step {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) (h1 : OldM m.next m) (h2 : OldP m.next pc) :
    OldM m'.next m' ∧ OldP m'.next pc' := by
  have key : ∀ ρ ρ', Map ρ → Map ρ' → (∀ i, i < m'.next → ρ i = ρ' i) → (∀ a, rW ρ (m'.link a) = rW ρ' (m'.link a)) ∧ rPc ρ pc' = rPc ρ' pc' := by
    intro ρ ρ' i1 i2 hr
    have hle := step_one h
    have hr' : ∀ i, i < m.next → ρ i = ρ' i := fun i hi => hr i (by omega)
    have e1 : step (rM ρ (ρ m.next) m) (rPc ρ pc) ch = some (rR ρ m (m', pc', e)) := by rw [step_re i1.inj i1.zero, h]; rfl
    have e2 : step (rM ρ' (ρ' m.next) m) (rPc ρ' pc) ch = some (rR ρ' m (m', pc', e)) := by rw [step_re i2.inj i2.zero, h]; rfl
    have em : ∀ N, rM ρ N m = rM ρ' N m := fun N => by unfold rM; rw [funext fun a => h1 ρ ρ' i1 i2 hr' a]
    rw [← h2 ρ ρ' i1 i2 hr', ← em] at e2
    have fin : ∀ {N N'}, rM ρ N m' = rM ρ' N' m' → ∀ a, rW ρ (m'.link a) = rW ρ' (m'.link a) := fun h a => congrFun (congrArg Mem.link h) a
    rcases hle with hn | hn
    · have e3 := step_still e1 (show nx ρ m m' = ρ m.next from ite_eq_left hn) (ρ' m.next)
      rw [show ({ rM ρ (ρ m.next) m with next := ρ' m.next } : Mem n α) = rM ρ (ρ' m.next) m from rfl, e2] at e3
      have e4 := Option.some.inj e3
      exact ⟨fin (N := ρ' m.next) (congrArg (·.1) e4).symm, (congrArg (·.2.1) e4).symm⟩
    · rw [hr m.next (by omega), e2] at e1
      have e4 := Option.some.inj e1
      exact ⟨fin (congrArg (·.1) e4).symm, (congrArg (·.2.1) e4).symm⟩
  exact ⟨fun ρ ρ' i1 i2 hr => (key ρ ρ' i1 i2 hr).1, fun ρ ρ' i1 i2 hr => (key ρ ρ' i1 i2 hr).2⟩

/-- All numbers in `L` are old. -/
def Old (L : Live n α) : Prop := OldM L.mem.next L.mem ∧ OldP L.mem.next L.pc
theorem Old.loop {L L1 : Live n α} {tx : Tx n α} {e} (h : Old L) (hn : loop ord tx L = some (L1, e)) : Old L1 := by
  by_cases hi : L.pc = .idle
  · unfold KameLive.loop at hn; rw [hi] at hn; cases hn
    unfold Old; rw [tick_mem, tick_pc]; exact ⟨h.1, fun _ _ _ _ _ => rfl⟩
  · rw [loop_eq hi] at hn
    obtain ⟨ch, h1⟩ := next_step hn
    exact old_step h1 h.1 h.2
theorem step_next {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) : m.next ≤ m'.next := by
  have := step_one h; omega
theorem lrun_old {v : Fin n → α} {K : Fin n → Fin n → Bool} {es : List (Fin k × Event n α)} {s : All n k α} (h : LRun v K es s) : ∀ t, Old (s.at t) := by
  induction h with
  | init =>
    refine fun _ => ⟨fun ρ ρ' h1 h2 hr a => ?_, fun _ _ _ _ _ => rfl⟩
    have hs : ∀ {ρ}, Map ρ → rK ρ (.mk (v a) ((List.finRange n).any (K a)) 0 fun c => if K a c then .null else .no) =
        Packet.mk (v a) ((List.finRange n).any (K a)) 0 fun c => if K a c then .null else .no := fun {ρ} h => by
      simp only [rK, h.zero, Packet.mk.injEq, true_and]
      funext c; split <;> simp only [rS]
    show (⟨ρ a.val, .own _⟩ : Wrap n α) = ⟨ρ' a.val, .own _⟩
    rw [hs h1, hs h2, hr _ a.isLt]
  | @step es s t e s' _ hl ih =>
    obtain ⟨ch, m', pc', b, hs, rfl⟩ := hl
    obtain ⟨h1, h2⟩ := old_step hs (ih t).1 (ih t).2
    intro t'
    show OldM (tick _ ch m' pc').mem.next (tick _ ch m' pc').mem ∧ OldP (tick _ ch m' pc').mem.next (upd s.th t _ t').pc
    rw [tick_mem]
    refine ⟨h1, ?_⟩
    by_cases ht : t' = t
    · subst ht; rw [upd_same]
      show OldP _ (tick _ ch m' pc').pc
      rw [tick_pc]; exact h2
    · rw [upd_ne _ _ ht]; exact (ih t').2.mono (step_next hs)

/-! ## How the two runs match -/

/-- The real `M` matches `L`, where the thread is alone: with the numbers renamed by `ρ` and `σ`, the nodes in `S` and
the inside of the thread are the same. -/
def Sim (S : Fin n → Prop) (L M : Live n α) : Prop := ∃ ρ σ : Nat → Nat, Map ρ ∧ Map σ ∧ (∀ i, i < L.mem.next → ρ i < M.mem.next) ∧
  (∀ i, i < L.fresh → σ i < M.fresh) ∧ M.toTh = (rLive ρ σ L).toTh ∧ (∀ a, S a → M.mem.link a = rW ρ (L.mem.link a)) ∧
  ∀ a, S a → M.ser a = σ (L.ser a)

mutual
theorem rK_id : ∀ {q : Packet n α}, rK id q = q
  | .mk v m s f => by
    have hf : (fun c => rS id (f c)) = f := funext fun c => rS_id (s := f c)
    rw [rK, hf]; rfl
theorem rS_id : ∀ {s : Slot n α}, rS id s = s
  | .no => by rw [rS]
  | .null => by rw [rS]
  | .pkt q => by rw [rS, rK_id (q := q)]
end
theorem rTh_id {L : Live n α} : (∀ w : Wrap n α, rW id w = w) ∧ (rLive id id L).toTh = L.toTh := by
  have e1 : ∀ {β} {f : β → β} {l : List β}, (∀ x, f x = x) → l.map f = l := fun h => by
    rename_i f l; rw [show f = id from funext h]; exact List.map_id _
  have hO : ∀ o : Option (Packet n α), o.map (rK id) = o := fun o => by cases o <;> first | rfl | exact congrArg some rK_id
  have hW : ∀ w : Wrap n α, rW id w = w := fun w => by
    obtain ⟨i, c⟩ := w
    cases c with
    | own q => show (⟨i, .own (rK id q)⟩ : Wrap n α) = _; rw [rK_id]
    | ref p o => show (⟨i, .ref p (o.map (rK id))⟩ : Wrap n α) = _; rw [hO]
  have hF : ∀ F : Frame n α, rF id F = F := fun F => by
    unfold rF
    rw [show (fun c => (F.org c).map (rW id)) = F.org from funext fun c => by cases F.org c <;> first | rfl | exact congrArg some (hW _), hW, rK_id]
  have hJ : ∀ j : Job n α, rJ id j = j := fun j => by unfold rJ; rw [rK_id, rK_id]
  have hU : ∀ u : Unload n α, rU id u = u := fun u => by unfold rU; rw [rK_id, rK_id, hW]
  have hG : ∀ g : Goal n α, rG id g = g := fun g => by cases g <;> simp only [rG, hJ, hU, hW, rK_id]
  have hC : ∀ o : Caller n α, rC id o = o := fun o => by
    induction o with
    | bundle F o ih => show Caller.bundle _ _ = _; rw [hF, ih]
    | snapshot => rfl
    | online j => show Caller.online _ = _; rw [hJ]
  have hY : ∀ y : Why n α, rY id y = y := fun y => by cases y <;> simp only [rY, hC, hF, hW, hJ, hG, rK_id]
  have hL : ∀ l : Level n α, rL id l = l := fun l => by unfold rL; rw [hW, rK_id]
  have hE : ∀ x : Entry n α, rE id x = x := fun x => by unfold rE; rw [hW, rK_id]
  have hP : ∀ x : Fin n × Wrap n α, rP id x = x := fun x => by unfold rP; rw [hW]
  have mE : ∀ l : List (Entry n α), l.map (rE id) = l := fun _ => e1 hE
  have mP : ∀ l : List (Fin n × Wrap n α), l.map (rP id) = l := fun _ => e1 hP
  have hpc : rPc id L.pc = L.pc := by
    cases L.pc <;> simp only [rPc, hC, hF, hW, hY, hL, hG, hJ, hU, rK_id, mE, mP]
  refine ⟨hW, ?_⟩
  show ({ pc := rPc id L.pc, me := L.me, news := L.news.map id, col := L.col, moved := L.moved, marks := L.marks, passes := L.passes } : Th n α) = L.toTh
  rw [hpc, List.map_id]
theorem Sim.refl {S : Fin n → Prop} {L : Live n α} : Sim S L L :=
  ⟨id, id, ⟨fun _ _ h => h, rfl⟩, ⟨fun _ _ h => h, rfl⟩, fun _ h => h, fun _ h => h, (rTh_id (L := L)).2.symm, fun _ _ => ((rTh_id (L := L)).1 _).symm, fun _ _ => rfl⟩

/-- When another thread moves without writing to the nodes in `S`, they still match. -/
theorem Sim.other {S : Fin n → Prop} {L M M' : Live n α} (h : Sim S L M) (h1 : M'.toTh = M.toTh) (h2 : M.mem.next ≤ M'.mem.next) (h3 : M.fresh ≤ M'.fresh)
    (h4 : ∀ a, S a → M'.mem.link a = M.mem.link a) (h5 : ∀ a, S a → M'.ser a = M.ser a) : Sim S L M' := by
  obtain ⟨ρ, σ, a1, a3, a2, a4, a6, a7, a8⟩ := h
  exact ⟨ρ, σ, a1, a3, fun i hi => Nat.lt_of_lt_of_le (a2 i hi) h2, fun i hi => Nat.lt_of_lt_of_le (a4 i hi) h3, h1.trans a6,
    fun a ha => (h4 a ha).trans (a7 a ha), fun a ha => (h5 a ha).trans (a8 a ha)⟩

theorem loop_next {L L1 : Live n α} {tx : Tx n α} {e} (h : loop ord tx L = some (L1, e)) : L.mem.next ≤ L1.mem.next ∧ L.fresh ≤ L1.fresh := by
  unfold loop at h
  split at h
  · cases h; exact ⟨by rw [tick_mem]; exact Nat.le_refl _, tick_fresh⟩
  · unfold next at h
    split at h
    · cases h
    · split at h
      · rename_i h'; cases h; exact ⟨by rw [tick_mem]; exact step_next h', tick_fresh⟩
      · cases h' : KameDag.step L.mem L.pc .fail with
        | none => rw [h'] at h; cases h
        | some r =>
          obtain ⟨m', pc', e'⟩ := r
          rw [h'] at h; cases h; exact ⟨by rw [tick_mem]; exact step_next h', tick_fresh⟩

theorem route_start {m : Mem n α} {z : Fin n} : ∀ {path : List (Fin n × Wrap n α)} {p}, path ≠ [] → Route m z p path → ∃ x ∈ path, x.1 = z
  | [], _, h, _ => absurd rfl h
  | [(a, w)], p, _, h => by obtain ⟨_, _, _, h⟩ := h; exact ⟨_, List.mem_singleton_self _, h⟩
  | (a, w) :: y :: rest, p, _, h => by
    obtain ⟨_, _, _, h⟩ := h
    obtain ⟨x, h1, h2⟩ := route_start (List.cons_ne_nil _ _) h
    exact ⟨x, List.mem_cons_of_mem _ h1, h2⟩

/-- Which nodes `t` looks at does not depend on the numbers. -/
theorem uses_re {ρ : Nat → Nat} {pc : Pc n α} {a} : Uses ord (rPc ρ pc) a ↔ Uses ord pc a := by
  cases pc with
  | collect tx outer F | phase3 tx outer F => show (a = F.node ∨ Frame.next ord (rF ρ F) = some a) ↔ _; rw [next_re]; exact .rfl
  | commit tx old nx goal => cases goal <;> exact .rfl
  | climb why path =>
    cases path with
    | nil => exact .rfl
    | cons x rest => obtain ⟨b, i, c⟩ := x; cases c <;> exact .rfl
  | check why up es todo =>
    refine or_congr .rfl (or_congr ⟨fun ⟨e, h, h'⟩ => ?_, fun ⟨e, h, h'⟩ => ⟨rE ρ e, List.mem_map_of_mem h, h'⟩⟩
      ⟨fun ⟨e, h, h'⟩ => ?_, fun ⟨e, h, h'⟩ => ⟨rP ρ e, List.mem_map_of_mem h, h'⟩⟩)
    · obtain ⟨e', h1, rfl⟩ := List.mem_map.mp h; exact ⟨e', h1, h'⟩
    · obtain ⟨e', h1, rfl⟩ := List.mem_map.mp h; exact ⟨e', h1, h'⟩
  | unbundle why es me => cases es <;> exact .rfl
  | _ => exact .rfl

theorem hand_re {ρ σ : Nat → Nat} (h1 : Function.Injective ρ) (h2 : Function.Injective σ) (h0 : ρ 0 = 0) {L : Live n α} :
    hand ord (rLive ρ σ L) = hand ord L := by
  unfold hand
  rw [choose_re h1 h2 h0]
  show (if (KameDag.step (rM ρ (ρ L.mem.next) L.mem) (rPc ρ L.pc) (choose ord L)).isSome = true then _ else _) = _
  rw [step_re h1 h0, Option.isSome_map]

/-- After a step of `t` they still match. -/
theorem Sim.step {S : Fin n → Prop} {L M : Live n α} (h : Sim S L M) (hi : Inv t w L) (ho : Old L) {tx : Tx n α}
    (hu : ∀ a, Uses ord L.pc a → S a) {L1 e} (hn : loop ord tx L = some (L1, e)) :
    ∃ ρ σ M1, loop ord tx M = some (M1, rV ρ e) ∧ Map ρ ∧ Near S (rLive ρ σ L) M ∧ (L.pc ≠ .idle → hand ord M = hand ord L) ∧
      M1.pc = rPc ρ L1.pc ∧ Sim S L1 M1 := by
  obtain ⟨ρ, σ, a1, a3, a2, a4, a6, a7, a8⟩ := h
  obtain ⟨g, hm, hp⟩ := hi.good
  let ρ' := ext ρ L.mem.next M.mem.next
  let σ' := ext σ L.fresh M.fresh
  have r1 : ∀ i, i < L.mem.next → ρ i = ρ' i := fun i h => (ext_lt h).symm
  have r2 : ∀ i, i < L.fresh → σ i = σ' i := fun i h => (ext_lt h).symm
  have h0 : 0 < L.fresh := Nat.lt_of_le_of_lt (Nat.zero_le _) hi.loc.ser.2
  have hn0 : 0 < L.mem.next := Nat.lt_of_le_of_lt (Nat.zero_le _) (hm.old tx.node)
  have b1 : Map ρ' := ⟨ext_inj a1.inj a2, (r1 0 hn0).symm.trans a1.zero⟩
  have b2 : Map σ' := ⟨ext_inj a3.inj a4, (r2 0 h0).symm.trans a3.zero⟩
  have hN : Near S (rLive ρ' σ' L) M := by
    refine ⟨?_, ext_self.symm, ext_self.symm, fun a ha => (a7 a ha).trans (ho.1 ρ ρ' a1 b1 r1 a), fun a ha => (a8 a ha).trans (r2 _ (hi.loc.ser.1 a))⟩
    rw [a6]
    show ({ pc := rPc ρ L.pc, me := σ L.me, news := L.news.map σ, col := L.col, moved := L.moved, marks := L.marks, passes := L.passes } : Th n α) =
      { pc := rPc ρ' L.pc, me := σ' L.me, news := L.news.map σ', col := L.col, moved := L.moved, marks := L.marks, passes := L.passes }
    rw [ho.2 ρ ρ' a1 b1 r1, r2 _ hi.loc.ser.2, List.map_congr_left fun v hv => r2 v (hi.loc.news v hv)]
  have e1 : loop ord tx (rLive ρ' σ' L) = some (rLive ρ' σ' L1, rV ρ' e) := by
    rw [loop_re b1.inj b1.zero b2.inj b2.zero ext_succ ext_succ, hn]; rfl
  obtain ⟨M1, h1, h2, h9⟩ := loop_near hN (fun a ha => hu a (uses_re.mp ha))
    (fun why es me he => by
      have he : rPc ρ' L.pc = _ := he
      cases hq : L.pc <;> rw [hq] at he <;> cases he
      rw [start_re]; have h := pcInv_start hp _ _ _ hq; exact h)
    (fun why up es todo he => by
      have he : rPc ρ' L.pc = _ := he
      cases hq : L.pc <;> rw [hq] at he <;> cases he
      rw [hq] at hp
      obtain ⟨_, h3, h4, _⟩ := hp
      obtain ⟨x, h5, h6⟩ := route_start h3 h4
      exact ⟨_, List.mem_map_of_mem h5, by rw [start_re]; exact h6⟩) e1
  obtain ⟨c1, c2⟩ := loop_next hn
  refine ⟨ρ', σ', M1, h1, b1, hN, fun hi => (h9 fun h => hi ?_).trans (hand_re b1.inj b2.inj b1.zero), congrArg Th.pc h2.th, ρ', σ', b1, b2, fun i hi => ?_, fun i hi => ?_, h2.th, h2.link, h2.ser⟩
  · have h : rPc ρ' L.pc = .idle := h
    cases hq : L.pc <;> rw [hq] at h <;> first | rfl | cases h
  · rw [show M1.mem.next = ρ' L1.mem.next from h2.next]; exact ext_mono a2 hi c1
  · rw [show M1.fresh = σ' L1.fresh from h2.fresh]; exact ext_mono a4 hi c2
end KameLive
