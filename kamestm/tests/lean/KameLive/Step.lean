import KameLive.Home
/-!
Proof (2): one step of the C++, and how the invariant of the safety proof is carried along.  No need to read this;
Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)}

theorem tick_mem {L : Live n α} {ch m' pc'} : (tick L ch m' pc').mem = m' := by
  unfold tick; dsimp only; repeat' split
  all_goals rfl
theorem tick_pc {L : Live n α} {ch m' pc'} : (tick L ch m' pc').pc = pc' := by
  unfold tick; dsimp only; repeat' split
  all_goals rfl

/-- A write takes the next number. -/
theorem wrote {m : Mem n α} (a c) : (m.set a c).next ≠ m.next := Nat.succ_ne_self _

theorem next_eq {L : Live n α} {m' pc' e} (hi : L.pc ≠ .idle)
    (h : step L.mem L.pc (choose ord L) = some (m', pc', e)) :
    next ord L = some (tick L (choose ord L) m' pc', e) := by
  unfold next; split
  · rename_i e; exact absurd e hi
  · rw [h]
theorem next_fail {L : Live n α} {m' pc' e} (hi : L.pc ≠ .idle) (h0 : step L.mem L.pc (choose ord L) = none)
    (h : step L.mem L.pc .fail = some (m', pc', e)) : next ord L = some (tick L .fail m' pc', e) := by
  unfold next; split
  · rename_i e; exact absurd e hi
  · rw [h0, h]; rfl

/-- The step before a commit: a CAS as a rule.  No commit if the child to insert online is in this transaction
already. -/
theorem choose_commit {L : Live n α} {tx : Tx n α} {old nx goal} (hpc : L.pc = .commit tx old nx goal) :
    choose ord L = .ok ∨ ∃ j, goal = .online j ∧ isMine L.mem tx j = true ∧ choose ord L = .collide := by
  unfold choose; rw [hpc]
  cases goal with
  | online j =>
    dsimp only
    by_cases h : isMine L.mem tx j = true
    · exact .inr ⟨j, rfl, h, ite_eq_left h⟩
    · exact .inl (ite_eq_right h)
  | _ => exact .inl rfl

/-- Some steps in which nothing happens (with the event `silent`) lead there. -/
inductive Reach (ord : Fin n → List (Fin n)) : Live n α → Live n α → Prop where
  | refl {L} : Reach ord L L
  | head {L L1 L2} : next ord L = some (L1, .silent) → Reach ord L1 L2 → Reach ord L L2

theorem Reach.trans {L L1 L2 : Live n α} (h : Reach ord L L1) (h' : Reach ord L1 L2) : Reach ord L L2 := by
  induction h with
  | refl => exact h'
  | head h1 _ ih => exact .head h1 (ih h')
theorem Reach.one {L L1 : Live n α} (h : next ord L = some (L1, .silent)) : Reach ord L L1 := .head h .refl

/-- The invariant of the safety proof (`KameDag`) holds.  The other threads stand still, so only this thread's part of
it is carried along. -/
def Good (t : Fin k) (w : World n α) (L : Live n α) : Prop :=
  ∃ g : Ghost n k, MemInv L.mem g w ∧ PcInv t L.mem g L.pc

theorem Good.next' {t : Fin k} {w : World n α} {L L1 : Live n α} {e} (h : Good t w L)
    (hn : next ord L = some (L1, e)) (he : ∀ tx, e ≠ .commit tx) : Good t w L1 := by
  obtain ⟨g, hm, hp⟩ := h
  have key : ∀ ch m' pc', step L.mem L.pc ch = some (m', pc', e) → ∀ L2 : Live n α, L2.mem = m' → L2.pc = pc' →
      Good t w L2 := fun ch m' pc' h L2 e1 e2 => by
    obtain ⟨g', h1, h2, _⟩ := step_ok hm hp ch _ _ _ h
    refine ⟨g', ?_, by rw [e1, e2]; exact h2⟩
    rw [e1]; cases e with
    | commit tx => exact absurd rfl (he tx)
    | _ => exact h1
  unfold KameLive.next at hn
  split at hn
  · cases hn
  · split at hn
    · rename_i h; cases hn; exact key _ _ _ h _ tick_mem tick_pc
    · cases h : step L.mem L.pc .fail with
      | none => rw [h] at hn; cases hn
      | some r =>
        obtain ⟨m', pc', e'⟩ := r
        rw [h] at hn; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hn
        obtain ⟨h1, h2⟩ := hn; subst h1; subst h2
        exact key _ _ _ h _ tick_mem tick_pc
theorem Good.next {t : Fin k} {w : World n α} {L L1 : Live n α} (h : Good t w L)
    (hn : KameLive.next ord L = some (L1, .silent)) : Good t w L1 := h.next' hn nofun
theorem Good.reach {t : Fin k} {w : World n α} {L L1 : Live n α} (h : Good t w L) (hr : Reach ord L L1) : Good t w L1 := by
  induction hr with
  | refl => exact h
  | head h1 _ ih => exact ih (h.next h1)

section
variable {t : Fin k} {w : World n α} {L : Live n α}

theorem Good.latest (h : Good t w L) (a) : ∃ q, Latest L.mem a q := by
  obtain ⟨g, hm, _⟩ := h; obtain ⟨q, h, _⟩ := hm.world a; exact ⟨q, h⟩
theorem Good.kid (h : Good t w L) {a q} (hq : Latest L.mem a q) : q.kid = w.kid a := by
  obtain ⟨g, hm, _⟩ := h; exact hm.kid hq
theorem Good.old (h : Good t w L) (a) : (L.mem.link a).id < L.mem.next := by
  obtain ⟨g, hm, _⟩ := h; exact hm.old a
end

/-- The tag: it has the serial of the present attempt. -/
def Live.tg (L : Live n α) (a : Fin n) : Prop := L.ser a = L.me
theorem tag_iff {L : Live n α} {a} : L.tag a = true ↔ L.tg a := by unfold Live.tag Live.tg; exact decide_eq_true_iff
abbrev Live.H (L : Live n α) (a : Fin n) : Prop := Home L.mem L.tg a

/-- All serials are below `fresh`. -/
def SerOK (L : Live n α) : Prop := (∀ a, L.ser a < L.fresh) ∧ L.me < L.fresh

/-- If what is tagged is in a parent, it is `Home`. -/
def T2 (L : Live n α) : Prop := ∀ a, L.tg a → par L.mem a ≠ none → L.H a

/-- The same except for the place `pc`. -/
structure SameBut (L L1 : Live n α) : Prop where
  mem : L1.mem = L.mem
  ser : L1.ser = L.ser
  fresh : L1.fresh = L.fresh
  me : L1.me = L.me
  moved : L1.moved = L.moved

theorem SameBut.refl {L : Live n α} : SameBut L L := ⟨rfl, rfl, rfl, rfl, rfl⟩
theorem SameBut.trans {L L1 L2 : Live n α} (h : SameBut L L1) (h' : SameBut L1 L2) : SameBut L L2 :=
  ⟨h'.mem.trans h.mem, h'.ser.trans h.ser, h'.fresh.trans h.fresh, h'.me.trans h.me, h'.moved.trans h.moved⟩
theorem SameBut.tg {L L1 : Live n α} (h : SameBut L L1) : L1.tg = L.tg := by unfold Live.tg; rw [h.ser, h.me]
theorem SameBut.H {L L1 : Live n α} (h : SameBut L L1) : L1.H = L.H := by unfold Live.H; rw [h.tg, h.mem]
theorem SameBut.serOK {L L1 : Live n α} (h : SameBut L L1) (hs : SerOK L) : SerOK L1 := by
  unfold SerOK; rw [h.ser, h.fresh, h.me]; exact hs
theorem SameBut.t2 {L L1 : Live n α} (h : SameBut L L1) (hs : T2 L) : T2 L1 := by
  unfold T2; rw [h.H, h.tg, h.mem]; exact hs

theorem SameBut.collided {L L1 : Live n α} (h : SameBut L L1) {why : Why n α} {es} : collided L1 why es = collided L why es := by
  have : L1.tag = L.tag := by funext b; unfold Live.tag; rw [h.ser, h.me]
  unfold KameLive.collided; rw [this, h.mem]

/-! ## One step at each place -/

theorem drop_same {β : Type} {l : List β} {i} (h : l.length = i) : l.drop (l.length - i) = l := by
  rw [h, Nat.sub_self]; rfl

/-- The entry: replaces the wrapper with its own (or leaves it, if it is tagged already), and begins to collect. -/
theorem next_enter {L : Live n α} {tx outer x w q} (hpc : L.pc = .enter tx outer x w) (hw : L.mem.link x = w)
    (hq : w.content = .own q) (hm : q.missing = true) (_hl : L.marks.length = depth outer) : ∃ L1,
      next ord L = some (L1, .silent) ∧ L1.pc = .collect tx outer (.begin x (L1.mem.link x) q) ∧
      (L1.mem = L.mem.set x (.own q) ∨ (L1.mem = L.mem ∧ L.tg x)) ∧ L1.ser = upd L.ser x L.me ∧
      L1.fresh = L.fresh ∧ L1.me = L.me ∧ L1.moved = L.moved ∧ L1.marks = L.moved :: L.marks := by
  subst hw
  by_cases ht : L.tag x = true
  · have hc : choose ord L = .other := by unfold choose; rw [hpc]; exact ite_eq_left ht
    have hs : step L.mem L.pc (choose ord L) = some (L.mem, .collect tx outer (.begin x (L.mem.link x) q), .silent) := by
      rw [hc, hpc]; simp only [step]; rw [hq]
    refine ⟨_, next_eq (by rw [hpc]; nofun) hs, ?_⟩
    rw [hc]; unfold tick; rw [hpc]
    dsimp only; rw [ite_eq_left (show Pc.depth (.enter tx outer x (L.mem.link x)) < Pc.depth (.collect tx outer (.begin x (L.mem.link x) q)) from Nat.lt_succ_self _)]
    refine ⟨rfl, .inr ⟨rfl, tag_iff.mp ht⟩, ?_, rfl, rfl, rfl, rfl⟩
    dsimp only; rw [ite_eq_left rfl]; funext b; unfold upd; split
    · rename_i h; rw [h]; exact tag_iff.mp ht
    · rfl
  · have hc : choose ord L = .ok := by unfold choose; rw [hpc]; exact ite_eq_right ht
    have hs : step L.mem L.pc (choose ord L) =
        some (L.mem.set x (.own q), .collect tx outer (.begin x ((L.mem.set x (.own q)).link x) q), .silent) := by
      rw [hc, hpc]; simp only [step]
      split
      · rename_i i r h
        rw [h] at hq; cases hq
        rw [hm]; simp
      · rename_i h; exact absurd (show L.mem.link x = ⟨(L.mem.link x).id, .own q⟩ by rw [← hq]) (h _ _)
    refine ⟨_, next_eq (by rw [hpc]; nofun) hs, ?_⟩
    rw [hc]; unfold tick; rw [hpc]
    dsimp only; rw [ite_eq_left (show Pc.depth (.enter tx outer x (L.mem.link x)) < Pc.depth (.collect tx outer (.begin x ((L.mem.set x (.own q)).link x) q)) from Nat.lt_succ_self _)]
    refine ⟨rfl, .inl rfl, ite_eq_right (wrote _ _), rfl, rfl, rfl, rfl⟩

/-- The step that looks at the child `c`.  Shared memory does not change. -/
theorem next_collect {L : Live n α} {tx outer F c pc'} (hpc : L.pc = .collect tx outer F)
    (hn : Frame.next ord F = some c) (hs : step L.mem (.collect tx outer F) (.child c) = some (L.mem, pc', .silent))
    (hl : L.marks.length = depth outer + 1) (hd : Pc.depth pc' = depth outer + 1) : ∃ L1,
      next ord L = some (L1, .silent) ∧ L1.pc = pc' ∧ SameBut L L1 ∧ L1.marks = L.marks := by
  have hc : choose ord L = .child c := by unfold choose; rw [hpc]; simp only [hn]
  have hs' : step L.mem L.pc (choose ord L) = some (L.mem, pc', .silent) := by rw [hc, hpc]; exact hs
  refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
  rw [hc]; unfold tick; rw [hpc]; dsimp only
  exact ⟨rfl, ⟨rfl, rfl, rfl, rfl, rfl⟩, by rw [hd]; exact drop_same hl⟩

/-- Phase 2. -/
theorem next_phase2 {L : Live n α} {tx outer F} (hpc : L.pc = .collect tx outer F)
    (hn : Frame.next ord F = none) (hsup : L.mem.link F.node = F.sup) (hd : F.allDone)
    (hl : L.marks.length = depth outer + 1) : ∃ L1,
      next ord L = some (L1, .silent) ∧ L1.mem = L.mem.set F.node (.own (F.new.mark true)) ∧
      L1.pc = .phase3 tx outer { F with sup := L1.mem.link F.node, new := F.new.mark true, done := fun _ => false } ∧
      L1.ser = upd L.ser F.node L.me ∧ L1.fresh = L.fresh ∧ L1.me = L.me ∧ L1.moved = L.moved ∧ L1.marks = L.marks := by
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]; simp only [hn]; exact ite_eq_left hsup
  have hs' : step L.mem L.pc (choose ord L) = some (L.mem.set F.node (.own (F.new.mark true)),
      .phase3 tx outer { F with sup := (L.mem.set F.node (.own (F.new.mark true))).link F.node, new := F.new.mark true, done := fun _ => false }, .silent) := by
    rw [hc, hpc]; simp only [step]; exact ite_eq_left ⟨hd, hsup⟩
  refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
  rw [hc]; unfold tick; rw [hpc]; dsimp only
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, by show L.marks.drop _ = _; exact drop_same hl⟩

theorem depth_giveUp {tx : Tx n α} {outer} : Pc.depth (giveUp tx outer) = depth outer := by cases outer <;> rfl

theorem drop_tail {β : Type} {a : β} {l : List β} {i} (h : l.length = i) : (a :: l).drop ((a :: l).length - i) = l := by
  subst h; rw [List.length_cons, Nat.add_sub_cancel_left]; rfl

/-- All are collected, but the node's own wrapper had been replaced. -/
theorem next_stale {L : Live n α} {tx outer F mk ms} (hpc : L.pc = .collect tx outer F)
    (hn : Frame.next ord F = none) (hsup : L.mem.link F.node ≠ F.sup) (hmk : L.marks = mk :: ms) (hl : ms.length = depth outer) :
    ∃ L1, next ord L = some (L1, .silent) ∧ L1.pc = giveUp tx outer ∧ SameBut L L1 ∧ L1.marks = ms := by
  have hc : choose ord L = .fail := by unfold choose; rw [hpc]; simp only [hn]; exact ite_eq_right hsup
  have hs' : step L.mem L.pc (choose ord L) = some (L.mem, giveUp tx outer, .silent) := by rw [hc, hpc]; rfl
  refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
  rw [hc]; unfold tick; rw [hpc]; dsimp only
  refine ⟨rfl, ⟨rfl, rfl, rfl, rfl, rfl⟩, ?_⟩
  rw [depth_giveUp, hmk]; exact drop_tail hl

/-- It is about to commit. -/
def commits : Pc n α → Bool
  | .commit .. | .climb (.commit ..) _ | .check (.commit ..) .. | .unbundle (.commit ..) .. => true
  | _ => false

/-- `COLLIDED` is left only just after the return from `unbundle()`. -/
theorem next_col {L L1 : Live n α} {e} (h : next ord L = some (L1, e)) (h1 : ∀ why es me, L.pc ≠ .unbundle why es me)
    (h2 : ∀ why up es todo, L.pc ≠ .check why up es todo) : L1.col = false := by
  have key : ∀ ch m' pc', (tick L ch m' pc').col = false := by
    intro ch m' pc'
    unfold tick
    cases hpc : L.pc with
    | unbundle why es me => exact absurd hpc (h1 _ _ _)
    | check why up es todo => exact absurd hpc (h2 _ _ _ _)
    | _ => dsimp only <;> (repeat' split) <;> rfl
  unfold next at h
  split at h
  · cases h
  · split at h
    · cases h; exact key _ _ _
    · cases h' : step L.mem L.pc .fail with
      | none => rw [h'] at h; cases h
      | some r => rw [h'] at h; cases h; exact key _ _ _

/-- When the child could not be collected. -/
theorem next_disturbed {L : Live n α} {tx outer F mk ms} (hpc : L.pc = .disturbed tx F outer)
    (hmk : L.marks = mk :: ms) (hl : ms.length = depth outer) : ∃ L1, next ord L = some (L1, .silent) ∧ SameBut L L1 ∧
      ((L.mem.link F.node = F.sup ∧ L1.pc = .collect tx outer F ∧ L1.marks = L.marks) ∨
       (L.mem.link F.node ≠ F.sup ∧ L1.pc = giveUp tx outer ∧ L1.marks = ms)) := by
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  by_cases hsup : L.mem.link F.node = F.sup
  · have hs' : step L.mem L.pc (choose ord L) = some (L.mem, .collect tx outer F, .silent) := by
      rw [hc, hpc]; simp only [step]; exact ite_eq_left hsup
    refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
    rw [hc]; unfold tick; rw [hpc]; dsimp only
    refine ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, .inl ⟨hsup, rfl, ?_⟩⟩
    exact drop_same (by rw [hmk]; show ms.length + 1 = depth outer + 1; rw [hl])
  · have hs' : step L.mem L.pc (choose ord L) = some (L.mem, giveUp tx outer, .silent) := by
      rw [hc, hpc]; simp only [step]; exact ite_eq_right hsup
    refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
    rw [hc]; unfold tick; rw [hpc]; dsimp only
    refine ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, .inr ⟨hsup, rfl, ?_⟩⟩
    show L.marks.drop (L.marks.length - Pc.depth (giveUp tx outer)) = ms
    rw [depth_giveUp, hmk]; exact drop_tail hl

/-! ### Phase 3 -/

/-- Collects again. -/
theorem next_again {L : Live n α} {tx outer F mk ms} (hpc : L.pc = .phase3 tx outer F)
    (hmk : L.marks = mk :: ms) (h : mk ≠ L.moved ∨ ∃ c, Frame.next ord F = some c ∧
      F.org c ≠ some (L.mem.link c) ∧ L.tg c ∧ L.mem.link F.node = F.sup) : ∃ L1, next ord L = some (L1, .silent) ∧
      SameBut L L1 ∧ L1.pc = .collect tx outer { F with done := fun _ => false } ∧ L1.marks = L.moved :: ms := by
  have hc : choose ord L = .other := by
    unfold choose; rw [hpc]; dsimp only
    by_cases hm : mk = L.moved
    · obtain ⟨c, h1, h2, h3, h4⟩ := h.resolve_left (fun h => h hm)
      rw [ite_eq_right (by rw [hmk, hm]; simp)]
      simp only [h1]
      rw [ite_eq_right h2]
      exact ite_eq_left ⟨tag_iff.mpr h3, h4⟩
    · exact ite_eq_left (by rw [hmk]; simpa using hm)
  have hs' : step L.mem L.pc (choose ord L) = some (L.mem, .collect tx outer { F with done := fun _ => false }, .silent) := by
    rw [hc, hpc]; rfl
  refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
  rw [hc]; unfold tick; rw [hpc]; dsimp only
  exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, rfl, by rw [hmk]; rfl⟩

/-- The child has changed, and not by its own doing: gives up. -/
theorem next_lost {L : Live n α} {tx outer F c ms} (hpc : L.pc = .phase3 tx outer F) (hmk : L.marks = L.moved :: ms)
    (hl : ms.length = depth outer) (h1 : Frame.next ord F = some c) (h2 : F.org c ≠ some (L.mem.link c))
    (h3 : ¬ (L.tg c ∧ L.mem.link F.node = F.sup)) : ∃ L1, next ord L = some (L1, .silent) ∧ SameBut L L1 ∧
      L1.pc = giveUp tx outer ∧ L1.marks = ms := by
  have hc : choose ord L = .fail := by
    unfold choose; rw [hpc]; dsimp only
    rw [ite_eq_right (by rw [hmk]; simp)]
    simp only [h1]
    rw [ite_eq_right h2]
    exact ite_eq_right (by rw [tag_iff]; exact h3)
  have hs' : step L.mem L.pc (choose ord L) = some (L.mem, giveUp tx outer, .silent) := by rw [hc, hpc]; rfl
  refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
  rw [hc]; unfold tick; rw [hpc]; dsimp only
  refine ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, rfl, ?_⟩
  rw [depth_giveUp, hmk]; exact drop_tail hl

/-- Replaces the wrapper of the child (only checks it if the slot is null and it is tagged already). -/
theorem next_place {L : Live n α} {tx outer F c ms} (hpc : L.pc = .phase3 tx outer F) (hmk : L.marks = L.moved :: ms)
    (hl : ms.length = depth outer) (h1 : Frame.next ord F = some c) (h2 : F.org c = some (L.mem.link c))
    (hk : F.new.kid c = true) (hd : F.done c = false) : ∃ L1, next ord L = some (L1, .silent) ∧
      L1.pc = .phase3 tx outer { F with done := upd F.done c true } ∧ L1.marks = L.marks ∧
      L1.fresh = L.fresh ∧ L1.me = L.me ∧ L1.moved = L.moved ∧
      ((F.new.sub c = .null ∧ L.tg c ∧ L1.mem = L.mem ∧ L1.ser = L.ser) ∨
       (L1.mem = L.mem.set c (if F.new.sub c = .null then (L.mem.link c).content else .ref F.node none) ∧
        L1.ser = upd L.ser c L.me)) := by
  have hdr : L.marks.drop (L.marks.length - (depth outer + 1)) = L.marks :=
    drop_same (by rw [hmk]; show ms.length + 1 = _; rw [hl])
  by_cases hs : F.new.sub c = .null ∧ L.tag c = true
  · have hc : choose ord L = .same c := by
      unfold choose; rw [hpc]; dsimp only
      rw [ite_eq_right (by rw [hmk]; simp)]
      simp only [h1]
      rw [ite_eq_left h2]; exact ite_eq_left hs
    have hs' : step L.mem L.pc (choose ord L) = some (L.mem, .phase3 tx outer { F with done := upd F.done c true }, .silent) := by
      rw [hc, hpc]; simp only [step]; exact ite_eq_left ⟨hk, hd, h2, hs.1⟩
    refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
    rw [hc]; unfold tick; rw [hpc]; dsimp only
    exact ⟨rfl, hdr, rfl, rfl, rfl, .inl ⟨hs.1, tag_iff.mp hs.2, rfl, rfl⟩⟩
  · have hc : choose ord L = .child c := by
      unfold choose; rw [hpc]; dsimp only
      rw [ite_eq_right (by rw [hmk]; simp)]
      simp only [h1]
      rw [ite_eq_left h2]; exact ite_eq_right hs
    have hs' : step L.mem L.pc (choose ord L) =
        some (L.mem.set c (if F.new.sub c = .null then (L.mem.link c).content else .ref F.node none),
          .phase3 tx outer { F with done := upd F.done c true }, .silent) := by
      rw [hc, hpc]; simp only [step]; exact ite_eq_left ⟨hk, hd, h2⟩
    refine ⟨_, next_eq (by rw [hpc]; nofun) hs', ?_⟩
    rw [hc]; unfold tick; rw [hpc]; dsimp only
    exact ⟨rfl, hdr, rfl, rfl, rfl, .inr ⟨rfl, rfl⟩⟩

/-! ### The child to look at next -/

/-- The position in the list of children. -/
def idx (ord : Fin n → List (Fin n)) (F : Frame n α) (c : Fin n) : Nat := (ord F.node).idxOf c

theorem next_some {F : Frame n α} {c} (h : Frame.next ord F = some c) : F.new.kid c = true ∧ F.done c = false ∧
    ∀ d, F.new.kid d = true → F.done d = false → d ≠ c → idx ord F c < idx ord F d := by
  unfold Frame.next at h
  obtain ⟨h1, as, bs, h2, h3⟩ := List.find?_eq_some_iff_append.mp h
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h1
  refine ⟨h1.1, h1.2, fun d hk hd hne => ?_⟩
  have key : ∀ d, F.new.kid d = true → F.done d = false → d ∉ as := fun d hk hd hin => by
    have := h3 d hin; simp [hk, hd] at this
  unfold idx
  rw [h2, List.idxOf_append, List.idxOf_append, ite_eq_right (key c h1.1 h1.2), ite_eq_right (key d hk hd),
    List.idxOf_cons_self, List.idxOf_cons, ite_eq_right (by simpa using Ne.symm hne)]
  omega
theorem next_none {F : Frame n α} (hord : ∀ c, F.new.kid c = true → c ∈ ord F.node) (h : Frame.next ord F = none) :
    F.allDone := fun c hk => by
  unfold Frame.next at h
  have := List.find?_eq_none.mp h c (hord c hk)
  simpa [hk] using this

end KameLive
