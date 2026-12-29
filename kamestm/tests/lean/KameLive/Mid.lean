import KameLive.Resume
import KameLive.Commit
import KameLive.Online
/-!
Proof (20): the states after several threads have moved, and the middle of a commit.  No need to read this; Lean
checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-! ## The states after several threads have moved -/

theorem tick_fresh {L : Live n α} {ch m' pc'} : L.fresh ≤ (tick L ch m' pc').fresh := by
  unfold tick
  extract_lets A B
  have hB : L.fresh ≤ B.fresh := by simp only [B]; split <;> exact Nat.le_refl _
  clear_value B
  repeat' split
  all_goals first | exact hB | exact Nat.le_succ _

/-- `KameDag` can reach this state, too, and every thread satisfies `Loc`. -/
theorem lrun_ok {v : Fin n → α} {K : Fin n → Fin n → Bool} {es : List (Fin k × Event n α)} {s : All n k α} (h : LRun v K es s) :
    Run v K es ⟨s.mem, fun t => (s.th t).pc⟩ ∧ ∀ t, Loc (s.at t) := by
  induction h with
  | init => exact ⟨.init, fun _ => ⟨⟨fun _ => Nat.one_pos, Nat.one_pos⟩, by nofun, rfl, .nil⟩⟩
  | @step es s t e s' hr hl ih =>
    obtain ⟨ch, m', pc', b, hs, rfl⟩ := hl
    obtain ⟨h1, h2⟩ := ih
    obtain ⟨g, hm, hp⟩ := run_inv h1
    have h3 := (h2 t).step (t := t) (w := replay ⟨v, K⟩ es) ⟨g, hm, hp t⟩ hs
    have hf : s.fresh ≤ (tick (s.at t) ch m' pc').fresh := tick_fresh (L := s.at t)
    refine ⟨.step h1 ⟨ch, pc', ?_, ?_⟩, fun t' => ?_⟩
    · show step s.mem (s.th t).pc ch = some ((tick (s.at t) ch m' pc').mem, pc', e)
      rw [tick_mem]; exact hs
    · funext t'
      show (upd s.th t { (tick (s.at t) ch m' pc').toTh with col := b } t').pc = upd (fun t => (s.th t).pc) t pc' t'
      by_cases ht : t' = t
      · subst ht; rw [upd_same, upd_same]; exact tick_pc
      · rw [upd_ne _ _ ht, upd_ne _ _ ht]
    · unfold All.at
      by_cases ht : t' = t
      · subst ht
        dsimp only; rw [upd_same]
        exact ⟨h3.ser, h3.news, h3.marks, h3.slots⟩
      · dsimp only; rw [upd_ne _ _ ht]
        have h4 := h2 t'
        exact ⟨⟨h3.ser.1, Nat.lt_of_lt_of_le h4.ser.2 hf⟩, fun v hv => Nat.lt_of_lt_of_le (h4.news v hv) hf, h4.marks, h4.slots⟩

theorem lrun_inv {v : Fin n → α} {K : Fin n → Fin n → Bool} {es : List (Fin k × Event n α)} {s : All n k α} (h : LRun v K es s) (t : Fin k) :
    Inv t (replay ⟨v, K⟩ es) (s.at t) := by
  obtain ⟨h1, h2⟩ := lrun_ok h
  obtain ⟨g, hm, hp⟩ := run_inv h1
  exact ⟨⟨g, hm, hp t⟩, h2 t⟩

/-! ## Up to the commit -/

/-- It is `idle` some day. -/
def Stops (ord : Fin n → List (Fin n)) (L : Live n α) : Prop := ∃ i, (run ord i L).1.pc = .idle

theorem stops_head {L L1 : Live n α} {e} (h : next ord L = some (L1, e)) (hs : Stops ord L1) : Stops ord L := by
  obtain ⟨i, hi⟩ := hs
  exact ⟨i + 1, by unfold run; rw [h]; exact hi⟩
theorem stops_back : Back ord (Stops (n := n) (α := α) ord) := fun _ _ h hs => stops_head h hs
theorem stops_idle {L : Live n α} (h : L.pc = .idle) : Stops ord L := ⟨0, h⟩
theorem stops_last {L L1 : Live n α} {e} (h : next ord L = some (L1, e)) (hs : L1.pc = .idle) : Stops ord L := stops_head h (stops_idle hs)

/-- It gets to `idle` after a successful commit (nothing to say if that was the end), and after an online insertion
that left out the commit. -/
structure Aft (ord : Fin n → List (Fin n)) (t : Fin k) (w : World n α) (tx : Tx n α) (goal : Goal n α) : Prop where
  goes : ∀ (L : Live n α) m x nx, Inv t w L → (committed m tx x nx goal).2.2 = .silent → L.pc = (committed m tx x nx goal).2.1 → Stops ord L
  skip : ∀ j, goal = .online j → ∀ L : Live n α, Inv t w L → L.pc = edit tx j.old j.new j.ops → Stops ord L

theorem aft_done {tx : Tx n α} : Aft ord t w tx .done := ⟨fun _ _ _ _ _ h _ => (by cases h), nofun⟩
theorem aft_raise {tx : Tx n α} : Aft ord t w tx .raise := ⟨fun _ _ _ _ _ _ h => stops_idle h, nofun⟩
theorem aft_step {tx : Tx n α} {goal} (hA : Aft ord t w tx goal) {L : Live n α} (hi : Inv t w L) (hne : L.pc ≠ .idle) {x nx}
    (hs : step L.mem L.pc (choose ord L) = some (committed L.mem tx x nx goal)) : Stops ord L := by
  cases goal with
  | done | raise => exact stops_last (next_eq hne hs) tick_pc
  | unload | online | attach =>
    obtain ⟨L1, h1, h2, h3, _⟩ := go hi hne hs
    exact stops_head h1 (hA.goes L1 L.mem x nx h2 rfl h3)

/-- The child to insert online is in this transaction already: leaves out the commit. -/
theorem skip_stops {tx : Tx n α} {goal} (hA : Aft ord t w tx goal) {L : Live n α} (hi : Inv t w L) {old nx j} (hpc : L.pc = .commit tx old nx goal)
    (hj : goal = .online j) (hc : choose ord L = .collide) : Stops ord L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  cases tx with
  | tree x f ops =>
    obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := edit (.tree x f ops) j.old j.new j.ops) (by rw [hc, hpc, hj]; rfl)
    exact stops_head h1 (hA.skip j hj _ h2 h3)
  | single x f => exact stops_last (next_fail (ord := ord) hne (m' := L.mem) (pc' := .idle) (e := .silent) (by rw [hc, hpc, hj]; rfl) (by rw [hpc, hj]; rfl)) tick_pc

/-- If the node has its own packet, the commit succeeds, or it loses and ends. -/
theorem commit_own_stops {tx : Tx n α} {goal} (hA : Aft ord t w tx goal) {L : Live n α} (hi : Inv t w L) {old nx q} (hpc : L.pc = .commit tx old nx goal)
    (hq : (L.mem.link tx.node).content = .own q) : Stops ord L := by
  rcases choose_commit (ord := ord) hpc with hc | ⟨j, hj, _, hc⟩
  case inr => exact skip_stops hA hi hpc hj hc
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  cases tx with
  | tree x f ops =>
    have hq : (L.mem.link x).content = .own q := hq
    by_cases h : q = old
    · exact aft_step hA hi hne (x := x) (nx := nx) (by rw [hc, hpc]; simp only [step]; rw [hq]; exact ite_eq_left h)
    · exact stops_last (next_eq hne (m' := L.mem) (pc' := .idle) (e := .silent) (by
        rw [hc, hpc]; simp only [step]; rw [hq]; exact ite_eq_right h)) tick_pc
  | single x f =>
    have hq : (L.mem.link x).content = .own q := hq
    by_cases h : f.same q.val old.val = true
    · exact stops_last (next_eq hne (m' := L.mem.set x (.own (q.setVal (f.write q.val old.val)))) (pc' := .idle) (e := .commit (.single x f)) (by
        rw [hc, hpc]; simp only [step]; rw [hq]; exact ite_eq_left h)) tick_pc
    · exact stops_last (next_eq hne (m' := L.mem) (pc' := .idle) (e := .silent) (by
        rw [hc, hpc]; simp only [step]; rw [hq]; exact ite_eq_right h)) tick_pc

/-- The walk up has ended, and the last step takes out the node itself. -/
theorem unb_last_stops {tx : Tx n α} {goal} (hA : Aft ord t w tx goal) {L : Live n α} {old nx} {me : Level n α} (hi : Inv t w L) (hpc : L.pc = .unbundle (.commit tx old nx goal) [] me)
    (hcol : L.col = false) : Stops ord L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
  have hst : me.node = tx.node := by obtain ⟨g, _, hp⟩ := hi.good; exact pcInv_start hp _ _ _ hpc
  by_cases hl : L.mem.link me.node = me.wrap
  · cases tx with
    | tree x f ops =>
      exact aft_step hA hi hne (x := me.node) (nx := nx) (by rw [hc, hpc]; simp only [step]; exact ite_eq_left hl)
    | single x f =>
      obtain ⟨L1, h1, h2, h3, h4⟩ := go (ord := ord) hi hne (m' := L.mem.set me.node (.own me.pkt)) (pc' := .commit (.single x f) old nx goal) (by
        rw [hc, hpc]; simp only [step]; exact ite_eq_left hl)
      exact stops_head h1 (commit_own_stops hA h2 (q := me.pkt) h3 (by rw [h4, ← hst, set_same]))
  · have hn := next_fail (ord := ord) hne (m' := L.mem) (pc' := .idle) (e := .silent)
      (by rw [hc, hpc]; cases tx <;> (simp only [step]; exact ite_eq_right hl)) (by rw [hpc]; rfl)
    exact stops_last hn tick_pc

/-- From the beginning of the commit. -/
theorem commit_stops {tx : Tx n α} {goal} (hA : Aft ord t w tx goal) {L : Live n α} {old nx} (hi : Inv t w L) (hpc : L.pc = .commit tx old nx goal) : Stops ord L := by
  cases hp : par L.mem tx.node with
  | none => obtain ⟨q, h1⟩ := own_of_par hp; exact commit_own_stops hA hi hpc h1
  | some p =>
    obtain ⟨keep, h1⟩ := ref_of_par hp
    obtain ⟨q, hq⟩ := hi.good.latest tx.node
    rcases choose_commit (ord := ord) hpc with hc | ⟨j, hj, _, hc⟩
    case inr => exact skip_stops hA hi hpc hj hc
    let why : Why n α := .commit tx old nx goal
    obtain ⟨L1, n1, i1, p1, m1⟩ := go (ord := ord) hi (by rw [hpc]; nofun) (m' := L.mem) (pc' := .climb why [(tx.node, L.mem.link tx.node)]) (by
      rw [hc, hpc]
      cases tx with
      | tree x f ops => have h1 : (L.mem.link x).content = .ref p keep := h1; simp only [step]; rw [h1]; rfl
      | single x f => have h1 : (L.mem.link x).content = .ref p keep := h1; simp only [step]; rw [h1]; rfl)
    refine stops_head n1 ?_
    have k1 : L1.marks = [] := by have := i1.loc.marks; rw [p1] at this; exact List.eq_nil_of_length_eq_zero this
    by_cases hw : (tx.isSingle || decide (q = old)) = true
    · obtain ⟨L4, ls, me, r4, s4, m4, p4, hseq, hme, hne, _, hnews, hcolv⟩ := reach_unbundle (ord := ord) (why := why)
        (fun es q' h => by
          have : q' = q := by rw [m1] at h; exact h.det hq
          subst this
          exact ite_eq_left (by simpa using hw)) i1.good (by rw [p1, m1]) (by rw [m1, hp]; nofun) (by rw [k1]; rfl)
      have hnd := hseq.nodup
      rw [List.map_append, List.nodup_append] at hnd
      have hnum : Num (fun _ _ => True) ls L4.news := by
        rw [hnews]
        cases ls with
        | nil => exact absurd rfl hne
        | cons l ls => exact ⟨trivial, num_any⟩
      obtain ⟨L5, ds, r5, i0, _, _, _, i5, _, i7, _, _, i10⟩ := walk (ord := ord) (m0 := L1.mem) (D := fun _ => False)
        p4 rfl hnum (by rw [s4.mem]; exact Cut.refl) (fun l hl => ⟨hseq.now l hl, id⟩) hnd.1 (by rw [m4, k1]; rfl) trivial hcolv
      rcases i10 with ⟨_, s, i11, _⟩ | ⟨i11, _⟩
      · exact stops_back.reach (r4.trans r5) (unb_last_stops hA (i1.reach (r4.trans r5)) i11 i0)
      · exact absurd trivial i11
    · obtain ⟨L2, up, es, q', r2, _, _, p2, l2, e2⟩ := reach_arrive (ord := ord) i1.good (why := why) (by rw [p1, m1]) (by rw [m1, hp]; nofun) (by rw [k1]; rfl)
      have : q' = q := by rw [m1] at l2; exact l2.det hq
      subst this
      have h3 : arrive why (es ++ [up.entry]) ⟨tx.node, L1.mem.link tx.node, q'⟩ = (.idle, .silent) := ite_eq_right (by simpa using hw)
      rw [h3] at e2
      exact stops_back.reach r2 (stops_last (next_eq (by rw [p2]; nofun) e2) tick_pc)

/-- From the middle of the walk up for the commit. -/
theorem climb_stops {tx : Tx n α} {goal} (hA0 : Aft ord t w tx goal) {L : Live n α} {old nx} (hi : Inv t w L) (h : (∃ path, L.pc = .climb (.commit tx old nx goal) path) ∨
    (∃ up es todo, L.pc = .check (.commit tx old nx goal) up es todo) ∨ ∃ es me, L.pc = .unbundle (.commit tx old nx goal) es me) : Stops ord L := by
  let why : Why n α := .commit tx old nx goal
  have hA : ∀ L, Inv t w L → L.pc = why.again → Stops ord L := fun L hi hpc => commit_stops hA0 hi hpc
  have hU : ∀ {es L me}, Inv t w L → L.pc = .unbundle why es me → Stops ord L := fun {es L me} => by
    refine unb_go (why := why) (s := me.wrap) stops_back (fun _ => hA) (fun s L me hi hpc hcol => unb_last_stops hA0 hi hpc hcol) ?_
    intro s L es me hi hpc hcol
    have hpc : L.pc = .unbundle why es me := hpc
    have hne : L.pc ≠ .idle := by rw [hpc]; nofun
    have hc : choose ord L = .collide := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
    cases es with
    | nil => exact stops_last (next_fail (ord := ord) hne (m' := L.mem) (pc' := .idle) (e := .silent) (by rw [hc, hpc]; rfl) (by rw [hpc]; rfl)) tick_pc
    | cons e es =>
      obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (m' := L.mem) (pc' := why.again) (by rw [hc, hpc]; rfl) (by rw [hpc]; rfl)
      exact stops_head h1 (hA _ h2 h3)
  have hK : ∀ L up es todo, Inv t w L → L.pc = .check why up es todo → Stops ord L := fun L up es todo hi hpc =>
    check_go stops_back hA (fun L L1 es me hi h1 h2 => by
      by_cases hm : (tx.isSingle || decide (me.pkt = old)) = true
      · have : arrive why es me = (.unbundle why es me, .silent) := ite_eq_left (by simpa using hm)
        rw [this] at h1 h2; exact stops_head h1 (hU (hi.next h1) h2)
      · have : arrive why es me = (.idle, .silent) := ite_eq_right (by simpa using hm)
        rw [this] at h1 h2; exact stops_last h1 h2) hi hpc
  rcases h with ⟨path, hpc⟩ | ⟨up, es, todo, hpc⟩ | ⟨es, me, hpc⟩
  · exact climb_go stops_back hA hK hi hpc
  · exact hK _ _ _ _ hi hpc
  · exact hU hi hpc

/-! ## The rest of the changes -/

/-- There are four places where going on with the rest of the changes can lead. -/
def Edits (tx : Tx n α) (old : Packet n α) (N : Nat) (pc : Pc n α) : Prop := pc = .idle ∨ (∃ nx, pc = .commit tx old nx .done) ∨
    (∃ nx path c ops, ops.length < N ∧ pc = .commit tx old old (.online ⟨old, nx, path, c, ops⟩)) ∨
    ∃ nx path c keep ops, ops.length < N ∧ pc = .release tx old nx path c keep ops
theorem edit_cases {tx : Tx n α} {old : Packet n α} : ∀ (ops : List (Op n α)) (nx : Packet n α), Edits tx old ops.length (edit tx old nx ops) := by
  intro ops
  induction ops with
  | nil => intro nx; exact .inr (.inl ⟨nx, rfl⟩)
  | cons op ops ih =>
    intro nx
    have up : ∀ nx', edit tx old nx (op :: ops) = edit tx old nx' ops → Edits tx old (op :: ops).length (edit tx old nx (op :: ops)) := fun nx' e => by
      rw [e]
      rcases ih nx' with h | h | ⟨nx2, path, c, ops', h1, h2⟩ | ⟨nx2, path, c, keep, ops', h1, h2⟩
      · exact Or.inl h
      · exact .inr (.inl h)
      · exact .inr (.inr (.inl ⟨nx2, path, c, ops', Nat.lt_succ_of_lt h1, h2⟩))
      · exact .inr (.inr (.inr ⟨nx2, path, c, keep, ops', Nat.lt_succ_of_lt h1, h2⟩))
    obtain ⟨path, act⟩ := op
    cases act with
    | insert c =>
      cases h : nx.edit (Packet.add c) path with
      | none => exact .inl (by simp only [edit, h])
      | some nx' => exact up nx' (by simp only [edit, h])
    | online c =>
      cases h : nx.edit (Packet.add c) path with
      | none => exact .inl (by simp only [edit, h])
      | some nx' =>
        by_cases hp : tx.placed (⟨path, .online c⟩ :: ops) path c = true
        · exact up nx' (by simp only [edit, h]; exact ite_eq_left hp)
        · exact .inr (.inr (.inl ⟨nx', path, c, ops, Nat.lt_succ_self _, by simp only [edit, h]; exact ite_eq_right hp⟩))
    | write S g =>
      by_cases h : ∀ d, S d = true → (nx.find d tx.node).isSome
      · cases h2 : g (nx.reads S tx.node) with
        | none => exact .inl (by simp only [edit, h2]; exact ite_eq_left h)
        | some v => exact up _ (by simp only [edit, h2]; exact ite_eq_left h)
      · exact .inl (by simp only [edit]; exact ite_eq_right h)
    | swap =>
      cases h : nx.edit (fun q => some (q.mark true)) path with
      | none => exact .inl (by simp only [edit, h])
      | some nx' => exact up nx' (by simp only [edit, h])
    | release c =>
      cases h : nx.edit (Packet.drop c) path with
      | none => exact .inl (by simp only [edit, h])
      | some nx' =>
        cases h2 : nx.slot path c with
        | no | null => exact up nx'.markKids (by simp only [edit, h, h2])
        | pkt keep =>
          have hr : edit tx old nx (⟨path, .release c⟩ :: ops) = .release tx old nx'.markKids path c keep ops ∨ edit tx old nx (⟨path, .release c⟩ :: ops) = .idle := by
            simp only [edit, h, h2]
            split
            · exact .inl rfl
            · split
              · exact .inl rfl
              · exact .inr rfl
          rcases hr with hr | hr
          · exact .inr (.inr (.inr ⟨_, path, c, keep, ops, Nat.lt_succ_self _, hr⟩))
          · exact .inl hr

/-- How many changes are left. -/
def rests : Goal n α → Nat
  | .done | .raise => 0
  | .unload u => u.ops.length
  | .online j | .attach j _ _ => j.ops.length

variable (ord t w) in
/-- With fewer than `N` changes left, going on with them gets to `idle`. -/
def Rest (tx : Tx n α) (N : Nat) : Prop := ∀ (L : Live n α) old nx ops, ops.length < N → Inv t w L → L.pc = edit tx old nx ops → Stops ord L

theorem Inv.not_crashed {L : Live n α} (h : Inv t w L) (hpc : L.pc = .crashed) : False := by
  obtain ⟨g, _, hp⟩ := h.good; rw [hpc] at hp; exact hp

theorem attach_stops {tx : Tx n α} {N} (hE : Rest ord t w tx N) {L : Live n α} {j : Job n α} {w' q} (hj : j.ops.length < N) (hi : Inv t w L) (hpc : L.pc = .attach tx j w' q) :
    Stops ord L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  by_cases hl : L.mem.link j.c = w'
  · cases he : j.new.edit (fun r => some (r.set j.c (.pkt q))) j.path with
    | none =>
      obtain ⟨L1, _, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .crashed) (by rw [hc, hpc]; simp only [step]; rw [ite_eq_left hl, he])
      exact (h2.not_crashed h3).elim
    | some nx =>
      obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (pc' := edit tx j.old nx j.ops) (by rw [hc, hpc]; simp only [step]; rw [ite_eq_left hl, he])
      exact stops_head h1 (hE _ _ _ _ hj h2 h3)
  · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .idle) (by rw [hc, hpc]; simp only [step]; exact ite_eq_right hl)
    exact stops_last h1 h3

theorem unload_stops {tx : Tx n α} {N} (hE : Rest ord t w tx N) {L : Live n α} {old} {u : Unload n α} (hj : u.ops.length < N) (hi : Inv t w L) (hpc : L.pc = .unload tx old u) :
    Stops ord L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  by_cases hl : L.mem.link u.c = u.wrap
  · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (pc' := edit tx old u.new u.ops) (by rw [hc, hpc]; simp only [step]; exact ite_eq_left hl)
    exact stops_head h1 (hE _ _ _ _ hj h2 h3)
  · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .idle) (by rw [hc, hpc]; simp only [step]; exact ite_eq_right hl)
    exact stops_last h1 h3

section
variable (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a)
include hrk hord

theorem gather_stops {tx : Tx n α} {N} (hE : Rest ord t w tx N) {L : Live n α} {j : Job n α} (hj : j.ops.length < N) (hi : Inv t w L) (hpc : L.pc = .gather tx j) : Stops ord L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have hmk : L.marks = [] := by have := hi.loc.marks; rw [hpc] at this; exact List.eq_nil_of_length_eq_zero this
  by_cases hcol : L.col = true
  · have hc : choose ord L = .collide := by unfold choose; rw [hpc]; exact ite_eq_left hcol
    obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := edit tx j.old j.new j.ops) (by rw [hc, hpc]; rfl)
    exact stops_head h1 (hE _ _ _ _ hj h2 h3)
  · obtain ⟨L1, r1, _, h2, h3, h4, h5⟩ := gather_all (Z := False) (x := j.c) (acts_all hrk hord _ _ (Nat.le_refl _)) hi.good.old False.elim False.elim
      L.mu (Nat.le_refl _) (.refl (ord := ord)) False.elim hi.good hi.loc.ser hmk hpc fun e => absurd e hcol
    have i1 := hi.reach r1
    refine stops_back.reach r1 ?_
    rcases h5 with ⟨q, h5⟩ | ⟨_, L2, h6, _, _, ⟨h7, _⟩ | ⟨h7, _⟩⟩
    · refine commit_stops (goal := .attach j (L1.mem.link j.c) q) ⟨fun L m x nx hi _ hpc => attach_stops (j := { j with old := nx.renew m.next [] }) hE hj hi hpc, nofun⟩ i1 h5
    · exact stops_head h6 (hE _ _ _ _ hj (i1.next h6) h7)
    · exact stops_last h6 h7

theorem aft_all {tx : Tx n α} {N} (hE : Rest ord t w tx N) {goal : Goal n α} (hj : rests goal < N) : Aft ord t w tx goal := by
  cases goal with
  | done => exact aft_done
  | raise => exact aft_raise
  | unload u => exact ⟨fun L m x nx hi _ hpc => unload_stops hE hj hi hpc, nofun⟩
  | online j =>
    exact ⟨fun L m x nx hi _ hpc => gather_stops hrk hord (j := { j with old := nx.renew m.next [] }) hE hj hi hpc,
      fun j' e L hi hpc => by cases e; exact hE _ _ _ _ hj hi hpc⟩
  | attach j w' q => exact ⟨fun L m x nx hi _ hpc => attach_stops (j := { j with old := nx.renew m.next [] }) hE hj hi hpc, nofun⟩

theorem release_stops {tx : Tx n α} {N} (hE : Rest ord t w tx N) {L : Live n α} {old nx path c keep ops} (hj : ops.length < N) (hi : Inv t w L)
    (hpc : L.pc = .release tx old nx path c keep ops) : Stops ord L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have idl : step L.mem L.pc (choose ord L) = some (L.mem, .idle, .silent) → Stops ord L := fun h => by
    obtain ⟨L1, h1, h2, h3, _⟩ := go hi hne h; exact stops_last h1 h3
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  have nop : (∀ s, old.slot path c ≠ .pkt s) → Stops ord L := fun h => by
    have hs : step L.mem L.pc (choose ord L) = if (L.mem.link c).content.left (dest tx.node path) keep then some (L.mem, edit tx old nx ops, .silent) else some (L.mem, .commit tx old old .raise, .silent) := by
      rw [hc, hpc]
      cases e : old.slot path c with
      | pkt s => exact absurd e (h s)
      | no | null => simp only [step, e]
    by_cases hl : (L.mem.link c).content.left (dest tx.node path) keep = true
    · obtain ⟨L1, h1, h2, h3, _⟩ := go hi hne (hs.trans (ite_eq_left hl)); exact stops_head h1 (hE _ _ _ _ hj h2 h3)
    · obtain ⟨L1, h1, h2, h3, _⟩ := go hi hne (hs.trans (ite_eq_right hl)); exact stops_head h1 (commit_stops aft_raise h2 h3)
  cases hsl : old.slot path c with
  | no | null => exact nop fun s e => by rw [hsl] at e; cases e
  | pkt s =>
    by_cases hl : (L.mem.link c).content.inside (dest tx.node path) keep = true
    · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .commit tx old old (.unload ⟨dest tx.node path, c, L.mem.link c, keep, nx, ops, path⟩))
        (by rw [hc, hpc]; simp only [step]; rw [hsl]; exact ite_eq_left hl)
      exact stops_head h1 (commit_stops (aft_all hrk hord (goal := .unload ⟨dest tx.node path, c, L.mem.link c, keep, nx, ops, path⟩) hE hj) h2 h3)
    · exact idl (by rw [hc, hpc]; simp only [step]; rw [hsl]; exact ite_eq_right hl)

theorem rest_all {tx : Tx n α} : ∀ N, Rest ord t w tx N := by
  intro N
  induction N with
  | zero => exact fun _ _ _ _ h => absurd h (Nat.not_lt_zero _)
  | succ N ih =>
    intro L old nx ops hl hi hpc
    rcases edit_cases (tx := tx) (old := old) ops nx with h | ⟨nx', h⟩ | ⟨nx', path, c, ops', h1, h⟩ | ⟨nx', path, c, keep, ops', h1, h⟩ <;> rw [h] at hpc
    · exact stops_idle hpc
    · exact commit_stops aft_done hi hpc
    · exact commit_stops (aft_all hrk hord ih (Nat.lt_of_lt_of_le h1 (Nat.le_of_lt_succ hl))) hi hpc
    · exact release_stops hrk hord ih (Nat.lt_of_lt_of_le h1 (Nat.le_of_lt_succ hl)) hi hpc

theorem aft {tx : Tx n α} {goal : Goal n α} : Aft ord t w tx goal := aft_all hrk hord (rest_all hrk hord _) (Nat.lt_succ_self _)
theorem begin_stops {tx : Tx n α} {L : Live n α} {q} (hi : Inv t w L) (hpc : L.pc = (begin tx q).1) : Stops ord L := by
  cases tx with
  | tree x f ops => exact rest_all hrk hord _ L _ _ ops (Nat.lt_succ_self _) hi hpc
  | single x f => exact commit_stops aft_done hi hpc

/-- Whatever the outermost one is, on return from `bundle()` it gets to `idle`. -/
theorem up_stops {tx : Tx n α} {outer : Caller n α} : Up ord t w (Stops ord) tx outer := by
  refine up_root stops_back hrk hord ?_
  have : (∃ j, Caller.root outer = .online j) ∨ Caller.root outer = .snapshot := by
    induction outer with
    | snapshot => exact .inr rfl
    | online j => exact .inl ⟨j, rfl⟩
    | bundle _ _ ih => exact ih
  rcases this with ⟨j, h⟩ | h <;> rw [h]
  · exact ⟨fun L hi hpc => gather_stops hrk hord (rest_all hrk hord _) (Nat.lt_succ_self _) hi hpc,
      fun L L1 x wx q hi h1 h2 => stops_head h1 (commit_stops (aft hrk hord) (hi.next h1) h2)⟩
  · refine ⟨fun L hi hpc => ?_, fun L L1 x wx q hi h1 h2 => stops_head h1 (begin_stops hrk hord ⟨hi.good.next' h1 (by cases tx <;> nofun), hi.loc.next hi.good h1⟩ h2)⟩
    obtain ⟨L1, r1, L2, q, h2, h3⟩ := trying_gets hrk hord hi (tx := tx) (by rw [hpc]; exact rfl)
    have i1 := hi.reach r1
    exact stops_back.reach r1 (stops_head h2 (begin_stops hrk hord ⟨i1.good.next' h2 nofun, i1.loc.next i1.good h2⟩ h3))

/-- From the middle of taking out the child to insert online. -/
theorem online_stops {tx : Tx n α} {j : Job n α} {L : Live n α} (hi : Inv t w L) (h : (∃ path, L.pc = .climb (.online tx j) path) ∨
    (∃ up es todo, L.pc = .check (.online tx j) up es todo) ∨ ∃ es me, L.pc = .unbundle (.online tx j) es me) : Stops ord L := by
  have hA : ∀ L, Inv t w L → L.pc = (Why.online tx j).again → Stops ord L := (up_stops (outer := .online j) hrk hord).give
  have hU : ∀ {es L me}, Inv t w L → L.pc = .unbundle (.online tx j) es me → Stops ord L := fun {es L me} => by
    refine unb_go (why := .online tx j) (s := me.wrap) stops_back (fun _ => hA) ?_ ?_
    · intro s L me hi hpc hcol
      have hpc : L.pc = .unbundle (.online tx j) [] me := hpc
      have hne : L.pc ≠ .idle := by rw [hpc]; nofun
      have hc : choose ord L = .ok := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
      by_cases hl : L.mem.link me.node = me.wrap
      · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem.set me.node (.own me.pkt)) (pc' := gathered tx j ((L.mem.set me.node (.own me.pkt)).link j.c) me.pkt)
          (by rw [hc, hpc]; simp only [step]; exact ite_eq_left hl)
        refine stops_head h1 ?_
        unfold gathered at h3
        split at h3
        · exact enter_ends stops_back hrk hord (up_stops hrk hord) h2 h3
        · exact commit_stops (aft hrk hord) h2 h3
      · obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (m' := L.mem) (pc' := .gather tx j)
          (by rw [hc, hpc]; simp only [step]; exact ite_eq_right hl) (by rw [hpc]; rfl)
        exact stops_head h1 (hA _ h2 h3)
    · intro s L es me hi hpc hcol
      have hpc : L.pc = .unbundle (.online tx j) es me := hpc
      have hne : L.pc ≠ .idle := by rw [hpc]; nofun
      have hc : choose ord L = .collide := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
      obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (m' := L.mem) (pc' := .gather tx j) (by rw [hc, hpc]; rfl) (by rw [hpc]; rfl)
      exact stops_head h1 (hA _ h2 h3)
  have hK : ∀ L up es todo, Inv t w L → L.pc = .check (.online tx j) up es todo → Stops ord L := fun L up es todo hi hpc =>
    check_go stops_back hA (fun L L1 es me hi h1 h2 => stops_head h1 (hU (hi.next h1) h2)) hi hpc
  rcases h with ⟨path, hpc⟩ | ⟨up, es, todo, hpc⟩ | ⟨es, me, hpc⟩
  · exact climb_go stops_back hA hK hi hpc
  · exact hK _ _ _ _ hi hpc
  · exact hU hi hpc

/-- **From anywhere, and with any transaction, it is `idle` some day.** -/
theorem all_stops {L : Live n α} (hi : Inv t w L) : Stops ord L := by
  have tr : ∀ tx, Trying tx L.pc → Stops ord L := fun tx h => by
    obtain ⟨L1, r1, L2, q, h2, h3⟩ := trying_gets hrk hord hi h
    have i1 := hi.reach r1
    exact stops_back.reach r1 (stops_head h2 (begin_stops hrk hord ⟨i1.good.next' h2 nofun, i1.loc.next i1.good h2⟩ h3))
  have via : ∀ {why : Why n α}, ((∃ path, L.pc = .climb why path) ∨ (∃ up es todo, L.pc = .check why up es todo) ∨
      ∃ es me, L.pc = .unbundle why es me) → Stops ord L := fun {why} h => by
    cases why with
    | snapshot tx | promote tx => exact tr tx (by rcases h with ⟨_, h⟩ | ⟨_, _, _, h⟩ | ⟨_, _, h⟩ <;> (rw [h]; exact rfl))
    | collect tx outer F c wc =>
      exact collect_go stops_back hrk hord (up_stops hrk hord) (fun L s w' sl _ hi hpc => col_ends stops_back hrk hord (up_stops hrk hord) _ _ hi hpc) hi h
    | commit tx old nx goal => exact climb_stops (aft hrk hord) hi h
    | online tx j => exact online_stops hrk hord hi h
  cases hpc : L.pc with
  | idle => exact stops_idle hpc
  | crashed => exact (hi.not_crashed hpc).elim
  | snapshot tx => exact tr tx (by rw [hpc]; exact rfl)
  | enter tx outer x wx => exact enter_ends stops_back hrk hord (up_stops hrk hord) hi hpc
  | collect tx outer F => exact col_ends stops_back hrk hord (up_stops hrk hord) _ _ hi hpc
  | phase3 tx outer F => exact phase3_ends stops_back hrk hord (up_stops hrk hord) _ (Nat.le_refl _) hi hpc
  | disturbed tx F outer => exact dis_ends stops_back hrk hord (up_stops hrk hord) hi hpc
  | release tx old nx path c keep ops => exact release_stops hrk hord (rest_all hrk hord _) (Nat.lt_succ_self _) hi hpc
  | commit tx old nx goal => exact commit_stops (aft hrk hord) hi hpc
  | unload tx old u => exact unload_stops (rest_all hrk hord _) (Nat.lt_succ_self _) hi hpc
  | gather tx j => exact gather_stops hrk hord (rest_all hrk hord _) (Nat.lt_succ_self _) hi hpc
  | attach tx j w' q => exact attach_stops (rest_all hrk hord _) (Nat.lt_succ_self _) hi hpc
  | climb why path => exact via (.inl ⟨_, hpc⟩)
  | check why up es todo => exact via (.inr (.inl ⟨_, _, _, hpc⟩))
  | unbundle why es me => exact via (.inr (.inr ⟨_, _, hpc⟩))
end
end KameLive
