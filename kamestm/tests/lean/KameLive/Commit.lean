import KameLive.Root
/-!
Proof (13): the commit after the `Snapshot`, and the connection to the `Run` of `KameDag`.  No need to read this; Lean
checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-- The node has its own packet, the same as at the `Snapshot` (for a `SingleTransaction`, with the same value): the
commit succeeds. -/
theorem commit_own {tx : Tx n α} {L : Live n α} {old next q} (hpc : L.pc = .commit tx old next .done) (hq : (L.mem.link tx.node).content = .own q)
    (h : q = old) : ∃ L1, KameLive.next ord L = some (L1, .commit tx) := by
  subst h
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  cases tx with
  | tree x f ops =>
    have hq : (L.mem.link x).content = .own q := hq
    refine ⟨_, next_eq (m' := L.mem.set x (.own next)) (pc' := .idle) (by rw [hpc]; nofun) ?_⟩
    rw [hc, hpc]; simp only [step]; rw [hq]; exact ite_eq_left rfl
  | single x f =>
    have hq : (L.mem.link x).content = .own q := hq
    refine ⟨_, next_eq (m' := L.mem.set x (.own (q.setVal (f.write q.val q.val)))) (pc' := .idle) (by rw [hpc]; nofun) ?_⟩
    rw [hc, hpc]; simp only [step]; rw [hq]; exact ite_eq_left (f.refl _)

theorem num_any {ser : Fin n → Nat} {top : Nat} : ∀ {ls : List (Level n α)} {l}, Num (fun _ _ => True) ls (renumber ser top ((l :: ls).map Level.entry)) := by
  intro ls
  induction ls with
  | nil => intros; trivial
  | cons l1 ls ih => intro l; exact ⟨trivial, ih⟩

/-- After the `Snapshot`, a thread alone can commit. -/
theorem commit_alone {tx : Tx n α} {L : Live n α} {old next} (hg : Good t w L) (hpc : L.pc = .commit tx old next .done)
    (hq : Latest L.mem tx.node old) : ∃ L1 L2, Reach ord L L1 ∧ KameLive.next ord L1 = some (L2, .commit tx) := by
  cases hp : par L.mem tx.node with
  | none =>
    obtain ⟨q, h1⟩ := own_of_par hp
    obtain ⟨L1, h2⟩ := commit_own (ord := ord) hpc h1 (Latest.det (.own h1) hq)
    exact ⟨L, L1, .refl, h2⟩
  | some p =>
    obtain ⟨keep, h1⟩ := ref_of_par hp
    have hc : choose ord L = .ok := by unfold choose; rw [hpc]
    let why : Why n α := .commit tx old next .done
    have hs : step L.mem L.pc (choose ord L) = some (L.mem, .climb why [(tx.node, L.mem.link tx.node)], .silent) := by
      rw [hc, hpc]
      cases tx with
      | tree x f ops => have h1 : (L.mem.link x).content = .ref p keep := h1; simp only [step]; rw [h1]; rfl
      | single x f => have h1 : (L.mem.link x).content = .ref p keep := h1; simp only [step]; rw [h1]; rfl
    have hn := next_eq (ord := ord) (by rw [hpc]; nofun) hs
    generalize hL1 : tick L (choose ord L) L.mem (.climb why [(tx.node, L.mem.link tx.node)]) = L1 at hn
    have h2 : L1.mem = L.mem ∧ L1.marks = [] ∧ L1.pc = .climb why [(tx.node, L.mem.link tx.node)] := by
      subst hL1; refine ⟨tick_mem, ?_, tick_pc⟩
      rw [hc]; unfold tick; rw [hpc]; exact List.drop_length
    obtain ⟨m1, k1, p1⟩ := h2
    have hg1 := hg.next hn
    obtain ⟨L4, ls, me, r4, s4, m4, p4, hseq, hme, hne, _, hnews, hcolv⟩ := reach_unbundle (ord := ord) (why := why)
      (fun es q h => by
        have : q = old := by rw [m1] at h; exact h.det hq
        subst this
        exact ite_eq_left (by simp)) hg1 (by rw [p1, m1]) (by rw [m1, hp]; nofun) (by rw [k1]; rfl)
    have hnd := hseq.nodup
    rw [List.map_append, List.nodup_append] at hnd
    have hcls : ∀ l ∈ ls, l.node ≠ me.node := fun l hl => hnd.2.2 _ (List.mem_map_of_mem hl) _ (by simp)
    have hnum : Num (fun _ _ => True) ls L4.news := by
      rw [hnews]
      cases ls with
      | nil => exact absurd rfl hne
      | cons l ls => exact ⟨trivial, num_any⟩
    obtain ⟨L5, ds, r5, i0, _, _, _, i5, _, i7, _, _, i10⟩ := walk (ord := ord) (m0 := L1.mem) (D := fun _ => False)
      p4 rfl hnum (by rw [s4.mem]; exact Cut.refl) (fun l hl => ⟨hseq.now l hl, id⟩) hnd.1 (by rw [m4, k1]; rfl) trivial hcolv
    rcases i10 with ⟨rfl, s, i11, _⟩ | ⟨i11, _⟩
    · have i7 : Cut L1.mem L5.mem (fun b => ∃ l ∈ ds, l.node = b) := i7.congr fun b => by simp
      have hw : L5.mem.link me.node = me.wrap := (i7.off _ fun ⟨l, h1, h2⟩ => hcls l h1 h2).trans hseq.me.1
      have i11 : L5.pc = .unbundle why [] me := i11
      have hc5 : choose ord L5 = .ok := by unfold choose; rw [i11]; exact ite_eq_right (by rw [i0]; nofun)
      have hr5 : Reach ord L L5 := (Reach.head hn r4).trans r5
      have hold : me.pkt = old := by have := hseq.me.2; rw [hme, m1] at this; exact this.det hq
      cases tx with
      | tree x f ops =>
        refine ⟨L5, _, hr5, next_eq (m' := L5.mem.set me.node (.own next)) (pc' := .idle) (by rw [i11]; nofun) ?_⟩
        rw [hc5, i11]; simp only [step, why]; exact ite_eq_left hw
      | single x f =>
        have hs5 : step L5.mem L5.pc (choose ord L5) = some (L5.mem.set me.node (.own me.pkt), .commit (.single x f) old next .done, .silent) := by
          rw [hc5, i11]; simp only [step, why]; exact ite_eq_left hw
        have hn5 := next_eq (ord := ord) (by rw [i11]; nofun) hs5
        obtain ⟨L7, h7⟩ := commit_own (ord := ord) (L := tick L5 (choose ord L5) (L5.mem.set me.node (.own me.pkt)) (.commit (.single x f) old next .done))
          (tx := .single x f) (q := me.pkt) tick_pc (by rw [tick_mem, ← hme, set_same]) hold
        exact ⟨_, L7, hr5.trans (.one hn5), h7⟩
    · exact absurd trivial i11

/-! ## To the `Run` of `KameDag` -/

variable {v : Fin n → α} {K : Fin n → Fin n → Bool}

theorem next_step {L L1 : Live n α} {e} (h : next ord L = some (L1, e)) : ∃ ch, step L.mem L.pc ch = some (L1.mem, L1.pc, e) := by
  unfold next at h
  split at h
  · cases h
  · split at h
    · rename_i h'; cases h; exact ⟨_, by rw [tick_mem, tick_pc]; exact h'⟩
    · cases h' : step L.mem L.pc .fail with
      | none => rw [h'] at h; cases h
      | some r =>
        obtain ⟨m', pc', e'⟩ := r
        rw [h'] at h; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨h1, h2⟩ := h; subst h1; subst h2
        exact ⟨_, by rw [tick_mem, tick_pc]; exact h'⟩

/-- `L` is the shared memory of `s` with the thread `t`. -/
def Of (s : State n k α) (t : Fin k) (L : Live n α) : Prop := L.mem = s.mem ∧ L.pc = s.pc t

theorem Of.next {es} {s : State n k α} {L L1 : Live n α} {e} (h : Of s t L) (hr : Run v K es s) (hn : next ord L = some (L1, e)) :
    ∃ s1, Run v K ((t, e) :: es) s1 ∧ Of s1 t L1 ∧ ∀ t', t' ≠ t → s1.pc t' = s.pc t' := by
  obtain ⟨ch, h1⟩ := next_step hn
  refine ⟨⟨L1.mem, upd s.pc t L1.pc⟩, .step hr ⟨ch, L1.pc, by rw [← h.1, ← h.2]; exact h1, rfl⟩, ⟨rfl, ?_⟩, fun t' ht => upd_ne _ _ ht⟩
  show L1.pc = upd s.pc t L1.pc t
  rw [upd_same]

theorem Of.reach {es} {s : State n k α} {L L1 : Live n α} (h : Of s t L) (hr : Run v K es s) (hn : Reach ord L L1) :
    ∃ m s1, Run v K (List.replicate m (t, .silent) ++ es) s1 ∧ Of s1 t L1 ∧ ∀ t', t' ≠ t → s1.pc t' = s.pc t' := by
  induction hn generalizing es s with
  | refl => exact ⟨0, s, hr, h, fun _ _ => rfl⟩
  | head h1 _ ih =>
    obtain ⟨s1, r1, o1, e1⟩ := h.next hr h1
    obtain ⟨m, s2, r2, o2, e2⟩ := ih o1 r1
    refine ⟨m + 1, s2, ?_, o2, fun t' ht => (e2 t' ht).trans (e1 t' ht)⟩
    have : List.replicate (m + 1) (t, Event.silent) ++ es = List.replicate m (t, Event.silent) ++ (t, Event.silent) :: es := by
      rw [List.replicate_succ', List.append_assoc]; rfl
    rw [this]; exact r2

/-! ## Without a cycle there is a rank -/

theorem World.path_cons {w : World n α} {a c : Fin n} (h : w.kid a c = true) {d} (hd : w.below c d) : w.below a d := by
  obtain ⟨l, h1, h2⟩ := hd; exact ⟨c :: l, ⟨h, h1⟩, h2⟩

theorem exists_rank {w : World n α} (h : ∀ a c, w.kid a c = true → ¬ w.below c a) : ∃ rk : Fin n → Nat, ∀ a c, w.kid a c = true → rk c < rk a := by
  refine ⟨fun a => ((List.finRange n).map fun d => one (w.below a d)).sum, fun a c hc => ?_⟩
  refine sum_lt (b := a) ?_ (List.mem_finRange a) fun d _ => one_le fun hd => World.path_cons hc hd
  show one _ < one _
  rw [one_false (h a c hc), one_true (P := w.below a a) ⟨[], trivial, rfl⟩]; exact Nat.one_pos
end KameLive
