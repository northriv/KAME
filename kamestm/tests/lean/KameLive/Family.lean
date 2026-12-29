import KameLive.Look
/-!
Proof (31): several threads together, when the others do not write to the nodes that they look at.  No need to read
this; Lean checks it.

`Sim` (Follow.lean) is for one thread that takes the steps of the C++.  Here the threads in `F` take any steps that
`KameDag` allows, and write to nodes that the others of them look at.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {t u : Fin k}

/-- Any step is the same when the nodes that it looks at are. -/
theorem any_near {S : Fin n → Prop} {L M : Live n α} (h : Near S L M) {ch} (hu : ∀ a, Touches ord L.pc ch a → S a)
    (hst : ∀ why es me, L.pc = .unbundle why es me → me.node = why.start)
    (hck : ∀ why up es todo, L.pc = .check why up es todo → ∃ x ∈ todo, x.1 = why.start)
    {m2 pc' e} (hn : step M.mem L.pc ch = some (m2, pc', e)) :
    ∃ m1, step L.mem L.pc ch = some (m1, pc', e) ∧ Near S (tick L ch m1 pc') (tick M ch m2 pc') := by
  have h3 := step_near ⟨h.next, h.link⟩ (fun a ha => hu a (.inl ha)) (ch := ch)
    (fun tx outer F c _ h2 => hu c (.inr (h2.imp (fun h => h) (fun h => h)))) hst
  rw [hn] at h3
  cases h4 : step L.mem L.pc ch with
  | none => rw [h4] at h3; exact h3.elim
  | some r =>
    obtain ⟨m1, p1⟩ := r
    rw [h4] at h3
    obtain ⟨h5, h6⟩ := h3
    dsimp only at h6; subst h6
    refine ⟨m1, rfl, tick_near h h5 fun why up es todo hpc why' es' me' he => ?_⟩
    subst he; rw [hpc] at h4
    obtain ⟨rfl, rfl⟩ := check_unbundle h4
    obtain ⟨x, hx, e2⟩ := hck _ _ _ _ hpc
    rw [hpc] at hu
    refine ⟨hu _ (.inl (.inr (.inr ⟨x, hx, e2.symm⟩))), fun e he => ?_⟩
    rcases List.mem_append.mp he with he | he
    · exact hu _ (.inl (.inr (.inl ⟨e, he, rfl⟩)))
    · rw [List.mem_singleton.mp he]; exact hu _ (.inl (.inl rfl))

/-- The real `M` matches `G`, where only the threads in `F` move. -/
def GSim (F : Fin k → Prop) (S : Fin n → Prop) (G M : All n k α) : Prop := ∃ ρ σ : Nat → Nat, Map ρ ∧ Map σ ∧ (∀ i, i < G.mem.next → ρ i < M.mem.next) ∧
  (∀ i, i < G.fresh → σ i < M.fresh) ∧ (∀ u, F u → M.th u = (rLive ρ σ (G.at u)).toTh) ∧ (∀ a, S a → M.mem.link a = rW ρ (G.mem.link a)) ∧
  ∀ a, S a → M.ser a = σ (G.ser a)

theorem GSim.refl {F : Fin k → Prop} {S : Fin n → Prop} {G : All n k α} (t : Fin k) : GSim F S G G :=
  ⟨id, id, ⟨fun _ _ h => h, rfl⟩, ⟨fun _ _ h => h, rfl⟩, fun _ h => h, fun _ h => h, fun u _ => (rTh_id (L := G.at u)).2.symm, fun _ _ => ((rTh_id (L := G.at t)).1 _).symm, fun _ _ => rfl⟩

theorem GSim.other {F : Fin k → Prop} {S : Fin n → Prop} {G M M' : All n k α} (h : GSim F S G M) (h1 : ∀ u, F u → M'.th u = M.th u) (h2 : M.mem.next ≤ M'.mem.next)
    (h3 : M.fresh ≤ M'.fresh) (h4 : ∀ a, S a → M'.mem.link a = M.mem.link a) (h5 : ∀ a, S a → M'.ser a = M.ser a) : GSim F S G M' := by
  obtain ⟨ρ, σ, a1, a3, a2, a4, a6, a7, a8⟩ := h
  exact ⟨ρ, σ, a1, a3, fun i hi => Nat.lt_of_lt_of_le (a2 i hi) h2, fun i hi => Nat.lt_of_lt_of_le (a4 i hi) h3, fun u hu => (h1 u hu).trans (a6 u hu),
    fun a ha => (h4 a ha).trans (a7 a ha), fun a ha => (h5 a ha).trans (a8 a ha)⟩

theorem touches_re {ρ : Nat → Nat} {pc : Pc n α} {ch a} : Touches ord (rPc ρ pc) ch a ↔ Touches ord pc ch a := or_congr uses_re .rfl

theorem GSim.step (x : Fin n) {F : Fin k → Prop} {S : Fin n → Prop} {v : Fin n → α} {K : Fin n → Fin n → Bool} {es} {G M M' : All n k α} (h : GSim F S G M) (hr : LRun v K es G)
    (hF : F u) {ch e} (hu : ∀ a, Touches ord (M.th u).pc ch a → S a) (hs : LStepBy ch u M e M') :
    ∃ ρ e' G', LStepBy ch u G e' G' ∧ e = rV ρ e' ∧ Map ρ ∧ GSim F S G' M' ∧ (M.th u).pc = rPc ρ (G.th u).pc ∧
      ∀ a, S a → M.mem.link a = rW ρ (G.mem.link a) := by
  obtain ⟨ρ, σ, a1, a3, a2, a4, a6, a7, a8⟩ := h
  have hi := lrun_inv hr
  have ho := lrun_old hr
  let ρ' := ext ρ G.mem.next M.mem.next
  let σ' := ext σ G.fresh M.fresh
  have r1 : ∀ i, i < G.mem.next → ρ i = ρ' i := fun i h => (ext_lt h).symm
  have r2 : ∀ i, i < G.fresh → σ i = σ' i := fun i h => (ext_lt h).symm
  have h0 : 0 < G.fresh := Nat.lt_of_le_of_lt (Nat.zero_le _) (hi u).loc.ser.2
  obtain ⟨g, hm, hp⟩ := (hi u).good
  have hn0 : 0 < G.mem.next := Nat.lt_of_le_of_lt (Nat.zero_le _) (hm.old x)
  have b2 : Map σ' := ⟨ext_inj a3.inj a4, (r2 0 h0).symm.trans a3.zero⟩
  obtain ⟨m2, pc2, b, hst, rfl⟩ := hs
  have b1 : Map ρ' := ⟨ext_inj a1.inj a2, (r1 0 hn0).symm.trans a1.zero⟩
  have hth : ∀ u', (rLive ρ' σ' (G.at u')).toTh = (rLive ρ σ (G.at u')).toTh := fun u' => by
    show ({ pc := rPc ρ' (G.at u').pc, me := σ' (G.at u').me, news := (G.at u').news.map σ', col := (G.at u').col, moved := (G.at u').moved, marks := (G.at u').marks, passes := (G.at u').passes } : Th n α) =
      { pc := rPc ρ (G.at u').pc, me := σ (G.at u').me, news := (G.at u').news.map σ, col := (G.at u').col, moved := (G.at u').moved, marks := (G.at u').marks, passes := (G.at u').passes }
    rw [(ho u').2 ρ ρ' a1 b1 r1, r2 _ (hi u').loc.ser.2, List.map_congr_left fun v hv => r2 v ((hi u').loc.news v hv)]
  have hN : Near S (rLive ρ' σ' (G.at u)) (M.at u) :=
    ⟨(a6 u hF).trans (hth u).symm, ext_self.symm, ext_self.symm, fun a ha => (a7 a ha).trans ((ho u).1 ρ ρ' a1 b1 r1 a),
      fun a ha => (a8 a ha).trans (r2 _ ((hi u).loc.ser.1 a))⟩
  have hpc : (M.th u).pc = rPc ρ' (G.th u).pc := congrArg Th.pc hN.th
  rw [hpc] at hst hu
  obtain ⟨m1, h1, h2⟩ := any_near hN hu
    (fun why es me he => by
      have he : rPc ρ' (G.th u).pc = _ := he
      cases hq : (G.th u).pc <;> rw [hq] at he <;> cases he
      rw [start_re]; have h := pcInv_start hp _ _ _ hq; exact h)
    (fun why up es todo he => by
      have he : rPc ρ' (G.th u).pc = _ := he
      cases hq : (G.th u).pc <;> rw [hq] at he <;> cases he
      rw [show (G.at u).pc = _ from hq] at hp
      obtain ⟨_, h3, h4, _⟩ := hp
      obtain ⟨x, h5, h6⟩ := route_start h3 h4
      exact ⟨_, List.mem_map_of_mem h5, by rw [start_re]; exact h6⟩) hst
  have h3 : (KameDag.step G.mem (G.th u).pc ch).map (rR ρ' G.mem) = some (m1, pc2, e) := (step_re b1.inj b1.zero ch).symm.trans h1
  cases h4 : KameDag.step G.mem (G.th u).pc ch with
  | none => rw [h4] at h3; cases h3
  | some r =>
    obtain ⟨m0, pc0, e0⟩ := r
    rw [h4] at h3; cases h3
    have c1 := step_next h4
    have c2 : G.fresh ≤ (tick (G.at u) ch m0 pc0).fresh := tick_fresh (L := G.at u)
    have h5 : nx ρ' G.mem m0 = ρ' m0.next := by
      unfold nx
      rcases step_one h4 with h5 | h5
      · rw [ite_eq_left h5, h5]
      · rw [ite_eq_right (by omega), h5]; exact ext_succ.symm
    have h6 : tick (rLive ρ' σ' (G.at u)) ch (rM ρ' (ρ' m0.next) m0) (rPc ρ' pc0) = rLive ρ' σ' (tick (G.at u) ch m0 pc0) := tick_re b1.inj b2.inj b2.zero ext_succ
    have h2 : Near S (tick (rLive ρ' σ' (G.at u)) ch (rM ρ' (nx ρ' G.mem m0) m0) (rPc ρ' pc0)) (tick (M.at u) ch m2 (rPc ρ' pc0)) := h2
    rw [h5, h6] at h2
    have h7 : (tick (G.at u) ch m0 pc0).mem = m0 := tick_mem
    refine ⟨ρ', e0, _, ⟨m0, pc0, b, h4, rfl⟩, rfl, b1, ⟨ρ', σ', b1, b2, fun i hi => ?_, fun i hi => ?_, fun u' hu' => ?_, h2.link, h2.ser⟩, hpc, hN.link⟩
    · rw [show (tick (M.at u) ch m2 (rPc ρ' pc0)).mem.next = ρ' (tick (G.at u) ch m0 pc0).mem.next from h2.next]
      exact ext_mono a2 hi (by rw [h7]; exact c1)
    · rw [show (tick (M.at u) ch m2 (rPc ρ' pc0)).fresh = σ' (tick (G.at u) ch m0 pc0).fresh from h2.fresh]; exact ext_mono a4 hi c2
    · by_cases e : u' = u
      · subst e
        dsimp only [All.at]; rw [upd_same, upd_same]
        exact congrArg (fun T : Th n α => { T with col := b }) h2.th
      · dsimp only [All.at]; rw [upd_ne _ _ e, upd_ne _ _ e]; exact (a6 u' hu').trans (hth u').symm

/-! ## The run in which only the threads in `F` go on -/

theorem _root_.KameDag.MemInv.inside' {m : Mem n α} {g : Ghost n k} {w : World n α} (hm : MemInv m g w) {x} {q : Packet n α} (h : Latest m x q) (hs : Settled m g x q) :
    ∀ l r, q.get l = some r → Latest m (dest x l) r ∧ Settled m g (dest x l) r := by
  intro l
  induction l using snoc_ind with
  | h0 => intro r h'; simp at h'; subst h'; exact ⟨h, hs⟩
  | h1 l c ih =>
    intro r h'
    obtain ⟨r0, h1, h2⟩ := get_snoc_some h'
    obtain ⟨h3, h4⟩ := ih r0 h1
    obtain ⟨⟨keep, h5⟩, _⟩ := h4 c r h2
    have h6 : Latest m (dest x (l ++ [c])) r := by rw [dest_snoc]; exact .inside h5 h3 h2
    exact ⟨h6, hm.settled _ _ h6 (.inr ⟨_, _, by rw [dest_snoc]; exact h5⟩)⟩

/-- One after another, with what is known up to there. -/
theorem chain {γ : Type} {P : Nat → γ → Prop} {Q : Nat → γ → γ → Prop} {b : γ} (h0 : P 0 b) (hs : ∀ i b, P i b → ∃ b', P (i + 1) b' ∧ Q i b b') :
    ∃ f : Nat → γ, f 0 = b ∧ ∀ i, P i (f i) ∧ Q i (f i) (f (i + 1)) := by
  let g : (i : Nat) → { b // P i b } := fun i => Nat.rec ⟨b, h0⟩ (fun i x => ⟨(hs i x.1 x.2).choose, (hs i x.1 x.2).choose_spec.1⟩) i
  exact ⟨fun i => (g i).1, rfl, fun i => ⟨(g i).2, (hs i (g i).1 (g i).2).choose_spec.2⟩⟩

section
variable {v : Fin n → α} {K : Fin n → Fin n → Bool} {H : History k v K} {F : Fin k → Prop} {S : Fin n → Prop} {T : Nat}

/-- Up to `T` it is `H`.  After that, only the threads in `F` move, and do the same as in `H`. -/
structure FamRun (H : History k v K) (F : Fin k → Prop) (S : Fin n → Prop) (T : Nat) where
  G : Nat → All n k α
  es : Nat → List (Fin k × Event n α)
  run : ∀ i, LRun v K (es i) (G i)
  other : ∀ i, T ≤ i → ¬ F (H.who i) → es (i + 1) = es i
  mine : ∀ i, T ≤ i → F (H.who i) → ∃ ρ e, Map ρ ∧ LStepBy (H.ch i) (H.who i) (G i) e (G (i + 1)) ∧ es (i + 1) = (H.who i, e) :: es i ∧ H.ev i = rV ρ e ∧
    ((H.r i).th (H.who i)).pc = rPc ρ ((G i).th (H.who i)).pc ∧ ∀ a, S a → (H.r i).mem.link a = rW ρ ((G i).mem.link a)

theorem exists_fam (x : Fin n) (hS : ∀ i, T ≤ i → F (H.who i) → ∀ a, Touches ord ((H.r i).th (H.who i)).pc (H.ch i) a → S a)
    (hq : ∀ i, T ≤ i → ¬ F (H.who i) → ∀ a, S a → (H.r (i + 1)).mem.link a = (H.r i).mem.link a ∧ (H.r (i + 1)).ser a = (H.r i).ser a) :
    Nonempty (FamRun H F S T) := by
  let P : Nat → All n k α × List (Fin k × Event n α) → Prop := fun i b => LRun v K b.2 b.1 ∧ (i ≤ T → b = (H.r i, H.events i)) ∧ (T ≤ i → GSim F S b.1 (H.r i))
  let Q : Nat → All n k α × List (Fin k × Event n α) → All n k α × List (Fin k × Event n α) → Prop := fun i b b' => T ≤ i → (¬ F (H.who i) → b'.2 = b.2) ∧
    (F (H.who i) → ∃ ρ e, Map ρ ∧ LStepBy (H.ch i) (H.who i) b.1 e b'.1 ∧ b'.2 = (H.who i, e) :: b.2 ∧ H.ev i = rV ρ e ∧
      ((H.r i).th (H.who i)).pc = rPc ρ (b.1.th (H.who i)).pc ∧ ∀ a, S a → (H.r i).mem.link a = rW ρ (b.1.mem.link a))
  obtain ⟨f, _, h⟩ := chain (P := P) (Q := Q) (b := (H.r 0, H.events 0)) ⟨hist_run 0, fun _ => rfl, fun h => .refl (H.who 0)⟩ fun i b ⟨h1, h2, h3⟩ => by
    by_cases hi : T ≤ i
    · by_cases hF : F (H.who i)
      · obtain ⟨ρ, e, G', h4, h5, h6, h7, h8, h9⟩ := (h3 hi).step x h1 hF (hS i hi hF) (H.step i)
        exact ⟨(G', (H.who i, e) :: b.2), ⟨.step h1 ⟨_, h4⟩, fun h => absurd hi (by omega), fun _ => h7⟩, fun _ => ⟨fun h => absurd hF h, fun _ => ⟨ρ, e, h6, h4, rfl, h5, h8, h9⟩⟩⟩
      · refine ⟨b, ⟨h1, fun h => absurd hi (by omega), fun _ => ?_⟩, fun _ => ⟨fun _ => rfl, fun h => absurd h hF⟩⟩
        have h4 := fun u (hu : F u) => hist_other (H := H) (t := u) (i := i) fun h => hF (h ▸ hu)
        have h5 : (H.r i).mem.next ≤ (H.r (i + 1)).mem.next ∧ (H.r i).fresh ≤ (H.r (i + 1)).fresh := by
          obtain ⟨m', pc', b', hs, he⟩ := H.step i
          rw [he]
          refine ⟨?_, tick_fresh (L := (H.r i).at (H.who i))⟩
          show _ ≤ (tick _ (H.ch i) m' pc').mem.next
          rw [tick_mem]; exact step_next hs
        exact (h3 hi).other (fun u hu => (h4 u hu).1) h5.1 h5.2 (fun a ha => (hq i hi hF a ha).1) fun a ha => (hq i hi hF a ha).2
    · have h4 := h2 (by omega)
      refine ⟨(H.r (i + 1), H.events (i + 1)), ⟨hist_run _, fun _ => rfl, fun h => ?_⟩, fun h => absurd h hi⟩
      exact .refl (H.who 0)
  exact ⟨⟨fun i => (f i).1, fun i => (f i).2, fun i => (h i).1.1, fun i hi => ((h i).2 hi).1, fun i hi => ((h i).2 hi).2⟩⟩

/-- The world after step `i` of that run. -/
noncomputable def FamRun.W (R : FamRun H F S T) (i : Nat) : World n α := replay ⟨v, K⟩ (R.es i)

theorem FamRun.commit (R : FamRun H F S T) {i} (hi : T ≤ i) (hF : F (H.who i)) {tx} (he : H.ev i = .commit tx) : R.W (i + 1) = (R.W i).apply tx := by
  obtain ⟨ρ, e, _, _, h1, h2, _⟩ := R.mine i hi hF
  unfold W; rw [h1]
  rw [he] at h2
  cases e with
  | commit tx' => cases h2; rfl
  | _ => cases h2
theorem FamRun.quiet (R : FamRun H F S T) {i} (hi : T ≤ i) (h : F (H.who i) → ∀ tx, H.ev i ≠ .commit tx) : R.W (i + 1) = R.W i := by
  by_cases hF : F (H.who i)
  · obtain ⟨ρ, e, _, _, h1, h2, _⟩ := R.mine i hi hF
    unfold W; rw [h1]
    cases e with
    | commit tx' => exact absurd h2 (h hF tx')
    | _ => rfl
  · unfold W; rw [R.other i hi hF]
/-- What a `Transaction` that commits has read is right, in this run as well. -/
theorem FamRun.ran (R : FamRun H F S T) {i} (hi : T ≤ i) (hF : F (H.who i)) {x f ops} (he : H.ev i = .commit (.tree x f ops)) : Ran x ops ((R.W i).start x f) := by
  obtain ⟨ρ, e, _, _, h1, h2, _⟩ := R.mine i hi hF
  have h3 := (lrun_ok (R.run (i + 1))).1
  rw [he] at h2; rw [h1] at h3
  cases e with
  | commit tx' => cases h2; exact code_ran h3
  | _ => cases h2

/-- What there was before, after the start of the transaction, was at some step since. -/
theorem FamRun.since (R : FamRun H F S T) {u : Fin k} {s : Nat} (hs : T ≤ s) (hu : F u) (hw : H.who s = u) {tx} (he : H.ev s = .start tx) {before} :
    ∀ d {after}, R.es (s + 1 + d) = after ++ before → (∀ tx', (u, .start tx') ∉ after) → ∃ i, s < i ∧ i ≤ s + 1 + d ∧ R.es i = before := by
  intro d
  induction d with
  | zero =>
    intro after h1 h2
    obtain ⟨ρ, e, _, _, h3, h4, _⟩ := R.mine s hs (hw ▸ hu)
    have h1 : (H.who s, e) :: R.es s = after ++ before := h3.symm.trans h1
    cases after with
    | nil => exact ⟨s + 1, by omega, by omega, h3.trans h1⟩
    | cons a after =>
      rw [he] at h4
      cases e with
      | start tx' => cases h4; exact absurd (List.mem_cons.mpr (.inl (hw ▸ (List.cons.inj h1).1))) (h2 _)
      | _ => cases h4
  | succ d ih =>
    intro after h1 h2
    by_cases hF : F (H.who (s + 1 + d))
    · obtain ⟨ρ, e, _, _, h3, h4, _⟩ := R.mine (s + 1 + d) (by omega) hF
      have h1' : (H.who (s + 1 + d), e) :: R.es (s + 1 + d) = after ++ before := h3.symm.trans h1
      cases after with
      | nil => exact ⟨s + 1 + (d + 1), by omega, by omega, h1⟩
      | cons a after =>
        obtain ⟨i, h5, h6, h7⟩ := ih (List.cons.inj h1').2 fun tx' h => h2 tx' (List.mem_cons_of_mem _ h)
        exact ⟨i, h5, by omega, h7⟩
    · obtain ⟨i, h5, h6, h7⟩ := ih ((R.other (s + 1 + d) (by omega) hF).symm.trans h1) h2
      exact ⟨i, h5, by omega, h7⟩

/-- A `Snapshot` shows the world of this run, at some step since the transaction was started. -/
theorem FamRun.shows (R : FamRun H F S T) {s i} (hs : T ≤ s) (hF : F (H.who i)) (hw : H.who s = H.who i) {tx'} (he : H.ev s = .start tx') (hi : s < i)
    {tx q} (h : H.ev i = .snapshot tx q) : ∃ i', s < i' ∧ i' ≤ i ∧ Shows (R.W i') tx q := by
  obtain ⟨ρ, e, _, _, h1, h2, _⟩ := R.mine i (by omega) hF
  have h3 := (lrun_ok (R.run (i + 1))).1
  rw [h] at h2; rw [h1] at h3
  cases e with
  | snapshot tx1 q1 =>
    cases h2
    obtain ⟨after, before, h4, h5, h6⟩ := snapshot_eq_replay h3
    obtain ⟨i', h7, h8, h9⟩ := R.since hs hF hw he (i - (s + 1)) (after := after) (before := before) (by rw [show s + 1 + (i - (s + 1)) = i by omega]; exact h4) h5
    exact ⟨i', h7, by omega, by unfold W; rw [h9]; exact shows_re h6⟩
  | _ => cases h2

/-- So does a packet collected for an online insertion: the child's own, or one left with the parent, if that does not list
the child. -/
theorem FamRun.attached (R : FamRun H F S T) (hS : ∀ i, T ≤ i → F (H.who i) → ∀ a, Touches ord ((H.r i).th (H.who i)).pc (H.ch i) a → S a)
    {i} (hi : T ≤ i) (hF : F (H.who i)) {tx j w q} (h : ((H.r i).th (H.who i)).pc = .attach tx j w q)
    (hl : (H.r i).mem.link j.c = w) (hw : w.content = .own q ∨ q.missing = false ∧ (R.W i).kid (dest tx.node j.path) j.c = false)
    {l r} (hg : q.get l = some r) : r.val = (R.W i).val (dest j.c l) ∧ r.kid = (R.W i).kid (dest j.c l) := by
  have hj : S j.c := hS i hi hF _ (.inl (by rw [h]; rfl))
  obtain ⟨ρ, e, hρ, _, _, _, h2, h3⟩ := R.mine i hi hF
  obtain ⟨g, hm, hp⟩ := run_inv (lrun_ok (R.run i)).1
  have hp := hp (H.who i)
  rw [h] at h2
  dsimp only at hp
  cases hq : ((R.G i).th (H.who i)).pc with
  | attach tx0 j0 w0 q0 =>
    rw [hq] at h2 hp; cases h2
    have h4 : (R.G i).mem.link j0.c = w0 := (rW_inj hρ.inj).mp ((h3 _ hj).symm.trans hl)
    obtain ⟨_, _, ⟨_, _, h5⟩, _⟩ := hp
    -- in both cases it is the current packet of the child
    have key : Latest (R.G i).mem j0.c q0 ∧ Settled (R.G i).mem g j0.c q0 := by
      rcases h5 with ⟨hc, h5⟩ | hc
      · exact ⟨.own (by rw [h4]; exact hc), h5 h4⟩
      · rcases hw with hw | ⟨hw, hk⟩
        · have hc' : w0.content = .own q0 := (rO_inj hρ.inj (c' := .own q0)).mp hw
          rw [hc] at hc'; cases hc'
        · obtain ⟨p, h6, _, h7⟩ := hm.world (dest tx.node j0.path)
          have h8 : p.sub j0.c = .no := kid_false.mp (by rw [h7]; exact hk)
          have h9 : Latest (R.G i).mem j0.c q0 := .kept (by rw [h4]; exact hc) h6 fun s hs => by rw [h8] at hs; cases hs
          exact ⟨h9, hm.settled _ _ h9 (.inl (rK_missing.symm.trans hw))⟩
    have h6 : (rK ρ q0).get l = some r := hg
    rw [rK_get] at h6
    cases h7 : q0.get l with
    | none => rw [h7] at h6; cases h6
    | some r0 =>
      rw [h7] at h6; cases h6
      have h8 := (hm.inside' key.1 key.2 l r0 h7).1
      exact ⟨rK_val.trans (hm.val h8), rK_kids.trans (hm.kid h8)⟩
  | _ => rw [hq] at h2; cases h2
end
end KameLive
