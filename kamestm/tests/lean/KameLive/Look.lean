import KameLive.Plain
import KameDag.Theorems
/-!
Proof (30): code that looks at its `Snapshot` to choose what it does.  No need to read this; Lean checks it.

If nobody writes to the nodes that `t` looks at any more, all its Snapshots show the same: they are those of a run in
which `t` is alone (`Sim`), and there nothing is committed.  So the code does the same at every try, and from there on
theorem 11 applies.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {t : Fin k} {w : World n α}

/-! ## What a `Snapshot` shows -/

theorem shows_re {ρ : Nat → Nat} {tx : Tx n α} {q : Packet n α} (h : Shows w tx q) : Shows w tx (rK ρ q) := by
  cases tx with
  | single x f => exact ⟨rK_val.trans h.1, rK_kids.trans h.2⟩
  | tree x f ops =>
    refine ⟨view_re.trans h.1, fun l r hr => ?_⟩
    rw [rK_get] at hr
    cases hq : q.get l with
    | none => rw [hq] at hr; cases hr
    | some r' => rw [hq] at hr; cases hr; exact rK_kids.trans (h.2 l r' hq)

/-- Two Snapshots of the same world lead to the same transaction. -/
theorem does_same {code : Code n α} {q q' : Packet n α} (h : Shows w (code.does q) q) (h' : Shows w (code.does q') q') : code.does q = code.does q' := by
  cases code with
  | same tx => rfl
  | looks x f =>
    have key : ∀ {q q' : Packet n α}, Shows w ((Code.looks x f).does q) q → Shows w ((Code.looks x f).does q') q' → ∀ d c, q.lists x d c → q'.lists x d c :=
      fun {q q'} h h' d c ⟨l, r, h1, h2, h3⟩ => by
        have h4 := find_isSome (x := x) h1
        rw [h2] at h4
        have h4 : (q'.view x d).isSome := by rw [h'.1, ← h.1]; exact h4
        obtain ⟨v, h5⟩ := Option.isSome_iff_exists.mp h4
        obtain ⟨l', r', h6, h7, _⟩ := find_some q' x h5
        exact ⟨l', r', h6, h7, by rw [h'.2 _ _ h6, h7, ← h2, ← h.2 _ _ h1]; exact h3⟩
    have e1 : q.view x = q'.view x := h.1.trans h'.1.symm
    have e2 : q.lists x = q'.lists x := funext fun d => funext fun c => propext ⟨key h h' d c, key h' h d c⟩
    show Tx.tree x (f (q.view x) (q.lists x)).1 (f (q.view x) (q.lists x)).2 = _
    rw [e1, e2]; rfl

/-! ## The run in which `t` is alone -/

theorem Inv.loop {tx : Tx n α} {L L1 : Live n α} {e} (h : Inv t w L) (hn : KameLive.loop ord tx L = some (L1, e)) (he : ∀ tx, e ≠ .commit tx) : Inv t w L1 := by
  by_cases hi : L.pc = .idle
  · unfold KameLive.loop at hn; rw [hi] at hn; cases hn
    have hst : step L.mem L.pc (.start tx) = some (L.mem, .snapshot tx, .start tx) := by rw [hi]; rfl
    refine ⟨?_, h.loc.step h.good hst⟩
    obtain ⟨g, hm, _⟩ := h.good
    exact ⟨g, by rw [tick_mem]; exact hm, by rw [tick_pc]; trivial⟩
  · rw [loop_eq hi] at hn; exact h.nextE hn he

section
variable {v : Fin n → α} {K : Fin n → Fin n → Bool}

theorem Of.loop {es} {s : State n k α} {tx : Tx n α} {L L1 : Live n α} {e} (h : Of s t L) (hr : Run v K es s) (hn : KameLive.loop ord tx L = some (L1, e)) :
    ∃ s1, Run v K ((t, e) :: es) s1 ∧ Of s1 t L1 := by
  by_cases hi : L.pc = .idle
  · unfold KameLive.loop at hn; rw [hi] at hn; cases hn
    refine ⟨⟨s.mem, upd s.pc t (.snapshot tx)⟩, .step hr ⟨.start tx, .snapshot tx, by rw [← h.2, hi]; rfl, rfl⟩, ?_, ?_⟩
    · rw [tick_mem]; exact h.1
    · rw [tick_pc]; exact (upd_same _ _ _).symm
  · rw [loop_eq hi] at hn
    obtain ⟨s1, h1, h2, _⟩ := h.next hr hn; exact ⟨s1, h1, h2⟩

/-- `t` has come to `L` alone, after the events `es0`, and has committed nothing. -/
def Alone (v : Fin n → α) (K : Fin n → Fin n → Bool) (es0 : List (Fin k × Event n α)) (t : Fin k) (L : Live n α) : Prop :=
  ∃ es s, Run v K (es ++ es0) s ∧ Of s t L ∧ (∀ x ∈ es, ∀ tx, x.2 ≠ .commit tx) ∧ (L.pc = .idle ∨ ∃ tx, (t, .start tx) ∈ es)

theorem replay_quiet {w : World n α} {es0 : List (Fin k × Event n α)} : ∀ {es : List (Fin k × Event n α)}, (∀ x ∈ es, ∀ tx, x.2 ≠ .commit tx) → replay w (es ++ es0) = replay w es0
  | [], _ => rfl
  | (u, e) :: es, h => by
    have ih := replay_quiet (w := w) (es0 := es0) (es := es) fun x hx => h x (List.mem_cons_of_mem _ hx)
    cases e with
    | commit tx => exact absurd rfl (h _ (List.mem_cons_self ..) tx)
    | _ => exact ih

theorem Alone.loop {es0 : List (Fin k × Event n α)} {tx : Tx n α} {L L1 : Live n α} {e} (h : Alone v K es0 t L) (hn : KameLive.loop ord tx L = some (L1, e))
    (he : ∀ tx, e ≠ .commit tx) : Alone v K es0 t L1 := by
  obtain ⟨es, s, h1, h2, h3, h4⟩ := h
  obtain ⟨s1, h5, h6⟩ := h2.loop h1 hn
  refine ⟨(t, e) :: es, s1, h5, h6, fun x hx => ?_, .inr ?_⟩
  · rcases List.mem_cons.mp hx with rfl | hx
    · exact he
    · exact h3 x hx
  · rcases h4 with h4 | ⟨tx', h4⟩
    · unfold KameLive.loop at hn; rw [h4] at hn; cases hn; exact ⟨tx, List.mem_cons_self ..⟩
    · exact ⟨tx', List.mem_cons_of_mem _ h4⟩

/-- Alone, its `Snapshot` shows the world as it was when the others stopped. -/
theorem Alone.shows {es0 : List (Fin k × Event n α)} {tx tx' : Tx n α} {L L1 : Live n α} {q} (h : Alone v K es0 t L)
    (hn : KameLive.loop ord tx' L = some (L1, .snapshot tx q)) : Shows (replay ⟨v, K⟩ es0) tx q := by
  obtain ⟨es, s, h1, h2, h3, h4⟩ := h
  have h4 : ∃ tx, (t, .start tx) ∈ es := h4.resolve_left fun h4 => by unfold KameLive.loop at hn; rw [h4] at hn; cases hn
  obtain ⟨tx1, h4⟩ := h4
  obtain ⟨s1, h5, _⟩ := h2.loop h1 hn
  obtain ⟨after, before, h6, h7, h8⟩ := snapshot_eq_replay h5
  rcases List.append_eq_append_iff.mp h6 with ⟨a, h9, _⟩ | ⟨a, h9, h10⟩
  · exact absurd (h9 ▸ List.mem_append_left _ h4) (h7 tx1)
  · rw [h10, replay_quiet fun x hx => h3 x (h9 ▸ List.mem_append_right _ hx)] at h8
    exact h8
end

/-- A thread that is not `crashed` always has a next step. -/
theorem loop_moves {tx : Tx n α} {L : Live n α} (h : L.pc ≠ .crashed) : ∃ L1 e, KameLive.loop ord tx L = some (L1, e) := by
  by_cases hi : L.pc = .idle
  · unfold KameLive.loop; rw [hi]; exact ⟨_, _, rfl⟩
  rw [loop_eq hi]
  have key : ∀ {r}, next ord L = some r → ∃ L1 e, next ord L = some (L1, e) := fun {r} h => ⟨r.1, r.2, h⟩
  suffices (next ord L).isSome by obtain ⟨r, h⟩ := Option.isSome_iff_exists.mp this; exact key h
  unfold next
  cases h1 : step L.mem L.pc (choose ord L) with
  | some r => split <;> first | rfl | (rename_i h2; exact absurd h2 hi)
  | none =>
    split
    · rename_i h2; exact absurd h2 hi
    · rw [Option.isSome_map]
      cases hq : L.pc with
      | idle => exact absurd hq hi
      | crashed => exact absurd hq h
      | snapshot tx => rw [hq] at h1; unfold choose at h1; rw [hq] at h1; simp only [step] at h1; (repeat' split at h1) <;> cases h1
      | disturbed tx F outer => rw [hq] at h1; unfold choose at h1; rw [hq] at h1; simp only [step] at h1; (repeat' split at h1) <;> cases h1
      | commit tx old nx goal => cases tx <;> cases goal <;> rfl
      | unbundle why es me => simp only [step]; split <;> rfl
      | _ => rfl

section
variable {v : Fin n → α} {K : Fin n → Fin n → Bool} {H : History k v K}

/-- From an `idle` moment on, all the Snapshots of `t` show the world of that moment. -/
theorem hist_shows {S : Fin n → Prop} {T : Nat} (hS : ∀ i, T ≤ i → ∀ a, H.Sees ord t i a → S a) (hq : ∀ i, T ≤ i → ∀ a, S a → ¬ H.Hits t i a)
    (hl : ∀ i, T ≤ i → H.who i = t → ∃ tx, KameLive.loop ord tx ((H.r i).at t) = some ((H.r (i + 1)).at t, H.ev i))
    (hn : ∀ i, T ≤ i → H.who i = t → ∀ tx, H.ev i ≠ .commit tx) (h0 : ((H.r T).th t).pc = .idle) :
    ∀ i, T ≤ i → H.who i = t → ∀ tx q, H.ev i = .snapshot tx q → Shows (replay ⟨v, K⟩ (H.events T)) tx q := by
  -- one step
  have go : ∀ i, T ≤ i → H.who i = t → ∀ L, Sim S L ((H.r i).at t) → Old L → Inv t (replay ⟨v, K⟩ (H.events T)) L → Alone v K (H.events T) t L →
      ∃ tx L1 e ρ, KameLive.loop ord tx L = some (L1, e) ∧ H.ev i = rV ρ e ∧ Sim S L1 ((H.r (i + 1)).at t) := fun i hi hw L h1 h2 h3 h4 => by
    obtain ⟨tx, h5⟩ := hl i hi hw
    obtain ⟨L1, e, h6⟩ := loop_moves (ord := ord) (tx := tx) (inv_ne_crashed h3)
    have hu : ∀ a, Uses ord L.pc a → S a := fun a ha => by
      obtain ⟨ρ, σ, _, _, _, _, hth, _⟩ := h1
      exact hS i hi a ⟨hw, by rw [show ((H.r i).th t).pc = rPc ρ L.pc from congrArg Th.pc hth]; exact uses_re.mpr ha⟩
    obtain ⟨ρ, σ, M1, h7, _, _, _, _, h8⟩ := h1.step h3 h2 hu h6
    rw [h5] at h7
    obtain ⟨e1, e2⟩ := Prod.mk.inj (Option.some.inj h7)
    exact ⟨tx, L1, e, ρ, h6, e2, e1 ▸ h8⟩
  have nc : ∀ {i ρ} {e : Event n α}, T ≤ i → H.who i = t → H.ev i = rV ρ e → ∀ tx, e ≠ .commit tx := fun hi hw h tx he => hn _ hi hw tx (by rw [h, he]; rfl)
  have main : ∀ i, T ≤ i → ∃ L, Sim S L ((H.r i).at t) ∧ Old L ∧ Inv t (replay ⟨v, K⟩ (H.events T)) L ∧ Alone v K (H.events T) t L := by
    intro i hi
    induction hi with
    | refl => exact ⟨_, .refl, lrun_old (hist_run T) t, lrun_inv (hist_run T) t, [], _, (lrun_ok (hist_run T)).1, ⟨rfl, rfl⟩, nofun, .inl h0⟩
    | @step i hi ih =>
      rw [Nat.succ_eq_add_one]
      obtain ⟨L, h1, h2, h3, h4⟩ := ih
      by_cases hw : H.who i = t
      · obtain ⟨tx, L1, e, ρ, h5, h6, h7⟩ := go i hi hw L h1 h2 h3 h4
        exact ⟨L1, h7, h2.loop h5, h3.loop h5 (nc hi hw h6), h4.loop h5 (nc hi hw h6)⟩
      · obtain ⟨e1, e2, e3⟩ := hist_other (H := H) hw
        exact ⟨L, h1.other e1 e2 e3 (fun a ha => Classical.byContradiction fun h => hq i hi a ha ⟨hw, .inl h⟩)
          fun a ha => Classical.byContradiction fun h => hq i hi a ha ⟨hw, .inr h⟩, h2, h3, h4⟩
  intro i hi hw tx q he
  obtain ⟨L, h1, h2, h3, h4⟩ := main i hi
  obtain ⟨tx', L1, e, ρ, h5, h6, _⟩ := go i hi hw L h1 h2 h3 h4
  rw [he] at h6
  cases e with
  | snapshot tx1 q1 => cases h6; exact shows_re (h4.shows h5)
  | _ => cases h6

/-! ## The end -/

/-- Theorem 11, from the step `i0` on. -/
theorem over_or_fought {tx : Tx n α} {i0 : Nat} (ht : ((H.r i0).th t).pc = .idle ∨ ((H.r i0).th t).pc.tx = some tx) (hl : H.Loops ord t tx i0)
    (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t) (hrk : ∀ i, ∃ rk : Fin n → Nat, ∀ a c, (replay ⟨v, K⟩ (H.events i)).kid a c = true → rk c < rk a)
    (hs : ∀ i, i0 ≤ i → Sound (replay ⟨v, K⟩ (H.events i)) tx) (hord : ∀ a c, c ∈ ord a)
    (hno : ¬ ∃ a, (∀ i, ∃ j, i ≤ j ∧ H.Sees ord t j a) ∧ ∀ i, ∃ j, i ≤ j ∧ H.Hits t j a) : H.Ends t tx i0 := by
  have hc : ∀ i, i0 ≤ i → Comes ord t tx (fun L e L1 => Over tx L (hand ord L) e L1) ((H.r i).at t) := fun i hi => by
    obtain ⟨rk, hrk⟩ := hrk i
    exact comes_over hrk (fun a c _ => hord a c) (hs i hi) (lrun_inv (hist_run i) t) (hist_busy hl ht i hi)
  obtain ⟨i, h1, h2, h3, h4⟩ := hist_ends keep_over often hl hc hno
  refine ⟨i, h1, h2, h4.imp id fun ⟨h5, h6, h7⟩ => ⟨h5, h6, ?_⟩⟩
  rw [(hl i h1 h2 h3).2 fun h => by rw [show ((H.r i).at t).pc = .idle from h] at h6; cases h6]; exact h7

theorem tx_some {pc : Pc n α} (h : pc ≠ .idle) (h' : pc ≠ .crashed) : ∃ tx, pc.tx = some tx := by
  cases pc <;> first | exact absurd rfl h | exact absurd rfl h' | exact ⟨_, rfl⟩
theorem trying_tx {tx : Tx n α} {pc : Pc n α} (h : Trying tx pc) : pc ≠ .idle := by rintro rfl; exact h

/-- What follows the `Snapshot`. -/
theorem snapshot_from {m m' : Mem n α} {pc pc' : Pc n α} {ch} {tx : Tx n α} {q} (h : step m pc ch = some (m', pc', .snapshot tx q)) :
    pc.tx = some tx ∧ pc' = (begin tx q).1 := by
  have bg : ∀ {tx1 : Tx n α} {q1 m1}, some (m1, (begin tx1 q1).1, (begin tx1 q1).2) = some (m', pc', .snapshot tx q) → tx1 = tx ∧ pc' = (begin tx q).1 := fun {tx1 q1 m1} h => by
    have h1 : Event.snapshot tx1 q1 = .snapshot tx q := congrArg (·.2.2) (Option.some.inj h)
    cases h1; exact ⟨rfl, (congrArg (·.2.1) (Option.some.inj h)).symm⟩
  have bu : ∀ {tx1 : Tx n α} {outer x w q1 m1}, some (m1, (bundled tx1 outer x w q1).1, (bundled tx1 outer x w q1).2) = some (m', pc', .snapshot tx q) → tx1 = tx ∧ pc' = (begin tx q).1 :=
    fun {tx1 outer x w q1 m1} h => by cases outer <;> first | exact bg h | cases h
  have ar : ∀ {why : Why n α} {es me m1}, some (m1, (arrive why es me).1, (arrive why es me).2) = some (m', pc', .snapshot tx q) → why.tx = tx ∧ pc' = (begin tx q).1 :=
    fun {why es me m1} h => by
      cases why <;> simp only [arrive] at h <;> (repeat' split at h) <;> first | exact bg h | cases h
  cases pc <;> cases ch <;> first
    | (simp only [step, committed, reduceCtorEq] at h <;> (repeat' split at h) <;> first
        | (cases h; done)
        | exact (bg h).imp (congrArg some) id
        | exact (bu h).imp (congrArg some) id
        | exact (ar h).imp (congrArg some) id)
    | (rename_i tx1 _ _ goal; exfalso; cases tx1 <;> cases goal <;> simp only [step, committed] at h <;> (repeat' split at h) <;> cases h; done)
    | (rename_i why _ _; exfalso; cases why <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h; done)

theorem edit_past {tx tx' : Tx n α} {old : Packet n α} : ∀ {ops : List (Op n α)} {new}, ¬ Trying tx' (edit tx old new ops)
  | [], new => id
  | ⟨path, act⟩ :: ops, new => by
    cases act <;> simp only [edit] <;> (repeat' split) <;> first | exact id | exact edit_past
/-- After the `Snapshot` it is not `Trying` any more. -/
theorem snapshot_past {m m' : Mem n α} {pc pc' : Pc n α} {ch} {tx : Tx n α} {q} (h : step m pc ch = some (m', pc', .snapshot tx q)) : ¬ Trying tx pc' := by
  rw [(snapshot_from h).2]
  cases tx with
  | tree x f ops => exact edit_past
  | single x f => exact id

/-- Code that looks at its `Snapshot` ends, if no node is looked at by `t` again and again and written to by others
again and again. -/
theorem looks_ends {code : Code n α} {i0 : Nat} (hr : H.Runs ord t code i0) (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t)
    (hrk : ∀ i, ∃ rk : Fin n → Nat, ∀ a c, (replay ⟨v, K⟩ (H.events i)).kid a c = true → rk c < rk a) (hs : H.Sane t i0) (hord : ∀ a c, c ∈ ord a)
    (hno : ¬ ∃ a, (∀ i, ∃ j, i ≤ j ∧ H.Sees ord t j a) ∧ ∀ i, ∃ j, i ≤ j ∧ H.Hits t j a) : ∃ i tx, i0 ≤ i ∧ H.EndsAt t tx i := by
  refine Classical.byContradiction fun never => ?_
  obtain ⟨S, T, hT, hS, hq, calm⟩ := hist_calm i0 hno
  have hl := fun i (hi : T ≤ i) (hw : H.who i = t) => (hr i (by omega) hw).1 (calm i hi)
  have nc : ∀ i, T ≤ i → H.who i = t → ∀ tx, H.ev i ≠ .commit tx := fun i hi hw tx h => never ⟨i, tx, by omega, hw, .inl h⟩
  -- while it is not `idle`, `t` stays inside the same transaction
  have stay : ∀ {T' tx}, ((H.r T').th t).pc.tx = some tx → (∀ i, T' ≤ i → ((H.r i).th t).pc ≠ .idle) → ∀ i, T' ≤ i → ((H.r i).th t).pc.tx = some tx := fun {T' tx} h h1 i hi => by
    induction hi with
    | refl => exact h
    | @step i hi ih =>
      rw [Nat.succ_eq_add_one]
      by_cases hw : H.who i = t
      · obtain ⟨m', h2⟩ := hist_mine hw
        exact ((step_stay h2 ih).1.resolve_right fun h3 => h3.elim (h1 (i + 1) (Nat.le_succ_of_le hi)) hist_ne_crashed)
      · rw [hist_stay hw]; exact ih
  -- the same steps for any transaction that `t` is inside of
  have loops : ∀ {T' tx}, T ≤ T' → (∀ i, T' ≤ i → H.who i = t → ((H.r i).th t).pc = .idle → loop ord tx ((H.r i).at t) = some ((H.r (i + 1)).at t, H.ev i)) → H.Loops ord t tx T' :=
    fun {T' tx} h h1 i hi hw _ => by
      obtain ⟨tx', h2, h3⟩ := hl i (by omega) hw
      refine ⟨?_, h3⟩
      by_cases hp : ((H.r i).th t).pc = .idle
      · exact h1 i hi hw hp
      · rw [loop_eq hp] at h2 ⊢; exact h2
  -- once it is `Trying`, it gets its Snapshot
  have gets : ∀ {T' tx}, T ≤ T' → Trying tx ((H.r T').th t).pc → ∃ i q, T' ≤ i ∧ H.who i = t ∧ H.ev i = .snapshot tx q := fun {T' tx} h h1 => by
    refine Classical.byContradiction fun h2 => ?_
    have h3 := hist_trying h1 fun i hi hw q he => h2 ⟨i, q, hi, hw, he⟩
    obtain ⟨i, h4, h5, _, q, h6⟩ := hist_ends keep_snapshot often (loops h fun i hi _ hp => absurd hp (trying_tx (h3 i hi)))
      (fun i hi => by obtain ⟨rk, hrk⟩ := hrk i; exact comes_snapshot hrk (fun a c _ => hord a c) (lrun_inv (hist_run i) t) (h3 i hi)) hno
    exact h2 ⟨i, q, h4, h5, h6⟩
  -- and after that it is `Sound`
  have sound : ∀ {i tx q}, T ≤ i → H.who i = t → H.ev i = .snapshot tx q → ((H.r (i + 1)).th t).pc.tx = some tx ∧ ∀ j, i + 1 ≤ j → Sound (replay ⟨v, K⟩ (H.events j)) tx :=
    fun {i tx q} hi hw he => by
      obtain ⟨m', h1⟩ := hist_mine hw
      rw [he] at h1
      have h2 : ((H.r i).th t).pc.tx = some tx := (snapshot_from h1).1
      have h3 : ((H.r (i + 1)).th t).pc.tx = some tx := by
        refine (step_stay h1 h2).1.resolve_right fun h3 => h3.elim (fun h4 => never ⟨i, tx, by omega, hw, .inr ⟨h4, h2, ?_⟩⟩) hist_ne_crashed
        exact snapshot_wins h1
      exact ⟨h3, fun j hj => hs (i + 1) j tx (by omega) hj h3 (snapshot_past h1)⟩
  -- it is `idle` again and again
  have idle : ∀ T', T ≤ T' → ∃ i, T' ≤ i ∧ ((H.r i).th t).pc = .idle := fun T' h => by
    refine Classical.byContradiction fun h1 => ?_
    have h1 : ∀ i, T' ≤ i → ((H.r i).th t).pc ≠ .idle := fun i hi hp => h1 ⟨i, hi, hp⟩
    obtain ⟨tx, h2⟩ := tx_some (h1 T' (Nat.le_refl _)) hist_ne_crashed
    have h3 := stay h2 h1
    obtain ⟨T2, h4, h5⟩ : ∃ i, T' ≤ i ∧ ∀ j, i ≤ j → Sound (replay ⟨v, K⟩ (H.events j)) tx := by
      by_cases ht : Trying tx ((H.r T').th t).pc
      · obtain ⟨i, q, h4, h5, h6⟩ := gets h ht
        exact ⟨i + 1, by omega, (sound (by omega) h5 h6).2⟩
      · exact ⟨T', Nat.le_refl _, fun j hj => hs T' j tx (by omega) hj h2 ht⟩
    obtain ⟨i, h6, h7⟩ := over_or_fought (.inr (h3 T2 h4)) (loops (by omega) fun i hi _ hp => absurd hp (h1 i (by omega))) often hrk h5 hord hno
    exact never ⟨i, tx, by omega, h7⟩
  obtain ⟨T1, h1, h2⟩ := idle T (Nat.le_refl _)
  have shows := hist_shows (t := t) (T := T1) (fun i hi => hS i (by omega)) (fun i hi => hq i (by omega)) (fun i hi hw => (hl i (by omega) hw).imp fun _ h => h.1)
    (fun i hi => nc i (by omega)) h2
  -- so all its Snapshots lead to the same transaction
  have same : ∀ {i j tx tx' q q'}, T1 ≤ i → T1 ≤ j → H.who i = t → H.who j = t → H.ev i = .snapshot tx q → H.ev j = .snapshot tx' q' → tx = tx' :=
    fun {i j tx tx' q q'} hi hj hw hw' he he' => by
      have h3 := shows i hi hw tx q he
      have h4 := shows j hj hw' tx' q' he'
      obtain rfl := (hr i (by omega) hw).2 _ _ he
      obtain rfl := (hr j (by omega) hw').2 _ _ he'
      exact does_same h3 h4
  -- a transaction that `t` starts gets its Snapshot
  have starts : ∀ {i}, T1 ≤ i → H.who i = t → ((H.r i).th t).pc = .idle → ∃ tx j q, loop ord tx ((H.r i).at t) = some ((H.r (i + 1)).at t, H.ev i) ∧
      i ≤ j ∧ H.who j = t ∧ H.ev j = .snapshot tx q := fun {i} hi hw hp => by
    obtain ⟨tx, h3, _⟩ := hl i (by omega) hw
    have h4 : Trying tx ((H.r (i + 1)).th t).pc := by
      have h3 := h3
      unfold loop at h3
      rw [show ((H.r i).at t).pc = .idle from hp] at h3
      have h5 := congrArg Th.pc (congrArg Live.toTh (congrArg Prod.fst (Option.some.inj h3)))
      rw [show ((H.r (i + 1)).th t).pc = .snapshot tx from h5.symm.trans tick_pc]; rfl
    obtain ⟨j, q, h5, h6, h7⟩ := gets (by omega) h4
    exact ⟨tx, j, q, h3, by omega, h6, h7⟩
  -- `t` moves some day after `T1`, and is still `idle` until then
  have waits : ∀ d i, ((H.r i).th t).pc = .idle → H.who (i + d) = t → ∃ j, i ≤ j ∧ H.who j = t ∧ ((H.r j).th t).pc = .idle := fun d => by
    induction d with
    | zero => exact fun i h h' => ⟨i, Nat.le_refl _, h', h⟩
    | succ d ih =>
      intro i h h'
      by_cases hw : H.who i = t
      · exact ⟨i, Nat.le_refl _, hw, h⟩
      · obtain ⟨j, h3, h4⟩ := ih (i + 1) (by rw [hist_stay hw]; exact h) (by rw [show i + 1 + d = i + (d + 1) by omega]; exact h')
        exact ⟨j, by omega, h4⟩
  obtain ⟨j0, h3, h4⟩ := often T1
  obtain ⟨i1, h5, h6, h7⟩ := waits (j0 - T1) T1 h2 (by rw [show T1 + (j0 - T1) = j0 by omega]; exact h4)
  obtain ⟨tx, i2, q, _, h8, h9, h10⟩ := starts h5 h6 h7
  obtain ⟨T2, h11, h12⟩ := idle (i2 + 1) (by omega)
  obtain ⟨i, h13, h14⟩ := over_or_fought (tx := tx) (i0 := T2) (.inl h12) (loops (by omega) fun i hi hw hp => by
      obtain ⟨tx', j, q', h13, h14, h15, h16⟩ := starts (by omega) hw hp
      rw [same (by omega) (by omega) h9 h15 h10 h16]; exact h13)
    often hrk (fun j hj => (sound (by omega) h9 h10).2 j (by omega)) hord hno
  exact never ⟨i, tx, by omega, h14⟩
end
end KameLive
