import KameLive.Follow
/-!
Proof (28): runs that go on for ever.  No need to read this; Lean checks it.

If the others some day stop writing to the nodes that `t` looks at again and again, then from some time on every node
that `t` looks at belongs to `t` alone.  From there `t` makes the same steps as if it were alone, so it ends some day.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-- `Trying` until there is a Snapshot. -/
theorem step_trying {tx : Tx n α} {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) (ht : Trying tx pc) :
    Trying tx pc' ∨ (∃ q, e = .snapshot tx q) ∨ pc' = .crashed := by
  have bu : ∀ {outer x wx q}, Caller.snap outer → Trying tx (bundled tx outer x wx q).1 ∨ (∃ q', (bundled tx outer x wx q).2 = .snapshot tx q') ∨
      (bundled tx outer x wx q).1 = .crashed := fun {outer x wx q} ho => by
    cases outer with
    | snapshot => exact .inr (.inl ⟨q, rfl⟩)
    | online => exact ho.elim
    | bundle F o => exact .inl ⟨rfl, ho⟩
  have gu : ∀ {outer}, Caller.snap outer → Trying tx (giveUp tx outer) := fun {outer} ho => by
    cases outer with
    | snapshot => rfl
    | online => exact ho.elim
    | bundle F o => exact ⟨rfl, ho⟩
  have ag : ∀ {why}, Why.snap tx why → Trying tx why.again := fun {why} hw => by
    cases why with
    | snapshot | promote => exact hw
    | collect => exact hw
    | commit | online => exact hw.elim
  have ar : ∀ {why es me}, Why.snap tx why → Trying tx (arrive why es me).1 ∨ (∃ q', (arrive why es me).2 = .snapshot tx q') ∨ (arrive why es me).1 = .crashed :=
    fun {why es me} hw => by
      cases why with
      | snapshot tx' =>
        cases hw; simp only [arrive]; split
        · exact .inr (.inl ⟨_, rfl⟩)
        · exact .inl rfl
      | promote | collect => exact .inl hw
      | commit | online => exact hw.elim
  cases pc with
  | idle | crashed | release | unload | gather | attach | commit => exact ht.elim
  | snapshot tx' =>
    have ht : tx' = tx := ht
    subst ht
    cases ch <;> simp only [KameDag.step, reduceCtorEq] at h
    (repeat' split at h) <;> cases h <;> first | exact .inr (.inl ⟨_, rfl⟩) | exact .inl rfl | exact .inl ⟨rfl, trivial⟩
  | enter tx' outer x wx =>
    obtain ⟨rfl, ho⟩ : tx' = tx ∧ Caller.snap outer := ht
    cases ch <;> simp only [KameDag.step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact bu ho | exact .inl (gu ho) | exact .inl ⟨rfl, ho⟩
  | collect tx' outer F =>
    obtain ⟨rfl, ho⟩ : tx' = tx ∧ Caller.snap outer := ht
    cases ch <;> simp only [KameDag.step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> (try split) <;>
      first | exact .inl (gu ho) | exact .inl ⟨rfl, ho⟩
  | phase3 tx' outer F =>
    obtain ⟨rfl, ho⟩ : tx' = tx ∧ Caller.snap outer := ht
    cases ch <;> simp only [KameDag.step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact bu ho | exact .inl (gu ho) | exact .inl ⟨rfl, ho⟩
  | disturbed tx' F outer =>
    obtain ⟨rfl, ho⟩ : tx' = tx ∧ Caller.snap outer := ht
    cases ch <;> simp only [KameDag.step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .inl (gu ho) | exact .inl ⟨rfl, ho⟩
  | climb why path =>
    have hw : Why.snap tx why := ht
    cases ch <;> simp only [KameDag.step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;> first | exact .inl (ag hw) | exact .inl hw
  | check why up es todo =>
    have hw : Why.snap tx why := ht
    cases ch <;> simp only [KameDag.step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact .inl (ag hw) | exact .inl hw | exact ar hw | exact .inr (.inr rfl)
  | unbundle why es me =>
    have hw : Why.snap tx why := ht
    cases ch <;> simp only [KameDag.step, reduceCtorEq] at h
    · split at h
      · split at h
        · split at h <;> cases h
          · rename_i h'
            obtain ⟨s, rfl⟩ := follow_setSup h'
            refine .inl (?_ : Why.snap tx _)
            cases why <;> first | exact hw | exact hw.elim
          · exact .inl (ag hw)
        · cases h
      · split at h
        · cases why with
          | snapshot => cases h
          | promote => cases h; exact .inl hw
          | commit | online => exact hw.elim
          | collect tx' outer F c wc => cases h; split <;> exact .inl hw
        · cases h
    · split at h <;> cases h
      · exact hw.elim
      · exact .inl (ag hw)
    · cases why with
      | collect tx' outer F c wc =>
        simp only at h
        split at h <;> cases h; exact .inl hw
      | _ => cases h

/-- There is a Snapshot some day. -/
theorem comes_snapshot (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a)
    {tx : Tx n α} {L : Live n α} (hi : Inv t w L) (ht : Trying tx L.pc) : Comes ord t tx (fun _ e _ => ∃ q, e = .snapshot tx q) L := by
  obtain ⟨L1, r1, L2, q, h2, _⟩ := trying_gets hrk hord hi ht
  exact comes_reach r1 hi (.now (hi.reach r1) ((loop_eq (ne_idle h2)).trans h2) ⟨q, rfl⟩)

/-! ## The end is the end under other names, too -/

theorem tx_re {ρ : Nat → Nat} {pc : Pc n α} : (rPc ρ pc).tx = pc.tx := by
  cases pc with
  | climb why | check why | unbundle why => cases why <;> rfl
  | _ => rfl
theorem idle_re {ρ : Nat → Nat} {pc : Pc n α} (h : pc = .idle) : rPc ρ pc = .idle := by rw [h]; rfl
theorem threw_re {ρ : Nat → Nat} (hr : Map ρ) {m m2 : Mem n α} {pc : Pc n α} {e} (hl : ∀ a, Uses ord pc a → m2.link a = rW ρ (m.link a))
    (h : Threw m pc e) : Threw m2 (rPc ρ pc) (rV ρ e) := by
  by_cases he : ∃ tx q, e = .snapshot tx q
  · obtain ⟨tx, q, rfl⟩ := he; exact trivial
  cases pc with
  | release tx old nx path c keep ops =>
    have h : (∀ s, old.slot path c ≠ .pkt s) ∧ (m.link c).content.left (dest tx.node path) keep = true := by
      cases e <;> first | exact h | exact absurd ⟨_, _, rfl⟩ he
    have h' : (∀ s, (rK ρ old).slot path c ≠ .pkt s) ∧ (m2.link c).content.left (dest tx.node path) (rK ρ keep) = true := by
      refine ⟨fun s hs => ?_, ?_⟩
      · rw [rK_slot] at hs; obtain ⟨q, hq, _⟩ := rS_pkt.mp hs; exact h.1 q hq
      · rw [hl c rfl]; show (rO ρ _).left _ _ = true; rw [rO_left hr.inj]; exact h.2
    cases e <;> first | exact h' | exact trivial
  | unload tx old u =>
    have h : m.link u.c = u.wrap := by cases e <;> first | exact h | exact absurd ⟨_, _, rfl⟩ he
    have h' : m2.link u.c = rW ρ u.wrap := by rw [hl _ rfl, h]
    cases e <;> first | exact h' | exact trivial
  | attach tx j v q =>
    have h : m.link j.c = v := by cases e <;> first | exact h | exact absurd ⟨_, _, rfl⟩ he
    have h' : m2.link j.c = rW ρ v := by rw [hl _ rfl, h]
    cases e <;> first | exact h' | exact trivial
  | gather tx j =>
    have h : (∃ s, j.old.slot j.path j.c = .pkt s) ∨ (m.link j.c).content ≠ .ref (dest tx.node j.path) none := by
      cases e <;> first | exact h | exact absurd ⟨_, _, rfl⟩ he
    have h' : (∃ s, (rK ρ j.old).slot j.path j.c = .pkt s) ∨ (m2.link j.c).content ≠ .ref (dest tx.node j.path) none := by
      refine h.imp (fun ⟨s, h⟩ => ⟨rK ρ s, by rw [rK_slot, h]; simp only [rS]⟩) fun h h2 => h ?_
      rw [hl _ rfl] at h2
      exact (rO_inj hr.inj (c' := .ref (dest tx.node j.path) none)).mp h2
    cases e <;> first | exact h' | exact trivial
  | commit tx old nx goal =>
    cases goal with
    | online j =>
      have h : isMine m tx j = true ∧ edit tx j.old j.new j.ops = .idle := by cases e <;> first | exact h | exact absurd ⟨_, _, rfl⟩ he
      have h' : isMine m2 tx (rJ ρ j) = true ∧ edit tx (rK ρ j.old) (rK ρ j.new) j.ops = .idle := by
        refine ⟨?_, by rw [← edit_re hr.inj hr.zero, h.2]; rfl⟩
        refine Eq.trans ?_ ((isMine_re (ρ := ρ) (N := 0) (m := m) (tx := tx) (j := j)).trans h.1)
        unfold isMine
        rw [show m2.link (rJ ρ j).c = (rM ρ 0 m).link (rJ ρ j).c from hl j.c (.inr rfl)]
      cases e <;> first | exact h' | exact trivial
    | raise =>
      have h : (m.link tx.node).content = .own old := by cases e <;> first | exact h | exact absurd ⟨_, _, rfl⟩ he
      have h' : (m2.link tx.node).content = .own (rK ρ old) := by rw [hl _ (.inl rfl)]; show rO ρ _ = _; rw [h]; rfl
      cases e <;> first | exact h' | exact trivial
    | _ => cases e <;> first | exact h.elim | exact trivial
  | unbundle why es me =>
    cases why with
    | commit tx old nx goal =>
      cases goal with
      | raise =>
        cases es with
        | nil =>
          have h : m.link me.node = me.wrap := by cases e <;> first | exact h | exact absurd ⟨_, _, rfl⟩ he
          have h' : m2.link me.node = rW ρ me.wrap := by rw [hl _ rfl, h]
          cases e <;> first | exact h' | exact trivial
        | cons e' es => cases e <;> first | exact h.elim | exact trivial
      | _ => cases es <;> cases e <;> first | exact h.elim | exact trivial
    | _ => cases es <;> cases e <;> first | exact h.elim | exact trivial
  | _ => cases e <;> first | exact h.elim | exact trivial

/-- The event `E` is `E` under other names, too. -/
def Keep (ord : Fin n → List (Fin n)) (E : Live n α → Event n α → Live n α → Prop) : Prop := ∀ {S : Fin n → Prop} {ρ σ} {L M L1 M1 : Live n α} {e}, Map ρ →
  Near S (rLive ρ σ L) M → (∀ a, Uses ord L.pc a → S a) → (L.pc ≠ .idle → hand ord M = hand ord L) → M1.pc = rPc ρ L1.pc → E L e L1 → E M (rV ρ e) M1
theorem keep_snapshot {tx : Tx n α} : Keep ord (fun _ e _ => ∃ q, e = .snapshot tx q) := fun {_ ρ _ _ _ _ _ _} _ _ _ _ _ ⟨q, h⟩ => ⟨rK ρ q, by rw [h]; rfl⟩
theorem went_re {ρ : Nat → Nat} {pc : Pc n α} {ch} : Went (rPc ρ pc) ch ↔ Went pc ch := by
  cases pc with
  | commit tx old nx goal => cases goal <;> exact .rfl
  | _ => exact .rfl
theorem keep_over {tx : Tx n α} : Keep ord (fun L e L1 => Over tx L (hand ord L) e L1) := fun {S ρ σ L M L1 M1 e} hr hN hu hh hp h => by
  have hpc : M.pc = rPc ρ L.pc := congrArg Th.pc hN.th
  rcases h with h | ⟨h1, h2, h4, h3⟩
  · exact .inl (by rw [h]; rfl)
  · refine .inr ⟨hp.trans (idle_re h1), by rw [hpc, tx_re]; exact h2, ?_, ?_⟩
    · have hi : L.pc ≠ .idle := fun h => by rw [h] at h2; cases h2
      rw [hh hi, hpc]; exact went_re.mpr h4
    rw [hpc]; exact threw_re hr (fun a ha => hN.link a (hu a ha)) h3

/-! ## Runs that go on for ever -/

section
variable {v : Fin n → α} {K : Fin n → Fin n → Bool} {H : History k v K}

theorem hist_run : ∀ i, LRun v K (H.events i) (H.r i)
  | 0 => by rw [H.start]; exact .init
  | i + 1 => .step (hist_run i) ⟨_, H.step i⟩

/-- A step of another thread does not change what is inside `t`, and does not turn the serials back. -/
theorem hist_other {i} (h : H.who i ≠ t) : ((H.r (i + 1)).at t).toTh = ((H.r i).at t).toTh ∧ (H.r i).mem.next ≤ (H.r (i + 1)).mem.next ∧
    (H.r i).fresh ≤ (H.r (i + 1)).fresh := by
  obtain ⟨ch, m', pc', b, hs, he⟩ : LStep _ _ _ _ := ⟨_, H.step i⟩
  rw [he]
  refine ⟨upd_ne _ _ (Ne.symm h), ?_, tick_fresh (L := (H.r i).at (H.who i))⟩
  show _ ≤ (tick _ ch m' pc').mem.next
  rw [tick_mem]; exact step_next hs

/-- If there is such a time for every node, there is one for all of them. -/
theorem common {P : Fin n → Nat → Prop} (h : ∀ a, ∃ i, ∀ j, i ≤ j → P a j) : ∃ i, ∀ a j, i ≤ j → P a j := by
  have : ∀ l : List (Fin n), ∃ i, ∀ a ∈ l, ∀ j, i ≤ j → P a j := fun l => by
    induction l with
    | nil => exact ⟨0, nofun⟩
    | cons a l ih =>
      obtain ⟨i, h1⟩ := ih; obtain ⟨i', h2⟩ := h a
      refine ⟨max i i', fun b hb j hj => ?_⟩
      rcases List.mem_cons.mp hb with rfl | hb
      · exact h2 j (by omega)
      · exact h1 b hb j (by omega)
  obtain ⟨i, h1⟩ := this (List.finRange n)
  exact ⟨i, fun a => h1 a (List.mem_finRange a)⟩

/-- `t` moves some day.  Until then the two runs still match. -/
theorem hist_wait {S : Fin n → Prop} {T : Nat} (hq : ∀ i, T ≤ i → ∀ a, S a → ¬ H.Hits t i a) {L : Live n α} : ∀ d i, T ≤ i → H.who (i + d) = t →
    Sim S L ((H.r i).at t) → ∃ j, i ≤ j ∧ H.who j = t ∧ Sim S L ((H.r j).at t) := by
  intro d
  induction d with
  | zero => exact fun i _ h hs => ⟨i, Nat.le_refl _, h, hs⟩
  | succ d ih =>
    intro i hi h hs
    by_cases hw : H.who i = t
    · exact ⟨i, Nat.le_refl _, hw, hs⟩
    · obtain ⟨h1, h2, h3⟩ := hist_other (H := H) hw
      have hn : ∀ a, S a → (H.r (i + 1)).mem.link a = (H.r i).mem.link a ∧ (H.r (i + 1)).ser a = (H.r i).ser a := fun a ha =>
        ⟨Classical.byContradiction fun h => hq i hi a ha ⟨hw, .inl h⟩, Classical.byContradiction fun h => hq i hi a ha ⟨hw, .inr h⟩⟩
      obtain ⟨j, h4, h5, h6⟩ := ih (i + 1) (by omega) (by rw [show i + 1 + d = i + (d + 1) by omega]; exact h)
        (hs.other h1 h2 h3 (fun a ha => (hn a ha).1) fun a ha => (hn a ha).2)
      exact ⟨j, by omega, h5, h6⟩

/-- What happens to a thread alone also happens in the real run, if nobody writes to the nodes that `t` looks at. -/
theorem hist_follow {S : Fin n → Prop} {T : Nat} {tx : Tx n α} {E : Live n α → Event n α → Live n α → Prop} (hE : Keep ord E) (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t)
    (hl : ∀ i, T ≤ i → H.who i = t → loop ord tx ((H.r i).at t) = some ((H.r (i + 1)).at t, H.ev i))
    (hS : ∀ i, T ≤ i → ∀ a, H.Sees ord t i a → S a) (hq : ∀ i, T ≤ i → ∀ a, S a → ¬ H.Hits t i a) {L : Live n α} (hc : Comes ord t tx E L) :
    ∀ i, T ≤ i → Old L → Sim S L ((H.r i).at t) → ∃ j, i ≤ j ∧ H.who j = t ∧ E ((H.r j).at t) (H.ev j) ((H.r (j + 1)).at t) := by
  have go : ∀ {w} {L L1 : Live n α} {e}, Inv t w L → loop ord tx L = some (L1, e) → ∀ i, T ≤ i → Old L → Sim S L ((H.r i).at t) →
      ∃ j, i ≤ j ∧ H.who j = t ∧ (E L e L1 → E ((H.r j).at t) (H.ev j) ((H.r (j + 1)).at t)) ∧ Sim S L1 ((H.r (j + 1)).at t) := fun {w L L1 e} h1 h3 i hi ho hs => by
    obtain ⟨j', h4, h5⟩ := often i
    obtain ⟨j, h6, h7, h8⟩ := hist_wait hq (j' - i) i hi (by rw [show i + (j' - i) = j' by omega]; exact h5) hs
    have hu : ∀ a, Uses ord L.pc a → S a := fun a ha => by
      obtain ⟨ρ, σ, _, _, _, _, hth, _⟩ := h8
      exact hS j (by omega) a ⟨h7, by rw [show ((H.r j).th t).pc = rPc ρ L.pc from congrArg Th.pc hth]; exact uses_re.mpr ha⟩
    obtain ⟨ρ, σ, M1, h9, hr, hN, hh, hp, h10⟩ := h8.step h1 ho hu h3
    rw [hl j (by omega) h7] at h9
    obtain ⟨e1, e2⟩ := Prod.mk.inj (Option.some.inj h9)
    subst e1
    exact ⟨j, h6, h7, fun h => e2 ▸ hE hr hN hu hh hp h, h10⟩
  induction hc with
  | now h1 h3 h4 =>
    intro i hi ho hs
    obtain ⟨j, h5, h6, h7, _⟩ := go h1 h3 i hi ho hs
    exact ⟨j, h5, h6, h7 h4⟩
  | later h1 h3 _ ih =>
    intro i hi ho hs
    obtain ⟨j, h5, h6, _, h7⟩ := go h1 h3 i hi ho hs
    obtain ⟨j', h8, h9, h10⟩ := ih (j + 1) (by omega) (ho.loop h3) h7
    exact ⟨j', by omega, h9, h10⟩

/-- If no node is looked at by `t` again and again and written to by others again and again, `E` happens. -/
theorem hist_ends {tx : Tx n α} {E : Live n α → Event n α → Live n α → Prop} (hE : Keep ord E) {i0 : Nat} (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t) (hl : H.Loops ord t tx i0)
    (hc : ∀ i, i0 ≤ i → Comes ord t tx E ((H.r i).at t))
    (hno : ¬ ∃ a, (∀ i, ∃ j, i ≤ j ∧ H.Sees ord t j a) ∧ ∀ i, ∃ j, i ≤ j ∧ H.Hits t j a) : ∃ i, i0 ≤ i ∧ H.who i = t ∧ H.Calm ord t i ∧ E ((H.r i).at t) (H.ev i) ((H.r (i + 1)).at t) := by
  -- from `T0` on, the others do not write to the nodes that `t` looks at
  have h1 : ∀ a, ∃ i, ∀ j, i ≤ j → (∀ j', j ≤ j' → ¬ H.Hits t j' a) ∨ ∀ j', j ≤ j' → ¬ H.Sees ord t j' a := fun a => by
    refine Classical.byContradiction fun h => hno ⟨a, fun i => ?_, fun i => ?_⟩
    · refine Classical.byContradiction fun h2 => h ⟨i, fun j hj => .inr fun j' hj' h3 => h2 ⟨j', by omega, h3⟩⟩
    · refine Classical.byContradiction fun h2 => h ⟨i, fun j hj => .inl fun j' hj' h3 => h2 ⟨j', by omega, h3⟩⟩
  obtain ⟨T0, h1⟩ := common h1
  let S : Fin n → Prop := fun a => ∃ j, T0 ≤ j ∧ H.Sees ord t j a
  have h2 : ∀ a, S a → ∀ j, T0 ≤ j → ¬ H.Hits t j a := fun a ⟨j0, h3, h4⟩ j hj => by
    rcases h1 a T0 (Nat.le_refl _) with h5 | h5
    · exact h5 j hj
    · exact absurd h4 (h5 j0 h3)
  -- by `T1`, it has looked at each of these at least once after `T0`
  obtain ⟨T1, h3⟩ : ∃ i, ∀ a j, i ≤ j → S a → ∃ j', T0 ≤ j' ∧ j' < j ∧ H.Sees ord t j' a := common fun a => by
    by_cases ha : S a
    · obtain ⟨j0, h3, h4⟩ := ha; exact ⟨j0 + 1, fun j hj _ => ⟨j0, h3, by omega, h4⟩⟩
    · exact ⟨0, fun _ _ h => absurd h ha⟩
  let T := max (max T0 T1) i0
  have t0 : T0 ≤ T := by omega
  have t1 : T1 ≤ T := by omega
  have t2 : i0 ≤ T := by omega
  have calm : ∀ i, T ≤ i → H.Calm ord t i := fun i hi a ha j hj hh => by
    have hS : S a := ⟨i, by omega, ha⟩
    have hj0 : j < T0 := Nat.lt_of_not_le fun h => h2 a hS j h hh
    obtain ⟨j', h4, h5, h6⟩ := h3 a i (by omega) hS
    exact ⟨j', by omega, h5, h6⟩
  obtain ⟨j, h4, h5, h6⟩ := hist_follow (S := S) (T := T) hE often (fun i hi hw => (hl i (by omega) hw (calm i hi)).1) (fun i hi a ha => ⟨i, by omega, ha⟩)
    (fun i hi a ha => h2 a ha i (by omega)) (hc T t2) T (Nat.le_refl _) (lrun_old (hist_run T) t) .refl
  exact ⟨j, by omega, h5, calm j h4, h6⟩

/-- When another thread moves, `t` stays where it is. -/
theorem hist_stay {i} (h : H.who i ≠ t) : ((H.r (i + 1)).th t).pc = ((H.r i).th t).pc := congrArg Th.pc (hist_other h).1
/-- A step of `t`. -/
theorem hist_mine {i} (h : H.who i = t) : ∃ ch m', KameDag.step (H.r i).mem ((H.r i).th t).pc ch = some (m', ((H.r (i + 1)).th t).pc, H.ev i) := by
  obtain ⟨m', pc', b, hs, he⟩ := H.step i
  subst h
  refine ⟨H.ch i, m', ?_⟩
  rw [he]; dsimp only; rw [upd_same]
  rw [show (tick ((H.r i).at (H.who i)) (H.ch i) m' pc').pc = pc' from tick_pc]; exact hs
theorem hist_ne_crashed {i} : ((H.r i).th t).pc ≠ .crashed := inv_ne_crashed (lrun_inv (hist_run i) t)

/-- If there is never a Snapshot, it is `Trying` for ever. -/
theorem hist_trying {tx : Tx n α} {i0 : Nat} (ht : Trying tx ((H.r i0).th t).pc) (hn : ∀ i, i0 ≤ i → H.who i = t → ∀ q, H.ev i ≠ .snapshot tx q) :
    ∀ i, i0 ≤ i → Trying tx ((H.r i).th t).pc := by
  intro i hi
  induction hi with
  | refl => exact ht
  | @step i hi ih =>
    rw [Nat.succ_eq_add_one]
    by_cases h : H.who i = t
    · obtain ⟨ch, m', hs⟩ := hist_mine h
      rcases step_trying hs ih with h1 | ⟨q, h1⟩ | h1
      · exact h1
      · exact absurd h1 (hn i hi h q)
      · exact absurd h1 hist_ne_crashed
    · rw [hist_stay h]; exact ih

/-- While it repeats `tx`, `t` is `idle` or inside `tx`. -/
theorem hist_busy {tx : Tx n α} {i0 : Nat} (hl : H.Loops ord t tx i0) (ht : ((H.r i0).th t).pc = .idle ∨ ((H.r i0).th t).pc.tx = some tx) :
    ∀ i, i0 ≤ i → ((H.r i).th t).pc = .idle ∨ ((H.r i).th t).pc.tx = some tx := by
  intro i hi
  induction hi with
  | refl => exact ht
  | @step i hi ih =>
    rw [Nat.succ_eq_add_one]
    by_cases h : H.who i = t
    · rcases ih with ih | ih
      · have h1 := hl i hi h fun a ha => by
          have := ha.2; rw [ih] at this; exact this.elim
        have h1 := h1.1
        unfold loop at h1
        rw [show ((H.r i).at t).pc = .idle from ih] at h1
        have h2 := congrArg Live.toTh (congrArg Prod.fst (Option.some.inj h1))
        have h3 : ((H.r (i + 1)).th t).pc = .snapshot tx := by
          have := congrArg Th.pc h2; exact this.symm.trans tick_pc
        rw [h3]; exact .inr rfl
      · obtain ⟨ch, m', hs⟩ := hist_mine h
        rcases (step_stay hs ih).1 with h1 | h1 | h1
        · exact .inr h1
        · exact .inl h1
        · exact absurd h1 hist_ne_crashed
    · rw [hist_stay h]; exact ih
end
end KameLive
