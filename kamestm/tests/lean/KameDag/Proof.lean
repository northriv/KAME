import KameDag.Climb
/-!
Proof (10): from the start to the end.  No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

theorem init_inv (v : Fin n → α) (K : Fin n → Fin n → Bool) :
    MemInv (init k v K).mem (⟨fun _ => 0, fun _ _ => 0, fun _ => 0, fun _ => false⟩ : Ghost n k) ⟨v, K⟩ := by
  have own : ∀ a, ((init k v K).mem.link a).content = .own (.mk (v a) ((List.finRange n).any (K a)) 0
    fun c => if K a c then .null else .no) := fun _ => rfl
  have hno : ∀ a c s, (if K a c then .null else .no : Slot n α) ≠ .pkt s := fun a c s => by split <;> nofun
  refine ⟨fun a => a.isLt, fun a q h => ?_, fun a => ⟨_, .own (own a), rfl, ?_⟩, fun p r h _ c s hc => ?_,
    fun _ => Nat.zero_le _, fun _ _ => Nat.zero_le _, fun _ => Nat.zero_le _, fun p r c s q h hc _ => ?_⟩
  · rw [own] at h; cases h
    rcases Bool.eq_false_or_eq_true ((List.finRange n).any (K a)) with h | h
    · exact .of_missing h fun c s hc => absurd hc (hno a c s)
    · refine .no_kids fun c => ?_
      have := (List.any_eq_false.mp h) c (List.mem_finRange c)
      exact ite_eq_right this
  · funext c
    show Packet.kid (.mk _ _ _ _) c = K a c
    cases h : K a c <;> simp [Packet.kid, Packet.sub, h]
  · cases h.of_own (own p); exact absurd hc (hno p c s)
  · cases h.of_own (own p); exact absurd hc (hno p c s)

theorem replay_after {w : World n α} {t : Fin k} {e : Event n α} {es : List (Fin k × Event n α)} :
    replay w ((t, e) :: es) = (replay w es).after e := by cases e <;> rfl

variable [DecidableEq α]

theorem run_inv {v : Fin n → α} {K} {es : List (Fin k × Event n α)} {s : State n k α} (h : Run v K es s) :
    ∃ g : Ghost n k, MemInv s.mem g (replay ⟨v, K⟩ es) ∧ ∀ t, PcInv t s.mem g (s.pc t) := by
  induction h with
  | init => exact ⟨_, init_inv v K, fun _ => trivial⟩
  | @step es s t e s' _ hs ih =>
    obtain ⟨g, hm, hp⟩ := ih
    obtain ⟨ch, pc', h, hpc⟩ := hs
    obtain ⟨g', h1, h2, h3⟩ := step_ok hm (hp t) ch _ _ _ h
    refine ⟨g', by rw [replay_after]; exact h1, fun τ => ?_⟩
    rw [hpc]
    by_cases e : τ = t
    · subst e; rw [upd_same]; exact h2
    · rw [upd_ne _ _ e]; exact (hp τ).stable hm e (h3 τ e)

/-! ## Of which moment a snapshot is -/

/-- `q` shows the world at one moment after `t` started this transaction. -/
def Seen (W : List (Fin k × Event n α) → World n α) (t : Fin k) (es : List (Fin k × Event n α)) (tx : Tx n α)
    (q : Packet n α) : Prop :=
  ∃ after before, es = after ++ before ∧ (∀ tx', (t, .start tx') ∉ after) ∧ Shows (W before) tx q

omit [DecidableEq α] in
theorem Walk.map {m m' : Mem n α} (hr : ∀ b w, m'.link b = w → w.id < m.next → m.link b = w)
    {Φ Φ' : Packet n α → Prop} (hΦ : ∀ q, Φ q → Φ' q) {z : Fin n} {l : List (Fin n × Wrap n α)} :
    ∀ {up : Packet n α} {p}, Route m z p l → Walk m Φ up l → Walk m' Φ' up l := by
  induction l with
  | nil => exact fun _ _ => trivial
  | cons a l ih =>
    obtain ⟨a, w⟩ := a
    intro up p hR h hl
    obtain ⟨q, h3, h5, h6⟩ := h (hr a w hl hR.1)
    exact ⟨q, h3, fun e => hΦ _ (h5 e), ih hR.2.2.2 h6⟩

def Hist (W : List (Fin k × Event n α) → World n α) (t : Fin k) (es : List (Fin k × Event n α)) (m : Mem n α) :
    Pc n α → Prop
  | .check (.snapshot tx) up _ todo =>
      Walk m (fun q => (tx.isSingle || !q.missing) = true → Seen W t es tx q) up.pkt todo
  | _ => True

/-- The snapshot just made is the current packet. -/
def Now (m : Mem n α) : Event n α → Prop
  | .snapshot tx q => Latest m tx.node q ∧ (tx.isSingle || !q.missing) = true
  | _ => True

section
variable {W : List (Fin k × Event n α) → World n α} {t : Fin k} {es : List (Fin k × Event n α)}
  {m m' : Mem n α} {g g' : Ghost n k} {w : World n α}

omit [DecidableEq α] in
theorem Seen.cons {tx : Tx n α} {q : Packet n α} (h : Seen W t es tx q) {t' e}
    (he : ∀ tx', (t, .start tx') ≠ ((t', e) : Fin k × Event n α)) : Seen W t ((t', e) :: es) tx q := by
  obtain ⟨after, before, rfl, h1, h2⟩ := h
  exact ⟨_ :: after, before, rfl, fun tx' hin => (List.mem_cons.mp hin).elim (he tx') (h1 tx'), h2⟩

omit [DecidableEq α] in
theorem shows_now (hm : MemInv m g w) {tx : Tx n α} {q : Packet n α} (h : Latest m tx.node q)
    (hc : (tx.isSingle || !q.missing) = true) : Shows w tx q := by
  cases tx with
  | single x f => exact ⟨hm.val h, hm.kid h⟩
  | tree x f ops =>
    have hf : q.missing = false := by simpa [Tx.isSingle] using hc
    exact ⟨hm.view h hf, fun l r h' => hm.kid (hm.get_latest h hf l r h')⟩

omit [DecidableEq α] in
theorem hist_giveUp {tx : Tx n α} {outer} : Hist W t es m (giveUp tx outer) := by cases outer <;> trivial
omit [DecidableEq α] in
theorem hist_again {why : Why n α} : Hist W t es m why.again := by cases why <;> trivial
theorem hist_edit {tx : Tx n α} {old : Packet n α} : ∀ {ops new}, Hist W t es m (edit tx old new ops) := by
  intro ops
  induction ops with
  | nil => exact trivial
  | cons op ops ih =>
    intro new
    obtain ⟨path, act⟩ := op
    cases act <;> rw [edit] <;> (repeat' split) <;> first | exact ih | trivial
omit [DecidableEq α] in
theorem hist_gathered {tx : Tx n α} {j w' q} : Hist W t es m (gathered tx j w' q) := by
  unfold gathered; split <;> trivial
theorem hist_begin {tx : Tx n α} {q : Packet n α} : Hist W t es m (begin tx q).1 := by
  cases tx <;> first | exact hist_edit | trivial
theorem hist_bundled {tx : Tx n α} {outer x w' q} : Hist W t es m (bundled tx outer x w' q).1 := by
  cases outer <;> first | exact hist_begin | trivial
/-- Except while walking up the parents, `Hist` is trivial. -/
theorem step_other {pc pc' : Pc n α} {ch e} (hp : PcInv t m g pc) (h : step m pc ch = some (m', pc', e))
    (h1 : ∀ why path, pc ≠ .climb why path) (h2 : ∀ why up es todo, pc ≠ .check why up es todo) :
    Hist W t es m' pc' ∧ Now m' e := by
  have hb : ∀ {tx : Tx n α} {outer x} {m : Mem n α} {q : Packet n α}, Stack t m g tx x outer → (m.link x).content = .own q →
      q.missing = false → Now m (bundled tx outer x (m.link x) q).2 := by
    intro tx outer x m q hs hl hq
    cases outer with
    | snapshot => cases hs; exact ⟨.own hl, by simp [hq]⟩
    | _ => trivial
  have hcm : ∀ {tx x next goal}, some (committed m tx x next goal) = some (m', pc', e) → Hist W t es m' pc' ∧ Now m' e := by
    intro _ _ _ goal h; cases goal <;> cases h <;> exact ⟨trivial, trivial⟩
  cases pc with
  | climb => exact absurd rfl (h1 _ _)
  | check => exact absurd rfl (h2 _ _ _ _)
  | idle => cases ch <;> simp only [step, reduceCtorEq] at h; cases h; exact ⟨trivial, trivial⟩
  | snapshot tx =>
    cases ch <;> simp only [step, reduceCtorEq] at h
    split at h
    · rename_i q hq
      split at h
      · rename_i hc; cases h; exact ⟨hist_begin, .own hq, hc⟩
      · cases h; exact ⟨trivial, trivial⟩
    · cases h; exact ⟨trivial, trivial⟩
  | enter tx outer x w' =>
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h
      · rename_i i r hl
        split at h
        · rename_i hr
          cases h
          have := hb hp.1 (show (m.link x).content = .own r by rw [hl]) (by simpa using hr)
          rw [hl] at this
          exact ⟨hist_bundled, this⟩
        · split at h <;> cases h; exact ⟨trivial, trivial⟩
      · cases h
    · cases h; exact ⟨hist_giveUp, trivial⟩
    · split at h <;> cases h; exact ⟨trivial, trivial⟩
  | phase3 tx outer F =>
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h
      · cases h
        refine ⟨hist_bundled, ?_⟩
        cases outer with
        | snapshot =>
          have : F.node = tx.node := hp.2.1
          exact ⟨this ▸ .own (by rw [set_same]), by simp⟩
        | _ => trivial
      · cases h
    · cases h; exact ⟨hist_giveUp, trivial⟩
    · split at h <;> cases h; exact ⟨trivial, trivial⟩
    · split at h <;> cases h; exact ⟨trivial, trivial⟩
    · cases h; exact ⟨trivial, trivial⟩
    · split at h
      · rename_i hc
        cases h
        refine ⟨hist_bundled, ?_⟩
        cases outer with
        | snapshot => exact absurd hc.2.2.1 (by simp [Caller.inner])
        | _ => trivial
      · cases h
  | unload tx old u =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact ⟨hist_edit, trivial⟩ | exact ⟨trivial, trivial⟩
  | commit tx old next goal =>
    cases tx <;> cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | exact hcm h | (cases h; first | exact ⟨trivial, trivial⟩ | exact ⟨hist_edit, trivial⟩)
  | gather tx j =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact ⟨hist_edit, trivial⟩ | exact ⟨hist_gathered, trivial⟩ | exact ⟨trivial, trivial⟩
  | attach tx j w' q =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact ⟨hist_edit, trivial⟩ | exact ⟨trivial, trivial⟩
  | release tx old new path c keep ops =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact ⟨trivial, trivial⟩ | exact ⟨hist_edit, trivial⟩
  | unbundle why es me =>
    cases es <;> cases why <;> cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first | exact hcm h | (cases h; exact ⟨hist_gathered, trivial⟩) | (cases h; done) | (cases h; exact ⟨trivial, trivial⟩) | (cases h; exact ⟨hist_again, trivial⟩)
  | _ =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first | exact ⟨trivial, trivial⟩ | exact ⟨hist_giveUp, trivial⟩

/-- A step keeps `Hist`.  A snapshot it makes shows one moment. -/
theorem step_hist {pc pc' : Pc n α} {ch e} (hm : MemInv m g (W es)) (hp : PcInv t m g pc)
    (hm' : (∀ tx, e ≠ .commit tx) → ∃ g' : Ghost n k, MemInv m' g' (W es))
    (hh : Hist W t es m pc) (h : step m pc ch = some (m', pc', e)) :
    Hist W t ((t, e) :: es) m' pc' ∧ ∀ tx q, e = .snapshot tx q → Seen W t es tx q := by
  have now : Now m' e → ∀ tx q, e = .snapshot tx q → Seen W t es tx q := fun hn tx q he => by
    subst he
    obtain ⟨g', h1⟩ := hm' nofun
    exact ⟨[], es, rfl, by simp, shows_now h1 hn.1 hn.2⟩
  have silent : ∀ {tx : Tx n α} {q}, Seen W t es tx q → Seen W t ((t, .silent) :: es) tx q :=
    fun h => h.cons fun _ h => by cases h
  cases pc with
  | climb why path =>
    obtain ⟨hw, hne, p0, hR⟩ := hp
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h
      · rename_i a i p keep rest
        have hpp : p = p0 := by obtain ⟨_, ⟨_, h⟩, _⟩ := hR; cases h; rfl
        subst hpp
        split at h
        · rename_i q hq
          cases h
          refine ⟨?_, fun _ _ h => by cases h⟩
          cases why with
          | snapshot tx =>
            exact walk_intro hm (fun q' h2 h5 => silent ⟨[], es, rfl, by simp, shows_now hm h2 h5⟩) (.own hq) hR
          | _ => trivial
        · cases h; exact ⟨trivial, fun _ _ h => by cases h⟩
      · cases h
    · cases h; exact ⟨hist_again, fun _ _ h => by cases h⟩
  | check why up es' todo =>
    obtain ⟨hw, hne, hR, hp'⟩ := hp
    clear hp' hw hne
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h
      · rename_i a w' rest
        split at h
        · rename_i hl
          have key : ∀ (q : Packet n α), found up.pkt a w' = some q →
              (if rest ≠ [] then some (m, .check why ⟨a, w', q⟩ (es' ++ [⟨up.node, up.wrap, up.pkt.renewed⟩]) rest, .silent) else
                some (m, (arrive why (es' ++ [⟨up.node, up.wrap, up.pkt.renewed⟩]) ⟨a, w', q⟩).1,
                  (arrive why (es' ++ [⟨up.node, up.wrap, up.pkt.renewed⟩]) ⟨a, w', q⟩).2)) = some (m', pc', e) →
              Hist W t ((t, e) :: es) m' pc' ∧ ∀ tx q, e = .snapshot tx q → Seen W t es tx q := by
            intro q hf h
            cases why with
            | snapshot tx =>
              obtain ⟨q', hf', h5, h6⟩ := hh hl
              rw [hf] at hf'; cases hf'
              split at h
              · cases h
                exact ⟨h6.map (fun _ _ h _ => h) (fun _ h h' => silent (h h')) hR.2.2.2, fun _ _ h => by cases h⟩
              · rename_i hrest
                have h5 := h5 (by simpa using hrest)
                simp only [arrive] at h
                split at h
                · rename_i hc
                  cases h
                  exact ⟨hist_begin, fun tx' q' e => by cases e; exact h5 hc⟩
                · cases h; exact ⟨trivial, fun _ _ h => by cases h⟩
            | _ =>
              split at h
              · cases h; exact ⟨trivial, fun _ _ h => by cases h⟩
              · simp only [arrive] at h
                (repeat' split at h) <;> cases h <;> exact ⟨trivial, fun _ _ h => by cases h⟩
          split at h
          · rename_i s hs; exact key s (by simp [found, hs]) h
          · rename_i p s hs hw'
            refine key s ?_ h
            unfold found
            rcases slot_cases (up.pkt.sub a) with h | h | ⟨r, h⟩
            · rw [h, hs]
            · rw [h, hs]
            · exact absurd h (hw' r)
          · cases h; exact ⟨trivial, fun _ _ h => by cases h⟩
        · cases h; exact ⟨hist_again, fun _ _ h => by cases h⟩
      · cases h
    · cases h; exact ⟨hist_again, fun _ _ h => by cases h⟩
  | _ =>
    have := step_other (W := W) (es := (t, e) :: es) hp h (by simp) (by simp)
    exact ⟨this.1, now this.2⟩

omit [DecidableEq α] in
/-- A step of another thread keeps `Hist`. -/
theorem Hist.other {t' : Fin k} (ht : t ≠ t') {pc : Pc n α} {e : Event n α} (hp : PcInv t m g pc)
    (hr : Rely t' t m g m' g') (h : Hist W t es m pc) : Hist W t ((t', e) :: es) m' pc := by
  cases pc with
  | check why up es' todo =>
    cases why with
    | snapshot tx =>
      exact Walk.map (fun _ _ h h' => (hr.old h h').1) (fun _ h h' => (h h').cons fun _ h => ht (Prod.mk.inj h).1) hp.2.2.1 h
    | _ => trivial
  | _ => trivial
end

/-! ## Which transaction is running -/

omit [DecidableEq α]

def Why.tx : Why n α → Tx n α
  | .snapshot tx | .promote tx | .commit tx _ _ _ | .collect tx _ _ _ _ | .online tx _ => tx

/-- The transaction a thread is running. -/
def Pc.tx : Pc n α → Option (Tx n α)
  | .idle | .crashed => none
  | .snapshot tx | .enter tx _ _ _ | .collect tx _ _ | .phase3 tx _ _ | .disturbed tx _ _ | .gather tx _ | .attach tx _ _ _
  | .release tx _ _ _ _ _ _ | .commit tx _ _ _ | .unload tx _ _ => some tx
  | .climb why _ | .check why _ _ _ | .unbundle why _ _ => some why.tx

/-- Goes on with it, or ends it. -/
def Goes (tx : Tx n α) (pc : Pc n α) : Prop := pc.tx = some tx ∨ pc.tx = none

theorem tx_giveUp {tx : Tx n α} {outer} : (giveUp tx outer).tx = some tx := by cases outer <;> rfl
theorem tx_again {why : Why n α} : why.again.tx = some why.tx := by cases why <;> rfl
theorem tx_gathered {tx : Tx n α} {j w q} : (gathered tx j w q).tx = some tx := by unfold gathered; split <;> rfl
theorem tx_edit [DecidableEq α] {tx : Tx n α} {old : Packet n α} : ∀ {ops new}, Goes tx (edit tx old new ops) := by
  intro ops
  induction ops with
  | nil => exact .inl rfl
  | cons op ops ih =>
    intro new
    obtain ⟨path, act⟩ := op
    cases act <;> rw [edit] <;> (repeat' split) <;> first | exact ih | exact .inl rfl | exact .inr rfl

/-- What one step can do: start one, go on with it, or end it. -/
def Moves (pc pc' : Pc n α) (e : Event n α) : Prop :=
  (∃ tx, e = .start tx ∧ pc'.tx = some tx) ∨
  (∃ tx, pc.tx = some tx ∧ Goes tx pc' ∧ (∀ tx', e ≠ .start tx') ∧ ∀ tx', e = .commit tx' → tx' = tx ∧ pc'.tx = none)

variable [DecidableEq α]

theorem tx_begin {tx : Tx n α} {q : Packet n α} : Goes tx (begin tx q).1 := by
  cases tx <;> first | exact tx_edit | exact .inl rfl
theorem tx_bundled {tx : Tx n α} {outer x w q} : Goes tx (bundled tx outer x w q).1 ∧
    (∀ tx', (bundled tx outer x w q).2 ≠ .start tx') ∧ ∀ tx', (bundled tx outer x w q).2 ≠ .commit tx' := by
  cases outer with
  | snapshot => exact ⟨tx_begin, fun _ h => (by cases h), fun _ h => (by cases h)⟩
  | _ => exact ⟨.inl rfl, fun _ h => (by cases h), fun _ h => (by cases h)⟩
theorem tx_arrive {why : Why n α} {es me} : Goes why.tx (arrive why es me).1 ∧
    (∀ tx', (arrive why es me).2 ≠ .start tx') ∧ ∀ tx', (arrive why es me).2 ≠ .commit tx' := by
  unfold arrive
  cases why <;> simp only <;> (repeat' split) <;>
    first | exact ⟨tx_begin, nofun, nofun⟩ | exact ⟨.inl rfl, nofun, nofun⟩ | exact ⟨.inr rfl, nofun, nofun⟩

theorem step_tx {m m' : Mem n α} {pc pc' : Pc n α} {ch e} (h : step m pc ch = some (m', pc', e)) : Moves pc pc' e := by
  have stay : ∀ {tx}, pc.tx = some tx → Goes tx pc' → (∀ tx', e ≠ .start tx') → (∀ tx', e ≠ .commit tx') → Moves pc pc' e :=
    fun h1 h2 h3 h4 => .inr ⟨_, h1, h2, h3, fun tx' h => absurd h (h4 tx')⟩
  have hcom : ∀ {tx x next goal}, pc.tx = some tx → some (committed m tx x next goal) = some (m', pc', e) → Moves pc pc' e := by
    intro tx x next goal h1 h
    cases goal with
    | done => cases h; exact .inr ⟨tx, h1, .inr rfl, nofun, fun tx' h => by cases h; exact ⟨rfl, rfl⟩⟩
    | raise => cases h; exact stay h1 (.inr rfl) nofun nofun
    | _ => cases h; exact stay h1 (.inl rfl) nofun nofun
  cases pc with
  | idle => cases ch <;> simp only [step, reduceCtorEq] at h; cases h; exact .inl ⟨_, rfl, rfl⟩
  | crashed => cases ch <;> simp only [step, reduceCtorEq] at h
  | commit tx old next goal =>
    cases tx <;> cases ch <;> cases goal <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;>
      first
      | exact hcom rfl h
      | (cases h; exact .inr ⟨_, rfl, .inr rfl, nofun, fun tx' h => by cases h <;> exact ⟨rfl, rfl⟩⟩)
      | (cases h; exact stay rfl (.inl rfl) nofun nofun)
      | (cases h; exact stay rfl tx_edit nofun nofun)
  | check why up es todo =>
    cases ch <;> simp only [step, reduceCtorEq] at h
    · (repeat' split at h) <;>
      first
      | (cases h; done)
      | (cases h; exact stay rfl (.inl rfl) nofun nofun)
      | (cases h; exact stay rfl (.inl tx_again) nofun nofun)
      | (cases h; exact stay rfl (.inr rfl) nofun nofun)
      | (cases h; exact stay rfl tx_arrive.1 tx_arrive.2.1 tx_arrive.2.2)
    · cases h; exact stay rfl (.inl tx_again) nofun nofun
  | unbundle why es me =>
    have hf : ∀ {e : Entry n α} {w why'}, why.follow e w = some why' → why'.tx = why.tx := by
      intro e w why' h
      cases why with
      | collect tx outer F c =>
        simp only [Why.follow] at h
        split at h
        · split at h <;> cases h; rfl
        · cases h; rfl
      | _ => cases h; rfl
    cases ch <;> simp only [step, reduceCtorEq] at h
    · split at h
      · split at h
        · split at h
          · rename_i h'; cases h; exact stay rfl (.inl (congrArg some (hf h'))) nofun nofun
          · cases h; exact stay rfl (.inl tx_again) nofun nofun
        · cases h
      · split at h
        · split at h
          · cases h
          · cases h; exact stay rfl (.inl rfl) nofun nofun
          · exact hcom rfl h
          · cases h; exact stay rfl (.inl rfl) nofun nofun
          · split at h <;> cases h <;> exact stay rfl (.inl rfl) nofun nofun
          · cases h; exact stay rfl (.inl tx_gathered) nofun nofun
        · cases h
    · split at h <;> cases h
      · exact stay rfl (.inr rfl) nofun nofun
      · exact stay rfl (.inl tx_again) nofun nofun
    · cases why with
      | collect tx outer F c =>
        simp only at h
        split at h <;> cases h; exact stay rfl (.inl rfl) nofun nofun
      | _ => cases h
  | _ =>
    cases ch <;> simp only [step, reduceCtorEq] at h <;> (repeat' split at h) <;> cases h <;>
      first
      | exact stay rfl (.inl rfl) nofun nofun
      | exact stay rfl (.inr rfl) nofun nofun
      | exact stay rfl (.inl tx_giveUp) nofun nofun
      | exact stay rfl (.inl tx_again) nofun nofun
      | exact stay rfl (.inl tx_gathered) nofun nofun
      | exact stay rfl tx_begin nofun nofun
      | exact stay rfl tx_edit nofun nofun
      | exact stay rfl tx_bundled.1 tx_bundled.2.1 tx_bundled.2.2

end KameDag
