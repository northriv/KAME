import KameLive.Rename
/-!
Proof (26): nodes that `t` does not look at do not matter for its step.  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)}

/-- The nodes in `S`, the numbers, and the inside of the thread are the same. -/
structure Near (S : Fin n → Prop) (L M : Live n α) : Prop where
  th : M.toTh = L.toTh
  next : M.mem.next = L.mem.next
  fresh : M.fresh = L.fresh
  link : ∀ a, S a → M.mem.link a = L.mem.link a
  ser : ∀ a, S a → M.ser a = L.ser a

/-- Two shared memories are the same in the nodes in `S` and in the next number. -/
def NearM (S : Fin n → Prop) (m m' : Mem n α) : Prop := m'.next = m.next ∧ ∀ a, S a → m'.link a = m.link a

theorem NearM.set {S : Fin n → Prop} {m m2 : Mem n α} (h : NearM S m m2) (a x) : NearM S (m.set a x) (m2.set a x) :=
  ⟨congrArg (· + 1) h.1, fun b hb => by
    show upd m2.link a ⟨m2.next, x⟩ b = upd m.link a ⟨m.next, x⟩ b
    unfold upd; split
    · rw [h.1]
    · exact h.2 b hb⟩
theorem NearM.set_eq {S : Fin n → Prop} {m m2 : Mem n α} (h : NearM S m m2) (a x) : (m2.set a x).link a = (m.set a x).link a := by
  rw [set_same, set_same, h.1]

/-- The same after a step, too: the place and the event are equal, and shared memory is the same in `S`. -/
def NearR (S : Fin n → Prop) : Option (Mem n α × Pc n α × Event n α) → Option (Mem n α × Pc n α × Event n α) → Prop
  | some r, some r' => NearM S r.1 r'.1 ∧ r'.2 = r.2
  | none, none => True
  | _, _ => False

section
variable {S : Fin n → Prop} {m m2 : Mem n α}

theorem nearR_ite {c c' : Prop} [Decidable c] [Decidable c'] (h : c' ↔ c) {a b a' b'} (h1 : c → NearR (α := α) S a a') (h2 : ¬ c → NearR S b b') :
    NearR S (if c then a else b) (if c' then a' else b') := by
  by_cases hc : c
  · rw [ite_eq_left hc, ite_eq_left (h.mpr hc)]; exact h1 hc
  · rw [ite_eq_right hc, ite_eq_right (fun h' => hc (h.mp h'))]; exact h2 hc
theorem nearR_refl (h : NearM S m m2) {p : Pc n α × Event n α} : NearR S (some (m, p)) (some (m2, p)) := ⟨h, rfl⟩
theorem nearR_some {m m2 : Mem n α} (h : NearM S m m2) {p p' : Pc n α × Event n α} (e : p' = p) : NearR S (some (m, p)) (some (m2, p')) := ⟨h, e⟩

/-- If the nodes that it looks at are the same, so is the step. -/
theorem step_near (h : NearM S m m2) {pc : Pc n α} (hu : ∀ a, Uses ord pc a → S a) {ch : Choice n α}
    (hc : ∀ tx outer F c, pc = .collect tx outer F ∨ pc = .phase3 tx outer F → ch = .child c ∨ ch = .same c → S c)
    (hst : ∀ why es me, pc = .unbundle why es me → me.node = why.start) :
    NearR S (step m pc ch) (step m2 pc ch) := by
  have com : ∀ {tx : Tx n α} {x nx goal}, NearR S (some (committed m tx x nx goal)) (some (committed m2 tx x nx goal)) := fun {tx x nx goal} => by
    cases goal <;> simp only [committed, h.1] <;> exact ⟨h.set _ _, rfl⟩
  cases pc with
  | idle => cases ch <;> first | exact trivial | exact ⟨h, rfl⟩
  | crashed => cases ch <;> exact trivial
  | release tx old nx path c keep ops =>
    have hl := h.2 _ (hu c rfl)
    cases ch <;> simp only [step] <;> try exact trivial
    · rw [hl]; split
      · exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => ⟨h, rfl⟩
      · exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => ⟨h, rfl⟩
    · exact ⟨h, rfl⟩
  | unload tx old u =>
    have hl := h.2 _ (hu u.c rfl)
    cases ch <;> simp only [step] <;> try exact trivial
    · rw [hl]; exact nearR_ite .rfl (fun _ => ⟨h.set _ _, rfl⟩) fun _ => ⟨h, rfl⟩
    · exact ⟨h, rfl⟩
  | gather tx j =>
    have hl := h.2 _ (hu j.c rfl)
    cases ch <;> simp only [step] <;> try exact trivial
    · rw [hl]; split
      · exact ⟨h, rfl⟩
      · exact ⟨h, rfl⟩
      · refine nearR_ite .rfl (fun _ => ?_) fun _ => ⟨h, rfl⟩
        split <;> exact ⟨h, rfl⟩
    · exact ⟨h, rfl⟩
    · exact ⟨h, rfl⟩
  | attach tx j w q =>
    have hl := h.2 _ (hu j.c rfl)
    cases ch <;> simp only [step] <;> try exact trivial
    · rw [hl]
      refine nearR_ite .rfl (fun _ => ?_) fun _ => ⟨h, rfl⟩
      split
      · exact ⟨h.set _ _, rfl⟩
      · exact ⟨h, rfl⟩
    · exact ⟨h, rfl⟩
  | snapshot tx =>
    have hl := h.2 _ (hu tx.node rfl)
    cases ch <;> simp only [step] <;> try exact trivial
    rw [hl]
    split
    · exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => ⟨h, rfl⟩
    · exact ⟨h, rfl⟩
  | enter tx outer x wx =>
    have hl := h.2 _ (hu x rfl)
    cases ch <;> simp only [step] <;> try exact trivial
    · rw [hl]
      split
      · exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => nearR_ite .rfl (fun _ => ⟨h.set _ _, by rw [h.set_eq]⟩) fun _ => trivial
      · trivial
    · exact ⟨h, rfl⟩
    · split
      · exact ⟨h, rfl⟩
      · trivial
  | collect tx outer F =>
    have hl := h.2 _ (hu F.node (.inl rfl))
    cases ch <;> simp only [step] <;> try exact trivial
    · rw [hl]; exact nearR_ite .rfl (fun _ => ⟨h.set _ _, by rw [h.set_eq]⟩) fun _ => trivial
    · exact ⟨h, rfl⟩
    · rename_i c
      have hl := h.2 _ (hc _ _ _ c (.inl rfl) (.inl rfl))
      rw [hl]
      refine nearR_ite .rfl (fun _ => nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => ?_) fun _ => trivial
      split
      · exact ⟨h, rfl⟩
      · refine nearR_ite .rfl (fun _ => ?_) fun _ => ⟨h, rfl⟩
        split <;> exact ⟨h, rfl⟩
  | phase3 tx outer F =>
    have hl := h.2 _ (hu F.node (.inl rfl))
    cases ch <;> simp only [step] <;> try exact trivial
    · rw [hl]; exact nearR_ite .rfl (fun _ => ⟨h.set _ _, by rw [h.set_eq]⟩) fun _ => trivial
    · exact ⟨h, rfl⟩
    · rename_i c
      have hl := h.2 _ (hc _ _ _ c (.inr rfl) (.inl rfl))
      rw [hl]; exact nearR_ite .rfl (fun _ => ⟨h.set _ _, rfl⟩) fun _ => trivial
    · rename_i c
      have hl := h.2 _ (hc _ _ _ c (.inr rfl) (.inr rfl))
      rw [hl]; exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => trivial
    · exact ⟨h, rfl⟩
    · rw [hl]; exact nearR_ite .rfl (fun _ => ⟨h.set _ _, by rw [h.set_eq]⟩) fun _ => trivial
  | disturbed tx F outer =>
    have hl := h.2 _ (hu F.node rfl)
    cases ch <;> simp only [step] <;> try exact trivial
    rw [hl]; exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => ⟨h, rfl⟩
  | commit tx old nx goal =>
    have hl := h.2 _ (hu tx.node (.inl rfl))
    cases tx with
    | single x f =>
      simp only [Tx.node] at hl
      cases ch <;> simp only [step] <;> try exact trivial
      · rw [hl]; split
        · exact nearR_ite .rfl (fun _ => ⟨h.set _ _, rfl⟩) fun _ => ⟨h, rfl⟩
        · exact ⟨h, rfl⟩
      · exact ⟨h, rfl⟩
    | tree x f ops =>
      simp only [Tx.node] at hl
      have hok : NearR S (step m (.commit (.tree x f ops) old nx goal) .ok) (step m2 (.commit (.tree x f ops) old nx goal) .ok) := by
        simp only [step]; rw [hl]; split
        · exact nearR_ite .rfl (fun _ => com) fun _ => ⟨h, rfl⟩
        · exact ⟨h, rfl⟩
      cases ch with
      | ok => exact hok
      | fail => cases goal <;> exact ⟨h, rfl⟩
      | collide => cases goal <;> first | exact trivial | exact ⟨h, rfl⟩
      | _ => cases goal <;> exact trivial
  | climb why path =>
    cases ch <;> simp only [step] <;> try exact trivial
    · split
      · rename_i p _ _
        have hl := h.2 _ (hu p rfl)
        rw [hl]; split <;> exact ⟨h, rfl⟩
      · trivial
    · exact ⟨h, rfl⟩
  | check why up es todo =>
    cases ch <;> simp only [step] <;> try exact trivial
    · split
      · rename_i a wa rest
        have hl := h.2 _ (hu a (.inr (.inr ⟨_, List.mem_cons_self, rfl⟩)))
        rw [hl]
        refine nearR_ite .rfl (fun _ => ?_) fun _ => ⟨h, rfl⟩
        split
        · exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => ⟨h, rfl⟩
        · exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => ⟨h, rfl⟩
        · exact ⟨h, rfl⟩
      · trivial
    · exact ⟨h, rfl⟩
  | unbundle why es me =>
    cases ch <;> simp only [step] <;> try exact trivial
    · cases es with
      | cons e es =>
        have hl := h.2 _ (hu e.node rfl)
        dsimp only
        rw [hl, h.set_eq]
        refine nearR_ite .rfl (fun _ => ?_) fun _ => trivial
        split <;> exact ⟨h.set _ _, rfl⟩
      | nil =>
        have hl := h.2 _ (hu me.node rfl)
        dsimp only
        rw [hl]
        refine nearR_ite .rfl (fun _ => ?_) fun _ => trivial
        cases why with
        | snapshot => trivial
        | promote => exact ⟨h.set _ _, rfl⟩
        | commit tx old nx goal =>
          cases tx
          · exact com
          · exact ⟨h.set _ _, rfl⟩
        | collect tx outer F c w =>
          have hcn : me.node = c := hst _ _ _ rfl
          subst hcn
          dsimp only
          rw [h.set_eq]; exact ⟨h.set _ _, rfl⟩
        | online tx j =>
          have hcn : me.node = j.c := hst _ _ _ rfl
          dsimp only
          rw [← hcn, h.set_eq]; exact ⟨h.set _ _, rfl⟩
    · split <;> exact ⟨h, rfl⟩
    · cases why with
      | collect tx outer F c w => exact nearR_ite .rfl (fun _ => ⟨h, rfl⟩) fun _ => trivial
      | _ => trivial

theorem Near.tag {L M : Live n α} (h : Near S L M) {a} (ha : S a) : M.tag a = L.tag a := by
  unfold Live.tag; rw [h.ser a ha, show M.me = L.me from congrArg Th.me h.th]

/-- So is the step that it chooses. -/
theorem choose_near {L M : Live n α} (h : Near S L M) (hu : ∀ a, Uses ord L.pc a → S a) : choose ord M = choose ord L := by
  have hp : M.pc = L.pc := congrArg Th.pc h.th
  have hmk : M.marks = L.marks := congrArg Th.marks h.th
  have hmv : M.moved = L.moved := congrArg Th.moved h.th
  have hcl : M.col = L.col := congrArg Th.col h.th
  unfold choose
  rw [hp, hmk, hmv, hcl]
  cases hpc : L.pc with
  | enter tx outer x wx => rw [hpc] at hu; dsimp only; rw [h.tag (hu x rfl)]
  | collect tx outer F => rw [hpc] at hu; dsimp only; rw [h.link _ (hu F.node (.inl rfl))]
  | phase3 tx outer F =>
    rw [hpc] at hu; dsimp only
    rw [h.link _ (hu F.node (.inl rfl))]
    split
    · rfl
    · split
      · rename_i c hc
        rw [h.link _ (hu c (.inr hc)), h.tag (hu c (.inr hc))]
      · rfl
  | commit tx old nx goal =>
    cases goal with
    | online j => rw [hpc] at hu; dsimp only; unfold isMine; rw [h.link _ (hu j.c (.inr rfl))]
    | _ => rfl
  | _ => rfl

theorem hit_congr {tag tag' : Fin n → Bool} {c} (hc : tag' c = tag c) : ∀ {es : List (Entry n α)} {b}, (∀ e ∈ es, tag' e.node = tag e.node) →
    hit tag' c es b = hit tag c es b
  | [], _, _ => rfl
  | [e], b, he => by
    show (if _ then b || tag' e.node else tag' c) = (if _ then b || tag e.node else tag c)
    rw [he e (by simp), hc]
  | e :: e' :: es, b, he => by
    show hit tag' c (e' :: es) (if _ then b || tag' e.node else tag' e'.node) = hit tag c (e' :: es) (if _ then b || tag e.node else tag e'.node)
    rw [he e (by simp), he e' (by simp)]
    exact hit_congr hc fun x hx => he x (List.mem_cons_of_mem _ hx)
theorem renumber_congr {ser ser' : Fin n → Nat} {top} : ∀ {es : List (Entry n α)}, (∀ e ∈ es, ser' e.node = ser e.node) →
    renumber ser' top es = renumber ser top es
  | [], _ => rfl
  | [_], _ => rfl
  | e :: e' :: es, he => by
    show _ :: renumber ser' top (e' :: es) = _ :: renumber ser top (e' :: es)
    rw [renumber_congr fun x hx => he x (List.mem_cons_of_mem _ hx), he e' (by simp)]

theorem mid_near {L M : Live n α} (h : Near S L M) {m1 m2 pc'} (hm : NearM S m1 m2)
    (hk : ∀ why up es todo, L.pc = .check why up es todo → ∀ why' es' me', pc' = .unbundle why' es' me' → S why'.start ∧ ∀ e ∈ es', S e.node) :
    Near S (mid L m1 pc') (mid M m2 pc') := by
  have hp : M.pc = L.pc := congrArg Th.pc h.th
  have e1 : newsAt M pc' = newsAt L pc' := by
    unfold newsAt; rw [hp, show M.news = L.news from congrArg Th.news h.th]
    split <;> try rfl
    rename_i why0 up es0 todo why e es me hpc
    obtain ⟨_, h2⟩ := hk _ _ _ _ hpc _ _ _ rfl
    rw [h.ser _ (h2 e (by simp)), renumber_congr fun x hx => h.ser _ (h2 x hx)]
  have e2 : colAt M pc' = colAt L pc' := by
    unfold colAt; rw [hp, show M.col = L.col from congrArg Th.col h.th]
    split <;> try rfl
    rename_i why0 up es0 todo why e es me hpc
    obtain ⟨h1, h2⟩ := hk _ _ _ _ hpc _ _ _ rfl
    cases why with
    | collect tx outer F c w =>
      show (_ && hit M.tag c (e :: es) false) = (_ && hit L.tag c (e :: es) false)
      rw [hit_congr (c := c) (h.tag h1) fun x hx => h.tag (h2 x hx)]
    | online tx j =>
      show (decide ((M.mem.link j.c).content.parent ≠ _) && hit M.tag j.c (e :: es) false) = (decide ((L.mem.link j.c).content.parent ≠ _) && hit L.tag j.c (e :: es) false)
      rw [hit_congr (c := j.c) (h.tag h1) fun x hx => h.tag (h2 x hx), h.link j.c h1]
    | _ => rfl
  refine ⟨?_, hm.1, h.fresh, hm.2, h.ser⟩
  show ({ pc := pc', me := M.me, news := newsAt M pc', col := colAt M pc', moved := M.moved, marks := M.marks.drop (M.marks.length - Pc.depth pc'), passes := M.passes } : Th n α) =
    { pc := pc', me := L.me, news := newsAt L pc', col := colAt L pc', moved := L.moved, marks := L.marks.drop (L.marks.length - Pc.depth pc'), passes := L.passes }
  rw [e1, e2, show M.me = L.me from congrArg Th.me h.th, show M.moved = L.moved from congrArg Th.moved h.th,
    show M.marks = L.marks from congrArg Th.marks h.th, show M.passes = L.passes from congrArg Th.passes h.th]

theorem Near.set {L M A B : Live n α} (h : Near S L M) (hA : Near S A B) (a v) {f} {T T' : Th n α} (ht : T' = T) :
    Near S { mem := A.mem, ser := upd L.ser a v, fresh := f, toTh := T } { mem := B.mem, ser := upd M.ser a v, fresh := f, toTh := T' } :=
  ⟨ht, hA.next, rfl, hA.link, fun b hb => by
    show upd M.ser a v b = upd L.ser a v b
    unfold upd; split
    · rfl
    · exact h.ser b hb⟩

theorem fin_near {L M A B : Live n α} (h : Near S L M) (hA : Near S A B) {ch pc'} : Near S (fin L ch pc' A) (fin M ch pc' B) := by
  have hp : M.pc = L.pc := congrArg Th.pc h.th
  have hme : M.me = L.me := congrArg Th.me h.th
  have hmk : M.marks = L.marks := congrArg Th.marks h.th
  have hmv : M.moved = L.moved := congrArg Th.moved h.th
  have hnw : M.news = L.news := congrArg Th.news h.th
  have hps : M.passes = L.passes := congrArg Th.passes h.th
  unfold fin
  rw [hp, hme, hmk, hmv, hnw, hps, h.fresh, hA.th, h.next, hA.next]
  cases hpc : L.pc with
  | enter tx outer x wx =>
    dsimp only; split
    · split
      · exact ⟨rfl, hA.next, hA.fresh, hA.link, h.ser⟩
      · rw [hA.fresh]; exact h.set hA _ _ rfl
    · exact hA
  | collect tx outer F => cases ch <;> dsimp only <;> first | exact hA | (rw [hA.fresh]; exact h.set hA _ _ rfl)
  | phase3 tx outer F => cases outer <;> cases ch <;> dsimp only <;> first | exact hA | exact ⟨rfl, hA.next, rfl, hA.link, hA.ser⟩ | exact ⟨rfl, hA.next, hA.fresh, hA.link, hA.ser⟩ | (rw [hA.fresh]; exact h.set hA _ _ rfl)
  | unbundle why es me =>
    cases es with
    | cons e es => cases ch <;> dsimp only <;> first | exact hA | (rw [hA.fresh]; exact h.set hA _ _ rfl)
    | nil =>
      cases why with
      | collect tx outer F c w =>
        cases ch <;> dsimp only <;> try exact hA
        split
        · exact h.set hA _ _ rfl
        · exact h.set hA _ _ rfl
      | commit tx => cases tx <;> cases ch <;> dsimp only <;> first | exact hA | exact h.set hA _ _ rfl | (rw [hA.fresh]; exact h.set hA _ _ rfl)
      | _ => cases ch <;> dsimp only <;> first | exact hA | exact h.set hA _ _ rfl
  | commit tx old nx goal =>
    cases ch <;> dsimp only <;> try exact hA
    cases pc' <;> first | exact hA | (dsimp only; split <;> first | exact hA | (rw [hA.fresh]; exact h.set hA _ _ rfl))
  | unload | attach => cases ch <;> dsimp only <;> first | exact hA | (split <;> first | exact hA | exact h.set hA _ _ rfl | (rw [hA.fresh]; exact h.set hA _ _ rfl))
  | snapshot => exact ⟨rfl, hA.next, rfl, hA.link, hA.ser⟩
  | _ => exact hA

/-- So is the change of the serials. -/
theorem tick_near {L M : Live n α} (h : Near S L M) {ch m1 m2 pc'} (hm : NearM S m1 m2)
    (hk : ∀ why up es todo, L.pc = .check why up es todo → ∀ why' es' me', pc' = .unbundle why' es' me' → S why'.start ∧ ∀ e ∈ es', S e.node) :
    Near S (tick L ch m1 pc') (tick M ch m2 pc') := by
  rw [tick_eq, tick_eq]; exact fin_near h (mid_near h hm hk)

theorem edit_not_unbundle {tx : Tx n α} {old why es me} : ∀ {ops new}, edit tx old new ops ≠ .unbundle why es me
  | [], new => nofun
  | ⟨path, act⟩ :: ops, new => by
    cases act <;> simp only [edit] <;> (repeat' split) <;> first | exact edit_not_unbundle | nofun
theorem arrive_unbundle {why why' : Why n α} {es0 es' me me'} (h : (arrive why es0 me).1 = .unbundle why' es' me') : why' = why ∧ es' = es0 := by
  cases why with
  | snapshot tx =>
    simp only [arrive] at h; split at h
    · cases tx with
      | tree x f ops => exact absurd h edit_not_unbundle
      | single => cases h
    · cases h
  | commit => simp only [arrive] at h; split at h <;> cases h; exact ⟨rfl, rfl⟩
  | _ => cases h; exact ⟨rfl, rfl⟩
/-- The step that ends the walk up: the parents to replace are nodes on that path. -/
theorem check_unbundle {why : Why n α} {up es todo ch m' e} {why' : Why n α} {es' me'}
    (h : step m (.check why up es todo) ch = some (m', .unbundle why' es' me', e)) :
    why' = why ∧ es' = es ++ [⟨up.node, up.wrap, up.pkt.renewed⟩] := by
  have ag : why.again ≠ .unbundle why' es' me' := by cases why <;> nofun
  cases ch <;> simp only [step, reduceCtorEq] at h
  · split at h
    · split at h
      · split at h
        · split at h
          · cases h
          · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact arrive_unbundle h.2.1
        · split at h
          · cases h
          · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact arrive_unbundle h.2.1
        · cases h
      · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact absurd h.2.1 ag
    · cases h
  · simp only [Option.some.injEq, Prod.mk.injEq] at h; exact absurd h.2.1 ag

theorem choose_child {L : Live n α} {tx outer F c} (hp : L.pc = .collect tx outer F ∨ L.pc = .phase3 tx outer F)
    (h : choose ord L = .child c ∨ choose ord L = .same c) : Frame.next ord F = some c := by
  unfold choose at h
  rcases hp with hp | hp <;> rw [hp] at h <;> dsimp only at h
  · revert h; split
    · rename_i h'; intro h; rcases h with h | h <;> cases h; exact h'
    · split <;> (intro h; rcases h with h | h <;> cases h)
  · revert h; split
    · intro h; rcases h with h | h <;> cases h
    · split
      · rename_i h'
        repeat' split
        all_goals (intro h; rcases h with h | h <;> cases h)
        all_goals exact h'
      · repeat' split
        all_goals (intro h; rcases h with h | h <;> cases h)

/-- If the nodes that it looks at are the same, so are the step of the loop and what is after it. -/
theorem loop_near {L M : Live n α} {tx : Tx n α} (h : Near S L M) (hu : ∀ a, Uses ord L.pc a → S a)
    (hst : ∀ why es me, L.pc = .unbundle why es me → me.node = why.start)
    (hck : ∀ why up es todo, L.pc = .check why up es todo → ∃ x ∈ todo, x.1 = why.start)
    {L1 e} (hn : loop ord tx L = some (L1, e)) :
    ∃ M1, loop ord tx M = some (M1, e) ∧ Near S L1 M1 ∧ (L.pc ≠ .idle → hand ord M = hand ord L) := by
  have hp : M.pc = L.pc := congrArg Th.pc h.th
  have hm : NearM S L.mem M.mem := ⟨h.next, h.link⟩
  by_cases hi : L.pc = .idle
  · unfold loop at hn ⊢
    rw [hp, hi]; rw [hi] at hn
    cases hn
    exact ⟨_, rfl, tick_near h hm (by rw [hi]; nofun), fun h' => absurd rfl h'⟩
  · rw [loop_eq hi] at hn; rw [loop_eq (hp ▸ hi)]
    have key : ∀ {ch m1 pc1 e1}, step L.mem L.pc ch = some (m1, pc1, e1) →
        (∀ tx outer F c, L.pc = .collect tx outer F ∨ L.pc = .phase3 tx outer F → ch = .child c ∨ ch = .same c → S c) →
        ∃ m2, step M.mem L.pc ch = some (m2, pc1, e1) ∧ Near S (tick L ch m1 pc1) (tick M ch m2 pc1) := fun {ch m1 pc1 e1} h1 h2 => by
      have h3 := step_near hm hu h2 hst
      rw [h1] at h3
      cases h4 : step M.mem L.pc ch with
      | none => rw [h4] at h3; exact h3.elim
      | some r =>
        obtain ⟨m2, p2⟩ := r
        rw [h4] at h3
        obtain ⟨h5, h6⟩ := h3
        dsimp only at h6; subst h6
        refine ⟨m2, rfl, tick_near h h5 fun why up es todo hpc why' es' me' he => ?_⟩
        subst he; rw [hpc] at h1
        obtain ⟨rfl, rfl⟩ := check_unbundle h1
        obtain ⟨x, hx, e2⟩ := hck _ _ _ _ hpc
        rw [hpc] at hu
        refine ⟨hu _ (.inr (.inr ⟨x, hx, e2.symm⟩)), fun e he => ?_⟩
        rcases List.mem_append.mp he with he | he
        · exact hu _ (.inr (.inl ⟨e, he, rfl⟩))
        · rw [List.mem_singleton.mp he]; exact hu _ (.inl rfl)
    have hcc : ∀ tx outer F c, L.pc = .collect tx outer F ∨ L.pc = .phase3 tx outer F → choose ord L = .child c ∨ choose ord L = .same c → S c :=
      fun tx outer F c h1 h2 => hu c (by
        have := choose_child h1 h2
        rcases h1 with h1 | h1 <;> (rw [h1]; exact .inr this))
    have none_iff : ∀ {ch}, step L.mem L.pc ch = none → (∀ tx outer F c, L.pc = .collect tx outer F ∨ L.pc = .phase3 tx outer F → ch = .child c ∨ ch = .same c → S c) →
        step M.mem L.pc ch = none := fun {ch} h1 h2 => by
      have h3 := step_near hm hu h2 hst
      rw [h1] at h3
      cases h4 : step M.mem L.pc ch with
      | none => rfl
      | some r => rw [h4] at h3; exact h3.elim
    unfold next at hn ⊢
    split at hn
    · cases hn
    · rename_i hne
      rw [hp]
      split
      · rename_i h'; exact absurd h' hi
      · rw [choose_near h hu]
        cases h1 : step L.mem L.pc (choose ord L) with
        | some r =>
          obtain ⟨m1, pc1, e1⟩ := r
          rw [h1] at hn; cases hn
          obtain ⟨m2, h2, h3⟩ := key h1 hcc
          refine ⟨tick M (choose ord L) m2 pc1, by rw [h2], h3, fun _ => ?_⟩
          unfold hand; rw [choose_near h hu, h1, hp, h2]; rfl
        | none =>
          rw [h1] at hn; rw [none_iff h1 hcc]
          cases h2 : step L.mem L.pc .fail with
          | none => rw [h2] at hn; cases hn
          | some r =>
            obtain ⟨m1, pc1, e1⟩ := r
            rw [h2] at hn; cases hn
            obtain ⟨m2, h2, h3⟩ := key h2 (by intro _ _ _ _ _ h; rcases h with h | h <;> cases h)
            refine ⟨tick M .fail m2 pc1, by rw [h2]; rfl, h3, fun _ => ?_⟩
            unfold hand; rw [choose_near h hu, h1, hp, none_iff h1 hcc]
end
end KameLive
