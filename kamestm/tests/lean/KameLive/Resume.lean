import KameLive.Root
import KameLive.Local
/-!
Proof (18): moving on from the place where the thread stood.  No need to read this; Lean checks it.

The wrappers may have been replaced since it began to collect, so that what it remembers is old.  First, for the steps
that go up through the parents, check them, and take out, the proof has the form "if `Q` holds wherever this leads, it
holds now".  Then it is put together, beginning with the outer `bundle()`.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α} {Z : Prop}

/-- What always holds for the thread that stood still. -/
structure Inv (t : Fin k) (w : World n α) (L : Live n α) : Prop where
  good : Good t w L
  loc : Loc L

theorem Inv.next {L L1 : Live n α} (h : Inv t w L) (hn : KameLive.next ord L = some (L1, .silent)) : Inv t w L1 :=
  ⟨h.good.next hn, h.loc.next h.good hn⟩
theorem Inv.reach {L L1 : Live n α} (h : Inv t w L) (hr : Reach ord L L1) : Inv t w L1 := by
  induction hr with
  | refl => exact h
  | head h1 _ ih => exact ih (h.next h1)

/-- The step `choose` is possible. -/
theorem go {L : Live n α} {m' pc'} (h : Inv t w L) (hi : L.pc ≠ .idle) (hs : step L.mem L.pc (choose ord L) = some (m', pc', .silent)) :
    ∃ L1, KameLive.next ord L = some (L1, .silent) ∧ Inv t w L1 ∧ L1.pc = pc' ∧ L1.mem = m' :=
  ⟨_, next_eq hi hs, h.next (next_eq hi hs), tick_pc, tick_mem⟩
/-- The step `choose` is not possible, and it goes on as after a failure. -/
theorem back {L : Live n α} {m' pc'} (h : Inv t w L) (hi : L.pc ≠ .idle) (h0 : step L.mem L.pc (choose ord L) = none)
    (hs : step L.mem L.pc .fail = some (m', pc', .silent)) : ∃ L1, KameLive.next ord L = some (L1, .silent) ∧ Inv t w L1 ∧ L1.pc = pc' ∧ L1.mem = m' :=
  ⟨_, next_fail hi h0 hs, h.next (next_fail hi h0 hs), tick_pc, tick_mem⟩

/-- The outermost caller. -/
def Caller.root : Caller n α → Caller n α
  | .bundle _ outer => Caller.root outer
  | c => c
/-- If `Q` holds after a step, it holds before it. -/
def Back (ord : Fin n → List (Fin n)) (Q : Live n α → Prop) : Prop := ∀ L L1, KameLive.next ord L = some (L1, .silent) → Q L1 → Q L
theorem Back.reach {Q : Live n α → Prop} (h : Back ord Q) {L L1 : Live n α} (hr : Reach ord L L1) (hq : Q L1) : Q L := by
  induction hr with
  | refl => exact hq
  | head h1 _ ih => exact h _ _ h1 (ih hq)

section
variable {Q : Live n α → Prop} (hQ : Back ord Q)

include hQ in
/-- Goes up through the parents. -/
theorem climb_go {why : Why n α} (hA : ∀ L, Inv t w L → L.pc = why.again → Q L)
    (hK : ∀ L up es todo, Inv t w L → L.pc = .check why up es todo → Q L) :
    ∀ {L path}, Inv t w L → L.pc = .climb why path → Q L := by
  have key : ∀ d {L a i p keep rest}, Inv t w L → L.pc = .climb why ((a, ⟨i, .ref p keep⟩) :: rest) → Depth L.mem p d → Q L := by
    intro d
    induction d with
    | zero =>
      intro L a i p keep rest h hpc hd
      cases hd with | own hq =>
      have hc : choose ord L = .ok := by unfold choose; rw [hpc]
      obtain ⟨L1, h1, h2, h3, _⟩ := go h (by rw [hpc]; nofun) (by rw [hc, hpc]; exact step_climb_own hq)
      exact hQ _ _ h1 (hK _ _ _ _ h2 h3)
    | succ d ih =>
      intro L a i p keep rest h hpc hd
      cases hd with
      | @up _ p' keep' _ hq hd =>
      have hc : choose ord L = .ok := by unfold choose; rw [hpc]
      obtain ⟨L1, h1, h2, h3, h4⟩ := go h (by rw [hpc]; nofun) (by rw [hc, hpc]; exact step_climb_ref hq)
      rw [show L.mem.link p = ⟨(L.mem.link p).id, .ref p' keep'⟩ by rw [← hq]] at h3
      exact hQ _ _ h1 (ih h2 h3 (by rw [h4]; exact hd))
  intro L path h hpc
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  have fail : step L.mem L.pc .ok = none → Q L := fun h0 => by
    obtain ⟨L1, h1, h2, h3, _⟩ := back h (by rw [hpc]; nofun) (by rw [hc]; exact h0) (by rw [hpc]; rfl)
    exact hQ _ _ h1 (hA _ h2 h3)
  match path, hpc with
  | [], hpc => exact fail (by rw [hpc]; rfl)
  | (a, ⟨i, .own q⟩) :: rest, hpc => exact fail (by rw [hpc]; rfl)
  | (a, ⟨i, .ref p keep⟩) :: rest, hpc =>
    obtain ⟨q, hq⟩ := h.good.latest p
    obtain ⟨d, hd⟩ := hq.depth
    exact key d h hpc hd

include hQ in
/-- Checks from the top down. -/
theorem check_go {why : Why n α} (hA : ∀ L, Inv t w L → L.pc = why.again → Q L)
    (hU : ∀ L L1 es me, Inv t w L → KameLive.next ord L = some (L1, (arrive why es me).2) → L1.pc = (arrive why es me).1 → Q L) :
    ∀ {todo L up es}, Inv t w L → L.pc = .check why up es todo → Q L := by
  intro todo
  induction todo with
  | nil =>
    intro L up es h hpc
    have hc : choose ord L = .ok := by unfold choose; rw [hpc]
    obtain ⟨L1, h1, h2, h3, _⟩ := back h (by rw [hpc]; nofun) (by rw [hc, hpc]; rfl) (by rw [hpc]; rfl)
    exact hQ _ _ h1 (hA _ h2 h3)
  | cons x rest ih =>
    obtain ⟨a, wa⟩ := x
    intro L up es h hpc
    have hi : L.pc ≠ .idle := by rw [hpc]; nofun
    have hc : choose ord L = .ok := by unfold choose; rw [hpc]
    by_cases hl : L.mem.link a = wa
    · -- the packet is found
      have found : ∀ q, step L.mem (.check why up es ((a, wa) :: rest)) .ok =
          (if rest ≠ [] then some (L.mem, .check why ⟨a, wa, q⟩ (es ++ [up.entry]) rest, .silent)
           else some (L.mem, (arrive why (es ++ [up.entry]) ⟨a, wa, q⟩).1, (arrive why (es ++ [up.entry]) ⟨a, wa, q⟩).2)) → Q L := fun q hs => by
        by_cases hr : rest = []
        · rw [ite_eq_right (by simp [hr])] at hs
          exact hU _ _ _ _ h (next_eq hi (by rw [hc, hpc]; exact hs)) tick_pc
        · rw [ite_eq_left hr] at hs
          obtain ⟨L1, h1, h2, h3, _⟩ := go h hi (by rw [hc, hpc]; exact hs)
          exact hQ _ _ h1 (ih h2 h3)
      have crash : step L.mem (.check why up es ((a, wa) :: rest)) .ok = some (L.mem, .crashed, .silent) → Q L := fun hs => by
        obtain ⟨L1, _, h2, h3, _⟩ := go h hi (by rw [hc, hpc]; exact hs)
        obtain ⟨g, _, hp⟩ := h2.good
        rw [h3] at hp; exact hp.elim
      rcases slot_cases (up.pkt.sub a) with e | e | ⟨s, e⟩
      · cases hw : wa.content with
        | own q => exact crash (by simp only [step]; rw [ite_eq_left hl, e, hw])
        | ref p keep => cases keep with
          | none => exact crash (by simp only [step]; rw [ite_eq_left hl, e, hw])
          | some q => exact found q (by simp only [step]; rw [ite_eq_left hl, e, hw]; rfl)
      · cases hw : wa.content with
        | own q => exact crash (by simp only [step]; rw [ite_eq_left hl, e, hw])
        | ref p keep => cases keep with
          | none => exact crash (by simp only [step]; rw [ite_eq_left hl, e, hw])
          | some q => exact found q (by simp only [step]; rw [ite_eq_left hl, e, hw]; rfl)
      · exact found s (by simp only [step]; rw [ite_eq_left hl, e]; rfl)
    · obtain ⟨L1, h1, h2, h3, _⟩ := go h hi (m' := L.mem) (pc' := why.again) (by rw [hc, hpc]; simp only [step]; exact ite_eq_right hl)
      exact hQ _ _ h1 (hA _ h2 h3)

theorem follow_setSup {why why' : Why n α} {e wr} (h : why.follow e wr = some why') : ∃ s, why' = setSup why s := by
  cases why with
  | collect tx outer F c wc =>
    simp only [Why.follow] at h
    split at h
    · split at h <;> cases h; exact ⟨wr, rfl⟩
    · cases h; exact ⟨F.sup, rfl⟩
  | snapshot | promote | commit | online => cases h; exact ⟨wr, rfl⟩

include hQ in
/-- Takes out from the top down. -/
theorem unb_go {why : Why n α} (hA : ∀ s L, Inv t w L → L.pc = (setSup why s).again → Q L)
    (hL : ∀ s L me, Inv t w L → L.pc = .unbundle (setSup why s) [] me → L.col = false → Q L)
    (hC : ∀ s L es me, Inv t w L → L.pc = .unbundle (setSup why s) es me → L.col = true → Q L) :
    ∀ {es s L me}, Inv t w L → L.pc = .unbundle (setSup why s) es me → Q L := by
  intro es
  induction es with
  | nil =>
    intro s L me h hpc
    cases hcol : L.col with
    | true => exact hC _ _ _ _ h hpc hcol
    | false => exact hL _ _ _ h hpc hcol
  | cons e es ih =>
    intro s L me h hpc
    cases hcol : L.col with
    | true => exact hC _ _ _ _ h hpc hcol
    | false =>
    have hi : L.pc ≠ .idle := by rw [hpc]; nofun
    have hc : choose ord L = .ok := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
    by_cases hl : L.mem.link e.node = e.old
    · cases hf : (setSup why s).follow e ((L.mem.set e.node (.own e.new)).link e.node) with
      | some why' =>
        obtain ⟨s', rfl⟩ := follow_setSup hf
        rw [setSup_twice] at hf
        obtain ⟨L1, h1, h2, h3, _⟩ := go h hi (m' := L.mem.set e.node (.own e.new)) (pc' := .unbundle (setSup why s') es me)
          (by rw [hc, hpc]; simp only [step]; rw [ite_eq_left hl, hf])
        exact hQ _ _ h1 (ih h2 h3)
      | none =>
        obtain ⟨L1, h1, h2, h3, _⟩ := go h hi (m' := L.mem.set e.node (.own e.new)) (pc' := (setSup why s).again)
          (by rw [hc, hpc]; simp only [step]; rw [ite_eq_left hl, hf])
        exact hQ _ _ h1 (hA _ _ h2 h3)
    · obtain ⟨L1, h1, h2, h3, _⟩ := back h hi (m' := L.mem) (pc' := (setSup why s).again)
        (by rw [hc, hpc]; simp only [step]; exact ite_eq_right hl) (by rw [hpc]; cases setSup why s <;> rfl)
      exact hQ _ _ h1 (hA _ _ h2 h3)
end

/-! ## To the `Snapshot` -/

/-- The next step gets the `Snapshot`. -/
def Gets (ord : Fin n → List (Fin n)) (tx : Tx n α) (L : Live n α) : Prop :=
  ∃ L1 q, next ord L = some (L1, .snapshot tx q) ∧ L1.pc = (begin tx q).1
/-- Gets to the beginning of a new attempt, or to where it gets the `Snapshot`. -/
def Ends (ord : Fin n → List (Fin n)) (t : Fin k) (w : World n α) (tx : Tx n α) (L : Live n α) : Prop :=
  ∃ L1, Reach ord L L1 ∧ (Start t w tx L1 ∨ Gets ord tx L1)

theorem ends_back {tx : Tx n α} : Back ord (Ends ord t w tx) := fun _ _ h ⟨L2, h1, h2⟩ => ⟨L2, .head h h1, h2⟩
theorem Inv.start {tx : Tx n α} {L : Live n α} (h : Inv t w L) (hpc : L.pc = .snapshot tx) : Ends ord t w tx L :=
  ⟨L, .refl, .inl ⟨h.good, h.loc.ser.1, hpc⟩⟩

/-! The goal `Q` may be anything that also holds one step of `next ord` earlier (`Back`). -/

variable (ord t w) in
/-- While collecting, it gets there from anywhere. -/
def Col (Q : Live n α → Prop) (tx : Tx n α) (outer : Caller n α) : Prop := ∀ L F, Inv t w L → L.pc = .collect tx outer F → Q L
variable (ord t w) in
/-- On return from the `bundle(x)` of `outer`, it gets there. -/
structure Up (Q : Live n α → Prop) (tx : Tx n α) (outer : Caller n α) : Prop where
  give : ∀ L, Inv t w L → L.pc = giveUp tx outer → Q L
  bun : ∀ L L1 x wx q, Inv t w L → next ord L = some (L1, (bundled tx outer x wx q).2) → L1.pc = (bundled tx outer x wx q).1 → Q L

section
variable {Q : Live n α → Prop} (hQ : Back ord Q) (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a)
include hQ hrk hord

/-- Once it is just before Phase 4. -/
theorem ends_rd {tx : Tx n α} {outer : Caller n α} {x ms} {Lb L : Live n α} {F : Frame n α} (hup : Up ord t w Q tx outer)
    (hi : Inv t w L) (h : Rd Z ord rk t w tx outer x ms Lb L F) : Q L := by
  obtain ⟨g, hm, hF⟩ := h.good.phase3 h.pc
  have hwf : ∀ c s, F.new.sub c = .pkt s → WF c s := fun c s e => by
    obtain ⟨w', _, h2, _⟩ := hF.kids c (kid_pkt e)
    rcases h2 with ⟨h2, _⟩ | ⟨s', h2, h3, _⟩
    · rw [e] at h2; cases h2
    · rw [e] at h2; cases h2; exact h3
  have hnode := h.node; subst hnode
  by_cases hg : (outer.inner && F.new.partial) = false → (F.new.mark false).gate F.node = true
  · obtain ⟨L1, q, e, h1, _, _, _, h4, h5, _⟩ := next_phase4 h.pc h.nxt h.all h.marks h.sup hg
    exact hup.bun _ _ _ _ _ hi (h5 ▸ h1) h4
  · cases outer with
    | online | bundle =>
      exact absurd (fun hp => gate_of (gate_full (q := F.new.mark false) (show F.new.partial = false by simpa [Caller.inner] using hp) hwf)) hg
    | snapshot =>
      obtain ⟨L1, h1, h2, _⟩ := next_shut (ord := ord) h.pc h.nxt h.marks (fun e => hg fun _ => e)
      exact hQ _ _ h1 (hup.give _ (hi.next h1) h2)

/-- If the node's own wrapper is the one that it remembers. -/
theorem col_fresh {tx : Tx n α} {outer : Caller n α} (hup : Up ord t w Q tx outer) {L : Live n α} {F : Frame n α}
    (hi : Inv t w L) (hpc : L.pc = .collect tx outer F) (hs : L.mem.link F.node = F.sup) : Q L := by
  obtain ⟨g, _, hF⟩ := hi.good.collect hpc
  obtain ⟨qs, h1, _, h3, h4⟩ := hF.own
  rw [← hs] at h1
  have hml := hi.loc.marks; rw [hpc] at hml
  have hsl := hi.loc.slots; rw [hpc] at hsl
  cases hmk : L.marks with
  | nil => rw [hmk] at hml; cases hml
  | cons mk ms =>
  rw [hmk] at hml
  have hms : ms.length = depth outer := by have : ms.length + 1 = depth outer + 1 := hml; omega
  have hM : Md False ord rk t w L (L.mu + 1) 0 mk ms L F := {
    good := hi.good, ser := hi.loc.ser, marks := hmk, slot := (slots_cons.mp hsl).1, le := Nat.le_succ _, relb := .refl, relb0 := hi.good.old
    cur := ⟨qs, h1, h4⟩, kid := h3.trans (hi.good.kid (.own h1)), cl := fun e => by omega, tk := .refl, tn := False.elim }
  obtain ⟨L1, r1, h5⟩ := passes' hrk hord hms (fun c _ => acts_all hrk hord _ c (Nat.le_refl _)) _ _ (Nat.le_refl _) (Nat.le_refl _) rfl hM hpc
  refine hQ.reach r1 ?_
  rcases h5 with ⟨F1, h5⟩ | h5
  · exact ends_rd hQ hrk hord hup (hi.reach r1) h5
  · exact hup.give _ (hi.reach r1) h5.pc

/-- The child could not be collected. -/
theorem dis_ends {tx : Tx n α} {outer : Caller n α} (hup : Up ord t w Q tx outer) {L : Live n α} {F : Frame n α}
    (hi : Inv t w L) (hpc : L.pc = .disturbed tx F outer) : Q L := by
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  by_cases hs : L.mem.link F.node = F.sup
  · obtain ⟨L1, h1, h2, h3, h4⟩ := go (ord := ord) hi (by rw [hpc]; nofun) (m' := L.mem) (pc' := .collect tx outer F)
      (by rw [hc, hpc]; simp only [step]; exact ite_eq_left hs)
    exact hQ _ _ h1 (col_fresh hQ hrk hord hup h2 h3 (by rw [h4]; exact hs))
  · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi (by rw [hpc]; nofun) (m' := L.mem) (pc' := giveUp tx outer)
      (by rw [hc, hpc]; simp only [step]; exact ite_eq_right hs)
    exact hQ _ _ h1 (hup.give _ h2 h3)

/-- The inner `bundle(c)`, from just after the entry. -/
theorem inner_ends {tx : Tx n α} {outer : Caller n α} (hup : Up ord t w Q tx outer) {L : Live n α} {F : Frame n α}
    {c : Fin n} {q} (hi : Inv t w L) (hpc : L.pc = .enter tx (.bundle F outer) c (L.mem.link c)) (hq : (L.mem.link c).content = .own q)
    (hmiss : q.missing = true) (hT : ∀ L w' s, Inv t w L → L.pc = .collect tx outer (F.take c w' (.pkt s)) → Q L) :
    Q L := by
  have hml := hi.loc.marks; rw [hpc] at hml
  obtain ⟨L1, h1, h2, h3, h4, h5, h6, h7, h8⟩ := next_enter (ord := ord) hpc rfl hq hmiss hml
  have hi1 := hi.next h1
  refine hQ _ _ h1 ?_
  have hq1 : (L1.mem.link c).content = .own q := by
    rcases h3 with h3 | ⟨h3, _⟩
    · rw [h3, set_same]
    · rw [h3]; exact hq
  obtain ⟨L2, r2, h9⟩ := acts_all hrk hord _ c (Nat.le_refl _) (ms := L.marks) h2 hq1 (by unfold Live.tg; rw [h4, upd_same, h6])
    (by rw [h8, h7]) hml hi1.good hi1.loc.ser
  refine hQ.reach r2 ?_
  have hi2 := hi1.reach r2
  rcases h9 with ⟨G, h9⟩ | h9
  · obtain ⟨L3, q3, r3, g1, _⟩ := h9.finish hml hi1.good.old
    exact hQ.reach r3 (hT _ _ _ (hi2.reach r3) g1)
  · exact dis_ends hQ hrk hord hup hi2 h9.pc

/-- From anywhere in taking out the child to collect, it ends with the child collected, or gives up. -/
theorem collect_go {tx : Tx n α} {outer : Caller n α} (hup : Up ord t w Q tx outer) {F : Frame n α} {c : Fin n} {wc : Wrap n α}
    (hT : ∀ L s w' sl, sl ≠ .no → Inv t w L → L.pc = .collect tx outer (({ F with sup := s } : Frame n α).take c w' sl) → Q L) {L : Live n α}
    (hi : Inv t w L) (h : (∃ path, L.pc = .climb (.collect tx outer F c wc) path) ∨ (∃ up es todo, L.pc = .check (.collect tx outer F c wc) up es todo) ∨
      ∃ es me, L.pc = .unbundle (.collect tx outer F c wc) es me) : Q L := by
  have hA : ∀ s L, Inv t w L → L.pc = (setSup (.collect tx outer F c wc) s).again → Q L := fun s L hi hpc =>
    dis_ends hQ hrk hord hup hi hpc
  have hU : ∀ {es s L me}, Inv t w L → L.pc = .unbundle (setSup (.collect tx outer F c wc) s) es me → Q L := by
    refine unb_go hQ hA ?_ ?_
    · intro s L me hi hpc hcol
      have hne : L.pc ≠ .idle := by rw [hpc]; nofun
      have hc : choose ord L = .ok := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
      have hst : me.node = c := pcInv_start (hi.good.choose_spec.2) _ _ _ hpc
      by_cases hl : L.mem.link me.node = me.wrap
      · cases hm : me.pkt.missing with
        | true =>
          obtain ⟨L1, h1, h2, h3, h4⟩ := go (ord := ord) hi hne (m' := L.mem.set me.node (.own me.pkt))
            (pc' := .enter tx (.bundle { F with sup := s } outer) c ((L.mem.set me.node (.own me.pkt)).link c))
            (by rw [hc, hpc]; simp only [step, setSup]; rw [ite_eq_left hl, ite_eq_left hm])
          refine hQ _ _ h1 (inner_ends hQ hrk hord hup (q := me.pkt) h2 (by rw [h3, h4]) (by rw [h4, hst, set_same]) hm fun L w' q hi hpc =>
            hT L s w' (.pkt q) (by nofun) hi hpc)
        | false =>
          obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem.set me.node (.own me.pkt))
            (pc' := .collect tx outer (({ F with sup := s } : Frame n α).take c ((L.mem.set me.node (.own me.pkt)).link c) (.pkt me.pkt)))
            (by rw [hc, hpc]; simp only [step, setSup]; rw [ite_eq_left hl, ite_eq_right (by rw [hm]; nofun)])
          exact hQ _ _ h1 (hT _ s _ (.pkt me.pkt) (by nofun) h2 h3)
      · obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (m' := L.mem) (pc' := (setSup (.collect tx outer F c wc) s).again)
          (by rw [hc, hpc]; simp only [step, setSup]; exact ite_eq_right hl) (by rw [hpc]; rfl)
        exact hQ _ _ h1 (hA _ _ h2 h3)
    · intro s L es me hi hpc hcol
      have hne : L.pc ≠ .idle := by rw [hpc]; nofun
      have hc : choose ord L = .collide := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
      by_cases hp : wc.content.parent = some F.node
      · obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (m' := L.mem) (pc' := (setSup (.collect tx outer F c wc) s).again)
          (by rw [hc, hpc]; simp only [step, setSup]; exact ite_eq_right (fun h => h hp)) (by rw [hpc]; rfl)
        exact hQ _ _ h1 (hA _ _ h2 h3)
      · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .collect tx outer (({ F with sup := s } : Frame n α).take c wc .null))
          (by rw [hc, hpc]; simp only [step, setSup]; exact ite_eq_left hp)
        exact hQ _ _ h1 (hT _ s _ .null (by nofun) h2 h3)
  have hself : setSup (.collect tx outer F c wc) F.sup = .collect tx outer F c wc := rfl
  have hK : ∀ L up es todo, Inv t w L → L.pc = .check (.collect tx outer F c wc) up es todo → Q L := fun L up es todo hi hpc =>
    check_go hQ (fun L hi hpc => hA F.sup L hi hpc) (fun L L1 es me hi h1 h2 => hQ _ _ h1 (hU (s := F.sup) (hi.next h1) h2)) hi hpc
  rcases h with ⟨path, hpc⟩ | ⟨up, es, todo, hpc⟩ | ⟨es, me, hpc⟩
  · exact climb_go hQ (fun L hi hpc => hA F.sup L hi hpc) hK hi hpc
  · exact hK _ _ _ _ hi hpc
  · exact hU (s := F.sup) hi hpc

omit hQ hrk hord in
theorem take_kid {F : Frame n α} {c : Fin n} {s : Wrap n α} {w' : Wrap n α} {sl : Slot n α} (h : sl ≠ .no) (hk : F.new.kid c = true) :
    (({ F with sup := s } : Frame n α).take c w' sl).new.kid = F.new.kid := by
  show (F.new.set c sl).kid = _
  rw [set_kid]; funext d
  by_cases hd : d = c
  · subst hd; rw [upd_same, hk]; cases sl <;> first | rfl | exact absurd rfl h
  · rw [upd_ne _ _ hd]

/-- While collecting, it gets there from anywhere. -/
theorem col_ends {tx : Tx n α} {outer : Caller n α} (hup : Up ord t w Q tx outer) : Col t w Q tx outer := by
  suffices ∀ (N : Nat) (L : Live n α) (F : Frame n α), undone F ≤ N → Inv t w L → L.pc = .collect tx outer F → Q L from
    fun L F hi hpc => this _ L F (Nat.le_refl _) hi hpc
  intro N
  induction N using Nat.strongRecOn with
  | ind N IH =>
    intro L F hN hi hpc
    by_cases hs : L.mem.link F.node = F.sup
    · exact col_fresh hQ hrk hord hup hi hpc hs
    have hne : L.pc ≠ .idle := by rw [hpc]; nofun
    cases hc : Frame.next ord F with
    | none =>
      have hc' : choose ord L = .fail := by unfold choose; rw [hpc]; simp only [hc]; exact ite_eq_right hs
      obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := giveUp tx outer) (by rw [hc', hpc]; rfl)
      exact hQ _ _ h1 (hup.give _ h2 h3)
    | some c =>
      obtain ⟨hkc, hdc, _⟩ := next_some hc
      have hlt : ∀ {F1 : Frame n α}, F1.new.kid = F.new.kid → F1.done = upd F.done c true → undone F1 < undone F := fun h1 h2 => undone_lt h1 h2 hkc hdc
      have hc' : choose ord L = .child c := by unfold choose; rw [hpc]; simp only [hc]
      have hT : ∀ L s w' sl, sl ≠ .no → Inv t w L → L.pc = .collect tx outer (({ F with sup := s } : Frame n α).take c w' sl) → Q L :=
        fun L s w' sl h1 hi hpc => IH _ (Nat.lt_of_lt_of_le (hlt (F1 := ({ F with sup := s } : Frame n α).take c w' sl) (take_kid h1 hkc) rfl) hN) L _ (Nat.le_refl _) hi hpc
      have take : ∀ sl, sl ≠ .no → step L.mem (.collect tx outer F) (.child c) = some (L.mem, .collect tx outer (F.take c (L.mem.link c) sl), .silent) →
          Q L := fun sl h0 hs => by
        obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (by rw [hc', hpc]; exact hs)
        exact hQ _ _ h1 (hT _ F.sup _ _ h0 h2 h3)
      have detach : step L.mem (.collect tx outer F) (.child c) = some (L.mem, .climb (.collect tx outer F c (L.mem.link c)) [(c, L.mem.link c)], .silent) →
          Q L := fun hs => by
        obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (by rw [hc', hpc]; exact hs)
        exact hQ _ _ h1 (collect_go hQ hrk hord hup hT h2 (.inl ⟨_, h3⟩))
      by_cases ho : F.org c = some (L.mem.link c)
      · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .collect tx outer { F with done := upd F.done c true })
          (by rw [hc', hpc]; simp only [step]; rw [ite_eq_left ⟨hkc, hdc⟩, ite_eq_left ho])
        exact hQ _ _ h1 (IH _ (Nat.lt_of_lt_of_le (hlt (F1 := { F with done := upd F.done c true }) rfl rfl) hN) _ _ (Nat.le_refl _) h2 h3)
      · have hst := step_child (m := L.mem) (tx := tx) (outer := outer) hkc hdc ho
        cases hcc : (L.mem.link c).content with
        | own q =>
          rw [hcc] at hst
          cases hqm : q.missing with
          | false =>
            simp only [hqm, Bool.false_eq_true, ite_false] at hst
            exact take _ (by nofun) hst
          | true =>
            simp only [hqm, ite_true] at hst
            obtain ⟨L1, h1, h2, h3, h4⟩ := go (ord := ord) hi hne (by rw [hc', hpc]; exact hst)
            exact hQ _ _ h1 (inner_ends hQ hrk hord hup h2 (by rw [h3, h4]) (by rw [h4]; exact hcc) hqm fun L w' q hi hpc =>
              hT L F.sup w' (.pkt q) (by nofun) hi hpc)
        | ref p keep =>
          rw [hcc] at hst
          by_cases hp : p = F.node
          · replace hst := hst.trans (ite_eq_left hp)
            have dis : step L.mem (.collect tx outer F) (.child c) = some (L.mem, .disturbed tx F outer, .silent) → Q L := fun hs => by
              obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (by rw [hc', hpc]; exact hs)
              exact hQ _ _ h1 (dis_ends hQ hrk hord hup h2 h3)
            rcases slot_cases (F.new.sub c) with e | e | ⟨s, e⟩
            · unfold Packet.kid at hkc; rw [e] at hkc; cases hkc
            · rw [e] at hst
              cases keep with
              | none => exact dis hst
              | some q =>
                cases hqm : q.missing with
                | true => simp only [hqm, ite_true] at hst; exact detach hst
                | false => simp only [hqm, Bool.false_eq_true, ite_false] at hst; exact take _ (by nofun) hst
            · rw [e] at hst
              cases hqm : s.missing with
              | true => simp only [hqm, ite_true] at hst; exact detach hst
              | false => simp only [hqm, Bool.false_eq_true, ite_false] at hst; exact take _ (by nofun) hst
          · exact detach (hst.trans (ite_eq_right hp))

/-- If it can return to the outermost one, it can return to any outer one. -/
theorem up_root {tx : Tx n α} : ∀ {outer : Caller n α}, Up ord t w Q tx (Caller.root outer) → Up ord t w Q tx outer := by
  intro outer
  induction outer with
  | snapshot | online => exact id
  | bundle G o ih =>
    intro h
    have h1 := ih h
    exact ⟨fun L hi hpc => dis_ends hQ hrk hord h1 hi hpc,
      fun L L1 x wx q hi h3 h4 => hQ _ _ h3 (col_ends hQ hrk hord h1 _ _ (hi.next h3) h4)⟩

/-- From the middle of Phase 3. -/
theorem phase3_ends {tx : Tx n α} {outer : Caller n α} (hup : Up ord t w Q tx outer) :
    ∀ (N : Nat) {L : Live n α} {F : Frame n α}, undone F ≤ N → Inv t w L → L.pc = .phase3 tx outer F → Q L := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N IH =>
    intro L F hN hi hpc
    have hne : L.pc ≠ .idle := by rw [hpc]; nofun
    have col : ∀ L F, Inv t w L → L.pc = .collect tx outer F → Q L := col_ends hQ hrk hord hup
    have fail : ∀ {ch}, choose ord L = ch → (ch = .fail ∨ step L.mem L.pc ch = none) → Q L := fun {ch} hc h => by
      have hf : step L.mem L.pc .fail = some (L.mem, giveUp tx outer, .silent) := by rw [hpc]; rfl
      rcases h with h | h
      · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (by rw [hc, h]; exact hf)
        exact hQ _ _ h1 (hup.give _ h2 h3)
      · obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (by rw [hc]; exact h) hf
        exact hQ _ _ h1 (hup.give _ h2 h3)
    have again : choose ord L = .other → Q L := fun hc => by
      obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .collect tx outer { F with done := fun _ => false })
        (by rw [hc, hpc]; rfl)
      exact hQ _ _ h1 (col _ _ h2 h3)
    by_cases hmk : L.marks.head? = some L.moved
    · cases hc : Frame.next ord F with
      | some c =>
        obtain ⟨hkc, hdc, _⟩ := next_some hc
        have hlt := undone_lt (F := F) (F1 := { F with done := upd F.done c true }) rfl rfl hkc hdc
        by_cases ho : F.org c = some (L.mem.link c)
        · by_cases hsm : F.new.sub c = .null ∧ L.tag c = true
          · have hc' : choose ord L = .same c := by
              unfold choose; rw [hpc]; dsimp only; rw [ite_eq_right (by rw [hmk]; simp)]; simp only [hc]; rw [ite_eq_left ho]; exact ite_eq_left hsm
            obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .phase3 tx outer { F with done := upd F.done c true })
              (by rw [hc', hpc]; simp only [step]; exact ite_eq_left ⟨hkc, hdc, ho, hsm.1⟩)
            exact hQ _ _ h1 (IH _ (Nat.lt_of_lt_of_le hlt hN) (Nat.le_refl _) h2 h3)
          · have hc' : choose ord L = .child c := by
              unfold choose; rw [hpc]; dsimp only; rw [ite_eq_right (by rw [hmk]; simp)]; simp only [hc]; rw [ite_eq_left ho]; exact ite_eq_right hsm
            obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (pc' := .phase3 tx outer { F with done := upd F.done c true })
              (by rw [hc', hpc]; simp only [step]; exact ite_eq_left ⟨hkc, hdc, ho⟩)
            exact hQ _ _ h1 (IH _ (Nat.lt_of_lt_of_le hlt hN) (Nat.le_refl _) h2 h3)
        · by_cases hsm : L.tag c = true ∧ L.mem.link F.node = F.sup
          · exact again (by
              unfold choose; rw [hpc]; dsimp only; rw [ite_eq_right (by rw [hmk]; simp)]; simp only [hc]; rw [ite_eq_right ho]; exact ite_eq_left hsm)
          · exact fail (ch := .fail) (by
              unfold choose; rw [hpc]; dsimp only; rw [ite_eq_right (by rw [hmk]; simp)]; simp only [hc]; rw [ite_eq_right ho]; exact ite_eq_right hsm) (.inl rfl)
      | none =>
        by_cases hin : (outer.inner && F.new.partial) = true
        · have hc' : choose ord L = .leave := by
            unfold choose; rw [hpc]; dsimp only; rw [ite_eq_right (by rw [hmk]; simp)]; simp only [hc]; exact ite_eq_left hin
          by_cases h : F.allDone ∧ L.mem.link F.node = F.sup ∧ outer.inner ∧ F.new.partial = true
          · refine hup.bun L _ F.node ((L.mem.set F.node (.own F.new)).link F.node) F.new hi (next_eq hne (m' := L.mem.set F.node (.own F.new)) ?_) tick_pc
            rw [hc', hpc]; simp only [step]; exact ite_eq_left h
          · exact fail hc' (.inr (by rw [hpc]; simp only [step]; exact ite_eq_right h))
        · by_cases hg : (F.new.mark false).gate F.node = true
          · have hc' : choose ord L = .ok := by
              unfold choose; rw [hpc]; dsimp only; rw [ite_eq_right (by rw [hmk]; simp)]; simp only [hc]; rw [ite_eq_right hin]; exact ite_eq_left hg
            by_cases h : F.allDone ∧ L.mem.link F.node = F.sup ∧ (F.new.mark false).gate F.node = true
            · refine hup.bun L _ F.node ((L.mem.set F.node (.own (F.new.mark false))).link F.node) (F.new.mark false) hi
                (next_eq hne (m' := L.mem.set F.node (.own (F.new.mark false))) ?_) tick_pc
              rw [hc', hpc]; simp only [step]; exact ite_eq_left h
            · exact fail hc' (.inr (by rw [hpc]; simp only [step]; exact ite_eq_right h))
          · exact fail (ch := .fail) (by
              unfold choose; rw [hpc]; dsimp only; rw [ite_eq_right (by rw [hmk]; simp)]; simp only [hc]; rw [ite_eq_right hin]; exact ite_eq_right hg) (.inl rfl)
    · exact again (by unfold choose; rw [hpc]; exact ite_eq_left hmk)

/-- From the entry. -/
theorem enter_ends {tx : Tx n α} {outer : Caller n α} (hup : Up ord t w Q tx outer) {L : Live n α} {x wx}
    (hi : Inv t w L) (hpc : L.pc = .enter tx outer x wx) : Q L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have col : ∀ L F, Inv t w L → L.pc = .collect tx outer F → Q L := col_ends hQ hrk hord hup
  have fail : ∀ {ch}, choose ord L = ch → step L.mem L.pc ch = none → Q L := fun {ch} hc h => by
    obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (m' := L.mem) (pc' := giveUp tx outer) (by rw [hc]; exact h) (by rw [hpc]; rfl)
    exact hQ _ _ h1 (hup.give _ h2 h3)
  by_cases ht : L.tag x = true
  · have hc : choose ord L = .other := by unfold choose; rw [hpc]; exact ite_eq_left ht
    cases hw : wx.content with
    | own q =>
      obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem) (pc' := .collect tx outer (.begin x wx q))
        (by rw [hc, hpc]; simp only [step]; rw [hw])
      exact hQ _ _ h1 (col _ _ h2 h3)
    | ref p keep => exact fail hc (by rw [hpc]; simp only [step]; rw [hw])
  · have hc : choose ord L = .ok := by unfold choose; rw [hpc]; exact ite_eq_right ht
    rcases hw : L.mem.link x with ⟨i, r | ⟨p, keep⟩⟩
    · cases hm : r.missing with
      | false =>
        refine hup.bun L _ x ⟨i, .own r⟩ r hi (next_eq hne (m' := L.mem) ?_) tick_pc
        rw [hc, hpc]; simp only [step]; rw [hw]; simp [hm]
      | true =>
        by_cases hl : L.mem.link x = wx
        · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (m' := L.mem.set x (.own r)) (pc' := .collect tx outer (.begin x ((L.mem.set x (.own r)).link x) r))
            (by rw [hc, hpc]; simp only [step]; rw [hw]; simp only [hm]; rw [← hw]; simp [hl])
          exact hQ _ _ h1 (col _ _ h2 h3)
        · exact fail hc (by rw [hpc]; simp only [step]; rw [hw]; simp only [hm]; rw [← hw]; simp [hl])
    · exact fail hc (by rw [hpc]; simp only [step]; rw [hw])

omit hQ in
/-- On the way to the `Snapshot`, it can return to any outer one. -/
theorem up_all {tx : Tx n α} {outer : Caller n α} (h : Caller.snap outer) : Up ord t w (Ends ord t w tx) tx outer := by
  refine up_root ends_back hrk hord ?_
  have : (Caller.root outer) = .snapshot := by
    induction outer with
    | snapshot => rfl
    | online => exact h.elim
    | bundle _ _ ih => exact ih h
  rw [this]
  exact ⟨fun L hi hpc => hi.start hpc, fun L L1 x wx q hi h1 h2 => ⟨L, .refl, .inr ⟨L1, q, h1, h2⟩⟩⟩

omit hQ in
/-- **From anywhere, it gets to the beginning of a new attempt, or to where it gets the `Snapshot`.** -/
theorem trying_ends {tx : Tx n α} {L : Live n α} (hi : Inv t w L) (h : Trying tx L.pc) : Ends ord t w tx L := by
  -- `promote`
  have prom : ∀ {L : Live n α}, Inv t w L → ((∃ path, L.pc = .climb (.promote tx) path) ∨ (∃ up es todo, L.pc = .check (.promote tx) up es todo) ∨
      ∃ es me, L.pc = .unbundle (.promote tx) es me) → Ends ord t w tx L := by
    intro L hi h
    have hA : ∀ L, Inv t w L → L.pc = (Why.promote tx).again → Ends ord t w tx L := fun L hi hpc => hi.start hpc
    have hU : ∀ {es L me}, Inv t w L → L.pc = .unbundle (.promote tx) es me → Ends ord t w tx L := fun {es L me} => by
      refine unb_go (why := .promote tx) (s := me.wrap) ends_back (fun _ => hA) ?_ ?_
      · intro s L me hi hpc hcol
        have hpc : L.pc = .unbundle (.promote tx) [] me := hpc
        have hne : L.pc ≠ .idle := by rw [hpc]; nofun
        have hc : choose ord L = .ok := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
        by_cases hl : L.mem.link me.node = me.wrap
        · obtain ⟨L1, h1, h2, h3, _⟩ := go (ord := ord) hi hne (by rw [hc, hpc]; exact step_unb_last hl)
          exact ends_back _ _ h1 (h2.start h3)
        · obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (m' := L.mem) (pc' := .snapshot tx)
            (by rw [hc, hpc]; simp only [step]; exact ite_eq_right hl) (by rw [hpc]; rfl)
          exact ends_back _ _ h1 (h2.start h3)
      · intro s L es me hi hpc hcol
        have hpc : L.pc = .unbundle (.promote tx) es me := hpc
        have hne : L.pc ≠ .idle := by rw [hpc]; nofun
        have hc : choose ord L = .collide := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
        obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi hne (m' := L.mem) (pc' := .snapshot tx) (by rw [hc, hpc]; rfl) (by rw [hpc]; rfl)
        exact ends_back _ _ h1 (h2.start h3)
    have hK : ∀ L up es todo, Inv t w L → L.pc = .check (.promote tx) up es todo → Ends ord t w tx L := fun L up es todo hi hpc =>
      check_go ends_back hA (fun L L1 es me hi h1 h2 => ends_back _ _ h1 (hU (hi.next h1) h2)) hi hpc
    rcases h with ⟨path, hpc⟩ | ⟨up, es, todo, hpc⟩ | ⟨es, me, hpc⟩
    · exact climb_go ends_back hA hK hi hpc
    · exact hK _ _ _ _ hi hpc
    · exact hU hi hpc
  -- `snapshot`
  have snap : ∀ {L : Live n α}, Inv t w L → ((∃ path, L.pc = .climb (.snapshot tx) path) ∨ (∃ up es todo, L.pc = .check (.snapshot tx) up es todo) ∨
      ∃ es me, L.pc = .unbundle (.snapshot tx) es me) → Ends ord t w tx L := by
    intro L hi h
    have hA : ∀ L, Inv t w L → L.pc = (Why.snapshot tx).again → Ends ord t w tx L := fun L hi hpc => hi.start hpc
    have hK : ∀ L up es todo, Inv t w L → L.pc = .check (.snapshot tx) up es todo → Ends ord t w tx L := fun L up es todo hi hpc =>
      check_go ends_back hA (fun L L1 es me hi h1 h2 => by
        by_cases hm : (tx.isSingle || !me.pkt.missing) = true
        · have : arrive (.snapshot tx) es me = begin tx me.pkt := ite_eq_left hm
          rw [this] at h1 h2; exact ⟨L, .refl, .inr ⟨L1, _, h1, h2⟩⟩
        · have : arrive (.snapshot tx) es me = (.climb (.promote tx) [(me.node, me.wrap)], .silent) := ite_eq_right hm
          rw [this] at h1 h2; exact ends_back _ _ h1 (prom (hi.next h1) (.inl ⟨_, h2⟩))) hi hpc
    rcases h with ⟨path, hpc⟩ | ⟨up, es, todo, hpc⟩ | ⟨es, me, hpc⟩
    · exact climb_go ends_back hA hK hi hpc
    · exact hK _ _ _ _ hi hpc
    · -- it never comes here, but if it did, the next step would make it try again
      have stuck : ∀ L es me, Inv t w L → L.pc = .unbundle (.snapshot tx) es me → step L.mem L.pc (choose ord L) = none → Ends ord t w tx L :=
        fun L es me hi hpc h0 => by
          obtain ⟨L1, h1, h2, h3, _⟩ := back (ord := ord) hi (by rw [hpc]; nofun) (m' := L.mem) (pc' := .snapshot tx) h0 (by rw [hpc]; rfl)
          exact ends_back _ _ h1 (h2.start h3)
      refine unb_go (why := .snapshot tx) (s := me.wrap) ends_back (fun _ => hA) (fun s L me hi hpc hcol => ?_) (fun s L es me hi hpc hcol => ?_) hi hpc
      · have hpc : L.pc = .unbundle (.snapshot tx) [] me := hpc
        have hc : choose ord L = .ok := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
        exact stuck _ _ _ hi hpc (by rw [hc, hpc]; simp only [step]; split <;> rfl)
      · have hpc : L.pc = .unbundle (.snapshot tx) es me := hpc
        have hc : choose ord L = .collide := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
        exact stuck _ _ _ hi hpc (by rw [hc, hpc]; rfl)
  have coll : ∀ {outer F c wc}, Caller.snap outer → ((∃ path, L.pc = .climb (.collect tx outer F c wc) path) ∨ (∃ up es todo, L.pc = .check (.collect tx outer F c wc) up es todo) ∨
      ∃ es me, L.pc = .unbundle (.collect tx outer F c wc) es me) → Ends ord t w tx L := fun ho h => by
    have h1 := up_all (ord := ord) (t := t) hrk hord (tx := tx) ho
    exact collect_go ends_back hrk hord h1 (fun L s w' sl _ hi hpc => col_ends ends_back hrk hord h1 _ _ hi hpc) hi h
  have via : ∀ {why : Why n α}, Why.snap tx why → ((∃ path, L.pc = .climb why path) ∨ (∃ up es todo, L.pc = .check why up es todo) ∨
      ∃ es me, L.pc = .unbundle why es me) → Ends ord t w tx L := fun {why} hw h' => by
    cases why with
    | snapshot tx' => cases hw; exact snap hi h'
    | promote tx' => cases hw; exact prom hi h'
    | collect tx' outer F c wc => obtain ⟨e, h1⟩ := hw; subst e; exact coll h1 h'
    | commit | online => exact hw.elim
  cases hpc : L.pc with
  | snapshot tx' => rw [hpc] at h; cases h; exact hi.start hpc
  | enter tx' outer x wx =>
    rw [hpc] at h; obtain ⟨rfl, h1⟩ := h
    have h1 := up_all (ord := ord) (t := t) hrk hord (tx := tx') h1
    exact enter_ends ends_back hrk hord h1 hi hpc
  | collect tx' outer F =>
    rw [hpc] at h; obtain ⟨rfl, h1⟩ := h
    have h1 := up_all (ord := ord) (t := t) hrk hord (tx := tx') h1
    exact col_ends ends_back hrk hord h1 _ _ hi hpc
  | phase3 tx' outer F =>
    rw [hpc] at h; obtain ⟨rfl, h1⟩ := h
    have h1 := up_all (ord := ord) (t := t) hrk hord (tx := tx') h1
    exact phase3_ends ends_back hrk hord h1 _ (Nat.le_refl _) hi hpc
  | disturbed tx' F outer =>
    rw [hpc] at h; obtain ⟨rfl, h1⟩ := h
    have h1 := up_all (ord := ord) (t := t) hrk hord (tx := tx') h1
    exact dis_ends ends_back hrk hord h1 hi hpc
  | climb why path => rw [hpc] at h; exact via h (.inl ⟨_, hpc⟩)
  | check why up es todo => rw [hpc] at h; exact via h (.inr (.inl ⟨_, _, _, hpc⟩))
  | unbundle why es me => rw [hpc] at h; exact via h (.inr (.inr ⟨_, _, hpc⟩))
  | idle | release | commit | unload | gather | attach | crashed => rw [hpc] at h; exact h.elim

omit hQ in
/-- From anywhere, it gets to where it gets the `Snapshot`. -/
theorem trying_gets {tx : Tx n α} {L : Live n α} (hi : Inv t w L) (h : Trying tx L.pc) : ∃ L1, Reach ord L L1 ∧ Gets ord tx L1 := by
  obtain ⟨L1, r1, h1 | h1⟩ := trying_ends (ord := ord) hrk hord hi h
  · obtain ⟨L2, r2, L3, q, h2, h3, _⟩ := done_all hrk hord _ (Nat.le_refl _) h1
    exact ⟨L2, r1.trans r2, L3, q, h2, h3⟩
  · exact ⟨L1, r1, h1⟩
end
end KameLive
