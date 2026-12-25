import KameLive.Cut
/-!
Proof (6): takes out from the top down, until the child to collect has its own packet.  No need to read this; Lean
checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)}

/-- The levels `ls` may get the numbers `vs`, in this order. -/
def Num (Φ : Fin n → Nat → Prop) : List (Level n α) → List Nat → Prop
  | [], _ => True
  | l :: ls, v :: vs => Φ l.node v ∧ Num Φ ls vs
  | _ :: _, [] => False

def setSup (why : Why n α) (s : Wrap n α) : Why n α := match why with
  | .collect tx outer F c w => .collect tx outer { F with sup := s } c w
  | why => why
def SupOk (why : Why n α) (m : Mem n α) : Prop := match why with
  | .collect _ _ F _ _ => m.link F.node = F.sup
  | _ => True
/-- The wrapper remembered is one that has been written already. -/
def SupOld (why : Why n α) (m : Mem n α) : Prop := match why with
  | .collect _ _ F _ _ => F.sup.id < m.next
  | _ => True
/-- If it gave up, it was on taking out the parent `F.node`, which it is bundling. -/
def SupIn (why : Why n α) (ls ds : List (Level n α)) : Prop := match why with
  | .collect _ _ F _ _ => (∃ l ∈ ds, l.node = F.node) ∧ ∀ l0, ls.head? = some l0 → l0.node = F.node → ds = [l0]
  | _ => True
theorem exists_setSup (why : Why n α) (w : Wrap n α) : ∃ s, setSup why s = why := by
  cases why with
  | collect tx outer F c w => exact ⟨F.sup, rfl⟩
  | snapshot | promote | commit | online => exact ⟨w, rfl⟩
theorem setSup_depth {why : Why n α} {s} : whyDepth (setSup why s) = whyDepth why := by cases why <;> rfl
theorem setSup_twice {why : Why n α} {s s'} : setSup (setSup why s) s' = setSup why s' := by cases why <;> rfl

theorem follow_ok {why : Why n α} {m : Mem n α} {l : Level n α} {x} (h : m.link l.node = l.wrap) (hs : SupOk why m)
    (ho : SupOld why m) : ∃ s, why.follow l.entry ((m.set l.node x).link l.node) = some (setSup why s) ∧
      SupOk (setSup why s) (m.set l.node x) ∧ SupOld (setSup why s) (m.set l.node x) := by
  cases why with
  | collect tx outer F c w =>
    have hs : m.link F.node = F.sup := hs
    by_cases e : l.node = F.node
    · refine ⟨(m.set l.node x).link l.node, ?_, ?_, ?_⟩
      · unfold Why.follow
        rw [show l.entry.node = l.node from rfl, ite_eq_left e, show l.entry.old = l.wrap from rfl, ← h, e, ← hs, ite_eq_left rfl]; rfl
      · show (m.set l.node x).link F.node = _; rw [e]
      · show ((m.set l.node x).link l.node).id < _; rw [set_same]; exact Nat.lt_succ_self _
    · refine ⟨F.sup, ?_, ?_, Nat.lt_succ_of_lt ho⟩
      · unfold Why.follow
        rw [show l.entry.node = l.node from rfl, ite_eq_right e]; rfl
      · show (m.set l.node x).link F.node = _; rw [set_ne (Ne.symm e)]; exact hs
  | snapshot | promote | commit | online => exact ⟨l.wrap, rfl, trivial, trivial⟩
theorem follow_bad {why : Why n α} {m : Mem n α} {l : Level n α} {x} (h : m.link l.node = l.wrap) (ho : SupOld why m)
    (hs : ¬ SupOk why m) :
    (why.follow l.entry ((m.set l.node x).link l.node) = some why ∨
      why.follow l.entry ((m.set l.node x).link l.node) = none) ∧ ¬ SupOk why (m.set l.node x) ∧ SupOld why (m.set l.node x) := by
  cases why with
  | collect tx outer F c w =>
    have hs : ¬ m.link F.node = F.sup := hs
    refine ⟨?_, ?_, Nat.lt_succ_of_lt ho⟩
    · unfold Why.follow
      by_cases e : l.node = F.node
      · rw [show l.entry.node = l.node from rfl, ite_eq_left e, show l.entry.old = l.wrap from rfl, ← h, e,
          ite_eq_right fun e => hs e.symm]; exact .inr rfl
      · rw [show l.entry.node = l.node from rfl, ite_eq_right e]; exact .inl rfl
    · show ¬ (m.set l.node x).link F.node = _
      by_cases e : F.node = l.node
      · rw [e, set_same]; intro h'
        have ho : F.sup.id < m.next := ho
        rw [← h'] at ho; exact Nat.lt_irrefl _ ho
      · rw [set_ne e]; exact hs
  | snapshot | promote | commit | online => exact absurd trivial hs

theorem step_unb {m : Mem n α} {why : Why n α} {l : Level n α} {es me} (h : m.link l.node = l.wrap) :
    step m (.unbundle why (l.entry :: es) me) .ok =
      match why.follow l.entry ((m.set l.node (.own l.pkt.renewed)).link l.node) with
      | some why => some (m.set l.node (.own l.pkt.renewed), .unbundle why es me, .silent)
      | none => some (m.set l.node (.own l.pkt.renewed), why.again, .silent) := by
  simp only [step]
  rw [ite_eq_left (show m.link l.entry.node = l.entry.old from h)]; rfl

theorem again_depth {why : Why n α} : (∃ tx outer F c w, why = .collect tx outer F c w) → Pc.depth why.again = whyDepth why := by
  rintro ⟨tx, outer, F, c, w, rfl⟩; rfl
theorem bad_collect {why : Why n α} {m : Mem n α} (h : ¬ SupOk why m) : ∃ tx outer F c w, why = .collect tx outer F c w := by
  cases why with
  | collect tx outer F c w => exact ⟨_, _, _, _, _, rfl⟩
  | snapshot | promote | commit | online => exact absurd trivial h

/-- Takes out from the top down.  `m0` is shared memory before the first of these steps, and `D0` is what has been
taken out already. -/
theorem walk {m0 : Mem n α} {Φ : Fin n → Nat → Prop} {me : Level n α} : ∀ {ls : List (Level n α)}
    {why : Why n α} {L : Live n α} {vs} {D : Fin n → Prop}, L.pc = .unbundle why (ls.map Level.entry) me → L.news = vs →
    Num Φ ls vs → Cut m0 L.mem D → (∀ l ∈ ls, Now m0 l ∧ ¬ D l.node) → (ls.map Level.node).Nodup → L.marks.length = whyDepth why → SupOld why L.mem →
    L.col = false →
    ∃ L1 ds, Reach ord L L1 ∧ L1.col = false ∧ L1.me = L.me ∧ L1.moved = L.moved ∧ L1.fresh = L.fresh ∧ L1.marks = L.marks ∧ (∀ l ∈ ds, l ∈ ls) ∧
      Cut m0 L1.mem (fun b => D b ∨ ∃ l ∈ ds, l.node = b) ∧
      (∀ b, (∀ l ∈ ds, l.node ≠ b) → L1.ser b = L.ser b) ∧ (∀ l ∈ ds, Φ l.node (L1.ser l.node)) ∧
      ((ds = ls ∧ ∃ s, L1.pc = .unbundle (setSup why s) [] me ∧ (SupOk why L.mem ↔ SupOk (setSup why s) L1.mem)) ∨
       (¬ SupOk why L.mem ∧ ∃ s, L1.pc = (setSup why s).again ∧ ¬ SupOk (setSup why s) L1.mem ∧ SupIn why ls ds)) := by
  intro ls
  induction ls with
  | nil =>
    intro why L vs D hpc _ _ hcut _ _ _ _ hcol
    refine ⟨L, [], .refl, hcol, rfl, rfl, rfl, rfl, by simp, hcut.congr (by simp), fun _ _ => rfl, by simp, .inl ⟨rfl, ?_⟩⟩
    obtain ⟨s, hs⟩ := exists_setSup why me.wrap
    exact ⟨s, by rw [hs]; exact hpc, by rw [hs]⟩
  | cons l ls ih =>
    intro why L vs D hpc hv hnum hcut hnow hnd hl hso hcol
    cases vs with
    | nil => exact hnum.elim
    | cons v vs =>
    obtain ⟨⟨hw, hL⟩, hDl⟩ := hnow l (by simp)
    have hlk : L.mem.link l.node = l.wrap := (hcut.off _ hDl).trans hw
    have hc : choose ord L = .ok := by unfold choose; rw [hpc]; dsimp only; rw [hcol]; rfl
    have hcut1 : Cut m0 (L.mem.set l.node (.own l.pkt.renewed)) (fun b => D b ∨ b = l.node) := hcut.set hL rfl
    -- one step
    have one : ∀ pc', step L.mem L.pc (choose ord L) = some (L.mem.set l.node (.own l.pkt.renewed), pc', .silent) →
        Pc.depth pc' = whyDepth why → ∃ L1, next ord L = some (L1, .silent) ∧ L1.col = false ∧ L1.pc = pc' ∧
          L1.mem = L.mem.set l.node (.own l.pkt.renewed) ∧ L1.ser = upd L.ser l.node v ∧ L1.news = vs ∧
          L1.fresh = L.fresh ∧ L1.me = L.me ∧ L1.moved = L.moved ∧ L1.marks = L.marks := by
      intro pc' h hd
      refine ⟨_, next_eq (by rw [hpc]; nofun) h, ?_⟩
      rw [hc]; unfold tick; rw [hpc]; simp only [List.map_cons]
      rw [hv]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> first | exact hcol | rfl | trivial | (rw [hd]; exact drop_same hl)
    have hs0 := step_unb (why := why) (es := ls.map Level.entry) (me := me) hlk
    rw [show Pc.unbundle why (l.entry :: ls.map Level.entry) me = L.pc from hpc.symm, ← hc] at hs0
    -- goes on
    refine Classical.byContradiction fun hgoal => ?_
    have go : ∀ s, why.follow l.entry ((L.mem.set l.node (.own l.pkt.renewed)).link l.node) = some (setSup why s) →
        (SupOk why L.mem ↔ SupOk (setSup why s) (L.mem.set l.node (.own l.pkt.renewed))) →
        SupOld (setSup why s) (L.mem.set l.node (.own l.pkt.renewed)) → False := fun s hf hiff hso1 => by
      rw [hf] at hs0
      obtain ⟨L1, h1, h0, h2, h3, h4, h5, h6, h7, h8, h9⟩ := one _ hs0 (by rw [depth_unbundle, setSup_depth])
      have hnd' := List.nodup_cons.mp hnd
      have hne : ∀ l' ∈ ls, l'.node ≠ l.node := fun l' h' e => hnd'.1 (e ▸ List.mem_map_of_mem h')
      obtain ⟨L2, ds, r1, r0, r2, r3, r4, r5, r6, r7, r8, r9, r10⟩ := ih (why := setSup why s) (L := L1) (D := fun b => D b ∨ b = l.node)
        h2 h5 hnum.2 (by rw [h3]; exact hcut1)
        (fun l' h' => ⟨(hnow l' (by simp [h'])).1, fun h => h.elim (hnow l' (by simp [h'])).2 (hne l' h')⟩) hnd'.2
        (by rw [h9, setSup_depth]; exact hl) (by rw [h3]; exact hso1) h0
      have hcut2 : Cut m0 L2.mem (fun b => D b ∨ ∃ l' ∈ l :: ds, l'.node = b) := r7.congr fun b => by
        simp only [List.mem_cons, exists_eq_or_imp, or_assoc]
        exact or_congr .rfl (or_congr ⟨Eq.symm, Eq.symm⟩ .rfl)
      have hser2 : ∀ b, (∀ l' ∈ l :: ds, l'.node ≠ b) → L2.ser b = L.ser b := fun b hb => by
        rw [r8 b fun l' h' => hb l' (by simp [h']), h4, upd_ne _ _ (hb l (by simp)).symm]
      have hΦ2 : ∀ l' ∈ l :: ds, Φ l'.node (L2.ser l'.node) := fun l' h' => by
        rcases List.mem_cons.mp h' with e | e
        · subst e; rw [r8 _ fun l1 h1 => hne l1 (r6 l1 h1), h4, upd_same]; exact hnum.1
        · exact r9 l' e
      refine hgoal ⟨L2, l :: ds, .head h1 r1, r0, r2.trans h7, r3.trans h8, r4.trans h6, r5.trans h9,
        fun l' h' => (List.mem_cons.mp h').elim (fun e => by simp [e]) (fun e => by simp [r6 l' e]), hcut2, hser2, hΦ2, ?_⟩
      rw [h3] at r10
      rcases r10 with ⟨e, s', h10, h11⟩ | ⟨h10, s', h11, h12⟩
      · rw [setSup_twice] at h10 h11
        exact .inl ⟨by rw [e], s', h10, hiff.trans h11⟩
      · obtain ⟨h12, h13⟩ := h12
        rw [setSup_twice] at h11 h12
        have h10 : ¬ SupOk why L.mem := fun h => h10 (hiff.mp h)
        refine .inr ⟨h10, s', h11, h12, ?_⟩
        cases why with
        | collect tx outer F c w =>
          obtain ⟨⟨l', h14, h15⟩, _⟩ := h13
          have hne : l.node ≠ F.node := fun e => by
            unfold Why.follow at hf
            rw [show l.entry.node = l.node from rfl, ite_eq_left e, show l.entry.old = l.wrap from rfl, ← hlk, e,
              ite_eq_right fun e => h10 e.symm] at hf
            cases hf
          exact ⟨⟨l', by simp [h14], h15⟩, fun l0 e e' => by simp at e; subst e; exact absurd e' hne⟩
        | _ => trivial
    by_cases hs : SupOk why L.mem
    · obtain ⟨s, h1, h2, h3⟩ := follow_ok (x := .own l.pkt.renewed) hlk hs hso
      exact go s h1 ⟨fun _ => h2, fun _ => hs⟩ h3
    · obtain ⟨s, hsame⟩ := exists_setSup why me.wrap
      obtain ⟨h1, h2, h2'⟩ := follow_bad (x := .own l.pkt.renewed) hlk hso hs
      rcases h1 with h1 | h1
      · exact go s (by rw [hsame]; exact h1) ⟨fun h => absurd h hs, fun h => absurd (by rwa [hsame] at h) h2⟩ (by rw [hsame]; exact h2')
      · rw [h1] at hs0
        obtain ⟨L1, h3, h0, h4, h5, h6, _, h7, h8, h9, h10⟩ := one _ hs0 (again_depth (bad_collect hs))
        refine hgoal ⟨L1, [l], .one h3, h0, h8, h9, h7, h10, by simp, ?_, fun b hb => ?_, fun l' h' => ?_, .inr ⟨hs, s, by rw [hsame]; exact h4, ?_, ?_⟩⟩
        · rw [h5]; exact hcut1.congr fun b => by simp [eq_comm]
        · rw [h6, upd_ne _ _ (hb l (by simp)).symm]
        · simp at h'; subst h'; rw [h6, upd_same]; exact hnum.1
        · rw [hsame, h5]; exact h2
        · cases why with
          | collect tx outer F c w =>
            refine ⟨⟨l, by simp, Classical.byContradiction fun e => ?_⟩, fun l0 e _ => by simp at e; subst e; rfl⟩
            unfold Why.follow at h1
            rw [show l.entry.node = l.node from rfl, ite_eq_right e] at h1; cases h1
          | _ => trivial

/-! ## Sequences of levels -/

section
variable {m : Mem n α} {tg : Fin n → Prop}

theorem Seq.deep : ∀ {ls : List (Level n α)} {l me d}, Seq m (l :: ls) me → Depth m l.node d →
    ∀ l' ∈ ls ++ [me], ∃ d', d < d' ∧ Depth m l'.node d' := by
  intro ls
  induction ls with
  | nil =>
    intro l me d h hd l' hl
    simp at hl; subst hl
    obtain ⟨keep, h1⟩ := ref_of_par (h.2.1 l' rfl)
    exact ⟨d + 1, Nat.lt_succ_self _, .up h1 hd⟩
  | cons l1 ls ih =>
    intro l me d h hd l' hl
    obtain ⟨keep, h1⟩ := ref_of_par (h.2.1 l1 rfl)
    have hd1 : Depth m l1.node (d + 1) := .up h1 hd
    rcases List.mem_cons.mp hl with e | e
    · subst e; exact ⟨d + 1, Nat.lt_succ_self _, hd1⟩
    · obtain ⟨d', h2, h3⟩ := ih h.2.2 hd1 l' e; exact ⟨d', by omega, h3⟩
theorem Seq.nodup : ∀ {ls : List (Level n α)} {me}, Seq m ls me → ((ls ++ [me]).map Level.node).Nodup := by
  intro ls
  induction ls with
  | nil => intro me _; simp
  | cons l ls ih =>
    intro me h
    simp only [List.cons_append, List.map_cons, List.nodup_cons]
    refine ⟨fun e => ?_, ih h.2.2⟩
    obtain ⟨l', h1, h2⟩ := List.mem_map.mp e
    obtain ⟨d, hd⟩ := h.1.2.depth
    obtain ⟨d', h3, h4⟩ := h.deep hd l' h1
    rw [h2] at h4; exact absurd (hd.det h4) (by omega)
theorem Seq.home_top : ∀ {ls : List (Level n α)} {l me}, Seq m (l :: ls) me → ∀ l' ∈ l :: ls ++ [me], Home m tg l'.node →
    Home m tg l.node := by
  intro ls
  induction ls with
  | nil =>
    intro l me h l' hl hh
    simp at hl; rcases hl with e | e
    · subst e; exact hh
    · subst e; exact hh.parent (h.2.1 l' rfl)
  | cons l1 ls ih =>
    intro l me h l' hl hh
    rcases List.mem_cons.mp hl with e | e
    · subst e; exact hh
    · exact (ih h.2.2 l' e hh).parent (h.2.1 l1 rfl)
theorem Seq.und : ∀ {ls : List (Level n α)} {me}, Seq m ls me → (∀ l ∈ ls.tail ++ [me], ¬ Kept m l.node) → ∀ l ∈ ls, Und m me.node l.node := by
  intro ls
  induction ls with
  | nil => nofun
  | cons l ls ih =>
    intro me h hk l' hl
    have h1 : ∀ l ∈ ls, Und m me.node l.node := ih h.2.2 fun l1 h1 => hk l1 (by
      cases ls with
      | nil => exact h1
      | cons l2 ls => simp only [List.tail_cons, List.cons_append] at h1 ⊢; exact List.mem_cons_of_mem _ h1)
    rcases List.mem_cons.mp hl with e | e
    · subst e
      cases ls with
      | nil => exact .up (h.2.1 me rfl) (hk me (by simp)) .refl
      | cons l1 ls => exact (h1 l1 (by simp)).trans (.up (h.2.1 l1 rfl) (hk l1 (by simp)) .refl)
    · exact h1 l' e
theorem Seq.suffix : ∀ {ls ls' : List (Level n α)} {me}, Seq m ls me → ls' <:+ ls → Seq m ls' me := by
  intro ls
  induction ls with
  | nil => intro ls' me h h'; rw [List.suffix_nil.mp h']; exact h
  | cons l ls ih =>
    intro ls' me h h'
    rcases List.suffix_cons_iff.mp h' with e | e
    · subst e; exact h
    · exact ih h.2.2 e

/-- The serials for the nodes taken out all satisfy `Φ`. -/
theorem num_renumber {Φ : Fin n → Nat → Prop} {ser : Fin n → Nat} {top : Nat} : ∀ {ls : List (Level n α)} {l me}, Seq m (l :: ls) me →
    (∀ l' ∈ ls, (¬ Kept m l'.node → Φ l'.node top) ∧ (Kept m l'.node → Φ l'.node (ser l'.node))) →
    Num Φ ls (renumber ser top ((l :: ls).map Level.entry)) := by
  intro ls
  induction ls with
  | nil => intros; trivial
  | cons l1 ls ih =>
    intro l me h h1
    refine ⟨?_, ih h.2.2 fun l' hl => h1 l' (by simp [hl])⟩
    obtain ⟨h2, h3⟩ := h1 l1 (by simp)
    have hk := kept_iff h.1 (h.2.1 l1 rfl)
    show Φ l1.node (if holds l.entry.new l1.entry.node then top else ser l1.entry.node)
    cases e : holds l.pkt l1.node with
    | true => rw [ite_eq_left (show holds l.entry.new l1.entry.node = true from e)]; exact h2 fun h => by rw [hk.mp h] at e; cases e
    | false =>
      rw [ite_eq_right (show ¬ holds l.entry.new l1.entry.node = true from fun h => by rw [show holds l.entry.new l1.entry.node = holds l.pkt l1.node from rfl, e] at h; cases h)]
      exact h3 (hk.mpr e)
end

/-! ## Taking out the child to collect -/

/-- The serials that the nodes taken out have got: those in `D` other than `c`. -/
structure CutSer (L L1 : Live n α) (D : Fin n → Prop) (c : Fin n) : Prop where
  off : ∀ b, ¬ D b → b ≠ c → L1.ser b = L.ser b
  old : ∀ b, D b → b ≠ c → L1.ser b < L.fresh
  home : ∀ b, D b → b ≠ c → L.H b → L1.ser b = L.me
structure CutCalm (L L1 : Live n α) (D : Fin n → Prop) (c : Fin n) : Prop where
  /-- If there is no gap and `c` is not `Home`, they are not tagged. -/
  calm : (∀ b, D b → ¬ Kept L.mem b) → ¬ L.H c → ∀ b, D b → b ≠ c → L1.ser b ≠ L.me
  und : (∀ b, D b → ¬ Kept L.mem b) → ∀ b, D b → b ≠ c → Und L.mem c b

/-- If a tagged node with its own packet is among those taken out, it is `x`, or a gap without a tag was taken out,
too. -/
def Gap (L : Live n α) (x : Fin n) (D : Fin n → Prop) : Prop := par L.mem x = none →
  ∀ r, D r → par L.mem r = none → L.tg r → r = x ∨ ∃ d, D d ∧ Kept L.mem d ∧ ¬ L.tg d
/-- Only the one at the top has its own packet. -/
theorem Seq.top_only {m : Mem n α} : ∀ {ls : List (Level n α)} {me}, Seq m ls me → ∀ l ∈ ls, par m l.node = none → ls.head? = some l := by
  intro ls
  induction ls with
  | nil => nofun
  | cons l0 ls ih =>
    intro me h l hl hp
    rcases List.mem_cons.mp hl with e | e
    · rw [e]; rfl
    · have h1 := ih h.2.2 l e hp
      cases ls with
      | nil => cases e
      | cons l1 ls => simp at h1; subst h1; rw [h.2.1 l1 rfl] at hp; cases hp

theorem tick_collide {L : Live n α} {why : Why n α} {es me m' pc'} (h : L.pc = .unbundle why es me) :
    ∃ b, tick L .collide m' pc' = { L with mem := m', pc := pc', col := b, marks := L.marks.drop (L.marks.length - Pc.depth pc') } := by
  unfold tick; rw [h]; cases es <;> cases why <;> first | exact ⟨_, rfl⟩ | (rename_i tx _ _ _; cases tx <;> exact ⟨_, rfl⟩)

/-- When the child `c` to collect was in another parent: it is `COLLIDED`, or taken out, or it gives up. -/
theorem climb_collect {t : Fin k} {w : World n α} {L : Live n α} {tx : Tx n α} {outer : Caller n α} {F : Frame n α} {c : Fin n}
    (hg : Good t w L) (hser : SerOK L) (hso : F.sup.id < L.mem.next)
    (hpc : L.pc = .climb (.collect tx outer F c (L.mem.link c)) [(c, L.mem.link c)]) (hp : par L.mem c ≠ none)
    (hl : L.marks.length = depth outer + 1) (hcx : F.node ≠ c) :
    ∃ L1, Reach ord L L1 ∧ L1.marks = L.marks ∧
      ((par L.mem c ≠ some F.node ∧ (T2 L → L.H c) ∧ SameBut L L1 ∧ L1.pc = .collect tx outer (F.take c (L.mem.link c) .null) ∧
          (Kept L.mem c → L.tg c)) ∨
       (∃ s D q, (par L.mem c = some F.node ∨ ¬ L.H c) ∧ Cut L.mem L1.mem D ∧ D c ∧ CutSer L L1 D c ∧ CutCalm L L1 D c ∧ Latest L.mem c q ∧
          (L1.mem.link c).content = .own q ∧ L1.ser c = L.fresh ∧ L1.fresh = L.fresh + 1 ∧ L1.me = L.me ∧
          L1.moved = (if par L.mem c = some F.node then L.moved else L.moved + 1) ∧
          (L.mem.link F.node = F.sup ↔ L1.mem.link F.node = s) ∧
          (L1.pc = if q.missing then .enter tx (.bundle { F with sup := s } outer) c (L1.mem.link c)
            else .collect tx outer (({ F with sup := s } : Frame n α).take c (L1.mem.link c) (.pkt q))) ∧ Gap L F.node D) ∨
       (L.mem.link F.node ≠ F.sup ∧ ∃ s D, Cut L.mem L1.mem D ∧ CutSer L L1 D c ∧ ¬ D c ∧ L1.ser c = L.ser c ∧ L1.fresh = L.fresh ∧
          L1.me = L.me ∧ L1.moved = L.moved ∧ L1.mem.link F.node ≠ s ∧
          L1.pc = .disturbed tx { F with sup := s } outer ∧ Gap L F.node D)) := by
  let why : Why n α := .collect tx outer F c (L.mem.link c)
  have hld : L.marks.length = whyDepth why := hl
  obtain ⟨L1, ls, me, r1, r2, r3, r4, hseq, rfl, hne, htop, hnews, hcolv⟩ := reach_unbundle (ord := ord) (why := why)
    (fun _ _ _ => rfl) hg hpc hp hld
  -- up to here, the serials and the tags do not change
  have hm := r2.mem
  have hH : ∀ a, Home L.mem (fun a => L.tag a = true) a ↔ L.H a := by
    have : (fun a => L.tag a = true) = L.tg := funext fun a => propext tag_iff
    rw [this]; exact fun _ => .rfl
  have hcolv : L1.col = (par L.mem me.node ≠ some F.node && hit L.tag me.node (ls.map Level.entry) false) := hcolv
  by_cases hcol : L1.col = true
  · -- `COLLIDED`
    have hchoose : choose ord L1 = .collide := by unfold choose; rw [r4]; exact ite_eq_left hcol
    rw [hcolv] at hcol
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcol
    have h1 : T2 L → L.H me.node := fun ht => (hH _).mp (hit_home (fun a h => by
      by_cases h' : par L.mem a = none
      · exact .inr h'
      · exact .inl ((hH a).mpr (ht a (tag_iff.mp h) h'))) hseq false hcol.2 nofun)
    have hs : step L1.mem L1.pc (choose ord L1) = some (L1.mem, .collect tx outer (F.take me.node (L.mem.link me.node) .null), .silent) := by
      rw [hchoose, r4]; simp only [step, why]; exact ite_eq_left hcol.1
    have hn := next_eq (by rw [r4]; nofun) hs
    refine ⟨_, r1.trans (.one hn), ?_, .inl ⟨hcol.1, h1, r2.trans ?_, ?_, fun hk => tag_iff.mp (hit_kept hseq false hne hcol.2 hk)⟩⟩
    · rw [hchoose]; obtain ⟨b, hb⟩ := tick_collide (m' := L1.mem) (pc' := .collect tx outer (F.take me.node (L.mem.link me.node) .null)) r4
      rw [hb]; dsimp only; rw [r3]; exact drop_same hl
    · rw [hchoose]; obtain ⟨b, hb⟩ := tick_collide (m' := L1.mem) (pc' := .collect tx outer (F.take me.node (L.mem.link me.node) .null)) r4
      rw [hb]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
    · exact tick_pc
  · -- takes out from the top down
    have hcol : L1.col = false := by simpa using hcol
    have hcol' : par L.mem me.node = some F.node ∨ ¬ L.H me.node := by
      by_cases h : par L.mem me.node = some F.node
      · exact .inl h
      · refine .inr fun h' => ?_
        obtain ⟨l0, h0⟩ : ∃ l0, ls.head? = some l0 := by
          cases ls with
          | nil => exact absurd rfl hne
          | cons l0 ls => exact ⟨l0, rfl⟩
        rw [hcolv, hit_of_home hseq ((hH _).mpr h') false (.inr ⟨l0, h0, htop l0 h0⟩)] at hcol
        simp [h] at hcol
    have hnd := hseq.nodup
    rw [List.map_append, List.nodup_append] at hnd
    have hcls : ∀ l ∈ ls, l.node ≠ me.node := fun l hl => hnd.2.2 _ (List.mem_map_of_mem hl) _ (by simp)
    let Φ : Fin n → Nat → Prop := fun b v => (L.H b → v = L.me) ∧ v < L.fresh ∧
      ((∀ l ∈ ls ++ [me], ¬ Kept L.mem l.node) → ¬ L.H me.node → v ≠ L.me)
    have hnum : Num Φ ls L1.news := by
      rw [hnews]
      cases ls with
      | nil => exact absurd rfl hne
      | cons l ls =>
        have hown := htop l rfl
        have h0 : L.H l.node → L.ser l.node = L.me := fun h => h.tag hown
        have h1 : (∀ l' ∈ l :: ls ++ [me], ¬ Kept L.mem l'.node) → ¬ L.H me.node → L.ser l.node ≠ L.me := fun h h' e =>
          h' ((hseq.und (fun l' hl => h l' (List.mem_cons_of_mem _ hl)) l (by simp)).home (.own hown e))
        refine ⟨⟨h0, hser.1 _, h1⟩, num_renumber hseq fun l' hl => ⟨fun _ => ⟨fun h => ?_, hser.1 _, h1⟩, fun hk => ⟨fun h => absurd hk h.not_kept, hser.1 _, fun h => ?_⟩⟩⟩
        · exact h0 (hseq.home_top l' (by simp [hl]) h)
        · exact absurd hk (h l' (by simp [hl]))
    obtain ⟨L2, ds, s1, s0, s2, s3, s4, s5, s6, s7, s8, s9, s10⟩ := walk (ord := ord) (D := fun _ => False) r4 rfl hnum (hm ▸ Cut.refl)
      (fun l hl => ⟨hseq.now l hl, id⟩) hnd.1 (by rw [r3]; exact hld) (by show F.sup.id < _; rw [hm]; exact hso) hcol
    rw [show SupOk why L1.mem ↔ L.mem.link F.node = F.sup by show L1.mem.link F.node = F.sup ↔ _; rw [hm]] at s10
    have s7 : Cut L.mem L2.mem (fun b => ∃ l ∈ ds, l.node = b) := s7.congr fun b => by simp
    rcases s10 with ⟨rfl, s, s11, s12⟩ | ⟨s11, s, s12, s13⟩
    · -- `c` at last
      have hw : L2.mem.link me.node = me.wrap := (s7.off _ fun ⟨l, h1, h2⟩ => hcls l h1 h2).trans hseq.me.1
      have hc2 : choose ord L2 = .ok := by unfold choose; rw [s11]; exact ite_eq_right (by rw [s0]; nofun)
      let pc' : Pc n α := if me.pkt.missing then .enter tx (.bundle { F with sup := s } outer) me.node ((L2.mem.set me.node (.own me.pkt)).link me.node)
            else .collect tx outer (({ F with sup := s } : Frame n α).take me.node ((L2.mem.set me.node (.own me.pkt)).link me.node) (.pkt me.pkt))
      have hs : step L2.mem L2.pc (choose ord L2) = some (L2.mem.set me.node (.own me.pkt), pc', .silent) := by
        rw [hc2, s11]; simp only [step, why, setSup]; exact ite_eq_left hw
      have hd : Pc.depth pc' = depth outer + 1 := by simp only [pc']; split <;> rfl
      have hn := next_eq (by rw [s11]; nofun) hs
      have hm3 : (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').mem = L2.mem.set me.node (.own me.pkt) := tick_mem
      have hp3 : (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').pc = pc' := tick_pc
      have hrest : (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').ser = upd L2.ser me.node L2.fresh ∧
          (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').fresh = L2.fresh + 1 ∧
          (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').me = L2.me ∧
          (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').marks = L2.marks ∧
          (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').moved = if par L.mem me.node = some F.node then L2.moved else L2.moved + 1 := by
        rw [hc2]; unfold tick; rw [s11]; simp only [why, setSup]
        by_cases e : par L.mem me.node = some F.node
        · rw [ite_eq_left e, ite_eq_right (show ¬ ((L.mem.link me.node).content.parent ≠ some F.node) from fun h => h e)]
          exact ⟨rfl, rfl, rfl, by show L2.marks.drop _ = _; rw [hd]; exact drop_same (by rw [s5, r3]; exact hl), rfl⟩
        · rw [ite_eq_right e, ite_eq_left (show (L.mem.link me.node).content.parent ≠ some F.node from e)]
          exact ⟨rfl, rfl, rfl, by show L2.marks.drop _ = _; rw [hd]; exact drop_same (by rw [s5, r3]; exact hl), rfl⟩
      generalize tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc' = L3 at hn hm3 hp3 hrest
      obtain ⟨h1, h2, h3, h4, h5⟩ := hrest
      have hcut3 : Cut L.mem L3.mem (fun b => (∃ l ∈ ds, l.node = b) ∨ b = me.node) := by rw [hm3]; exact s7.set hseq.me.2 rfl
      have hser3 : ∀ b, b ≠ me.node → L3.ser b = L2.ser b := fun b hb => by rw [h1, upd_ne _ _ hb]
      have hD : (∀ b, ((∃ l ∈ ds, l.node = b) ∨ b = me.node) → ¬ Kept L.mem b) → ∀ l ∈ ds ++ [me], ¬ Kept L.mem l.node := fun h l hl => by
        rcases List.mem_append.mp hl with h1 | h1
        · exact h _ (.inl ⟨l, h1, rfl⟩)
        · simp at h1; subst h1; exact h _ (.inr rfl)
      refine ⟨L3, (r1.trans s1).trans (.one hn), h4.trans (s5.trans r3), .inr (.inl ⟨s, _, me.pkt, hcol', hcut3, .inr rfl, ?_, ?_, hseq.me.2,
        by rw [hm3, set_same], by rw [h1, upd_same, s4, r2.fresh], by rw [h2, s4, r2.fresh], by rw [h3, s2, r2.me], by rw [h5, s3, r2.moved],
        by rw [hm3, set_ne hcx]; exact s12, by rw [hp3, hm3], ?_⟩)⟩
      · refine ⟨fun b hb hb' => ?_, fun b hb hb' => ?_, fun b hb hb' => ?_⟩
        · rw [hser3 b hb', s8 b fun l h1 h2 => hb (.inl ⟨l, h1, h2⟩), r2.ser]
        · obtain ⟨l, h1, rfl⟩ := hb.resolve_right hb'; rw [hser3 _ hb']; exact (s9 l h1).2.1
        · obtain ⟨l, h1, rfl⟩ := hb.resolve_right hb'; rw [hser3 _ hb']; exact (s9 l h1).1
      · refine ⟨fun hk hc b hb hb' => ?_, fun hk b hb hb' => ?_⟩
        · obtain ⟨l, h1, rfl⟩ := hb.resolve_right hb'; rw [hser3 _ hb']; exact (s9 l h1).2.2 (hD hk) hc
        · obtain ⟨l, h1, rfl⟩ := hb.resolve_right hb'
          refine hseq.und (fun l' hl => hD hk l' ?_) l h1
          rcases List.mem_append.mp hl with h2 | h2
          · exact List.mem_append_left _ (List.mem_of_mem_tail h2)
          · exact List.mem_append_right _ h2
      · intro hx r hr hrp hrt
        have hrl : ∃ l ∈ ds, l.node = r := hr.resolve_right fun e => hp (by rw [← e]; exact hrp)
        obtain ⟨l, h1, rfl⟩ := hrl
        have hhd := hseq.top_only l h1 hrp
        by_cases hpx : par L.mem me.node = some F.node
        · -- if `F.node` has its own packet, only `F.node` was taken out
          left
          obtain ⟨ls0, l1, hls⟩ : ∃ ls0 l1, ds = ls0 ++ [l1] := ⟨ds.dropLast, ds.getLast hne, (List.dropLast_concat_getLast hne).symm⟩
          have h2 : ∀ {ls0 : List (Level n α)}, Seq L.mem (ls0 ++ [l1]) me → par L.mem me.node = some l1.node := by
            intro ls0
            induction ls0 with
            | nil => exact fun h => h.2.1 me rfl
            | cons l2 ls0 ih => exact fun h => ih h.2.2
          have h3 := h2 (hls ▸ hseq)
          rw [hpx] at h3
          have h4 := hseq.top_only l1 (by rw [hls]; simp) (by rw [← Option.some.inj h3]; exact hx)
          rw [hhd] at h4; rw [Option.some.inj h4]; exact (Option.some.inj h3).symm
        · right
          have h2 : hit L.tag me.node (ds.map Level.entry) false = false := by rw [hcolv] at hcol; simpa [hpx] using hcol
          obtain ⟨l', h3, h4, h5⟩ := hit_gap hseq false h2 (.inr ⟨l, hhd, tag_iff.mpr hrt⟩)
          refine ⟨l'.node, ?_, h4, fun e => by rw [tag_iff.mpr e] at h5; cases h5⟩
          rcases List.mem_append.mp h3 with h3 | h3
          · exact .inl ⟨l', List.mem_of_mem_tail h3, rfl⟩
          · simp at h3; subst h3; exact .inr rfl
    · refine ⟨L2, r1.trans s1, s5.trans r3, .inr (.inr ⟨s11, s, _, s7, ?_, fun ⟨l, h1, h2⟩ => hcls l (s6 l h1) h2, ?_, s4.trans r2.fresh, s2.trans r2.me,
        s3.trans r2.moved, s13.1, s12, ?_⟩)⟩
      · refine ⟨fun b hb _ => ?_, fun b ⟨l, h1, h2⟩ _ => ?_, fun b ⟨l, h1, h2⟩ _ => ?_⟩
        · rw [s8 b fun l h1 h2 => hb ⟨l, h1, h2⟩, r2.ser]
        · subst h2; exact (s9 l h1).2.1
        · subst h2; exact (s9 l h1).1
      · rw [s8 _ fun l h1 h2 => hcls l (s6 l h1) h2, r2.ser]
      · intro hx r ⟨l, h1, h2⟩ hrp hrt
        obtain ⟨⟨l1, h3, h4⟩, h5⟩ := s13.2
        have h6 := h5 l1 (hseq.top_only l1 (s6 l1 h3) (by rw [h4]; exact hx)) h4
        rw [h6] at h1; simp at h1; subst h1
        exact .inl (h2.symm.trans h4)
end KameLive
