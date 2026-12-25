import KameLive.Step
/-!
Proof (3): going up through the parents, and taking out from the top down.  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)}

/-- The level `l` is as it was. -/
def Now (m : Mem n α) (l : Level n α) : Prop := m.link l.node = l.wrap ∧ Latest m l.node l.pkt

/-- `ls` are levels in order from the top, with `me` below them. -/
def Seq (m : Mem n α) : List (Level n α) → Level n α → Prop
  | [], me => Now m me
  | l :: ls, me => Now m l ∧ (∀ l', (ls ++ [me]).head? = some l' → par m l'.node = some l.node) ∧ Seq m ls me

section
variable {m : Mem n α} {tg : Fin n → Prop}

theorem Seq.me {ls : List (Level n α)} {me} (h : Seq m ls me) : Now m me := by
  induction ls with
  | nil => exact h
  | cons l ls ih => exact ih h.2.2
theorem Seq.now {ls : List (Level n α)} {me} (h : Seq m ls me) : ∀ l ∈ ls, Now m l := by
  induction ls with
  | nil => nofun
  | cons l ls ih => intro l' hl; rcases List.mem_cons.mp hl with e | e
                    · subst e; exact h.1
                    · exact ih h.2.2 l' e
theorem Seq.snoc {ls : List (Level n α)} {me l} (h : Seq m ls me) (h1 : Now m l) (h2 : par m l.node = some me.node) :
    Seq m (ls ++ [me]) l := by
  induction ls with
  | nil => exact ⟨h, fun l' e => by simp at e; subst e; exact h2, h1⟩
  | cons l0 ls ih =>
    refine ⟨h.1, fun l' e => h.2.1 l' ?_, ih h.2.2⟩
    cases ls <;> simpa using e

theorem not_holds {q : Packet n α} {c} (h : holds q c = false) : ∀ s, q.sub c ≠ .pkt s := fun s e => by
  unfold holds at h; rw [e] at h; cases h
theorem holds_of {q : Packet n α} {c} (h : holds q c = true) : ∃ s, q.sub c = .pkt s := by
  unfold holds at h; split at h
  · exact ⟨_, by assumption⟩
  · cases h
theorem holds_renewed {q : Packet n α} {c} : holds q.renewed c = holds q c := rfl

/-- Whether the packet is in the level just above is whether there is no gap. -/
theorem kept_iff {l : Level n α} {a} (h : Now m l) (hp : par m a = some l.node) :
    Kept m a ↔ holds l.pkt a = false := by
  constructor
  · rintro ⟨p, r, h1, h2, h3⟩
    rw [hp] at h1; cases h1; cases h2.det h.2
    cases e : holds l.pkt a with
    | false => rfl
    | true => obtain ⟨s, e⟩ := holds_of e; exact absurd e (h3 s)
  · exact fun e => ⟨_, _, hp, h.2, not_holds e⟩

/-- Without gaps, if the level at the top is `Home`, so are those below. -/
theorem Seq.home_down {ls : List (Level n α)} {me} (h : Seq m ls me) :
    ∀ l0, ls.head? = some l0 → Home m tg l0.node → (∀ l ∈ ls.tail, ¬ Kept m l.node) → ¬ Kept m me.node → Home m tg me.node := by
  induction ls with
  | nil => intro l0 h; cases h
  | cons l ls ih =>
    intro l0 e h0 h1 h2
    simp only [List.head?_cons, Option.some.injEq] at e; subst e
    cases ls with
    | nil => exact .up (h.2.1 me rfl) h2 h0
    | cons l1 ls =>
      have h3 := h.2.1 l1 rfl
      have h4 := h1 l1 (by simp)
      exact ih h.2.2 l1 rfl (.up h3 h4 h0) (fun l hl => h1 l (by simp only [List.tail_cons] at hl ⊢; simp [hl])) h2
/-- If the one at the bottom is `Home`, so are all above, and there is no gap. -/
theorem Seq.home_up {ls : List (Level n α)} {me} (h : Seq m ls me) (hm : Home m tg me.node) :
    (∀ l ∈ ls, Home m tg l.node) := by
  induction ls with
  | nil => nofun
  | cons l ls ih =>
    have h1 := ih h.2.2
    have h2 : Home m tg l.node := by
      cases ls with
      | nil => exact hm.parent (h.2.1 me rfl)
      | cons l1 ls => exact (h1 l1 (by simp)).parent (h.2.1 l1 rfl)
    intro l' hl; rcases List.mem_cons.mp hl with e | e
    · subst e; exact h2
    · exact h1 l' e

/-! ## Whether it is `COLLIDED` -/

variable {tag : Fin n → Bool}

/-- The node of the first level of `ls`, or `c` if there is none. -/
def below (c : Fin n) : List (Level n α) → Fin n
  | [] => c
  | l :: _ => l.node

theorem hit_cons {c : Fin n} {l : Level n α} {ls : List (Level n α)} {seen} :
    hit tag c ((l :: ls).map Level.entry) seen =
      hit tag c (ls.map Level.entry) (if holds l.pkt (below c ls) then seen || tag l.node else tag (below c ls)) := by
  cases ls <;> rfl

theorem Seq.below_par {l : Level n α} {ls me} (h : Seq m (l :: ls) me) : par m (below me.node ls) = some l.node := by
  cases ls with
  | nil => exact h.2.1 me rfl
  | cons l1 ls => exact h.2.1 l1 rfl

/-- If all that are tagged are `Home`, it is `COLLIDED` only when the child to collect is `Home`. -/
theorem hit_home (ht : ∀ a, tag a = true → Home m (fun a => tag a = true) a ∨ par m a = none) : ∀ {ls : List (Level n α)} {me} (_ : Seq m ls me) (seen),
    hit tag me.node (ls.map Level.entry) seen = true → (seen = true → Home m (fun a => tag a = true) (below me.node ls)) →
    Home m (fun a => tag a = true) me.node := by
  intro ls
  induction ls with
  | nil => intro me _ seen h1 h2; exact h2 h1
  | cons l ls ih =>
    intro me h seen h1 h2
    rw [hit_cons] at h1
    have h3 := h.below_par
    have hl : tag l.node = true → Home m (fun a => tag a = true) l.node := fun e => (ht _ e).elim id fun h => .own h e
    refine ih h.2.2 _ h1 fun e => ?_
    split at e
    · rename_i h4
      refine .up h3 (fun hk => Bool.false_ne_true (((kept_iff h.1 h3).mp hk).symm.trans h4)) ?_
      rcases Bool.or_eq_true _ _ ▸ e with e | e
      · exact h2 e
      · exact hl e
    · exact (ht _ e).resolve_right (by rw [h3]; nofun)

/-- If the child to collect is `Home`, it is `COLLIDED`. -/
theorem hit_of_home : ∀ {ls : List (Level n α)} {me} (_ : Seq m ls me) (_ : Home m (fun a => tag a = true) me.node) (seen),
    (seen = true ∨ ∃ l0, ls.head? = some l0 ∧ par m l0.node = none) → hit tag me.node (ls.map Level.entry) seen = true := by
  intro ls
  induction ls with
  | nil => intro me _ _ seen h; exact h.elim id fun ⟨_, h, _⟩ => by cases h
  | cons l ls ih =>
    intro me h hm seen h1
    have hu := h.home_up hm
    have h2 : holds l.pkt (below me.node ls) = true := by
      cases e : holds l.pkt (below me.node ls) with
      | true => rfl
      | false =>
        refine absurd ((kept_iff h.1 h.below_par).mpr e) ?_
        cases ls with
        | nil => exact hm.not_kept
        | cons l1 ls => exact (hu l1 (by simp)).not_kept
    rw [hit_cons, ite_eq_left h2]
    refine ih h.2.2 hm _ (.inl ?_)
    rcases h1 with h1 | ⟨l0, h1, h3⟩
    · rw [h1]; rfl
    · simp only [List.head?_cons, Option.some.injEq] at h1; subst h1
      rw [(hu l (by simp)).tag h3, Bool.or_true]

/-- If the top is tagged and it is not `COLLIDED`, there is a gap without a tag below. -/
theorem hit_gap : ∀ {ls : List (Level n α)} {me} (_ : Seq m ls me) (seen), hit tag me.node (ls.map Level.entry) seen = false →
    (seen = true ∨ ∃ l0, ls.head? = some l0 ∧ tag l0.node = true) → ∃ l ∈ ls.tail ++ [me], Kept m l.node ∧ tag l.node = false := by
  intro ls
  induction ls with
  | nil => intro me _ seen h h1; exact h1.elim (fun e => by rw [e] at h; cases h) fun ⟨_, h, _⟩ => by cases h
  | cons l ls ih =>
    intro me h seen h1 h2
    have h3 := h.below_par
    have up : (∃ l' ∈ ls.tail ++ [me], Kept m l'.node ∧ tag l'.node = false) → ∃ l' ∈ (l :: ls).tail ++ [me], Kept m l'.node ∧ tag l'.node = false :=
      fun ⟨l', h4, h5⟩ => ⟨l', by
        rcases List.mem_append.mp h4 with h4 | h4
        · exact List.mem_append_left _ (List.mem_of_mem_tail h4)
        · exact List.mem_append_right _ h4, h5⟩
    rw [hit_cons] at h1
    by_cases h4 : holds l.pkt (below me.node ls) = true
    · rw [ite_eq_left h4] at h1
      refine up (ih h.2.2 _ h1 (.inl ?_))
      rcases h2 with h2 | ⟨l0, h2, h5⟩
      · rw [h2]; rfl
      · simp only [List.head?_cons, Option.some.injEq] at h2; subst h2; rw [h5, Bool.or_true]
    · rw [ite_eq_right h4] at h1
      cases h5 : tag (below me.node ls) with
      | true => rw [h5] at h1; exact up (ih h.2.2 _ h1 (.inl rfl))
      | false =>
        have hk := (kept_iff h.1 h3).mpr (by simpa using h4)
        cases ls with
        | nil => exact ⟨me, by simp, hk, h5⟩
        | cons l1 ls => exact ⟨l1, by simp, hk, h5⟩

/-- If it is `COLLIDED` and the child to take out is a gap, that child is tagged. -/
theorem hit_kept : ∀ {ls : List (Level n α)} {me} (_ : Seq m ls me) (seen), ls ≠ [] → hit tag me.node (ls.map Level.entry) seen = true →
    Kept m me.node → tag me.node = true := by
  intro ls
  induction ls with
  | nil => intro me _ _ h; exact absurd rfl h
  | cons l ls ih =>
    intro me h seen _ h1 hk
    have h3 := h.below_par
    rw [hit_cons] at h1
    cases ls with
    | nil =>
      have h4 : holds l.pkt (below me.node []) = false := (kept_iff h.1 h3).mp hk
      rw [ite_eq_right (by rw [h4]; nofun)] at h1
      exact h1
    | cons l1 ls => exact ih h.2.2 _ (by simp) h1 hk

end
end KameLive
