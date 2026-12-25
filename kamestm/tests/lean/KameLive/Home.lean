import KameLive.Model
import KameDag.Proof
/-!
Proof (1): gaps (`Kept`), what belongs to the present attempt (`Home`), and the quantities that decrease.  No need to
read this; Lean checks it.  `PROOF.md` has the outline.
-/
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type}

/-- The parent that the wrapper of `a` names.  `none` if `a` has its own packet. -/
def par (m : Mem n α) (a : Fin n) : Option (Fin n) := (m.link a).content.parent

theorem par_own {m : Mem n α} {a q} (h : (m.link a).content = .own q) : par m a = none := by
  unfold par; rw [h]; rfl
theorem par_ref {m : Mem n α} {a p keep} (h : (m.link a).content = .ref p keep) : par m a = some p := by
  unfold par; rw [h]; rfl
theorem own_of_par {m : Mem n α} {a} (h : par m a = none) : ∃ q, (m.link a).content = .own q := by
  unfold par at h; cases e : (m.link a).content with
  | own q => exact ⟨q, rfl⟩
  | ref p keep => rw [e] at h; cases h
theorem ref_of_par {m : Mem n α} {a p} (h : par m a = some p) : ∃ keep, (m.link a).content = .ref p keep := by
  unfold par at h; cases e : (m.link a).content with
  | own q => rw [e] at h; cases h
  | ref p' keep => rw [e] at h; cases h; exact ⟨keep, rfl⟩

/-- The packet should be in the parent, but the parent's current packet does not have it. -/
def Kept (m : Mem n α) (a : Fin n) : Prop :=
  ∃ p r, par m a = some p ∧ Latest m p r ∧ ∀ s, r.sub a ≠ .pkt s

/-- Going up leads, without a gap, to a tagged node that has its own packet. -/
inductive Home (m : Mem n α) (tg : Fin n → Prop) : Fin n → Prop where
  | own {a} : par m a = none → tg a → Home m tg a
  | up {a p} : par m a = some p → ¬ Kept m a → Home m tg p → Home m tg a

section
variable {m m' : Mem n α} {tg tg' : Fin n → Prop}

theorem Home.not_kept {a} (h : Home m tg a) : ¬ Kept m a := by
  cases h with
  | own h _ => rintro ⟨p, r, h', _⟩; rw [h] at h'; cases h'
  | up _ h _ => exact h
theorem Home.parent {a p} (h : Home m tg a) (e : par m a = some p) : Home m tg p := by
  cases h with
  | own h _ => rw [h] at e; cases e
  | up h _ h' => rw [h] at e; cases e; exact h'
theorem Home.tag {a} (h : Home m tg a) (e : par m a = none) : tg a := by
  cases h with
  | own _ h => exact h
  | up h _ _ => rw [h] at e; cases e

/-- Only `a` has changed: it now has its own packet. -/
theorem home_abs {a : Fin n} (hp : ∀ b, b ≠ a → par m' b = par m b) (ha : par m' a = none)
    (hk : ∀ b, Kept m' b → Kept m b) (ht : Home m tg a → tg' a) (h' : ∀ b, b ≠ a → tg b → tg' b) {b}
    (h : Home m tg b) : Home m' tg' b := by
  induction h with
  | @own b h1 h2 =>
    by_cases e : b = a
    · subst e; exact .own ha (ht (.own h1 h2))
    · exact .own ((hp b e).trans h1) (h' b e h2)
  | @up b p h1 h2 h3 ih =>
    by_cases e : b = a
    · subst e; exact .own ha (ht (.up h1 h2 h3))
    · exact .up ((hp b e).trans h1) (fun h => h2 (hk b h)) ih

/-- From one state to a later one, nothing gets worse. -/
structure Mono (m : Mem n α) (tg : Fin n → Prop) (m' : Mem n α) (tg' : Fin n → Prop) : Prop where
  kept : ∀ b, Kept m' b → Kept m b
  home : ∀ b, Home m tg b → Home m' tg' b
  own : ∀ b, par m b = none → par m' b = none ∨ Home m' tg' b
  drop : ∀ b, Kept m b → ¬ Kept m' b → par m' b = none ∨ Home m' tg' b
  next : m.next ≤ m'.next
  ids : ∀ b, m'.link b = m.link b ∨ m.next ≤ (m'.link b).id

theorem Mono.refl : Mono m tg m tg :=
  ⟨fun _ h => h, fun _ h => h, fun _ h => .inl h, fun _ h h' => absurd h h', Nat.le_refl _, fun _ => .inl rfl⟩

theorem Mono.trans {m2 : Mem n α} {tg2} (h : Mono m tg m' tg') (h' : Mono m' tg' m2 tg2) : Mono m tg m2 tg2 where
  kept b hb := h.kept b (h'.kept b hb)
  home b hb := h'.home b (h.home b hb)
  own b hb := (h.own b hb).elim (h'.own b) fun hb => .inr (h'.home b hb)
  drop b hb hb' := by
    by_cases e : Kept m' b
    · exact h'.drop b e hb'
    · exact (h.drop b hb e).elim (h'.own b) fun hb => .inr (h'.home b hb)
  next := Nat.le_trans h.next h'.next
  ids b := by
    rcases h'.ids b with e | e
    · rw [e]; exact h.ids b
    · exact .inr (Nat.le_trans h.next e)

/-! ## Counting -/

open Classical in
/-- The weight of one node. -/
noncomputable def wt (m : Mem n α) (tg : Fin n → Prop) (a : Fin n) : Nat :=
  if Home m tg a then 0 else if par m a = none then 1 else 2

open Classical in
noncomputable def one (P : Prop) : Nat := if P then 1 else 0

noncomputable def mu (m : Mem n α) (tg : Fin n → Prop) : Nat := ((List.finRange n).map (wt m tg)).sum
noncomputable def kap (m : Mem n α) : Nat := ((List.finRange n).map fun a => one (Kept m a)).sum

theorem sum_le {ι : Type} {f g : ι → Nat} : ∀ {l : List ι}, (∀ a ∈ l, f a ≤ g a) → (l.map f).sum ≤ (l.map g).sum
  | [], _ => Nat.le_refl _
  | a :: l, h => by
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (h a (by simp)) (sum_le fun b hb => h b (by simp [hb]))
theorem sum_lt {ι : Type} {f g : ι → Nat} {b : ι} (hb : f b < g b) : ∀ {l : List ι}, b ∈ l → (∀ a ∈ l, f a ≤ g a) →
    (l.map f).sum < (l.map g).sum
  | a :: l, hm, h => by
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hm with e | e
    · subst e; exact Nat.add_lt_add_of_lt_of_le hb (sum_le fun b hb => h b (by simp [hb]))
    · exact Nat.add_lt_add_of_le_of_lt (h a (by simp)) (sum_lt hb e fun b hb => h b (by simp [hb]))

theorem one_true {P : Prop} (h : P) : one P = 1 := by unfold one; rw [ite_eq_left h]
theorem one_false {P : Prop} (h : ¬ P) : one P = 0 := by unfold one; rw [ite_eq_right h]
theorem one_le {P Q : Prop} (h : P → Q) : one P ≤ one Q := by
  by_cases hp : P
  · rw [one_true hp, one_true (h hp)]; exact Nat.le_refl _
  · rw [one_false hp]; exact Nat.zero_le _

theorem Mono.wt (h : Mono m tg m' tg') (a) : wt m' tg' a ≤ wt m tg a := by
  unfold KameLive.wt
  by_cases h1 : Home m tg a
  · rw [ite_eq_left (h.home a h1)]; exact Nat.zero_le _
  · rw [ite_eq_right h1]
    by_cases h2 : Home m' tg' a
    · rw [ite_eq_left h2]; exact Nat.zero_le _
    · rw [ite_eq_right h2]
      by_cases h3 : par m a = none
      · rw [ite_eq_left h3, ite_eq_left ((h.own a h3).resolve_right h2)]; exact Nat.le_refl _
      · rw [ite_eq_right h3]; split <;> omega
theorem Mono.mu (h : Mono m tg m' tg') : mu m' tg' ≤ mu m tg := sum_le fun a _ => h.wt a
theorem Mono.kap (h : Mono m tg m' tg') : kap m' ≤ kap m := sum_le fun a _ => one_le (h.kept a)

/-- If a node in a parent that was not `Home` gets its own packet or becomes `Home`, μ decreases. -/
theorem Mono.mu_lt (h : Mono m tg m' tg') {a} (h1 : par m a ≠ none) (h2 : ¬ Home m tg a)
    (h3 : par m' a = none ∨ Home m' tg' a) : KameLive.mu m' tg' < KameLive.mu m tg := by
  refine sum_lt (b := a) ?_ (List.mem_finRange a) fun a _ => h.wt a
  unfold KameLive.wt
  rw [ite_eq_right h2, ite_eq_right h1]
  by_cases h4 : Home m' tg' a
  · rw [ite_eq_left h4]; omega
  · rw [ite_eq_right h4, ite_eq_left (h3.resolve_right h4)]; omega
theorem Kept.par {a} (h : Kept m a) : par m a ≠ none := by
  obtain ⟨p, r, h, _⟩ := h; rw [h]; nofun
theorem Mono.mu_of_drop (h : Mono m tg m' tg') {a} (h1 : Kept m a) (h2 : ¬ Kept m' a) :
    KameLive.mu m' tg' < KameLive.mu m tg :=
  h.mu_lt h1.par (fun h => h.not_kept h1) (h.drop a h1 h2)
theorem Mono.kap_lt (h : Mono m tg m' tg') {a} (h1 : Kept m a) (h2 : ¬ Kept m' a) :
    KameLive.kap m' < KameLive.kap m := by
  refine sum_lt (b := a) ?_ (List.mem_finRange a) fun a _ => one_le (h.kept a)
  show one (Kept m' a) < one (Kept m a)
  rw [one_true h1, one_false h2]; exact Nat.one_pos
/-- If κ is the same, so is `Kept`. -/
theorem Mono.kept_iff (h : Mono m tg m' tg') (e : KameLive.kap m' = KameLive.kap m) (a) : Kept m' a ↔ Kept m a :=
  ⟨h.kept a, fun h1 => Classical.byContradiction fun h2 => absurd e (Nat.ne_of_lt (h.kap_lt h1 h2))⟩
/-- If κ decreases, so does μ. -/
theorem Mono.mu_of_kap (h : Mono m tg m' tg') (e : KameLive.kap m' ≠ KameLive.kap m) :
    KameLive.mu m' tg' < KameLive.mu m tg := by
  by_cases h' : ∃ a, Kept m a ∧ ¬ Kept m' a
  · obtain ⟨a, h1, h2⟩ := h'; exact h.mu_of_drop h1 h2
  · refine absurd (Nat.le_antisymm h.kap (sum_le fun a _ => one_le fun h1 => ?_)) e
    exact Classical.byContradiction fun h2 => h' ⟨a, h1, h2⟩
/-- If a node with its own packet that was not `Home` becomes `Home`, μ decreases. -/
theorem Mono.mu_tag (h : Mono m tg m' tg') {a} (h2 : ¬ Home m tg a) (h3 : Home m' tg' a) :
    KameLive.mu m' tg' < KameLive.mu m tg := by
  refine sum_lt (b := a) ?_ (List.mem_finRange a) fun a _ => h.wt a
  unfold KameLive.wt
  rw [ite_eq_right h2, ite_eq_left h3]; split <;> omega

end

/-! ## One write -/

section
variable {m : Mem n α} {tg tg' : Fin n → Prop} {a : Fin n}

theorem par_set {x : Content n α} : par (m.set a x) a = x.parent := by unfold par; rw [set_same]
theorem par_set_ne {x : Content n α} {b} (h : b ≠ a) : par (m.set a x) b = par m b := by unfold par; rw [set_ne h]

theorem ids_set {x : Content n α} (b) : (m.set a x).link b = m.link b ∨ m.next ≤ ((m.set a x).link b).id := by
  by_cases h : b = a
  · subst h; rw [set_same]; exact .inr (Nat.le_refl _)
  · exact .inl (set_ne h)

/-- Gives the node its own packet `q'`.  `q` is the current one. -/
theorem kept_own {q q' : Packet n α} (hq : Latest m a q)
    (hs : ∀ b keep, (m.link b).content = .ref a keep → q'.sub b = q.sub b ∨ ∃ s, Latest m b s ∧ q'.sub b = .pkt s)
    (hl : ∀ b p, par m b = some p → ∃ r, Latest m p r) {b} (h : Kept (m.set a (.own q')) b) : Kept m b ∧ b ≠ a := by
  obtain ⟨p, r, h1, h2, h3⟩ := h
  have hb : b ≠ a := fun e => by subst e; rw [par_set] at h1; cases h1
  rw [par_set_ne hb] at h1
  refine ⟨?_, hb⟩
  by_cases e : p = a
  · subst e
    cases h2.det (.own (by rw [set_same]) : Latest (m.set p (.own q')) p q')
    obtain ⟨keep, h4⟩ := ref_of_par h1
    rcases hs b keep h4 with e | ⟨s, _, e⟩
    · exact ⟨p, q, h1, hq, fun s => e ▸ h3 s⟩
    · exact absurd e (h3 s)
  · obtain ⟨r', h4⟩ := hl b p h1
    cases h2.det (latest_own hq hs h4 e); exact ⟨p, r, h1, h4, h3⟩
theorem kept_own' {q q' : Packet n α} (hq : Latest m a q) (hs : q'.sub = q.sub) {b} (hb : b ≠ a) (h : Kept m b) :
    Kept (m.set a (.own q')) b := by
  obtain ⟨p, r, h1, h2, h3⟩ := h
  refine ⟨p, ?_⟩
  rw [par_set_ne hb]
  by_cases e : p = a
  · subst e; cases h2.det hq; exact ⟨q', h1, .own (by rw [set_same]), fun s => hs ▸ h3 s⟩
  · exact ⟨r, h1, latest_own hq (fun _ _ _ => .inl (by rw [hs])) h2 e, h3⟩

/-- A write that gives a node its own packet makes nothing worse. -/
theorem mono_own {q q' : Packet n α} (hq : Latest m a q)
    (hs : ∀ b keep, (m.link b).content = .ref a keep → q'.sub b = q.sub b ∨ ∃ s, Latest m b s ∧ q'.sub b = .pkt s)
    (hl : ∀ b p, par m b = some p → ∃ r, Latest m p r) (ht : Home m tg a → tg' a)
    (h' : ∀ b, b ≠ a → (tg' b ↔ tg b)) (hF : (∀ b, q'.sub b = q.sub b) ∨ tg' a) : Mono m tg (m.set a (.own q')) tg' where
  kept b h := (kept_own hq hs hl h).1
  home b h := home_abs (fun b hb => par_set_ne hb) par_set (fun b h => (kept_own hq hs hl h).1) ht
    (fun b hb => (h' b hb).mpr) h
  own b h := .inl (by
    by_cases hb : b = a
    · subst hb; exact par_set
    · rw [par_set_ne hb]; exact h)
  drop b h h2 := by
    by_cases hb : b = a
    · subst hb; exact .inl par_set
    · rcases hF with hF | hF
      · exact absurd (kept_own' hq (funext hF) hb h) h2
      · right
        obtain ⟨p, r, h1, h3, h4⟩ := h
        by_cases e : p = a
        · subst e
          exact .up (by rw [par_set_ne hb]; exact h1) h2 (.own par_set hF)
        · exact absurd ⟨p, r, by rw [par_set_ne hb]; exact h1, latest_own hq hs h3 e, h4⟩ h2
  next := by rw [next_set]; omega
  ids := ids_set

/-- Attaches the child `a` to the tagged parent `p`. -/
theorem kept_ref {q r : Packet n α} {p} (hq : Latest m a q) (hp : (m.link p).content = .own r) (hpa : p ≠ a)
    (hr : r.sub a = .pkt q) (hl : ∀ b p, par m b = some p → ∃ r, Latest m p r) {b} :
    Kept (m.set a (.ref p none)) b ↔ Kept m b ∧ b ≠ a := by
  have key : ∀ {d s}, Latest m d s → Latest (m.set a (.ref p none)) d s := fun h => latest_ref hq hp hpa hr h
  constructor
  · rintro ⟨p', r', h1, h2, h3⟩
    by_cases hb : b = a
    · subst hb; rw [par_set] at h1; cases h1
      cases h2.det (key (.own hp)); exact absurd hr (h3 q)
    · rw [par_set_ne hb] at h1
      obtain ⟨r2, h4⟩ := hl b p' h1
      cases h2.det (key h4); exact ⟨⟨p', r', h1, h4, h3⟩, hb⟩
  · rintro ⟨⟨p', r', h1, h2, h3⟩, hb⟩
    exact ⟨p', r', by rw [par_set_ne hb]; exact h1, key h2, h3⟩

theorem mono_ref {q r : Packet n α} {p} (hq : Latest m a q) (hp : (m.link p).content = .own r) (hpa : p ≠ a)
    (hr : r.sub a = .pkt q) (hl : ∀ b p, par m b = some p → ∃ r, Latest m p r) (ht : tg' p)
    (h' : ∀ b, b ≠ a → (tg' b ↔ tg b)) :
    Mono m tg (m.set a (.ref p none)) tg' ∧ Home (m.set a (.ref p none)) tg' a := by
  have ha : Home (m.set a (.ref p none)) tg' a :=
    .up par_set (fun h => ((kept_ref hq hp hpa hr hl).mp h).2 rfl)
      (.own (by rw [par_set_ne hpa]; exact par_own hp) ht)
  refine ⟨⟨fun b h => ((kept_ref hq hp hpa hr hl).mp h).1, fun b h => ?_, fun b h => ?_, fun b h h2 => ?_,
    by rw [next_set]; omega, ids_set⟩, ha⟩
  · induction h with
    | @own b h1 h2 =>
      by_cases hb : b = a
      · subst hb; exact ha
      · exact .own (by rw [par_set_ne hb]; exact h1) ((h' b hb).mpr h2)
    | @up b p' h1 h2 _ ih =>
      by_cases hb : b = a
      · subst hb; exact ha
      · exact .up (by rw [par_set_ne hb]; exact h1) (fun h => h2 ((kept_ref hq hp hpa hr hl).mp h).1) ih
  · by_cases hb : b = a
    · subst hb; exact .inr ha
    · exact .inl (by rw [par_set_ne hb]; exact h)
  · by_cases hb : b = a
    · subst hb; exact .inr ha
    · exact absurd ((kept_ref hq hp hpa hr hl).mpr ⟨h, hb⟩) h2

/-- A new wrapper with the same contents. -/
theorem content_set_same (b) : ((m.set a (m.link a).content).link b).content = (m.link b).content := by
  by_cases h : b = a
  · subst h; rw [set_same]
  · rw [set_ne h]
theorem par_same (b) : par (m.set a (m.link a).content) b = par m b := by unfold par; rw [content_set_same]
theorem latest_same {b q} : Latest (m.set a (m.link a).content) b q ↔ Latest m b q :=
  ⟨fun h => h.of_content fun b => (content_set_same b).symm, fun h => h.of_content content_set_same⟩
theorem kept_same {b} : Kept (m.set a (m.link a).content) b ↔ Kept m b := by
  unfold Kept; simp only [par_same, latest_same]
theorem mono_same (h' : ∀ b, tg b → tg' b) : Mono m tg (m.set a (m.link a).content) tg' where
  kept _ h := kept_same.mp h
  home b h := by
    induction h with
    | own h1 h2 => exact .own (by rw [par_same]; exact h1) (h' _ h2)
    | up h1 h2 _ ih => exact .up (by rw [par_same]; exact h1) (fun h => h2 (kept_same.mp h)) ih
  own b h := .inl (by rw [par_same]; exact h)
  drop b h h2 := absurd (kept_same.mpr h) h2
  next := by rw [next_set]; omega
  ids := ids_set

/-- Only tags, without a write. -/
theorem mono_tag (h' : ∀ b, tg b → tg' b) : Mono m tg m tg' where
  kept _ h := h
  home b h := by
    induction h with
    | own h1 h2 => exact .own h1 (h' _ h2)
    | up h1 h2 _ ih => exact .up h1 h2 ih
  own _ h := .inl h
  drop _ h h2 := absurd h h2
  next := Nat.le_refl _
  ids _ := .inl rfl
end

end KameLive
