import KameNum.Proof
import KameLive.Crowd
/-!
Proof, for theorem 76.  No need to read this; Lean checks it.

The numbers stay below a bound that is larger the more nodes lead to a node: a node that is raised from that of `b`
has at least one more of them than `b`, as it does not lead back to `b`.  This is so for the lists `w o` that `insert()`
sees at that moment.  Later in the same try, there may be more pairs, and `b` may have as many as the other.  So the
nodes are counted for each `w o`, and the later ones weigh more (`rank`): there, `b` never has more than the other.
-/
namespace KameNum
open KameDag KameLive

variable {n : Nat} {β : Type} {w : World n (Cell β)}

theorem below_cons {a c d : Fin n} (h : w.kid a c = true) (hd : w.below c d) : w.below a d := by
  obtain ⟨l, h1, h2⟩ := hd; exact ⟨c :: l, ⟨h, h1⟩, h2⟩

/-- What `raise` changes is below `x`, and is raised by no more than the depth. -/
theorem raise_by {kids : Fin n → List (Fin n)} (hk : ∀ a b, b ∈ kids a → w.kid a b = true) {p : Fin n} :
    ∀ {d number x N N'}, raise kids p d number x N = .ok N' → ∀ a, N' a = N a ∨ (N' a ≤ number + d ∧ w.below x a) := by
  intro d
  induction d with
  | zero => intro _ _ _ _ h; cases h
  | succ d ih =>
    intro number x N N' h
    rw [raise_succ] at h
    split at h
    · cases h
    · split at h
      · cases h; exact fun a => .inl rfl
      · have : ∀ (l : List (Fin n)) (M : Fin n → Nat), (∀ b ∈ l, w.kid x b = true) → (∀ a, M a = N a ∨ (M a ≤ number + (d + 1) ∧ w.below x a)) →
            l.foldl (next kids p d (number + 1)) (.ok M) = .ok N' → ∀ a, N' a = N a ∨ (N' a ≤ number + (d + 1) ∧ w.below x a) := by
          intro l
          induction l with
          | nil => intro M _ hM h; cases h; exact hM
          | cons c l il =>
            intro M hl hM h
            rw [List.foldl_cons] at h
            cases hr : raise kids p d (number + 1) c M with
            | found => rw [show next kids p d (number + 1) (.ok M) c = .found from hr, foldl_stuck _ (fun _ => rfl)] at h; cases h
            | deep => rw [show next kids p d (number + 1) (.ok M) c = .deep from hr, foldl_stuck _ (fun _ => rfl)] at h; cases h
            | ok M1 =>
              rw [show next kids p d (number + 1) (.ok M) c = .ok M1 from hr] at h
              refine il M1 (fun b hb => hl b (List.mem_cons_of_mem _ hb)) (fun a => ?_) h
              rcases ih hr a with h1 | ⟨h1, h2⟩
              · rw [h1]; exact hM a
              · exact .inr ⟨by omega, below_cons (hl c List.mem_cons_self) h2⟩
        refine this _ _ (fun b hb => hk x b hb) (fun a => ?_) h
        by_cases e : a = x
        · subst e; rw [upd_same]; exact .inr ⟨by omega, [], trivial, rfl⟩
        · rw [upd_ne _ _ e]; exact .inl rfl

theorem path_append : ∀ {l l' : List (Fin n)} {x}, w.path x l → w.path (dest x l) l' → w.path x (l ++ l') ∧ dest x (l ++ l') = dest (dest x l) l'
  | [], _, _, _, h => ⟨h, rfl⟩
  | _ :: _, _, _, h, h' => by
    obtain ⟨h1, h2⟩ := path_append h.2 h'
    exact ⟨⟨h.1, h1⟩, h2⟩
theorem below_trans {a b c : Fin n} (h : w.below a b) (h' : w.below b c) : w.below a c := by
  obtain ⟨l, h1, rfl⟩ := h
  obtain ⟨l', h2, rfl⟩ := h'
  exact ⟨l ++ l', path_append h1 h2⟩

/-- How many nodes lead to `a`. -/
noncomputable def above (w : World n (Cell β)) (a : Fin n) : Nat := ((List.finRange n).map fun d => one (w.below d a)).sum
theorem above_lt {a b : Fin n} (h : w.below b a) (h' : ¬ w.below a b) : above w b < above w a := by
  refine sum_lt (b := a) ?_ (List.mem_finRange a) fun d _ => one_le fun hd => below_trans hd h
  rw [one_false h', one_true (P := w.below a a) ⟨[], trivial, rfl⟩]; exact Nat.one_pos

theorem le_sum {f : Fin n → Nat} {a : Fin n} : ∀ {l : List (Fin n)}, a ∈ l → f a ≤ (l.map f).sum
  | b :: l, h => by
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_add_right _ _
    · exact Nat.le_trans (le_sum h) (Nat.le_add_left _ _)
theorem sum_le_length {f : Fin n → Nat} (hf : ∀ a, f a ≤ 1) : ∀ l : List (Fin n), (l.map f).sum ≤ l.length
  | [] => Nat.le_refl _
  | a :: l => by
    rw [List.map_cons, List.sum_cons, List.length_cons]
    have := hf a; have := sum_le_length hf l; omega

theorem above_le {a b : Fin n} (h : w.below b a) : above w b ≤ above w a :=
  sum_le fun _ _ => one_le fun hd => below_trans hd h
theorem above_n (a : Fin n) : above w a ≤ n := by
  have h1 := sum_le_length (f := fun d => one (w.below d a)) (fun d => by show one _ ≤ 1; unfold one; split <;> omega) (List.finRange n)
  rw [List.length_finRange] at h1; exact h1

/-- The numbers `above (w o)` for `o ≤ T` in one, the last as the first digit. -/
noncomputable def rank (w : Nat → World n (Cell β)) : Nat → Fin n → Nat
  | 0, a => above (w 0) a
  | T + 1, a => above (w (T + 1)) a * (n + 1) ^ (T + 1) + rank w T a

theorem rank_lt (w : Nat → World n (Cell β)) (a : Fin n) : ∀ T, rank w T a < (n + 1) ^ (T + 1)
  | 0 => by show above _ _ < _; have := above_n (w := w 0) a; rw [Nat.pow_one]; omega
  | T + 1 => by
    show _ * _ + _ < _
    have h1 := rank_lt w a T
    have h2 := Nat.mul_le_mul_right ((n + 1) ^ (T + 1)) (above_n (w := w (T + 1)) a)
    rw [Nat.pow_succ (m := T + 1), Nat.mul_comm _ (n + 1), Nat.succ_mul]; omega

theorem below_mono {w w' : World n (Cell β)} (h : ∀ a c, w.kid a c = true → w'.kid a c = true) {a b : Fin n} (hb : w.below a b) : w'.below a b := by
  obtain ⟨l, h1, h2⟩ := hb
  refine ⟨l, ?_, h2⟩
  clear h2
  induction l generalizing a with
  | nil => trivial
  | cons c l ih => exact ⟨h _ _ h1.1, ih h1.2⟩

theorem rank_step {w : Nat → World n (Cell β)} (hw : ∀ o a c, (w o).kid a c = true → (w (o + 1)).kid a c = true) {o : Nat} {a b : Fin n}
    (h : (w o).below b a) (h' : ¬ (w o).below a b) : ∀ {T}, o ≤ T → rank w T b < rank w T a := by
  have mono : ∀ {o'}, o ≤ o' → (w o').below b a := fun {o'} ho => by
    induction ho with
    | refl => exact h
    | step _ ih => exact below_mono (hw _) ih
  intro T ho
  induction ho with
  | refl =>
    have h1 := above_lt h h'
    cases o with
    | zero => exact h1
    | succ o =>
      have h2 := rank_lt w b o
      have h3 := Nat.mul_le_mul_right ((n + 1) ^ (o + 1)) (Nat.succ_le_of_lt h1)
      rw [Nat.succ_mul] at h3
      show _ * _ + _ < _ * _ + _; omega
  | @step T ho ih =>
    have h1 : above (w (T + 1)) b * (n + 1) ^ (T + 1) ≤ above (w (T + 1)) a * (n + 1) ^ (T + 1) :=
      Nat.mul_le_mul_right _ (above_le (mono (Nat.le_succ_of_le ho)))
    show _ * _ + _ < _ * _ + _; omega

variable {w : Nat → World n (Cell β)} {S : Fin n → Prop} {N : Nat → Fin n → Nat} {K : Nat}

/-- What is needed of `Inside`. -/
def Rises (w : Nat → World n (Cell β)) (S : Fin n → Prop) (N : Nat → Fin n → Nat) (K i : Nat) : Prop :=
  ∃ o q x number, o ≤ K ∧ (∀ a, N (i + 1) a = N i a ∨ (N i a ≤ N (i + 1) a ∧ N (i + 1) a ≤ number + (n + 1) ∧ (w o).below x a)) ∧
    (∃ j b, j ≤ i ∧ S b ∧ number ≤ N j b + K ∧ (w o).below b q) ∧ (w o).kid q x = true ∧ ¬ (w o).below x q
theorem Inside.rises {i} (h : Inside w S N K i) : Rises w S N K i := by
  obtain ⟨o, kids, p, q, x, m, ho, h1, h2, h3, h7, h8⟩ := h
  exact ⟨o, q, x, m, ho, fun a => (raise_by h2 h1 a).imp id fun h => ⟨(raise_ok h1).1.grow a, h⟩, h3, h7, h8⟩

theorem inside_grows (h : ∀ i, (∀ a, S a → N (i + 1) a = N i a) ∨ Rises w S N K i) (i : Nat) (a : Fin n) (ha : S a) : N i a ≤ N (i + 1) a := by
  rcases h i with h1 | ⟨_, _, _, _, _, h1, _⟩
  · exact Nat.le_of_eq (h1 a ha).symm
  · exact (h1 a).elim (fun h => Nat.le_of_eq h.symm) fun h => h.1

theorem inside_bounded (hw : ∀ o a c, (w o).kid a c = true → (w (o + 1)).kid a c = true)
    (h : ∀ i, (∀ a, S a → N (i + 1) a = N i a) ∨ Rises w S N K i) : ∃ B, ∀ i a, S a → N i a ≤ B := by
  let M := ((List.finRange n).map (N 0)).sum
  have hM : ∀ a, N 0 a ≤ M := fun a => le_sum (List.mem_finRange a)
  have key : ∀ i a, S a → N i a ≤ M + (K + (n + 1)) * rank w K a := by
    intro i
    induction i using Nat.strongRecOn with
    | ind i ih =>
      cases i with
      | zero => exact fun a _ => Nat.le_trans (hM a) (Nat.le_add_right _ _)
      | succ i =>
        intro a ha
        rcases h i with h1 | ⟨o, q, x, m, ho, h1, ⟨j, b, h3, h4, h5, h6⟩, h7, h8⟩
        · rw [h1 a ha]; exact ih i (Nat.lt_succ_self _) a ha
        · rcases h1 a with h9 | ⟨_, h9, h10⟩
          · rw [h9]; exact ih i (Nat.lt_succ_self _) a ha
          · have h11 := rank_step hw (below_trans h6 (below_cons h7 h10)) (fun h => h8 (below_trans h10 (below_trans h h6))) ho
            have h12 := ih j (Nat.lt_succ_of_le h3) b h4
            have h13 := Nat.mul_le_mul_left (K + (n + 1)) (Nat.succ_le_of_lt h11)
            rw [Nat.mul_succ] at h13; omega
  exact ⟨M + (K + (n + 1)) * (n + 1) ^ (K + 1), fun i a ha =>
    Nat.le_trans (key i a ha) (Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.le_of_lt (rank_lt w a K))) _)⟩

theorem bounded_stops {f : Nat → Nat} (hf : ∀ i, f i ≤ f (i + 1)) {B : Nat} (hB : ∀ i, f i ≤ B) : ∃ i0, ∀ i, i0 ≤ i → f i = f i0 := by
  have mono : ∀ i j, i ≤ j → f i ≤ f j := fun i j h => by
    induction h with
    | refl => exact Nat.le_refl _
    | step _ ih => exact Nat.le_trans ih (hf _)
  have : ∀ m i, B - f i ≤ m → ∃ i0, ∀ i, i0 ≤ i → f i = f i0 := by
    intro m
    induction m with
    | zero => exact fun i h => ⟨i, fun j hj => by have := mono i j hj; have := hB j; omega⟩
    | succ m ih =>
      intro i h
      by_cases hc : ∀ j, i ≤ j → f j = f i
      · exact ⟨i, hc⟩
      · obtain ⟨j, hc⟩ := Classical.not_forall.mp hc
        obtain ⟨hj, hc⟩ := Classical.not_imp.mp hc
        exact ih j (by have := mono i j hj; have := hB j; omega)
  exact this _ 0 (Nat.le_refl _)

theorem rises_end (hw : ∀ o a c, (w o).kid a c = true → (w (o + 1)).kid a c = true)
    (h : ∀ i, (∀ a, S a → N (i + 1) a = N i a) ∨ Rises w S N K i) : ∃ i0, ∀ i, i0 ≤ i → ∀ a, S a → N i a = N i0 a := by
  obtain ⟨B, hB⟩ := inside_bounded hw h
  obtain ⟨i0, h1⟩ := common (n := n) (P := fun a i => S a → ∀ j, i ≤ j → N j a = N i a) fun a => by
    by_cases ha : S a
    · obtain ⟨i1, h2⟩ := bounded_stops (f := fun i => N i a) (fun i => inside_grows h i a ha) fun i => hB i a ha
      exact ⟨i1, fun i hi _ j hj => (h2 j (Nat.le_trans hi hj)).trans (h2 i hi).symm⟩
    · exact ⟨0, fun _ _ ha' => absurd ha' ha⟩
  exact ⟨i0, fun i hi a ha => h1 a i0 (Nat.le_refl _) ha i hi⟩

end KameNum
