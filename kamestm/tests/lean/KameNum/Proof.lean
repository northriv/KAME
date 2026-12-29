import KameNum.Model
/-!
Proof.  No need to read this; Lean checks it.
-/
namespace KameNum
open KameDag
variable {n k : Nat} {β : Type}

/-! ## `raise` -/

/-- What a successful `raise` has done.  `x` and `number` are its arguments. -/
structure Raised (kids : Fin n → List (Fin n)) (parent : Fin n) (N N' : Fin n → Nat) : Prop where
  grow : ∀ a, N a ≤ N' a
  parent : N' parent = N parent
  keep : ∀ a b, b ∈ kids a → N a < N b → N' a < N' b
  new : ∀ a, N' a ≠ N a → ∀ b ∈ kids a, N' a < N' b

theorem Raised.refl {kids : Fin n → List (Fin n)} {p N} : Raised kids p N N :=
  ⟨fun _ => Nat.le_refl _, rfl, fun _ _ _ h => h, fun _ h => absurd rfl h⟩

theorem foldl_stuck {α γ : Type} (f : α → γ → α) {a : α} (h : ∀ c, f a c = a) : ∀ l : List γ, l.foldl f a = a
  | [] => rfl
  | c :: l => by rw [List.foldl_cons, h c]; exact foldl_stuck f h l

/-- One step for one child in `raise`. -/
def next (kids : Fin n → List (Fin n)) (p : Fin n) (d number : Nat) (r : Res n) (c : Fin n) : Res n :=
  match r with
  | .ok N => raise kids p d number c N
  | r => r

theorem raise_succ {kids : Fin n → List (Fin n)} {p d number x N} : raise kids p (d + 1) number x N =
    if x = p then .found else if number < N x then .ok N
    else (kids x).foldl (next kids p d (number + 1)) (.ok (upd N x (number + 1))) := rfl

theorem fold_ok {kids : Fin n → List (Fin n)} {p : Fin n} {d number : Nat} {x : Fin n} {N : Fin n → Nat}
    (ih : ∀ {number x N N'}, raise kids p d number x N = .ok N' → Raised kids p N N' ∧ number < N' x)
    (hx : x ≠ p) (hN : N x ≤ number) : ∀ (l done : List (Fin n)) {M N' : Fin n → Nat},
    (∀ a, N a ≤ M a) → M p = N p → (∀ a b, a ≠ x → b ∈ kids a → N a < N b → M a < M b) →
    (∀ a, a ≠ x → M a ≠ N a → ∀ b ∈ kids a, M a < M b) → number + 1 ≤ M x →
    ((M x = number + 1 ∧ ∀ b ∈ done, M x < M b) ∨ ∀ b ∈ kids x, M x < M b) →
    (∀ b ∈ kids x, b ∈ done ∨ b ∈ l) → l.foldl (next kids p d (number + 1)) (.ok M) = .ok N' →
    Raised kids p N N' ∧ number < N' x := by
  intro l
  induction l with
  | nil =>
    intro done M N' h1 h2 h3 h4 h5 h6 h7 h
    cases h
    have hall : ∀ b ∈ kids x, M x < M b := h6.elim (fun h b hb => h.2 b ((h7 b hb).resolve_right List.not_mem_nil)) id
    refine ⟨⟨h1, h2, fun a b hb hab => ?_, fun a ha b hb => ?_⟩, h5⟩
    · by_cases e : a = x
      · subst e; exact hall b hb
      · exact h3 a b e hb hab
    · by_cases e : a = x
      · subst e; exact hall b hb
      · exact h4 a e ha b hb
  | cons c l il =>
    intro done M N' h1 h2 h3 h4 h5 h6 h7 h
    rw [List.foldl_cons] at h
    cases hr : raise kids p d (number + 1) c M with
    | found => rw [show next kids p d (number + 1) (.ok M) c = .found from hr, foldl_stuck _ (fun _ => rfl)] at h; cases h
    | deep => rw [show next kids p d (number + 1) (.ok M) c = .deep from hr, foldl_stuck _ (fun _ => rfl)] at h; cases h
    | ok M1 =>
      rw [show next kids p d (number + 1) (.ok M) c = .ok M1 from hr] at h
      obtain ⟨hR, hc⟩ := ih hr
      refine il (c :: done) (fun a => Nat.le_trans (h1 a) (hR.grow a)) (hR.parent.trans h2)
        (fun a b ha hb hab => hR.keep a b hb (h3 a b ha hb hab)) (fun a ha hM b hb => ?_) (Nat.le_trans h5 (hR.grow x)) ?_
        (fun b hb => (h7 b hb).elim (fun h => .inl (List.mem_cons_of_mem _ h)) fun h => (List.mem_cons.mp h).elim
          (fun h => .inl (h ▸ List.mem_cons_self)) .inr) h
      · by_cases e : M1 a = M a
        · exact hR.keep a b hb (h4 a ha (e ▸ hM) b hb)
        · exact hR.new a e b hb
      · by_cases e : M1 x = M x
        · rcases h6 with ⟨h6, h8⟩ | h6
          · by_cases hall : ∀ b ∈ kids x, M x < M b
            · exact .inr fun b hb => hR.keep x b hb (hall b hb)
            · refine .inl ⟨e.trans h6, fun b hb => ?_⟩
              rcases List.mem_cons.mp hb with rfl | hb
              · rw [e, h6]; exact hc
              · rw [e]; exact Nat.lt_of_lt_of_le (h8 b hb) (hR.grow b)
          · exact .inr fun b hb => hR.keep x b hb (h6 b hb)
        · exact .inr (hR.new x e)

theorem raise_ok {kids : Fin n → List (Fin n)} {p : Fin n} : ∀ {d number x N N'},
    raise kids p d number x N = .ok N' → Raised kids p N N' ∧ number < N' x := by
  intro d
  induction d with
  | zero => intro _ _ _ _ h; cases h
  | succ d ih =>
    intro number x N N' h
    rw [raise_succ] at h
    split at h
    · cases h
    · rename_i hx
      split at h
      · rename_i hN; cases h; exact ⟨.refl, hN⟩
      · rename_i hN
        have hN : N x ≤ number := Nat.le_of_not_lt hN
        have hu : ∀ a, a ≠ x → upd N x (number + 1) a = N a := fun a ha => upd_ne _ _ ha
        refine fold_ok ih hx hN (kids x) [] (fun a => ?_) (hu p (Ne.symm hx)) (fun a b ha hb hab => ?_)
          (fun a ha h => absurd (hu a ha) h) (by rw [upd_same]; exact Nat.le_refl _)
          (.inl ⟨upd_same .., fun _ h => absurd h List.not_mem_nil⟩) (fun _ => .inr) h
        · by_cases e : a = x
          · subst e; rw [upd_same]; omega
          · rw [hu a e]; exact Nat.le_refl _
        · rw [hu a ha]
          by_cases e : b = x
          · subst e; rw [upd_same]; omega
          · rw [hu b e]; exact hab

/-- If it has met the parent, there is a way down to the parent. -/
theorem raise_found {kids : Fin n → List (Fin n)} {w : World n (Cell β)} (hk : ∀ a b, b ∈ kids a → w.kid a b = true) {p : Fin n} :
    ∀ {d number x N}, raise kids p d number x N = .found → w.below x p := by
  intro d
  induction d with
  | zero => intro _ _ _ h; cases h
  | succ d ih =>
    intro number x N h
    rw [raise_succ] at h
    split at h
    · rename_i e; exact ⟨[], trivial, e⟩
    · split at h
      · cases h
      · have : ∀ (l : List (Fin n)) (M : Fin n → Nat), (∀ b ∈ l, w.kid x b = true) →
            l.foldl (next kids p d (number + 1)) (.ok M) = .found → w.below x p := by
          intro l
          induction l with
          | nil => intro _ _ h; cases h
          | cons c l il =>
            intro M hl h
            rw [List.foldl_cons] at h
            cases hr : raise kids p d (number + 1) c M with
            | found =>
              obtain ⟨l', h1, h2⟩ := ih hr
              exact ⟨c :: l', ⟨hl c List.mem_cons_self, h1⟩, h2⟩
            | deep => rw [show next kids p d (number + 1) (.ok M) c = .deep from hr, foldl_stuck _ (fun _ => rfl)] at h; cases h
            | ok M1 =>
              rw [show next kids p d (number + 1) (.ok M) c = .ok M1 from hr] at h
              exact il M1 (fun b hb => hl b (List.mem_cons_of_mem _ hb)) h
        exact this _ _ (fun b hb => hk x b hb) h

/-- How many nodes have a larger number than `x`. -/
def larger (N : Fin n → Nat) (x : Fin n) : Nat := (List.finRange n).countP fun y => decide (N x < N y)

theorem countP_lt {α : Type} {P Q : α → Bool} (h : ∀ a, P a = true → Q a = true) {l : List α} {a : α} (ha : a ∈ l)
    (h1 : P a = false) (h2 : Q a = true) : l.countP P < l.countP Q := by
  induction l with
  | nil => cases ha
  | cons b l ih =>
    have hle : l.countP P ≤ l.countP Q := List.countP_mono_left fun a _ => h a
    rcases List.mem_cons.mp ha with rfl | ha
    · rw [List.countP_cons, List.countP_cons, h1, h2]; simp; omega
    · have := ih ha
      rw [List.countP_cons, List.countP_cons]
      have : (if P b = true then 1 else 0) ≤ (if Q b = true then 1 else 0) := by
        by_cases e : P b = true
        · rw [e, h b e]; exact Nat.le_refl _
        · simp [e]
      omega

theorem raise_deep {kids : Fin n → List (Fin n)} {N₀ : Fin n → Nat} (hk : ∀ a b, b ∈ kids a → N₀ a < N₀ b) {p : Fin n} :
    ∀ {d number x N}, larger N₀ x < d → raise kids p d number x N ≠ .deep := by
  intro d
  induction d with
  | zero => intro _ _ _ h; cases h
  | succ d ih =>
    intro number x N hd h
    rw [raise_succ] at h
    split at h
    · cases h
    · split at h
      · cases h
      · have : ∀ (l : List (Fin n)) (M : Fin n → Nat), (∀ b ∈ l, N₀ x < N₀ b) →
            l.foldl (next kids p d (number + 1)) (.ok M) ≠ .deep := by
          intro l
          induction l with
          | nil => intro _ _ h; cases h
          | cons c l il =>
            intro M hl h
            rw [List.foldl_cons] at h
            have hc := hl c List.mem_cons_self
            have hlt : larger N₀ c < larger N₀ x := countP_lt (a := c)
              (fun a h => by simp only [decide_eq_true_eq] at h ⊢; omega) (List.mem_finRange c) (by simp) (by simpa using hc)
            cases hr : raise kids p d (number + 1) c M with
            | deep => exact ih (by omega) hr
            | found => rw [show next kids p d (number + 1) (.ok M) c = .found from hr, foldl_stuck _ (fun _ => rfl)] at h; cases h
            | ok M1 =>
              rw [show next kids p d (number + 1) (.ok M) c = .ok M1 from hr] at h
              exact il M1 (fun b hb => hl b (List.mem_cons_of_mem _ hb)) h
        exact this _ _ (fun b hb => hk x b hb) h

theorem larger_lt {N : Fin n → Nat} {x : Fin n} : larger N x < n + 1 := by
  refine Nat.lt_succ_of_le (Nat.le_trans List.countP_le_length ?_)
  rw [List.length_finRange]; exact Nat.le_refl _

/-! ## Paths -/

theorem path_kid {w w' : World n (Cell β)} (h : w'.kid = w.kid) : ∀ {l : List (Fin n)} {x}, w.path x l → w'.path x l
  | [], _, _ => trivial
  | _ :: _, _, hp => ⟨h ▸ hp.1, path_kid h hp.2⟩

theorem Ordered.path {w : World n (Cell β)} (h : Ordered w) : ∀ {l : List (Fin n)} {x}, w.path x l → l ≠ [] → w.num x < w.num (dest x l)
  | [], _, _, hl => absurd rfl hl
  | [_], _, hp, _ => h _ _ hp.1
  | _ :: d :: l, _, hp, _ => Nat.lt_trans (h _ _ hp.1) (Ordered.path h (l := d :: l) hp.2 nofun)

theorem Ordered.below {w : World n (Cell β)} (h : Ordered w) {x y : Fin n} (hb : w.below x y) : w.num x ≤ w.num y := by
  obtain ⟨l, h1, h2⟩ := hb
  cases l with
  | nil => cases h2; exact Nat.le_refl _
  | cons c l => exact h2 ▸ Nat.le_of_lt (h.path h1 nofun)

/-! ## A run -/

variable {w₀ : World n (Cell β)} {es : List (Fin k × Event n (Cell β))}

theorem Edit.inv {N K} (h : Edit w₀ es N K) : (∀ a, (replay w₀ es).num a ≤ N a) ∧
    ∀ a b, K a b = true → ((replay w₀ es).kid a b = true ∧ N a = (replay w₀ es).num a) ∨ N a < N b ∨ ∃ m, N a < m ∧ Seen w₀ es b m := by
  induction h with
  | start => exact ⟨fun _ => Nat.le_refl _, fun a b h => .inl ⟨h, rfl⟩⟩
  | unlink _ hK ih => exact ⟨ih.1, fun a b h => ih.2 a b (hK a b h)⟩
  | @raise N K T kids parent depth number x M M' _ hT hr hs ih =>
    obtain ⟨hR, _⟩ := raise_ok hr
    have hg : ∀ a, N a ≤ if T a = true then M' a else N a := fun a => by
      split
      · rename_i h; rw [← (hT a h).1]; exact hR.grow a
      · exact Nat.le_refl _
    refine ⟨fun a => Nat.le_trans (ih.1 a) (hg a), fun a b hab => ?_⟩
    by_cases hc : (if T a = true then M' a else N a) = N a
    · dsimp only; rw [hc]
      exact (ih.2 a b hab).imp id (Or.imp (fun h => Nat.lt_of_lt_of_le h (hg b)) id)
    · have ha : T a = true := by
        cases e : T a with
        | true => rfl
        | false => rw [e] at hc; exact absurd rfl hc
      rw [ite_eq_left ha] at hc
      have h1 := hR.new a (by rw [(hT a ha).1]; exact hc) b ((hT a ha).2 b hab)
      dsimp only; rw [ite_eq_left ha]
      cases e : T b with
      | true => exact .inr (.inl (by simpa using h1))
      | false => exact .inr ((hs b e).elim (fun h => .inr ⟨_, h1, h⟩) fun h => .inl (by simpa [← h] using h1))
  | @link N K p c _ hc ih =>
    refine ⟨ih.1, fun a b hab => ?_⟩
    by_cases ha : a = p
    · subst ha
      by_cases hb : b = c
      · subst hb; exact .inr hc
      · rw [upd_same, upd_ne _ _ hb] at hab; exact ih.2 a b hab
    · rw [upd_ne _ _ ha] at hab; exact ih.2 a b hab

theorem AllCareful.tail {e} (h : AllCareful w₀ (e :: es)) : AllCareful w₀ es := by
  obtain ⟨_, e⟩ := e
  cases e with
  | commit tx => exact h.2
  | _ => exact h

theorem grow_one {e} (h : AllCareful w₀ (e :: es)) (a : Fin n) : (replay w₀ es).num a ≤ (replay w₀ (e :: es)).num a := by
  obtain ⟨_, e⟩ := e
  cases e with
  | commit tx => exact (Edit.inv h.1).1 a
  | _ => exact Nat.le_refl _

theorem grow {before : List (Fin k × Event n (Cell β))} (a : Fin n) : ∀ {after}, AllCareful w₀ (after ++ before) →
    (replay w₀ before).num a ≤ (replay w₀ (after ++ before)).num a
  | [], _ => Nat.le_refl _
  | _ :: _, h => Nat.le_trans (grow a h.tail) (grow_one h a)

theorem ordered (h0 : Ordered w₀) : ∀ {es : List (Fin k × Event n (Cell β))}, AllCareful w₀ es → Ordered (replay w₀ es)
  | [], _ => h0
  | (t, e) :: es, h => by
    have ih := ordered h0 h.tail
    have hg := grow_one h
    cases e with
    | commit tx =>
      intro p c hpc
      rcases (Edit.inv h.1).2 p c hpc with ⟨h1, h2⟩ | h1 | ⟨m, h1, after, before, rfl, h2⟩
      · exact h2 ▸ Nat.lt_of_lt_of_le (ih p c h1) (hg c)
      · exact h1
      · exact Nat.lt_of_lt_of_le h1 (Nat.le_trans h2 (Nat.le_trans (grow c h.tail) (hg c)))
    | _ => exact ih

/-! ## The code -/

theorem applyOps_append {n : Nat} {α : Type} {x : Fin n} : ∀ {l l' : List (Op n α)} {w : World n α}, applyOps x (l ++ l') w = applyOps x l' (applyOps x l w)
  | [], _, _ => rfl
  | _ :: l, _, _ => applyOps_append (l := l)
theorem ran_append {n : Nat} {α : Type} {x : Fin n} : ∀ {l l' : List (Op n α)} {w : World n α}, Ran x (l ++ l') w → Ran x l w ∧ Ran x l' (applyOps x l w)
  | [], _, _, h => ⟨trivial, h⟩
  | _ :: l, _, _, h => ⟨⟨h.1, (ran_append (l := l) h.2).1⟩, (ran_append (l := l) h.2).2⟩

theorem start_num {w : World n (Cell β)} {x} {g : (Fin n → Option (Cell β)) → Fin n → β} : (w.start x (startCode g)).num = w.num := by
  funext a
  unfold World.start World.num
  dsimp only; split
  · rename_i h; show Option.getD (Option.map _ (w.view x a)) 0 = _
    unfold World.view; rw [ite_eq_left h]; rfl
  · rfl

/-- One write, if the code does not throw. -/
theorem write_num {w : World n (Cell β)} {x path S} {g : Own n β → Option (Fin n → Cell β)} {v} (h : g (w.reads S) = some v) :
    ((Op.apply x ⟨path, .write S g⟩ w).num = fun a => if S a = true then (v a).num else w.num a) ∧ (Op.apply x ⟨path, .write S g⟩ w).kid = w.kid := by
  simp only [Op.apply, h]
  refine ⟨funext fun a => ?_, trivial⟩
  unfold World.num; dsimp only; split <;> rfl

theorem reads_none {w : World n (Cell β)} {S : Fin n → Bool} {a} (h : S a = false) : w.reads S a = none := by unfold World.reads; rw [h]; rfl
theorem reads_some {w : World n (Cell β)} {S : Fin n → Bool} {a} (h : S a = true) : w.reads S a = some (w.val a, w.kid a) := by unfold World.reads; rw [h]; rfl

theorem raiseCode_ok {live : Fin n → Nat} {p y : Fin n} {number d} {r : Own n β} {v} (h : raiseCode live p number y d r = some v) :
    ∃ N, raise r.kids p (n + 1) number y (r.num live) = .ok N ∧ (∀ a, r a = none → N a = live a) ∧ ∀ a, (v a).num = N a := by
  unfold raiseCode at h
  split at h
  · rename_i N h1
    split at h
    · rename_i h2; cases h; exact ⟨N, h1, fun a ha => h2 a (by rw [ha]; rfl), fun _ => rfl⟩
    · cases h
  · cases h

/-- What `raiseCode` writes, in terms of `Edit`. -/
theorem edit_raise {w : World n (Cell β)} (hE : Edit w₀ es w.num w.kid) {live : Fin n → Nat} {S x path}
    (hs : ∀ a, S a = false → Seen w₀ es a (live a) ∨ live a = w.num a) {g : Own n β → Option (Fin n → Cell β)} {v} (hv : g (w.reads S) = some v)
    {p y number d} (h : raiseCode live p number y d (w.reads S) = some v) :
    let w' := Op.apply x ⟨path, .write S g⟩ w
    Edit w₀ es w'.num w'.kid ∧ (S p = true → w'.num p = w.num p) ∧ (number < w'.num y ∨ ∃ m, number < m ∧ Seen w₀ es y m) := by
  obtain ⟨N, h1, h2, h3⟩ := raiseCode_ok h
  obtain ⟨h4, h5⟩ := write_num (x := x) (path := path) hv
  obtain ⟨hR, h6⟩ := raise_ok h1
  have hout : ∀ a, S a = false → Seen w₀ es a (N a) ∨ N a = w.num a := fun a ha => by rw [h2 a (reads_none ha)]; exact hs a ha
  have hnum : ∀ a, S a = true → Own.num (w.reads S) live a = w.num a := fun a ha => by unfold Own.num; rw [reads_some ha]; rfl
  have h4 : (Op.apply x ⟨path, .write S g⟩ w).num = fun a => if S a = true then N a else w.num a := h4.trans (funext fun a => by rw [h3])
  dsimp only
  rw [h4, h5]
  refine ⟨.raise S hE (fun a ha => ⟨hnum a ha, fun b hb => ?_⟩) h1 hout, fun hp => ?_, ?_⟩
  · unfold Own.kids; rw [reads_some ha]; exact List.mem_filter.mpr ⟨List.mem_finRange b, hb⟩
  · dsimp only; rw [ite_eq_left hp, hR.parent, hnum p hp]
  · cases hy : S y with
    | true => exact .inl (by dsimp only; rw [hy]; exact h6)
    | false => exact (hout y hy).elim (fun h => .inr ⟨_, h6, h⟩) fun h => .inl (by dsimp only; rw [hy, ← h]; exact h6)

theorem call_edit {c : Call n β} {x : Fin n} {w : World n (Cell β)} (hE : Edit w₀ es w.num w.kid) (hr : Ran x (c.ops x) w)
    (hs : ∀ a m, c.saw a = some m → Seen w₀ es a m ∨ m = w.num a) :
    Edit w₀ es (applyOps x (c.ops x) w).num (applyOps x (c.ops x) w).kid := by
  cases c with
  | set S g =>
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (hr.1 _ _ rfl)
    obtain ⟨h1, h2⟩ := write_num (x := x) (path := []) hv
    show Edit w₀ es (Op.apply x _ w).num (Op.apply x _ w).kid
    rw [h1, h2]
    rw [show (fun a => if S a = true then (v a).num else w.num a) = w.num from funext fun a => ?_]
    · exact hE
    · split
      · rename_i ha
        obtain ⟨u, _, rfl⟩ := Option.map_eq_some_iff.mp hv
        show Own.num (w.reads S) (fun _ => 0) a = _
        unfold Own.num; rw [reads_some ha]; rfl
      · rfl
  | swap path => exact hE
  | release path c =>
    refine .unlink hE fun a b h => ?_
    have h : upd w.kid (dest x path) (upd (w.kid (dest x path)) c false) a b = true := h
    by_cases e : a = dest x path
    · subst e; rw [upd_same] at h
      by_cases e : b = c
      · subst e; rw [upd_same] at h; cases h
      · rwa [upd_ne _ _ e] at h
    · rwa [upd_ne _ _ e] at h
  | insert path c online S live =>
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (hr.1 _ _ rfl)
    have h := hv
    unfold insertCode at h
    split at h
    · rename_i q K hq
      have hp : S (dest x path) = true := by
        cases e : S (dest x path) with
        | true => rfl
        | false => rw [reads_none e] at hq; cases hq
      rw [reads_some hp] at hq
      obtain ⟨h1, h2, h3⟩ := edit_raise (x := x) (path := path) hE (fun a ha => hs a _ (by show (if S a then _ else _) = _; rw [ha]; rfl)) hv h
      have hq : q.num = w.num (dest x path) := by cases hq; rfl
      rw [hq, ← h2 hp] at h3
      have := Edit.link h1 h3
      cases online <;> exact this
    · cases h
  | raise p number S live | tried y p number S live =>
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (hr.1 _ _ rfl)
    have h := hv
    unfold insideCode at h
    split at h
    · exact (edit_raise (x := x) (path := []) hE (fun a ha => hs a _ (by show (if S a then _ else _) = _; rw [ha]; rfl)) hv h).1
    · cases h

theorem calls_edit {x : Fin n} : ∀ {cs : List (Call n β)} {w : World n (Cell β)}, Edit w₀ es w.num w.kid → Ran x (cs.flatMap (Call.ops x)) w →
    Saw w₀ es x cs w → Edit w₀ es (applyOps x (cs.flatMap (Call.ops x)) w).num (applyOps x (cs.flatMap (Call.ops x)) w).kid
  | [], _, hE, _, _ => hE
  | c :: cs, w, hE, hr, hs => by
    rw [List.flatMap_cons] at hr ⊢
    rw [applyOps_append]
    obtain ⟨h1, h2⟩ := ran_append hr
    exact calls_edit (call_edit hE h1 hs.1) h2 hs.2

end KameNum
