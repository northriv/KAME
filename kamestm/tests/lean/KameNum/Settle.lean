import KameNum.Nested
import KameNum.Again
import KameLive.Family
import KameLive.Theorems
/-!
Proof, for theorem 80.  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameNum
open KameDag KameLive

variable {n k : Nat} {β : Type}

/-! ## What a transaction inside does to the world -/

theorem raiseCode_val {live : Fin n → Nat} {p y : Fin n} {number d} {r : Own n β} {v} (h : raiseCode live p number y d r = some v) :
    ∀ a s, r a = some s → (v a).val = s.1.val := by
  unfold raiseCode at h
  split at h
  · split at h
    · cases h; intro a s hs; dsimp only; rw [hs]
    · cases h
  · cases h

theorem raise_effect {w : World n (Cell β)} {z p number S live} {g : (Fin n → Option (Cell β)) → Fin n → β} (hg : ∀ view a s, view a = some s → g view a = s.val)
    (hr : Ran z ((Call.raise p number S live).ops z) (w.start z (startCode g))) :
    let w' := w.apply (.tree z (startCode g) ((Call.raise p number S live).ops z))
    w'.kid = w.kid ∧ (∀ a, (w'.val a).val = (w.val a).val) ∧ number < w'.num z ∧
      ∀ a, w'.num a = w.num a ∨ (w.num a ≤ w'.num a ∧ w'.num a ≤ number + (n + 1) ∧ w.below z a) := by
  let w0 := w.start z (startCode g)
  have e1 : w0.num = w.num := start_num
  have e2 : w0.kid = w.kid := rfl
  have e3 : ∀ a, (w0.val a).val = (w.val a).val := fun a => by
    show (World.val (w.start z (startCode g)) a).val = _
    unfold World.start; dsimp only; split
    · rename_i h; show g (w.view z) a = _
      exact hg _ _ _ (by unfold World.view; rw [ite_eq_left h])
    · rfl
  obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp (hr.1 _ _ rfl)
  obtain ⟨h1, h2⟩ := write_num (x := z) (path := []) hu
  have hc := hu
  unfold insideCode at hc
  split at hc
  · rename_i q L hq
    have hz : S z = true := by
      cases e : S z with
      | true => rfl
      | false => rw [reads_none e] at hq; cases hq
    obtain ⟨N, h3, _, h5⟩ := raiseCode_ok hc
    have hn : ∀ a, S a = true → Own.num (w0.reads S) live a = w.num a := fun a ha => by unfold Own.num; rw [reads_some ha]; exact congrFun e1 a
    have hk : ∀ a b, b ∈ Own.kids (w0.reads S) a → w.kid a b = true := fun a b hb => by
      unfold Own.kids at hb
      cases ha : S a with
      | true => rw [reads_some ha] at hb; exact (List.mem_filter.mp hb).2
      | false => rw [reads_none ha] at hb; cases hb
    have hw : ∀ a, (w.apply (.tree z (startCode g) ((Call.raise p number S live).ops z))).num a = if S a = true then N a else w.num a := fun a => by
      refine (congrFun h1 a).trans ?_
      show (if S a = true then (u a).num else w0.num a) = _
      rw [h5]; split
      · rfl
      · exact congrFun e1 a
    refine ⟨h2.trans e2, fun a => ?_, ?_, fun a => ?_⟩
    · refine Eq.trans ?_ (e3 a)
      have e4 : (Op.apply z ⟨[], .write S (insideCode live p number z)⟩ w0).val a = if S a = true then u a else w0.val a := by
        have hu0 : insideCode live p number z (w0.reads S) = some u := hu
        simp only [Op.apply, hu0]
      show ((Op.apply z ⟨[], .write S (insideCode live p number z)⟩ w0).val a).val = _
      rw [e4]
      by_cases ha : S a = true
      · rw [ite_eq_left ha]; exact raiseCode_val hc a _ (reads_some ha)
      · rw [ite_eq_right ha]
    · rw [hw, ite_eq_left hz]; exact (raise_ok h3).2
    · rw [hw]; split
      · rename_i ha
        rw [← hn a ha]
        exact (raise_by hk h3 a).imp id fun h => ⟨(raise_ok h3).1.grow a, h⟩
      · exact .inl rfl
  · cases hc

/-! ## The numbers in the packets of `t` -/

/-- The numbers and the lists in the packets of `t`, for the nodes in `T`.  `L` is a world with all the links there can be. -/
def Bound (T : Fin n → Prop) (V₀ L : World n (Cell β)) (c : Nat) (V : World n (Cell β)) : Prop :=
  ∀ a, T a → (∀ b, V.kid a b = true → L.kid a b = true) ∧ ∃ b, T b ∧ V.num a ≤ V₀.num b + c ∧ L.below b a

theorem below_refl {w : World n (Cell β)} {a : Fin n} : w.below a a := ⟨[], trivial, rfl⟩

theorem Bound.call {T : Fin n → Prop} {V₀ L V : World n (Cell β)} {c x} (h : Bound T V₀ L c V) {e : Call n β}
    (hS : match e with | .insert _ _ _ S _ => ∀ a, S a = true → T a | .raise .. | .tried .. => False | _ => True)
    (hp : ∀ a b, e.pair x = some (a, b) → L.kid a b = true) : Bound T V₀ L (c + (n + 1)) (applyOps x (e.ops x) V) := by
  have mono : ∀ {V' : World n (Cell β)}, (∀ a, T a → V'.num a = V.num a) → (∀ a b, T a → V'.kid a b = true → L.kid a b = true) → Bound T V₀ L (c + (n + 1)) V' := fun h1 h2 a ha => by
    obtain ⟨_, b, h4, h5, h6⟩ := h a ha
    exact ⟨fun b => h2 a b ha, b, h4, by rw [h1 a ha]; omega, h6⟩
  cases e with
  | set S g =>
    show Bound _ _ _ _ (Op.apply x _ V)
    cases hv : setCode g (V.reads S) with
    | none => simp only [Op.apply, hv]; exact mono (fun _ _ => rfl) fun a b ha => (h a ha).1 b
    | some u =>
      obtain ⟨h1, h2⟩ := write_num (x := x) (path := []) hv
      refine mono (fun a _ => ?_) fun a b ha hb => (h a ha).1 b (by rw [← h2]; exact hb)
      rw [h1]; dsimp only; split
      · rename_i ha
        obtain ⟨u, _, rfl⟩ := Option.map_eq_some_iff.mp hv
        show Own.num (V.reads S) (fun _ => 0) a = _
        unfold Own.num; rw [reads_some ha]; rfl
      · rfl
  | swap path => exact mono (fun _ _ => rfl) fun a b ha => (h a ha).1 b
  | release path d =>
    refine mono (fun _ _ => rfl) fun a b ha hb => (h a ha).1 b ?_
    have hb : upd V.kid (dest x path) (upd (V.kid (dest x path)) d false) a b = true := hb
    by_cases e : a = dest x path
    · subst e; rw [upd_same] at hb
      by_cases e : b = d
      · subst e; rw [upd_same] at hb; cases hb
      · rwa [upd_ne _ _ e] at hb
    · rwa [upd_ne _ _ e] at hb
  | raise | tried => exact hS.elim
  | insert path d online S live =>
    have hd : L.kid (dest x path) d = true := hp _ _ rfl
    -- the list, with `d` on it
    have link : ∀ {V' : World n (Cell β)}, Bound T V₀ L (c + (n + 1)) V' →
        Bound T V₀ L (c + (n + 1)) (Op.apply x ⟨path, if online then .online d else .insert d⟩ V') := fun {V'} h' a ha => by
      have e1 : Op.apply x ⟨path, if online then .online d else .insert d⟩ V' = { V' with kid := upd V'.kid (dest x path) (upd (V'.kid (dest x path)) d true) } := by
        cases online <;> rfl
      rw [e1]
      obtain ⟨h4, h5⟩ := h' a ha
      refine ⟨fun b hb => ?_, h5⟩
      dsimp only at hb
      by_cases e : a = dest x path
      · subst e; rw [upd_same] at hb
        by_cases e : b = d
        · subst e; exact hd
        · rw [upd_ne _ _ e] at hb; exact h4 b hb
      · rw [upd_ne _ _ e] at hb; exact h4 b hb
    show Bound _ _ _ _ (Op.apply x _ (Op.apply x _ V))
    refine link ?_
    cases hv : insertCode live (dest x path) d (V.reads S) with
    | none => simp only [Op.apply, hv]; exact mono (fun _ _ => rfl) fun a b ha => (h a ha).1 b
    | some u =>
      obtain ⟨h1, h2⟩ := write_num (x := x) (path := path) hv
      have hc := hv
      unfold insertCode at hc
      split at hc
      · rename_i q K hq
        have hS' : S (dest x path) = true := by
          cases e : S (dest x path) with
          | true => rfl
          | false => rw [reads_none e] at hq; cases hq
        rw [reads_some hS'] at hq
        have hq : q.num = V.num (dest x path) := by cases hq; rfl
        obtain ⟨N, h3, _, h5⟩ := raiseCode_ok hc
        have hk : ∀ a b, b ∈ Own.kids (V.reads S) a → L.kid a b = true := fun a b hb => by
          unfold Own.kids at hb
          cases ha : S a with
          | true => rw [reads_some ha] at hb; exact (h a (hS a ha)).1 b (List.mem_filter.mp hb).2
          | false => rw [reads_none ha] at hb; cases hb
        intro a ha
        refine ⟨fun b hb => (h a ha).1 b (by rw [← h2]; exact hb), ?_⟩
        obtain ⟨_, b, h6, h7, h8⟩ := h a ha
        rw [h1]; dsimp only; split
        · rename_i hSa
          rw [h5]
          rcases raise_by hk h3 a with h9 | ⟨h9, h10⟩
          · refine ⟨b, h6, ?_, h8⟩
            rw [h9]; unfold Own.num; rw [reads_some hSa]
            show V.num a ≤ _; omega
          · obtain ⟨_, b', h11, h12, h13⟩ := h _ (hS _ hS')
            exact ⟨b', h11, by omega, below_trans h13 (below_cons hd h10)⟩
        · exact ⟨b, h6, by omega, h8⟩
      · cases hc

theorem Bound.calls {T : Fin n → Prop} {V₀ L : World n (Cell β)} {x} : ∀ {cs : List (Call n β)} {V c}, Bound T V₀ L c V →
    (∀ e ∈ cs, match e with | .insert _ _ _ S _ => ∀ a, S a = true → T a | .raise .. | .tried .. => False | _ => True) →
    (∀ a b, some (a, b) ∈ cs.map (Call.pair x) → L.kid a b = true) → Bound T V₀ L (c + cs.length * (n + 1)) (applyOps x (cs.flatMap (Call.ops x)) V)
  | [], V, c, h, _, _ => by rw [List.length_nil, Nat.zero_mul]; exact h
  | e :: cs, V, c, h, h1, h2 => by
    rw [List.flatMap_cons, applyOps_append, List.length_cons, Nat.succ_mul, show c + (cs.length * (n + 1) + (n + 1)) = c + (n + 1) + cs.length * (n + 1) by omega]
    exact Bound.calls (h.call (h1 e List.mem_cons_self) fun a b hab => h2 a b (by rw [List.map_cons, hab]; exact List.mem_cons_self))
      (fun e he => h1 e (List.mem_cons_of_mem _ he)) fun a b hab => h2 a b (by rw [List.map_cons]; exact List.mem_cons_of_mem _ hab)

theorem Way.ends {T : Fin n → Prop} {V L : World n (Cell β)} {p c : Fin n} (hV : ∀ a, T a → ∀ b, V.kid a b = true → L.kid a b = true) (hp : L.kid p c = true) {d q z}
    (h : Way V T p c d q z) : L.below p q ∧ L.kid q z = true := by
  induction h with
  | first _ => exact ⟨below_refl, hp⟩
  | next _ h1 h2 ih => exact ⟨below_trans ih.1 (below_cons ih.2 below_refl), hV _ h1 _ h2⟩

/-- Where `leadsBackTo()` has been, there is no way out. -/
theorem below_closed {L : World n (Cell β)} {R : Fin n → Prop} (h : ∀ a b, R a → L.kid a b = true → R b) {a b : Fin n} (ha : R a) (hb : L.below a b) : R b := by
  obtain ⟨l, h1, rfl⟩ := hb
  induction l generalizing a with
  | nil => exact ha
  | cons c l ih => exact ih (h _ _ ha h1.1) h1.2

/-! ## In a run -/

section
variable [DecidableEq β] {v : Fin n → Cell β} {K : Fin n → Fin n → Bool} {H : History k v K} {ord : Fin n → List (Fin n)} {t u : Fin k} {G : Fin k → Prop}
  {x : Fin n} {code : Closure n β} {i0 T : Nat}

/-- Whoever is `idle` at first and is not later, has started a transaction since. -/
theorem started {B : Nat} (h : ((H.r B).th u).pc = .idle) : ∀ {i}, B ≤ i → ((H.r i).th u).pc ≠ .idle → ∃ s tx, B ≤ s ∧ s < i ∧ H.who s = u ∧ H.ev s = .start tx := by
  intro i hi
  induction hi with
  | refl => exact fun h' => absurd h h'
  | @step i hi ih =>
    rw [Nat.succ_eq_add_one]
    intro h'
    by_cases hp : ((H.r i).th u).pc = .idle
    · by_cases hw : H.who i = u
      · obtain ⟨m', h1⟩ := hist_mine hw
        rw [hp] at h1
        cases hc : H.ch i <;> rw [hc] at h1 <;> simp only [KameDag.step, reduceCtorEq] at h1
        obtain ⟨_, _, h2⟩ := (by simpa using h1 : _ ∧ _ ∧ _)
        exact ⟨i, _, hi, by omega, hw, h2.symm⟩
      · exact absurd (by rw [hist_stay hw]; exact hp) h'
    · obtain ⟨s, tx, h1, h2, h3⟩ := ih hp; exact ⟨s, tx, h1, by omega, h3⟩

/-- A try at step `i` has begun after any step before `i` at which the thread was `idle`. -/
theorem InTry.after {B b i : Nat} (h : InTry H t b i) (h0 : ((H.r B).th t).pc = .idle) (hi : B ≤ i) : B ≤ b :=
  Nat.le_of_not_lt fun h5 => h.2.2 B h5 hi h0

/-- The try that a thread is in. -/
theorem last_idle {B i : Nat} (h0 : ((H.r B).th t).pc = .idle) (hi : B ≤ i) (h : ((H.r i).th t).pc ≠ .idle) : ∃ b, B ≤ b ∧ InTry H t b i := by
  induction hi with
  | refl => exact absurd h0 h
  | @step i hi ih =>
    rw [Nat.succ_eq_add_one] at h ⊢
    by_cases h1 : ((H.r i).th t).pc = .idle
    · exact ⟨i, hi, by omega, h1, fun m h2 h3 => by rw [show m = i + 1 by omega]; exact h⟩
    · obtain ⟨b, h2, h3, h4, h5⟩ := ih h1
      refine ⟨b, h2, by omega, h4, fun m h6 h7 => ?_⟩
      by_cases h8 : m ≤ i
      · exact h5 m h6 h8
      · rw [show m = i + 1 by omega]; exact h

/-- Whatever `Reads` says is the world of the run in which only the family goes on. -/
theorem reads_world {F : Fin k → Prop} {S : Fin n → Prop} (R : FamRun H F S T)
    (hS : ∀ i, T ≤ i → F (H.who i) → ∀ a, Touches ord ((H.r i).th (H.who i)).pc (H.ch i) a → S a)
    {B i : Nat} (hB : T ≤ B) (hF : F u) (h0 : ((H.r B).th u).pc = .idle) {a s} (h : Reads H u i a s) :
    B ≤ i → (∀ m, B ≤ m → m ≤ i → (R.W m).kid = (R.W i).kid) → ∃ m, B ≤ m ∧ m ≤ i ∧ s = ((R.W m).val a, (R.W m).kid a) := by
  have snap : ∀ {j tx q}, B ≤ j → H.who j = u → H.ev j = .snapshot tx q → ∃ m, B ≤ m ∧ m ≤ j ∧ Shows (R.W m) tx q := fun {j tx q} hj hw he => by
    obtain ⟨m', h1⟩ := hist_mine (H := H) (i := j) rfl
    have h2 : ((H.r j).th (H.who j)).pc ≠ .idle := fun h2 => by
      rw [he] at h1; have h3 := (snapshot_from h1).1; rw [h2] at h3; cases h3
    obtain ⟨b, tx', h3, h4, h5, h6⟩ := started (by rw [hw]; exact h0) hj h2
    obtain ⟨m, h7, h8, h9⟩ := R.shows (by omega) (by rw [hw]; exact hF) h5 h6 h4 he
    exact ⟨m, by omega, h8, h9⟩
  induction h with
  | single hw he =>
    intro hi _
    obtain ⟨m, h1, h2, h3⟩ := snap hi hw he
    exact ⟨m, h1, h2, Prod.ext h3.1 h3.2⟩
  | tree hw he h1 h2 =>
    intro hi _
    obtain ⟨m, h4, h5, h6⟩ := snap hi hw he
    refine ⟨m, h4, h5, Prod.ext ?_ (h6.2 _ _ h2)⟩
    rw [h6.1] at h1; unfold World.view at h1; split at h1
    · exact (Option.some.inj h1).symm
    · cases h1
  | @own i tx j w q l r hw h1 h2 h3 h4 =>
    intro hi _
    subst hw
    obtain ⟨h6, h7⟩ := R.attached hS (by omega) hF h1 h2 (.inl h3) h4
    exact ⟨i, hi, Nat.le_refl _, Prod.ext h6 h7⟩
  | @kept i tx j w q l r b m s hw h1 h2 h3 h4 h5 h6 h7 _ h8 ih =>
    intro hi hk
    have h9 := h5.after h0 hi
    have h10 := h6.1
    obtain ⟨m', h11, h12, rfl⟩ := ih (by omega) fun m1 h13 h14 => (hk m1 h13 (by omega)).trans (hk m (by omega) (by omega)).symm
    subst hw
    obtain ⟨h13, h14⟩ := R.attached hS (by omega) hF h1 h2 (.inr ⟨h3, by rw [← hk m' h11 (by omega)]; exact h8⟩) h4
    exact ⟨i, hi, Nat.le_refl _, Prod.ext h13 h14⟩

/-- All worlds from `T` on have the payloads and the lists of that at `T`. -/
def Alike (w w' : World n (Cell β)) : Prop := w'.kid = w.kid ∧ ∀ a, (w'.val a).val = (w.val a).val

theorem Alike.refl {w : World n (Cell β)} : Alike w w := ⟨rfl, fun _ => rfl⟩
theorem Alike.trans {w w' w'' : World n (Cell β)} (h : Alike w w') (h' : Alike w' w'') : Alike w w'' := ⟨h'.1.trans h.1, fun a => (h'.2 a).trans (h.2 a)⟩
theorem Alike.eq {w w' : World n (Cell β)} (h : Alike w w') (hn : w'.num = w.num) : w' = w := by
  obtain ⟨val, kid⟩ := w; obtain ⟨val', kid'⟩ := w'
  obtain ⟨h1, h2⟩ := h
  obtain rfl : kid' = kid := h1
  congr
  funext a
  have h3 := h2 a
  have h4 : (val' a).num = (val a).num := congrFun hn a
  revert h3 h4
  dsimp only
  cases val' a; cases val a
  intro h3 h4; cases h3; cases h4; rfl
theorem Alike.view {w w' : World n (Cell β)} (h : Alike w w') (x a : Fin n) : (w'.view x a).map Cell.val = (w.view x a).map Cell.val := by
  have e : w'.below x a ↔ w.below x a := ⟨fun ⟨l, h1, h2⟩ => ⟨l, path_kid h.1.symm h1, h2⟩, fun ⟨l, h1, h2⟩ => ⟨l, path_kid h.1 h1, h2⟩⟩
  unfold World.view
  by_cases hb : w.below x a
  · rw [ite_eq_left hb, ite_eq_left (e.mpr hb)]; exact congrArg some (h.2 a)
  · rw [ite_eq_right hb, ite_eq_right fun h => hb (e.mp h)]

/-- The lists that a `Snapshot` of `x` shows. -/
def listsOf (w : World n (Cell β)) (x d c : Fin n) : Prop := w.below x d ∧ w.kid d c = true
theorem Alike.lists {w w' : World n (Cell β)} (h : Alike w w') (x : Fin n) : listsOf w' x = listsOf w x := by
  funext d c
  exact propext ⟨fun ⟨⟨l, h1, h2⟩, h3⟩ => ⟨⟨l, path_kid h.1.symm h1, h2⟩, h.1 ▸ h3⟩, fun ⟨⟨l, h1, h2⟩, h3⟩ => ⟨⟨l, path_kid h.1 h1, h2⟩, h.1 ▸ h3⟩⟩
theorem shows_lists {w : World n (Cell β)} {f ops} {q : Packet n (Cell β)} (h : Shows w (.tree x f ops) q) : q.lists x = listsOf w x := by
  have key : ∀ d, w.below x d ↔ (q.view x d).isSome := fun d => by
    rw [h.1]; unfold World.view; split <;> simp [*]
  funext d c
  refine propext ⟨fun ⟨path, r, h1, h2, h3⟩ => ⟨(key d).mpr (h2 ▸ find_isSome h1), ?_⟩, fun ⟨h1, h2⟩ => ?_⟩
  · rw [← h2, ← h.2 _ _ h1]; exact h3
  · obtain ⟨u, h3⟩ := Option.isSome_iff_exists.mp ((key d).mp h1)
    obtain ⟨l, r, h4, h5, _⟩ := find_some q x h3
    exact ⟨l, r, h4, h5, by rw [h.2 _ _ h4, h5]; exact h2⟩

/-- `t` moves some day while it is `idle`, if it is `idle` again and again. -/
theorem idle_moves (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t) (h : ∀ B, ∃ i, B ≤ i ∧ ((H.r i).th t).pc = .idle) (B : Nat) :
    ∃ i, B ≤ i ∧ H.who i = t ∧ ((H.r i).th t).pc = .idle := by
  have waits : ∀ d i, ((H.r i).th t).pc = .idle → H.who (i + d) = t → ∃ j, i ≤ j ∧ H.who j = t ∧ ((H.r j).th t).pc = .idle := fun d => by
    induction d with
    | zero => exact fun i h h' => ⟨i, Nat.le_refl _, h', h⟩
    | succ d ih =>
      intro i h h'
      by_cases hw : H.who i = t
      · exact ⟨i, Nat.le_refl _, hw, h⟩
      · obtain ⟨j, h3, h4⟩ := ih (i + 1) (by rw [hist_stay hw]; exact h) (by rw [show i + 1 + d = i + (d + 1) by omega]; exact h')
        exact ⟨j, by omega, h4⟩
  obtain ⟨i, h1, h2⟩ := h B
  obtain ⟨j, h3, h4⟩ := often i
  obtain ⟨m, h5, h6⟩ := waits (j - i) i h2 (by rw [show i + (j - i) = j by omega]; exact h4)
  exact ⟨m, by omega, h6⟩

/-- When the transactions inside have stopped writing, theorem 74 is about `t` alone. -/
theorem alone_ends {c : Code n (Cell β)} {B : Nat} (hB : i0 ≤ B) (hr : H.Runs ord t c B) (often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t)
    (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hs : H.Sane t i0) (hord : ∀ a c, c ∈ ord a) (never : ¬ H.Done t i0)
    (hw : ∀ i, B ≤ i → G (H.who i) → ∀ a, ¬ Writes H i a) :
    ∃ a, (∀ i, ∃ j, i ≤ j ∧ Fam t G (H.who j) ∧ Touches ord ((H.r j).th (H.who j)).pc (H.ch j) a) ∧ ∀ i, ∃ j, i ≤ j ∧ ¬ Fam t G (H.who j) ∧ Writes H j a := by
  obtain ⟨a, h1, h2⟩ := looks_or_fought hr often hac (fun i j tx h => hs i j tx (by omega)) hord fun ⟨i, tx, h, h'⟩ => never ⟨i, tx, by omega, h'⟩
  refine ⟨a, fun i => ?_, fun i => ?_⟩
  · obtain ⟨j, h3, h4, h5⟩ := h1 i; subst h4; exact ⟨j, h3, .inl rfl, .inl h5⟩
  · obtain ⟨j, h3, h4, h5⟩ := h2 (max i B)
    exact ⟨j, by omega, fun h => h.elim h4 fun h => hw j (by omega) h a h5, h5⟩

/-- The lists at `T`, and the first `o + 1` pairs of a try. -/
def withPairs (w : World n (Cell β)) (plan : List (Option (Fin n × Fin n))) (o : Nat) : World n (Cell β) :=
  ⟨w.val, fun a b => w.kid a b || decide (some (a, b) ∈ plan.take (o + 1))⟩

/-- A commit of a transaction inside, in the run in which only the family goes on. -/
theorem raises_rise {S : Fin n → Prop} (R : FamRun H (Fam t G) S T) (hS : ∀ i, T ≤ i → Fam t G (H.who i) → ∀ a, Touches ord ((H.r i).th (H.who i)).pc (H.ch i) a → S a)
    {plan : List (Option (Fin n × Fin n))} {cs : List (Call n β)} (hcs : cs.map (Call.pair x) = plan) {b i tx'} (hb : T ≤ b) (hF : G (H.who i)) (hbi : b < i)
    (idle : ∀ u, Fam t G u → ((H.r b).th u).pc = .idle)
    (he : H.ev i = .commit tx') (h : Raises H t G x cs b i tx') (alike : ∀ m, T ≤ m → m ≤ i → Alike (R.W T) (R.W m)) :
    ∃ o q z number, o < plan.length ∧
      (∀ a, (R.W (i + 1)).num a = (R.W i).num a ∨ ((R.W i).num a ≤ (R.W (i + 1)).num a ∧ (R.W (i + 1)).num a ≤ number + (n + 1) ∧ (withPairs (R.W T) plan o).below z a)) ∧
      (∃ m a, T ≤ m ∧ m ≤ i ∧ number ≤ (R.W m).num a + (plan.length + 1) * (n + 1) ∧ (withPairs (R.W T) plan o).below a q) ∧
      (withPairs (R.W T) plan o).kid q z = true ∧ ¬ (withPairs (R.W T) plan o).below z q ∧
      number < (R.W (i + 1)).num z ∧ ∃ m, b ≤ m ∧ m ≤ i ∧ (R.W m).num z ≤ number := by
  obtain ⟨o, path, c, online, S', live, h1, T', V₀, h2, h3, V, p, rfl, rfl, d, q, z, number, h4, h5, rfl, ⟨u1, s1, h6, h7, h10⟩, ⟨Rs, h11, h12, h13⟩, S2, live', g, rfl, h14⟩ := h
  obtain ⟨ho, h1⟩ := List.getElem?_eq_some_iff.mp h1
  let L := withPairs (R.W T) plan o
  have hL : ∀ a b, (R.W T).kid a b = true → L.kid a b = true := fun a b h => by show (_ || _) = true; rw [h]; rfl
  have hL' : ∀ a b, some (a, b) ∈ plan.take (o + 1) → L.kid a b = true := fun a b h => by show (_ || decide _) = true; rw [decide_eq_true h, Bool.or_true]
  have hk : ∀ m, T ≤ m → m ≤ i → (R.W m).kid = (R.W T).kid := fun m h1 h2 => (alike m h1 h2).1
  -- what the family has seen
  have seen : ∀ {u a s}, Fam t G u → Got H t b i u a s → ∃ m, b ≤ m ∧ m ≤ i ∧ s = ((R.W m).val a, (R.W m).kid a) := fun {u a s} e1 ⟨m, e2, e3, e4⟩ => by
    obtain ⟨m', e5, e6, e7⟩ := reads_world R hS hb e1 (idle u e1) e4 (Nat.le_of_lt e2.1) fun m1 e5 e6 => (hk m1 (by omega) (by omega)).trans (hk m (by have := e2.1; omega) (by omega)).symm
    exact ⟨m', e5, by omega, e7⟩
  -- the packets of `t`
  have h15 : ∀ a, T' a → (∀ b, V₀.kid a b = true → L.kid a b = true) ∧ ∃ m, T ≤ m ∧ m ≤ i ∧ V₀.num a = (R.W m).num a := fun a ha => by
    obtain ⟨s, e3, e4, e5⟩ := h2 a ha
    obtain ⟨m', e6, e7, rfl⟩ := seen (.inl rfl) e3
    exact ⟨fun b hb => hL a b (by rw [← e5] at hb; rw [← hk m' (by omega) e7]; exact hb), m', by omega, e7, e4.symm⟩
  have hb0 : Bound T' V₀ L 0 V₀ := fun a ha => ⟨(h15 a ha).1, a, ha, Nat.le_refl _, below_refl⟩
  have hbd := hb0.calls (cs := cs.take o) (x := x) h3 fun a b hab => hL' a b (by
    rw [← hcs, ← List.map_take]
    rw [List.take_add_one, List.map_append]; exact List.mem_append_left _ hab)
  have hpc : L.kid (dest x path) c = true := hL' _ _ (by
    rw [← hcs, ← List.map_take, List.take_add_one, List.getElem?_eq_getElem ho, h1]
    rw [List.map_append]; exact List.mem_append_right _ (List.mem_singleton.mpr rfl))
  obtain ⟨e1, e2⟩ := h4.ends (fun a ha => (hbd a ha).1) hpc
  have hp : T' (dest x path) := by clear h5 h7 h10 h11 h12 h14 he e1 e2; induction h4 with | first h => exact h | next _ _ _ ih => exact ih
  obtain ⟨_, a, e3, e4, e5⟩ := hbd _ hp
  have hlen : (cs.take o).length = o := by rw [List.length_take]; omega
  have hpl : cs.length = plan.length := by rw [← hcs, List.length_map]
  rw [hlen] at e4
  obtain ⟨m, e6, e7, e8⟩ := (h15 a e3).2
  obtain ⟨_, _, f3, f4⟩ := raise_effect h14 (R.ran (by omega) (.inr hF) he)
  rw [← R.commit (by omega) (.inr hF) he] at f3 f4
  have hLi : ∀ a b, (R.W i).kid a b = true → L.kid a b = true := fun a b h => hL a b (by rw [← hk i (by omega) (Nat.le_refl _)]; exact h)
  refine ⟨o, q, z, _, by omega, fun a => (f4 a).imp id fun ⟨g1, g2, g3⟩ => ⟨g1, g2, below_mono hLi g3⟩, ⟨m, a, e6, e7, ?_, below_trans e5 e1⟩, e2, fun h => h12 (below_closed (L := L) ?_ h11 h), f3, ?_⟩
  · rw [← e8]
    have : (o + 1) * (n + 1) ≤ (plan.length + 1) * (n + 1) := Nat.mul_le_mul_right _ (by omega)
    rw [Nat.succ_mul] at this; omega
  · intro a b ha hab
    obtain ⟨⟨u, s, g3, g4, g5⟩, g6⟩ := h13 a ha
    obtain ⟨m', g7, g8, rfl⟩ := seen (.inr g3) g4
    have hab : ((R.W T).kid a b || decide _) = true := hab
    rcases Bool.or_eq_true _ _ ▸ hab with hab | hab
    · exact g5 b (by show (R.W m').kid a b = true; rw [hk m' (by omega) g8]; exact hab)
    · exact g6 b (by rw [List.map_take, hcs]; exact of_decide_eq_true hab)
  · obtain ⟨m', g7, g8, rfl⟩ := seen h6 h7
    exact ⟨m', g7, g8, h10⟩

theorem raises_alike {S : Fin n → Prop} (R : FamRun H (Fam t G) S T) {cs : List (Call n β)} {b i tx'} (hi : T ≤ i) (hF : G (H.who i))
    (he : H.ev i = .commit tx') (h : Raises H t G x cs b i tx') : Alike (R.W i) (R.W (i + 1)) := by
  obtain ⟨o, path, c, online, S', live, h1, T', V₀, h2, h3, V, p, rfl, rfl, d, q, z, number, h4, h5, rfl, _, _, S2, live', g, rfl, h14⟩ := h
  obtain ⟨f1, f2, _⟩ := raise_effect h14 (R.ran hi (.inr hF) he)
  rw [← R.commit hi (.inr hF) he] at f1 f2
  exact ⟨f1, f2⟩

theorem nests_end {ok : Nat → Prop} (h : Nests H ord t G x code i0 ok) (hok : ∃ i, ∀ j, i ≤ j → ok j) (often : ∀ i, ∃ j, i ≤ j ∧ Fam t G (H.who j)) (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i)))
    (hs : H.Sane t i0) (hord : ∀ a c, c ∈ ord a) (never : ¬ H.Done t i0) :
    ∃ a, (∀ i, ∃ j, i ≤ j ∧ Fam t G (H.who j) ∧ Touches ord ((H.r j).th (H.who j)).pc (H.ch j) a) ∧ ∀ i, ∃ j, i ≤ j ∧ ¬ Fam t G (H.who j) ∧ Writes H j a := by
  refine Classical.byContradiction fun hno => ?_
  have nc : ∀ i, i0 ≤ i → H.who i = t → ∀ tx, H.ev i ≠ .commit tx := fun i hi hw tx he => never ⟨i, tx, hi, hw, .inl he⟩
  -- from `T0` on the others do not write to the nodes that the family looks at
  obtain ⟨T0, h1⟩ := common (P := fun a i => (∀ j, i ≤ j → ¬ (Fam t G (H.who j) ∧ Touches ord ((H.r j).th (H.who j)).pc (H.ch j) a)) ∨
      ∀ j, i ≤ j → ¬ (¬ Fam t G (H.who j) ∧ Writes H j a)) fun a => by
    refine Classical.byContradiction fun h1 => hno ⟨a, fun i => ?_, fun i => ?_⟩
    · exact Classical.byContradiction fun h2 => h1 ⟨i, fun j hj => .inl fun j' hj' h3 => h2 ⟨j', by omega, h3⟩⟩
    · exact Classical.byContradiction fun h2 => h1 ⟨i, fun j hj => .inr fun j' hj' h3 => h2 ⟨j', by omega, h3⟩⟩
  have h2 : ∀ m m' a, T0 ≤ m → T0 ≤ m' → ¬ Fam t G (H.who m) → Fam t G (H.who m') → Touches ord ((H.r m').th (H.who m')).pc (H.ch m') a → ¬ Writes H m a :=
    fun m m' a hm hm' hF hF' ha hw => (h1 a T0 (Nat.le_refl _)).elim (fun h3 => h3 m' hm' ⟨hF', ha⟩) fun h3 => h3 m hm ⟨hF, hw⟩
  obtain ⟨T1, hok⟩ := hok
  -- each transaction inside ends, so that `t` itself has its turn again and again
  have often : ∀ i, ∃ j, i ≤ j ∧ H.who j = t := by
    refine Classical.byContradiction fun h3 => ?_
    obtain ⟨B, hB⟩ := Classical.not_forall.mp h3
    have hB : ∀ j, B ≤ j → H.who j ≠ t := fun j hj e => hB ⟨j, hj, e⟩
    obtain ⟨j, hj, hF⟩ := often (max B i0)
    obtain ⟨b, _, _, _, hb, h5, _⟩ := h.within j (by omega) (hF.resolve_left (hB j (by omega)))
    have stay : ∀ m, j ≤ m → ((H.r m).th t).pc = ((H.r j).th t).pc := fun m hm => by
      induction hm with
      | refl => rfl
      | @step m hm ih => exact (hist_stay (hB m (by have : j ≤ m := hm; omega))).trans ih
    obtain ⟨i2, h7⟩ := h.finite b (max T0 T1) hb (fun i hi => ⟨hi, h5.2.1, fun m h7 h8 => by
      by_cases h9 : m ≤ j
      · exact h5.2.2 m h7 h9
      · rw [stay m (by omega)]; exact h5.2.2 j h5.1 (Nat.le_refl _)⟩)
      ⟨fun m hm => hok m (Nat.le_trans (Nat.le_max_right _ _) hm), fun m m' a hm hm' => h2 m m' a (Nat.le_trans (Nat.le_max_left _ _) hm) (Nat.le_trans (Nat.le_max_left _ _) hm')⟩
    obtain ⟨j', hj', hF'⟩ := often (max i2 B)
    exact h7 j' (by omega) (hF'.resolve_left (hB j' (by omega)))
  by_cases hidle : ∀ B, ∃ i, B ≤ i ∧ ((H.r i).th t).pc = .idle
  · -- `t` tries again and again
    obtain ⟨T, hT, hTw, hTi⟩ := idle_moves often hidle (max (max T0 i0) T1)
    let S : Fin n → Prop := fun a => ∃ j, T0 ≤ j ∧ Fam t G (H.who j) ∧ Touches ord ((H.r j).th (H.who j)).pc (H.ch j) a
    have hS : ∀ i, T ≤ i → Fam t G (H.who i) → ∀ a, Touches ord ((H.r i).th (H.who i)).pc (H.ch i) a → S a := fun i hi hF a ha => ⟨i, by omega, hF, ha⟩
    have hq : ∀ i, T ≤ i → ¬ Fam t G (H.who i) → ∀ a, S a → (H.r (i + 1)).mem.link a = (H.r i).mem.link a ∧ (H.r (i + 1)).ser a = (H.r i).ser a := fun i hi hF a ⟨j, h3, h4, h5⟩ =>
      ⟨Classical.byContradiction fun h6 => h2 i j a (by omega) h3 hF h4 h5 (.inl h6), Classical.byContradiction fun h6 => h2 i j a (by omega) h3 hF h4 h5 (.inr h6)⟩
    obtain ⟨R⟩ := exists_fam x hS hq
    have calm : ∀ {b}, T ≤ b → Undisturbed H ord t G (InTry H t b) ok := fun {b} hb => ⟨fun m h3 => hok m (by have := h3.1; omega), fun m m' a h3 h4 => h2 m m' a (by have := h3.1; omega) (by have := h4.1; omega)⟩
    have starts : ∀ {b i}, T ≤ b → InTry H t b i → ∀ u, Fam t G u → ((H.r b).th u).pc = .idle := fun {b i} hb h3 u hu => by
      have hw : H.who b = t := Classical.byContradiction fun hw => h3.2.2 (b + 1) (by omega) (by have := h3.1; omega) (by rw [hist_stay hw]; exact h3.2.1)
      exact hu.elim (fun e => by rw [e]; exact h3.2.1) fun hu => h.still b (by omega) hw u hu
    have fam_idle : ∀ {B}, T ≤ B → H.who B = t → ((H.r B).th t).pc = .idle → ∀ u, Fam t G u → ((H.r B).th u).pc = .idle := fun {B} hB hw hi u hu =>
      hu.elim (fun e => by rw [e]; exact hi) fun hu => h.still B (by omega) hw u hu
    -- a step changes nothing in the world, or it is the commit of a transaction inside
    have kind : ∀ i, T ≤ i → R.W (i + 1) = R.W i ∨ (G (H.who i) ∧ ∃ tx' b j tx q, H.ev i = .commit tx' ∧ T ≤ b ∧ InTry H t b i ∧ InTry H t b j ∧ H.who j = t ∧ H.ev j = .snapshot tx q) := fun i hi => by
      by_cases hc : Fam t G (H.who i) ∧ ∃ tx, H.ev i = .commit tx
      · obtain ⟨hF, tx', he⟩ := hc
        rcases hF with hw | hF
        · exact absurd he (nc i (by omega) hw tx')
        · obtain ⟨b, j, tx, q, h3, h4, h5, _, h6, h7⟩ := h.within i (by omega) hF
          exact .inr ⟨hF, tx', b, j, tx, q, he, h4.after hTi hi, h4, h5, h6, h7⟩
      · exact .inl (R.quiet hi fun hF tx he => hc ⟨hF, tx, he⟩)
    have alike : ∀ m, T ≤ m → Alike (R.W T) (R.W m) := fun m hm => by
      induction hm with
      | refl => exact .refl
      | @step i hi ih =>
        rcases kind i hi with h3 | ⟨hF, tx', b, j, tx, q, he, hb, h3, h4, h5, h6⟩
        · rw [Nat.succ_eq_add_one, h3]; exact ih
        · obtain ⟨out, _, _, h7⟩ := h.does b j tx q (by omega) h4 h5 h6 (calm hb)
          exact ih.trans (raises_alike R hi hF he (h7 i tx' h3 hF he))
    have seen : ∀ {B b i u a s}, T ≤ B → (∀ u, Fam t G u → ((H.r B).th u).pc = .idle) → B ≤ b → Fam t G u → Got H t b i u a s → ∃ m, B ≤ m ∧ s = ((R.W m).val a, (R.W m).kid a) :=
      fun {B b i u a s} hB h3 hb hu ⟨m, h4, _, h5⟩ => by
        have := h4.1
        obtain ⟨m', h6, _, h7⟩ := reads_world R hS hB hu (h3 u hu) h5 (by omega) fun m1 h6 h7 => (alike m1 (by omega)).1.trans (alike m (by omega)).1.symm
        exact ⟨m', h6, h7⟩
    -- which nodes a try inserts where is always the same
    let out0 : Nat → Fin n → Shown n β := fun _ a => ((R.W T).val a, (R.W T).kid a)
    let plan := (code ((R.W T).view x) (listsOf (R.W T) x) out0).2.map (Call.pair x)
    have shown : ∀ {b j tx q out}, T ≤ b → InTry H t b j → H.who j = t → H.ev j = .snapshot tx q → tx = code.does x q out → ∃ m, T ≤ m ∧ q.view x = (R.W m).view x ∧ q.lists x = listsOf (R.W m) x :=
      fun {b j tx q out} hb h3 hw he htx => by
        obtain ⟨b', tx', h4, h5, h6, h7⟩ := started h3.2.1 (Nat.le_of_lt h3.1) (h3.2.2 j h3.1 (Nat.le_refl _))
        obtain ⟨m, h8, _, h9⟩ := R.shows (by omega) (.inl hw) (h6.trans hw.symm) h7 h5 he
        rw [htx] at h9
        exact ⟨m, by omega, h9.1, shows_lists h9⟩
    have planned : ∀ {b j tx q out}, T ≤ b → InTry H t b j → H.who j = t → H.ev j = .snapshot tx q → tx = code.does x q out →
        (∃ Rd : Nat → Fin n → Prop, (∀ out', (∀ m a, Rd m a → out' m a = out m a) → code (q.view x) (q.lists x) out' = code (q.view x) (q.lists x) out) ∧
          ∀ m a, Rd m a → ∃ i u s, Fam t G u ∧ Got H t b i u a s ∧ (out m a).1.val = s.1.val ∧ (out m a).2 = s.2 ∧
            ((out m a).1.num = s.1.num ∨ ∃ i' tx', InTry H t b i' ∧ G (H.who i') ∧ H.ev i' = .commit tx')) →
        (code (q.view x) (q.lists x) out).2.map (Call.pair x) = plan := fun {b j tx q out} hb h1 hw he htx ⟨Rd, h2, h3⟩ => by
      classical
      obtain ⟨m, h4, h5, h6⟩ := shown hb h1 hw he htx
      let out' : Nat → Fin n → Shown n β := fun m a => if Rd m a then out m a else out0 m a
      rw [← h2 out' fun m a hR => ite_eq_left hR, h6, (alike m h4).lists]
      refine h.blind _ _ _ _ _ (fun a => by rw [h5]; exact (alike m h4).view x a) fun m a => ?_
      by_cases hR : Rd m a
      · obtain ⟨i, u, s, h8, h9, h10, h11, _⟩ := h3 m a hR
        obtain ⟨m', h12, rfl⟩ := seen (Nat.le_refl _) (fam_idle (Nat.le_refl _) hTw hTi) hb h8 h9
        rw [show out' m a = out m a from ite_eq_left hR, h10, h11]
        exact ⟨(alike m' h12).2 a, congrFun (alike m' h12).1 a⟩
      · rw [show out' m a = out0 m a from ite_eq_right hR]; exact ⟨rfl, rfl⟩
    -- so the numbers settle
    obtain ⟨D, hD⟩ := rises_end (w := withPairs (R.W T) plan) (S := fun _ => True) (N := fun d => (R.W (T + d)).num) (K := (plan.length + 1) * (n + 1))
      (fun o a c h2 => by
        have h2 : (_ || decide _) = true := h2
        show (_ || decide _) = true
        rcases Bool.or_eq_true _ _ ▸ h2 with h2 | h2
        · rw [h2]; rfl
        · rw [decide_eq_true, Bool.or_true]
          rw [List.take_add_one]; exact List.mem_append_left _ (of_decide_eq_true h2))
      fun d => by
        rcases kind (T + d) (by omega) with h2 | ⟨hF, tx', b, j, tx, q, he, hb, h3, h4, h5, h6⟩
        · exact .inl fun a _ => by rw [← Nat.add_assoc, h2]
        · obtain ⟨out, h7, h8, h9⟩ := h.does b j tx q (by omega) h4 h5 h6 (calm hb)
          obtain ⟨o, q, z, number, h7, h8, ⟨m, a, h9, h10, h11, h12⟩, h13, h14, _⟩ :=
            raises_rise R hS (planned hb h4 h5 h6 h7 h8) hb hF h3.1 (starts hb h3) he (h9 _ tx' h3 hF he) fun m hm _ => alike m hm
          refine .inr ⟨o, q, z, number, ?_, h8, ⟨m - T, a, by omega, trivial, ?_, h12⟩, h13, h14⟩
          · have : (plan.length + 1) * 1 ≤ (plan.length + 1) * (n + 1) := Nat.mul_le_mul_left _ (by omega)
            omega
          · dsimp only; rw [show T + (m - T) = m by omega]; exact h11
    -- and no transaction inside commits any more
    obtain ⟨I, hI, hIw, hIi⟩ := idle_moves often hidle (T + D)
    have fixed : ∀ i, I ≤ i → R.W i = R.W I := fun i hi => by
      have h2 : ∀ m, T + D ≤ m → (R.W m).num = (R.W (T + D)).num := fun m hm => funext fun a => by
        have := hD (m - T) (by omega) a trivial
        rwa [show T + (m - T) = m by omega] at this
      have h3 : Alike (R.W I) (R.W i) := ⟨(alike i (by omega)).1.trans (alike I (by omega)).1.symm, fun a => ((alike i (by omega)).2 a).trans ((alike I (by omega)).2 a).symm⟩
      exact h3.eq ((h2 i (by omega)).trans (h2 I hI).symm)
    have quiet : ∀ i, I ≤ i → G (H.who i) → ∀ tx', H.ev i ≠ .commit tx' := fun i hi hF tx' he => by
      obtain ⟨b, j, tx, q, h2, h3, h4, _, h5, h6⟩ := h.within i (by omega) hF
      have hb := h3.after hIi hi
      obtain ⟨out, h7, h8, h9⟩ := h.does b j tx q h2 h4 h5 h6 (calm (by omega))
      obtain ⟨o, q', z, number, _, _, _, _, _, h9, m, h10, h11, h12⟩ := raises_rise R hS (planned (by omega) h4 h5 h6 h7 h8) (by omega) hF h3.1 (starts (by omega) h3) he (h9 i tx' h3 hF he) fun m hm _ => alike m hm
      rw [fixed (i + 1) (by omega)] at h9; rw [fixed m (by omega)] at h12; omega
    have quiet' : ∀ i, I ≤ i → G (H.who i) → ∀ a, ¬ Writes H i a := fun i hi hF a hw => by
      obtain ⟨b, j, tx, q, h2, h3, _⟩ := h.within i (by omega) hF
      have hb := h3.after hIi hi
      obtain ⟨i', tx', h4, h5, h6⟩ := h.commits b i a h2 h3 (calm (by omega)) hF hw
      exact quiet i' (by have := h4.1; omega) h5 tx' h6
    -- so the code does the same at every try
    let out1 : Nat → Fin n → Shown n β := fun _ a => ((R.W I).val a, (R.W I).kid a)
    refine hno (alone_ends (i0 := i0) (B := I) (c := .looks x fun view lists => (startCode (code view lists out1).1, (code view lists out1).2.flatMap (Call.ops x)))
      (by omega) (fun i hi hw => ⟨fun hc => h.steps i (by omega) hw hc (hok i (by omega)), fun tx q he => ?_⟩) often hac hs hord never quiet')
    obtain ⟨b, hbi, hb⟩ : ∃ b, I ≤ b ∧ InTry H t b i := by
      have h2 : ((H.r i).th t).pc ≠ .idle := fun h2 => by
        obtain ⟨m', h3⟩ := hist_mine hw
        rw [he] at h3; have h4 := (snapshot_from h3).1; rw [h2] at h4; cases h4
      exact last_idle hIi hi h2
    obtain ⟨out, h2, ⟨Rd, h3, h4⟩, _⟩ := h.does b i tx q (by omega) hb hw he (calm (by omega))
    have h5 : code (q.view x) (q.lists x) out1 = code (q.view x) (q.lists x) out := h3 out1 fun m a hR => by
      obtain ⟨i', u, s, h8, h9, h10, h11, h12⟩ := h4 m a hR
      obtain ⟨m', h13, rfl⟩ := seen (by omega) (fam_idle (by omega) hIw hIi) hbi h8 h9
      rw [fixed m' h13] at h10 h11 h12
      have h12 := h12.resolve_right fun ⟨i2, tx2, h14, h15, h16⟩ => quiet i2 (by have := h14.1; omega) h15 tx2 h16
      refine (Prod.ext ?_ h11).symm
      show (out m a).1 = (R.W I).val a
      revert h10 h12; dsimp only
      cases (out m a).1; cases (R.W I).val a
      intro h10 h12; cases h10; cases h12; rfl
    rw [h2]; show _ = Tx.tree x _ _
    dsimp only; rw [h5]; rfl
  · -- `t` stays in one try for ever
    obtain ⟨B, hB⟩ := Classical.not_forall.mp hidle
    have hB : ∀ i, B ≤ i → ((H.r i).th t).pc ≠ .idle := fun i hi hp => hB ⟨i, hi, hp⟩
    obtain ⟨b, hbi, hb⟩ := last_idle h.idle (i := max B (i0 + 1)) (by omega) (hB _ (by omega))
    have hb' : ∀ i, b < i → InTry H t b i := fun i hi => ⟨hi, hb.2.1, fun m h3 h4 => by
      by_cases h5 : m ≤ max B (i0 + 1)
      · exact hb.2.2 m h3 h5
      · exact hB m (by omega)⟩
    obtain ⟨B1, h3⟩ := h.finite b (max T0 T1) hbi hb' ⟨fun m hm => hok m (Nat.le_trans (Nat.le_max_right _ _) hm),
      fun m m' a hm hm' => h2 m m' a (Nat.le_trans (Nat.le_max_left _ _) hm) (Nat.le_trans (Nat.le_max_left _ _) hm')⟩
    let B2 := max (max (max B i0) B1) T1
    obtain ⟨tx, h4⟩ := tx_some (hB B2 (by omega)) hist_ne_crashed
    have stay : ∀ i, B2 ≤ i → ((H.r i).th t).pc.tx = some tx := fun i hi => by
      induction hi with
      | refl => exact h4
      | @step i hi ih =>
        rw [Nat.succ_eq_add_one]
        by_cases hw : H.who i = t
        · obtain ⟨m', h5⟩ := hist_mine hw
          exact (step_stay h5 ih).1.resolve_right fun h6 => h6.elim (hB (i + 1) (by have : B2 ≤ i := hi; omega)) hist_ne_crashed
        · rw [hist_stay hw]; exact ih
    refine hno (alone_ends (i0 := i0) (B := B2) (c := .same tx) (by omega) (fun i hi hw => ⟨fun hc => h.steps i (by omega) hw hc (hok i (by omega)), fun tx' q he => ?_⟩) often hac hs hord never fun i hi hF => absurd hF (h3 i (by omega)))
    obtain ⟨m', h5⟩ := hist_mine hw
    rw [he] at h5
    have h6 := (snapshot_from h5).1
    rw [stay i hi] at h6; cases h6; rfl

/-- For code that has transactions inside, and for code that has none. -/
theorem fought (often : ∀ i, ∃ j, i ≤ j ∧ Fam t G (H.who j)) (runs : ((∀ u, ¬ G u) ∧ ∃ code, H.Runs ord t code i0) ∨ ∃ x code, Nests H ord t G x code i0)
    (hac : ∀ i, Acyclic (replay ⟨v, K⟩ (H.events i))) (hs : H.Sane t i0) (hord : ∀ a c, c ∈ ord a) (never : ¬ H.Done t i0) :
    ∃ a, (∀ i, ∃ j, i ≤ j ∧ Fam t G (H.who j) ∧ Touches ord ((H.r j).th (H.who j)).pc (H.ch j) a) ∧ ∀ i, ∃ j, i ≤ j ∧ ¬ Fam t G (H.who j) ∧ Writes H j a := by
  obtain ⟨hG, code, h⟩ | ⟨x, code, h⟩ := runs
  · obtain ⟨a, h1, h2⟩ := looks_or_fought h (fun i => (often i).imp fun _ h => ⟨h.1, h.2.resolve_right (hG _)⟩) hac hs hord never
    refine ⟨a, fun i => ?_, fun i => ?_⟩
    · obtain ⟨j, h3, h4, h5⟩ := h1 i; subst h4; exact ⟨j, h3, .inl rfl, .inl h5⟩
    · obtain ⟨j, h3, h4, h5⟩ := h2 i; exact ⟨j, h3, fun h => h.elim h4 (hG _), h5⟩
  · exact nests_end h ⟨0, fun _ _ => trivial⟩ often hac hs hord never
end
end KameNum
