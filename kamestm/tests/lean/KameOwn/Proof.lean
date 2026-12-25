import KameOwn.Model
/-! # The proof (no need to read this; Lean checks it) -/
namespace KameOwn
variable {V : Type} {k : Nat}

/-- Marks for the proof.  `pub`: others can see it, too.  `of t`: only `t` has it.  `junk`: nobody uses it. -/
inductive Own (k : Nat) where
  | pub
  | of (t : Fin k)
  | junk

theorem upd_same {ι β : Type} [DecidableEq ι] (f : ι → β) (i : ι) (x : β) : upd f i x i = x := by simp [upd]
theorem upd_ne {ι β : Type} [DecidableEq ι] (f : ι → β) (i : ι) (x : β) {j : ι} (h : j ≠ i) : upd f i x j = f j := by simp [upd, h]

theorem Edit.from_inj (e : Edit) {i j : Nat} (h : e.from i = e.from j) : i = j := by
  cases e with
  | insert => exact h
  | release c => simp only [Edit.from] at h; split at h <;> split at h <;> omega
  | swap a b =>
    simp only [Edit.from] at h
    split at h <;> split at h <;> (try split at h) <;> (try split at h) <;> omega
theorem Edit.gone_ne {sub q} {e : Edit} (h : e.gone sub = some q) : ∃ j, sub j = some q ∧ ∀ i, e.from i ≠ j := by
  cases e with
  | release j => exact ⟨j, h, fun i => by simp only [Edit.from]; split <;> omega⟩
  | _ => cases h

/-- What always holds for the transaction `x` of `t`. -/
structure Good (o : Addr → Own k) (par : Addr → Option (Addr × Nat)) (c : Addr → Prop) (σ : Sh V) (t : Fin k) (x : Tx) : Prop where
  cpub : ∀ a, c a → o a = .pub
  ccl : ∀ a i b, c a → (σ.h a).ref i = some b → c b
  cser : ∀ a s, c a → x.serial = some s → (σ.h a).serial ≠ some s
  cur : o x.cur = .of t ∨ c x.cur
  ref : ∀ a i b, o a = .of t → (σ.h a).ref i = some b → o b = .of t ∨ c b
  ser : ∀ a s s', o a = .of t → (σ.h a).serial = some s' → x.serial = some s → s' = s
  up : ∀ a i b, o a = .of t → (σ.h a).ref i = some b → o b = .of t → par b = some (a, i)
  root : o x.cur = .of t → par x.cur = none
  slotted : x.slot ≠ none → o x.cur = .of t
  got : x.held ≠ none → o x.cur = .of t
  first : x.cur ≠ x.first → o x.cur = .of t
  slot : ∀ l i, x.slot = some (l, i) → o l = .of t
  held : ∀ p, x.held = some p → o p = .of t
  gone : ∀ q, x.gone = some q → (o q = .of t ∨ o q = .pub) ∧ (o q = .of t → par q = none ∧ q ≠ x.cur)
  lt : ∀ s, x.serial = some s → s < σ.g
  out : x.held ≠ none → x.slot = none

structure Base (o : Addr → Own k) (σ : Sh V) : Prop where
  new : ∀ a, σ.n ≤ a → o a = .junk
  ser : ∀ a s, o a ≠ .junk → (σ.h a).serial = some s → s < σ.g
  pub : ∀ a i b, o a = .pub → (σ.h a).ref i = some b → o b = .pub
  out : ∀ a, σ.out a → o a = .pub

/-- A step that is fine as seen by the other threads. -/
structure Fair (o o' : Addr → Own k) (par par' : Addr → Option (Addr × Nat)) (σ σ' : Sh V) (t : Option (Fin k)) : Prop where
  pub : ∀ a, o a = .pub → o' a = .pub ∧ σ'.h a = σ.h a
  of : ∀ u, some u ≠ t → ∀ a, (o a = .of u → σ'.h a = σ.h a ∧ par' a = par a) ∧ (o' a = .of u ↔ o a = .of u)
  g : σ.g ≤ σ'.g

theorem Good.other {o o' : Addr → Own k} {par par' c} {σ σ' : Sh V} {t : Option (Fin k)} {u : Fin k} {x} (hu : some u ≠ t) (h : Good o par c σ u x)
    (f : Fair o o' par par' σ σ' t) : Good o' par' c σ' u x := by
  have f1 := f.pub; have f2 := f.of u hu; have f3 := f.g
  have hc := h.cpub
  constructor
  · intro a ha; exact (f1 a (hc a ha)).1
  · intro a i b ha hb; rw [(f1 a (hc a ha)).2] at hb; exact h.ccl a i b ha hb
  · intro a s ha hs; rw [(f1 a (hc a ha)).2]; exact h.cser a s ha hs
  · exact h.cur.imp (f2 _).2.mpr id
  · intro a i b ha hb
    have ha := (f2 a).2.mp ha
    rw [((f2 a).1 ha).1] at hb
    exact (h.ref a i b ha hb).imp (f2 b).2.mpr id
  · intro a s s' ha hb
    have ha := (f2 a).2.mp ha
    rw [((f2 a).1 ha).1] at hb
    exact h.ser a s s' ha hb
  · intro a i b ha hb hb'
    have ha := (f2 a).2.mp ha; have hb' := (f2 b).2.mp hb'
    rw [((f2 a).1 ha).1] at hb
    rw [((f2 b).1 hb').2]; exact h.up a i b ha hb hb'
  · intro ha; have ha := (f2 _).2.mp ha; rw [((f2 _).1 ha).2]; exact h.root ha
  · intro hs; exact (f2 _).2.mpr (h.slotted hs)
  · intro hs; exact (f2 _).2.mpr (h.got hs)
  · intro hs; exact (f2 _).2.mpr (h.first hs)
  · intro l i hs; exact (f2 _).2.mpr (h.slot l i hs)
  · intro p hs; exact (f2 _).2.mpr (h.held p hs)
  · intro q hs
    refine ⟨(h.gone q hs).1.imp (f2 _).2.mpr fun h => (f1 _ h).1, fun ha => ?_⟩
    have ha := (f2 _).2.mp ha
    rw [((f2 _).1 ha).2]; exact (h.gone q hs).2 ha
  · intro s hs; exact Nat.lt_of_lt_of_le (h.lt s hs) f3
  · exact h.out

theorem At.closed {h : Heap V} {P : Addr → Prop} (hP : ∀ a i b, P a → (h a).ref i = some b → P b) {a π b} (r : At h a π b) (ha : P a) : P b := by
  induction r with
  | nil => exact ha
  | cons h1 _ ih => exact ih (hP _ _ _ ha h1)
theorem At.snoc {h : Heap V} {a π b i c} (r : At h a π b) (hc : (h b).ref i = some c) : At h a (π ++ [i]) c := by
  induction r with
  | nil => exact .cons hc .nil
  | cons h1 _ ih => exact .cons h1 (ih hc)

theorem Sh.Seen.pub {o : Addr → Own k} {σ : Sh V} (hb : Base o σ) {a} (h : σ.Seen a) : o a = .pub := by
  obtain ⟨r, π, h1, h2⟩ := h
  exact h2.closed (P := fun a => o a = .pub) hb.pub (hb.out r h1)

/-- The state after a step, and that what was written belonged to `t`. -/
def After (o : Addr → Own k) (par : Addr → Option (Addr × Nat)) (σ : Sh V) (t : Fin k) (σ' : Sh V) (x' : Option Tx) : Prop :=
  ∃ (o' : Addr → Own k) (par' : Addr → Option (Addr × Nat)) (c' : Addr → Prop), Base o' σ' ∧ Fair o o' par par' σ σ' (some t) ∧
    (∀ x, x' = some x → Good o' par' c' σ' t x) ∧ (x' = none → ∀ a, o' a ≠ .of t) ∧
    (∀ a, a < σ.n → σ'.h a ≠ σ.h a → o a = .of t)

section
variable {o : Addr → Own k} {par : Addr → Option (Addr × Nat)} {c : Addr → Prop} {σ : Sh V} {t : Fin k} {x : Tx}

/-- The packet that the lookup is at is this transaction's own, or has another serial. -/
theorem Good.look (h : Good o par c σ t x) {p} (hp : look σ.h x = some p) : o p = .of t ∨ c p := by
  unfold KameOwn.look at hp
  cases e : x.slot with
  | none => rw [e] at hp; cases hp; exact h.cur
  | some li => obtain ⟨l, i⟩ := li; rw [e] at hp; exact h.ref l i p (h.slot l i e) hp

/-- Writes to what is its own, without changing where that points. -/
theorem Good.poke (hb : Base o σ) (h : Good o par c σ t x) {a v} (ha : o a = .of t) (hr : ∀ i, v.ref i = (σ.h a).ref i)
    (hs : v.serial = (σ.h a).serial) : After o par σ t { σ with h := upd σ.h a v } (some x) := by
  have hr' : ∀ b i, (upd σ.h a v b).ref i = (σ.h b).ref i := fun b i => by
    by_cases e : b = a
    · subst e; rw [upd_same]; exact hr i
    · rw [upd_ne _ _ _ e]
  have hs' : ∀ b, (upd σ.h a v b).serial = (σ.h b).serial := fun b => by
    by_cases e : b = a
    · subst e; rw [upd_same]; exact hs
    · rw [upd_ne _ _ _ e]
  have hne : ∀ b, o b ≠ .of t → upd σ.h a v b = σ.h b := fun b hb => upd_ne _ _ _ fun e => hb (e ▸ ha)
  refine ⟨o, par, c, ⟨hb.new, fun b s h1 h2 => hb.ser b s h1 ((hs' b) ▸ h2), fun b i d h1 h2 => hb.pub b i d h1 ((hr' b i) ▸ h2), hb.out⟩,
    ⟨fun b h1 => ⟨h1, hne b (by rw [h1]; nofun)⟩, fun u hu b => ⟨fun h1 => ⟨hne b (by rw [h1]; intro h; cases h; exact hu rfl), rfl⟩, .rfl⟩, Nat.le_refl _⟩, ?_, nofun, ?_⟩
  · rintro _ ⟨⟩
    exact { h with
      ccl := fun b i d h1 h2 => h.ccl b i d h1 ((hr' b i) ▸ h2)
      cser := fun b s h1 h2 => by show (upd σ.h a v b).serial ≠ _; rw [hs']; exact h.cser b s h1 h2
      ref := fun b i d h1 h2 => h.ref b i d h1 ((hr' b i) ▸ h2)
      ser := fun b s s' h1 h2 => h.ser b s s' h1 ((hs' b) ▸ h2)
      up := fun b i d h1 h2 => h.up b i d h1 ((hr' b i) ▸ h2) }
  · intro b _ h1
    by_cases e : b = a
    · subst e; exact ha
    · exact absurd (upd_ne _ _ _ e) h1

/-- Nothing of its own points to `b`. -/
def Free (o : Addr → Own k) (σ : Sh V) (t : Fin k) (x : Tx) (b : Addr) : Prop := (∀ a i, o a = .of t → (σ.h a).ref i ≠ some b) ∧ b ≠ x.cur

/-- Where the new object `v` points: to what others can see, to what the old one `a` pointed to, or to what nothing
points to yet. -/
def Takes (o : Addr → Own k) (c : Addr → Prop) (σ : Sh V) (t : Fin k) (x : Tx) (a : Option Addr) (f : Nat → Nat) (v : Obj V) : Prop :=
  (∀ i b, v.ref i = some b → c b ∨ o b = .of t) ∧ (∀ i j, f i = f j → i = j) ∧
  ∀ i b, v.ref i = some b → o b = .of t → (∃ a', a = some a' ∧ o a' = .of t ∧ (σ.h a').ref (f i) = some b) ∨
    (Free o σ t x b ∧ ∀ j, v.ref j = some b → j = i)

open Classical in
/-- Replaces `a`, at the `j`-th place of its own `r`, with the new object `v`. -/
theorem Good.swap (hb : Base o σ) (h : Good o par c σ t x) {r j w v f} (hr : o r = .of t) (hj : w.ref j = some σ.n ∨ w.ref j = none)
    (hw : ∀ i, i ≠ j → w.ref i = (σ.h r).ref i) (hws : w.serial = (σ.h r).serial)
    (hv : Takes o c σ t x ((σ.h r).ref j) f v) (hvs : ∀ s', v.serial = some s' → x.serial = some s' ∧ s' < σ.g)
    (h1 : (σ.h r).ref j ≠ some r)
    {slot held gone} (hhd : ∀ p, held = some p → p = σ.n ∨ (o p = .of t ∧ (σ.h r).ref j ≠ some p)) (hcur : held ≠ none → o x.cur = .of t)
    (hsl : ∀ l i, slot = some (l, i) → x.slot = some (l, i) ∧ (σ.h r).ref j ≠ some l) (hso : held ≠ none → slot = none)
    (hg : ∀ q, gone = some q → (o q = .of t ∨ o q = .pub) ∧ (o q = .of t → q ≠ x.cur ∧ (σ.h r).ref j ≠ some q ∧ (∀ i, v.ref i ≠ some q) ∧
      ∀ d i, o d = .of t → (σ.h d).ref i = some q → (σ.h r).ref j = some d)) :
    After o par σ t { σ with h := upd (upd σ.h σ.n v) r w, n := σ.n + 1 } (some { x with slot := slot, held := held, gone := gone }) := by
  obtain ⟨hv1, hv2, hv3⟩ := hv
  have hn : o σ.n = .junk := hb.new _ (Nat.le_refl _)
  have nr : r ≠ σ.n := fun e => by rw [e, hn] at hr; cases hr
  let o' : Addr → Own k := fun b => if b = σ.n then .of t else if (σ.h r).ref j = some b ∧ o b = .of t then .junk else o b
  let par' : Addr → Option (Addr × Nat) := fun b => if b = σ.n then some (r, j) else
    if hh : ∃ i, v.ref i = some b ∧ o b = .of t then some (σ.n, hh.choose) else if gone = some b then none else par b
  have on : o' σ.n = .of t := ite_eq_left rfl
  have oa : ∀ b, b ≠ σ.n → (σ.h r).ref j ≠ some b → o' b = o b := fun b e e' => by
    show (if _ then _ else _) = _; rw [ite_eq_right e, ite_eq_right fun h => e' h.1]
  have oo : ∀ b, o b ≠ .of t → b ≠ σ.n → o' b = o b := fun b e e' => by
    show (if _ then _ else _) = _; rw [ite_eq_right e', ite_eq_right fun h => e h.2]
  have oj : ∀ b, o' b = .of t → b = σ.n ∨ (o b = .of t ∧ (σ.h r).ref j ≠ some b) := fun b h => by
    by_cases e : b = σ.n
    · exact .inl e
    · by_cases e' : (σ.h r).ref j = some b ∧ o b = .of t
      · exact absurd h (by show (if _ then _ else _) ≠ _; rw [ite_eq_right e, ite_eq_left e']; nofun)
      · have : o b = .of t := by rw [← h]; show _ = (if _ then _ else _); rw [ite_eq_right e, ite_eq_right e']
        exact .inr ⟨this, fun h => e' ⟨h, this⟩⟩
  have hO : ∀ b, o b = .of t → b ≠ σ.n := fun b h e => by rw [e, hn] at h; cases h
  have hP : ∀ b, o b = .pub → b ≠ σ.n := fun b h e => by rw [e, hn] at h; cases h
  have hhn : upd (upd σ.h σ.n v) r w σ.n = v := by rw [upd_ne _ _ _ nr.symm, upd_same]
  have hhr : upd (upd σ.h σ.n v) r w r = w := upd_same ..
  have hho : ∀ b, b ≠ σ.n → b ≠ r → upd (upd σ.h σ.n v) r w b = σ.h b := fun b e e' => by rw [upd_ne _ _ _ e', upd_ne _ _ _ e]
  have hup := h.up
  have pn : par' σ.n = some (r, j) := dite_eq_left rfl
  have pv : ∀ i b, v.ref i = some b → o b = .of t → par' b = some (σ.n, i) := fun i b e e' => by
    have hh : ∃ i, v.ref i = some b ∧ o b = .of t := ⟨i, e, e'⟩
    show (if _ then _ else _) = _
    rw [ite_eq_right (hO b e'), dite_eq_left hh]
    have h3 := hh.choose_spec.1
    rcases hv3 _ _ e e' with ⟨a, h4, h5, h6⟩ | ⟨_, h4⟩
    · rcases hv3 _ _ h3 e' with ⟨a', h7, h8, h9⟩ | ⟨⟨h7, _⟩, _⟩
      · rw [h4] at h7; cases h7
        have := (hup _ _ _ h5 h6 e').symm.trans (hup _ _ _ h5 h9 e')
        rw [hv2 _ _ (Prod.mk.inj (Option.some.inj this)).2]
      · exact absurd h6 (h7 _ _ h5)
    · rw [h4 _ h3]
  have pk : ∀ b, b ≠ σ.n → (∀ i, v.ref i = some b → o b ≠ .of t) → gone ≠ some b → par' b = par b := fun b e e' e'' => by
    show (if _ then _ else _) = _
    rw [ite_eq_right e, dite_eq_right fun ⟨i, h, h'⟩ => e' i h h', ite_eq_right e'']
  have pcur : ∀ b, o b = .of t → (∀ a, (σ.h r).ref j = some a → ∀ i, (σ.h a).ref i ≠ some b) → ((∃ a i, o a = .of t ∧ (σ.h a).ref i = some b) ∨ b = x.cur) →
      ∀ i, v.ref i = some b → o b ≠ .of t := fun b e e' hh i h3 h4 => by
    rcases hv3 _ _ h3 h4 with ⟨a, h5, _, h6⟩ | ⟨⟨h5, h6⟩, _⟩
    · exact e' a h5 _ h6
    · rcases hh with ⟨a, i, h7, h8⟩ | hh
      · exact h5 a i h7 h8
      · exact h6 hh
  have curt : o x.cur = .of t → o' x.cur = .of t := fun e => by
    rw [oa _ (hO _ e) fun h3 => ?_]; exact e
    have := hup _ _ _ hr h3 e; rw [h.root e] at this; cases this
  have cn : ∀ b, c b → o' b = .pub := fun b e => by have := h.cpub b e; rw [oo b (by rw [this]; nofun) (hP b this)]; exact this
  have ch : ∀ b, c b → upd (upd σ.h σ.n v) r w b = σ.h b := fun b e => by
    have := h.cpub b e; exact hho b (hP b this) fun e' => by rw [e', hr] at this; cases this
  refine ⟨o', par', c, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, Nat.le_refl _⟩, ?_, nofun, ?_⟩
  · intro a (ha : σ.n + 1 ≤ a)
    have : o a = .junk := hb.new a (Nat.le_of_succ_le ha)
    rw [oo a (by rw [this]; nofun) fun e => Nat.lt_irrefl _ (e ▸ ha)]; exact this
  · intro b s h3 (h4 : (upd (upd σ.h σ.n v) r w b).serial = some s)
    by_cases e : b = σ.n
    · subst e; rw [hhn] at h4; exact (hvs s h4).2
    · by_cases e' : b = r
      · subst e'; rw [hhr, hws] at h4; exact hb.ser b s (by rw [hr]; nofun) h4
      · rw [hho b e e'] at h4
        refine hb.ser b s (fun h5 => h3 ?_) h4
        rw [oo b (by rw [h5]; nofun) e]; exact h5
  · intro a i b h3 (h4 : (upd (upd σ.h σ.n v) r w a).ref i = some b)
    have e : a ≠ σ.n := fun e => by rw [e, on] at h3; cases h3
    have e' : o a = .pub := by
      by_cases e' : (σ.h r).ref j = some a ∧ o a = .of t
      · have : o' a = .junk := by show (if _ then _ else _) = _; rw [ite_eq_right e, ite_eq_left e']
        rw [this] at h3; cases h3
      · have : o' a = o a := by show (if _ then _ else _) = _; rw [ite_eq_right e, ite_eq_right e']
        rw [← this]; exact h3
    rw [hho a e fun e2 => by rw [e2, hr] at e'; cases e'] at h4
    have := hb.pub a i b e' h4
    rw [oo b (by rw [this]; nofun) (hP b this)]; exact this
  · intro a h3
    have := hb.out a h3
    rw [oo a (by rw [this]; nofun) (hP a this)]; exact this
  · intro a h3
    refine ⟨by rw [oo a (by rw [h3]; nofun) (hP a h3)]; exact h3, hho a (hP a h3) fun e => by rw [e, hr] at h3; cases h3⟩
  · intro u hu a
    have e1 : o a = .of u → o a ≠ .of t := fun e e' => by rw [e] at e'; cases e'; exact hu rfl
    have e2 : o a = .of u → a ≠ σ.n := fun e e' => by rw [e', hn] at e; cases e
    refine ⟨fun e => ⟨hho a (e2 e) fun e' => e1 e (e' ▸ hr), ?_⟩, fun e => ?_, fun e => by rw [oo a (e1 e) (e2 e)]; exact e⟩
    · refine pk a (e2 e) (fun _ _ => e1 e) fun e' => ?_
      rcases (hg a e').1 with h5 | h5
      · exact e1 e h5
      · rw [e] at h5; cases h5
    · by_cases e3 : a = σ.n
      · rw [e3, on] at e; cases e; exact absurd rfl hu
      · by_cases e' : (σ.h r).ref j = some a ∧ o a = .of t
        · have : o' a = .junk := by show (if _ then _ else _) = _; rw [ite_eq_right e3, ite_eq_left e']
          rw [this] at e; cases e
        · have : o' a = o a := by show (if _ then _ else _) = _; rw [ite_eq_right e3, ite_eq_right e']
          rw [← this]; exact e
  · rintro _ ⟨⟩
    constructor
    · exact cn
    · intro a i b h3 (h4 : (upd (upd σ.h σ.n v) r w a).ref i = some b)
      rw [ch a h3] at h4; exact h.ccl a i b h3 h4
    · intro a s h3 h4; show (upd (upd σ.h σ.n v) r w a).serial ≠ _
      rw [ch a h3]; exact h.cser a s h3 h4
    · exact h.cur.imp curt id
    · intro a i b h3 (h4 : (upd (upd σ.h σ.n v) r w a).ref i = some b)
      rcases oj a h3 with rfl | ⟨h5, h6⟩
      · rw [hhn] at h4
        refine (hv1 i b h4).symm.imp (fun h5 => ?_) id
        rw [oa b (hO b h5) fun h6 => ?_]; exact h5
        rcases hv3 i b h4 h5 with ⟨a, h7, _, h8⟩ | ⟨⟨h7, _⟩, _⟩
        · rw [h6] at h7; cases h7
          have := (Prod.mk.inj (Option.some.inj ((hup _ _ _ h5 h8 h5).symm.trans (hup _ _ _ hr h6 h5)))).1
          exact h1 (this ▸ h6)
        · exact h7 _ _ hr h6
      · by_cases e : a = r
        · subst e; rw [hhr] at h4
          by_cases e' : i = j
          · subst e'; rcases hj with hj | hj <;> rw [hj] at h4 <;> cases h4
            exact .inl on
          · rw [hw i e'] at h4
            refine (h.ref _ i b h5 h4).imp (fun h7 => ?_) id
            rw [oa b (hO b h7) fun h8 => ?_]; exact h7
            exact e' (Prod.mk.inj (Option.some.inj ((hup _ _ _ hr h4 h7).symm.trans (hup _ _ _ hr h8 h7)))).2
        · rw [hho a (hO a h5) e] at h4
          refine (h.ref a i b h5 h4).imp (fun h7 => ?_) id
          rw [oa b (hO b h7) fun h8 => ?_]; exact h7
          exact e (Prod.mk.inj (Option.some.inj ((hup _ _ _ h5 h4 h7).symm.trans (hup _ _ _ hr h8 h7)))).1
    · intro a s s' h3 (h4 : (upd (upd σ.h σ.n v) r w a).serial = some s') h5
      rcases oj a h3 with rfl | ⟨h6, _⟩
      · rw [hhn] at h4; exact Option.some.inj ((hvs s' h4).1.symm.trans h5)
      · by_cases e : a = r
        · subst e; rw [hhr, hws] at h4; exact h.ser _ s s' h6 h4 h5
        · rw [hho a (hO a h6) e] at h4; exact h.ser _ s s' h6 h4 h5
    · intro a i b h3 (h4 : (upd (upd σ.h σ.n v) r w a).ref i = some b) h5
      have bn : (a = r → i ≠ j) → a ≠ σ.n → b ≠ σ.n := fun hh han e => by
        rcases oj a h3 with e' | ⟨h6, _⟩
        · exact han e'
        have h7 : (σ.h a).ref i = some b := by
          by_cases e2 : a = r
          · subst e2; rw [hhr, hw i (hh rfl)] at h4; exact h4
          · rw [hho a han e2] at h4; exact h4
        rcases h.ref a i b h6 h7 with h8 | h8
        · exact hO b h8 e
        · exact hP b (h.cpub b h8) e
      rcases oj a h3 with rfl | ⟨h6, h7⟩
      · rw [hhn] at h4
        rcases oj b h5 with rfl | ⟨h8, _⟩
        · rcases hv1 i _ h4 with h9 | h9
          · exact absurd rfl (hP _ (h.cpub _ h9))
          · exact absurd rfl (hO _ h9)
        · exact pv i b h4 h8
      · have main : (σ.h a).ref i = some b → b ≠ σ.n → par' b = some (a, i) := fun h4 hbn => by
          rcases oj b h5 with e | ⟨h8, h9⟩
          · exact absurd e hbn
          have hpb := hup a i b h6 h4 h8
          rw [pk b hbn (pcur b h8 (fun a' h10 i' h11 => ?_) (.inl ⟨a, i, h6, h4⟩)) fun h10 => ?_]; exact hpb
          · rcases h.ref r j a' hr h10 with h12 | h12
            · have := (Prod.mk.inj (Option.some.inj (hpb.symm.trans (hup a' i' b h12 h11 h8)))).1
              exact h7 (this ▸ h10)
            · have := h.cpub _ (h.ccl _ _ _ h12 h11); rw [h8] at this; cases this
          · exact h7 (((hg b h10).2 h8).2.2.2 a i h6 h4)
        by_cases e : a = r
        · by_cases e' : i = j
          · subst e e'; rw [hhr] at h4; rcases hj with hj | hj <;> rw [hj] at h4 <;> cases h4
            exact pn
          · exact main (by subst e; rw [hhr, hw i e'] at h4; exact h4) (bn (fun _ => e') (hO a h6))
        · exact main (by rw [hho a (hO a h6) e] at h4; exact h4) (bn (fun e' => absurd e' e) (hO a h6))
    · intro h3
      rcases oj _ h3 with h4 | ⟨h4, _⟩
      · rcases h.cur with h5 | h5
        · exact absurd h4 (hO _ h5)
        · exact absurd h4 (hP _ (h.cpub _ h5))
      · show par' x.cur = none
        rw [pk _ (hO _ h4) (pcur _ h4 (fun a' h10 i' h11 => ?_) (.inr rfl)) fun h10 => ((hg _ h10).2 h4).1 rfl]; exact h.root h4
        rcases h.ref r j a' hr h10 with h12 | h12
        · have := hup a' i' _ h12 h11 h4; rw [h.root h4] at this; cases this
        · have := h.cpub _ (h.ccl _ _ _ h12 h11); rw [h4] at this; cases this
    · intro (e : slot ≠ none)
      obtain ⟨⟨l, i⟩, e⟩ := Option.ne_none_iff_exists'.mp e
      exact curt (h.slotted (by rw [(hsl l i e).1]; nofun))
    · exact fun e => curt (hcur e)
    · exact fun e => curt (h.first e)
    · intro l i e; have := h.slot l i (hsl l i e).1; rw [oa l (hO l this) (hsl l i e).2]; exact this
    · intro p e
      rcases hhd p e with rfl | ⟨h3, h4⟩
      · exact on
      · rw [oa p (hO p h3) h4]; exact h3
    · intro q e
      obtain ⟨h3, h4⟩ := hg q e
      have key : o q = .of t → o' q = .of t ∧ par' q = none := fun h5 => by
        obtain ⟨h6, h7, h8, _⟩ := h4 h5
        refine ⟨by rw [oa q (hO q h5) h7]; exact h5, ?_⟩
        show (if _ then _ else _) = _
        rw [ite_eq_right (hO q h5), dite_eq_right fun ⟨i, h9, _⟩ => h8 i h9, ite_eq_left e]
      refine ⟨h3.imp (fun h5 => (key h5).1) fun h5 => by rw [oo q (by rw [h5]; nofun) (hP q h5)]; exact h5, fun h5 => ?_⟩
      have h6 : o q = .of t := by
        rcases h3 with h3 | h3
        · exact h3
        · rw [oo q (by rw [h3]; nofun) (hP q h3), h3] at h5; cases h5
      exact ⟨(key h6).2, (h4 h6).1⟩
    · exact h.lt
    · exact hso
  · intro b h3 h4
    by_cases e : b = r
    · subst e; exact hr
    · exact absurd (hho b (fun e' => Nat.lt_irrefl _ (e' ▸ h3)) e) h4

open Classical in
/-- Replaces `m_packet` itself with the new object `v`. -/
theorem Good.swapRoot (hb : Base o σ) (h : Good o par c σ t x) {v f} (hsn : x.slot = none)
    (hv : Takes o c σ t x (some x.cur) f v) (hvs : ∀ s', v.serial = some s' → x.serial = some s' ∧ s' < σ.g)
    {held} (hhd : ∀ p, held = some p → p = σ.n)
    (hg : ∀ q, x.gone = some q → o q = .of t → ∀ i, v.ref i ≠ some q) :
    After o par σ t { σ with h := upd σ.h σ.n v, n := σ.n + 1 } (some { x with cur := σ.n, slot := none, held := held }) := by
  obtain ⟨hv1, hv2, hv3⟩ := hv
  have hn : o σ.n = .junk := hb.new _ (Nat.le_refl _)
  let o' : Addr → Own k := fun b => if b = σ.n then .of t else if x.cur = b ∧ o b = .of t then .junk else o b
  let par' : Addr → Option (Addr × Nat) := fun b => if b = σ.n then none else
    if hh : ∃ i, v.ref i = some b ∧ o b = .of t then some (σ.n, hh.choose) else par b
  have hup := h.up
  have on : o' σ.n = .of t := ite_eq_left rfl
  have oa : ∀ b, b ≠ σ.n → x.cur ≠ b → o' b = o b := fun b e e' => by
    show (if _ then _ else _) = _; rw [ite_eq_right e, ite_eq_right fun h => e' h.1]
  have oo : ∀ b, o b ≠ .of t → b ≠ σ.n → o' b = o b := fun b e e' => by
    show (if _ then _ else _) = _; rw [ite_eq_right e', ite_eq_right fun h => e h.2]
  have oj : ∀ b, b ≠ σ.n → o' b = .junk ∨ (o' b = o b ∧ (o b = .of t → x.cur ≠ b)) := fun b e => by
    by_cases e' : x.cur = b ∧ o b = .of t
    · exact .inl (by show (if _ then _ else _) = _; rw [ite_eq_right e, ite_eq_left e'])
    · exact .inr ⟨by show (if _ then _ else _) = _; rw [ite_eq_right e, ite_eq_right e'], fun h1 h2 => e' ⟨h2, h1⟩⟩
  have oj' : ∀ b, o' b = .of t → b = σ.n ∨ (b ≠ σ.n ∧ o b = .of t ∧ x.cur ≠ b) := fun b h => by
    by_cases e : b = σ.n
    · exact .inl e
    · rcases oj b e with e' | ⟨e', e2⟩
      · rw [e'] at h; cases h
      · rw [e'] at h; exact .inr ⟨e, h, e2 h⟩
  have hO : ∀ b, o b = .of t → b ≠ σ.n := fun b h e => by rw [e, hn] at h; cases h
  have hP : ∀ b, o b = .pub → b ≠ σ.n := fun b h e => by rw [e, hn] at h; cases h
  have hho : ∀ b, b ≠ σ.n → upd σ.h σ.n v b = σ.h b := fun b e => upd_ne _ _ _ e
  have pv : ∀ i b, v.ref i = some b → o b = .of t → par' b = some (σ.n, i) := fun i b e e' => by
    have hh : ∃ i, v.ref i = some b ∧ o b = .of t := ⟨i, e, e'⟩
    show (if _ then _ else _) = _
    rw [ite_eq_right (hO b e'), dite_eq_left hh]
    have h3 := hh.choose_spec.1
    rcases hv3 _ _ e e' with ⟨a, h4, h5, h6⟩ | ⟨_, h4⟩
    · rcases hv3 _ _ h3 e' with ⟨a', h7, h8, h9⟩ | ⟨⟨h7, _⟩, _⟩
      · rw [h4] at h7; cases h7
        have := (hup _ _ _ h5 h6 e').symm.trans (hup _ _ _ h5 h9 e')
        rw [hv2 _ _ (Prod.mk.inj (Option.some.inj this)).2]
      · exact absurd h6 (h7 _ _ h5)
    · rw [h4 _ h3]
  have pk : ∀ b, b ≠ σ.n → (∀ i, v.ref i = some b → o b ≠ .of t) → par' b = par b := fun b e e' => by
    show (if _ then _ else _) = _
    rw [ite_eq_right e, dite_eq_right fun ⟨i, h, h'⟩ => e' i h h']
  have cn : ∀ b, c b → o' b = .pub := fun b e => by have := h.cpub b e; rw [oo b (by rw [this]; nofun) (hP b this)]; exact this
  have ch : ∀ b, c b → upd σ.h σ.n v b = σ.h b := fun b e => hho b (hP b (h.cpub b e))
  refine ⟨o', par', c, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, Nat.le_refl _⟩, ?_, nofun, ?_⟩
  · intro a (ha : σ.n + 1 ≤ a)
    have : o a = .junk := hb.new a (Nat.le_of_succ_le ha)
    rw [oo a (by rw [this]; nofun) fun e => Nat.lt_irrefl _ (e ▸ ha)]; exact this
  · intro b s h3 (h4 : (upd σ.h σ.n v b).serial = some s)
    by_cases e : b = σ.n
    · subst e; rw [upd_same] at h4; exact (hvs s h4).2
    · rw [hho b e] at h4
      refine hb.ser b s (fun h5 => h3 ?_) h4
      rw [oo b (by rw [h5]; nofun) e]; exact h5
  · intro a i b h3 (h4 : (upd σ.h σ.n v a).ref i = some b)
    have e : a ≠ σ.n := fun e => by rw [e, on] at h3; cases h3
    rw [hho a e] at h4
    rcases oj a e with e' | ⟨e', _⟩
    · rw [e'] at h3; cases h3
    · rw [e'] at h3
      have := hb.pub a i b h3 h4
      rw [oo b (by rw [this]; nofun) (hP b this)]; exact this
  · intro a h3
    have := hb.out a h3
    rw [oo a (by rw [this]; nofun) (hP a this)]; exact this
  · intro a h3
    exact ⟨by rw [oo a (by rw [h3]; nofun) (hP a h3)]; exact h3, hho a (hP a h3)⟩
  · intro u hu a
    have e1 : o a = .of u → o a ≠ .of t := fun e e' => by rw [e] at e'; cases e'; exact hu rfl
    have e2 : o a = .of u → a ≠ σ.n := fun e e' => by rw [e', hn] at e; cases e
    refine ⟨fun e => ⟨hho a (e2 e), pk a (e2 e) (fun _ _ => e1 e)⟩, fun e => ?_, fun e => by rw [oo a (e1 e) (e2 e)]; exact e⟩
    by_cases e3 : a = σ.n
    · rw [e3, on] at e; cases e; exact absurd rfl hu
    · rcases oj a e3 with e' | ⟨e', _⟩
      · rw [e'] at e; cases e
      · rw [e'] at e; exact e
  · rintro _ ⟨⟩
    constructor
    · exact cn
    · intro a i b h3 (h4 : (upd σ.h σ.n v a).ref i = some b)
      rw [ch a h3] at h4; exact h.ccl a i b h3 h4
    · intro a s h3 h4; show (upd σ.h σ.n v a).serial ≠ _
      rw [ch a h3]; exact h.cser a s h3 h4
    · exact .inl on
    · intro a i b h3 (h4 : (upd σ.h σ.n v a).ref i = some b)
      rcases oj' a h3 with rfl | ⟨h5, h6, h7⟩
      · rw [upd_same] at h4
        refine (hv1 i b h4).symm.imp (fun h5 => ?_) id
        rw [oa b (hO b h5) fun h6 => ?_]; exact h5
        rcases hv3 i b h4 h5 with ⟨a, h7, h9, h8⟩ | ⟨⟨_, h7⟩, _⟩
        · have := hup _ _ _ h9 h8 h5; rw [← h6, h.root (h6 ▸ h5)] at this; cases this
        · exact h7 h6.symm
      · rw [hho a h5] at h4
        refine (h.ref a i b h6 h4).imp (fun h8 => ?_) id
        rw [oa b (hO b h8) fun h9 => ?_]; exact h8
        have := hup _ _ _ h6 h4 h8; rw [← h9, h.root (h9 ▸ h8)] at this; cases this
    · intro a s s' h3 (h4 : (upd σ.h σ.n v a).serial = some s') h5
      rcases oj' a h3 with rfl | ⟨h6, h7, _⟩
      · rw [upd_same] at h4; exact Option.some.inj ((hvs s' h4).1.symm.trans h5)
      · rw [hho a h6] at h4; exact h.ser _ s s' h7 h4 h5
    · intro a i b h3 (h4 : (upd σ.h σ.n v a).ref i = some b) h5
      have bn : b ≠ σ.n := fun e => by
        rcases oj' a h3 with rfl | ⟨h6, h7, _⟩
        · rw [upd_same] at h4
          rcases hv1 i _ h4 with h9 | h9
          · exact hP _ (h.cpub _ h9) e
          · exact hO _ h9 e
        · rw [hho a h6] at h4
          rcases h.ref a i b h7 h4 with h9 | h9
          · exact hO _ h9 e
          · exact hP _ (h.cpub _ h9) e
      obtain ⟨_, h8, h9⟩ := (oj' b h5).resolve_left bn
      rcases oj' a h3 with rfl | ⟨h6, h7, h10⟩
      · rw [upd_same] at h4; exact pv i b h4 h8
      · rw [hho a h6] at h4
        have hpb := hup a i b h7 h4 h8
        rw [pk b bn fun i' h11 _ => ?_]; exact hpb
        rcases hv3 _ _ h11 h8 with ⟨a', h12, h13, h14⟩ | ⟨⟨h12, _⟩, _⟩
        · cases h12
          exact h10 (Prod.mk.inj (Option.some.inj ((hup _ _ _ h13 h14 h8).symm.trans hpb))).1
        · exact h12 _ _ h7 h4
    · intro _; exact ite_eq_left rfl
    · nofun
    · exact fun _ => on
    · exact fun _ => on
    · nofun
    · intro p e; rw [hhd p e]; exact on
    · intro q e
      obtain ⟨h3, h4⟩ := h.gone q e
      have hq : q ≠ σ.n := h3.elim (hO q) (hP q)
      have key : o q = .of t → o' q = .of t ∧ par' q = none := fun h5 => by
        obtain ⟨h6, h7⟩ := h4 h5
        exact ⟨by rw [oa q hq fun e => h7 e.symm]; exact h5, by rw [pk q hq fun i h8 _ => hg q e h5 i h8]; exact h6⟩
      refine ⟨h3.imp (fun h5 => (key h5).1) fun h5 => by rw [oo q (by rw [h5]; nofun) hq]; exact h5, fun h5 => ⟨?_, hq⟩⟩
      obtain ⟨_, h6, _⟩ := (oj' q h5).resolve_left hq
      exact (key h6).2
    · exact h.lt
    · exact fun _ => rfl
  · intro b h3 h4
    exact absurd (hho b (fun e' => Nat.lt_irrefl _ (e' ▸ h3))) h4

/-- Makes a new object that points only to what others can see.  Nothing points to it yet. -/
theorem Good.alloc (hb : Base o σ) (h : Good o par c σ t x) {v} (hv : ∀ i b, v.ref i = some b → c b)
    (hvs : ∀ s', v.serial = some s' → x.serial = some s' ∧ s' < σ.g) :
    Base (upd o σ.n (.of t)) { σ with h := upd σ.h σ.n v, n := σ.n + 1 } ∧ Good (upd o σ.n (.of t)) par c { σ with h := upd σ.h σ.n v, n := σ.n + 1 } t x ∧
    Fair o (upd o σ.n (.of t)) par par σ { σ with h := upd σ.h σ.n v, n := σ.n + 1 } (some t) ∧
    Free (upd o σ.n (.of t)) { σ with h := upd σ.h σ.n v, n := σ.n + 1 } t x σ.n := by
  have hn : o σ.n = .junk := hb.new _ (Nat.le_refl _)
  have hJ : ∀ b, o b ≠ .junk → b ≠ σ.n := fun b h e => h (e ▸ hn)
  have hP : ∀ b, o b = .pub → b ≠ σ.n := fun b h => hJ b (by rw [h]; nofun)
  have hC : ∀ b, c b → b ≠ σ.n := fun b h1 => hP b (h.cpub b h1)
  have hO : ∀ b, o b = .of t → b ≠ σ.n := fun b h => hJ b (by rw [h]; nofun)
  have oi : ∀ b w, upd o σ.n (.of t) b = w → b = σ.n ∨ (b ≠ σ.n ∧ o b = w) := fun b w e => by
    by_cases e' : b = σ.n
    · exact .inl e'
    · rw [upd_ne _ _ _ e'] at e; exact .inr ⟨e', e⟩
  have curn : x.cur ≠ σ.n := h.cur.elim (hO _) (hC _)
  have fr : ∀ a i, upd o σ.n (.of t) a = .of t → (upd σ.h σ.n v a).ref i ≠ some σ.n := fun a i h1 h2 => by
    rcases oi a _ h1 with rfl | ⟨h3, h4⟩
    · rw [upd_same] at h2; exact hC _ (hv i _ h2) rfl
    · rw [upd_ne _ _ _ h3] at h2
      exact (h.ref a i _ h4 h2).elim (fun h => hO _ h rfl) fun h => hC _ h rfl
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ⟨?_, ?_, Nat.le_refl _⟩, fr, curn.symm⟩
  · intro a (ha : σ.n + 1 ≤ a)
    rw [upd_ne _ _ _ fun e => Nat.lt_irrefl _ (e ▸ ha)]; exact hb.new a (Nat.le_of_succ_le ha)
  · intro b s h3 (h4 : (upd σ.h σ.n v b).serial = some s)
    by_cases e : b = σ.n
    · subst e; rw [upd_same] at h4; exact (hvs s h4).2
    · rw [upd_ne _ _ _ e] at h4 h3; exact hb.ser b s h3 h4
  · intro a i b h3 (h4 : (upd σ.h σ.n v a).ref i = some b)
    rcases oi a _ h3 with rfl | ⟨e, h5⟩
    · rw [upd_same] at h3; cases h3
    · rw [upd_ne _ _ _ e] at h4
      have := hb.pub a i b h5 h4
      rw [upd_ne _ _ _ (hP b this)]; exact this
  · intro a h3; have := hb.out a h3; rw [upd_ne _ _ _ (hP a this)]; exact this
  · have hh : ∀ b, b ≠ σ.n → upd σ.h σ.n v b = σ.h b := fun b e => upd_ne _ _ _ e
    have ou : ∀ b, o b = .of t → upd o σ.n (.of t) b = .of t := fun b e => by rw [upd_ne _ _ _ (hO b e)]; exact e
    constructor
    · intro b e; rw [upd_ne _ _ _ (hC b e)]; exact h.cpub b e
    · intro a i b h3 (h4 : (upd σ.h σ.n v a).ref i = some b); rw [hh a (hC a h3)] at h4; exact h.ccl a i b h3 h4
    · intro a s h3 h4; show (upd σ.h σ.n v a).serial ≠ _; rw [hh a (hC a h3)]; exact h.cser a s h3 h4
    · exact h.cur.imp (ou _) id
    · intro a i b h3 (h4 : (upd σ.h σ.n v a).ref i = some b)
      rcases oi a _ h3 with rfl | ⟨h5, h6⟩
      · rw [upd_same] at h4; exact .inr (hv i b h4)
      · rw [hh a h5] at h4; exact (h.ref a i b h6 h4).imp (ou _) id
    · intro a s s' h3 (h4 : (upd σ.h σ.n v a).serial = some s') h5
      rcases oi a _ h3 with rfl | ⟨h6, h7⟩
      · rw [upd_same] at h4; exact Option.some.inj ((hvs s' h4).1.symm.trans h5)
      · rw [hh a h6] at h4; exact h.ser a s s' h7 h4 h5
    · intro a i b h3 (h4 : (upd σ.h σ.n v a).ref i = some b) h5
      have h6 : b ≠ σ.n := fun e => fr a i h3 (e ▸ h4)
      have h5 := ((oi b _ h5).resolve_left h6).2
      rcases oi a _ h3 with rfl | ⟨h7, h8⟩
      · rw [upd_same] at h4; have := h.cpub b (hv i b h4); rw [h5] at this; cases this
      · rw [hh a h7] at h4; exact h.up a i b h8 h4 h5
    · intro e; exact h.root ((oi _ _ e).resolve_left curn).2
    · exact fun e => ou _ (h.slotted e)
    · exact fun e => ou _ (h.got e)
    · exact fun e => ou _ (h.first e)
    · exact fun l i e => ou _ (h.slot l i e)
    · exact fun p e => ou _ (h.held p e)
    · intro q e
      have hq : q ≠ σ.n := (h.gone q e).1.elim (hO q) (hP q)
      rw [upd_ne _ _ _ hq]; exact h.gone q e
    · exact h.lt
    · exact h.out
  · intro a h3; exact ⟨by rw [upd_ne _ _ _ (hP a h3)]; exact h3, upd_ne _ _ _ (hP a h3)⟩
  · intro u hu a
    refine ⟨fun e => ⟨upd_ne _ _ _ (hJ a (by rw [e]; nofun)), rfl⟩, fun e => ?_, fun e => by rw [upd_ne _ _ _ (hJ a (by rw [e]; nofun))]; exact e⟩
    rcases oi a _ e with rfl | ⟨_, h4⟩
    · rw [upd_same] at e; cases e; exact absurd rfl hu
    · exact h4

/-- Makes something new, then does the next step. -/
theorem After.of_alloc {o1 : Addr → Own k} {σ1 σ2 : Sh V} {x'} (hf : Fair o o1 par par σ σ1 (some t)) (hn : σ.n ≤ σ1.n)
    (h1 : ∀ a, a < σ.n → o1 a = o a ∧ σ1.h a = σ.h a) (h : After o1 par σ1 t σ2 x') : After o par σ t σ2 x' := by
  obtain ⟨o', par', c', h2, h3, h4, h5, h6⟩ := h
  refine ⟨o', par', c', h2, ⟨fun a h7 => ?_, fun u hu a => ?_, Nat.le_trans hf.g h3.g⟩, h4, h5, fun a h7 h8 => ?_⟩
  · obtain ⟨h8, h9⟩ := hf.pub a h7
    obtain ⟨h10, h11⟩ := h3.pub a h8
    exact ⟨h10, h11.trans h9⟩
  · obtain ⟨h7, h8⟩ := hf.of u hu a
    obtain ⟨h9, h10⟩ := h3.of u hu a
    refine ⟨fun e => ?_, h10.trans h8⟩
    obtain ⟨h11, h12⟩ := h7 e; obtain ⟨h13, h14⟩ := h9 (h8.mpr e)
    exact ⟨h13.trans h11, h14.trans h12⟩
  · obtain ⟨h9, h10⟩ := h1 a h7
    rw [← h9]; exact h6 a (Nat.lt_of_lt_of_le h7 hn) (by rw [h10]; exact h8)

theorem Fair.refl : Fair o o par par σ σ (some t) := ⟨fun _ h => ⟨h, rfl⟩, fun _ _ _ => ⟨fun _ => ⟨rfl, rfl⟩, .rfl⟩, Nat.le_refl _⟩

/-- A step that does not change what is shared. -/
theorem Base.stay (hb : Base o σ) {x'} (h : Good o par c σ t x') : After o par σ t σ (some x') :=
  ⟨o, par, c, hb, .refl, fun _ e => by cases e; exact h, nofun, fun _ _ h => absurd rfl h⟩

theorem Good.own_of_ser (h : Good o par c σ t x) {a s} (hs : x.serial = some s) (ha : o a = .of t ∨ c a) (h1 : (σ.h a).serial = some s) : o a = .of t :=
  ha.resolve_right fun h2 => h.cser a s h2 hs h1
theorem Good.pub_of_ser (h : Good o par c σ t x) {a s s'} (hs : x.serial = some s) (ha : o a = .of t ∨ c a) (h1 : (σ.h a).serial = some s') (hne : s' ≠ s) : c a :=
  ha.resolve_left fun h2 => hne (h.ser a s s' h2 h1 hs)
theorem Good.child (h : Good o par c σ t x) {a i b} (ha : o a = .of t ∨ c a) (hr : (σ.h a).ref i = some b) : o b = .of t ∨ c b :=
  ha.elim (fun h1 => h.ref a i b h1 hr) fun h1 => .inr (h.ccl a i b h1 hr)
/-- If the child is its own, so is the parent. -/
theorem Good.parent (h : Good o par c σ t x) {a i b} (ha : o a = .of t ∨ c a) (hr : (σ.h a).ref i = some b) (hb : o b = .of t) : o a = .of t :=
  ha.resolve_right fun h1 => by have := h.cpub b (h.ccl a i b h1 hr); rw [hb] at this; cases this
theorem Good.look_cur (h : Good o par c σ t x) {p} (hp : KameOwn.look σ.h x = some p) (ho : o p = .of t) : o x.cur = .of t := by
  by_cases e : x.slot = none
  · unfold KameOwn.look at hp; rw [e] at hp; cases hp; exact ho
  · exact h.slotted e

/-- Replaces the packet `p` that the lookup is at with its copy `v`. -/
theorem Good.place (hb : Base o σ) (h : Good o par c σ t x) {p v f h' x'} (hp : KameOwn.look σ.h x = some p)
    (hv : Takes o c σ t x (some p) f v) (hvs : v.serial = none) (hpk : ∀ s sub, σ.h p ≠ .list s sub)
    (hg : ∀ q, x.gone = some q → o q = .of t → ∀ i, v.ref i ≠ some q) (he : put (upd σ.h σ.n v) x σ.n = some (h', x'))
    (b : Bool) : After o par σ t { σ with h := h', n := σ.n + 1 } (some (if b then { x' with slot := none, held := some σ.n } else { x' with held := none })) := by
  have hn : o σ.n = .junk := hb.new _ (Nat.le_refl _)
  unfold KameOwn.look at hp; unfold put at he
  cases e : x.slot with
  | none =>
    rw [e] at he hp; cases hp; cases he
    have := h.swapRoot hb e hv (by rw [hvs]; nofun) (held := if b then some σ.n else none) (by cases b <;> simp) hg
    cases b
    · obtain ⟨_, _, _, _, _, _⟩ := x; cases e; exact this
    · exact this
  | some li =>
    obtain ⟨l, i⟩ := li
    rw [e] at he hp
    have hl : o l = .of t := h.slot l i e
    have ln : l ≠ σ.n := fun e' => by rw [e', hn] at hl; cases hl
    dsimp only at he hp
    rw [upd_ne _ _ _ ln] at he
    split at he
    · next s sub hls =>
      cases he
      have := h.swap (w := .list s (upd sub i (some σ.n))) (held := if b then some σ.n else none) (gone := x.gone) (slot := if b then none else x.slot)
        hb hl (j := i) (.inl (upd_same ..)) (fun i' e' => by rw [hls]; exact upd_ne _ _ _ e') (by rw [hls]; rfl) (v := v) (f := f) (by rw [hp]; exact hv)
        (by rw [hvs]; nofun) (by rw [hp]; intro e'; cases e'; exact hpk _ _ hls) (by cases b <;> simp) (fun _ => h.slotted (by rw [e]; nofun))
        (fun l' i' e' => by
          cases b
          · refine ⟨e', ?_⟩
            have e' : x.slot = some (l', i') := e'
            rw [e] at e'; cases e'; rw [hp]; intro e'; cases e'; exact hpk _ _ hls
          · cases e')
        (by cases b <;> simp)
        (fun q hq => ⟨(h.gone q hq).1, fun ho => by
          obtain ⟨h1, h2⟩ := (h.gone q hq).2 ho
          have h3 : ∀ d i, o d = .of t → (σ.h d).ref i ≠ some q := fun d i h4 h5 => by have := h.up d i q h4 h5 ho; rw [h1] at this; cases this
          exact ⟨h2, h3 _ _ hl, hg q hq ho, fun d i h4 h5 => absurd h5 (h3 d i h4)⟩⟩)
      cases b <;> exact this
    · cases he

theorem Good.gone_free (h : Good o par c σ t x) {q} (hq : x.gone = some q) (ho : o q = .of t) {d i} (hd : o d = .of t) : (σ.h d).ref i ≠ some q := fun h5 => by
  have := h.up d i q hd h5 ho; rw [((h.gone q hq).2 ho).1] at this; cases this

theorem At.last' {h : Heap V} {a π b} (r : At h a π b) : (π = [] ∧ a = b) ∨ ∃ π' c i, π = π' ++ [i] ∧ At h a π' c ∧ (h c).ref i = some b := by
  induction r with
  | nil => exact .inl ⟨rfl, rfl⟩
  | @cons a i b π c h1 h2 ih =>
    rcases ih with ⟨rfl, rfl⟩ | ⟨π', d, j, rfl, h3, h4⟩
    · exact .inr ⟨[], a, i, rfl, .nil, h1⟩
    · exact .inr ⟨i :: π', d, j, rfl, .cons h1 h3, h4⟩
theorem At.last {h : Heap V} {a π b} (r : At h a π b) : a = b ∨ ∃ π' c i, At h a π' c ∧ (h c).ref i = some b := by
  induction r with
  | nil => exact .inl rfl
  | @cons a i b π c h1 h2 ih =>
    rcases ih with rfl | ⟨π', d, j, h3, h4⟩
    · exact .inr ⟨[], a, i, .nil, h1⟩
    · exact .inr ⟨i :: π', d, j, .cons h1 h3, h4⟩

open Classical in
/-- The end.  Others can now see what is in `S`; the rest is thrown away. -/
theorem finish (hb : Base o σ) {S : Addr → Prop} (hS : ∀ a i b, S a → (σ.h a).ref i = some b → S b ∧ (o b = .of t ∨ o b = .pub)) {out' : Addr → Prop}
    (ho : ∀ a, out' a → σ.out a ∨ (S a ∧ (o a = .of t ∨ o a = .pub))) : After o par σ t { σ with out := out' } none := by
  let o' : Addr → Own k := fun a => if o a = .of t then (if S a then .pub else .junk) else o a
  have h1 : ∀ a, o a ≠ .of t → o' a = o a := fun a h => ite_eq_right h
  have h2 : ∀ a, o a = .of t → S a → o' a = .pub := fun a h h' => (ite_eq_left h).trans (ite_eq_left h')
  have h3 : ∀ a, o a = .of t → ¬ S a → o' a = .junk := fun a h h' => (ite_eq_left h).trans (ite_eq_right h')
  have h4 : ∀ a, o a = .pub → o' a = .pub := fun a h => (h1 a (by rw [h]; nofun)).trans h
  have h5 : ∀ a, S a → (o a = .of t ∨ o a = .pub) → o' a = .pub := fun a h h' => h'.elim (fun h' => h2 a h' h) (h4 a)
  refine ⟨o', par, fun _ => False, ⟨fun a h => ?_, fun a s h h' => ?_, fun a i b h h' => ?_, fun a h => ?_⟩,
    ⟨fun a h => ⟨h4 a h, rfl⟩, fun u hu a => ⟨fun _ => ⟨rfl, rfl⟩, ?_⟩, Nat.le_refl _⟩, nofun, fun _ a => ?_, fun _ _ h => absurd rfl h⟩
  · have := hb.new a h; rw [h1 a (by rw [this]; nofun)]; exact this
  · refine hb.ser a s (fun e => h ?_) h'; rw [h1 a (by rw [e]; nofun)]; exact e
  · by_cases e : o a = .of t
    · by_cases e' : S a
      · obtain ⟨h6, h7⟩ := hS a i b e' h'; exact h5 b h6 h7
      · rw [h3 a e e'] at h; cases h
    · rw [h1 a e] at h; exact h4 b (hb.pub a i b h h')
  · rcases ho a h with h | ⟨h, h'⟩
    · exact h4 a (hb.out a h)
    · exact h5 a h h'
  · by_cases e : o a = .of t
    · refine ⟨fun e' => ?_, fun e' => by rw [e] at e'; cases e'; exact absurd rfl hu⟩
      by_cases h : S a
      · rw [h2 a e h] at e'; cases e'
      · rw [h3 a e h] at e'; cases e'
    · rw [h1 a e]
  · by_cases e : o a = .of t
    · by_cases h : S a
      · rw [h2 a e h]; nofun
      · rw [h3 a e h]; nofun
    · rw [h1 a e]; exact e

open Classical in
/-- It goes on holding, whatever the step. -/
theorem Good.act (hb : Base o σ) (h : Good o par c σ t x) {σ' x'} (ha : Act σ (some x) σ' x') : After o par σ t σ' x' := by
  cases ha with
  | enter => exact hb.stay { h with slotted := nofun, got := nofun, slot := nofun, held := nofun, out := nofun }
  | @touch _ s p y l m s' sub h' x' hs hl hp hls hne he =>
    have hop := h.look hl
    have r0 : (σ.h p).ref 0 = some y := by rw [hp]; rfl
    have r1 : (σ.h p).ref 1 = some l := by rw [hp]; rfl
    have hcl : c l := h.pub_of_ser hs (h.child hop r1) (by rw [hls]; rfl) hne
    have pn : p ≠ σ.n := fun e => by
      rcases hop with h1 | h1
      · rw [e, hb.new _ (Nat.le_refl _)] at h1; cases h1
      · have := h.cpub _ h1; rw [e, hb.new _ (Nat.le_refl _)] at this; cases this
    obtain ⟨b1, g1, f1, fr⟩ := h.alloc hb (v := .list s sub) (fun i b e => h.ccl l i b hcl (by rw [hls]; exact e))
      (fun s' e => by cases e; exact ⟨hs, h.lt s hs⟩)
    refine .of_alloc f1 (Nat.le_succ _) (fun a ha => ⟨upd_ne _ _ _ (Nat.ne_of_lt ha), upd_ne _ _ _ (Nat.ne_of_lt ha)⟩) ?_
    have hl1 : KameOwn.look (upd σ.h σ.n (.list s sub)) x = some p := by
      unfold KameOwn.look at hl ⊢
      cases e : x.slot with
      | none => rw [e] at hl; exact hl
      | some li =>
        rw [e] at hl; dsimp only at hl ⊢
        rw [upd_ne _ _ _ fun e' => ?_]; exact hl
        have := h.slot _ _ e; rw [e', hb.new _ (Nat.le_refl _)] at this; cases this
    have hp1 : upd σ.h σ.n (.list s sub) p = .packet y (some l) m := by rw [upd_ne _ _ _ pn]; exact hp
    have ty : ∀ i b, (Obj.packet (V := V) y (some σ.n) m).ref i = some b → (i = 0 ∧ b = y) ∨ (i = 1 ∧ b = σ.n) := by
      rintro (_ | _ | _) b e
      · cases e; exact .inl ⟨rfl, rfl⟩
      · cases e; exact .inr ⟨rfl, rfl⟩
      · cases e
    have yn : y ≠ σ.n := fun e => by
      rcases h.child hop r0 with h1 | h1
      · rw [e, hb.new _ (Nat.le_refl _)] at h1; cases h1
      · have := h.cpub _ h1; rw [e, hb.new _ (Nat.le_refl _)] at this; cases this
    exact g1.place b1 (f := id) (v := .packet y (some σ.n) m) hl1
      ⟨fun i b e => by
        rcases ty i b e with ⟨_, rfl⟩ | ⟨_, rfl⟩
        · exact (g1.child (g1.look hl1) (i := 0) (by show (upd σ.h σ.n (.list s sub) p).ref 0 = _; rw [hp1]; rfl)).symm
        · exact .inr (upd_same ..), fun _ _ e => e, fun i b e ho => by
        rcases ty i b e with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · have hr : (upd σ.h σ.n (.list s sub) p).ref 0 = some b := by rw [hp1]; rfl
          exact .inl ⟨p, rfl, g1.parent (g1.look hl1) hr ho, hr⟩
        · refine .inr ⟨fr, fun j e' => ?_⟩
          rcases ty j _ e' with ⟨_, e2⟩ | ⟨e2, _⟩
          · exact absurd e2.symm yn
          · exact e2⟩ rfl (by intro s' sub'; show upd σ.h σ.n (.list s sub) p ≠ _; rw [hp1]; nofun)
      (fun q hq ho i e => by
        rcases ty i q e with ⟨rfl, rfl⟩ | ⟨_, rfl⟩
        · have hr : (upd σ.h σ.n (.list s sub) p).ref 0 = some q := by rw [hp1]; rfl
          exact g1.gone_free hq ho (g1.parent (g1.look hl1) hr ho) hr
        · rcases (h.gone _ hq).1 with h1 | h1 <;> rw [hb.new _ (Nat.le_refl _)] at h1 <;> cases h1) he false
  | @missing _ s p y l m sub hs hl hp hls =>
    have hop := h.look hl
    have r1 : (σ.h p).ref 1 = some l := by rw [hp]; rfl
    have ho : o p = .of t := h.parent hop r1 (h.own_of_ser hs (h.child hop r1) (by rw [hls]; rfl))
    exact h.poke hb ho (by rw [hp]; rintro (_ | _ | _) <;> rfl) (by rw [hp]; rfl)
  | @down _ s p y l m sub i hs hl hp hls hi =>
    have hop := h.look hl
    have r1 : (σ.h p).ref 1 = some l := by rw [hp]; rfl
    have hol := h.own_of_ser hs (h.child hop r1) (by rw [hls]; rfl)
    have hc := h.look_cur hl (h.parent hop r1 hol)
    exact hb.stay { h with slotted := fun _ => hc, got := nofun, slot := fun _ _ e => by cases e; exact hol, held := nofun, out := nofun }
  | @copy _ s p y l m s' v h' x' hs hl hp hy hne he =>
    have hop := h.look hl
    refine h.place hb (f := id) hl ⟨fun i b e => ?_, fun _ _ e => e, fun i b e ho => ?_⟩ rfl (by intro s' sub'; rw [hp]; nofun) (fun q hq ho i e => ?_) he true
    · exact (h.child hop (i := i) (by rw [hp]; exact e)).symm
    · have hr : (σ.h p).ref i = some b := by rw [hp]; exact e
      exact .inl ⟨p, rfl, h.parent hop hr ho, hr⟩
    · have hr : (σ.h p).ref i = some q := by rw [hp]; exact e
      exact h.gone_free hq ho (h.parent hop hr ho) hr
  | @same _ s p y l m v hs hl hp hy =>
    have hop := h.look hl
    have r0 : (σ.h p).ref 0 = some y := by rw [hp]; rfl
    have ho := h.parent hop r0 (h.own_of_ser hs (h.child hop r0) (by rw [hy]; rfl))
    have hc := h.look_cur hl ho
    exact hb.stay { h with slotted := nofun, got := fun _ => hc, slot := nofun, held := fun _ e => by cases e; exact ho, out := fun _ => rfl }
  | @clone _ s p y l m s' v hs hh hp hy hne =>
    have ho := h.held p hh
    have hsl := h.out (by rw [hh]; nofun)
    have r0 : (σ.h p).ref 0 = some y := by rw [hp]; rfl
    have hcy := h.pub_of_ser hs (h.ref p 0 y ho r0) (by rw [hy]; rfl) hne
    have := h.swap (w := .packet σ.n l m) (v := .payload s v) (f := id) (j := 0) (slot := x.slot) (held := x.held) (gone := x.gone) hb ho (.inl rfl)
      (by rw [hp]; rintro (_ | _ | _) e; exact absurd rfl e; rfl; rfl) (by rw [hp]; rfl) ⟨nofun, fun _ _ e => e, nofun⟩
      (fun s' e => by cases e; exact ⟨hs, h.lt s hs⟩) (by rw [r0]; intro e; cases e; rw [hy] at hp; cases hp)
      (fun p' e => .inr ⟨h.held p' e, by rw [r0]; intro e'; cases e'; have := h.cpub _ hcy; rw [h.held _ e] at this; cases this⟩)
      h.got (by rw [hsl]; nofun) h.out
      (fun q hq => ⟨(h.gone q hq).1, fun hoq => ⟨((h.gone q hq).2 hoq).2, h.gone_free hq hoq ho, nofun, fun d i h4 h5 => absurd h5 (h.gone_free hq hoq h4)⟩⟩)
    exact this
  | @write _ s y π v v' hs hr hy =>
    have ho : o y = .of t := h.own_of_ser hs (hr.closed (P := fun a => o a = .of t ∨ c a) (fun a i b h1 h2 => h.child h1 h2) h.cur) (by rw [hy]; rfl)
    exact h.poke hb ho (by rw [hy]; intro; rfl) (by rw [hy]; rfl)
  | @edit _ s p y l m sub e b m' hs hh hp hl =>
    have ho := h.held p hh
    have hsl := h.out (by rw [hh]; nofun)
    have r1 : (σ.h p).ref 1 = l := by rw [hp]; rfl
    have hsub : ∀ i b, sub i = some b → ∃ l', l = some l' ∧ (σ.h l').ref i = some b := fun i b e => by
      unfold Lists at hl; split at hl
      · rw [hl] at e; cases e
      · obtain ⟨_, hl⟩ := hl; exact ⟨_, rfl, by rw [hl]; exact e⟩
    have hol : ∀ l', l = some l' → o l' = .of t ∨ c l' := fun l' e => h.ref p 1 l' ho (r1.trans e)
    have hlp : l ≠ some p := fun e => by
      subst e; obtain ⟨_, hl⟩ := hl; rw [hp] at hl; cases hl
    have hll : ∀ l' i, l = some l' → o l' = .of t → (σ.h l').ref i ≠ some l' := fun l' i e h1 h2 => by
      have := (h.up l' i l' h1 h2 h1).symm.trans (h.up p 1 l' ho (r1.trans e) h1)
      exact hlp (e.trans (congrArg some (Prod.mk.inj (Option.some.inj this)).1))
    have := h.swap (w := .packet y (if b then some σ.n else none) m') (v := .list s fun i => sub (e.from i)) (f := e.from) (j := 1) (slot := x.slot) (held := x.held)
      (gone := e.gone sub) hb ho (by cases b; exact .inr rfl; exact .inl rfl)
      (by rw [hp]; rintro (_ | _ | _) e; rfl; exact absurd rfl e; rfl) (by rw [hp]; rfl)
      (by
        rw [r1]
        refine ⟨fun i b e' => ?_, fun _ _ e' => e.from_inj e', fun i b e' hob => ?_⟩
        · obtain ⟨l', h1, h2⟩ := hsub _ b e'; exact (h.child (hol l' h1) h2).symm
        · obtain ⟨l', h1, h2⟩ := hsub _ b e'; exact .inl ⟨l', h1, h.parent (hol l' h1) h2 hob, h2⟩)
      (fun s' e => by cases e; exact ⟨hs, h.lt s hs⟩) (by rw [r1]; exact hlp)
      (fun p' e' => .inr ⟨h.held p' e', by rw [hh] at e'; cases e'; rw [r1]; exact hlp⟩)
      h.got (by rw [hsl]; nofun) h.out
      (fun q hq => by
        obtain ⟨j, h1, h2⟩ := e.gone_ne hq
        obtain ⟨l', h3, h4⟩ := hsub j q h1
        have h5 := h.child (hol l' h3) h4
        refine ⟨h5.imp id (h.cpub q), fun h6 => ?_⟩
        have h7 := h.parent (hol l' h3) h4 h6
        have h8 := h.up l' j q h7 h4 h6
        refine ⟨fun e' => ?_, ?_, fun i e' => ?_, fun d i h9 h10 => ?_⟩
        · rw [e', h.root (e' ▸ h6)] at h8; cases h8
        · rw [r1, h3]; intro e'; cases e'; exact hll _ _ h3 h6 h4
        · obtain ⟨l2, h9, h10⟩ := hsub _ q e'; rw [h3] at h9; cases h9
          exact h2 i (Prod.mk.inj (Option.some.inj ((h.up l' _ q h7 h10 h6).symm.trans h8))).2
        · rw [r1, h3, (Prod.mk.inj (Option.some.inj ((h.up d i q h9 h10 h6).symm.trans h8))).1])
    exact this
  | @root _ p y l m hh hc =>
    exact h.poke hb (h.got (by rw [hh]; nofun)) (by rw [hc]; rintro (_ | _ | _) <;> rfl) (by rw [hc]; rfl)
  | @fill _ s p y l m sub i q hs hh hp hls hi hq hqs =>
    have ho := h.held p hh
    have r1 : (σ.h p).ref 1 = some l := by rw [hp]; rfl
    have hol : o l = .of t := h.own_of_ser hs (h.ref p 1 l ho r1) (by rw [hls]; rfl)
    have hqp : ∀ π d, At σ.h q π d → o d = .pub := fun π d hd => hd.closed (P := fun a => o a = .pub) hb.pub (hq.pub hb)
    have ne : ∀ a, o a ≠ .of t → upd σ.h l (.list s (upd sub i (some q))) a = σ.h a := fun a ha => upd_ne _ _ _ fun e => ha (e ▸ hol)
    have np : ∀ a, o a = .pub → o a ≠ .of t := fun a e => by rw [e]; nofun
    let c' : Addr → Prop := fun a => c a ∨ ∃ π, At σ.h q π a
    have c'p : ∀ a, c' a → o a = .pub := fun a ha => ha.elim (h.cpub a) fun ⟨π, h1⟩ => hqp π a h1
    have rf : ∀ a j b, o a = .of t → (upd σ.h l (.list s (upd sub i (some q))) a).ref j = some b → (σ.h a).ref j = some b ∨ b = q := fun a j b h1 h2 => by
      by_cases e : a = l
      · subst e; rw [upd_same] at h2
        by_cases e' : j = i
        · subst e'; exact .inr (Option.some.inj ((upd_same ..).symm.trans h2)).symm
        · rw [hls]; exact .inl ((upd_ne sub i (some q) e').symm.trans h2)
      · rw [upd_ne _ _ _ e] at h2; exact .inl h2
    refine ⟨o, par, c', ⟨hb.new, fun a s' h1 h2 => ?_, fun a j b h1 h2 => ?_, hb.out⟩,
      ⟨fun a h1 => ⟨h1, ne a (np a h1)⟩, fun u hu a => ⟨fun h1 => ⟨ne a (by rw [h1]; intro e; cases e; exact hu rfl), rfl⟩, .rfl⟩, Nat.le_refl _⟩, ?_, nofun, ?_⟩
    · by_cases e : a = l
      · subst e; dsimp only at h2; rw [upd_same] at h2; cases h2; exact h.lt s hs
      · dsimp only at h2; rw [upd_ne _ _ _ e] at h2; exact hb.ser a s' h1 h2
    · dsimp only at h2; rw [ne a (np a h1)] at h2; exact hb.pub a j b h1 h2
    · rintro _ ⟨⟩
      exact { h with
        cpub := c'p
        ccl := fun a j b h1 h2 => by
          dsimp only at h2; rw [ne a (np a (c'p a h1))] at h2
          exact h1.imp (fun h1 => h.ccl a j b h1 h2) fun ⟨π, h3⟩ => ⟨_, h3.snoc h2⟩
        cser := fun a s' h1 h2 => by
          show (upd σ.h l _ a).serial ≠ _
          rw [ne a (np a (c'p a h1))]
          exact h1.elim (fun h1 => h.cser a s' h1 h2) fun ⟨π, h3⟩ => by rw [hs] at h2; cases h2; exact hqs π a h3
        cur := h.cur.imp id .inl
        ref := fun a j b h1 h2 => (rf a j b h1 h2).elim (fun h2 => (h.ref a j b h1 h2).imp id .inl) fun e => .inr (.inr ⟨[], e ▸ .nil⟩)
        ser := fun a s1 s2 h1 h2 h3 => by
          by_cases e : a = l
          · subst e; dsimp only at h2; rw [upd_same] at h2; cases h2; exact Option.some.inj (hs.symm.trans h3)
          · dsimp only at h2; rw [upd_ne _ _ _ e] at h2; exact h.ser a s1 s2 h1 h2 h3
        up := fun a j b h1 h2 h3 => (rf a j b h1 h2).elim (fun h2 => h.up a j b h1 h2 h3) fun e => by
          subst e; have := hqp [] _ .nil; rw [h3] at this; cases this }
    · intro a _ h1
      by_cases e : a = l
      · subst e; exact hol
      · exact absurd (upd_ne _ _ _ e) h1
  | @leave _ q hq =>
    obtain ⟨hq1, hq2⟩ := h.gone q hq
    have hR : ∀ π d, At σ.h q π d → o d = .of t ∨ o d = .pub := fun π d hd =>
      hd.closed (P := fun a => o a = .of t ∨ o a = .pub) (fun a i b h1 h2 => h1.elim (fun h1 => (h.ref a i b h1 h2).imp id (h.cpub b)) fun h1 => .inr (hb.pub a i b h1 h2)) hq1
    let o' : Addr → Own k := fun a => if (∃ π, At σ.h q π a) ∧ o a = .of t then .pub else o a
    have oi : ∀ a, (o' a = o a ∧ (o a = .of t → ¬ ∃ π, At σ.h q π a)) ∨ (o' a = .pub ∧ o a = .of t ∧ ∃ π, At σ.h q π a) := fun a => by
      by_cases e : (∃ π, At σ.h q π a) ∧ o a = .of t
      · exact .inr ⟨ite_eq_left e, e.2, e.1⟩
      · exact .inl ⟨ite_eq_right e, fun h1 h2 => e ⟨h2, h1⟩⟩
    have keep : ∀ a, o a = .of t → (¬ ∃ π, At σ.h q π a) → o' a = .of t := fun a h1 h2 => (ite_eq_right fun e => h2 e.1).trans h1
    have opub : ∀ a, o a = .pub → o' a = .pub := fun a h1 => (ite_eq_right fun e => by rw [h1] at e; cases e.2).trans h1
    have up : ∀ b, o b = .of t → (∃ π, At σ.h q π b) → b = q ∨ ∃ a i, o a = .of t ∧ (∃ π, At σ.h q π a) ∧ (σ.h a).ref i = some b := fun b h1 ⟨π, h2⟩ => by
      rcases h2.last with h2 | ⟨π', a, i, h3, h4⟩
      · exact .inl h2.symm
      · rcases hR _ _ h3 with h5 | h5
        · exact .inr ⟨a, i, h5, ⟨_, h3⟩, h4⟩
        · have := hb.pub a i b h5 h4; rw [h1] at this; cases this
    have hcur : o x.cur = .of t → o' x.cur = .of t := fun h1 => keep _ h1 fun h2 => by
      rcases up _ h1 h2 with e | ⟨a, i, h3, _, h4⟩
      · exact (hq2 (e ▸ h1)).2 e.symm
      · have := h.up a i _ h3 h4 h1; rw [h.root h1] at this; cases this
    refine ⟨o', par, c, ⟨fun a h1 => ?_, fun a s h1 h2 => ?_, fun a i b h1 h2 => ?_, fun a h1 => ?_⟩,
      ⟨fun a h1 => ⟨opub a h1, rfl⟩, fun u hu a => ⟨fun _ => ⟨rfl, rfl⟩, ?_⟩, Nat.le_refl _⟩, ?_, nofun, fun _ _ h1 => absurd rfl h1⟩
    · rcases oi a with ⟨e, _⟩ | ⟨_, e, _⟩
      · rw [e]; exact hb.new a h1
      · rw [hb.new a h1] at e; cases e
    · rcases oi a with ⟨e, _⟩ | ⟨_, e, _⟩
      · rw [e] at h1; exact hb.ser a s h1 h2
      · exact hb.ser a s (by rw [e]; nofun) h2
    · rcases oi a with ⟨e, _⟩ | ⟨_, e, π, h3⟩
      · rw [e] at h1; exact opub b (hb.pub a i b h1 h2)
      · rcases oi b with ⟨e', h4⟩ | ⟨e', _⟩
        · rw [e']; exact (hR _ b (h3.snoc h2)).resolve_left fun h5 => h4 h5 ⟨_, h3.snoc h2⟩
        · exact e'
    · rcases h1 with h1 | h1
      · exact opub a (hb.out a h1)
      · subst h1
        rcases hq1 with h1 | h1
        · exact ite_eq_left ⟨⟨[], .nil⟩, h1⟩
        · exact opub a h1
    · rcases oi a with ⟨e, _⟩ | ⟨e, e', _⟩
      · rw [e]
      · rw [e, e']; exact ⟨nofun, fun e => by cases e; exact absurd rfl hu⟩
    · rintro _ ⟨⟩
      have own : ∀ a, o' a = .of t → o a = .of t ∧ ¬ ∃ π, At σ.h q π a := fun a h1 => by
        rcases oi a with ⟨e, h2⟩ | ⟨e, _⟩
        · rw [e] at h1; exact ⟨h1, h2 h1⟩
        · rw [e] at h1; cases h1
      exact {
        cpub := fun a h1 => opub a (h.cpub a h1)
        ccl := h.ccl
        cser := h.cser
        cur := h.cur.imp hcur id
        ref := fun a i b h1 h2 => (h.ref a i b (own a h1).1 h2).imp (fun h3 => keep b h3 fun h4 => by
          rcases up b h3 h4 with e | ⟨a', i', h5, h6, h7⟩
          · subst e; have := h.up a i _ (own a h1).1 h2 h3; rw [(hq2 h3).1] at this; cases this
          · have := (h.up a i _ (own a h1).1 h2 h3).symm.trans (h.up a' i' _ h5 h7 h3)
            exact (own a h1).2 ((Prod.mk.inj (Option.some.inj this)).1 ▸ h6)) id
        ser := fun a s s' h1 => h.ser a s s' (own a h1).1
        up := fun a i b h1 h2 h3 => h.up a i b (own a h1).1 h2 (own b h3).1
        root := fun h1 => h.root (own _ h1).1
        slotted := nofun, got := nofun, slot := nofun, held := nofun, gone := nofun, out := nofun
        first := fun h1 => hcur (h.first h1)
        lt := h.lt }
  | @adopt _ y l m q y' l' m' hf hc hq hqp =>
    have ho := h.first hf
    have hl' : ∀ b, l' = some b → o b = .pub := fun b e => hb.pub q 1 b (hq.pub hb) (by rw [hqp]; exact e)
    have ne : ∀ a, o a ≠ .of t → upd σ.h x.cur (.packet y l' m') a = σ.h a := fun a ha => upd_ne _ _ _ fun e => ha (e ▸ ho)
    have np : ∀ a, o a = .pub → o a ≠ .of t := fun a e => by rw [e]; nofun
    have rf : ∀ a j b, (upd σ.h x.cur (.packet y l' m') a).ref j = some b → (σ.h a).ref j = some b ∨ o b = .pub := fun a j b h2 => by
      by_cases e : a = x.cur
      · subst e; rw [upd_same] at h2
        match j, h2 with
        | 0, h2 => exact .inl (by rw [hc]; exact h2)
        | 1, h2 => exact .inr (hl' b h2)
      · rw [upd_ne _ _ _ e] at h2; exact .inl h2
    refine ⟨o, par, fun a => o a = .pub, ⟨hb.new, fun a s' h1 h2 => ?_, fun a j b h1 h2 => ?_, hb.out⟩,
      ⟨fun a h1 => ⟨h1, ne a (np a h1)⟩, fun u hu a => ⟨fun h1 => ⟨ne a (by rw [h1]; intro e; cases e; exact hu rfl), rfl⟩, .rfl⟩, Nat.le_refl _⟩, ?_, nofun, ?_⟩
    · by_cases e : a = x.cur
      · subst e; dsimp only at h2; rw [upd_same] at h2; cases h2
      · dsimp only at h2; rw [upd_ne _ _ _ e] at h2; exact hb.ser a s' h1 h2
    · dsimp only at h2; rw [ne a (np a h1)] at h2; exact hb.pub a j b h1 h2
    · rintro _ ⟨⟩
      exact { h with
        cpub := fun _ h1 => h1
        ccl := fun a j b h1 h2 => by
          dsimp only at h2; rw [ne a (np a h1)] at h2; exact hb.pub a j b h1 h2
        cser := nofun
        cur := .inl ho
        ref := fun a j b h1 h2 => (rf a j b h2).elim (fun h2 => (h.ref a j b h1 h2).imp id (h.cpub b)) .inr
        ser := nofun
        up := fun a j b h1 h2 h3 => (rf a j b h2).elim (fun h2 => h.up a j b h1 h2 h3) fun e => by rw [h3] at e; cases e
        lt := nofun }
    · intro a _ h1
      by_cases e : a = x.cur
      · subst e; exact ho
      · exact absurd (upd_ne _ _ _ e) h1
  | commit =>
    have hR : ∀ π d, At σ.h x.cur π d → o d = .of t ∨ o d = .pub := fun π d hd =>
      (hd.closed (P := fun a => o a = .of t ∨ c a) (fun a i b h1 h2 => h.child h1 h2) h.cur).imp id (h.cpub d)
    exact finish hb (S := fun a => ∃ π, At σ.h x.cur π a) (fun a i b ⟨π, h1⟩ h2 => ⟨⟨_, h1.snoc h2⟩, hR _ b (h1.snoc h2)⟩)
      (fun a h1 => h1.imp id fun e => by subst e; exact ⟨⟨[], .nil⟩, hR _ _ .nil⟩)
  | quit => exact finish hb (S := fun _ => False) nofun (fun a h1 => .inl h1)
end

/-- What always holds for one transaction, in progress or not. -/
def Ok (o : Addr → Own k) (par : Addr → Option (Addr × Nat)) (σ : Sh V) (t : Fin k) (x : Option Tx) : Prop :=
  (x = none → ∀ a, o a ≠ .of t) ∧ ∀ y, x = some y → ∃ c, Good o par c σ t y

theorem act_after {o : Addr → Own k} {par σ t} {x x' : Option Tx} {σ' : Sh V} (hb : Base o σ) (h : Ok o par σ t x) (ha : Act σ x σ' x') :
    After o par σ t σ' x' := by
  cases x with
  | some x => obtain ⟨c, hg⟩ := h.2 x rfl; exact hg.act hb ha
  | none =>
    have hno := h.1 rfl
    cases ha with
    | @start a hs =>
      have hp := hs.pub hb
      refine ⟨o, par, fun a => o a = .pub, ⟨hb.new, fun a s h1 h2 => Nat.lt_succ_of_lt (hb.ser a s h1 h2), hb.pub, hb.out⟩,
        ⟨fun _ h => ⟨h, rfl⟩, fun _ _ _ => ⟨fun _ => ⟨rfl, rfl⟩, .rfl⟩, Nat.le_succ _⟩, ?_, nofun, fun _ _ h => absurd rfl h⟩
      rintro _ ⟨⟩
      exact {
        cpub := fun _ h => h
        ccl := hb.pub
        cser := fun a s h1 h2 h3 => by
          cases h2; exact Nat.lt_irrefl _ (hb.ser a _ (by rw [h1]; nofun) h3)
        cur := .inr hp
        ref := fun a _ _ h1 => absurd h1 (hno a)
        ser := fun a _ _ h1 => absurd h1 (hno a)
        up := fun a _ _ h1 => absurd h1 (hno a)
        root := fun h1 => absurd h1 (hno _)
        slotted := fun h => absurd rfl h
        got := fun h => absurd rfl h
        first := fun h => absurd rfl h
        slot := nofun, held := nofun, gone := nofun
        lt := fun s e => by cases e; exact Nat.lt_succ_self _
        out := fun _ => rfl }

theorem Good.unique {o : Addr → Own k} {par c} {σ : Sh V} {t x} (h : Good o par c σ t x) {a} (ha : o a = .of t) {π π'} (hp : At σ.h x.cur π a)
    (hp' : At σ.h x.cur π' a) : π = π' := by
  have key : ∀ m π a, π.length = m → o a = .of t → At σ.h x.cur π a → ∀ π', At σ.h x.cur π' a → π = π' := by
    have ok : ∀ {π a}, At σ.h x.cur π a → o a = .of t ∨ c a := fun hp => hp.closed (P := fun a => o a = .of t ∨ c a) (fun a i b h1 h2 => h.child h1 h2) h.cur
    intro m
    induction m with
    | zero =>
      intro π a e ha hp π' hp'
      have := List.length_eq_zero_iff.mp e; subst this
      cases hp
      rcases hp'.last' with ⟨rfl, _⟩ | ⟨π1, d, i, rfl, h3, h4⟩
      · rfl
      · have := h.up d i _ (h.parent (ok h3) h4 ha) h4 ha; rw [h.root ha] at this; cases this
    | succ m ih =>
      intro π a e ha hp π' hp'
      rcases hp.last' with ⟨rfl, _⟩ | ⟨π1, d, i, rfl, h3, h4⟩
      · cases e
      · have hd := h.parent (ok h3) h4 ha
        have h5 := h.up d i a hd h4 ha
        rcases hp'.last' with ⟨rfl, h6⟩ | ⟨π2, d', i', rfl, h6, h7⟩
        · rw [← h6, h.root (h6 ▸ ha)] at h5; cases h5
        · have := h5.symm.trans (h.up d' i' a (h.parent (ok h6) h7 ha) h7 ha)
          obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj this)
          rw [ih π1 d (by simpa using e) hd h3 π2 h6]
  exact key _ π a rfl ha hp π' hp'

theorem Sh.Seen.keep {o : Addr → Own k} {σ σ' : Sh V} (hb : Base o σ) (hh : ∀ a, o a = .pub → σ'.h a = σ.h a) (ho : ∀ a, σ.out a → σ'.out a)
    {a} (h : σ.Seen a) : σ'.h a = σ.h a ∧ σ'.Seen a := by
  refine ⟨hh a (h.pub hb), ?_⟩
  obtain ⟨r, π, h1, h2⟩ := h
  refine ⟨r, π, ho r h1, ?_⟩
  have hr := hb.out r h1
  clear h1
  induction h2 with
  | nil => exact .nil
  | cons h3 _ ih => exact .cons (by rw [hh _ hr]; exact h3) (ih (hb.pub _ _ _ hr h3))

theorem Act.out {σ σ' : Sh V} {x x'} (h : Act σ x σ' x') {a} (ha : σ.out a) : σ'.out a := by
  cases h <;> first | exact ha | exact .inl ha

/-- What always holds, for the whole. -/
theorem step_ok {s s' : State V k} (hs : Step s s') {o : Addr → Own k} {par} (hb : Base o s.sh) (hi : ∀ t, Ok o par s.sh t (s.tx t)) :
    ∃ o' par', Base o' s'.sh ∧ (∀ t, Ok o' par' s'.sh t (s'.tx t)) ∧ (∀ a, o a = .pub → s'.sh.h a = s.sh.h a) ∧ ∀ a, s.sh.out a → s'.sh.out a := by
  cases hs with
  | @act σ σ' τ x' t ha =>
    obtain ⟨o', par', c', h1, h2, h3, h4, _⟩ := act_after hb (hi t) ha
    refine ⟨o', par', h1, fun u => ?_, fun a h => (h2.pub a h).2, fun a h => ha.out h⟩
    by_cases e : u = t
    · subst e; dsimp only; rw [upd_same]; exact ⟨h4, fun y hy => ⟨c', h3 y hy⟩⟩
    · dsimp only; rw [upd_ne _ _ _ e]
      have e' : some u ≠ some t := fun h => e (Option.some.inj h)
      refine ⟨fun hn a ha => (hi u).1 hn a ((h2.of u e' a).2.mp ha), fun y hy => ?_⟩
      obtain ⟨c, hg⟩ := (hi u).2 y hy
      exact ⟨c, hg.other e' h2⟩
  | @make σ τ v hr hv =>
    have hn : o σ.n = .junk := hb.new _ (Nat.le_refl _)
    have ne : ∀ a, o a ≠ .junk → a ≠ σ.n := fun a h e => h (e ▸ hn)
    have oi : ∀ a w, upd o σ.n .pub a = w → (a = σ.n ∧ w = .pub) ∨ (a ≠ σ.n ∧ o a = w) := fun a w e => by
      by_cases e' : a = σ.n
      · subst e'; rw [upd_same] at e; exact .inl ⟨rfl, e.symm⟩
      · rw [upd_ne _ _ _ e'] at e; exact .inr ⟨e', e⟩
    have hf : Fair o (upd o σ.n .pub) par par σ { h := upd σ.h σ.n v, n := σ.n + 1, g := σ.g + 1, out := fun a => σ.out a ∨ a = σ.n } none :=
      ⟨fun a h => by have := ne a (by rw [h]; nofun); exact ⟨by rw [upd_ne _ _ _ this]; exact h, upd_ne _ _ _ this⟩,
       fun u _ a => ⟨fun h => ⟨upd_ne _ _ _ (ne a (by rw [h]; nofun)), rfl⟩, fun h => ((oi a _ h).resolve_left (by rintro ⟨_, h⟩; cases h)).2,
         fun h => by rw [upd_ne _ _ _ (ne a (by rw [h]; nofun))]; exact h⟩, Nat.le_succ _⟩
    refine ⟨upd o σ.n .pub, par, ⟨fun a (h : σ.n + 1 ≤ a) => ?_, fun a s h1 h2 => ?_, fun a i b h1 h2 => ?_, fun a h1 => ?_⟩, fun u => ?_,
      fun a h => (hf.pub a h).2, fun a h => .inl h⟩
    · rw [upd_ne _ _ _ fun e => Nat.lt_irrefl _ (e ▸ h)]; exact hb.new a (Nat.le_of_succ_le h)
    · by_cases e : a = σ.n
      · subst e; dsimp only at h2; rw [upd_same] at h2; exact Nat.lt_succ_of_le (hv s h2)
      · dsimp only at h2; rw [upd_ne _ _ _ e] at h2 h1; exact Nat.lt_succ_of_lt (hb.ser a s h1 h2)
    · have : o b = .pub := by
        rcases oi a _ h1 with ⟨rfl, _⟩ | ⟨e, h3⟩
        · dsimp only at h2; rw [upd_same] at h2; exact (hr i b h2).pub hb
        · dsimp only at h2; rw [upd_ne _ _ _ e] at h2; exact hb.pub a i b h3 h2
      exact (hf.pub b this).1
    · rcases h1 with h1 | rfl
      · exact (hf.pub a (hb.out a h1)).1
      · exact upd_same ..
    · refine ⟨fun h a h' => (hi u).1 h a ((hf.of u nofun a).2.mp h'), fun y hy => ?_⟩
      obtain ⟨c, hg⟩ := (hi u).2 y hy
      exact ⟨c, hg.other (t := none) nofun hf⟩

theorem Run.inv {s : State V k} (h : Run s) : ∃ o par, Base o s.sh ∧ ∀ t, Ok (k := k) o par s.sh t (s.tx t) := by
  induction h with
  | init => exact ⟨fun _ => .junk, fun _ => none, ⟨fun _ _ => rfl, fun _ _ h => absurd rfl h, nofun, nofun⟩, fun _ => ⟨fun _ _ => nofun, nofun⟩⟩
  | step _ hs ih =>
    obtain ⟨o, par, hb, hi⟩ := ih
    obtain ⟨o', par', h1, h2, _⟩ := step_ok hs hb hi
    exact ⟨o', par', h1, h2⟩

theorem Run.step_seen {s s' : State V k} (h : Run s) (hs : Step s s') {a} (ha : s.sh.Seen a) : s'.sh.h a = s.sh.h a ∧ s'.sh.Seen a := by
  obtain ⟨o, par, hb, hi⟩ := h.inv
  obtain ⟨_, _, _, _, h3, h4⟩ := step_ok hs hb hi
  exact ha.keep hb h3 h4

end KameOwn
