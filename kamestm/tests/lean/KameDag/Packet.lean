import KameDag.Model
/-!
Proof (1): packets alone.  No need to read this; Lean checks it.
-/
namespace KameDag

variable {n : Nat} {α : Type}

@[simp] theorem upd_same {ι β} [DecidableEq ι] (f : ι → β) (i : ι) (x : β) : upd f i x i = x := by
  simp [upd]
theorem upd_ne {ι β} [DecidableEq ι] (f : ι → β) {i j : ι} (x : β) (h : j ≠ i) :
    upd f i x j = f j := by simp [upd, h]

/-- The slot has a packet. -/
abbrev Slot.isPkt (s : Slot n α) : Prop := ∃ q, s = .pkt q

theorem slot_cases (s : Slot n α) : s = .no ∨ s = .null ∨ ∃ q, s = .pkt q := by
  cases s <;> simp

theorem Packet.eta (q : Packet n α) : .mk q.val q.missing q.stamp q.sub = q := by cases q; rfl

@[simp] theorem mark_val {q : Packet n α} {b} : (q.mark b).val = q.val := rfl
@[simp] theorem mark_missing {q : Packet n α} {b} : (q.mark b).missing = b := rfl
@[simp] theorem mark_stamp {q : Packet n α} {b} : (q.mark b).stamp = 0 := rfl
@[simp] theorem mark_sub {q : Packet n α} {b} : (q.mark b).sub = q.sub := rfl
@[simp] theorem set_val {q : Packet n α} {c s} : (q.set c s).val = q.val := rfl
@[simp] theorem set_missing {q : Packet n α} {c s} : (q.set c s).missing = q.missing := rfl
@[simp] theorem set_stamp {q : Packet n α} {c s} : (q.set c s).stamp = 0 := rfl
@[simp] theorem set_sub {q : Packet n α} {c s} : (q.set c s).sub = upd q.sub c s := rfl
@[simp] theorem setVal_val {q : Packet n α} {v} : (q.setVal v).val = v := rfl
@[simp] theorem setVal_missing {q : Packet n α} {v} : (q.setVal v).missing = q.missing := rfl
@[simp] theorem setVal_stamp {q : Packet n α} {v} : (q.setVal v).stamp = 0 := rfl
@[simp] theorem setVal_sub {q : Packet n α} {v} : (q.setVal v).sub = q.sub := rfl

theorem kid_iff {q : Packet n α} {c : Fin n} : q.kid c = true ↔ q.sub c ≠ .no := by
  unfold Packet.kid; split <;> simp_all
theorem kid_false {q : Packet n α} {c : Fin n} : q.kid c = false ↔ q.sub c = .no := by
  unfold Packet.kid; split <;> simp_all
theorem kid_pkt {q s : Packet n α} {c : Fin n} (h : q.sub c = .pkt s) : q.kid c = true := by
  rw [kid_iff, h]; nofun
@[simp] theorem mark_kid {q : Packet n α} {b} : (q.mark b).kid = q.kid := rfl
@[simp] theorem setVal_kid {q : Packet n α} {v} : (q.setVal v).kid = q.kid := rfl
theorem set_kid {q : Packet n α} {c : Fin n} {s : Slot n α} :
    (q.set c s).kid = upd q.kid c (match s with | .no => false | _ => true) := by
  funext d; by_cases h : d = c
  · subst h; cases s <;> simp [Packet.kid]
  · simp [Packet.kid, upd_ne _ _ h]

theorem hasKids_iff {q : Packet n α} : q.hasKids = true ↔ ∃ c, q.kid c = true := by
  simp [Packet.hasKids, List.any_eq_true, List.mem_finRange]
theorem hasKids_false {q : Packet n α} : q.hasKids = false ↔ ∀ c, q.kid c = false := by
  rw [← Bool.not_eq_true, hasKids_iff]; simp

theorem slot_null {q : Packet n α} {c : Fin n} (h : q.kid c = true) (h' : ∀ s, q.sub c ≠ .pkt s) :
    q.sub c = .null := by
  rcases slot_cases (q.sub c) with e | e | ⟨s, e⟩
  · exact absurd e (kid_iff.mp h)
  · exact e
  · exact absurd e (h' s)

/-- Induction on packets. -/
theorem Packet.ind {P : Packet n α → Prop} (h : ∀ q, (∀ c s, q.sub c = .pkt s → P s) → P q) (q) : P q := by
  refine Packet.rec (motive_1 := P) (motive_2 := fun s => ∀ q, s = .pkt q → P q) ?_ ?_ ?_ ?_ q
  · intro v m t f ih; exact h _ fun c s e => ih c s e
  · intro q h; cases h
  · intro q h; cases h
  · intro q ih q' h; cases h; exact ih

theorem markKids_val {q : Packet n α} : q.markKids.val = q.val := by unfold Packet.markKids; split <;> rfl
theorem markKids_sub {q : Packet n α} : q.markKids.sub = q.sub := by unfold Packet.markKids; split <;> rfl
theorem markKids_kid {q : Packet n α} : q.markKids.kid = q.kid := by unfold Packet.markKids; split <;> rfl
theorem markKids_stamp {q : Packet n α} : q.markKids = q ∨ q.markKids.stamp = 0 := by
  unfold Packet.markKids; split
  · exact .inr rfl
  · exact .inl rfl
theorem markKids_missing {q : Packet n α} {c} (h : q.kid c = true) : q.markKids.missing = true := by
  unfold Packet.markKids; rw [ite_eq_left (hasKids_iff.mpr ⟨c, h⟩)]; rfl
/-! ## Paths -/

@[simp] theorem get_nil {q : Packet n α} : q.get [] = some q := by cases q; rfl
theorem get_cons {q : Packet n α} {c path} : q.get (c :: path) = match q.sub c with
    | .pkt s => s.get path | _ => none := by cases q; rfl
theorem get_cons_pkt {q s : Packet n α} {c path} (h : q.sub c = .pkt s) : q.get (c :: path) = s.get path := by
  rw [get_cons, h]
theorem get_cons_some {q r : Packet n α} {c path} (h : q.get (c :: path) = some r) :
    ∃ s, q.sub c = .pkt s ∧ s.get path = some r := by
  rw [get_cons] at h; split at h
  · exact ⟨_, by assumption, h⟩
  · cases h

theorem get_append {q : Packet n α} {l l'} : q.get (l ++ l') = (q.get l).bind (·.get l') := by
  induction l generalizing q with
  | nil => simp
  | cons c l ih =>
    simp only [List.cons_append, get_cons]
    split
    · exact ih
    · rfl

theorem get_snoc {q r : Packet n α} {l c} {s} (h : q.get l = some r) (h' : r.sub c = .pkt s) :
    q.get (l ++ [c]) = some s := by
  rw [get_append, h]; simp [get_cons, h']

theorem dest_append {x : Fin n} {l l'} : dest x (l ++ l') = dest (dest x l) l' := by
  induction l generalizing x with
  | nil => rfl
  | cons c l ih => exact ih
@[simp] theorem dest_nil {x : Fin n} : dest x [] = x := rfl
@[simp] theorem dest_cons {x c : Fin n} {l} : dest x (c :: l) = dest c l := rfl
@[simp] theorem dest_snoc {x c : Fin n} {l} : dest x (l ++ [c]) = c := by rw [dest_append]; rfl

/-! ## Well-formed packets -/

/-- In the packet `q` of `x`, every node of a null slot has its packet elsewhere in `q`. -/
def Gate (x : Fin n) (q : Packet n α) : Prop :=
  ∀ l r c, q.get l = some r → r.sub c = .null → ∃ l' r', q.get l' = some r' ∧ dest x l' = c

/-- Where `missing` is not set, nothing is missing indeed. -/
def WF (x : Fin n) (q : Packet n α) : Prop :=
  ∀ l r, q.get l = some r → r.missing = false → Gate (dest x l) r

theorem WF.gate {x} {q : Packet n α} (h : WF x q) (hm : q.missing = false) : Gate x q := h [] q (by simp) hm
theorem WF.get {x} {q r : Packet n α} {l} (h : WF x q) (e : q.get l = some r) : WF (dest x l) r := fun l' r' e' hm => by
  rw [← dest_append]; exact h (l ++ l') r' (by rw [get_append, e]; exact e') hm
theorem WF.sub {x} {q s : Packet n α} {c} (h : WF x q) (e : q.sub c = .pkt s) : WF c s :=
  h.get (l := [c]) (by rw [get_cons_pkt e]; simp)
theorem WF.mk {x} {q : Packet n α} (h0 : q.missing = false → Gate x q) (h1 : ∀ c s, q.sub c = .pkt s → WF c s) :
    WF x q := fun l r e hm => by
  cases l with
  | nil => simp at e; subst e; exact h0 hm
  | cons c l => obtain ⟨s, e1, e2⟩ := get_cons_some e; exact h1 c s e1 l r e2 hm
/-- A `missing` packet is well-formed if the packets in it are. -/
theorem WF.of_missing {x} {q : Packet n α} (hm : q.missing = true) (h : ∀ c s, q.sub c = .pkt s → WF c s) :
    WF x q := .mk (fun h => by rw [hm] at h; cases h) h
theorem get_of_sub {q q' : Packet n α} (h : q'.sub = q.sub) (c l) : q'.get (c :: l) = q.get (c :: l) := by
  rw [get_cons, get_cons, h]
theorem Gate.of_sub {x} {q q' : Packet n α} (h : Gate x q) (e : q'.sub = q.sub) : Gate x q' := fun l r c h1 h2 => by
  have key : ∀ {l r}, q.get l = some r → ∃ r', q'.get l = some r' := fun {l r} h => by
    cases l with
    | nil => exact ⟨q', by simp⟩
    | cons d l => exact ⟨r, by rw [get_of_sub e]; exact h⟩
  have : ∃ l' r', q.get l' = some r' ∧ dest x l' = c := by
    cases l with
    | nil => simp at h1; subst h1; exact h [] q c (by simp) (e ▸ h2)
    | cons d l => exact h (d :: l) r c (by rw [← get_of_sub e]; exact h1) h2
  obtain ⟨l', r', h3, h4⟩ := this
  obtain ⟨r2, h5⟩ := key h3; exact ⟨l', r2, h5, h4⟩
/-- It stays well-formed if the slots are the same and `missing` was not cleared. -/
theorem WF.of_sub {x} {q q' : Packet n α} (h : WF x q) (e : q'.sub = q.sub) (hm : q'.missing = false → q.missing = false) :
    WF x q' := .mk (fun h' => (h.gate (hm h')).of_sub e) fun _ _ h' => h.sub (e ▸ h')
theorem WF.markKids {x} {q : Packet n α} (h : WF x q) : WF x q.markKids := by
  unfold Packet.markKids; split
  · exact h.of_sub rfl nofun
  · exact h
theorem WF.no_kids {x} {q : Packet n α} (h : ∀ c, q.sub c = .no) : WF x q :=
  .mk (fun _ l r c h1 h2 => by
    cases l with
    | nil => simp at h1; subst h1; rw [h] at h2; cases h2
    | cons d l => obtain ⟨s, e, _⟩ := get_cons_some h1; rw [h] at e; cases e) fun c s e => by rw [h] at e; cases e

/-- Every node is at one place at most in the packet `q` of `x`. -/
def Once (x : Fin n) (q : Packet n α) : Prop :=
  ∀ l l' r r', q.get l = some r → q.get l' = some r' → dest x l = dest x l' → l = l'

theorem Once.sub {x c : Fin n} {q s : Packet n α} (h : Once x q) (e : q.sub c = .pkt s) : Once c s :=
  fun l l' r r' h1 h2 hd => by
    have := h (c :: l) (c :: l') r r' (by rwa [get_cons_pkt e]) (by rwa [get_cons_pkt e]) hd
    exact (List.cons.inj this).2

/-! ## Changing the stamps -/

theorem renew_nil {k} {q : Packet n α} : q.renew k [] = .mk q.val q.missing k q.sub := by cases q; rfl
theorem renew_cons_pkt {k} {q s : Packet n α} {c path} (h : q.sub c = .pkt s) :
    q.renew k (c :: path) = .mk q.val q.missing k (upd q.sub c (.pkt (s.renew k path))) := by
  cases q with | mk v m t f => simp only [Packet.sub] at h; simp [Packet.renew, h, Packet.val, Packet.missing, Packet.sub]
theorem renew_cons_not {k} {q : Packet n α} {c path} (h : ∀ s, q.sub c ≠ .pkt s) :
    q.renew k (c :: path) = .mk q.val q.missing k q.sub := by
  cases q with | mk v m t f =>
    simp only [Packet.sub] at h; simp only [Packet.renew, Packet.val, Packet.missing, Packet.sub]

theorem renew_val {k} {q : Packet n α} {l} : (q.renew k l).val = q.val := by
  cases l with
  | nil => rw [renew_nil]; rfl
  | cons c l =>
    by_cases h : ∃ s, q.sub c = .pkt s
    · obtain ⟨s, h⟩ := h; rw [renew_cons_pkt h]; rfl
    · rw [renew_cons_not fun s e => h ⟨s, e⟩]; rfl
theorem renew_missing {k} {q : Packet n α} {l} : (q.renew k l).missing = q.missing := by
  cases l with
  | nil => rw [renew_nil]; rfl
  | cons c l =>
    by_cases h : ∃ s, q.sub c = .pkt s
    · obtain ⟨s, h⟩ := h; rw [renew_cons_pkt h]; rfl
    · rw [renew_cons_not fun s e => h ⟨s, e⟩]; rfl
theorem renew_stamp {k} {q : Packet n α} {l} : (q.renew k l).stamp = k := by
  cases l with
  | nil => rw [renew_nil]; rfl
  | cons c l =>
    by_cases h : ∃ s, q.sub c = .pkt s
    · obtain ⟨s, h⟩ := h; rw [renew_cons_pkt h]; rfl
    · rw [renew_cons_not fun s e => h ⟨s, e⟩]; rfl
/-- The slots are the same, apart from the stamps of the packets in them. -/
theorem renew_sub {k} {q : Packet n α} {l} (c : Fin n) : (q.renew k l).sub c = q.sub c ∨
    ∃ s l', l = c :: l' ∧ q.sub c = .pkt s ∧ (q.renew k l).sub c = .pkt (s.renew k l') := by
  cases l with
  | nil => rw [renew_nil]; exact .inl rfl
  | cons d l =>
    by_cases h : ∃ s, q.sub d = .pkt s
    · obtain ⟨s, h⟩ := h
      rw [renew_cons_pkt h]
      by_cases e : c = d
      · subst e; exact .inr ⟨s, l, rfl, h, by simp [Packet.sub]⟩
      · exact .inl (upd_ne _ _ e)
    · rw [renew_cons_not fun s e => h ⟨s, e⟩]; exact .inl rfl
theorem renew_kid {k} {q : Packet n α} {l} : (q.renew k l).kid = q.kid := by
  funext c
  rcases renew_sub (k := k) (q := q) (l := l) c with h | ⟨s, l', _, h, h'⟩
  · simp only [Packet.kid, h]
  · simp only [Packet.kid, h, h']

/-- Changing the stamps does not change what is where. -/
theorem renew_get {k} {q r : Packet n α} {l l'} (h : (q.renew k l).get l' = some r) :
    ∃ r0, q.get l' = some r0 ∧ (r = r0 ∨ (r.stamp = k ∧ ∃ l2, l = l' ++ l2 ∧ r = r0.renew k l2)) := by
  induction l' generalizing q l with
  | nil => simp at h; exact ⟨q, by simp, .inr ⟨h ▸ renew_stamp, l, rfl, h.symm⟩⟩
  | cons c l' ih =>
    obtain ⟨s, h1, h2⟩ := get_cons_some h
    rcases renew_sub (k := k) (q := q) (l := l) c with e | ⟨s0, l0, rfl, e, e'⟩
    · rw [e] at h1; exact ⟨r, by rwa [get_cons_pkt h1], .inl rfl⟩
    · rw [e'] at h1; cases h1
      obtain ⟨r0, h3, h4⟩ := ih h2
      refine ⟨r0, by rwa [get_cons_pkt e], h4.imp id ?_⟩
      rintro ⟨h5, l2, rfl, h6⟩; exact ⟨h5, l2, rfl, h6⟩
theorem renew_get' {k} {q r0 : Packet n α} {l l'} (h : q.get l' = some r0) :
    ∃ r, (q.renew k l).get l' = some r := by
  induction l' generalizing q l with
  | nil => exact ⟨_, get_nil⟩
  | cons c l' ih =>
    obtain ⟨s, h1, h2⟩ := get_cons_some h
    rcases renew_sub (k := k) (q := q) (l := l) c with e | ⟨s0, l0, rfl, e, e'⟩
    · exact ⟨r0, by rwa [get_cons_pkt (e.trans h1)]⟩
    · rw [h1] at e; cases e; obtain ⟨r, h⟩ := ih (l := l0) h2; exact ⟨r, by rwa [get_cons_pkt e']⟩

theorem renew_at {k} {l} : ∀ {q r : Packet n α}, q.get l = some r →
    (q.renew k l).get l = some (.mk r.val r.missing k r.sub) := by
  induction l with
  | nil => intro q r h; simp at h; subst h; rw [renew_nil]; exact get_nil
  | cons c l ih =>
    intro q r h
    obtain ⟨s, h1, h2⟩ := get_cons_some h
    rw [renew_cons_pkt h1]
    have : (Packet.mk q.val q.missing k (upd q.sub c (.pkt (s.renew k l)))).sub c = .pkt (s.renew k l) := upd_same ..
    rw [get_cons_pkt this]; exact ih h2

theorem Gate.renew {x k} {q : Packet n α} (h : Gate x q) (l) : Gate x (q.renew k l) := fun l1 r c h1 h2 => by
  obtain ⟨r0, h3, h4⟩ := renew_get h1
  have h5 : r0.sub c = .null := by
    rcases h4 with rfl | ⟨_, l2, _, rfl⟩
    · exact h2
    · rcases renew_sub (k := k) (q := r0) (l := l2) c with e | ⟨_, _, _, _, e⟩
      · exact e ▸ h2
      · rw [e] at h2; cases h2
  obtain ⟨l', r', h6, h7⟩ := h l1 r0 c h3 h5
  obtain ⟨r2, h8⟩ := renew_get' (k := k) (l := l) h6
  exact ⟨l', r2, h8, h7⟩
theorem WF.renew {x k} {q : Packet n α} (h : WF x q) (l) : WF x (q.renew k l) := fun l1 r h1 hm => by
  obtain ⟨r0, h3, h4⟩ := renew_get h1
  rcases h4 with rfl | ⟨_, l2, _, rfl⟩
  · exact h l1 r h3 hm
  · rw [renew_missing] at hm; exact (h l1 r0 h3 hm).renew l2
theorem Once.renew {k} {x : Fin n} {q : Packet n α} {l} (h : Once x (q.renew k l)) : Once x q :=
  fun l1 l2 r1 r2 h1 h2 hd => by
    obtain ⟨_, h1⟩ := renew_get' (k := k) (l := l) h1
    obtain ⟨_, h2⟩ := renew_get' (k := k) (l := l) h2
    exact h _ _ _ _ h1 h2 hd

/-! ## The values seen -/

theorem findSome_congr {β γ : Type} {l : List β} {f g : β → Option γ} (h : ∀ x ∈ l, f x = g x) :
    l.findSome? f = l.findSome? g := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [List.findSome?_cons]
    rw [h a (.head _), ih fun x hx => h x (.tail _ hx)]

theorem find_eq {q : Packet n α} {d x : Fin n} : q.find d x = if d = x then some q.val else
    (List.finRange n).findSome? fun c => (q.sub c).find d c := by cases q; rw [Packet.find]; rfl

/-- A value seen is the payload at the end of a path. -/
theorem find_some {d : Fin n} {v : α} (q : Packet n α) : ∀ x, q.find d x = some v →
    ∃ l r, q.get l = some r ∧ dest x l = d ∧ r.val = v := by
  refine Packet.rec (motive_1 := fun q => ∀ x, q.find d x = some v →
      ∃ l r, q.get l = some r ∧ dest x l = d ∧ r.val = v)
    (motive_2 := fun s => ∀ c, s.find d c = some v → ∃ q, s = .pkt q ∧
      ∃ l r, q.get l = some r ∧ dest c l = d ∧ r.val = v) ?_ ?_ ?_ ?_ q
  · intro w m t f ih x h
    rw [find_eq] at h
    split at h
    · rename_i e; cases h; exact ⟨[], _, get_nil, e.symm, rfl⟩
    · obtain ⟨c, _, h⟩ := List.exists_of_findSome?_eq_some h
      obtain ⟨s, e, l, r, h1, h2, h3⟩ := ih c c h
      exact ⟨c :: l, r, by rw [get_cons_pkt (q := .mk w m t f) e]; exact h1, h2, h3⟩
  · intro c h; simp [Slot.find] at h
  · intro c h; simp [Slot.find] at h
  · intro q ih c h; exact ⟨q, rfl, ih c (by simpa [Slot.find] using h)⟩

theorem find_isSome {l} : ∀ {q r : Packet n α} {x : Fin n}, q.get l = some r → (q.find (dest x l) x).isSome := by
  induction l with
  | nil => intro q r x _; rw [find_eq]; simp
  | cons c l ih =>
    intro q r x h
    obtain ⟨s, h1, h2⟩ := get_cons_some h
    rw [find_eq]; split
    · rfl
    · rw [List.findSome?_isSome_iff]
      exact ⟨c, List.mem_finRange c, by rw [h1]; simpa [Slot.find] using ih (x := c) h2⟩

theorem renew_find {k} {d : Fin n} (q : Packet n α) : ∀ x l, (q.renew k l).find d x = q.find d x := by
  refine Packet.rec (motive_1 := fun q => ∀ x l, (q.renew k l).find d x = q.find d x)
    (motive_2 := fun s => ∀ q, s = .pkt q → ∀ x l, (q.renew k l).find d x = q.find d x) ?_ ?_ ?_ ?_ q
  · intro w m t f ih x l
    rw [find_eq, find_eq, renew_val]
    split
    · rfl
    · refine findSome_congr fun c _ => ?_
      rcases renew_sub (k := k) (q := .mk w m t f) (l := l) c with h | ⟨s, l', _, h, h'⟩
      · rw [h]
      · rw [h, h']; simpa [Slot.find] using ih c s h c l'
  · intro q h; cases h
  · intro q h; cases h
  · intro q ih q' h; cases h; exact ih

/-! ## `gate` -/

theorem nulls_get {ok : Fin n → Bool} {l} : ∀ {q r : Packet n α}, q.nulls ok = true → q.get l = some r →
    ∀ c, r.sub c = .null → ok c = true := by
  have step : ∀ {q : Packet n α}, q.nulls ok = true → ∀ c, (q.sub c).nulls ok c = true := fun {q} h c => by
    cases q with | mk v m t f =>
    simp only [Packet.nulls, List.all_eq_true] at h; exact h c (List.mem_finRange c)
  induction l with
  | nil =>
    intro q r h e c hc
    simp at e; subst e
    have := step h c; rw [hc] at this; simpa [Slot.nulls] using this
  | cons d l ih =>
    intro q r h e c hc
    obtain ⟨s, h1, h2⟩ := get_cons_some e
    have := step h d; rw [h1] at this
    exact ih (by simpa [Slot.nulls] using this) h2 c hc

theorem gate_spec {q : Packet n α} {x : Fin n} (h : q.gate x = true) : Gate x q := fun l r c h1 h2 => by
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (nulls_get (ok := fun c => (q.view x c).isSome) h h1 c h2)
  obtain ⟨l', r', h3, h4, _⟩ := find_some q x hv
  exact ⟨l', r', h3, h4⟩

/-! ## `write` -/

section
variable [DecidableEq α]
theorem write_slot {g : Fin n → α} {c} {s : Slot n α} : s.write g c = match s with
    | .pkt q => .pkt (q.write g c) | s => s := by cases s <;> simp [Slot.write]

theorem write_spec {g : Fin n → α} {x : Fin n} {q : Packet n α} : (q.write g x = q ∨ (q.write g x).stamp = 0) ∧
    (q.write g x).val = g x ∧ (q.write g x).missing = q.missing ∧
    ∀ c, (q.write g x).sub c = (q.sub c).write g c := by
  cases q with | mk v m s f =>
  rw [Packet.write]
  split
  · rename_i h
    have h' := h
    injection h' with h1 _ _ h4
    exact ⟨.inl rfl, h1.symm, rfl, fun c => (congrFun h4 c).symm⟩
  · exact ⟨.inr rfl, rfl, rfl, fun _ => rfl⟩
end

section
variable [DecidableEq α]
theorem write_get {g : Fin n → α} {l} : ∀ {x} {q : Packet n α},
    (q.write g x).get l = (q.get l).map (·.write g (dest x l)) := by
  induction l with
  | nil => intro x q; simp
  | cons c l ih =>
    intro x q
    rw [get_cons, get_cons, write_spec.2.2.2 c, write_slot]
    rcases slot_cases (q.sub c) with h | h | ⟨s, h⟩
    · simp [h]
    · simp [h]
    · simp [h, ih]
theorem WF.write {g : Fin n → α} {x} {q : Packet n α} (h : WF x q) : WF x (q.write g x) := fun l r h1 hm => by
  rw [write_get] at h1
  cases h0 : q.get l with
  | none => rw [h0] at h1; cases h1
  | some r0 =>
    rw [h0] at h1; cases h1
    rw [write_spec.2.2.1] at hm
    intro l1 r1 c h2 h3
    rw [write_get] at h2
    cases h4 : r0.get l1 with
    | none => rw [h4] at h2; cases h2
    | some r2 =>
      rw [h4] at h2; cases h2
      rw [write_spec.2.2.2 c, write_slot] at h3
      have h5 : r2.sub c = .null := by
        rcases slot_cases (r2.sub c) with e | e | ⟨s, e⟩
        · rw [e] at h3; cases h3
        · exact e
        · rw [e] at h3; cases h3
      obtain ⟨l', r', h6, h7⟩ := h l r0 h0 hm l1 r2 c h4 h5
      exact ⟨l', _, by rw [write_get, h6]; rfl, h7⟩
end

/-! ## How the writes and the changes have changed a packet -/

/-- The packet of node `b` went from `q` to `q'`.  `g` is the new values and `K` the new children.
`R` is the released nodes: (parent, child, the packet to leave).  Stamps from `N` on are new. -/
inductive From (N : Nat) (R : List (Fin n × Fin n × Packet n α)) (g : Fin n → α)
    (K : Fin n → Fin n → Bool) : Fin n → Packet n α → Packet n α → Prop
  | intro {b q q'} (t : Fin n → Packet n α) : (q' = q ∨ q'.stamp = 0 ∨ N ≤ q'.stamp) → q'.val = g b →
      q'.kid = K b → (∀ c s, q.sub c = .pkt s → From N R g K c s (t c)) →
      (∀ c s, q.sub c = .pkt s → q'.sub c = .pkt (t c) ∨ ((∀ s', q'.sub c ≠ .pkt s') ∧ (b, c, t c) ∈ R)) →
      (∀ c s', q'.sub c = .pkt s' → ∃ s, q.sub c = .pkt s) → From N R g K b q q'

section
variable {N : Nat} {R R' : List (Fin n × Fin n × Packet n α)} {g : Fin n → α}
  {K K' : Fin n → Fin n → Bool} {b : Fin n} {q q' : Packet n α}

theorem From.mk (h1 : q' = q ∨ q'.stamp = 0 ∨ N ≤ q'.stamp) (h2 : q'.val = g b) (h3 : q'.kid = K b)
    (h4 : ∀ c s, q.sub c = .pkt s → (∃ s', q'.sub c = .pkt s' ∧ From N R g K c s s') ∨
      ((∀ s', q'.sub c ≠ .pkt s') ∧ ∃ k, (b, c, k) ∈ R ∧ From N R g K c s k))
    (h5 : ∀ c s', q'.sub c = .pkt s' → ∃ s, q.sub c = .pkt s) : From N R g K b q q' := by
  have key : ∀ c, ∃ t, ∀ s, q.sub c = .pkt s → From N R g K c s t ∧
      (q'.sub c = .pkt t ∨ ((∀ s', q'.sub c ≠ .pkt s') ∧ (b, c, t) ∈ R)) := by
    intro c
    by_cases h : ∃ s, q.sub c = .pkt s
    · obtain ⟨s, h⟩ := h
      rcases h4 c s h with ⟨t, e, f⟩ | ⟨e, t, m, f⟩
      · exact ⟨t, fun s' h' => by rw [h] at h'; cases h'; exact ⟨f, .inl e⟩⟩
      · exact ⟨t, fun s' h' => by rw [h] at h'; cases h'; exact ⟨f, .inr ⟨e, m⟩⟩⟩
    · exact ⟨q, fun s h' => absurd ⟨s, h'⟩ h⟩
  have key := Classical.axiomOfChoice key
  obtain ⟨t, ht⟩ := key
  exact .intro t h1 h2 h3 (fun c s h => (ht c s h).1) (fun c s h => (ht c s h).2) h5

theorem From.stamp (h : From N R g K b q q') : q' = q ∨ q'.stamp = 0 ∨ N ≤ q'.stamp := by cases h; assumption
theorem From.val (h : From N R g K b q q') : q'.val = g b := by cases h; assumption
theorem From.kid (h : From N R g K b q q') : q'.kid = K b := by cases h; assumption
theorem From.slot (h : From N R g K b q q') {c s} (e : q.sub c = .pkt s) :
    (∃ s', q'.sub c = .pkt s' ∧ From N R g K c s s') ∨
      ((∀ s', q'.sub c ≠ .pkt s') ∧ ∃ k, (b, c, k) ∈ R ∧ From N R g K c s k) := by
  cases h with | intro t _ _ _ h1 h2 _ => exact (h2 c s e).imp (fun h => ⟨_, h, h1 c s e⟩) fun h => ⟨h.1, _, h.2, h1 c s e⟩
theorem From.back (h : From N R g K b q q') {c s'} (e : q'.sub c = .pkt s') : ∃ s, q.sub c = .pkt s := by
  cases h with | intro _ _ _ _ _ _ h => exact h c s' e

/-- A place in the new packet is also a place in the old one. -/
theorem From.get {l} : ∀ {b} {q q' r' : Packet n α}, From N R g K b q q' → q'.get l = some r' →
    ∃ r, q.get l = some r ∧ From N R g K (dest b l) r r' := by
  induction l with
  | nil => intro b q q' r' h e; simp at e; exact ⟨q, by simp, e ▸ h⟩
  | cons c l ih =>
    intro b q q' r' h e
    obtain ⟨s', h1, h2⟩ := get_cons_some e
    obtain ⟨s, h3⟩ := h.back h1
    rcases h.slot h3 with ⟨s2, h4, h5⟩ | ⟨h4, _⟩
    · rw [h1] at h4; cases h4
      obtain ⟨r, h6, h7⟩ := ih h5 h2
      exact ⟨r, by rwa [get_cons_pkt h3], h7⟩
    · exact absurd h1 (h4 s')

/-- `K` and `R` may be changed where they do not matter. -/
theorem From.mono (h : From N R g K b q q') (hR : ∀ x ∈ R, x ∈ R') :
    (∀ l r, q.get l = some r → K' (dest b l) = K (dest b l)) → From N R' g K' b q q' := by
  induction h with
  | @intro b q q' t h1 h2 h3 _ h4 h5 ih =>
    intro hK
    have hK' : ∀ c s, q.sub c = .pkt s → ∀ l r, s.get l = some r → K' (dest c l) = K (dest c l) :=
      fun c s e l r h => hK (c :: l) r (by rwa [get_cons_pkt e])
    exact .intro t h1 h2 (h3.trans (hK [] q (by simp)).symm) (fun c s e => ih c s e (hK' c s e))
      (fun c s e => (h4 c s e).imp id fun h => ⟨h.1, hR _ h.2⟩) h5

/-- Changing the stamps of the old packet does not change how the new one relates to it. -/
theorem From.renew {k} {l} : ∀ {b} {q q' : Packet n α}, From N R g K b q q' →
    (∀ l1 l2 r', l = l1 ++ l2 → q'.get l1 = some r' → r'.stamp = 0) →
    (∀ l1 c l2 r, l = l1 ++ c :: l2 → q'.get l1 = some r → ∃ s, r.sub c = .pkt s) →
    From N R g K b (q.renew k l) q' := by
  induction l with
  | nil =>
    intro b q q' h h0 _
    rw [renew_nil]
    exact .mk (.inr (.inl (h0 [] [] q' rfl (by simp)))) h.val h.kid (fun _ _ e => h.slot e) (fun _ _ e => h.back e)
  | cons d l ih =>
    intro b q q' h h0 hp
    have h0' := h0 [] (d :: l) q' rfl (by simp)
    obtain ⟨s', hs'⟩ := hp [] d l q' rfl (by simp)
    obtain ⟨s, hs⟩ := h.back hs'
    rw [renew_cons_pkt hs]
    refine .mk (.inr (.inl h0')) h.val h.kid (fun c s1 e => ?_) (fun c s1 e => ?_)
    · by_cases hc : c = d
      · subst hc
        simp only [Packet.sub, upd_same] at e; cases e
        rcases h.slot hs with ⟨s2, h6, h7⟩ | ⟨h6, _⟩
        · rw [hs'] at h6; cases h6
          exact .inl ⟨s', hs', ih h7 (fun l1 l2 r' e h => h0 (c :: l1) l2 r' (by rw [e]; rfl) (by rwa [get_cons_pkt hs']))
            (fun l1 c' l2 r e h => hp (c :: l1) c' l2 r (by rw [e]; rfl) (by rwa [get_cons_pkt hs']))⟩
        · exact absurd hs' (h6 s')
      · have e : q.sub c = .pkt s1 := (upd_ne q.sub _ hc).symm.trans e
        exact h.slot e
    · by_cases hc : c = d
      · subst hc; exact ⟨_, upd_same ..⟩
      · obtain ⟨s2, h'⟩ := h.back e
        exact ⟨s2, (upd_ne q.sub _ hc).trans h'⟩
end

/-! ### Editing the end of a path -/

theorem edit_nil {h : Packet n α → Option (Packet n α)} {q : Packet n α} : q.edit h [] = h q := by
  cases q; rfl
theorem edit_cons {h : Packet n α → Option (Packet n α)} {q q' : Packet n α} {c path}
    (e : q.edit h (c :: path) = some q') : ∃ s s', q.sub c = .pkt s ∧ s.edit h path = some s' ∧
      q' = (q.set c (.pkt s')).mark true := by
  cases q with | mk v m t f =>
  simp only [Packet.edit, Packet.sub] at e ⊢
  split at e
  · rename_i s hs
    cases h' : s.edit h path with
    | none => rw [h'] at e; cases e
    | some s' => rw [h'] at e; cases e; exact ⟨s, s', hs, h', rfl⟩
  · cases e

theorem edit_get {h : Packet n α → Option (Packet n α)} {path} : ∀ {q q' : Packet n α},
    q.edit h path = some q' → ∃ r r', q.get path = some r ∧ h r = some r' ∧ q'.get path = some r' := by
  induction path with
  | nil => intro q q' e; rw [edit_nil] at e; exact ⟨q, q', by simp, e, by simp⟩
  | cons c path ih =>
    intro q q' e
    obtain ⟨s, s', h1, h2, rfl⟩ := edit_cons e
    obtain ⟨r, r', h3, h4, h5⟩ := ih h2
    exact ⟨r, r', by rwa [get_cons_pkt h1], h4, by rwa [get_cons_pkt (s := s') (by simp)]⟩

/-- Every packet on the way is a new copy. -/
theorem edit_stamp {h : Packet n α → Option (Packet n α)} (hh : ∀ r r', h r = some r' → r'.stamp = 0) {path} :
    ∀ {q q' : Packet n α}, q.edit h path = some q' → ∀ l1 l2 r', path = l1 ++ l2 →
      q'.get l1 = some r' → r'.stamp = 0 := by
  induction path with
  | nil =>
    intro q q' e l1 l2 r' hl hg
    rw [edit_nil] at e; obtain ⟨rfl, rfl⟩ := List.append_eq_nil_iff.mp hl.symm
    simp at hg; subst hg; exact hh _ _ e
  | cons c path ih =>
    intro q q' e l1 l2 r' hl hg
    obtain ⟨s, s', h1, h2, rfl⟩ := edit_cons e
    cases l1 with
    | nil => simp at hg; subst hg; rfl
    | cons d l1 =>
      obtain ⟨hd, hl'⟩ := List.cons.inj hl
      subst hd
      rw [get_cons_pkt (s := s') (by simp)] at hg
      exact ih h2 l1 l2 r' hl' hg

theorem edit_path {h : Packet n α → Option (Packet n α)} {path} {q q' : Packet n α}
    (e : q.edit h path = some q') (l1 c l2 r) (hl : path = l1 ++ c :: l2) (hg : q'.get l1 = some r) :
    ∃ s, r.sub c = .pkt s := by
  obtain ⟨_, r', _, _, h3⟩ := edit_get e
  rw [hl, get_append, hg] at h3
  obtain ⟨s, h, _⟩ := get_cons_some h3
  exact ⟨s, h⟩

theorem edit_wf {h : Packet n α → Option (Packet n α)} {path} :
    ∀ {x} {q q' : Packet n α}, (∀ r r', WF (dest x path) r → h r = some r' → WF (dest x path) r') →
      WF x q → q.edit h path = some q' → WF x q' := by
  induction path with
  | nil => intro x q q' hh hq e; rw [edit_nil] at e; exact hh _ _ hq e
  | cons c path ih =>
    intro x q q' hh hq e
    obtain ⟨s, s', h1, h2, rfl⟩ := edit_cons e
    refine .of_missing rfl fun d t e => ?_
    simp only [mark_sub, set_sub] at e
    by_cases hd : d = c
    · subst hd; rw [upd_same] at e; cases e; exact ih hh (hq.sub h1) h2
    · rw [upd_ne _ _ hd] at e; exact hq.sub e

/-- Only the node `p` at the end of the path has changed: its children are now `κ`, and the packets of the
released ones are in `R'`. -/
theorem From.edit {N : Nat} {R R' : List (Fin n × Fin n × Packet n α)} {g : Fin n → α}
    {K : Fin n → Fin n → Bool} {κ : Fin n → Bool} {h : Packet n α → Option (Packet n α)}
    (hR : ∀ x ∈ R, x ∈ R') {path} : ∀ {b} {q q' q'' : Packet n α}, From N R g K b q q' → Once b q →
    q'.edit h path = some q'' →
    (∀ r r', q'.get path = some r → h r = some r' → r'.stamp = 0 ∧ r'.val = r.val ∧ r'.kid = κ ∧
      (∀ c s, r'.sub c = .pkt s → r.sub c = .pkt s) ∧
      (∀ c s, r.sub c = .pkt s → r'.sub c = .pkt s ∨ ((∀ s', r'.sub c ≠ .pkt s') ∧ (dest b path, c, s) ∈ R'))) →
    From N R' g (upd K (dest b path) κ) b q q'' := by
  induction path with
  | nil =>
    intro b q q' q'' hf ho e hh
    rw [edit_nil] at e
    obtain ⟨h1, h2, h3, h4, h5⟩ := hh q' q'' (by simp) e
    -- the nodes below are not `b`
    have low : ∀ c s s', q.sub c = .pkt s → From N R g K c s s' → From N R' g (upd K (dest b []) κ) c s s' :=
      fun c s s' hc hs => hs.mono hR fun l r hl => upd_ne _ _ fun he => by
        have := ho (c :: l) [] r q (by rwa [get_cons_pkt hc]) (by simp) he
        cases this
    refine .mk (.inr (.inl h1)) (h2.trans hf.val) (h3.trans (upd_same K b κ).symm) (fun c s hc => ?_) (fun c s' hc => hf.back (h4 c s' hc))
    rcases hf.slot hc with ⟨s', h6, h7⟩ | ⟨h6, k, h7, h8⟩
    · rcases h5 c s' h6 with h9 | ⟨h9, h10⟩
      · exact .inl ⟨s', h9, low c s s' hc h7⟩
      · exact .inr ⟨h9, s', h10, low c s s' hc h7⟩
    · exact .inr ⟨fun s' h => h6 s' (h4 c s' h), k, hR _ h7, low c s k hc h8⟩
  | cons d path ih =>
    intro b q q' q'' hf ho e hh
    obtain ⟨t, t', ht, e', rfl⟩ := edit_cons e
    obtain ⟨u, hu⟩ := hf.back ht
    have hft : From N R g K d u t := by
      rcases hf.slot hu with ⟨s', h6, h7⟩ | ⟨h6, _⟩
      · rw [ht] at h6; cases h6; exact h7
      · exact absurd ht (h6 t)
    have hrec := ih hft (ho.sub hu) e' (fun r r' h1 h2 => hh r r' (by rwa [get_cons_pkt ht]) h2)
    obtain ⟨r0, r0', hg0, _, _⟩ := edit_get e'
    obtain ⟨r1, hg1, _⟩ := hft.get hg0
    have hg1 : q.get (d :: path) = some r1 := by rwa [get_cons_pkt hu]
    have hbp : b ≠ dest d path := fun he => by
      have := ho [] (d :: path) q r1 (by simp) hg1 he; cases this
    have low : ∀ c s s', c ≠ d → q.sub c = .pkt s → From N R g K c s s' →
        From N R' g (upd K (dest d path) κ) c s s' :=
      fun c s s' hcd hc hs => hs.mono hR fun l r hl => upd_ne _ _ fun he => by
        have := ho (c :: l) (d :: path) r r1 (by rwa [get_cons_pkt hc]) hg1 he
        exact hcd (List.cons.inj this).1
    refine .mk (.inr (.inl rfl)) hf.val ?_ (fun c s hc => ?_) (fun c s' hc => ?_)
    · rw [mark_kid, set_kid, dest_cons, upd_ne _ _ hbp, ← hf.kid]
      funext c; by_cases hc : c = d
      · subst hc; simp [kid_pkt ht]
      · simp [upd_ne _ _ hc]
    · by_cases hcd : c = d
      · subst hcd; rw [hu] at hc; cases hc
        exact .inl ⟨t', by simp, hrec⟩
      · simp only [mark_sub, set_sub, upd_ne _ _ hcd]
        rcases hf.slot hc with ⟨s', h6, h7⟩ | ⟨h6, k, h7, h8⟩
        · exact .inl ⟨s', h6, low c s s' hcd hc h7⟩
        · exact .inr ⟨h6, k, hR _ h7, low c s k hcd hc h8⟩
    · by_cases hcd : c = d
      · subst hcd; exact ⟨u, hu⟩
      · simp only [mark_sub, set_sub, upd_ne _ _ hcd] at hc; exact hf.back hc

/-- Nothing has changed. -/
theorem From.write [DecidableEq α] {N : Nat} {g : Fin n → α} {K : Fin n → Fin n → Bool} (q : Packet n α) :
    ∀ {b}, (∀ l r, q.get l = some r → r.kid = K (dest b l)) → From N [] g K b q (q.write g b) := by
  induction q using Packet.ind with
  | h q ih =>
    intro b hK
    obtain ⟨h1, h2, h3, h4⟩ := write_spec (g := g) (x := b) (q := q)
    refine .mk (h1.imp id .inl) h2 ?_ (fun d s e => ?_) (fun d s' e => ?_)
    · refine Eq.trans ?_ (hK [] q (by simp))
      funext d; simp only [Packet.kid, h4 d, write_slot]
      cases q.sub d <;> rfl
    · exact .inl ⟨s.write g d, by rw [h4 d, e, write_slot], ih d s e fun l r h => hK (d :: l) r (by rwa [get_cons_pkt e])⟩
    · rw [h4 d, write_slot] at e
      split at e
      · exact ⟨_, by assumption⟩
      · rename_i h; exact absurd e (h s')

theorem From.same {k : Nat} {g : Fin n → α} {K : Fin n → Fin n → Bool} (q : Packet n α) :
    ∀ {b}, (∀ l r, q.get l = some r → r.kid = K (dest b l) ∧ r.val = g (dest b l)) → From k [] g K b q q := by
  induction q using Packet.ind with
  | h q ih =>
    intro b hK
    have h0 := hK [] q (by simp)
    exact .mk (.inl rfl) h0.2 h0.1 (fun c s e => .inl ⟨s, e, ih c s e
      fun l r h => hK (c :: l) r (by rwa [get_cons_pkt e])⟩) (fun _ s e => ⟨s, e⟩)

/-- Only the stamps have changed. -/
theorem From.of_renew {k : Nat} {g : Fin n → α} {K : Fin n → Fin n → Bool} (q : Packet n α) :
    ∀ {b l}, (∀ l r, q.get l = some r → r.kid = K (dest b l) ∧ r.val = g (dest b l)) →
      From k [] g K b q (q.renew k l) := by
  induction q using Packet.ind with
  | h q ih =>
    intro b l hK
    have h0 := hK [] q (by simp)
    refine .mk (.inr (.inr (by rw [renew_stamp]; exact Nat.le_refl _))) (renew_val.trans h0.2) (renew_kid.trans h0.1)
      (fun d s e => ?_) (fun d s' e => ?_)
    · have h2 : ∀ l r, s.get l = some r → r.kid = K (dest d l) ∧ r.val = g (dest d l) :=
        fun l r h => hK (d :: l) r (by rwa [get_cons_pkt e])
      rcases renew_sub (k := k) (q := q) (l := l) d with h | ⟨s0, l', _, h, h'⟩
      · exact .inl ⟨s, h.trans e, .same s h2⟩
      · rw [e] at h; cases h; exact .inl ⟨_, h', ih d s e h2⟩
    · rcases renew_sub (k := k) (q := q) (l := l) d with h | ⟨s0, l', _, h, h'⟩
      · exact ⟨s', h ▸ e⟩
      · exact ⟨s0, h⟩

theorem From.markKids {N : Nat} {R : List (Fin n × Fin n × Packet n α)} {g : Fin n → α} {K : Fin n → Fin n → Bool}
    {b} {q q' : Packet n α} (h : From N R g K b q q') : From N R g K b q q'.markKids := by
  refine .mk ?_ (markKids_val.trans h.val) (markKids_kid.trans h.kid) (fun c s e => ?_) (fun c s e => ?_)
  · rcases markKids_stamp (q := q') with e | e
    · rw [e]; exact h.stamp
    · exact .inr (.inl e)
  · rw [markKids_sub]; exact h.slot e
  · rw [markKids_sub] at e; exact h.back e

theorem markKids_get {q r : Packet n α} {l} (h : q.markKids.get l = some r) :
    ∃ r0, q.get l = some r0 ∧ r.sub = r0.sub ∧ (r = r0 ∨ r.stamp = 0) := by
  cases l with
  | nil =>
    simp at h; subst h
    exact ⟨q, by simp, markKids_sub, markKids_stamp⟩
  | cons c l =>
    obtain ⟨s, h1, h2⟩ := get_cons_some h
    rw [markKids_sub] at h1
    exact ⟨r, by rwa [get_cons_pkt h1], rfl, .inl rfl⟩

/-- A place after the edit was there before it.  No packet is added. -/
theorem edit_back {h : Packet n α → Option (Packet n α)}
    (hh : ∀ r r', h r = some r' → ∀ c s, r'.sub c = .pkt s → r.sub c = .pkt s) {path} :
    ∀ {q q' : Packet n α}, q.edit h path = some q' → ∀ l r', q'.get l = some r' →
      ∃ r, q.get l = some r ∧ ∀ c s', r'.sub c = .pkt s' → ∃ s, r.sub c = .pkt s := by
  induction path with
  | nil =>
    intro q q' e l r' hl
    rw [edit_nil] at e
    cases l with
    | nil => simp at hl; subst hl; exact ⟨q, by simp, fun c s h' => ⟨s, hh _ _ e c s h'⟩⟩
    | cons c l =>
      obtain ⟨s, h1, h2⟩ := get_cons_some hl
      exact ⟨r', by rwa [get_cons_pkt (hh _ _ e c s h1)], fun c s h => ⟨s, h⟩⟩
  | cons d path ih =>
    intro q q' e l r' hl
    obtain ⟨s, s', h1, h2, rfl⟩ := edit_cons e
    cases l with
    | nil =>
      simp at hl; subst hl
      refine ⟨q, by simp, fun c t h => ?_⟩
      by_cases hc : c = d
      · subst hc; exact ⟨s, h1⟩
      · exact ⟨t, (upd_ne q.sub _ hc).symm.trans h⟩
    | cons c l =>
      obtain ⟨t, h3, h4⟩ := get_cons_some hl
      by_cases hc : c = d
      · subst hc
        have : s' = t := by simpa using h3
        subst this
        obtain ⟨r, h5, h6⟩ := ih h2 l r' h4
        exact ⟨r, by rwa [get_cons_pkt h1], h6⟩
      · have h3 : q.sub c = .pkt t := (upd_ne q.sub _ hc).symm.trans h3
        exact ⟨r', by rwa [get_cons_pkt h3], fun c s h => ⟨s, h⟩⟩

end KameDag
