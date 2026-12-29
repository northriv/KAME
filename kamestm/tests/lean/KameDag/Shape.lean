import KameDag.Packet
import KameDag.Spec
/-!
Proof (2): how the writes and the changes alter the thread's own packet.  Shared memory does not appear.
No need to read this; Lean checks it.
-/
namespace KameDag

variable {n : Nat} {α : Type}

/-- The child `c` of the node at the end of the path `l`, with its packet. -/
abbrev Item (n : Nat) (α : Type) := List (Fin n) × Fin n × Packet n α

/-- The packet at the end of the path `l` is `r`.  It is inside `q`, or inside a child in `E`. -/
def At (q : Packet n α) (E : List (Item n α)) (l : List (Fin n)) (r : Packet n α) : Prop :=
  q.get l = some r ∨ ∃ l1 c k l2, (l1, c, k) ∈ E ∧ l = l1 ++ c :: l2 ∧ k.get l2 = some r

section
variable {q r r1 r2 k : Packet n α} {E E' : List (Item n α)} {l l1 l2 : List (Fin n)} {c : Fin n}

theorem get_snoc_iff : q.get (l ++ [c]) = some r ↔ ∃ r1, q.get l = some r1 ∧ r1.sub c = .pkt r := by
  constructor
  · intro h
    rw [get_append] at h
    cases h0 : q.get l with
    | none => rw [h0] at h; cases h
    | some r0 =>
      rw [h0] at h
      obtain ⟨s, h1, h2⟩ := get_cons_some (show r0.get (c :: []) = some r from h)
      simp at h2; exact ⟨r0, rfl, h2 ▸ h1⟩
  · rintro ⟨r1, h1, h2⟩; exact get_snoc h1 h2

/-- Induction on lists that grow at the end. -/
theorem snoc_ind {β : Type} {P : List β → Prop} (h0 : P []) (h1 : ∀ l c, P l → P (l ++ [c])) (l) : P l := by
  have : ∀ i, ∀ l : List β, l.length = i → P l := by
    intro i
    induction i with
    | zero => intro l h; rw [List.length_eq_zero_iff.mp h]; exact h0
    | succ i ih =>
      intro l h
      rcases List.eq_nil_or_concat l with rfl | ⟨l', c, rfl⟩
      · cases h
      · rw [List.concat_eq_append] at *; exact h1 _ _ (ih _ (by simpa using h))
  exact this _ l rfl

theorem At.nil : At q E [] r ↔ r = q := by
  constructor
  · rintro (h | ⟨_, _, _, _, _, h, _⟩)
    · simp at h; exact h.symm
    · simp at h
  · rintro rfl; exact .inl (by simp)

theorem At.snoc : At q E (l ++ [c]) r ↔ (∃ r1, At q E l r1 ∧ r1.sub c = .pkt r) ∨ (l, c, r) ∈ E := by
  constructor
  · rintro (h | ⟨l1, d, k, l2, h1, h2, h3⟩)
    · obtain ⟨r1, h1, h2⟩ := get_snoc_iff.mp h; exact .inl ⟨r1, .inl h1, h2⟩
    · rcases List.eq_nil_or_concat l2 with rfl | ⟨l3, e, rfl⟩
      · obtain ⟨rfl, h4⟩ := List.append_inj' h2 rfl
        cases h4; simp at h3; subst h3; exact .inr h1
      · rw [List.concat_eq_append] at *
        have h2 : l ++ [c] = (l1 ++ d :: l3) ++ [e] := by rw [h2]; simp
        obtain ⟨rfl, h4⟩ := List.append_inj' h2 rfl
        cases h4
        obtain ⟨r1, h4, h5⟩ := get_snoc_iff.mp h3
        exact .inl ⟨r1, .inr ⟨l1, d, k, l3, h1, rfl, h4⟩, h5⟩
  · rintro (⟨r1, h1 | ⟨l1, d, k, l2, h1, rfl, h3⟩, h2⟩ | h)
    · exact .inl (get_snoc h1 h2)
    · exact .inr ⟨l1, d, k, l2 ++ [c], h1, by simp, get_snoc h3 h2⟩
    · exact .inr ⟨l, c, r, [], h, rfl, by simp⟩

theorem At.mono (h : ∀ e, e ∈ E → e ∈ E') (ha : At q E l r) : At q E' l r :=
  ha.imp id fun ⟨l1, c, k, l2, h1, h2⟩ => ⟨l1, c, k, l2, h _ h1, h2⟩

/-- The children in `E` are not in the slots of `q`. -/
def Off (q : Packet n α) (E : List (Item n α)) : Prop :=
  ∀ l c k, (l, c, k) ∈ E → ∀ r, At q E l r → ∀ s, r.sub c ≠ .pkt s
def Uniq (E : List (Item n α)) : Prop := ∀ l c k k', (l, c, k) ∈ E → (l, c, k') ∈ E → k = k'

/-- At most one packet is at one place. -/
theorem At.uniq (ho : Off q E) (hu : Uniq E) : ∀ {r1 r2}, At q E l r1 → At q E l r2 → r1 = r2 := by
  induction l using snoc_ind with
  | h0 => intro r1 r2 h1 h2; rw [At.nil] at h1 h2; rw [h1, h2]
  | h1 l c ih =>
    intro r1 r2 h1 h2
    rcases At.snoc.mp h1 with ⟨p1, h3, h4⟩ | h3 <;> rcases At.snoc.mp h2 with ⟨p2, h5, h6⟩ | h5
    · cases ih h3 h5; rw [h4] at h6; cases h6; rfl
    · exact absurd h4 (ho _ _ _ h5 _ h3 _)
    · exact absurd h6 (ho _ _ _ h3 _ h5 _)
    · exact hu _ _ _ _ h3 h5

/-- There is a packet at every place on the way, too. -/
theorem At.front (hat : ∀ l c k, (l, c, k) ∈ E → ∃ r, At q E l r) (l2) :
    ∀ {r}, At q E (l ++ l2) r → ∃ r1, At q E l r1 := by
  induction l2 using snoc_ind with
  | h0 => intro r h; exact ⟨r, by simpa using h⟩
  | h1 l2 c ih =>
    intro r h
    rw [← List.append_assoc] at h
    rcases At.snoc.mp h with ⟨p, h, _⟩ | h
    · exact ih h
    · obtain ⟨r1, h1⟩ := hat _ _ _ h; exact ih h1

/-- What is inside a child in `E` is not inside `q`. -/
theorem Off.not_get (ho : Off q E) (h : (l1, c, k) ∈ E) : q.get (l1 ++ c :: l2) = none := by
  cases h1 : q.get (l1 ++ c :: l2) with
  | none => rfl
  | some r =>
    rw [get_append] at h1
    cases h2 : q.get l1 with
    | none => rw [h2] at h1; cases h1
    | some r1 =>
      rw [h2] at h1
      obtain ⟨s, h3, _⟩ := get_cons_some (show r1.get (c :: l2) = some r from h1)
      exact absurd h3 (ho _ _ _ h _ (.inl h2) s)
/-- If the place is inside `q`, the packet is the one in `q`. -/
theorem At.of_get (ho : Off q E) (h : At q E l r1) (h' : q.get l = some r2) : r1 = r2 := by
  rcases h with h | ⟨l1, c, k, l2, h1, rfl, _⟩
  · rw [h] at h'; cases h'; rfl
  · rw [ho.not_get h1] at h'; cases h'
end

/-! ## The record of the changes -/

/-- The world `W` is as the packet at the start says.  The values in `old` are `v0`.  Every node is at one place
only. -/
structure Fits (x : Fin n) (old : Packet n α) (A : List (Item n α)) (v0 : Fin n → α) (W : World n α) : Prop where
  inn : ∀ l r, old.get l = some r → W.val (dest x l) = v0 (dest x l) ∧ W.kid (dest x l) = r.kid
  att : ∀ l c q, (l, c, q) ∈ A → ∀ l2 r, q.get l2 = some r → W.val (dest c l2) = r.val ∧ W.kid (dest c l2) = r.kid
  inj : ∀ l l' r r', At old A l r → At old A l' r' → dest x l = dest x l' → l = l'

/-- `new` is `old` with the values `v0` written and the changes `ops` done.  `R`: the children released, `A`: those
inserted online. -/
structure Shape (x : Fin n) (v0 : Fin n → α) (old new : Packet n α) (ops : List (Op n α)) (R A : List (Item n α)) :
    Prop where
  /-- The packet at any place is the one at the start or a new copy.  The packets in its slots differ only by those
released and inserted. -/
  src : ∀ l r', At new R l r' → ∃ r, At old A l r ∧ (r' = r ∨ r'.stamp = 0) ∧
    (∀ c s, r.sub c = .pkt s → (∃ s', r'.sub c = .pkt s') ∨ ∃ k, (l, c, k) ∈ R) ∧
    (∀ c s', r'.sub c = .pkt s' → (∃ s, r.sub c = .pkt s) ∨ ∃ q, (l, c, q) ∈ A)
  wf : WF x new
  rwf : ∀ l c k, (l, c, k) ∈ R → WF c k
  roff : Off new R
  /-- A child released was there at the start, or was inserted online. -/
  rold : ∀ l c k, (l, c, k) ∈ R → (∃ r s, old.get l = some r ∧ r.sub c = .pkt s) ∨ ∃ q, (l, c, q) ∈ A
  runiq : Uniq R
  aoff : Off old A
  auniq : Uniq A
  aat : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r
  anew : ∀ l c q, (l, c, q) ∈ A → ∀ r, At new R l r → (∃ s, r.sub c = .pkt s) ∨ ∃ k, (l, c, k) ∈ R
  aon : ∀ l c q, (l, c, q) ∈ A → ⟨l, .online c⟩ ∈ ops
  /-- The place where a child was inserted online had no packet of it at the start (unless that place is inside the
packet at the start). -/
  onl : ∀ l c, ⟨l, .online c⟩ ∈ ops → ∃ r, At old A l r ∧ ((∀ s, r.sub c ≠ .pkt s) ∨ old.get l = some r)
  ran : ∀ W, Fits x old A v0 W → Ran x ops W
  world : ∀ W, Fits x old A v0 W →
    (∀ l r', At new R l r' → r'.val = (applyOps x ops W).val (dest x l) ∧ r'.kid = (applyOps x ops W).kid (dest x l)) ∧
    ∀ d, (∀ l r, At old A l r → dest x l ≠ d) →
      (applyOps x ops W).val d = W.val d ∧ (applyOps x ops W).kid d = W.kid d

theorem applyOps_snoc {x : Fin n} {done op} {W : World n α} :
    applyOps x (done ++ [op]) W = op.apply x (applyOps x done W) := by
  induction done generalizing W with
  | nil => rfl
  | cons o done ih => exact ih

theorem Ran.snoc {x : Fin n} {done op} : ∀ {W : World n α}, Ran x done W →
    (∀ S g, op.act = .write S g → (g ((applyOps x done W).reads S)).isSome = true) → Ran x (done ++ [op]) W := by
  induction done with
  | nil => exact fun _ h => ⟨h, trivial⟩
  | cons o done ih => exact fun h h' => ⟨h.1, ih h.2 h'⟩

theorem upd_eta {ι β} [DecidableEq ι] (f : ι → β) (i : ι) : upd f i (f i) = f := by
  funext j; by_cases h : j = i
  · subst h; simp
  · exact upd_ne _ _ h

section
variable {x : Fin n} {v0 : Fin n → α} {old new new' : Packet n α} {ops ops' : List (Op n α)} {R R' A : List (Item n α)}

theorem Shape.rat (h : Shape x v0 old new ops R A) {l c k} (hm : (l, c, k) ∈ R) : ∃ r, At old A l r := by
  rcases h.rold l c k hm with ⟨r, _, h1, _⟩ | ⟨q, h1⟩
  · exact ⟨r, .inl h1⟩
  · exact h.aat l c q h1

/-- Every place at the start is still there. -/
theorem Shape.keeps (h : Shape x v0 old new ops R A) : ∀ {l r}, At old A l r → ∃ r', At new R l r' := by
  intro l
  induction l using snoc_ind with
  | h0 => intro r _; exact ⟨new, At.nil.mpr rfl⟩
  | h1 l c ih =>
    intro r hr
    rcases At.snoc.mp hr with ⟨r1, h1, h2⟩ | h1
    · obtain ⟨r1', h3⟩ := ih h1
      obtain ⟨r2, h4, _, h5, _⟩ := h.src _ _ h3
      cases At.uniq h.aoff h.auniq h1 h4
      rcases h5 c r h2 with ⟨s', h6⟩ | ⟨k, h6⟩
      · exact ⟨s', At.snoc.mpr (.inl ⟨_, h3, h6⟩)⟩
      · exact ⟨k, At.snoc.mpr (.inr h6)⟩
    · obtain ⟨r1, h2⟩ := h.aat _ _ _ h1
      obtain ⟨r1', h3⟩ := ih h2
      rcases h.anew _ _ _ h1 _ h3 with ⟨s, h4⟩ | ⟨k, h4⟩
      · exact ⟨s, At.snoc.mpr (.inl ⟨_, h3, h4⟩)⟩
      · exact ⟨k, At.snoc.mpr (.inr h4)⟩

/-- Changes the one node at the end of a path.  No slot gets a packet, and those that lose one go to `R'`. -/
theorem Shape.edit (h : Shape x v0 old new ops R A) {path} {φ : Packet n α → Option (Packet n α)}
    (he : new.edit φ path = some new')
    (h1 : ∀ r r', φ r = some r' → (r' = r ∨ r'.stamp = 0) ∧ r'.val = r.val ∧
      ∀ d s, r'.sub d = .pkt s → r.sub d = .pkt s)
    (hwf : ∀ r r', WF (dest x path) r → φ r = some r' → WF (dest x path) r')
    (h2 : ∀ r r', new.get path = some r → φ r = some r' → ∀ d s, r.sub d = .pkt s →
      r'.sub d = .pkt s ∨ (path, d, s) ∈ R')
    (h3 : ∀ e, e ∈ R → e ∈ R')
    (h4 : ∀ e, e ∈ R' → e ∈ R ∨ ∃ d s r r', e = (path, d, s) ∧ new.get path = some r ∧ r.sub d = .pkt s ∧
      φ r = some r' ∧ (∀ s', r'.sub d ≠ .pkt s') ∧
      ((∃ r0 s0, old.get path = some r0 ∧ r0.sub d = .pkt s0) ∨ ∃ q, (path, d, q) ∈ A))
    (hon : ∀ op, op ∈ ops → op ∈ ops')
    (hon' : ∀ l c, ⟨l, .online c⟩ ∈ ops' → ⟨l, .online c⟩ ∈ ops ∨ l = path ∧ ∀ r r', φ r = some r' → r.kid c = false)
    (hran : ∀ W, Ran x ops W → Ran x ops' W)
    (hop : ∀ W r r', φ r = some r' → (applyOps x ops W).kid (dest x path) = r.kid →
      (applyOps x ops' W).val = (applyOps x ops W).val ∧
      (applyOps x ops' W).kid = upd (applyOps x ops W).kid (dest x path) r'.kid) :
    Shape x v0 old new' ops' R' A := by
  obtain ⟨r0, r0', hg, hφ, hg'⟩ := edit_get he
  have hp : ∀ l1 c l2 k, path = l1 ++ c :: l2 → (l1, c, k) ∉ R := fun l1 c l2 k e hm => by
    rw [e, h.roff.not_get hm] at hg; cases hg
  -- a new place was a place before
  have key : ∀ l r', At new' R' l r' → ∃ r, At new R l r ∧
      ((l ≠ path ∧ Like r r') ∨ (l = path ∧ r = r0 ∧ r' = r0')) := by
    rintro l r' (hl | ⟨l1, c, k, l2, hm, rfl, hk⟩)
    · rcases edit_place (Q := fun _ _ => False) (fun r r' e d s hd => .inl ((h1 r r' e).2.2 d s hd)) he l r' hl with
        ⟨r, h5, h6 | ⟨rfl, h6⟩⟩ | ⟨_, _, _, _, h5, _⟩
      · exact ⟨r, .inl h5, .inl h6⟩
      · rw [hg] at h5; cases h5; rw [hφ] at h6; cases h6; exact ⟨r0, .inl hg, .inr ⟨rfl, rfl, rfl⟩⟩
      · exact h5.elim
    · rcases h4 _ hm with hm | ⟨d, s, r, _, e, h5, h6, _⟩
      · exact ⟨r', .inr ⟨l1, c, k, l2, hm, rfl, hk⟩, .inl ⟨fun e => hp l1 c l2 k e.symm hm, .rfl⟩⟩
      · cases e
        exact ⟨r', .inl (by rw [get_append, h5]; exact (get_cons_pkt h6).trans hk), .inl ⟨by simp, .rfl⟩⟩
  have hR : ∀ l c k, (l, c, k) ∈ R → ∀ r', At new' R' l r' → ∀ s, r'.sub c ≠ .pkt s := by
    intro l c k hm r' hr s hs
    obtain ⟨r, h5, ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩⟩ := key l r' hr
    · obtain ⟨s', h7⟩ := (h6.slot c).mp ⟨s, hs⟩; exact h.roff _ _ _ hm _ h5 _ h7
    · exact h.roff _ _ _ hm _ h5 _ ((h1 _ _ hφ).2.2 c s hs)
  refine ⟨fun l r' hr => ?_, edit_wf (fun r r' _ => hwf r r') h.wf he, fun l c k hm => ?_, fun l c k hm r' hr s hs => ?_,
    fun l c k hm => ?_, fun l c k k' hm hm' => ?_, h.aoff, h.auniq, h.aat, fun l c q hm r' hr => ?_,
    fun l c q hm => hon _ (h.aon l c q hm), fun l c hm => ?_, fun W hW => hran W (h.ran W hW), fun W hW => ?_⟩
  · obtain ⟨r, h5, h6⟩ := key l r' hr
    obtain ⟨r1, h7, h8, h9, h10⟩ := h.src l r h5
    refine ⟨r1, h7, ?_, fun c s hs => ?_, fun c s' hs => ?_⟩
    · have : r' = r ∨ r'.stamp = 0 := by
        rcases h6 with ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩
        · exact h6.stamp
        · exact (h1 _ _ hφ).1
      rcases this with rfl | h11
      · exact h8
      · exact .inr h11
    · rcases h9 c s hs with h11 | ⟨k, h11⟩
      · rcases h6 with ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩
        · exact .inl ((h6.slot c).mpr h11)
        · obtain ⟨s1, h11⟩ := h11
          exact (h2 _ _ hg hφ c s1 h11).imp (fun h => ⟨s1, h⟩) fun h => ⟨s1, h⟩
      · exact .inr ⟨k, h3 _ h11⟩
    · have : ∃ s, r.sub c = .pkt s := by
        rcases h6 with ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩
        · exact (h6.slot c).mp ⟨s', hs⟩
        · exact ⟨s', (h1 _ _ hφ).2.2 c s' hs⟩
      obtain ⟨s, hs⟩ := this; exact h10 c s hs
  · rcases h4 _ hm with hm | ⟨d, s, r, _, e, h5, h6, _⟩
    · exact h.rwf _ _ _ hm
    · cases e; exact (h.wf.get h5).sub h6
  · rcases h4 _ hm with hm | ⟨d, s, r, r2, e, h5, h6, h7, h8, _⟩
    · exact hR _ _ _ hm _ hr _ hs
    · cases e
      rw [hg] at h5; cases h5; rw [hφ] at h7; cases h7
      obtain ⟨r, _, ⟨h9, _⟩ | ⟨_, _, rfl⟩⟩ := key _ _ hr
      · exact h9 rfl
      · exact h8 _ hs
  · rcases h4 _ hm with hm | ⟨d, s, r, r2, e, _, _, _, _, h9⟩
    · exact h.rold _ _ _ hm
    · cases e; exact h9
  · rcases h4 _ hm with hm | ⟨d, s, r, r2, e, h5, h6, _⟩ <;> rcases h4 _ hm' with hm' | ⟨d', s', r', r2', e', h5', h6', _⟩
    · exact h.runiq _ _ _ _ hm hm'
    · cases e'; exact absurd h6' (h.roff _ _ _ hm _ (.inl h5') _)
    · cases e; exact absurd h6 (h.roff _ _ _ hm' _ (.inl h5) _)
    · cases e; cases e'; rw [h5] at h5'; cases h5'; rw [h6] at h6'; cases h6'; rfl
  · obtain ⟨r, h5, h6⟩ := key l r' hr
    rcases h.anew _ _ _ hm _ h5 with ⟨s, h7⟩ | ⟨k, h7⟩
    · rcases h6 with ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩
      · exact .inl ((h6.slot c).mpr ⟨s, h7⟩)
      · exact (h2 _ _ hg hφ c s h7).imp (fun h => ⟨s, h⟩) fun h => ⟨s, h⟩
    · exact .inr ⟨k, h3 _ h7⟩
  · rcases hon' l c hm with hm | ⟨rfl, h5⟩
    · exact h.onl l c hm
    · obtain ⟨r, h6, _, h7, _⟩ := h.src _ _ (.inl hg)
      refine ⟨r, h6, Classical.or_iff_not_imp_left.mpr fun h8 => ?_⟩
      obtain ⟨s, h8⟩ := Classical.not_forall.mp h8
      have h8 : r.sub c = .pkt s := Classical.not_not.mp h8
      rcases h7 c s h8 with ⟨s', h9⟩ | ⟨k, h9⟩
      · have := h5 _ _ hφ; rw [kid_pkt h9] at this; cases this
      · rcases h.rold _ _ _ h9 with ⟨r2, _, h10, _⟩ | ⟨q, h10⟩
        · cases At.uniq h.aoff h.auniq h6 (.inl h10); exact h10
        · exact absurd h8 (h.aoff _ _ _ h10 _ h6 _)
  · obtain ⟨h5, h6⟩ := h.world W hW
    have hk := (h5 path r0 (.inl hg)).2
    obtain ⟨h7, h8⟩ := hop W r0 r0' hφ hk.symm
    obtain ⟨rp, hrp, _⟩ := h.src _ _ (.inl hg)
    refine ⟨fun l r' hr => ?_, fun d hd => ?_⟩
    · obtain ⟨r, h9, h10⟩ := key l r' hr
      obtain ⟨h11, h12⟩ := h5 l r h9
      rw [h7, h8]
      rcases h10 with ⟨h10, h13⟩ | ⟨rfl, rfl, rfl⟩
      · obtain ⟨rl, hrl, _⟩ := h.src _ _ h9
        rw [upd_ne _ _ fun e => h10 (hW.inj _ _ _ _ hrl hrp e)]
        exact ⟨h13.val.trans h11, h13.kid.trans h12⟩
      · exact ⟨(h1 _ _ hφ).2.1.trans h11, (upd_same ..).symm⟩
    · rw [h7, h8, upd_ne _ _ fun e => hd _ _ hrp e.symm]; exact h6 d hd
/-- The record is the same as seen from `old` with new stamps. -/
theorem At.of_renew {i p l r} (h : At (old.renew i p) A l r) : ∃ r0, At old A l r0 ∧ r.val = r0.val ∧ r.kid = r0.kid ∧
    (∀ c, (∃ s, r.sub c = .pkt s) ↔ ∃ s, r0.sub c = .pkt s) ∧ (r = r0 ∨ ∃ l2, p = l ++ l2) := by
  rcases h with h | ⟨l1, c, k, l2, h1, h2, h3⟩
  · obtain ⟨r0, h1, h2⟩ := renew_get h
    refine ⟨r0, .inl h1, ?_⟩
    rcases h2 with rfl | ⟨_, l2, h2, rfl⟩
    · exact ⟨rfl, rfl, fun _ => .rfl, .inl rfl⟩
    · refine ⟨renew_val, renew_kid, fun c => ?_, .inr ⟨l2, h2⟩⟩
      rcases renew_sub (k := i) (q := r0) (l := l2) c with h | ⟨_, _, _, h, h'⟩
      · rw [h]
      · rw [h, h']; simp
  · exact ⟨r, .inr ⟨l1, c, k, l2, h1, h2, h3⟩, rfl, rfl, fun _ => .rfl, .inl rfl⟩
theorem At.to_renew {i p l r0} (h : At old A l r0) : ∃ r, At (old.renew i p) A l r := by
  rcases h with h | h
  · obtain ⟨r, h⟩ := renew_get' (k := i) (l := p) h; exact ⟨r, .inl h⟩
  · exact ⟨r0, .inr h⟩

theorem Shape.renew (h : Shape x v0 old new ops R A) {i p} (hp : ∃ r, new.get p = some r)
    (hs : ∀ l l2 r, p = l ++ l2 → new.get l = some r → r.stamp = 0) :
    Shape x v0 (old.renew i p) new ops R A := by
  have fwd : ∀ {l r0}, At old A l r0 → ∃ r, At (old.renew i p) A l r ∧
      (∀ c, (∃ s, r.sub c = .pkt s) ↔ ∃ s, r0.sub c = .pkt s) ∧ (r = r0 ∨ ∃ l2, p = l ++ l2) := fun h0 => by
    obtain ⟨r, h1⟩ := h0.to_renew (i := i) (p := p)
    obtain ⟨r1, h2, _, _, h3, h4⟩ := h1.of_renew
    cases At.uniq h.aoff h.auniq h2 h0; exact ⟨r, h1, h3, h4⟩
  have hF : ∀ W, Fits x (old.renew i p) A v0 W → Fits x old A v0 W := fun W hW => by
    refine ⟨fun l r hr => ?_, hW.att, fun l l' r r' h1 h2 hd => ?_⟩
    · obtain ⟨r1, h3⟩ := renew_get' (k := i) (l := p) hr
      obtain ⟨r2, h4, h5⟩ := renew_get h3
      rw [hr] at h4; cases h4
      obtain ⟨h6, h7⟩ := hW.inn l r1 h3
      refine ⟨h6, h7.trans ?_⟩
      rcases h5 with rfl | ⟨_, _, _, rfl⟩
      · rfl
      · exact renew_kid
    · obtain ⟨_, h1⟩ := h1.to_renew (i := i) (p := p); obtain ⟨_, h2⟩ := h2.to_renew (i := i) (p := p)
      exact hW.inj _ _ _ _ h1 h2 hd
  refine ⟨fun l r' hr => ?_, h.wf, h.rwf, h.roff, fun l c k hm => ?_, h.runiq, fun l c q hm r hr s hc => ?_, h.auniq,
    fun l c q hm => ?_, h.anew, h.aon, fun l c hm => ?_, fun W hW => h.ran W (hF W hW), fun W hW => ?_⟩
  · obtain ⟨r0, h1, h2, h3, h4⟩ := h.src l r' hr
    obtain ⟨r, h5, h6, h7⟩ := fwd h1
    refine ⟨r, h5, ?_, fun c s hc => ?_, fun c s hc => ?_⟩
    · rcases h7 with rfl | ⟨l2, h7⟩
      · exact h2
      · obtain ⟨rp, hp⟩ := hp
        rw [h7, get_append] at hp
        cases h8 : new.get l with
        | none => rw [h8] at hp; cases hp
        | some r2 => cases hr.of_get h.roff h8; exact .inr (hs l l2 _ h7 h8)
    · obtain ⟨s0, hc⟩ := (h6 c).mp ⟨s, hc⟩; exact h3 c s0 hc
    · exact (h4 c s hc).imp (fun h => (h6 c).mpr h) id
  · refine (h.rold l c k hm).imp (fun ⟨r0, s0, h1, h2⟩ => ?_) id
    obtain ⟨r, h3⟩ := renew_get' (k := i) (l := p) h1
    obtain ⟨r1, h4, _, _, h5, _⟩ := At.of_renew (A := A) (.inl h3)
    cases At.uniq h.aoff h.auniq h4 (.inl h1)
    obtain ⟨s, h6⟩ := (h5 c).mpr ⟨s0, h2⟩; exact ⟨r, s, h3, h6⟩
  · obtain ⟨r0, h1, _, _, h2, _⟩ := hr.of_renew
    obtain ⟨s0, h3⟩ := (h2 c).mp ⟨s, hc⟩; exact h.aoff _ _ _ hm _ h1 _ h3
  · obtain ⟨r0, h1⟩ := h.aat _ _ _ hm; exact h1.to_renew
  · obtain ⟨r0, h1, h2⟩ := h.onl l c hm
    obtain ⟨r, h3, h4, _⟩ := fwd h1
    refine ⟨r, h3, h2.imp (fun h2 s hs => ?_) fun h2 => ?_⟩
    · obtain ⟨s0, hs⟩ := (h4 c).mp ⟨s, hs⟩; exact h2 s0 hs
    · obtain ⟨r1, h5⟩ := renew_get' (k := i) (l := p) h2
      obtain ⟨r2, h6, _, _, _⟩ := At.of_renew (A := A) (.inl h5)
      rcases h3 with h3 | ⟨l1, c1, k1, l2, h7, rfl, _⟩
      · exact h3
      · rw [h.aoff.not_get h7] at h2; cases h2
  · obtain ⟨h1, h2⟩ := h.world W (hF W hW)
    exact ⟨h1, fun d hd => h2 d fun l r hr => by obtain ⟨r1, h3⟩ := hr.to_renew (i := i) (p := p); exact hd l r1 h3⟩

/-- Makes the root `missing`. -/
theorem Shape.markKids (h : Shape x v0 old new ops R A) : Shape x v0 old new.markKids ops R A :=
  h.edit (path := []) (φ := fun q => some q.markKids) edit_nil
    (fun r r' e => by cases e; exact ⟨markKids_stamp, markKids_val, fun d s hd => by rwa [markKids_sub] at hd⟩)
    (fun r r' hw e => by cases e; exact hw.markKids)
    (fun r r' _ e d s hd => by cases e; exact .inl (by rwa [markKids_sub])) (fun _ h => h) (fun _ h => .inl h)
    (fun _ h => h) (fun _ _ h => .inl h) (fun _ h => h)
    (fun W r r' e hk => by cases e; exact ⟨rfl, by rw [markKids_kid, ← hk, upd_eta]⟩)

theorem add_spec {c : Fin n} {r r' : Packet n α} (h : r.add c = some r') :
    r.kid c = false ∧ r' = (r.set c .null).mark true := by
  unfold Packet.add at h; split at h
  · cases h
  · rename_i hc; cases h; exact ⟨by simpa using hc, rfl⟩

theorem drop_spec {c : Fin n} {r r' : Packet n α} (h : r.drop c = some r') :
    r.kid c = true ∧ r' = (r.set c .no).mark (r.set c .no).hasKids := by
  unfold Packet.drop at h; split at h
  · rename_i hc; cases h; exact ⟨hc, rfl⟩
  · cases h

theorem Shape.add (h : Shape x v0 old new ops R A) {path c act} (ha : act = .insert c ∨ act = .online c)
    (he : new.edit (Packet.add c) path = some new') : Shape x v0 old new' (ops ++ [⟨path, act⟩]) R A := by
  refine h.edit he (fun r r' e => ?_) (fun r r' hw e => ?_) (fun r r' _ e d s hd => .inl ?_) (fun _ h => h)
    (fun _ h => .inl h) (fun _ h => List.mem_append_left _ h) (fun l d hm => ?_)
    (fun _ h => h.snoc fun _ _ e => by rcases ha with rfl | rfl <;> cases e) (fun W r r' e hk => ?_)
  case refine_4 =>
    refine (List.mem_append.mp hm).imp id fun hm => ?_
    have hm := List.mem_singleton.mp hm
    rcases ha with rfl | rfl <;> cases hm
    exact ⟨rfl, fun r r' e => (add_spec e).1⟩
  all_goals obtain ⟨hc, rfl⟩ := add_spec e
  · refine ⟨.inr rfl, rfl, fun d s hd => ?_⟩
    by_cases hdc : d = c
    · subst hdc; simp at hd
    · exact (upd_ne r.sub _ hdc).symm.trans hd
  · refine .of_missing rfl fun d s hd => ?_
    by_cases hdc : d = c
    · subst hdc; simp at hd
    · exact hw.sub ((upd_ne r.sub _ hdc).symm.trans hd)
  · have hdc : d ≠ c := fun e => by subst e; rw [kid_pkt hd] at hc; cases hc
    exact (upd_ne r.sub _ hdc).trans hd
  · rw [applyOps_snoc]
    have : Op.apply x ⟨path, act⟩ (applyOps x ops W) = { applyOps x ops W with
        kid := upd (applyOps x ops W).kid (dest x path) (upd ((applyOps x ops W).kid (dest x path)) c true) } := by
      rcases ha with rfl | rfl <;> rfl
    rw [this]; refine ⟨rfl, ?_⟩
    show upd _ _ (upd _ c true) = _
    rw [hk, mark_kid, set_kid]

theorem Shape.swap (h : Shape x v0 old new ops R A) {path}
    (he : new.edit (fun q => some (q.mark true)) path = some new') :
    Shape x v0 old new' (ops ++ [⟨path, .swap⟩]) R A := by
  refine h.edit he (fun r r' e => ?_) (fun r r' hw e => ?_) (fun r r' _ e d s hd => .inl ?_) (fun _ h => h)
    (fun _ h => .inl h) (fun _ h => List.mem_append_left _ h)
    (fun l d hm => .inl ((List.mem_append.mp hm).resolve_right fun h => by cases List.mem_singleton.mp h))
    (fun _ h => h.snoc fun _ _ e => by cases e) (fun W r r' e hk => ?_)
  all_goals cases e
  · exact ⟨.inr rfl, rfl, fun d s hd => hd⟩
  · exact hw.of_sub rfl nofun
  · exact hd
  · rw [applyOps_snoc]; exact ⟨rfl, by rw [mark_kid, ← hk, upd_eta]; rfl⟩

/-- Releases a child.  If its packet was in the slot, it was there at the start, too. -/
theorem Shape.release (h : Shape x v0 old new ops R A) {path c}
    (he : new.edit (Packet.drop c) path = some new')
    (hR : ∀ r, new.get path = some r → (R' = R ∧ ∀ s, r.sub c ≠ .pkt s) ∨
      ∃ keep, r.sub c = .pkt keep ∧ R' = (path, c, keep) :: R ∧
        ((∃ r0 s0, old.get path = some r0 ∧ r0.sub c = .pkt s0) ∨ ∃ q, (path, c, q) ∈ A)) :
    Shape x v0 old new' (ops ++ [⟨path, .release c⟩]) R' A := by
  obtain ⟨r0, r0', h1, h2, h3⟩ := edit_get he
  have hR := hR r0 h1
  have hsub : ∀ r r' : Packet n α, r.drop c = some r' → r'.sub = upd r.sub c .no := fun r r' e => by
    rw [(drop_spec e).2]; rfl
  have hno : ∀ r r' : Packet n α, r.drop c = some r' → ∀ s, r'.sub c ≠ .pkt s := fun r r' e s => by
    rw [hsub r r' e, upd_same]; nofun
  have hle : ∀ e, e ∈ R → e ∈ R' := fun e he => by
    rcases hR with ⟨rfl, _⟩ | ⟨k, _, rfl, _⟩
    · exact he
    · exact .tail _ he
  refine h.edit he (fun r r' e => ⟨?_, ?_, fun d s hd => ?_⟩) (fun r r' hw e => ?_) (fun r r' hr e d s hd => ?_) hle
    (fun e he => ?_) (fun _ h => List.mem_append_left _ h)
    (fun l d hm => .inl ((List.mem_append.mp hm).resolve_right fun h => by cases List.mem_singleton.mp h))
    (fun _ h => h.snoc fun _ _ e => by cases e) (fun W r r' e hk => ?_)
  · rw [(drop_spec e).2]; exact .inr rfl
  · rw [(drop_spec e).2]; rfl
  · by_cases hdc : d = c
    · subst hdc; exact absurd hd (hno r r' e s)
    · rw [hsub r r' e, upd_ne _ _ hdc] at hd; exact hd
  · have hw' : ∀ d s, r'.sub d = .pkt s → WF d s := fun d s hd => by
      by_cases hdc : d = c
      · subst hdc; exact absurd hd (hno r r' e s)
      · rw [hsub r r' e, upd_ne _ _ hdc] at hd; exact hw.sub hd
    rcases Bool.eq_false_or_eq_true (r.set c .no).hasKids with h4 | h4
    · exact .of_missing (by rw [(drop_spec e).2]; exact h4) hw'
    · refine .no_kids fun d => ?_
      have h5 := hasKids_false.mp h4 d
      rw [kid_false] at h5; rw [(drop_spec e).2]; exact h5
  · rw [h1] at hr; cases hr
    by_cases hdc : d = c
    · subst hdc
      rcases hR with ⟨_, h4⟩ | ⟨k, h4, rfl, _⟩
      · exact absurd hd (h4 s)
      · rw [hd] at h4; cases h4; exact .inr (.head _)
    · left; rw [hsub r0 r' e, upd_ne _ _ hdc]; exact hd
  · rcases hR with ⟨rfl, _⟩ | ⟨k, h4, rfl, h5⟩
    · exact .inl he
    · rcases List.mem_cons.mp he with rfl | he
      · exact .inr ⟨c, k, r0, r0', rfl, h1, h4, h2, hno _ _ h2, h5⟩
      · exact .inl he
  · rw [applyOps_snoc]; refine ⟨rfl, ?_⟩
    show upd _ _ (upd _ c false) = _
    rw [hk]; congr 1
    rw [(drop_spec e).2, mark_kid, set_kid]

/-- Takes in the packet `q` of a child inserted online. -/
theorem Shape.attach (h : Shape x v0 old new ops R A) {path c q}
    (he : new.edit (fun r => some (r.set c (.pkt q))) path = some new')
    (hc : ∀ r, new.get path = some r → r.sub c = .null ∧ r.missing = true)
    (ho : ∀ r s, old.get path = some r → r.sub c ≠ .pkt s) (hq : WF c q) (hcA : ∀ k, (path, c, k) ∉ A)
    (hon : ⟨path, .online c⟩ ∈ ops) :
    Shape x v0 old new' ops R ((path, c, q) :: A) := by
  obtain ⟨r0, r0', hg, hφ, hg'⟩ := edit_get he
  cases hφ
  have hcR : ∀ k, (path, c, k) ∉ R := fun k hm => by
    rcases h.rold _ _ _ hm with ⟨r, s, h1, h2⟩ | ⟨q, h1⟩
    · exact ho r s h1 h2
    · exact hcA q h1
  obtain ⟨rp, hrp, _, hrp2, _⟩ := h.src _ _ (.inl hg)
  have hoff : ∀ s, rp.sub c ≠ .pkt s := fun s hs => by
    rcases hrp2 c s hs with ⟨s', h1⟩ | ⟨k, h1⟩
    · rw [(hc _ hg).1] at h1; cases h1
    · exact hcR k h1
  have mono : ∀ {l r}, At old A l r → At old ((path, c, q) :: A) l r := fun h => h.mono fun _ h => .tail _ h
  -- the places inside the child inserted did not exist before
  have noA : ∀ l2 r, ¬ At old A (path ++ c :: l2) r := fun l2 r hr => by
    obtain ⟨r1, h1⟩ := At.front (l := path ++ [c]) h.aat l2 (by simpa using hr)
    rcases At.snoc.mp h1 with ⟨r2, h2, h3⟩ | h2
    · cases At.uniq h.aoff h.auniq h2 hrp; exact hoff _ h3
    · exact hcA _ h2
  have split : ∀ {l r}, At old ((path, c, q) :: A) l r → At old A l r ∨ ∃ l2, l = path ++ c :: l2 ∧ q.get l2 = some r := by
    rintro l r (h1 | ⟨l1, d, k, l2, h1, h2, h3⟩)
    · exact .inl (.inl h1)
    · rcases List.mem_cons.mp h1 with e | h1
      · cases e; exact .inr ⟨l2, h2, h3⟩
      · exact .inl (.inr ⟨l1, d, k, l2, h1, h2, h3⟩)
  have key : ∀ l r', At new' R l r' → (∃ r, At new R l r ∧
      ((l ≠ path ∧ Like r r') ∨ (l = path ∧ r = r0 ∧ r' = r0.set c (.pkt q)))) ∨
      ∃ l2, l = path ++ c :: l2 ∧ q.get l2 = some r' := by
    rintro l r' (hl | ⟨l1, d, k, l2, hm, rfl, hk⟩)
    · rcases edit_place (Q := fun d s => d = c ∧ s = q) (fun r r' e d s hd => by
          cases e
          by_cases hdc : d = c
          · subst hdc; simp at hd; exact .inr ⟨rfl, hd.symm⟩
          · exact .inl ((upd_ne r.sub _ hdc).symm.trans hd)) he l r' hl with
        ⟨r, h5, h6 | ⟨rfl, h6⟩⟩ | ⟨_, l2, _, h5, ⟨rfl, rfl⟩, h6⟩
      · exact .inl ⟨r, .inl h5, .inl h6⟩
      · rw [hg] at h5; cases h5; cases h6; exact .inl ⟨r0, .inl hg, .inr ⟨rfl, rfl, rfl⟩⟩
      · exact .inr ⟨l2, h5, h6⟩
    · refine .inl ⟨r', .inr ⟨l1, d, k, l2, hm, rfl, hk⟩, .inl ⟨fun e => ?_, .rfl⟩⟩
      rw [← e, h.roff.not_get hm] at hg; cases hg
  have hslot : ∀ d, d ≠ c → (r0.set c (.pkt q)).sub d = r0.sub d := fun d hd => upd_ne _ _ hd
  have hset : (r0.set c (.pkt q)).sub c = .pkt q := upd_same ..
  have hF : ∀ W, Fits x old ((path, c, q) :: A) v0 W → Fits x old A v0 W := fun W hW =>
    ⟨hW.inn, fun l c q hm => hW.att l c q (.tail _ hm), fun l l' r r' h1 h2 => hW.inj l l' r r' (mono h1) (mono h2)⟩
  refine ⟨fun l r' hr => ?_, edit_wf (fun r r' h1 hw e => ?_) h.wf he, h.rwf, fun l d k hm r' hr s hs => ?_,
    fun l d k hm => (h.rold l d k hm).imp id fun ⟨q, h⟩ => ⟨q, .tail _ h⟩, h.runiq, fun l d k hm r hr s hs => ?_,
    fun l d k k' hm hm' => ?_, fun l d k hm => ?_, fun l d k hm r' hr => ?_, fun l d k hm => ?_,
    fun l d hm => (h.onl l d hm).imp fun r hr => ⟨mono hr.1, hr.2⟩, fun W hW => h.ran W (hF W hW), fun W hW => ?_⟩
  · rcases key l r' hr with ⟨r, h5, h6⟩ | ⟨l2, rfl, h5⟩
    · obtain ⟨r1, h7, h8, h9, h10⟩ := h.src l r h5
      refine ⟨r1, mono h7, ?_, fun d s hs => ?_, fun d s' hs => ?_⟩
      · rcases h6 with ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩
        · rcases h6.stamp with rfl | h11
          · exact h8
          · exact .inr h11
        · exact .inr rfl
      · refine (h9 d s hs).imp (fun h11 => ?_) id
        rcases h6 with ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩
        · exact (h6.slot d).mpr h11
        · by_cases hd : d = c
          · subst hd; exact ⟨q, hset⟩
          · rw [hslot d hd]; exact h11
      · rcases h6 with ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩
        · obtain ⟨s, hs⟩ := (h6.slot d).mp ⟨s', hs⟩
          exact (h10 d s hs).imp id fun ⟨q, h⟩ => ⟨q, .tail _ h⟩
        · by_cases hd : d = c
          · subst hd; exact .inr ⟨q, .head _⟩
          · rw [hslot d hd] at hs; exact (h10 d s' hs).imp id fun ⟨q, h⟩ => ⟨q, .tail _ h⟩
    · exact ⟨r', .inr ⟨path, c, q, l2, .head _, rfl, h5⟩, .inl rfl, fun d s hs => .inl ⟨s, hs⟩, fun d s hs => .inl ⟨s, hs⟩⟩
  · cases e
    refine .of_missing (hc r h1).2 fun d s hs => ?_
    by_cases hd : d = c
    · subst hd; simp at hs; subst hs; exact hq
    · exact hw.sub ((upd_ne r.sub _ hd).symm.trans hs)
  · rcases key l r' hr with ⟨r, h5, ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩⟩ | ⟨l2, rfl, h5⟩
    · obtain ⟨s', h7⟩ := (h6.slot d).mp ⟨s, hs⟩; exact h.roff _ _ _ hm _ h5 _ h7
    · have hd : d ≠ c := fun e => by subst e; exact hcR k hm
      rw [hslot d hd] at hs; exact h.roff _ _ _ hm _ h5 _ hs
    · obtain ⟨r, h6⟩ := h.rat hm; exact noA l2 r h6
  · rcases List.mem_cons.mp hm with e | hm
    · cases e
      rcases split hr with hr | ⟨l2, h5, _⟩
      · cases At.uniq h.aoff h.auniq hr hrp; exact hoff _ hs
      · simp at h5
    · rcases split hr with hr | ⟨l2, rfl, _⟩
      · exact h.aoff _ _ _ hm _ hr _ hs
      · obtain ⟨r, h5⟩ := h.aat _ _ _ hm; exact noA l2 r h5
  · rcases List.mem_cons.mp hm with e | hm <;> rcases List.mem_cons.mp hm' with e' | hm'
    · cases e; cases e'; rfl
    · cases e; exact absurd hm' (hcA _)
    · cases e'; exact absurd hm (hcA _)
    · exact h.auniq _ _ _ _ hm hm'
  · rcases List.mem_cons.mp hm with e | hm
    · cases e; exact ⟨rp, mono hrp⟩
    · obtain ⟨r, h5⟩ := h.aat _ _ _ hm; exact ⟨r, mono h5⟩
  · rcases key l r' hr with ⟨r, h5, h6⟩ | ⟨l2, rfl, h5⟩
    · rcases List.mem_cons.mp hm with e | hm
      · cases e
        rcases h6 with ⟨h6, _⟩ | ⟨_, rfl, rfl⟩
        · exact absurd rfl h6
        · exact .inl ⟨q, hset⟩
      · refine (h.anew _ _ _ hm _ h5).imp (fun h7 => ?_) id
        rcases h6 with ⟨_, h6⟩ | ⟨rfl, rfl, rfl⟩
        · exact (h6.slot d).mpr h7
        · by_cases hd : d = c
          · subst hd; exact ⟨q, hset⟩
          · rw [hslot d hd]; exact h7
    · rcases List.mem_cons.mp hm with e | hm
      · have := congrArg (fun e => e.1.length) e; simp at this
      · obtain ⟨r, h6⟩ := h.aat _ _ _ hm; exact absurd h6 (noA l2 r)
  · rcases List.mem_cons.mp hm with e | hm
    · cases e; exact hon
    · exact h.aon _ _ _ hm
  · obtain ⟨h5, h6⟩ := h.world W (hF W hW)
    refine ⟨fun l r' hr => ?_, fun d hd => h6 d fun l r hr => hd l r (mono hr)⟩
    rcases key l r' hr with ⟨r, h7, h8⟩ | ⟨l2, rfl, h7⟩
    · obtain ⟨h9, h10⟩ := h5 l r h7
      rcases h8 with ⟨_, h8⟩ | ⟨rfl, rfl, rfl⟩
      · exact ⟨h8.val.trans h9, h8.kid.trans h10⟩
      · refine ⟨h9, Eq.trans ?_ h10⟩
        rw [set_kid]; funext d; by_cases hd : d = c
        · subst hd; rw [upd_same]; simp [Packet.kid, (hc _ hg).1]
        · exact upd_ne _ _ hd
    · have hn : At old ((path, c, q) :: A) (path ++ c :: l2) r' := .inr ⟨path, c, q, l2, .head _, rfl, h7⟩
      obtain ⟨h9, h10⟩ := h6 (dest x (path ++ c :: l2)) fun l r hr e => by
        cases hW.inj _ _ _ _ (mono hr) hn e; exact noA l2 r hr
      obtain ⟨h11, h12⟩ := hW.att _ _ _ (.head _) l2 r' h7
      rw [h9, h10, dest_append]; exact ⟨h11.symm, h12.symm⟩

variable [DecidableEq α]

theorem Shape.start (hw : WF x old) : Shape x v0 old (old.write v0 x) [] [] [] where
  src l r' h := by
    rcases h with h | ⟨_, _, _, _, h, _⟩
    · rw [write_get] at h
      cases h0 : old.get l with
      | none => rw [h0] at h; cases h
      | some r =>
        rw [h0] at h; cases h
        refine ⟨r, .inl h0, write_spec.1, fun c s hs => .inl ⟨_, by rw [write_spec.2.2.2, hs, write_slot]⟩, fun c s' hs => .inl ?_⟩
        rw [write_spec.2.2.2, write_slot] at hs
        rcases slot_cases (r.sub c) with e | e | e
        · rw [e] at hs; cases hs
        · rw [e] at hs; cases hs
        · exact e
    · cases h
  wf := hw.write
  rwf _ _ _ h := by cases h
  roff _ _ _ h := by cases h
  rold _ _ _ h := by cases h
  runiq _ _ _ _ h := by cases h
  aoff _ _ _ h := by cases h
  auniq _ _ _ _ h := by cases h
  aat _ _ _ h := by cases h
  anew _ _ _ h := by cases h
  aon _ _ _ h := by cases h
  onl _ _ h := by cases h
  ran _ _ := trivial
  world W hW := by
    refine ⟨fun l r' h => ?_, fun _ _ => ⟨rfl, rfl⟩⟩
    rcases h with h | ⟨_, _, _, _, h, _⟩
    · rw [write_get] at h
      cases h0 : old.get l with
      | none => rw [h0] at h; cases h
      | some r =>
        rw [h0] at h; cases h
        obtain ⟨h1, h2⟩ := hW.inn l r h0
        refine ⟨write_spec.2.1.trans h1.symm, Eq.trans ?_ h2.symm⟩
        funext d; simp only [Packet.kid, write_spec.2.2.2 d, write_slot]
        cases r.sub d <;> rfl
    · cases h

omit [DecidableEq α] in
/-- What the code reads in its own packets is what the world says, with the changes so far. -/
theorem Shape.reads (h : Shape x v0 old new ops R A) {S} (hS : ∀ d, S d = true → (new.find d x).isSome) {W} (hW : Fits x old A v0 W) :
    new.reads S x = (applyOps x ops W).reads S := by
  funext d
  unfold Packet.reads World.reads
  split
  · rename_i hd
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (hS d hd)
    obtain ⟨l, r, h3, rfl, _⟩ := find_some new x hv
    obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp (node_isSome (x := x) h3)
    obtain ⟨l', h5, h6⟩ := node_some new x hp
    obtain ⟨h7, h8⟩ := (h.world W hW).1 l' p (.inl h5)
    rw [hp, ← h6, ← h7, ← h8]; rfl
  · rfl

/-- `tr[*node] = ...`. -/
theorem Shape.put (h : Shape x v0 old new ops R A) {path S g g'} (hS : ∀ d, S d = true → (new.find d x).isSome)
    (hg : g (new.reads S x) = some g') :
    Shape x v0 old (new.put S g' x) (ops ++ [⟨path, .write S g⟩]) R A := by
  have key : ∀ l r', At (new.put S g' x) R l r' → ∃ r, At new R l r ∧
      ((new.get l = some r ∧ r' = r.put S g' (dest x l)) ∨ (new.get l = none ∧ r' = r)) := by
    rintro l r' (hl | ⟨l1, c, k, l2, hm, rfl, hk⟩)
    · rw [put_get] at hl
      cases h0 : new.get l with
      | none => rw [h0] at hl; cases hl
      | some r => rw [h0] at hl; cases hl; exact ⟨r, .inl h0, .inl ⟨rfl, rfl⟩⟩
    · exact ⟨r', .inr ⟨l1, c, k, l2, hm, rfl, hk⟩, .inr ⟨h.roff.not_get hm, rfl⟩⟩
  have pkt : ∀ {l r r'}, ((new.get l = some r ∧ r' = r.put S g' (dest x l)) ∨ (new.get l = none ∧ r' = r)) →
      ∀ c, (∃ s, r'.sub c = .pkt s) ↔ ∃ s, r.sub c = .pkt s := by
    rintro l r r' (⟨_, rfl⟩ | ⟨_, rfl⟩) c
    · exact put_pkt
    · exact .rfl
  refine ⟨fun l r' hr => ?_, h.wf.put, h.rwf, fun l c k hm r' hr s hs => ?_, h.rold, h.runiq, h.aoff, h.auniq, h.aat,
    fun l c q hm r' hr => ?_, fun l c q hm => List.mem_append_left _ (h.aon l c q hm),
    fun l c hm => h.onl l c ((List.mem_append.mp hm).resolve_right fun h => by cases List.mem_singleton.mp h),
    fun W hW => (h.ran W hW).snoc fun S1 g1 e => ?_, fun W hW => ?_⟩
  · obtain ⟨r, h1, h2⟩ := key l r' hr
    obtain ⟨r0, h3, h4, h5, h6⟩ := h.src l r h1
    refine ⟨r0, h3, ?_, fun c s hs => (h5 c s hs).imp (pkt h2 c).mpr id, fun c s hs => ?_⟩
    · rcases h2 with ⟨_, rfl⟩ | ⟨_, rfl⟩
      · rcases (put_spec (S := S) (g := g') (x := dest x l) (q := r)).1 with e | e
        · rw [e]; exact h4
        · exact .inr e
      · exact h4
    · obtain ⟨s', hs⟩ := (pkt h2 c).mp ⟨s, hs⟩; exact h6 c s' hs
  · obtain ⟨r, h1, h2⟩ := key l r' hr
    obtain ⟨s', hs⟩ := (pkt h2 c).mp ⟨s, hs⟩; exact h.roff _ _ _ hm _ h1 _ hs
  · obtain ⟨r, h1, h2⟩ := key l r' hr
    exact (h.anew _ _ _ hm _ h1).imp (pkt h2 c).mpr id
  · cases e; rw [← h.reads hS hW, hg]; rfl
  · obtain ⟨h1, h2⟩ := h.world W hW
    -- all the nodes to write to can be seen
    have seen : ∀ d, S d = true → ∃ l r, new.get l = some r ∧ dest x l = d := fun d hd => by
      obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp (hS d hd)
      obtain ⟨l, r, h3, h4, _⟩ := find_some new x hv; exact ⟨l, r, h3, h4⟩
    have hap : Op.apply x ⟨path, .write S g⟩ (applyOps x ops W) =
        { applyOps x ops W with val := fun d => if S d then g' d else (applyOps x ops W).val d } := by
      unfold Op.apply; dsimp only; rw [← h.reads hS hW, hg]
    rw [applyOps_snoc, hap]
    refine ⟨fun l r' hr => ?_, fun d hd => ⟨?_, (h2 d hd).2⟩⟩
    · obtain ⟨r, h3, h4⟩ := key l r' hr
      obtain ⟨h5, h6⟩ := h1 l r h3
      show _ = (if S (dest x l) then g' (dest x l) else (applyOps x ops W).val (dest x l)) ∧ _
      rcases h4 with ⟨_, rfl⟩ | ⟨h4, rfl⟩
      · exact ⟨by rw [put_spec.2.1, h5], put_kid.trans h6⟩
      · refine ⟨?_, h6⟩
        split
        · rename_i hd
          obtain ⟨l', r1, h7, h8⟩ := seen _ hd
          obtain ⟨_, h9, _⟩ := h.src _ _ (.inl h7)
          obtain ⟨_, h10, _⟩ := h.src _ _ h3
          cases hW.inj _ _ _ _ h9 h10 h8
          rw [h4] at h7; cases h7
        · exact h5
    · show (if S d then _ else _) = _
      split
      · rename_i hs
        obtain ⟨l, r, h3, h4⟩ := seen d hs
        obtain ⟨_, h5, _⟩ := h.src _ _ (.inl h3)
        exact absurd h4 (hd _ _ h5)
      · exact (h2 d hd).1
end

end KameDag
