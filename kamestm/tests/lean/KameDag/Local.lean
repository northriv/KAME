import KameDag.Thread
/-!
Proof (5): the writes, `insert`, `release` and `swap`, on the thread's own copy.
No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

theorem applyOps_snoc {x : Fin n} {done op K} : applyOps x (done ++ [op]) K = op.apply x (applyOps x done K) := by
  induction done generalizing K with
  | nil => rfl
  | cons o done ih => exact ih

theorem upd_eta {ι β} [DecidableEq ι] (f : ι → β) (i : ι) : upd f i (f i) = f := by
  funext j; by_cases h : j = i
  · subst h; simp
  · exact upd_ne _ _ h

theorem Op.apply_ne {x : Fin n} {op : Op n} {K d} (h : d ≠ dest x op.path) : op.apply x K d = K d := by
  obtain ⟨path, act⟩ := op
  cases act with
  | insert c => exact upd_ne _ _ h
  | release c => exact upd_ne _ _ h
  | swap => rfl

/-- There is a `K` that gives the children in `old`. -/
theorem exists_kids {x : Fin n} {old : Packet n α} (h : Once x old) : ∃ K, KidsOf x old K := by
  have : ∀ d, ∃ κ : Fin n → Bool, ∀ l r, old.get l = some r → dest x l = d → r.kid = κ := by
    intro d
    by_cases hd : ∃ l r, old.get l = some r ∧ dest x l = d
    · obtain ⟨l, r, h1, h2⟩ := hd
      refine ⟨r.kid, fun l' r' h3 h4 => ?_⟩
      cases h l l' r r' h1 h3 (h2.trans h4.symm)
      rw [h1] at h3; cases h3; rfl
    · exact ⟨fun _ => false, fun l r h1 h2 => absurd ⟨l, r, h1, h2⟩ hd⟩
  obtain ⟨K, hK⟩ := Classical.axiomOfChoice this
  exact ⟨K, fun l r h => hK _ l r h rfl⟩

section
variable {x : Fin n} {v : Fin n → α} {old new new' : Packet n α} {ops : List (Op n)}
  {R R' : List (Fin n × Fin n × Packet n α)}

/-- A place in the new packet is also a place in `old`. -/
theorem Shape.get (h : Shape x v old new ops R) (hs : SnapOK x old) {l r} (hl : new.get l = some r) :
    ∃ r0, old.get l = some r0 ∧ (∀ c s, r.sub c = .pkt s → ∃ s0, r0.sub c = .pkt s0) ∧
      ∀ K, KidsOf x old K → r.kid = applyOps x ops K (dest x l) := by
  obtain ⟨K, hK⟩ := exists_kids hs.2.2
  obtain ⟨r0, h1, h2⟩ := (h.rel 0 K hK).get hl
  refine ⟨r0, h1, fun c s h => h2.back h, fun K hK => ?_⟩
  obtain ⟨r1, h3, h4⟩ := (h.rel 0 K hK).get hl
  exact h4.kid

theorem Shape.markKids (h : Shape x v old new ops R) : Shape x v old new.markKids ops R where
  rel N K hK := (h.rel N K hK).markKids
  wf := h.wf.markKids
  rwf := h.rwf
  gone p c s hs l r s' hl hg := by
    obtain ⟨r0, h1, h2, _⟩ := markKids_get hg
    rw [h2]; exact h.gone p c s hs l r0 s' hl h1
  out := h.out

/-- Does the change `op` to the one node at the end of the path. -/
theorem Shape.edit (h : Shape x v old new ops R) (hs : SnapOK x old) {op : Op n}
    {φ : Packet n α → Option (Packet n α)} (he : new.edit φ op.path = some new')
    (hstamp : ∀ r r', φ r = some r' → r'.stamp = 0 ∧ r'.val = r.val)
    (hwf : ∀ r r', WF (dest x op.path) r → φ r = some r' → WF (dest x op.path) r')
    (hback : ∀ r r', φ r = some r' → ∀ c s, r'.sub c = .pkt s → r.sub c = .pkt s)
    (hkid : ∀ r r', φ r = some r' → ∀ K, K (dest x op.path) = r.kid →
      op.apply x K = upd K (dest x op.path) r'.kid)
    (hslot : ∀ r r', new.get op.path = some r → φ r = some r' → ∀ c s, r.sub c = .pkt s →
      r'.sub c = .pkt s ∨ ((∀ s', r'.sub c ≠ .pkt s') ∧ (dest x op.path, c, s) ∈ R'))
    (hR : ∀ e, e ∈ R → e ∈ R')
    (hR' : ∀ p c s, (p, c, s) ∈ R' → (p, c, s) ∈ R ∨ (WF c s ∧ p = dest x op.path ∧
      ∀ r r', new.get op.path = some r → φ r = some r' → ∀ s', r'.sub c ≠ .pkt s')) :
    Shape x v old new' (ops ++ [op]) R' := by
  obtain ⟨r, r', h1, h2, h3⟩ := edit_get he
  have rel : ∀ N K, KidsOf x old K → From N R' v (applyOps x (ops ++ [op]) K) x old new' := fun N K hK => by
    have hF := h.rel N K hK
    obtain ⟨r0, h4, h5⟩ := hF.get h1
    rw [applyOps_snoc, hkid r r' h2 _ h5.kid.symm]
    refine hF.edit hR hs.2.2 he fun r1 r1' h6 h7 => ?_
    rw [h1] at h6; cases h6; rw [h2] at h7; cases h7
    exact ⟨(hstamp _ _ h2).1, (hstamp _ _ h2).2, rfl, hback _ _ h2, hslot _ _ h1 h2⟩
  refine ⟨rel, edit_wf hwf h.wf he, fun p c s hm => ?_, fun p c s hm l r1 s' hl hg => ?_, fun K d hd => ?_⟩
  · rcases hR' p c s hm with h4 | ⟨h4, _⟩
    · exact h.rwf p c s h4
    · exact h4
  · rcases hR' p c s hm with h4 | ⟨_, rfl, h4⟩
    · obtain ⟨r2, h5, h6⟩ := edit_back hback he l r1 hg
      intro h7; obtain ⟨s2, h8⟩ := h6 c s' h7
      exact h.gone p c s h4 l r2 s2 hl h5 h8
    · obtain ⟨K, hK⟩ := exists_kids hs.2.2
      obtain ⟨r2, h5, _⟩ := (rel 0 K hK).get hg
      obtain ⟨r3, h6, _⟩ := (rel 0 K hK).get h3
      cases hs.2.2 l op.path r2 r3 h5 h6 hl
      rw [h3] at hg; cases hg; exact h4 r r' h1 h2 s'
  · rw [applyOps_snoc]
    obtain ⟨r0, h4, _⟩ := h.get hs h1
    rw [Op.apply_ne fun e => hd _ _ h4 e.symm, h.out K d hd]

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

theorem Shape.insert (h : Shape x v old new ops R) (hs : SnapOK x old) {path c}
    (he : new.edit (Packet.add c) path = some new') : Shape x v old new' (ops ++ [⟨path, .insert c⟩]) R := by
  refine h.edit hs (op := ⟨path, .insert c⟩) he (fun r r' e => ?_) (fun r r' hw e => ?_) (fun r r' e d s hd => ?_)
    (fun r r' e K hK => ?_) (fun r r' _ e d s hd => .inl ?_) (fun _ h => h) (fun _ _ _ h => .inl h)
  all_goals obtain ⟨hc, rfl⟩ := add_spec e
  · exact ⟨rfl, rfl⟩
  · refine .of_missing rfl fun d s hd => ?_
    by_cases hdc : d = c
    · subst hdc; simp at hd
    · exact hw.sub ((upd_ne r.sub _ hdc).symm.trans hd)
  · by_cases hdc : d = c
    · subst hdc; simp at hd
    · exact (upd_ne r.sub _ hdc).symm.trans hd
  · have hK : K (dest x path) = r.kid := hK
    show upd K (dest x path) (upd (K (dest x path)) c true) = _
    rw [hK, mark_kid, set_kid]
  · have hdc : d ≠ c := fun e => by subst e; rw [kid_pkt hd] at hc; cases hc
    exact (upd_ne r.sub _ hdc).trans hd

theorem Shape.swap (h : Shape x v old new ops R) (hs : SnapOK x old) {path}
    (he : new.edit (fun q => some (q.mark true)) path = some new') :
    Shape x v old new' (ops ++ [⟨path, .swap⟩]) R := by
  refine h.edit hs (op := ⟨path, .swap⟩) he (fun r r' e => ?_) (fun r r' hw e => ?_) (fun r r' e d s hd => ?_)
    (fun r r' e K hK => ?_) (fun r r' _ e d s hd => .inl ?_) (fun _ h => h) (fun _ _ _ h => .inl h)
  all_goals cases e
  · exact ⟨rfl, rfl⟩
  · exact hw.of_sub rfl nofun
  · exact hd
  · have hK : K (dest x path) = r.kid := hK
    show K = _
    rw [mark_kid, ← hK, upd_eta]
  · exact hd

theorem Shape.release (h : Shape x v old new ops R) (hs : SnapOK x old) {path c}
    (he : new.edit (Packet.drop c) path = some new')
    (hR : ∀ r, new.get path = some r → R' = match r.sub c with
      | .pkt keep => (dest x path, c, keep) :: R | _ => R) :
    Shape x v old new' (ops ++ [⟨path, .release c⟩]) R' := by
  obtain ⟨r0, r0', h1, h2, h3⟩ := edit_get he
  have hR := hR r0 h1
  have hsub : ∀ r r' : Packet n α, r.drop c = some r' → r'.sub = upd r.sub c .no := fun r r' e => by
    rw [(drop_spec e).2]; rfl
  have hno : ∀ r r' : Packet n α, r.drop c = some r' → ∀ s, r'.sub c ≠ .pkt s := fun r r' e s => by
    rw [hsub r r' e, upd_same]; nofun
  refine h.edit hs (op := ⟨path, .release c⟩) he (fun r r' e => ?_) (fun r r' hw e => ?_) (fun r r' e d s hd => ?_)
    (fun r r' e K hK => ?_) (fun r r' hr e d s hd => ?_) (fun e he => ?_) (fun p d s hm => ?_)
  · rw [(drop_spec e).2]; exact ⟨rfl, rfl⟩
  · have hw' : ∀ d s, r'.sub d = .pkt s → WF d s := fun d s hd => by
      by_cases hdc : d = c
      · subst hdc; exact absurd hd (hno r r' e s)
      · rw [hsub r r' e, upd_ne _ _ hdc] at hd; exact hw.sub hd
    rcases Bool.eq_false_or_eq_true (r.set c .no).hasKids with h4 | h4
    · exact .of_missing (by rw [(drop_spec e).2]; exact h4) hw'
    · refine .no_kids fun d => ?_
      have h5 := hasKids_false.mp h4 d
      rw [kid_false] at h5; rw [(drop_spec e).2]; exact h5
  · by_cases hdc : d = c
    · subst hdc; exact absurd hd (hno r r' e s)
    · rw [hsub r r' e, upd_ne _ _ hdc] at hd; exact hd
  · have hK : K (dest x path) = r.kid := hK
    show upd K (dest x path) (upd (K (dest x path)) c false) = _
    rw [hK]; congr 1
    rw [(drop_spec e).2, mark_kid, set_kid]
  · have hr : new.get path = some r := hr
    rw [h1] at hr; cases hr
    by_cases hdc : d = c
    · subst hdc; refine .inr ⟨hno r0 r' e, ?_⟩; rw [hR, hd]; exact .head _
    · left; rw [hsub r0 r' e, upd_ne _ _ hdc]; exact hd
  · rw [hR]; split
    · exact .tail _ he
    · exact he
  · rw [hR] at hm
    split at hm
    · rename_i keep hk
      rcases List.mem_cons.mp hm with hm | hm
      · cases hm
        exact .inr ⟨(h.wf.get h1).sub hk, rfl, fun r r' _ e => hno r r' e⟩
      · exact .inl hm
    · exact .inl hm

theorem Shape.start [DecidableEq α] (hs : SnapOK x old) : Shape x v old (old.write v x) [] [] where
  rel _ _ hK := .write _ fun l r h => hK l r h
  wf := hs.2.1.write
  rwf _ _ _ h := by cases h
  gone _ _ _ h := by cases h
  out _ _ _ := rfl
end

/-! ## Going through the changes -/

variable [DecidableEq α] {m : Mem n α} {g : Ghost n k} {t : Fin k}

omit [DecidableEq α] in
theorem edit_inv {x : Fin n} {f total} {old : Packet n α} (hs : SnapOK x old) :
    ∀ {ops new done R}, total = done ++ ops → Shape x (f (old.view x)) old new done R → GoneAll m g x old R →
      PcInv t m g (edit (.tree x f total) old new ops) := by
  intro ops
  induction ops with
  | nil =>
    intro new done R ht h hg
    rw [List.append_nil] at ht; subst ht
    exact ⟨hs, R, h, hg⟩
  | cons op ops ih =>
    intro new done R ht h hg
    have ht' : total = (done ++ [op]) ++ ops := by rw [ht]; simp
    obtain ⟨path, act⟩ := op
    cases act with
    | insert c =>
      rw [KameDag.edit]; split
      · rename_i new' he; exact ih ht' (h.insert hs he) hg
      · trivial
    | swap =>
      rw [KameDag.edit]; split
      · rename_i new' he; exact ih ht' (h.swap hs he) hg
      · trivial
    | release c =>
      rw [KameDag.edit]; split
      · rename_i new' keep he hk
        obtain ⟨r, r', h1, h2, h3⟩ := edit_get he
        have hk : r.sub c = .pkt keep := by simpa [Packet.slot, h1] using hk
        have hsh := (h.release (R' := (dest x path, c, keep) :: R) hs he fun r1 h4 => by
          rw [h1] at h4; cases h4; rw [hk]).markKids
        obtain ⟨r0, h4, h5, _⟩ := h.get hs h1
        obtain ⟨s0, h6⟩ := h5 c keep hk
        have hst : ∀ r r' : Packet n α, Packet.drop c r = some r' → r'.stamp = 0 := fun r r' e => by
          rw [(drop_spec e).2]; rfl
        refine ⟨hs, done ++ [⟨path, .release c⟩], R, ht', hsh, hg, fun s hm => ?_, fun l1 l2 r2 e h7 => ?_,
          fun l1 d l2 r2 e h7 => ?_, r0, s0, h4, h6⟩
        · exact h.gone _ _ _ hm path r keep rfl h1 hk
        · obtain ⟨r3, h8, _, h9⟩ := markKids_get h7
          have := edit_stamp hst he l1 l2 r3 e h8
          rcases h9 with rfl | h9
          · exact this
          · exact h9
        · obtain ⟨r3, h8, h9, _⟩ := markKids_get h7
          rw [h9]; exact edit_path he l1 d l2 r3 e h8
      · rename_i new' he hk
        obtain ⟨r, r', h1, h2, h3⟩ := edit_get he
        refine ih ht' (h.release hs he fun r1 h4 => ?_).markKids hg
        rw [h1] at h4; cases h4
        split
        · rename_i keep h5; exact absurd (by simpa [Packet.slot, h1] using h5) (hk keep)
        · rfl
      · trivial

/-- The snapshot is settled; on to the writes and the changes. -/
theorem begin_inv {tx : Tx n α} {q : Packet n α} (h : tx.isSingle = false → SnapOK tx.node q) :
    PcInv t m g (begin tx q).1 := by
  cases tx with
  | single _ _ => trivial
  | tree x f ops =>
    have hs := h rfl
    exact edit_inv hs (done := []) (R := []) rfl (Shape.start hs) fun _ _ _ h => by cases h

end KameDag
