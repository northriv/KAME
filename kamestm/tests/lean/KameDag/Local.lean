import KameDag.Thread
/-!
Proof (6): the writes and the changes to the thread's own copy.  No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {m : Mem n α} {g : Ghost n k} {t : Fin k}

omit [DecidableEq α] in
theorem placed_mem {x : Fin n} {f} {done rest : List (Op n α)} {path c} :
    (Tx.tree x f (done ++ rest)).placed rest path c = true ↔ ⟨path, .online c⟩ ∈ done := by
  have e : (done ++ rest).take ((done ++ rest).length - rest.length) = done := by simp
  unfold Tx.placed; simp only [e, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨l, act⟩, h1, h2, h3⟩
    cases act <;> simp [Act.isOnline] at h2
    subst h2; subst h3; exact h1
  · intro h; exact ⟨_, h, by simp [Act.isOnline], rfl⟩

theorem edit_inv {x : Fin n} {f total} {old : Packet n α} (hs : SnapOK x old) :
    ∀ {ops new}, Mid m g x (f (old.view x)) old new ops total → PcInv t m g (edit (.tree x f total) old new ops) := by
  intro ops
  induction ops with
  | nil =>
    rintro new ⟨done, R, A, ht, h, hg, hA⟩
    rw [List.append_nil] at ht; subst ht
    exact ⟨hs, R, A, h, hg, hA⟩
  | cons op ops ih =>
    rintro new ⟨done, R, A, ht, h, hg, hA⟩
    have ht' : total = (done ++ [op]) ++ ops := by rw [ht]; simp
    obtain ⟨path, act⟩ := op
    cases act with
    | insert c =>
      rw [KameDag.edit]; split
      · rename_i new' he; exact ih ⟨_, R, A, ht', h.add (.inl rfl) he, hg, hA⟩
      · trivial
    | online c =>
      rw [KameDag.edit]; split
      · rename_i new' he
        obtain ⟨r, r', h1, h2, h3⟩ := edit_get he
        have hst : ∀ r r' : Packet n α, Packet.add c r = some r' → r'.stamp = 0 := fun r r' e => by
          rw [(add_spec e).2]; rfl
        split
        · exact ih ⟨_, R, A, ht', h.add (.inr rfl) he, hg, hA⟩
        · rename_i hpl
          refine ⟨hs, rfl, rfl, hs, ⟨_, R, A, ht', h.add (.inr rfl) he, hg, hA, fun q hq => ?_, by simp⟩,
            edit_stamp hst he [] path new' rfl (by simp), r', h3, ?_⟩
          · exact hpl (by rw [ht]; exact placed_mem.mpr (h.aon _ _ _ hq))
          · rw [(add_spec h2).2]; exact ⟨upd_same .., rfl⟩
      · trivial
    | write S f' =>
      rw [KameDag.edit]; split
      · rename_i hS; split
        · rename_i hv; exact ih ⟨_, R, A, ht', h.put hS hv, hg, hA⟩
        · trivial
      · trivial
    | swap =>
      rw [KameDag.edit]; split
      · rename_i new' he; exact ih ⟨_, R, A, ht', h.swap he, hg, hA⟩
      · trivial
    | release c =>
      rw [KameDag.edit]; split
      · rename_i new' keep he hk
        obtain ⟨r, r', h1, h2, h3⟩ := edit_get he
        have hk : r.sub c = .pkt keep := by simpa [Packet.slot, h1] using hk
        split
        · rename_i s0 h0
          obtain ⟨r0, h4, h5⟩ : ∃ r0, old.get path = some r0 ∧ r0.sub c = .pkt s0 := by
            unfold Packet.slot at h0; split at h0
            · rename_i r0 h4; exact ⟨r0, h4, h0⟩
            · cases h0
          have hsh := (h.release (R' := (path, c, keep) :: R) he fun r1 h4' => by
            rw [h1] at h4'; cases h4'; exact .inr ⟨keep, hk, rfl, .inl ⟨r0, s0, h4, h5⟩⟩).markKids
          have hst : ∀ r r' : Packet n α, Packet.drop c r = some r' → r'.stamp = 0 := fun r r' e => by
            rw [(drop_spec e).2]; rfl
          refine ⟨hs, ?_⟩
          rw [h0]
          refine ⟨_, R, A, ht', hsh, hg, hA, fun s hm => h.roff _ _ _ hm r (.inl h1) keep hk, fun l1 l2 r2 e h7 => ?_, ?_,
            r0, s0, h4, h5⟩
          · obtain ⟨r3, h8, _, h9⟩ := markKids_get h7
            have := edit_stamp hst he l1 l2 r3 e h8
            rcases h9 with rfl | h9
            · exact this
            · exact h9
          · cases path with
            | nil => exact ⟨_, get_nil⟩
            | cons d path => exact ⟨r', by rw [get_of_sub markKids_sub]; exact h3⟩
        · rename_i h0
          split
          · rename_i hpl
            have hpl : ⟨path, .online c⟩ ∈ done ++ [⟨path, .release c⟩] := placed_mem.mp (by rw [← ht']; exact hpl)
            have hpl : ⟨path, .online c⟩ ∈ done :=
              (List.mem_append.mp hpl).resolve_right fun h => by cases List.mem_singleton.mp h
            -- the child inserted is there
            obtain ⟨q, hq⟩ : ∃ q, (path, c, q) ∈ A := by
              obtain ⟨r1, h4, h5⟩ := h.onl _ _ hpl
              obtain ⟨r2, h6, _, _, h7⟩ := h.src _ _ (.inl h1)
              cases At.uniq h.aoff h.auniq h4 h6
              refine (h7 c keep hk).resolve_left fun ⟨s, h8⟩ => ?_
              rcases h5 with h5 | h5
              · exact h5 s h8
              · exact h0 s (by simp [Packet.slot, h5, h8])
            refine ⟨hs, ?_⟩
            split
            · rename_i s h4; exact absurd h4 (h0 s)
            · exact ⟨_, R, A, q, ht', (h.release (R' := (path, c, keep) :: R) he fun r1 h4' => by
                rw [h1] at h4'; cases h4'; exact .inr ⟨keep, hk, rfl, .inr ⟨q, hq⟩⟩).markKids, hg, hA, hq⟩
          · trivial
      · rename_i new' he hk
        obtain ⟨r, r', h1, h2, h3⟩ := edit_get he
        refine ih ⟨_, R, A, ht', (h.release he fun r1 h4 => ?_).markKids, hg, hA⟩
        rw [h1] at h4; cases h4
        exact .inl ⟨rfl, fun s h5 => hk s (by simpa [Packet.slot, h1] using h5)⟩
      · trivial

/-- The snapshot is settled; on to the writes and the changes. -/
theorem begin_inv {tx : Tx n α} {q : Packet n α} (h : tx.isSingle = false → SnapOK tx.node q) :
    PcInv t m g (begin tx q).1 := by
  cases tx with
  | single _ _ => trivial
  | tree x f ops =>
    have hs := h rfl
    exact edit_inv hs ⟨[], [], [], rfl, Shape.start hs.2.1, fun _ _ _ h => (by cases h), fun h => absurd rfl h⟩

end KameDag
