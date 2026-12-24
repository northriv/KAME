import KameDag.Local
/-!
Proof (6): each step of taking a snapshot and of `bundle()`.  No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

open Classical in
/-- The world after the event `e`. -/
noncomputable def World.after (w : World n α) : Event n α → World n α
  | .commit tx => w.apply tx
  | _ => w

/-- What has to be shown for a step. -/
def Ok (t : Fin k) (m : Mem n α) (g : Ghost n k) (w : World n α) (m' : Mem n α) (pc' : Pc n α) (e : Event n α) : Prop :=
  ∃ g', MemInv m' g' (w.after e) ∧ PcInv t m' g' pc' ∧ ∀ τ, τ ≠ t → Rely t τ m g m' g'

/-- What has to be shown for a step that leads to `r`. -/
def Fine (t : Fin k) (m : Mem n α) (g : Ghost n k) (w : World n α) (r : Option (Mem n α × Pc n α × Event n α)) : Prop :=
  ∀ m' pc' e, r = some (m', pc', e) → Ok t m g w m' pc' e

section
variable {m m' : Mem n α} {g g' : Ghost n k} {w : World n α} {t τ : Fin k}

theorem fine_none : Fine t m g w none := fun _ _ _ h => by cases h
theorem fine_same (hm : MemInv m g w) {pc' : Pc n α} {e} (h : PcInv t m g pc') (he : w.after e = w) :
    Fine t m g w (some (m, pc', e)) := fun _ _ _ e => by
  cases e; exact ⟨g, by rw [he]; exact hm, h, fun _ _ => .refl⟩
theorem fine_write {pc' : Pc n α} {e} (hm : MemInv m' g' w ∧ ∀ τ, Rely t τ m g m' g') (h : PcInv t m' g' pc')
    (he : w.after e = w) : Fine t m g w (some (m', pc', e)) := fun _ _ _ e => by
  cases e; exact ⟨g', by rw [he]; exact hm.1, h, fun τ _ => hm.2 τ⟩

/-! ## The kinds of writes -/

theorem det_own {a} {r : Packet n α} (h : (m.link a).content = .own r) : Det m g a :=
  fun _ _ h' => by rw [h] at h'; cases h'

/-- Gives a node its own packet.  The slots of the children do not change and are still up to date. -/
theorem quiet_write (hm : MemInv m g w) (t : Fin k) {a : Fin n} {q q' : Packet n α} (hq : Latest m a q)
    (hstamp : q' = q ∨ q'.stamp = 0) (hsub : q'.sub = q.sub) (hwf : WF a q') (hmi : q'.missing = q.missing)
    (hdet : Det m g a) :
    MemInv (m.set a (.own q')) (g.write t a m.next false none) (w.setVal a q'.val) ∧
      ∀ τ, Rely t τ m g (m.set a (.own q')) (g.write t a m.next false none) :=
  own_write hm t false hq hstamp (by funext c; simp only [Packet.kid, hsub]) hwf (fun b _ _ => .inl (by rw [hsub])) hdet
    nofun (fun _ h c s hc => by
      obtain ⟨h1, h2⟩ := hm.settled a q hq (.inl (hmi ▸ h)) c s (hsub ▸ hc)
      refine ⟨fun e => ?_, h1, h2⟩
      subst e; obtain ⟨_, h1⟩ := h1; exact hq.ne_self _ h1)
    (fun _ b s hl hb => by
      obtain ⟨⟨q0, h1, h2⟩, h3⟩ := hl q s hq (hsub ▸ hb)
      cases hq.of_own h1; exact ⟨hmi.trans h2, h3⟩)
    (fun τ _ b s hh => by
      obtain ⟨_, ⟨q0, h3, h4, h5⟩, _⟩ := hh
      cases hq.of_own h3; exact ⟨hmi.trans h4, hsub ▸ h5⟩)

/-- Gives a node its own packet, whose slots may be old from then on. -/
theorem mark_write (hm : MemInv m g w) (t : Fin k) {a : Fin n} {q : Packet n α} (hq : Latest m a q)
    (hdet : Det m g a) :
    MemInv (m.set a (.own q.markKids)) (g.write t a m.next true none) w ∧
      ∀ τ, Rely t τ m g (m.set a (.own q.markKids)) (g.write t a m.next true none) := by
  have := own_write hm t (q' := q.markKids) true hq markKids_stamp markKids_kid (hm.latest_wf hq).markKids
    (fun b _ _ => .inl (by rw [markKids_sub])) hdet
    (fun _ c s hc => by
      rw [markKids_sub] at hc
      have h1 := kid_pkt hc
      refine ⟨markKids_missing h1, ?_⟩
      unfold Packet.markKids; rw [hasKids_iff.mpr ⟨c, h1⟩]; rfl) nofun nofun
    (fun τ _ b s hh => by
      obtain ⟨_, ⟨q0, h3, h4, h5⟩, _⟩ := hh
      cases hq.of_own h3; exact ⟨markKids_missing (kid_pkt h5), by rw [markKids_sub]; exact h5⟩)
  rwa [World.setVal_same (markKids_val.trans (hm.val hq))] at this

/-- Writing a node's own packet does not affect a `bundle()` that is collecting. -/
theorem own_refOK {a p : Fin n} {q : Packet n α} : RefOK τ m g (m.set a (.own q)) p := fun c keep h h' => by
  by_cases hc : c = a
  · subst hc; rw [set_same] at h'; cases h'
  · exact absurd (set_ne hc) h

theorem Stack.own {a : Fin n} {q : Packet n α} (hm : MemInv m g w) (hr : Rely t t m g (m.set a (.own q)) g')
    {tx : Tx n α} {x outer} (h : Stack t m g tx x outer) : Stack t (m.set a (.own q)) g' tx x outer :=
  h.stable hm hr fun _ _ _ _ => own_refOK
theorem FrameC.own' {a : Fin n} {q : Packet n α} (hm : MemInv m g w) (hr : Rely t t m g (m.set a (.own q)) g')
    {F : Frame n α} (h : FrameC t m g F) : FrameC t (m.set a (.own q)) g' F :=
  h.stable hm hr fun _ _ => own_refOK

theorem Away.own {a : Fin n} {q : Packet n α} (hm : MemInv m g w) (hr : Rely t t m g (m.set a (.own q)) g')
    {F : Frame n α} {c w'} (hF : F.sup.id < m.next) (h : Away t m g F c w') : Away t (m.set a (.own q)) g' F c w' :=
  h.stable hm hr hF fun _ _ => own_refOK

theorem Stack.old {tx : Tx n α} {outer : List (Frame n α)} {F2} (h' : F2 ∈ outer) :
    ∀ {x}, Stack t m g tx x outer → F2.sup.id < m.next := by
  induction outer with
  | nil => cases h'
  | cons F outer ih =>
    intro x h
    rcases List.mem_cons.mp h' with rfl | h'
    · exact h.2.1.old
    · exact ih h' h.2.2

/-! ## Phase 1 -/

theorem giveUp_inv {tx : Tx n α} {x outer} (h : Stack t m g tx x outer) : PcInv t m g (giveUp tx outer) := by
  cases outer with
  | nil => trivial
  | cons F outer => exact h.2

theorem begin_frame {x : Fin n} {w' : Wrap n α} {q : Packet n α} (hq : w'.content = .own q) (hold : w'.id < m.next) :
    FrameC t m g (.begin x w' q) where
  old := hold
  orgOld _ _ h := by cases h
  own := ⟨q, hq, rfl, rfl, fun _ _ => rfl⟩
  took _ _ _ h := by cases h
  again _ _ _ _ _ h := by cases h

theorem Took.other {F : Frame n α} {c d : Fin n} {w' : Wrap n α} {s : Slot n α} (hdc : d ≠ c) (h : Took t m g F d) :
    Took t m g (F.take c w' s) d := by
  have e1 : (F.take c w' s).org d = F.org d := upd_ne _ _ hdc
  have e2 : (F.take c w' s).new.sub d = F.new.sub d := upd_ne _ _ hdc
  obtain ⟨w, h1, h2, h3, h4, h5⟩ := h
  refine ⟨w, e1.trans h1, ?_, fun s h => h3 s (e2 ▸ h), h4, fun keep h => ?_⟩
  · unfold Got; rw [e2]; exact h2
  · rw [e2]; exact h5 keep h

/-- Collected a child that has its own packet. -/
theorem Took.of_own {F : Frame n α} {c : Fin n} {q : Packet n α} (hl : (m.link c).content = .own q) (hwf : WF c q)
    (hs : Settled m g c q) : Took t m g (F.take c (m.link c) (.pkt q)) c := by
  have e1 : (F.take c (m.link c) (.pkt q)).org c = some (m.link c) := upd_same ..
  have e2 : (F.take c (m.link c) (.pkt q)).new.sub c = .pkt q := upd_same ..
  refine ⟨_, e1, .inr ⟨q, e2, hwf, .inl hl⟩, fun s h _ => ?_, .inl rfl, fun keep h => ?_⟩
  · rw [e2] at h; cases h; exact hs
  · rw [hl] at h; cases h

/-- Collected a child that is in this node already. -/
theorem Took.of_ref (hm : MemInv m g w) {F : Frame n α} {c : Fin n} {q : Packet n α} {keep}
    (hl : (m.link c).content = .ref F.node keep) (hq : Latest m c q) :
    Took t m g (F.take c (m.link c) (.pkt q)) c := by
  have e1 : (F.take c (m.link c) (.pkt q)).org c = some (m.link c) := upd_same ..
  have e2 : (F.take c (m.link c) (.pkt q)).new.sub c = .pkt q := upd_same ..
  refine ⟨_, e1, .inr ⟨q, e2, hm.latest_wf hq, .inr ⟨_, hl⟩⟩, fun s h _ => ?_, .inl rfl, fun keep h => ⟨q, e2, hq⟩⟩
  rw [e2] at h; cases h; exact hm.settled c q hq (.inr ⟨_, _, hl⟩)

/-- Made null the slot of a child that is in another parent. -/
theorem Took.of_null {F : Frame n α} {c : Fin n} {w' : Wrap n α} (h : Away t m g F c w') (hl : m.link F.node = F.sup)
    (hp : w'.content.parent ≠ some F.node) : Took t m g (F.take c w' .null) c := by
  have e1 : (F.take c w' .null).org c = some w' := upd_same ..
  have e2 : (F.take c w' .null).new.sub c = .null := upd_same ..
  obtain ⟨_, ⟨p, keep, h1⟩, h2⟩ := h
  obtain ⟨h3, h4⟩ := h2 hl
  refine ⟨w', e1, .inl ⟨e2, p, keep, h1, fun e => hp (by rw [h1, e]; rfl)⟩, fun s h => ?_, h3,
    fun keep h => absurd h (h4 hp keep)⟩
  rw [e2] at h; cases h

/-- Collects one child. -/
theorem FrameC.take {F : Frame n α} (h : FrameC t m g F) {c : Fin n} {w' : Wrap n α} {s : Slot n α}
    (hc : F.new.kid c = true) (hs : s ≠ .no) (hw : w'.id < m.next)
    (hs' : m.link F.node = F.sup → Took t m g (F.take c w' s) c) : FrameC t m g (F.take c w' s) := by
  have hkid : (F.new.set c s).kid = F.new.kid := by
    rw [set_kid]; funext d; by_cases hd : d = c
    · subst hd; rw [upd_same, hc]; cases s <;> simp_all
    · exact upd_ne _ _ hd
  refine ⟨h.old, fun d w1 h1 => ?_, ?_, fun hl d hk hd => ?_, fun hl d w1 hk hd ho hw1 => ?_⟩
  · by_cases hd : d = c
    · subst hd; simp only [Frame.take, upd_same] at h1; cases h1; exact hw
    · simp only [Frame.take, upd_ne _ _ hd] at h1; exact h.orgOld d w1 h1
  · obtain ⟨qs, h1, h2, h3, h4⟩ := h.own
    refine ⟨qs, h1, h2, hkid.trans h3, fun d hd => ?_⟩
    have hdc : d ≠ c := fun e => by subst e; simp [Frame.take] at hd
    simp only [Frame.take, upd_ne _ _ hdc] at hd
    exact (upd_ne F.new.sub _ hdc).trans (h4 d hd)
  · have hk : F.new.kid d = true := hkid ▸ hk
    by_cases hdc : d = c
    · subst hdc; exact hs' hl
    · simp only [Frame.take, upd_ne _ _ hdc] at hd
      exact (h.took hl d hk hd).other hdc
  · have hk : F.new.kid d = true := hkid ▸ hk
    have hdc : d ≠ c := fun e => by subst e; simp [Frame.take] at hd
    simp only [Frame.take, upd_ne _ _ hdc] at hd ho
    obtain ⟨h1, h2⟩ := h.again hl d w1 hk hd ho hw1
    have e2 : (F.take c w' s).new.sub d = F.new.sub d := upd_ne _ _ hdc
    refine ⟨?_, fun s h => h2 s (e2 ▸ h)⟩
    unfold Got; rw [e2]; exact h1

/-- While this node is as it was, the slot of a child not yet collected is that of the current packet. -/
theorem FrameC.now {F : Frame n α} (h : FrameC t m g F) (hl : m.link F.node = F.sup) :
    ∃ qs, Latest m F.node qs ∧ (m.link F.node).content = .own qs ∧ F.new.val = qs.val ∧ F.new.kid = qs.kid ∧
      ∀ c, F.done c = false → F.new.sub c = qs.sub c := by
  obtain ⟨qs, h1, h2⟩ := h.own
  have : (m.link F.node).content = .own qs := by rw [hl]; exact h1
  exact ⟨qs, .own this, this, h2⟩

variable [DecidableEq α]

theorem begin_event {tx : Tx n α} {q : Packet n α} : w.after (begin tx q).2 = w := rfl

/-- `bundle(x)` succeeds. -/
theorem bundled_inv (hm : MemInv m g w) {tx : Tx n α} {outer x} {q : Packet n α} (h : Stack t m g tx x outer)
    (hl : (m.link x).content = .own q) (hf : outer = [] → q.missing = false) (hset : Settled m g x q) :
    PcInv t m g (bundled tx outer x (m.link x) q).1 ∧ w.after (bundled tx outer x (m.link x) q).2 = w := by
  cases outer with
  | nil =>
    cases h
    exact ⟨begin_inv fun _ => ⟨hf rfl, hm.latest_wf (.own hl), hm.once (.own hl) (hf rfl)⟩, rfl⟩
  | cons F outer =>
    exact ⟨⟨h.2.1.take h.1 nofun (hm.old _) fun _ => .of_own hl (hm.latest_wf (.own hl)) hset, h.2.2⟩, rfl⟩

/-! ## Step by step -/

theorem fine_snapshot (hm : MemInv m g w) {tx : Tx n α} : ∀ ch, Fine t m g w (step m (.snapshot tx) ch) := by
  intro ch
  cases ch <;> try exact fine_none
  simp only [step]
  split
  · rename_i q hq
    split
    · rename_i hc
      refine fine_same hm (begin_inv fun hs => ?_) rfl
      have hf : q.missing = false := by simpa [hs] using hc
      exact ⟨hf, hm.latest_wf (.own hq), hm.once (.own hq) hf⟩
    · exact fine_same hm ⟨rfl, hm.old _, .inl ⟨q, hq⟩⟩ rfl
  · rename_i p keep hl
    refine fine_same hm ⟨trivial, by simp, p, hm.old _, ⟨keep, hl⟩, fun s hs => hm.wf _ s hs, rfl⟩ rfl

theorem fine_enter (hm : MemInv m g w) {tx : Tx n α} {outer x w'}
    (hp : PcInv t m g (.enter tx outer x w')) : ∀ ch, Fine t m g w (step m (.enter tx outer x w') ch) := by
  obtain ⟨hs, hold, hc⟩ := hp
  have wr : ∀ {r}, Latest m x r → Det m g x → Fine t m g w (some (m.set x (.own r),
      .collect tx outer (.begin x ((m.set x (.own r)).link x) r), .silent)) := fun {r} h1 h2 => by
    have hw := quiet_write hm t h1 (.inl rfl) rfl (hm.latest_wf h1) rfl h2
    rw [World.setVal_same (hm.val h1)] at hw
    exact fine_write hw ⟨begin_frame (by rw [set_same]) (hw.1.old x), hs.own hm (hw.2 t)⟩ rfl
  intro ch
  cases ch <;> try exact fine_none
  · simp only [step]
    split
    · rename_i i r hl
      split
      · rename_i hr
        have hl' : (m.link x).content = .own r := by rw [hl]
        have hr : r.missing = false := by simpa using hr
        have := bundled_inv hm hs hl' (fun _ => hr) (hm.settled x r (.own hl') (.inl hr))
        rw [hl] at this
        exact fine_same hm this.1 this.2
      · split
        · have hl' : (m.link x).content = .own r := by rw [hl]
          exact wr (.own hl') (det_own hl')
        · exact fine_none
    · rename_i i p r hl
      split
      · rename_i he
        have hl' : (m.link x).content = .ref p (some r) := by rw [hl]
        rcases hc with ⟨r', hc⟩ | ⟨p', r', hc, h⟩
        · rw [← he, hl'] at hc; cases hc
        · rw [← he, hl'] at hc; cases hc
          have h := h he
          exact wr h.2.1 fun p' keep h' => by rw [hl'] at h'; cases h'; exact h.2.2
      · exact fine_none
    · exact fine_none
  · exact fine_same hm (giveUp_inv hs) rfl
  · simp only [step]
    split
    · rename_i q hq; exact fine_same hm ⟨begin_frame hq hold, hs⟩ rfl
    · exact fine_none

theorem fine_disturbed (hm : MemInv m g w) {tx : Tx n α} {outer F}
    (hp : PcInv t m g (.disturbed tx F outer)) : ∀ ch, Fine t m g w (step m (.disturbed tx F outer) ch) := by
  intro ch
  cases ch <;> try exact fine_none
  simp only [step]
  split
  · exact fine_same hm hp rfl
  · exact fine_same hm (giveUp_inv hp.2) rfl

theorem fine_reinserted (hm : MemInv m g w) {tx : Tx n α} {outer F c w'}
    (hp : PcInv t m g (.reinserted tx F outer c w')) :
    ∀ ch, Fine t m g w (step m (.reinserted tx F outer c w') ch) := by
  obtain ⟨hF, hs, hk, hd, hn, hold, r, hr⟩ := hp
  intro ch
  cases ch <;> try exact fine_none
  simp only [step]
  split
  · rename_i hl
    refine fine_same hm ⟨⟨hk, hF, hs⟩, hold, .inr ⟨F.node, r, hr, fun he => ?_⟩⟩ rfl
    obtain ⟨qs, h1, _, _, h3, h4⟩ := hF.now hl
    have hr' : (m.link c).content = .ref F.node (some r) := by rw [he]; exact hr
    have hn' : ∀ s, qs.sub c ≠ .pkt s := fun s => h4 c hd ▸ hn s
    refine ⟨hr', .kept hr' h1 hn', fun r' s h5 h6 => ?_⟩
    cases h5.det h1; exact absurd h6 (hn' s)
  · exact fine_same hm (giveUp_inv hs) rfl

theorem fine_collect (hm : MemInv m g w) {tx : Tx n α} {outer F}
    (hp : PcInv t m g (.collect tx outer F)) : ∀ ch, Fine t m g w (step m (.collect tx outer F) ch) := by
  obtain ⟨hF, hs⟩ := hp
  intro ch
  cases ch <;> try exact fine_none
  · -- Phase 2
    simp only [step]
    split
    · rename_i hc
      obtain ⟨hd, hl⟩ := hc
      obtain ⟨qs, h1, h1', h2, h3, h4⟩ := hF.now hl
      have hslot : ∀ c, F.new.kid c = true → Took t m g F c := fun c hc => hF.took hl c hc (hd c hc)
      have hsame : ∀ c w1, m.link c = w1 → F.org c = some w1 → ∀ s, F.new.sub c = .pkt s →
          Latest m c s ∧ ((m.link c).content = .own s ∨ ∃ keep, (m.link c).content = .ref F.node keep) := by
        intro c w1 hw1 ho s hc
        obtain ⟨w2, e1, e2, _, _, e5⟩ := hslot c (kid_pkt hc)
        rw [ho] at e1; cases e1
        rcases e2 with ⟨e2, _⟩ | ⟨s', e2, _, e4⟩
        · rw [hc] at e2; cases e2
        · rw [hc] at e2; cases e2
          rw [← hw1] at e4
          refine ⟨?_, e4⟩
          rcases e4 with e4 | ⟨keep, e4⟩
          · exact .own e4
          · obtain ⟨s2, h5, h6⟩ := e5 keep e4
            rw [hc] at h5; cases h5; exact h6
      have hw := own_write hm t (q' := F.new.mark true) true h1 (.inr rfl) h3
        (.of_missing rfl fun c s hc => by
          have hc : F.new.sub c = .pkt s := hc
          obtain ⟨_, _, e2, _⟩ := hslot c (kid_pkt hc)
          rcases e2 with ⟨e2, _⟩ | ⟨s', e2, e3, _⟩ <;> rw [hc] at e2 <;> cases e2
          exact e3)
        (fun b keep hb => by
          cases hk : F.new.kid b with
          | true =>
            obtain ⟨_, _, _, _, _, h6⟩ := hslot b hk
            obtain ⟨s, h7, h8⟩ := h6 keep hb; exact .inr ⟨s, h8, h7⟩
          | false =>
            have hk' := hk; rw [h3] at hk'; rw [kid_false] at hk hk'
            exact .inl (hk.trans hk'.symm))
        (det_own h1') (fun _ _ _ _ => ⟨rfl, rfl⟩) nofun nofun
        (fun τ ht b s hh => by
          have hL := hh.latest
          obtain ⟨h5, ⟨q0, h6, _, h7⟩, _, h8⟩ := hh
          cases h1.of_own h6
          refine ⟨rfl, ?_⟩
          obtain ⟨w1, e1, e2, _, e5, _⟩ := hslot b (h3 ▸ kid_pkt h7)
          have e5 : m.link b = w1 := e5.resolve_right (Nat.lt_asymm (h8 t (Ne.symm ht)))
          rcases e2 with ⟨_, p', keep, e2, e3⟩ | ⟨s1, e2, _⟩
          · rcases h5 with h5 | ⟨_, h5⟩ <;> rw [e5, e2] at h5 <;> cases h5
            exact absurd rfl e3
          · cases (hsame b w1 e5 e1 s1 e2).1.det hL; exact e2)
      rw [World.setVal_same (v := (F.new.mark true).val) (h2.trans (hm.val h1))] at hw
      refine fine_write hw ⟨⟨hw.1.old _, fun c w1 h => Nat.lt_succ_of_lt (hF.orgOld c w1 h), by rw [set_same], rfl, rfl,
        fun c hc => ?_⟩, hs.own hm (hw.2 t), fun F2 hF2 he => ?_⟩ rfl
      · obtain ⟨w1, e1, e2, e3, _, _⟩ := hslot c hc
        refine ⟨w1, e1, e2, fun s hsc => ⟨fun _ hw1 => ?_, fun h => by cases h⟩⟩
        have hw1o := hF.orgOld c w1 e1
        obtain ⟨hw0, hsm⟩ := (hw.2 t).old hw1 hw1o
        have hcn : c ≠ F.node := link_eq_old hm.old hsm
        obtain ⟨hL, h4⟩ := hsame c w1 hw0 e1 s hsc
        refine ⟨⟨by rw [hsm]; exact h4, ⟨F.new.mark true, by rw [set_same], rfl, hsc⟩, ?_, fun t' ht' => ?_⟩,
          (e3 s hsc hw0).stable (hw.2 t) hsm hL⟩
        · rw [opn_on, hw1]; exact hw1o
        · rw [oth_new ht', hw1]; exact hw1o
      · rw [he, set_same]; intro h
        have := hs.old hF2; rw [← h] at this; exact Nat.lt_irrefl _ this
    · exact fine_none
  · exact fine_same hm (giveUp_inv hs) rfl
  · -- Phase 1
    rename_i c
    simp only [step]
    split
    · rename_i hc
      obtain ⟨hk, hnd⟩ := hc
      split
      · rename_i horg
        refine fine_same hm ⟨⟨hF.old, hF.orgOld, ?_, fun hl d hkd hd => ?_, fun hl d w1 hkd hd => ?_⟩, hs⟩ rfl
        · obtain ⟨qs, h1, h2, h3, h4⟩ := hF.own
          refine ⟨qs, h1, h2, h3, fun d hd => h4 d ?_⟩
          by_cases hdc : d = c
          · subst hdc; exact hnd
          · simpa only [upd_ne _ _ hdc] using hd
        · by_cases hdc : d = c
          · subst hdc
            obtain ⟨h1, h2⟩ := hF.again hl d _ hk hnd horg rfl
            obtain ⟨qs, h4, _, _, _, h5⟩ := hF.now hl
            refine ⟨m.link d, horg, h1, fun s h _ => h2 s h, .inl rfl, fun keep h => ?_⟩
            rcases h1 with ⟨_, p', keep', h1, h3⟩ | ⟨s, h1, _, h3 | ⟨_, h3⟩⟩
            · rw [h] at h1; cases h1; exact absurd rfl h3
            · rw [h] at h3; cases h3
            · exact ⟨s, h1, .inside h h4 (h5 d hnd ▸ h1)⟩
          · simp only [upd_ne _ _ hdc] at hd; exact hF.took hl d hkd hd
        · have hdc : d ≠ c := fun e => by subst e; simp at hd
          simp only [upd_ne _ _ hdc] at hd; exact hF.again hl d w1 hkd hd
      · have hdet : PcInv t m g (.climb (.collect tx outer F c (m.link c)) [(c, m.link c)]) ∨ ∃ r, (m.link c).content = .own r := by
          cases h : (m.link c).content with
          | own r => exact .inr ⟨r, rfl⟩
          | ref p keep => exact .inl ⟨⟨hk, hF, hs, hm.old _, ⟨p, keep, h⟩, fun _ => ⟨.inl rfl, fun hp keep' h' =>
              hp (by rw [h']; rfl)⟩⟩, by simp, p, hm.old _, ⟨keep, h⟩, fun s hs => hm.wf _ s hs, rfl⟩
        split
        · rename_i q hq
          split
          · exact fine_same hm ⟨⟨hk, hF, hs⟩, hm.old _, .inl ⟨q, hq⟩⟩ rfl
          · rename_i hq'
            exact fine_same hm ⟨hF.take hk nofun (hm.old _) fun _ => .of_own hq (hm.latest_wf (.own hq))
              (hm.settled c q (.own hq) (.inl (by simpa using hq'))), hs⟩ rfl
        · rename_i p keep hq
          have hdet := hdet.resolve_right fun ⟨r, h⟩ => by rw [hq] at h; cases h
          split
          · rename_i hpn
            subst hpn
            split
            · rename_i s hsl
              refine fine_same hm ?_ rfl
              split
              · exact hdet
              · refine ⟨hF.take hk nofun (hm.old _) fun hl => .of_ref hm hq ?_, hs⟩
                obtain ⟨qs, h4, _, _, _, h5⟩ := hF.now hl
                exact .inside hq h4 (h5 c hnd ▸ hsl)
            · rename_i q hsl
              have hsl : ∀ s, F.new.sub c ≠ .pkt s := fun s h => hsl s h
              refine fine_same hm ?_ rfl
              split
              · exact ⟨hF, hs, hk, hnd, hsl, hm.old _, q, hq⟩
              · refine ⟨hF.take hk nofun (hm.old _) fun hl => .of_ref hm hq ?_, hs⟩
                obtain ⟨qs, h4, _, _, _, h5⟩ := hF.now hl
                exact .kept hq h4 fun s => h5 c hnd ▸ hsl s
            · exact fine_same hm ⟨hF, hs⟩ rfl
          · exact fine_same hm hdet rfl
    · exact fine_none

omit [DecidableEq α] in
/-- One CAS of Phase 3. -/
theorem FrameP.next {F : Frame n α} (hF : FrameP t m g F) {c : Fin n} {x : Content n α}
    (hr : Rely t t m g (m.set c x) (g.write t c m.next false none))
    (hpc : F.node = c → ∀ q, (m.link c).content ≠ .own q)
    (hx : ∀ s, F.new.sub c = .pkt s → ∃ keep, x = .ref F.node keep) :
    FrameP t (m.set c x) (g.write t c m.next false none) { F with done := upd F.done c true } := by
  refine ⟨Nat.lt_succ_of_lt hF.old, fun d w1 h => Nat.lt_succ_of_lt (hF.orgOld d w1 h), hF.own, hF.miss, hF.stamp,
    fun d hkd => ?_⟩
  obtain ⟨w2, f1, f2, f3⟩ := hF.kids d hkd
  refine ⟨w2, f1, f2, fun s hs => ⟨fun hd hl2 => ?_, fun hd hl2 => ?_⟩⟩
  · have hdc : d ≠ c := fun e => by subst e; simp at hd
    simp only [upd_ne _ _ hdc] at hd
    rw [set_ne hdc] at hl2
    obtain ⟨hh, hset⟩ := (f3 s hs).1 hd hl2
    refine ⟨?_, hset.stable hr (set_ne hdc) hh.latest⟩
    obtain ⟨i1, ⟨q1, i2, i3⟩, i4, i5⟩ := hh
    have hp : F.node ≠ c := fun e => hpc e q1 (e ▸ i2)
    exact ⟨by rw [set_ne hdc]; exact i1, ⟨q1, by rw [set_ne hp]; exact i2, i3⟩, by rw [set_ne hdc, opn_off]; exact i4,
      fun t' ht' => by rw [set_ne hdc, oth_off]; exact i5 t' ht'⟩
  · have hp : F.node ≠ c := fun e => by
      have h1 : (m.set c x).link F.node = F.sup := hl2
      have := hF.old
      rw [e, set_same] at h1; rw [← h1] at this; exact Nat.lt_irrefl _ this
    by_cases hdc : d = c
    · subst hdc; rw [set_same]; obtain ⟨keep, h⟩ := hx s hs; exact ⟨⟨keep, h⟩, hF.old⟩
    · simp only [upd_ne _ _ hdc] at hd
      rw [set_ne hdc]; exact (f3 s hs).2 hd ((set_ne hp).symm.trans hl2)

theorem fine_phase3 (hm : MemInv m g w) {tx : Tx n α} {outer F}
    (hp : PcInv t m g (.phase3 tx outer F)) : ∀ ch, Fine t m g w (step m (.phase3 tx outer F) ch) := by
  obtain ⟨hF, hs, hout⟩ := hp
  have hwf : ∀ c s, F.new.sub c = .pkt s → WF c s := fun c s hc => by
    obtain ⟨_, _, e2, _⟩ := hF.kids c (kid_pkt hc)
    rcases e2 with ⟨e2, _⟩ | ⟨s', e2, e3, _⟩ <;> rw [hc] at e2 <;> cases e2
    exact e3
  -- the write after all the children are done
  have fin : F.allDone → m.link F.node = F.sup → ∀ q', q'.sub = F.new.sub → q'.val = F.new.val →
      (q' = F.new ∨ q'.stamp = 0) → WF F.node q' → (outer = [] → q'.missing = false) →
      Fine t m g w (some (m.set F.node (.own q'),
        (bundled tx outer F.node ((m.set F.node (.own q')).link F.node) q').1,
        (bundled tx outer F.node ((m.set F.node (.own q')).link F.node) q').2)) := by
    intro hd hl q' hsub hval hst hwf' hmi
    have hlo : (m.link F.node).content = .own F.new := by rw [hl]; exact hF.own
    have h1 : Latest m F.node F.new := .own hlo
    have hkid : ∀ c s, F.new.sub c = .pkt s → c ≠ F.node ∧ (∃ keep, (m.link c).content = .ref F.node keep) ∧
        g.opn F.node < (m.link c).id := fun c s hc => by
      obtain ⟨_, _, _, h⟩ := hF.kids c (kid_pkt hc)
      obtain ⟨h2, h3⟩ := (h s hc).2 (hd c (kid_pkt hc)) hl
      refine ⟨fun e => ?_, h2, Nat.lt_of_le_of_lt (hl ▸ hm.opn F.node) h3⟩
      obtain ⟨_, h2⟩ := h2; rw [e, hlo] at h2; cases h2
    have hw := own_write hm t (q' := q') false h1 hst (by funext c; simp only [Packet.kid, hsub]) hwf'
      (fun _ _ _ => .inl (by rw [hsub])) (det_own hlo) nofun (fun _ _ c s hc => hkid c s (hsub ▸ hc))
      (fun _ b s hL hb => absurd (hL _ s h1 (hsub ▸ hb)).2 (Nat.lt_asymm (hkid b s (hsub ▸ hb)).2.2))
      (fun τ ht b s hh => by
        obtain ⟨_, ⟨q0, h6, _, h7⟩, h8, _⟩ := hh
        cases h1.of_own h6
        exact absurd h8 (Nat.lt_asymm (hkid b s h7).2.2))
    rw [World.setVal_same (hval.trans (hm.val h1))] at hw
    have := bundled_inv hw.1 (hs.own hm (hw.2 t)) (by rw [set_same]) hmi fun c s hc => by
      obtain ⟨h2, h3, h4⟩ := hkid c s (hsub ▸ hc)
      rw [set_ne h2, opn_off]; exact ⟨h3, h4⟩
    exact fine_write hw this.1 this.2
  intro ch
  cases ch <;> try exact fine_none
  · -- Phase 4
    simp only [step]
    split
    · rename_i hc
      obtain ⟨hd, hl, hg⟩ := hc
      exact fin hd hl _ rfl rfl (.inr rfl) (.mk (fun _ => gate_spec hg) hwf) fun _ => rfl
    · exact fine_none
  · exact fine_same hm (giveUp_inv hs) rfl
  · -- Phase 3
    rename_i c
    simp only [step]
    split
    · rename_i hc
      obtain ⟨hk, hnd, horg⟩ := hc
      obtain ⟨w1, e1, e2, e3⟩ := hF.kids c hk
      rw [horg] at e1; cases e1
      have hout' : ∀ x : Content n α, ∀ F2, F2 ∈ outer → F2.node = F.node → (m.set c x).link F2.node ≠ F2.sup := by
        intro x F2 hF2 he h
        by_cases hc : F2.node = c
        · have := hs.old hF2
          rw [hc, set_same] at h; rw [← h] at this; exact Nat.lt_irrefl _ this
        · rw [set_ne hc] at h; exact hout F2 hF2 he h
      rcases e2 with ⟨h1, p', keep', h2, _⟩ | ⟨s, h1, _, h2⟩
      · -- a child with a null slot
        rw [ite_eq_left h1]
        obtain ⟨hm', hr, hL⟩ := copy_write hm t ⟨p', keep', h2⟩
        refine fine_write ⟨hm', hr⟩ ⟨hF.next (hr t) (fun _ q h => by rw [h2] at h; cases h)
          (fun s h => by rw [h1] at h; cases h), hs.stable hm (hr t) fun F2 _ _ _ d keep h3 h4 => ?_, hout' _⟩ rfl
        by_cases hdc : d = c
        · subst hdc
          rw [set_same] at h4
          obtain ⟨r, h5, _⟩ := hm.world d
          exact ⟨r, hL.mp h5, h5, .inr ⟨_, h4⟩⟩
        · exact absurd (set_ne hdc) h3
      · rw [ite_eq_right (by rw [h1]; nofun)]
        obtain ⟨hh, hset⟩ := (e3 s h1).1 hnd rfl
        have hL := hh.latest
        obtain ⟨_, ⟨q0, h6, h7, h8⟩, h9, h10⟩ := hh
        have hpc : F.node ≠ c := fun e => by
          rcases h2 with h2 | ⟨_, h2⟩
          · have h2' := h2; rw [← e, h6] at h2'; cases h2'
            exact get_ne_self _ _ [] (by rw [get_cons_pkt h8]; simp)
          · rw [← e, h6] at h2; cases h2
        obtain ⟨hm', hr, _⟩ := ref_write hm t (keep := none) hL (.own h6) h8 (.inl ⟨h6, hpc⟩) (fun _ h => by cases h)
          hset (h2.imp (fun h => ⟨h, h10⟩) id) (fun _ _ => .inl h9)
        refine fine_write ⟨hm', hr⟩ ⟨hF.next (hr t) (fun e => absurd e hpc) (fun _ _ => ⟨none, rfl⟩),
          hs.stable hm (hr t) fun F2 hF2 hl2 _ d keep h3 h4 => ?_, hout' _⟩ rfl
        by_cases hdc : d = c
        · subst hdc; rw [set_same] at h4
          have : F.node = F2.node := (Content.ref.inj h4).1
          exact absurd hl2 (hout F2 hF2 this.symm)
        · exact absurd (set_ne hdc) h3
    · exact fine_none
  · -- collect again
    refine fine_same hm ⟨⟨hF.old, hF.orgOld, ⟨F.new, hF.own, rfl, rfl, fun _ _ => rfl⟩, fun _ _ _ h => (by cases h),
      fun hl c w1 hk _ ho hw1 => ?_⟩, hs⟩ rfl
    obtain ⟨w2, e1, e2, e3⟩ := hF.kids c hk
    rw [show F.org c = some w1 from ho] at e1; cases e1
    refine ⟨e2, fun s hsc => ?_⟩
    cases hd : F.done c with
    | false => exact ((e3 s hsc).1 hd hw1).2
    | true =>
      obtain ⟨⟨keep, h1⟩, _⟩ := (e3 s hsc).2 hd hl
      have hl : m.link F.node = F.sup := hl
      exact hm.settled c s (.inside h1 (.own (by rw [hl]; exact hF.own)) hsc) (.inr ⟨_, _, h1⟩)
  · -- finish with `missing` still set
    simp only [step]
    split
    · rename_i hc
      obtain ⟨hd, hl, ho, _⟩ := hc
      exact fin hd hl _ rfl rfl (.inl rfl) (.of_missing hF.miss hwf) fun h => absurd h ho
    · exact fine_none
end

end KameDag
