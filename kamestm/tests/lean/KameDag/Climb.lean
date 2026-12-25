import KameDag.Commit
/-!
Proof (9): each step of walking up the parents (`walkUpChain`, `snapshotForUnbundle`) and of `unbundle()`.
No need to read this; Lean checks it.
-/
namespace KameDag

variable {n k : Nat} {α : Type}

section
variable {m m' : Mem n α} {g g' : Ghost n k} {w : World n α} {t τ : Fin k}

theorem again_inv {why : Why n α} (h : WhyInv t m g why) : PcInv t m g why.again := by
  cases why with
  | commit => exact h
  | collect => exact ⟨h.2.1, h.2.2.1⟩
  | online => exact h.1
  | _ => trivial

/-- The packet found. -/
theorem found_spec {up q : Packet n α} {a w'} (h : found up a w' = some q) :
    up.sub a = .pkt q ∨ ((∀ s, up.sub a ≠ .pkt s) ∧ ∃ p, w'.content = .ref p (some q)) := by
  unfold found at h
  split at h
  · rename_i s _ hs; cases h; exact .inl hs
  · rename_i p s hs hw; cases h; exact .inr ⟨hw, p, hs⟩
  · cases h

/-- When the root is read: if the wrappers on the way are all as they were, every packet found is current. -/
theorem walk_intro (hm : MemInv m g w) {Φ : Packet n α → Prop} {z : Fin n} (hΦ : ∀ q, Latest m z q → Φ q)
    {l : List (Fin n × Wrap n α)} : ∀ {p : Fin n} {up : Packet n α}, Latest m p up → Route m z p l → Walk m Φ up l := by
  induction l with
  | nil => exact fun _ _ => trivial
  | cons a l ih =>
    obtain ⟨a, w'⟩ := a
    intro p up hu hR hl
    obtain ⟨_, ⟨keep, hc⟩, _, hR⟩ := hR
    have hc' : (m.link a).content = .ref p keep := by rw [hl]; exact hc
    obtain ⟨q, hq, _⟩ := hm.world a
    refine ⟨q, ?_, fun e => hΦ q ?_, ih hq hR⟩
    · unfold found
      rcases hq.of_ref hc' hu with h1 | ⟨h1, rfl⟩
      · rw [h1]
      · rw [hc]; rcases slot_cases (up.sub a) with h | h | ⟨s, h⟩
        · rw [h]
        · rw [h]
        · exact absurd h (h1 s)
    · subst e; rw [← show a = z from hR]; exact hq

theorem Chain.snoc {es : List (Entry n α)} {up lv : Level n α} (h2 : Under m up lv) (hw : WF up.node up.pkt) :
    ∀ {l}, Chain m l es up → Chain m l (es ++ [up.entry]) lv := by
  induction es with
  | nil => exact fun h => ⟨up, rfl, h, hw, h2⟩
  | cons e es ih => exact fun ⟨l', h1, h3, h4, h5⟩ => ⟨l', h1, h3, h4, ih h5⟩

theorem Todo.snoc {es : List (Entry n α)} {up lv : Level n α} (h : Todo m g es up) (h2 : Under m up lv)
    (hw : WF up.node up.pkt) : Todo m g (es ++ [up.entry]) lv := by
  cases es with
  | nil => exact ⟨up, rfl, h, hw, h2⟩
  | cons e es => obtain ⟨l, h1, h3, h4, h5⟩ := h; exact ⟨l, h1, h3, h4, h5.snoc h2 hw⟩

/-- The first CAS is done. -/
theorem Chain.next {l : Level n α} (hr : Rely t t m g (m.set l.node (.own l.pkt.renewed)) (g.write t l.node m.next true))
    (hL : Latest m l.node l.pkt) {es : List (Entry n α)} {me : Level n α} (h : Chain m l es me) :
    Todo (m.set l.node (.own l.pkt.renewed)) (g.write t l.node m.next true) es me := by
  have key : ∀ l' : Level n α, Under m l l' →
      Ready (m.set l.node (.own l.pkt.renewed)) (g.write t l.node m.next true) l' := by
    rintro l' ⟨h1, keep, h2, h3⟩
    refine ⟨hr.lt h1, fun hl' => ?_⟩
    obtain ⟨h4, h5⟩ := hr.old hl' h1
    have h6 : (m.link l'.node).content = .ref l.node keep := by rw [h4]; exact h2
    have hne : l'.node ≠ l.node := fun e => hL.ne_self keep (e ▸ h6)
    have h7 : Latest m l'.node l'.pkt := by
      rcases h3 with h3 | ⟨h3, rfl⟩
      · exact .inside h6 hL h3
      · exact .kept h6 hL h3
    refine ⟨latest_own (q' := l.pkt.renewed) hL (fun _ _ _ => .inl rfl) h7 hne, fun p k' h => ?_⟩
    · rw [h5, h6] at h; cases h; rw [opn_on, h5, h4]; exact h1
  cases es with
  | nil => exact key me h
  | cons e es => obtain ⟨l', h1, h2, h3, h4⟩ := h; exact ⟨l', h1, key l' h2, h3, h4.stable hr⟩

variable [DecidableEq α]

theorem fine_climb (hm : MemInv m g w) {why : Why n α} {path}
    (hp : PcInv t m g (.climb why path)) : ∀ ch, Fine t m g w (step m (.climb why path) ch) := by
  obtain ⟨hw, hne, p0, hR⟩ := hp
  intro ch
  cases ch <;> try exact fine_none
  · simp only [step]
    split
    · rename_i a i p keep rest
      have hpp : p = p0 := by obtain ⟨_, ⟨_, h⟩, _⟩ := hR; cases h; rfl
      subst hpp
      split
      · rename_i q hq
        have hL : Latest m p q := .own hq
        refine fine_same hm ⟨hw, by simp, hR, hm.latest_wf hL, ⟨hm.old _, fun _ => ⟨hL, det_own hq⟩⟩, ?_⟩ rfl
        refine walk_intro hm (fun q h2 => ?_) hL hR
        cases why with
        | snapshot tx => exact fun h5 => hm.once h2 h5
        | _ => trivial
      · rename_i p' keep' hq
        exact fine_same hm ⟨hw, by simp, p', hm.old _, ⟨keep', hq⟩, fun s hs => hm.wf _ s hs, hR⟩ rfl
    · exact fine_none
  · exact fine_same hm (again_inv hw) rfl

/-- Back at the bottom. -/
theorem arrive_inv {why : Why n α} {es} {me : Level n α} (hw : WhyInv t m g why) (hn : me.node = why.start)
    (hwf : WF me.node me.pkt) (hold : me.wrap.id < m.next)
    (hc : ∃ p keep, me.wrap.content = .ref p keep ∧ ∀ s, keep = some s → WF me.node s)
    (ht : Todo m g es me) (hl : Leaf why me.pkt) :
    PcInv t m g (arrive why es me).1 ∧ w.after (arrive why es me).2 = w := by
  unfold arrive
  cases why with
  | snapshot tx =>
    simp only
    split
    · rename_i h1
      refine ⟨begin_inv fun hsi => ?_, rfl⟩
      have h1 : me.pkt.missing = false := by simpa [hsi] using h1
      have hn : me.node = tx.node := hn
      exact ⟨h1, hn ▸ hwf, hl h1⟩
    · obtain ⟨p, keep, h1, h2⟩ := hc
      exact ⟨⟨trivial, by simp, p, hold, ⟨keep, h1⟩, fun s hs => h2 s (by rw [h1] at hs; exact hs), hn⟩, rfl⟩
  | promote tx => exact ⟨⟨hw, hn, hwf, hold, ht, trivial⟩, rfl⟩
  | collect tx outer F c w' => exact ⟨⟨hw, hn, hwf, hold, ht, trivial⟩, rfl⟩
  | online tx j => exact ⟨⟨hw, hn, hwf, hold, ht, trivial⟩, rfl⟩
  | commit tx old next goal =>
    simp only
    split
    · rename_i h1
      refine ⟨⟨hw, hn, hwf, hold, ht, ?_⟩, rfl⟩
      cases tx with
      | single => trivial
      | tree x f ops => simpa [Tx.isSingle, Arrived] using h1
    · exact ⟨trivial, rfl⟩

theorem fine_check (hm : MemInv m g w) {why : Why n α} {up es todo}
    (hp : PcInv t m g (.check why up es todo)) :
    ∀ ch, Fine t m g w (step m (.check why up es todo) ch) := by
  obtain ⟨hw, hne, hR, hwf, ht, hW⟩ := hp
  intro ch
  cases ch <;> try exact fine_none
  · simp only [step]
    split
    · rename_i a w' rest
      obtain ⟨hold, ⟨keep, hc⟩, hwwf, hR⟩ := hR
      split
      · rename_i hl
        obtain ⟨q, hf, hleaf, hW⟩ := hW hl
        have h3 := found_spec hf
        -- the next level
        have hunder : Under m up ⟨a, w', q⟩ := by
          refine ⟨hold, keep, hc, h3.imp id fun ⟨h4, p, h5⟩ => ⟨h4, ?_⟩⟩
          rw [hc] at h5; exact (Content.ref.inj h5).2
        have hwf' : WF a q := by
          rcases h3 with h3 | ⟨_, p, h3⟩
          · exact hwf.sub h3
          · exact hwwf _ (by rw [h3]; rfl)
        have h7 := ht.snoc hunder hwf
        have key : Fine t m g w (if rest ≠ [] then some (m, .check why ⟨a, w', q⟩ (es ++ [up.entry]) rest, .silent) else
              some (m, (arrive why (es ++ [up.entry]) ⟨a, w', q⟩).1, (arrive why (es ++ [up.entry]) ⟨a, w', q⟩).2)) := by
          split
          · rename_i hrest
            exact fine_same hm ⟨hw, hrest, hR, hwf', h7, hW⟩ rfl
          · rename_i hrest
            have hrest : rest = [] := by simpa using hrest
            subst hrest
            have := arrive_inv (w := w) hw (me := ⟨a, w', q⟩) hR hwf' hold
              ⟨up.node, keep, hc, fun s hs => hwwf s (by rw [hc]; exact hs)⟩ h7 (hleaf rfl)
            exact fine_same hm this.1 this.2
        rcases h3 with h3 | ⟨h3, p, h5⟩
        · rw [h3]; exact key
        · rw [h5]
          rcases slot_cases (up.pkt.sub a) with h | h | ⟨s, h⟩
          · rw [h]; exact key
          · rw [h]; exact key
          · exact absurd h (h3 s)
      · exact fine_same hm (again_inv hw) rfl
    · exact fine_none
  · exact fine_same hm (again_inv hw) rfl

omit [DecidableEq α] in
/-- When this thread itself has replaced the wrapper of the parent it is bundling. -/
theorem FrameC.follow (hm : MemInv m g w) {F : Frame n α} {l : Level n α} (h : FrameC t m g F)
    (hr : Rely t t m g (m.set l.node (.own l.pkt.renewed)) (g.write t l.node m.next true))
    (hn : l.node = F.node) (hs : F.sup = l.wrap) (hl : m.link l.node = l.wrap) (hL : Latest m l.node l.pkt) :
    FrameC t (m.set l.node (.own l.pkt.renewed)) (g.write t l.node m.next true)
      { F with sup := (m.set l.node (.own l.pkt.renewed)).link l.node } := by
  have hl' : m.link F.node = F.sup := by rw [← hn, hs]; exact hl
  obtain ⟨qs, h1, h2, h3, h4, h5⟩ := h.now hl'
  have hF : Latest m F.node qs := h1
  rw [← hn] at h1; cases hL.det h1
  have h' := h.own' hm hr
  refine ⟨by rw [set_same]; exact Nat.lt_succ_self _, h'.orgOld,
    ⟨l.pkt.renewed, by rw [set_same], h3, h4.trans mark_kid.symm, h5⟩, fun _ c hk hd => ?_, fun _ c w1 hk hd ho hw => ?_⟩
  · obtain ⟨w1, e1, e2, e3, e5, e6⟩ := h.took hl' c hk hd
    refine ⟨w1, e1, e2, fun s hsc hw1 => ?_, ?_, fun keep hk' => ?_⟩
    · obtain ⟨h6, h7⟩ := hr.old hw1 (h.orgOld c w1 e1)
      exact (e3 s hsc h6).stable hr h7
    · show _ ∨ ((g.write t l.node m.next true).oth t F.node < _ ∧ _)
      rw [oth_self]
      by_cases hc : c = l.node
      · subst hc; rw [set_same]
        exact .inr ⟨Nat.lt_of_le_of_lt (Nat.le_trans (hm.oth _ _) (hm.opn _)) (hm.old _), hm.born _⟩
      · rw [set_ne hc]; exact e5
    · by_cases hc : c = l.node
      · subst hc; rw [set_same] at hk'; cases hk'
      · rw [set_ne hc] at hk'
        obtain ⟨s, h6, h7⟩ := e6 keep hk'
        exact ⟨s, h6, latest_own (q' := l.pkt.renewed) hL (fun _ _ _ => .inl rfl) h7 hc⟩
  · obtain ⟨h6, h7⟩ := hr.old hw (h.orgOld c w1 ho)
    obtain ⟨h8, h9⟩ := h.again hl' c w1 hk hd ho h6
    exact ⟨h8, fun s hsc => (h9 s hsc).stable hr h7⟩

omit [DecidableEq α] in
theorem Away.follow (hm : MemInv m g w) {F : Frame n α} {l : Level n α} {c w'} (h : Away t m g F c w')
    (hl : m.link F.node = F.sup) {q x : Packet n α} :
    Away t (m.set l.node (.own q)) (g.write t l.node m.next true) { F with sup := ⟨m.next, .own x⟩ } c w' := by
  obtain ⟨h1, h2, h3⟩ := h
  obtain ⟨h4, h5⟩ := h3 hl
  refine ⟨Nat.lt_succ_of_lt h1, h2, fun _ => ?_⟩
  show (_ ∨ ((g.write t l.node m.next true).oth t F.node < _ ∧ _)) ∧ _
  rw [oth_self]
  by_cases hc : c = l.node
  · subst hc; rw [set_same]
    exact ⟨.inr ⟨Nat.lt_of_le_of_lt (Nat.le_trans (hm.oth _ _) (hm.opn _)) (hm.old _), hm.born _⟩, fun _ _ h => by cases h⟩
  · rw [set_ne hc]; exact ⟨h4, h5⟩

theorem fine_unbundle (hm : MemInv m g w) {why : Why n α} {es me}
    (hp : PcInv t m g (.unbundle why es me)) :
    ∀ ch, Fine t m g w (step m (.unbundle why es me) ch) := by
  obtain ⟨hw, hn, hwf, hold, ht, harr⟩ := hp
  have fail : ∀ r, r = some (m, Pc.idle, Event.silent) ∨ r = some (m, why.again, Event.silent) → Fine t m g w r := by
    rintro r (rfl | rfl)
    · exact fine_same hm trivial rfl
    · exact fine_same hm (again_inv hw) rfl
  intro ch
  cases ch with
  | start => exact fine_none
  | child => exact fine_none
  | same => exact fine_none
  | leave => exact fine_none
  | other => exact fine_none
  | fail =>
    simp only [step]; refine fail _ ?_
    clear fail hw hn harr; split <;> simp
  | collide =>
    cases why with
    | collect tx outer F c w' =>
      simp only [step]; split
      · rename_i h
        exact fine_same hm ⟨hw.2.1.take hw.1 nofun hw.2.2.2.1 fun hl => .of_null hw.2.2.2 hl h, hw.2.2.1⟩ rfl
      · exact fine_none
    | _ => exact fine_none
  | ok =>
    cases es with
    | cons e es =>
      -- make them `missing`, from the top down
      simp only [step]
      split
      · rename_i hl
        obtain ⟨l, rfl, h1, h2, h3⟩ := ht
        have hl : m.link l.node = l.wrap := hl
        obtain ⟨h4, h5⟩ := h1.2 hl
        have hq := renew_write hm t h4 h5
        have hr := hq.2 t
        have hnext : Todo (m.set l.node (.own l.pkt.renewed)) (g.write t l.node m.next true) es me := h3.next hr h4
        have hfin : ∀ why', WhyInv t (m.set l.node (.own l.pkt.renewed)) (g.write t l.node m.next true) why' →
            why'.start = why.start → Arrived me why' →
            PcInv t (m.set l.node (.own l.pkt.renewed)) (g.write t l.node m.next true) (.unbundle why' es me) :=
          fun why' h1 h2 h3 => ⟨h1, hn.trans h2.symm, hwf, hr.lt hold, hnext, h3⟩
        cases why with
        | snapshot tx => exact fine_write hq (hfin _ trivial rfl trivial) rfl
        | promote tx => exact fine_write hq (hfin _ trivial rfl trivial) rfl
        | online tx j => exact fine_write hq (hfin (.online tx j) ⟨hw.1.stable hm hr, hw.2⟩ rfl trivial) rfl
        | commit tx old next goal =>
          exact fine_write hq (hfin (.commit tx old next goal) (CommitInv.stable hm hr hw) rfl harr) rfl
        | collect tx outer F c w' =>
          obtain ⟨hk, hF, hst, haw⟩ := hw
          simp only [Why.follow]
          by_cases he : l.entry.node = F.node
          · have he' : l.node = F.node := he
            rw [ite_eq_left he]
            by_cases hsup : F.sup = l.entry.old
            · rw [ite_eq_left hsup]
              have hl' : m.link F.node = F.sup := by rw [← he', hl]; exact hsup.symm
              refine fine_write hq (hfin (.collect tx outer _ c w') ⟨hk, hF.follow hm hr he' hsup hl h4, hst.own hm hr, ?_⟩ rfl
                trivial) rfl
              show Away t _ _ { F with sup := (m.set l.node (.own l.pkt.renewed)).link l.node } c w'
              rw [set_same]; exact haw.follow hm hl'
            · rw [ite_eq_right hsup]
              exact fine_write hq ⟨hF.own' hm hr, hst.own hm hr⟩ rfl
          · rw [ite_eq_right he]
            exact fine_write hq (hfin (.collect tx outer F c w') ⟨hk, hF.own' hm hr, hst.own hm hr, haw.own hm hr hF⟩ rfl
              trivial) rfl
      · exact fine_none
    | nil =>
      -- take out the node itself at last
      simp only [step]
      split
      · rename_i hl
        obtain ⟨h4, h5⟩ := ht.2 hl
        have hq := quiet_write hm t h4 (q' := me.pkt) (.inl rfl) rfl hwf rfl h5
        rw [World.setVal_same (hm.val h4)] at hq
        have hr := hq.2 t
        cases why with
        | snapshot tx => exact fine_none
        | promote tx => exact fine_write hq trivial rfl
        | commit tx old next goal =>
          cases tx with
          | tree x f ops =>
            have hn : me.node = x := hn
            have harr : me.pkt = old := harr
            rw [hn] at h4 h5; rw [harr] at h4
            simp only [hn]
            exact commit_ok hm hw h4 h5
          | single x f => exact fine_write hq trivial rfl
        | online tx j =>
          have hn : me.node = j.c := hn
          have hown : ((m.set me.node (.own me.pkt)).link j.c).content = .own me.pkt := by rw [← hn, set_same]
          exact fine_write hq (gathered_inv (hw.1.stable hm hr) hw.2 (hq.1.old _) (fun _ => ⟨me.pkt, hown⟩) fun hf =>
            ⟨hq.1.old _, hn ▸ hwf, .inl ⟨hown, fun _ => hq.1.settled _ _ (.own hown) (.inl hf)⟩⟩) rfl
        | collect tx outer F c w' =>
          have hn : me.node = c := hn
          subst hn
          obtain ⟨hk, hF, hst, _⟩ := hw
          refine fine_write hq ?_ rfl
          have hown : ((m.set me.node (.own me.pkt)).link me.node).content = .own me.pkt := by rw [set_same]
          split
          · exact ⟨⟨hk, hF.own' hm hr, hst.own hm hr⟩, hq.1.old _, me.pkt, hown⟩
          · rename_i hmi
            exact ⟨(hF.own' hm hr).take hk nofun (hq.1.old _) fun _ => .of_own hown hwf
              (hq.1.settled _ _ (.own hown) (.inl (by simpa using hmi))), hst.own hm hr⟩
      · exact fine_none

/-! ## One step -/

theorem step_ok (hm : MemInv m g w) {pc : Pc n α} (hp : PcInv t m g pc) (ch) : Fine t m g w (step m pc ch) := by
  cases pc with
  | idle => cases ch <;> first | exact fine_none | exact fine_same hm trivial rfl
  | snapshot tx => exact fine_snapshot hm ch
  | enter tx outer x w => exact fine_enter hm hp ch
  | collect tx outer F => exact fine_collect hm hp ch
  | phase3 tx outer F => exact fine_phase3 hm hp ch
  | disturbed tx F outer => exact fine_disturbed hm hp ch
  | gather tx j => exact fine_gather hm hp ch
  | attach tx j w q => exact fine_attach hm hp ch
  | release tx old new path c keep ops => exact fine_release hm hp ch
  | commit tx old next goal => exact fine_commit hm hp ch
  | unload tx old u => exact fine_unload hm hp ch
  | climb why path => exact fine_climb hm hp ch
  | check why up es todo => exact fine_check hm hp ch
  | unbundle why es me => exact fine_unbundle hm hp ch
  | crashed => exact hp.elim
end

end KameDag
