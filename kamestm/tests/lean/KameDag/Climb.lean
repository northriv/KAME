import KameDag.Commit
/-!
Proof (8): each step of walking up the parents (`walkUpChain`, `snapshotForUnbundle`) and of `unbundle()`.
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
  | _ => trivial

/-- The level that was found. -/
theorem found_spec {up lv : Level n α} {a w'} (h : found up a w' = some lv) : lv.node = a ∧ lv.wrap = w' ∧
    ((lv.root = false ∧ up.pkt.sub a = .pkt lv.pkt) ∨
      (lv.root = true ∧ (∀ s, up.pkt.sub a ≠ .pkt s) ∧ ∃ p, w'.content = .ref p (some lv.pkt))) := by
  unfold found at h
  split at h
  · rename_i s _ hs; cases h; exact ⟨rfl, rfl, .inl ⟨rfl, hs⟩⟩
  · rename_i p s hs hw; cases h; exact ⟨rfl, rfl, .inr ⟨rfl, hw, p, hs⟩⟩
  · cases h

/-- When the root is read: if the wrappers on the way are all as they were, every packet found is current. -/
theorem walk_intro (hm : MemInv m g w) {Φ : Level n α → Prop} {z : Fin n} {l : List (Fin n × Wrap n α)} :
    ∀ {up : Level n α}, Latest m up.node up.pkt → Route m z up.node l →
      (∀ lv, Latest m lv.node lv.pkt → lv.node = z → Φ lv) → Walk m g Φ up l := by
  induction l with
  | nil => exact fun _ _ _ => trivial
  | cons a l ih =>
    obtain ⟨a, w'⟩ := a
    intro up hu hR hΦ hl
    obtain ⟨_, ⟨keep, hc⟩, _, hR⟩ := hR
    have hc' : (m.link a).content = .ref up.node keep := by rw [hl]; exact hc
    obtain ⟨q, hq, _⟩ := hm.world a
    have hz : l = [] → a = z := fun e => by subst e; exact hR
    rcases hq.of_ref hc' hu with h1 | ⟨h1, rfl⟩
    · exact ⟨⟨a, w', q, false⟩, by simp [found, h1], nofun, fun e => hΦ _ hq (hz e), ih hq hR hΦ⟩
    · refine ⟨⟨a, w', q, true⟩, ?_, fun _ => ⟨hc', hq, fun r s hr hrs => ?_⟩, fun e => hΦ _ hq (hz e), ih hq hR hΦ⟩
      · unfold found; rw [hc]; rcases slot_cases (up.pkt.sub a) with h | h | ⟨s, h⟩
        · rw [h]
        · rw [h]
        · exact absurd h (h1 s)
      · cases hr.det hu; exact absurd hrs (h1 s)

theorem Chain.snoc {es : List (Entry n α)} {up lv : Level n α} (h2 : Under m g up lv) (hw : WF up.node up.pkt) :
    ∀ {l}, Chain m g l es up → Chain m g l (es ++ [up.entry]) lv := by
  induction es with
  | nil => exact fun h => ⟨up, rfl, h, hw, h2⟩
  | cons e es ih => exact fun ⟨l', h1, h3, h4, h5⟩ => ⟨l', h1, h3, h4, ih h5⟩

theorem Todo.snoc {es : List (Entry n α)} {up lv : Level n α} (h : Todo t m g es up) (h2 : Under m g up lv)
    (hw : WF up.node up.pkt) : Todo t m g (es ++ [up.entry]) lv := by
  cases es with
  | nil => exact ⟨up, rfl, h, hw, h2⟩
  | cons e es => obtain ⟨l, h1, h3, h4, h5⟩ := h; exact ⟨l, h1, h3, h4, h5.snoc h2 hw⟩

theorem Skip.snoc {es : List (Entry n α)} {up lv : Level n α} (h : Skip m g es up) (h2 : Under m g up lv)
    (hw : WF up.node up.pkt) : Skip m g (es ++ [up.entry]) lv := by
  cases es with
  | nil => exact ⟨up, rfl, h, hw, h2⟩
  | cons e es => obtain ⟨l, h1, h3, h4, h5⟩ := h; exact ⟨l, h1, h3, h4, h5.snoc h2 hw⟩

/-- If it is as it was read, it is the current packet, and the node may be given its own. -/
theorem Ready.now {l : Level n α} (h : Ready t m g l) (hl : m.link l.node = l.wrap) :
    Latest m l.node l.pkt ∧ Det m g l.node := by
  rcases h.2 with h | ⟨p, keep, h1, h2⟩
  · have h : (m.link l.node).content = .own l.pkt := by rw [hl]; exact h
    exact ⟨.own h, det_own h⟩
  · have h1' : (m.link l.node).content = .ref p keep := by rw [hl]; exact h1
    refine ⟨?_, fun p' keep' h => by
      rw [h1'] at h; cases h; exact (h2 hl).elim Held.loose fun h => h.2.2⟩
    exact (h2 hl).elim Held.latest fun h => h.2.1

/-- The first CAS is done. -/
theorem Chain.next {l : Level n α} (hr : Rely t t m g m' (g.write t l.node m.next true none))
    (hl : (m'.link l.node).content = .own l.pkt.markKids)
    {es : List (Entry n α)} {me : Level n α} (h : Chain m g l es me) :
    Todo t m' (g.write t l.node m.next true none) es me := by
  have key : ∀ l' : Level n α, Under m g l l' → Ready t m' (g.write t l.node m.next true none) l' := by
    intro l' h
    obtain ⟨h1, ⟨keep, h2⟩, h3⟩ := h
    refine ⟨hr.lt h1, .inr ⟨l.node, keep, h2, fun hl' => ?_⟩⟩
    obtain ⟨h4, h5⟩ := hr.old hl' h1
    rcases h3 with h3 | h3
    · refine .inl ⟨.inr ⟨keep, by rw [hl']; exact h2⟩, ⟨_, hl, markKids_missing (kid_pkt h3), by rw [markKids_sub]; exact h3⟩,
        by rw [opn_on, hl']; exact h1, fun t' ht' => ?_⟩
      rw [oth_new ht', hl']; exact h1
    · exact .inr (hr.out h5 (h3 h4))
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
        refine fine_same hm ⟨hw, by simp, hR, hm.latest_wf hL, ⟨hm.old _, .inl hq⟩, fun h => absurd rfl h, ?_⟩ rfl
        refine walk_intro hm (up := ⟨p, m.link p, q, true⟩) hL hR fun lv h2 h3 => ?_
        cases why with
        | snapshot tx =>
          intro h5
          have h3 : lv.node = tx.node := h3
          rw [← h3]; exact hm.once h2 h5
        | _ => trivial
      · rename_i p' keep' hq
        exact fine_same hm ⟨hw, by simp, p', hm.old _, ⟨keep', hq⟩, fun s hs => hm.wf _ s hs, hR⟩ rfl
    · exact fine_none
  · exact fine_same hm (again_inv hw) rfl

/-- Back at the bottom. -/
theorem arrive_inv {why : Why n α} {opt req} {me : Level n α} (hw : WhyInv t m g why) (hn : me.node = why.start)
    (hwf : WF me.node me.pkt) (hold : me.wrap.id < m.next)
    (hc : ∃ p keep, me.wrap.content = .ref p keep ∧ ∀ s, keep = some s → WF me.node s)
    (ht : Todo t m g (opt ++ req) me) (hs : opt ≠ [] → Skip m g req me) (hr : me.root = true → req = [] ∧ opt ≠ [])
    (hl : Leaf why me) :
    PcInv t m g (arrive why opt req me).1 ∧ w.after (arrive why opt req me).2 = w := by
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
    · split
      · rename_i hroot
        have h1 := (hr hroot).1; subst h1
        exact ⟨⟨trivial, hn, hwf, hold, (hs (hr hroot).2).todo, fun h => absurd rfl h, fun _ => rfl, trivial⟩, rfl⟩
      · obtain ⟨p, keep, h1, h2⟩ := hc
        exact ⟨⟨trivial, by simp, p, hold, ⟨keep, h1⟩, fun s hs => h2 s (by rw [h1] at hs; exact hs), hn⟩, rfl⟩
  | promote tx => exact ⟨⟨hw, hn, hwf, hold, ht, hs, fun h => (hr h).1, trivial⟩, rfl⟩
  | collect tx outer F c w' => exact ⟨⟨hw, hn, hwf, hold, ht, hs, fun h => (hr h).1, trivial⟩, rfl⟩
  | commit tx old next goal =>
    simp only
    split
    · rename_i h1
      refine ⟨⟨hw, hn, hwf, hold, ht, hs, fun h => (hr h).1, ?_⟩, rfl⟩
      cases tx with
      | single => trivial
      | tree x f ops => simpa [Tx.isSingle, Arrived] using h1
    · exact ⟨trivial, rfl⟩

theorem fine_check (hm : MemInv m g w) {why : Why n α} {up opt req todo}
    (hp : PcInv t m g (.check why up opt req todo)) :
    ∀ ch, Fine t m g w (step m (.check why up opt req todo) ch) := by
  obtain ⟨hw, hne, hR, hwf, ht, hs, hW⟩ := hp
  intro ch
  cases ch <;> try exact fine_none
  · simp only [step]
    split
    · rename_i a w' rest
      obtain ⟨hold, ⟨keep, hc⟩, hwwf, hR⟩ := hR
      split
      · rename_i hl
        obtain ⟨lv, hf, hout, hleaf, hW⟩ := hW hl
        obtain ⟨h1, h2, h3⟩ := found_spec hf
        -- the next level
        have hunder : Under m g up lv := by
          refine ⟨h2 ▸ hold, ⟨keep, h2 ▸ hc⟩, ?_⟩
          rcases h3 with ⟨_, h3⟩ | ⟨h3, _⟩
          · exact .inl (h1 ▸ h3)
          · exact .inr fun _ => h1 ▸ hout h3
        have hwf' : WF lv.node lv.pkt := by
          rw [h1]
          rcases h3 with ⟨_, h3⟩ | ⟨_, _, p, h3⟩
          · exact hwf.sub h3
          · exact hwwf _ (by rw [h3]; rfl)
        have key : ∀ opt' req', opt' ++ req' = opt ++ req ++ [up.entry] → (opt' ≠ [] → Skip m g req' lv) →
            (lv.root = true → req' = [] ∧ opt' ≠ []) →
            Fine t m g w (if rest ≠ [] then some (m, .check why lv opt' req' rest, .silent) else
              some (m, (arrive why opt' req' lv).1, (arrive why opt' req' lv).2)) := by
          intro opt' req' h4 h5 h6
          have h7 : Todo t m g (opt' ++ req') lv := h4 ▸ ht.snoc hunder hwf
          split
          · rename_i hrest
            exact fine_same hm ⟨hw, hrest, h1 ▸ hR, hwf', h7, h5, hW⟩ rfl
          · rename_i hrest
            have hrest : rest = [] := by simpa using hrest
            subst hrest
            have := arrive_inv (w := w) hw (h1.trans hR) hwf' (h2 ▸ hold)
              ⟨up.node, keep, h2 ▸ hc, fun s hs => h1 ▸ hwwf s (by rw [hc]; exact hs)⟩ h7 h5 h6 (hleaf rfl)
            exact fine_same hm this.1 this.2
        obtain ⟨nd, wr, pk, rt⟩ := lv
        cases h1; cases h2
        rcases h3 with ⟨h3, h4⟩ | ⟨h3, h4, p, h5⟩
        · cases h3
          rw [h4]
          exact key opt (req ++ [up.entry]) (by simp) (fun h => (hs h).snoc hunder hwf) nofun
        · cases h3
          have hk := key (opt ++ req ++ [up.entry]) [] (by simp)
            (fun _ => ⟨hold, up.node, keep, hc, fun _ => hout rfl⟩) (fun _ => ⟨rfl, by simp⟩)
          rw [h5]
          rcases slot_cases (up.pkt.sub nd) with h | h | ⟨s, h⟩
          · rw [h]; exact hk
          · rw [h]; exact hk
          · exact absurd h (h4 s)
      · exact fine_same hm (again_inv hw) rfl
    · exact fine_none
  · exact fine_same hm (again_inv hw) rfl

omit [DecidableEq α] in
/-- When this thread itself has replaced the wrapper of the parent it is bundling. -/
theorem FrameC.follow (hm : MemInv m g w) {F : Frame n α} {l : Level n α} (h : FrameC t m g F)
    (hr : Rely t t m g (m.set l.node (.own l.pkt.markKids)) (g.write t l.node m.next true none))
    (hn : l.node = F.node) (hs : F.sup = l.wrap) (hl : m.link l.node = l.wrap) (hL : Latest m l.node l.pkt) :
    FrameC t (m.set l.node (.own l.pkt.markKids)) (g.write t l.node m.next true none)
      { F with sup := (m.set l.node (.own l.pkt.markKids)).link l.node } := by
  have hl' : m.link F.node = F.sup := by rw [← hn, hs]; exact hl
  obtain ⟨qs, h1, h2, h3, h4, h5⟩ := h.now hl'
  have hF : Latest m F.node qs := h1
  rw [← hn] at h1; cases hL.det h1
  have h' := h.own' hm hr
  refine ⟨by rw [set_same]; exact Nat.lt_succ_self _, h'.orgOld,
    ⟨l.pkt.markKids, by rw [set_same], h3.trans markKids_val.symm, h4.trans markKids_kid.symm,
      fun c hc => (h5 c hc).trans (by rw [markKids_sub])⟩, fun _ c hk hd => ?_, fun _ c w1 hk hd ho hw => ?_⟩
  · obtain ⟨w1, e1, e2, e3, e5, e6⟩ := h.took hl' c hk hd
    refine ⟨w1, e1, e2, fun s hsc hw1 => ?_, ?_, fun keep hk' => ?_⟩
    · obtain ⟨h6, h7⟩ := hr.old hw1 (h.orgOld c w1 e1)
      refine (e3 s hsc h6).stable hr h7 ?_
      have hsc : F.new.sub c = .pkt s := hsc
      rcases e2 with ⟨e2, _⟩ | ⟨s', e2, _, e4 | ⟨keep, e4⟩⟩
      · rw [hsc] at e2; cases e2
      · rw [hsc] at e2; cases e2; exact .own (by rw [h6]; exact e4)
      · obtain ⟨s2, h8, h9⟩ := e6 keep (by rw [h6]; exact e4)
        rw [hsc] at h8; cases h8; exact h9
    · show _ ∨ (g.write t l.node m.next true none).oth t F.node < _
      rw [oth_self]
      by_cases hc : c = l.node
      · subst hc; rw [set_same]
        exact .inr (Nat.lt_of_le_of_lt (Nat.le_trans (hm.oth _ _) (hm.opn _)) (hm.old _))
      · rw [set_ne hc]; exact e5
    · by_cases hc : c = l.node
      · subst hc; rw [set_same] at hk'; cases hk'
      · rw [set_ne hc] at hk'
        obtain ⟨s, h6, h7⟩ := e6 keep hk'
        exact ⟨s, h6, latest_own hL (fun _ _ _ => .inl (by rw [markKids_sub])) h7 hc⟩
  · obtain ⟨h6, h7⟩ := hr.old hw (h.orgOld c w1 ho)
    obtain ⟨h8, h9⟩ := h.again hl' c w1 hk hd ho h6
    refine ⟨h8, fun s hsc => (h9 s hsc).stable hr h7 ?_⟩
    have hsc : F.new.sub c = .pkt s := hsc
    rcases h8 with ⟨e2, _⟩ | ⟨s', e2, _, e4 | ⟨keep, e4⟩⟩
    · rw [hsc] at e2; cases e2
    · rw [hsc] at e2; cases e2; exact .own (by rw [h6]; exact e4)
    · exact .inside (by rw [h6]; exact e4) hF (h5 c hd ▸ hsc)

omit [DecidableEq α] in
theorem Away.follow (hm : MemInv m g w) {F : Frame n α} {l : Level n α} {c w'} (h : Away t m g F c w')
    (hl : m.link F.node = F.sup) {q x : Packet n α} :
    Away t (m.set l.node (.own q)) (g.write t l.node m.next true none) { F with sup := ⟨m.next, .own x⟩ } c w' := by
  obtain ⟨h1, h2, h3⟩ := h
  obtain ⟨h4, h5⟩ := h3 hl
  refine ⟨Nat.lt_succ_of_lt h1, h2, fun _ => ?_⟩
  show (_ ∨ (g.write t l.node m.next true none).oth t F.node < _) ∧ _
  rw [oth_self]
  by_cases hc : c = l.node
  · subst hc; rw [set_same]
    exact ⟨.inr (Nat.lt_of_le_of_lt (Nat.le_trans (hm.oth _ _) (hm.opn _)) (hm.old _)), fun _ _ h => by cases h⟩
  · rw [set_ne hc]; exact ⟨h4, h5⟩

theorem fine_unbundle (hm : MemInv m g w) {why : Why n α} {opt req me}
    (hp : PcInv t m g (.unbundle why opt req me)) :
    ∀ ch, Fine t m g w (step m (.unbundle why opt req me) ch) := by
  obtain ⟨hw, hn, hwf, hold, ht, hs, hroot, harr⟩ := hp
  have fail : ∀ r, r = some (m, Pc.idle, Event.silent) ∨ r = some (m, why.again, Event.silent) → Fine t m g w r := by
    rintro r (rfl | rfl)
    · exact fine_same hm trivial rfl
    · exact fine_same hm (again_inv hw) rfl
  intro ch
  cases ch with
  | start => exact fine_none
  | child => exact fine_none
  | leave => exact fine_none
  | other =>
    simp only [step]; split
    · rename_i h
      exact fine_same hm ⟨hw, hn, hwf, hold, (hs h).todo, fun h => absurd rfl h, hroot, harr⟩ rfl
    · exact fine_none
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
    simp only [step]
    split
    · -- make them `missing`, from the top down
      rename_i e es hes
      split
      · rename_i hl
        rw [hes] at ht
        obtain ⟨l, rfl, h1, h2, h3⟩ := ht
        have hl : m.link l.node = l.wrap := hl
        obtain ⟨h4, h5⟩ := h1.now hl
        have hq := mark_write hm t h4 h5
        have hr := hq.2 t
        have hnext : Todo t (m.set l.node (.own l.pkt.markKids)) (g.write t l.node m.next true none) es me :=
          h3.next hr (by rw [set_same])
        have hlist : opt.tail ++ (if opt = [] then req.tail else req) = es ∧
            (opt.tail ≠ [] → Skip (m.set l.node (.own l.pkt.markKids)) (g.write t l.node m.next true none)
              (if opt = [] then req.tail else req) me) ∧
            (me.root = true → (if opt = [] then req.tail else req) = []) := by
          cases opt with
          | nil =>
            rw [List.nil_append] at hes; subst hes
            exact ⟨rfl, fun h => absurd rfl h, fun h => absurd (hroot h) (by simp)⟩
          | cons a opt =>
            simp only [List.cons_append, List.cons.injEq] at hes
            exact ⟨hes.2, fun _ => (hs (by simp)).stable hr, hroot⟩
        have hfin : ∀ why', WhyInv t (m.set l.node (.own l.pkt.markKids)) (g.write t l.node m.next true none) why' →
            why'.start = why.start → Arrived me why' →
            PcInv t (m.set l.node (.own l.pkt.markKids)) (g.write t l.node m.next true none)
              (.unbundle why' opt.tail (if opt = [] then req.tail else req) me) := fun why' h1 h2 h3 =>
          ⟨h1, hn.trans h2.symm, hwf, hr.lt hold, hlist.1.symm ▸ hnext, hlist.2.1, hlist.2.2, h3⟩
        cases why with
        | snapshot tx => exact fine_write hq (hfin _ trivial rfl trivial) rfl
        | promote tx => exact fine_write hq (hfin _ trivial rfl trivial) rfl
        | commit tx old next goal =>
          exact fine_write hq (hfin (.commit tx old next goal) (CommitInv.stable hr hw) rfl harr) rfl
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
              show Away t _ _ { F with sup := (m.set l.node (.own l.pkt.markKids)).link l.node } c w'
              rw [set_same]; exact haw.follow hm hl'
            · rw [ite_eq_right hsup]
              exact fine_write hq ⟨hF.own' hm hr, hst.own hm hr⟩ rfl
          · rw [ite_eq_right he]
            exact fine_write hq (hfin (.collect tx outer F c w') ⟨hk, hF.own' hm hr, hst.own hm hr, haw.own hm hr hF.old⟩ rfl
              trivial) rfl
      · exact fine_none
    · -- take out the node itself at last
      rename_i hes
      split
      · rename_i hl
        rw [hes] at ht
        obtain ⟨h4, h5⟩ := Ready.now ht hl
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
        | collect tx outer F c w' =>
          have hn : me.node = c := hn
          subst hn
          obtain ⟨hk, hF, hst, _⟩ := hw
          refine fine_write hq ?_ rfl
          have hown : ((m.set me.node (.own me.pkt)).link me.node).content = .own me.pkt := by rw [set_same]
          split
          · exact ⟨⟨hk, hF.own' hm hr, hst.own hm hr⟩, hq.1.old _, .inl ⟨me.pkt, hown⟩⟩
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
  | reinserted tx F outer c w => exact fine_reinserted hm hp ch
  | release tx old new path c keep ops => exact fine_release hm hp ch
  | commit tx old next goal => exact fine_commit hm hp ch
  | unload tx old u => exact fine_unload hm hp ch
  | climb why path => exact fine_climb hm hp ch
  | check why up opt req todo => exact fine_check hm hp ch
  | unbundle why opt req me => exact fine_unbundle hm hp ch
  | crashed => exact hp.elim
end

end KameDag
