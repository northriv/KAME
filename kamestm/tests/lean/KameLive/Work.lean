import KameLive.Weight
/-!
Proof (22): the changes one by one (`release()` and online insertion).  No need to read this; Lean checks it.

For a thread alone, as long as the root is as it was, every commit in the middle succeeds, and children can be
released and attached.  It ends with the last commit or with an exception.  If the root is replaced while an online
insertion collects the child, the next commit is lost, but then the weight of the gaps has decreased.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-! ## The commit in the middle -/

/-- The path where a commit in the middle puts new stamps. -/
def gpath : Goal n α → List (Fin n)
  | .unload u => u.path
  | _ => []
/-- The place after a successful commit in the middle. -/
def after (tx : Tx n α) (o : Packet n α) : Goal n α → Pc n α
  | .done | .raise => .idle
  | .unload u => .unload tx o u
  | .online j => .gather tx { j with old := o }
  | .attach j w q => .attach tx { j with old := o } w q
theorem committed_mid {m : Mem n α} {tx : Tx n α} {x nx} {goal : Goal n α} (h : goal ≠ .done) :
    committed m tx x nx goal = (m.set x (.own (nx.renew m.next (gpath goal))), after tx (nx.renew m.next (gpath goal)) goal, .silent) := by
  cases goal with
  | done => exact absurd rfl h
  | _ => rfl

theorem Seq.shallow {m : Mem n α} {ls : List (Level n α)} {me l} (h : Seq m ls me) (hl : l ∈ ls) {d d'} (h1 : Depth m l.node d) (h2 : Depth m me.node d') : d < d' := by
  obtain ⟨a, b, rfl⟩ := List.append_of_mem hl
  obtain ⟨d2, h3, h4⟩ := (h.suffix (List.suffix_append a (l :: b))).deep h1 me (by simp)
  rw [h2.det h4]; exact h3

/-- If the root is as it was, the commit in the middle succeeds.  It does not add gaps, and does not change the
wrappers of the nodes below. -/
theorem commit_keep {x f ops} {goal : Goal n α} {L : Live n α} {old} (hi : Inv t w L) (hpc : L.pc = .commit (.tree x f ops) old old goal) (hg : goal ≠ .done)
    (hc : choose ord L = .ok) (hq : Latest L.mem x old) : ∃ L2 N, Reach ord L L2 ∧ L2.pc = after (.tree x f ops) (old.renew N (gpath goal)) goal ∧
      (L2.mem.link x).content = .own (old.renew N (gpath goal)) ∧ L2.tg x ∧ Keeps L L2 ∧ L2.col = false ∧
      ∀ c, c ≠ x → (par L.mem x = none ∨ ∃ d d', Depth L.mem x d ∧ Depth L.mem c d' ∧ d < d') → L2.mem.link c = L.mem.link c := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  cases hp : par L.mem x with
  | none =>
    obtain ⟨q, h1⟩ := own_of_par hp
    cases Latest.det (.own h1) hq
    have hs : step L.mem L.pc (choose ord L) = some (L.mem.set x (.own (old.renew L.mem.next (gpath goal))), after (.tree x f ops) (old.renew L.mem.next (gpath goal)) goal, .silent) := by
      rw [hc, hpc, ← committed_mid hg]; simp only [step]; rw [h1]; exact ite_eq_left rfl
    have hn := next_eq (ord := ord) hne hs
    refine ⟨_, L.mem.next, .one hn, tick_pc, ?_⟩
    have h2 : (tick L (choose ord L) (L.mem.set x (.own (old.renew L.mem.next (gpath goal)))) (after (.tree x f ops) (old.renew L.mem.next (gpath goal)) goal)).ser = upd L.ser x L.me ∧
        (tick L (choose ord L) (L.mem.set x (.own (old.renew L.mem.next (gpath goal)))) (after (.tree x f ops) (old.renew L.mem.next (gpath goal)) goal)).me = L.me := by
      rw [hc]; unfold tick; rw [hpc]
      have hw := wrote (m := L.mem) x (.own (old.renew L.mem.next (gpath goal)))
      cases goal with
      | done => exact absurd rfl hg
      | _ => dsimp only [after] at hw ⊢; rw [ite_eq_right hw]; exact ⟨rfl, rfl⟩
    have h3 : (tick L (choose ord L) (L.mem.set x (.own (old.renew L.mem.next (gpath goal)))) (after (.tree x f ops) (old.renew L.mem.next (gpath goal)) goal)).mem = L.mem.set x (.own (old.renew L.mem.next (gpath goal))) := tick_mem
    have h5 := next_col hn (by rw [hpc]; nofun) (by rw [hpc]; nofun)
    generalize tick L (choose ord L) (L.mem.set x (.own (old.renew L.mem.next (gpath goal)))) (after (.tree x f ops) (old.renew L.mem.next (gpath goal)) goal) = L2 at h2 h3 h5
    refine ⟨by rw [h3, set_same], by unfold Live.tg; rw [h2.1, h2.2, upd_same], ?_, h5, fun c hcx _ => by rw [h3, set_ne hcx]⟩
    exact keeps_commit (D := fun _ => False) (L1 := L) hi.good .refl hq h3 fun b _ hb => by unfold Live.tg; rw [h2.1, h2.2, upd_ne _ _ hb]
  | some p =>
    obtain ⟨keep, h1⟩ := ref_of_par hp
    let why : Why n α := .commit (.tree x f ops) old old goal
    have hs : step L.mem L.pc (choose ord L) = some (L.mem, .climb why [(x, L.mem.link x)], .silent) := by
      rw [hc, hpc]; simp only [step]; rw [h1]
    have hn := next_eq (ord := ord) hne hs
    generalize hL1 : tick L (choose ord L) L.mem (.climb why [(x, L.mem.link x)]) = L1 at hn
    have h2 : L1.mem = L.mem ∧ L1.ser = L.ser ∧ L1.me = L.me ∧ L1.marks = [] ∧ L1.pc = .climb why [(x, L.mem.link x)] := by
      subst hL1; refine ⟨tick_mem, ?_, ?_, ?_, tick_pc⟩ <;> (rw [hc]; unfold tick; rw [hpc]) <;> exact List.drop_length
    obtain ⟨m1, s1, e1, k1, p1⟩ := h2
    have hg1 := hi.good.next hn
    obtain ⟨L4, ls, me, r4, s4, m4, p4, hseq, hme, hnl, _, hnews, hcolv⟩ := reach_unbundle (ord := ord) (why := why)
      (fun es q h => by
        have : q = old := by rw [m1] at h; exact h.det hq
        subst this
        exact ite_eq_left (by simp)) hg1 (by rw [p1, m1]) (by rw [m1, hp]; nofun) (by rw [k1]; rfl)
    have hnd := hseq.nodup
    rw [List.map_append, List.nodup_append] at hnd
    have hcls : ∀ l ∈ ls, l.node ≠ me.node := fun l hl => hnd.2.2 _ (List.mem_map_of_mem hl) _ (by simp)
    have hnum : Num (fun _ _ => True) ls L4.news := by
      rw [hnews]
      cases ls with
      | nil => exact absurd rfl hnl
      | cons l ls => exact ⟨trivial, num_any⟩
    obtain ⟨L5, ds, r5, i0, i1, _, _, i5, i6, i7, i8, _, i10⟩ := walk (ord := ord) (m0 := L1.mem) (D := fun _ => False)
      p4 rfl hnum (by rw [s4.mem]; exact Cut.refl) (fun l hl => ⟨hseq.now l hl, id⟩) hnd.1 (by rw [m4, k1]; rfl) trivial hcolv
    rcases i10 with ⟨rfl, s, i11, _⟩ | ⟨i11, _⟩
    · have i7 : Cut L.mem L5.mem (fun b => ∃ l ∈ ds, l.node = b) := (m1 ▸ i7).congr fun b => by simp
      have hme : me.node = x := hme
      have hw : L5.mem.link me.node = me.wrap := (i7.off _ fun ⟨l, h1, h2⟩ => hcls l h1 h2).trans (m1 ▸ hseq.me.1)
      have i11 : L5.pc = .unbundle why [] me := i11
      have hc5 : choose ord L5 = .ok := by unfold choose; rw [i11]; exact ite_eq_right (by rw [i0]; nofun)
      have hr5 : Reach ord L L5 := (Reach.head hn r4).trans r5
      let N := L5.mem.next
      let o := old.renew N (gpath goal)
      have hs5 : step L5.mem L5.pc (choose ord L5) = some (L5.mem.set x (.own o), after (.tree x f ops) o goal, .silent) := by
        rw [hc5, i11]
        show (if L5.mem.link me.node = me.wrap then some (committed L5.mem (.tree x f ops) me.node old goal) else none) = _
        rw [ite_eq_left hw, hme]; exact congrArg some (committed_mid hg)
      have hn5 := next_eq (ord := ord) (by rw [i11]; nofun) hs5
      have g1 : (tick L5 (choose ord L5) (L5.mem.set x (.own o)) (after (.tree x f ops) o goal)).ser = upd L5.ser x L5.me ∧
          (tick L5 (choose ord L5) (L5.mem.set x (.own o)) (after (.tree x f ops) o goal)).me = L5.me ∧
          (tick L5 (choose ord L5) (L5.mem.set x (.own o)) (after (.tree x f ops) o goal)).col = false := by
        rw [hc5]; unfold tick; rw [i11, ← hme]; exact ⟨rfl, rfl, i0⟩
      have g3 : (tick L5 (choose ord L5) (L5.mem.set x (.own o)) (after (.tree x f ops) o goal)).mem = L5.mem.set x (.own o) := tick_mem
      refine ⟨_, N, hr5.trans (.one hn5), tick_pc, ?_⟩
      generalize tick L5 (choose ord L5) (L5.mem.set x (.own o)) (after (.tree x f ops) o goal) = L6 at g1 g3
      obtain ⟨g1, g2, g5⟩ := g1
      have hme5 : L5.me = L.me := i1.trans (s4.me.trans e1)
      refine ⟨by rw [g3, set_same], by unfold Live.tg; rw [g1, g2, upd_same], ?_, g5, fun c hcx hd => ?_⟩
      · refine keeps_commit (N := N) (l := gpath goal) hi.good i7 hq g3 fun b hb hbx => ?_
        unfold Live.tg
        rw [g1, g2, upd_ne _ _ hbx, hme5, i8 b fun l h1 h2 => hb ⟨l, h1, h2⟩, s4.ser, s1]
      · obtain ⟨d, d', h2, h3, h4⟩ := hd.resolve_left nofun
        rw [g3, set_ne hcx]
        refine i7.off _ fun ⟨l, h5, h6⟩ => ?_
        have := (m1 ▸ hseq).shallow h5 (by rw [h6]; exact h3) (by rw [hme]; exact h2)
        omega
    · exact absurd trivial i11

/-! ## Where nodes are -/

theorem pinned_not_kept {m : Mem n α} {g : Ghost n k} {c p : Fin n} {r s} (h : Pinned m g c p) (hr : Latest m p r) (hs : r.sub c = .pkt s) : ¬ Kept m c := by
  rintro ⟨p', r', h1, h2, h3⟩
  obtain ⟨⟨keep, h4⟩, _⟩ := h
  rw [par_ref h4] at h1; cases h1
  cases h2.det hr; exact h3 s hs

theorem slot_get {q r : Packet n α} {path c} (h : q.get path = some r) : q.slot path c = r.sub c := by unfold Packet.slot; rw [h]

/-- If it is in this transaction, it is no gap, or was inserted online. -/
theorem at_tree {m : Mem n α} {g : Ghost n k} {x : Fin n} {old : Packet n α} {A} (hm : MemInv m g w) (h : Latest m x old) (hf : old.missing = false)
    (ho : Off old A) (ha : ∀ l c q, (l, c, q) ∈ A → ∃ r, At old A l r) (hc : Claims m g x A) {l r} (hl : At old A l r) (hx : dest x l ≠ x) :
    ¬ Kept m (dest x l) ∨ ∃ l' q, (l', dest x l, q) ∈ A := by
  rcases List.eq_nil_or_concat l with rfl | ⟨l', c, rfl⟩
  · exact absurd rfl hx
  · rw [List.concat_eq_append] at hl ⊢; rw [dest_snoc]
    obtain ⟨_, _, h3⟩ := hm.places h hf ho ha hc _ _ hl
    rcases At.snoc.mp hl with ⟨r1, h4, h5⟩ | h4
    · exact .inl (pinned_not_kept (h3 l' c rfl) (hm.places h hf ho ha hc _ _ h4).1 h5)
    · exact .inr ⟨l', r, h4⟩

section
variable {x : Fin n} {f : (Fin n → Option α) → Fin n → α} {ops0 : List (Op n α)} {ix : Fin n → Nat} {W0 : Nat}

/-- At `path`, where it is to be inserted, there is a current packet, and that does not have the packet of `c`.  If
`c` was inserted elsewhere before, that was below another node. -/
theorem gather_spot {L : Live n α} {j : Job n α} (hi : Inv t w L) (hpc : L.pc = .gather (.tree x f ops0) j) (hq : Latest L.mem x j.old)
    (hsl : ∀ s, j.old.slot j.path j.c ≠ .pkt s) : ∃ r0, Latest L.mem (dest x j.path) r0 ∧ (∀ s, r0.sub j.c ≠ .pkt s) ∧
      ∀ done, ops0 = done ++ ⟨j.path, .online j.c⟩ :: j.ops → ∀ l, ⟨l, .online j.c⟩ ∈ done → dest x l = dest x j.path → l = j.path := by
  obtain ⟨g, hm, hp⟩ := hi.good
  rw [hpc] at hp
  obtain ⟨hs, ⟨done, R, A, h3, h4, h5, h6, h7, h8⟩, _, r', hr', hr0, _⟩ := hp
  have hA := h6.now hq
  obtain ⟨r0, h9, _, h10, _⟩ := h4.src _ _ (.inl hr')
  refine ⟨r0, (hm.places hq hs.1 h4.aoff h4.aat hA _ _ h9).1, fun s e => ?_, fun done' e l hl hd => ?_⟩
  · rcases h10 _ _ e with ⟨s', h11⟩ | ⟨k, h11⟩
    · rw [hr0] at h11; cases h11
    · rcases h4.rold _ _ _ h11 with ⟨r, s, h12, h13⟩ | ⟨q, h12⟩
      · exact hsl s ((slot_get h12).trans h13)
      · exact h7 q h12
  · have : done' ++ [⟨j.path, .online j.c⟩] = done := List.append_cancel_right (bs := j.ops) (by rw [← h3, e]; simp)
    obtain ⟨r, h11, _⟩ := h4.onl l j.c (by rw [← this]; exact List.mem_append_left _ hl)
    exact hm.place_inj hq hs.1 h4.aoff h4.aat hA _ _ _ _ h11 h9 hd

/-- If it was found before the commit in the middle that the child to insert is in this transaction already, that is
no gap, or is tagged. -/
theorem mine_ok {L : Live n α} {j : Job n α} (hi : Inv t w L) (hpc : L.pc = .commit (.tree x f ops0) j.old j.old (.online j)) (hq : Latest L.mem x j.old)
    (hcx : j.c ≠ x) {done} (hops : ops0 = done ++ ⟨j.path, .online j.c⟩ :: j.ops)
    (on : Kept L.mem j.c → (∃ p, ⟨p, .online j.c⟩ ∈ done) → L.tg j.c) (hm : isMine L.mem (.tree x f ops0) j = true) : Kept L.mem j.c → L.tg j.c := by
  intro hk
  obtain ⟨g, hmi, hp⟩ := hi.good
  rw [hpc] at hp
  obtain ⟨hs, _, _, _, ⟨done', R, A, h3, h4, h5, h6, h7, h8⟩, _⟩ := hp
  have hA := h6.now hq
  have hd : done ++ [⟨j.path, .online j.c⟩] = done' := List.append_cancel_right (bs := j.ops) (by rw [← h3, hops]; simp)
  -- it is in `old`, or inside a child inserted online
  have hat : ∃ l r, At j.old A l r ∧ dest x l = j.c := by
    unfold isMine at hm
    simp only [Bool.and_eq_true, Bool.or_eq_true] at hm
    rcases hm.2 with h | h
    · obtain ⟨v, h⟩ := Option.isSome_iff_exists.mp h
      obtain ⟨l, r, h1, h2, _⟩ := find_some _ _ h
      obtain ⟨r1, h9, _⟩ := h4.src _ _ (.inl h1)
      exact ⟨l, r1, h9, h2⟩
    · obtain ⟨v, h⟩ := Option.isSome_iff_exists.mp h
      obtain ⟨l, r, h1, h2, _⟩ := find_some _ _ h
      exact ⟨l, r, .inl h1, h2⟩
  obtain ⟨l, r, h1, h2⟩ := hat
  rcases at_tree hmi hq hs.1 h4.aoff h4.aat hA h1 (by rw [h2]; exact hcx) with h | ⟨l', q, h⟩
  · rw [h2] at h; exact absurd hk h
  · rw [h2] at h
    have h9 := h4.aon _ _ _ h
    rw [← hd] at h9
    rcases List.mem_append.mp h9 with h9 | h9
    · exact on hk ⟨l', h9⟩
    · have := List.mem_singleton.mp h9
      cases this; exact absurd h (h7 q)

/-! ## How it ends -/

/-- The last step: the commit succeeds, or there is an exception. -/
def Ended (ord : Fin n → List (Fin n)) (tx : Tx n α) (L L' : Live n α) (e : Event n α) : Prop :=
  e = .commit tx ∨ (L'.pc = .idle ∧ ¬ Lost L.mem L.pc (hand ord L))
theorem hand_eq {L : Live n α} {r} (h : step L.mem L.pc (choose ord L) = some r) : hand ord L = choose ord L := by
  unfold hand; rw [h]; rfl
/-- It ends, or it loses with the weight of the gaps less than `W0`. -/
def Fins (ord : Fin n → List (Fin n)) (tx : Tx n α) (ix : Fin n → Nat) (W0 : Nat) (L : Live n α) : Prop :=
  ∃ L1, Reach ord L L1 ∧ ((∃ L2 e, KameLive.next ord L1 = some (L2, e) ∧ Ended ord tx L1 L2 e) ∨ (L1.pc = .idle ∧ wgt ix L1.mem < W0))
theorem Fins.back {tx : Tx n α} {L L1 : Live n α} (hr : Reach ord L L1) (h : Fins ord tx ix W0 L1) : Fins ord tx ix W0 L := by
  obtain ⟨L2, h1, h2⟩ := h; exact ⟨L2, hr.trans h1, h2⟩
/-- The step that went on to the next change: if that led to `idle`, it was an exception. -/
theorem Fins.step {tx : Tx n α} {L L1 : Live n α} (hn : KameLive.next ord L = some (L1, .silent)) (ht : ¬ Lost L.mem L.pc (hand ord L))
    (h : L1.pc = .idle ∨ Fins ord tx ix W0 L1) : Fins ord tx ix W0 L := by
  rcases h with h | h
  · exact ⟨L, .refl, .inl ⟨L1, _, hn, .inr ⟨h, ht⟩⟩⟩
  · exact h.back (.one hn)

/-! Steps that have not lost. -/
theorem gather_wins {L : Live n α} {tx j} (hpc : L.pc = .gather tx j)
    (hl : (∀ s, j.old.slot j.path j.c ≠ .pkt s) → (L.mem.link j.c).content ≠ .ref (dest tx.node j.path) none) : ¬ Lost L.mem L.pc (hand ord L) := by
  have h : ∃ r, step L.mem L.pc (choose ord L) = some r := by
    unfold choose; rw [hpc]; dsimp only
    split
    · exact ⟨_, rfl⟩
    · simp only [step]; repeat' split
      all_goals exact ⟨_, rfl⟩
  obtain ⟨r, h⟩ := h
  rw [hand_eq h, hpc]; unfold choose; rw [hpc]; dsimp only
  split
  · exact id
  · exact fun h => hl h.1 h.2
theorem release_wins {L : Live n α} {tx old nx path c keep ops} (hpc : L.pc = .release tx old nx path c keep ops) (hsl : ∀ s, old.slot path c ≠ .pkt s) :
    ¬ Lost L.mem L.pc (hand ord L) := by
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  have h : ∃ r, step L.mem L.pc (choose ord L) = some r := by
    rw [hc, hpc]; simp only [step]; repeat' split
    all_goals exact ⟨_, rfl⟩
  obtain ⟨r, h⟩ := h
  rw [hand_eq h, hc, hpc]; exact fun ⟨⟨s, h⟩, _⟩ => hsl s h
theorem raise_wins {L : Live n α} {old nx} (hpc : L.pc = .commit (.tree x f ops0) old nx .raise) (hq : (L.mem.link x).content = .own old) :
    ¬ Lost L.mem L.pc (hand ord L) := by
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  have h : ∃ r, step L.mem L.pc (choose ord L) = some r := by
    rw [hc, hpc]; simp only [step]; rw [hq]; dsimp only; split <;> exact ⟨_, rfl⟩
  obtain ⟨r, h⟩ := h
  rw [hand_eq h, hc, hpc]; exact fun h => h hq
theorem skip_wins {L : Live n α} {old nx j} (hpc : L.pc = .commit (.tree x f ops0) old nx (.online j)) (hc : choose ord L = .collide) :
    ¬ Lost L.mem L.pc (hand ord L) := by
  have hs : step L.mem L.pc (choose ord L) = some (L.mem, edit (.tree x f ops0) j.old j.new j.ops, .silent) := by rw [hc, hpc]; rfl
  rw [hand_eq hs, hc, hpc]; exact id

/-- The root was replaced, and it has lost already. -/
structure Beaten (ix : Fin n → Nat) (W0 : Nat) (x : Fin n) (L : Live n α) (old : Packet n α) : Prop where
  own : par L.mem x = none
  ne : ¬ Latest L.mem x old
  wt : wgt ix L.mem < W0
theorem Beaten.same {L L' : Live n α} {old} (h : Beaten ix W0 x L old) (hm : L'.mem = L.mem) : Beaten ix W0 x L' old :=
  ⟨hm ▸ h.own, hm ▸ h.ne, hm ▸ h.wt⟩

theorem beaten_commit {L : Live n α} {old nx goal} (h : Beaten ix W0 x L old) (hpc : L.pc = .commit (.tree x f ops0) old nx goal)
    (hc : choose ord L = .ok) : Fins ord (.tree x f ops0) ix W0 L := by
  obtain ⟨q, hq⟩ := own_of_par h.own
  have hn := next_eq (ord := ord) (L := L) (m' := L.mem) (pc' := .idle) (e := .silent) (by rw [hpc]; nofun) (by
    rw [hc, hpc]; simp only [step]; rw [hq]
    exact ite_eq_right fun (e : q = old) => h.ne (e ▸ Latest.own hq))
  exact ⟨_, .one hn, .inr ⟨tick_pc, by rw [tick_mem]; exact h.wt⟩⟩

/-- The step when the child to insert online is in this transaction already: leaves out the commit, and goes on to the
next change. -/
theorem skip_next {L : Live n α} {old nx j} (hi : Inv t w L) (hpc : L.pc = .commit (.tree x f ops0) old nx (.online j)) (hc : choose ord L = .collide) :
    ∃ L1, KameLive.next ord L = some (L1, .silent) ∧ Inv t w L1 ∧ SameBut L L1 ∧ L1.pc = edit (.tree x f ops0) j.old j.new j.ops := by
  have hs : step L.mem L.pc (choose ord L) = some (L.mem, edit (.tree x f ops0) j.old j.new j.ops, .silent) := by rw [hc, hpc]; rfl
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  obtain ⟨L1, h1, h2, h3, h4⟩ := go hi hne hs
  refine ⟨L1, h1, h2, ?_, h3⟩
  rw [next_eq hne hs] at h1; cases h1
  rw [hc]; unfold tick; rw [hpc]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- The step of `release()`. -/
theorem release_next {tx : Tx n α} {L : Live n α} {old nx path c keep ops} (hi : Inv t w L) (hpc : L.pc = .release tx old nx path c keep ops) :
    ∃ L1, KameLive.next ord L = some (L1, .silent) ∧ Inv t w L1 ∧ SameBut L L1 ∧
      (((∃ s, old.slot path c = .pkt s) ∧ ((L1.pc = .commit tx old old (.unload ⟨dest tx.node path, c, L.mem.link c, keep, nx, ops, path⟩)) ∨
          (L1.pc = .idle ∧ (L.mem.link c).content.inside (dest tx.node path) keep ≠ true))) ∨
       ((∀ s, old.slot path c ≠ .pkt s) ∧ ((L1.pc = edit tx old nx ops ∧ (L.mem.link c).content.left (dest tx.node path) keep = true) ∨
          (L1.pc = .commit tx old old .raise ∧ (L.mem.link c).content.left (dest tx.node path) keep ≠ true)))) := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have key : ∀ pc', step L.mem L.pc (choose ord L) = some (L.mem, pc', .silent) → ∃ L1, KameLive.next ord L = some (L1, .silent) ∧ Inv t w L1 ∧ SameBut L L1 ∧ L1.pc = pc' := fun pc' h => by
    obtain ⟨L1, h1, h2, h3, h4⟩ := go hi hne h
    refine ⟨L1, h1, h2, ?_, h3⟩
    rw [next_eq hne h] at h1; cases h1
    unfold tick; rw [hpc]; split <;> exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  cases hsl : old.slot path c with
  | pkt s =>
    by_cases hl : (L.mem.link c).content.inside (dest tx.node path) keep = true
    · obtain ⟨L1, h1, h2, h3, h4⟩ := key (.commit tx old old (.unload ⟨dest tx.node path, c, L.mem.link c, keep, nx, ops, path⟩))
        (by rw [hc, hpc]; simp only [step]; rw [hsl]; exact ite_eq_left hl)
      exact ⟨L1, h1, h2, h3, .inl ⟨⟨s, rfl⟩, .inl h4⟩⟩
    · obtain ⟨L1, h1, h2, h3, h4⟩ := key .idle (by rw [hc, hpc]; simp only [step]; rw [hsl]; exact ite_eq_right hl)
      exact ⟨L1, h1, h2, h3, .inl ⟨⟨s, rfl⟩, .inr ⟨h4, hl⟩⟩⟩
  | no | null =>
    by_cases hl : (L.mem.link c).content.left (dest tx.node path) keep = true
    · obtain ⟨L1, h1, h2, h3, h4⟩ := key (edit tx old nx ops) (by rw [hc, hpc]; simp only [step, hsl]; exact ite_eq_left hl)
      exact ⟨L1, h1, h2, h3, .inr ⟨nofun, .inl ⟨h4, hl⟩⟩⟩
    · obtain ⟨L1, h1, h2, h3, h4⟩ := key (.commit tx old old .raise) (by rw [hc, hpc]; simp only [step, hsl]; exact ite_eq_right hl)
      exact ⟨L1, h1, h2, h3, .inr ⟨nofun, .inr ⟨h4, hl⟩⟩⟩

theorem beaten_edit {old : Packet n α} : ∀ (N : Nat) {L : Live n α} {nx ops}, ops.length < N → Inv t w L → L.pc = edit (.tree x f ops0) old nx ops → Beaten ix W0 x L old →
    Fins ord (.tree x f ops0) ix W0 L := by
  intro N
  induction N with
  | zero => intro _ _ _ h; exact absurd h (Nat.not_lt_zero _)
  | succ N ih =>
    intro L nx ops hN hi hpc hb
    rcases edit_cases (tx := .tree x f ops0) (old := old) ops nx with h | ⟨nx', h⟩ | ⟨nx', path, c, ops', _, h⟩ | ⟨nx', path, c, keep, ops', h1, h⟩
    · exact ⟨L, .refl, .inr ⟨hpc.trans h, hb.wt⟩⟩
    · exact beaten_commit hb (hpc.trans h) (by unfold choose; rw [hpc, h])
    · rcases choose_commit (ord := ord) (hpc.trans h) with hc | ⟨j, hj, _, hc⟩
      · exact beaten_commit hb (hpc.trans h) hc
      · cases hj
        obtain ⟨L1, h2, h3, h4, h5⟩ := skip_next (ord := ord) hi (hpc.trans h) hc
        exact Fins.back (.one h2) (ih (by simp only at h5 ⊢; omega) h3 h5 (hb.same h4.mem))
    · obtain ⟨L1, h2, h3, h4, h5⟩ := release_next (ord := ord) hi (hpc.trans h)
      have hb1 := hb.same h4.mem
      refine Fins.back (.one h2) ?_
      rcases h5 with ⟨_, h5 | ⟨h5, _⟩⟩ | ⟨_, ⟨h5, _⟩ | ⟨h5, _⟩⟩
      · exact beaten_commit hb1 h5 (by unfold choose; rw [h5])
      · exact ⟨L1, .refl, .inr ⟨h5, hb1.wt⟩⟩
      · exact ih (by omega) h3 h5 hb1
      · exact beaten_commit hb1 h5 (by unfold choose; rw [h5])

/-! ## With the root as it was -/

variable (ord t w x f ops0 W0) in
/-- With fewer than `N` changes left, it ends. -/
def Cont (N : Nat) : Prop := ∀ (L : Live n α) old nx ops done, ops.length < N → ops0 = done ++ ops → Inv t w L →
  L.pc = edit (.tree x f ops0) old nx ops → Whole (ixOf ops0) W0 x L old done → L.pc = .idle ∨ Fins ord (.tree x f ops0) (ixOf ops0) W0 L

/-- Leaves the packet with the child released. -/
theorem unload_fin {N} (hK : Cont ord t w x f ops0 W0 N) {L : Live n α} {old} {u : Unload n α} {done} (hj : u.ops.length < N) (hops : ops0 = done ++ u.ops)
    (hi : Inv t w L) (hpc : L.pc = .unload (.tree x f ops0) old u) (hx : par L.mem x = none) (hw : Whole (ixOf ops0) W0 x L old done)
    (hl : L.mem.link u.c = u.wrap) : Fins ord (.tree x f ops0) (ixOf ops0) W0 L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  have hs : step L.mem L.pc (choose ord L) = some (L.mem.set u.c (.ref u.p (some u.keep)), edit (.tree x f ops0) old u.new u.ops, .silent) := by
    rw [hc, hpc]; simp only [step]; exact ite_eq_left hl
  obtain ⟨g, hm, hp⟩ := hi.good
  rw [hpc] at hp
  obtain ⟨_, _, _, ⟨_, R, A, _, hsh, _⟩, _, hpend⟩ := hp
  obtain ⟨⟨k0, h1⟩, h2, r1, s1, h3, h4⟩ := hpend hl
  have hL : Latest L.mem u.c s1 := .inside h1 h3 h4
  have hiff : ∀ {d r}, Latest L.mem d r ↔ Latest (L.mem.set u.c (.ref u.p (some u.keep))) d r := by
    obtain ⟨_, _, h⟩ := ref_write hm t (keep := some u.keep) hL h3 h4 (fun s hs => by cases hs; exact hsh.rwf _ _ _ (.head _))
      (hm.settled _ _ hL (.inr ⟨_, _, h1⟩)) (.inr ⟨k0, h1⟩) (fun _ _ => .inr h2)
    exact h
  have hcx : u.c ≠ x := fun e => by rw [e] at h1; rw [par_ref h1] at hx; cases hx
  obtain ⟨L1, n1, i1, p1, m1⟩ := go hi hne hs
  have htg : ∀ b, b ≠ u.c → (L1.tg b ↔ L.tg b) := fun b hb => by
    rw [next_eq hne hs] at n1; cases n1
    rw [hc]; unfold tick; rw [hpc]; dsimp only; rw [ite_eq_right (wrote _ _)]; unfold Live.tg; exact ⟨fun h => (upd_ne _ _ hb).symm.trans h, fun h => (upd_ne _ _ hb).trans h⟩
  have hkp : Keeps L L1 := fun b hb => by
    rw [m1] at hb
    by_cases e : b = u.c
    · subst e
      obtain ⟨p', r', h5, h6, h7⟩ := hb
      have : p' = u.p := by unfold par at h5; rw [set_same] at h5; exact (Option.some.inj h5).symm
      subst this
      cases h6.det (hiff.mp h3); exact absurd h4 (h7 s1)
    · exact ⟨kept_side hi.good.latest (fun h => hiff.mp h) e hb, by unfold par; rw [m1, set_ne e], htg b e⟩
  exact Fins.step n1 (by rw [hand_eq hs, hc, hpc]; exact fun h => h hl) (hK L1 old u.new u.ops done hj hops i1 p1
    (hw.keeps hkp (by rw [m1]; exact hiff.mp hw.latest) fun _ => by unfold par; rw [m1, set_ne (Ne.symm hcx)]; exact hx))

/-- Attaches the child collected. -/
theorem attach_fin {N} (hK : Cont ord t w x f ops0 W0 N) {L : Live n α} {j : Job n α} {w' q} {done} (hj : j.ops.length < N)
    (hops : ops0 = done ++ ⟨j.path, .online j.c⟩ :: j.ops) (hi : Inv t w L) (hpc : L.pc = .attach (.tree x f ops0) j w' q) (hx : par L.mem x = none)
    (hcx : j.c ≠ x) (hw : Whole (ixOf ops0) W0 x L j.old done) (hl : L.mem.link j.c = w') : Fins ord (.tree x f ops0) (ixOf ops0) W0 L := by
  have hne : L.pc ≠ .idle := by rw [hpc]; nofun
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]
  obtain ⟨g, hm, hp⟩ := hi.good
  rw [hpc] at hp
  obtain ⟨⟨_, _, _, r, hr, _⟩, _, ⟨_, _, hfr⟩, _, hown⟩ := hp
  obtain ⟨new, he⟩ := edit_some (h := fun r : Packet n α => some (r.set j.c (.pkt q))) hr rfl
  have hs : step L.mem L.pc (choose ord L) = some (L.mem.set j.c (.ref (dest x j.path) (some q)), edit (.tree x f ops0) j.old new j.ops, .silent) := by
    rw [hc, hpc]; simp only [step]; rw [he]; exact ite_eq_left hl
  have hiff : ∀ {d r}, Latest L.mem d r ↔ Latest (L.mem.set j.c (.ref (dest x j.path) (some q))) d r := by
    obtain ⟨r0, hr0, _⟩ := hm.world (dest x j.path)
    rcases hfr with ⟨hw, hset⟩ | hw
    · obtain ⟨hb, y, hy, hlt⟩ := hown hl hw
      obtain ⟨_, _, h⟩ := attach_write hm t (a := j.c) (by rw [hl]; exact hw) hr0 (hset hl) hy (by rw [hl]; exact hlt) (by rw [hl]; exact hb)
      exact h
    · obtain ⟨_, _, h⟩ := copy_write hm t (a := j.c) (by rw [hl]; exact hw)
      exact h
  obtain ⟨L1, n1, i1, p1, m1⟩ := go hi hne hs
  have htg : L1.tg j.c ∧ ∀ b, b ≠ j.c → (L1.tg b ↔ L.tg b) := by
    rw [next_eq hne hs] at n1; cases n1
    rw [hc]; unfold tick; rw [hpc]; dsimp only; rw [ite_eq_right (wrote _ _)]; unfold Live.tg
    exact ⟨upd_same .., fun b hb => ⟨fun h => (upd_ne _ _ hb).symm.trans h, fun h => (upd_ne _ _ hb).trans h⟩⟩
  have hkp : ∀ b, b ≠ j.c → Kept L1.mem b → Kept L.mem b := fun b e hb => by
    rw [m1] at hb; exact kept_side hi.good.latest (fun h => hiff.mp h) e hb
  have hpar : ∀ b, b ≠ j.c → par L1.mem b = par L.mem b := fun b e => by unfold par; rw [m1, set_ne e]
  have hmem : ∀ {op : Op n α}, op ∈ done ++ [⟨j.path, .online j.c⟩] ↔ op ∈ done ∨ op = ⟨j.path, .online j.c⟩ := by simp
  refine Fins.step n1 (by rw [hand_eq hs, hc, hpc]; exact fun h => h hl) (hK L1 j.old new j.ops (done ++ [⟨j.path, .online j.c⟩]) hj (by rw [hops]; simp) i1
    p1 ⟨by rw [m1]; exact hiff.mp hw.latest, fun _ => (hpar x (Ne.symm hcx)).trans hx, fun b hb ⟨p, ho⟩ => ?_, fun b hb ht => ?_, ?_⟩)
  · by_cases e : b = j.c
    · subst e; exact htg.1
    · refine (htg.2 b e).mpr (hw.on b (hkp b e hb) ⟨p, (hmem.mp ho).resolve_right fun e' => ?_⟩)
      cases e'; exact e rfl
  · by_cases e : b = j.c
    · subst e; exact ⟨j.path, hmem.mpr (.inr rfl), by unfold par; rw [m1, set_same]; rfl⟩
    · obtain ⟨l, h1, h2⟩ := hw.put b (hkp b e hb) ((htg.2 b e).mp ht)
      exact ⟨l, hmem.mpr (.inl h1), (hpar b e).trans h2⟩
  · have h1 := wgt_add (ix := ixOf ops0) (m := L.mem) (m' := L1.mem) (c := j.c) hkp
    have h2 := hw.wt
    have h3 : 2 ^ ixOf ops0 j.c ≤ 2 ^ done.length := Nat.pow_le_pow_right (by omega) (by rw [hops]; exact ix_le)
    rw [List.length_append, List.length_singleton, Nat.pow_succ]; omega

/-- Collects the child. -/
theorem gather_fin {N} (hK : Cont ord t w x f ops0 W0 N) {L : Live n α} {j : Job n α} {done} (act : Acts ord rk t w j.c) (hrx : rk j.c < rk x) (hj : j.ops.length < N)
    (hops : ops0 = done ++ ⟨j.path, .online j.c⟩ :: j.ops) (hnew : ⟨j.path, .online j.c⟩ ∉ done) (hi : Inv t w L) (hpc : L.pc = .gather (.tree x f ops0) j)
    (hx : par L.mem x = none) (htx : L.tg x) (hw : Whole (ixOf ops0) W0 x L j.old done) (hcol : L.col = true → Kept L.mem j.c → L.tg j.c) :
    Fins ord (.tree x f ops0) (ixOf ops0) W0 L := by
  have hcx : j.c ≠ x := fun e => by rw [e] at hrx; exact Nat.lt_irrefl _ hrx
  have hmk : L.marks = [] := by have := hi.loc.marks; rw [hpc] at this; exact List.eq_nil_of_length_eq_zero this
  obtain ⟨q0, hq0⟩ := own_of_par hx
  cases Latest.det (.own hq0) hw.latest
  have same : ∀ {L' : Live n α}, L'.mem.link x = L.mem.link x → Latest L'.mem x j.old := fun e => .own (by rw [e]; exact hq0)
  obtain ⟨L1, r1, R1, g1, s1, k1, goes⟩ := gather_all (Z := True) act (L0 := L) hi.good.old (fun _ => hrx)
    (fun _ L' r' R' p' hl _ ⟨q, hc⟩ hsl => by
      obtain ⟨r0, h1, h2, h3⟩ := gather_spot (hi.reach r') p' (same hl) hsl
      have hk : Kept L'.mem j.c := ⟨dest x j.path, r0, par_ref hc, h1, h2⟩
      refine ⟨hk, fun ht => ?_⟩
      obtain ⟨l, h4, h5⟩ := hw.put j.c (R'.kept _ hk).1 (R'.tn _ hk ht)
      have h6 : par L.mem j.c = some (dest x j.path) := (R'.kept _ hk).2.symm.trans (par_ref hc)
      rw [h5] at h6
      have := h3 done hops l h4 (Option.some.inj h6)
      subst this; exact hnew h4) L.mu (Nat.le_refl _) .refl (fun _ => .refl) hi.good hi.loc.ser hmk hpc hcol
  have R1 := R1 trivial
  have i1 := hi.reach r1
  have hx1 := R1.own hx
  refine Fins.back r1 ?_
  by_cases hq : Latest L1.mem x j.old
  · have hw1 := hw.keeps R1.keeps hq fun _ => hx1
    rcases goes with ⟨q, h⟩ | ⟨p1, L2, n1, b1, k2, ⟨p2, h⟩ | ⟨p2, h, hsl⟩⟩
    · obtain ⟨L2, N', r2, p2, c2, _, K2, _, l2⟩ := commit_keep (ord := ord) i1 h nofun (by unfold choose; rw [h]) hq
      exact Fins.back r2 (attach_fin hK (j := { j with old := j.old.renew N' [] }) hj hops (i1.reach r2) p2 (par_own c2) hcx
        (hw1.keeps K2 (.own c2) fun _ => par_own c2) (l2 _ hcx (.inl hx1)))
    · have hmem : ∀ {op : Op n α}, op ∈ done ++ [⟨j.path, .online j.c⟩] ↔ op ∈ done ∨ op = ⟨j.path, .online j.c⟩ := by simp
      have hw2 := hw1.same b1
      have hkt : Kept L2.mem j.c → L2.tg j.c := fun hk => by
        rw [b1.mem] at hk; rw [b1.tg]
        rcases h with ⟨s, h⟩ | h
        · obtain ⟨g, hm, hp⟩ := i1.good
          rw [p1] at hp
          obtain ⟨hs, _⟩ := hp
          cases hr : j.old.get j.path with
          | none => unfold Packet.slot at h; rw [hr] at h; cases h
          | some r =>
            rw [slot_get hr] at h
            exact absurd hk (pinned_not_kept (hm.get_settled hq hs.1 _ _ hr _ _ h) (hm.get_latest hq hs.1 _ _ hr) h)
        · exact h hk
      refine Fins.step n1 (gather_wins p1 ?_) (hK L2 j.old j.new j.ops (done ++ [⟨j.path, .online j.c⟩]) hj (by rw [hops]; simp) (i1.next n1)
        p2 ⟨hw2.latest, fun _ => by rw [b1.mem]; exact hx1, fun b hb ⟨p, ho⟩ => ?_, fun b hb ht => ?_, ?_⟩)
      · intro hsl hc
        obtain ⟨r0, h1, h2, _⟩ := gather_spot i1 p1 hq hsl
        obtain ⟨q, hq2⟩ := i1.good.latest j.c
        rcases hq2.of_ref hc h1 with h3 | ⟨_, h3⟩
        · exact h2 _ h3
        · cases h3
      · by_cases e : b = j.c
        · subst e; exact hkt hb
        · refine hw2.on b hb ⟨p, (hmem.mp ho).resolve_right fun e' => ?_⟩
          cases e'; exact e rfl
      · obtain ⟨l, h1, h2⟩ := hw2.put b hb ht; exact ⟨l, hmem.mpr (.inl h1), h2⟩
      · have := hw2.wt
        have h3 : 2 ^ done.length ≤ 2 ^ (done ++ [(⟨j.path, .online j.c⟩ : Op n α)]).length := Nat.pow_le_pow_right (by omega) (by simp)
        omega
    · obtain ⟨r0, h1, h2, _⟩ := gather_spot i1 p1 hq hsl
      obtain ⟨q, hq2⟩ := i1.good.latest j.c
      rcases hq2.of_ref h h1 with h3 | ⟨_, h3⟩
      · exact absurd h3 (h2 _)
      · cases h3
  · -- the root was replaced
    have hb : Beaten (ixOf ops0) W0 x L1 j.old := by
      refine ⟨hx1, hq, ?_⟩
      rcases R1.root hx htx with h | ⟨d, h1, h2, h3⟩
      · exact absurd (same h) hq
      · have h4 := wgt_sub (ix := ixOf ops0) (fun b hb => (R1.kept b hb).1) h1 h3
        have h5 := hw.wt
        have h6 : 2 ^ done.length ≤ 2 ^ ixOf ops0 d := Nat.pow_le_pow_right (by omega) (by
          rw [hops]; exact ix_ge fun p hp => h2 (hw.on d h1 ⟨p, hp⟩))
        omega
    rcases goes with ⟨q, h⟩ | ⟨p1, L2, n1, b1, k2, ⟨p2, _⟩ | ⟨p2, _⟩⟩
    · exact beaten_commit hb h (by unfold choose; rw [h])
    · exact Fins.back (.one n1) (beaten_edit _ (Nat.lt_succ_self _) (i1.next n1) p2 (hb.same b1.mem))
    · exact ⟨L2, .one n1, .inr ⟨p2, by rw [b1.mem]; exact hb.wt⟩⟩

/-- Where going on with the rest of the changes has led. -/
def Edits2 (x : Fin n) (f : (Fin n → Option α) → Fin n → α) (ops0 : List (Op n α)) (old : Packet n α) (done : List (Op n α)) (N : Nat) (pc : Pc n α) : Prop :=
  pc = .idle ∨ (∃ nx, pc = .commit (.tree x f ops0) old nx .done) ∨
    (∃ nx path c ops done', ops.length < N ∧ ops0 = done' ++ ⟨path, .online c⟩ :: ops ∧ Grow done done' ∧ ⟨path, .online c⟩ ∉ done' ∧
      pc = .commit (.tree x f ops0) old old (.online ⟨old, nx, path, c, ops⟩)) ∨
    ∃ nx path c keep ops done', ops.length < N ∧ ops0 = done' ++ ops ∧ Grow done done' ∧ pc = .release (.tree x f ops0) old nx path c keep ops
theorem edit_cases2 {old : Packet n α} : ∀ (ops : List (Op n α)) (nx : Packet n α) (done), ops0 = done ++ ops →
    Edits2 x f ops0 old done ops.length (edit (.tree x f ops0) old nx ops) := by
  intro ops
  induction ops with
  | nil => intro nx _ _; exact .inr (.inl ⟨nx, rfl⟩)
  | cons op ops ih =>
    intro nx done hops
    have hops' : ops0 = (done ++ [op]) ++ ops := by rw [hops]; simp
    have up : ∀ nx', (∀ p c, op = ⟨p, .online c⟩ → op ∈ done) → edit (.tree x f ops0) old nx (op :: ops) = edit (.tree x f ops0) old nx' ops →
        Edits2 x f ops0 old done (op :: ops).length (edit (.tree x f ops0) old nx (op :: ops)) := fun nx' ho e => by
      rw [e]
      have hg : Grow done (done ++ [op]) := .snoc ho
      rcases ih nx' _ hops' with h | h | ⟨nx2, path, c, ops', d', h1, h2, h3, h4⟩ | ⟨nx2, path, c, keep, ops', d', h1, h2, h3, h4⟩
      · exact Or.inl h
      · exact .inr (.inl h)
      · exact .inr (.inr (.inl ⟨nx2, path, c, ops', d', Nat.lt_succ_of_lt h1, h2, hg.trans h3, h4⟩))
      · exact .inr (.inr (.inr ⟨nx2, path, c, keep, ops', d', Nat.lt_succ_of_lt h1, h2, hg.trans h3, h4⟩))
    obtain ⟨path, act⟩ := op
    cases act with
    | insert c =>
      cases h : nx.edit (Packet.add c) path with
      | none => exact .inl (by simp only [edit, h])
      | some nx' => exact up nx' (fun _ _ e => by cases e) (by simp only [edit, h])
    | online c =>
      cases h : nx.edit (Packet.add c) path with
      | none => exact .inl (by simp only [edit, h])
      | some nx' =>
        by_cases hp : (Tx.tree x f ops0).placed (⟨path, .online c⟩ :: ops) path c = true
        · exact up nx' (fun _ _ _ => by rw [hops] at hp; exact placed_mem.mp hp) (by simp only [edit, h]; exact ite_eq_left hp)
        · exact .inr (.inr (.inl ⟨nx', path, c, ops, done, Nat.lt_succ_self _, hops, .refl, fun hm => hp (by rw [hops]; exact placed_mem.mpr hm),
            by simp only [edit, h]; exact ite_eq_right hp⟩))
    | write S g =>
      by_cases h : ∀ d, S d = true → (nx.find d (Tx.tree x f ops0).node).isSome
      · cases h2 : g (nx.reads S (Tx.tree x f ops0).node) with
        | none => exact .inl (by simp only [edit, h2]; exact ite_eq_left h)
        | some v => exact up _ (fun _ _ e => by cases e) (by simp only [edit, h2]; exact ite_eq_left h)
      · exact .inl (by simp only [edit]; exact ite_eq_right h)
    | swap =>
      cases h : nx.edit (fun q => some (q.mark true)) path with
      | none => exact .inl (by simp only [edit, h])
      | some nx' => exact up nx' (fun _ _ e => by cases e) (by simp only [edit, h])
    | release c =>
      cases h : nx.edit (Packet.drop c) path with
      | none => exact .inl (by simp only [edit, h])
      | some nx' =>
        cases h2 : nx.slot path c with
        | no | null => exact up nx'.markKids (fun _ _ e => by cases e) (by simp only [edit, h, h2])
        | pkt keep =>
          have hr : edit (.tree x f ops0) old nx (⟨path, .release c⟩ :: ops) = .release (.tree x f ops0) old nx'.markKids path c keep ops ∨
              edit (.tree x f ops0) old nx (⟨path, .release c⟩ :: ops) = .idle := by
            simp only [edit, h, h2]
            split
            · exact .inl rfl
            · split
              · exact .inl rfl
              · exact .inr rfl
          rcases hr with hr | hr
          · exact .inr (.inr (.inr ⟨_, path, c, keep, ops, _, Nat.lt_succ_self _, hops', .snoc (fun _ _ e => by cases e), hr⟩))
          · exact .inl hr

/-- Releases the child. -/
theorem release_fin {N} (hK : Cont ord t w x f ops0 W0 N) {L : Live n α} {old nx path c keep ops done} (hj : ops.length < N) (hops : ops0 = done ++ ops)
    (hi : Inv t w L) (hpc : L.pc = .release (.tree x f ops0) old nx path c keep ops) (hw : Whole (ixOf ops0) W0 x L old done) :
    Fins ord (.tree x f ops0) (ixOf ops0) W0 L := by
  have hq := hw.latest
  obtain ⟨g, hm, hp⟩ := hi.good
  rw [hpc] at hp
  obtain ⟨hs, hp⟩ := hp
  obtain ⟨L1, n1, i1, b1, h⟩ := release_next (ord := ord) hi hpc
  have hw1 := hw.same b1
  rcases h with ⟨⟨s0, hsl⟩, h⟩ | ⟨hsl, h⟩
  · rw [hsl] at hp
    obtain ⟨_, R, A, _, hsh, _, hcl, _, _, _, r, s, hr, hrs⟩ := hp
    obtain ⟨⟨k0, hc⟩, _⟩ := hm.get_settled hq hs.1 _ _ hr _ _ hrs
    have h1 := h.resolve_right fun h => h.2 (by show Content.inside _ _ (L.mem.link c).content = true; rw [hc]; simp [Content.inside]; rfl)
    obtain ⟨L2, N', r2, p2, c2, _, K2, _, l2⟩ := commit_keep (ord := ord) i1 h1 nofun (by unfold choose; rw [h1]) hw1.latest
    have hA := hcl.now hq
    have hat : At old A (path ++ [c]) s := .inl (get_snoc hr hrs)
    have hcx : c ≠ x := fun e => by
      have := hm.not_top hq hs.1 hsh.aoff hsh.aat hA hat (by rw [dest_snoc]; exact e)
      simp at this
    obtain ⟨d, hd⟩ := hq.depth
    have hd2 := hm.place_depth hq hs.1 hsh.aoff hsh.aat hA hd _ _ hat
    rw [dest_snoc] at hd2
    refine Fins.back ((Reach.one n1).trans r2) (unload_fin hK hj hops (i1.reach r2) p2 (par_own c2) (hw1.keeps K2 (.own c2) fun _ => par_own c2) ?_)
    show L2.mem.link c = L.mem.link c
    rw [l2 c hcx (.inr ⟨d, _, b1.mem ▸ hd, b1.mem ▸ hd2, by simp⟩), b1.mem]
  · have hp : Drop L.mem g x (f (old.view x)) old nx path c keep ops ops0 := by
      split at hp
      · rename_i s h; exact absurd h (hsl s)
      · exact hp
    obtain ⟨done', R, A, q, h3, hsh, _, hcl, h4⟩ := hp
    have hd : done = done' := List.append_cancel_right (bs := ops) (by rw [← h3, ← hops])
    have hk : Kept L.mem c := by
      have hA := hcl.now hq
      obtain ⟨r, h5⟩ := hsh.aat _ _ _ h4
      exact ⟨dest x path, r, par_ref (hA _ _ _ h4).1, (hm.places hq hs.1 hsh.aoff hsh.aat hA _ _ h5).1, hsh.aoff _ _ _ h4 _ h5⟩
    have hx := hw.own ⟨c, hk, hw.on c hk ⟨path, by rw [hd]; exact hsh.aon _ _ _ h4⟩⟩
    obtain ⟨q0, hq0⟩ := own_of_par hx
    cases Latest.det (.own hq0) hq
    rcases h with ⟨h, hl⟩ | ⟨h, _⟩
    · exact Fins.step n1 (release_wins hpc hsl) (hK L1 _ nx ops done hj hops i1 h hw1)
    · -- changed since it was inserted: the commit in the middle succeeds, and an exception ends it
      have hq1 : (L1.mem.link x).content = .own old := by rw [b1.mem]; exact hq0
      have hn := next_eq (ord := ord) (L := L1) (m' := L1.mem.set x (.own (old.renew L1.mem.next []))) (pc' := .idle) (e := .silent)
        (by rw [h]; nofun) (by
          rw [show choose ord L1 = .ok by unfold choose; rw [h], h]; simp only [step]; rw [hq1]; exact ite_eq_left rfl)
      exact Fins.back (.one n1) ⟨L1, .refl, .inl ⟨_, _, hn, .inr ⟨tick_pc, raise_wins h hq1⟩⟩⟩

/-- From where it goes on with the changes, it ends. -/
theorem cont_all (hact : ∀ p c, (⟨p, .online c⟩ : Op n α) ∈ ops0 → ∃ rk : Fin n → Nat, Acts ord rk t w c ∧ rk c < rk x) :
    ∀ N, Cont ord t w x f ops0 W0 N := by
  intro N
  induction N with
  | zero => intro _ _ _ _ _ h; exact absurd h (Nat.not_lt_zero _)
  | succ N ih =>
    intro L old nx ops done hN hops hi hpc hw
    rcases edit_cases2 (x := x) (f := f) (old := old) ops nx done hops with h | ⟨nx', h⟩ | ⟨nx', path, c, ops', d', h1, h2, h3, h4, h⟩ | ⟨nx', path, c, keep, ops', d', h1, h2, h3, h⟩
    · exact .inl (hpc.trans h)
    · obtain ⟨L1, L2, r1, n1⟩ := commit_alone (ord := ord) hi.good (hpc.trans h) hw.latest
      exact .inr ⟨L1, r1, .inl ⟨L2, _, n1, .inl rfl⟩⟩
    · right
      have hpc := hpc.trans h
      have hw := hw.grow h3
      obtain ⟨rk, act, hrx⟩ := hact path c (by rw [h2]; simp)
      have hcx : c ≠ x := fun e => by rw [e] at hrx; exact Nat.lt_irrefl _ hrx
      rcases choose_commit (ord := ord) hpc with hc | ⟨j, hj, hmi, hc⟩
      case inr =>
        -- it is in this transaction already: leaves out the commit
        cases hj
        obtain ⟨L1, n1, i1, b1, p1⟩ := skip_next (ord := ord) hi hpc hc
        have hw1 := hw.same b1
        have hkt := mine_ok (j := ⟨old, nx', path, c, ops'⟩) hi hpc hw.latest hcx h2 (hw.on c) hmi
        have hmem : ∀ {op : Op n α}, op ∈ d' ++ [⟨path, .online c⟩] ↔ op ∈ d' ∨ op = ⟨path, .online c⟩ := by simp
        refine Fins.step n1 (skip_wins hpc hc) (ih L1 old nx' ops' (d' ++ [⟨path, .online c⟩]) (by omega) (by rw [h2]; simp) i1 p1
          ⟨hw1.latest, hw1.own, fun b hb ⟨p, ho⟩ => ?_, fun b hb ht => ?_, ?_⟩)
        · by_cases e : b = c
          · subst e; rw [b1.mem] at hb; rw [b1.tg]; exact hkt hb
          · refine hw1.on b hb ⟨p, (hmem.mp ho).resolve_right fun e' => ?_⟩
            cases e'; exact e rfl
        · obtain ⟨l, h5, h6⟩ := hw1.put b hb ht; exact ⟨l, hmem.mpr (.inl h5), h6⟩
        · have := hw1.wt
          have h7 : 2 ^ d'.length ≤ 2 ^ (d' ++ [(⟨path, .online c⟩ : Op n α)]).length := Nat.pow_le_pow_right (by omega) (by simp)
          omega
      obtain ⟨L2, N', r2, p2, c2, t2, K2, k2, _⟩ := commit_keep hi hpc nofun hc hw.latest
      refine Fins.back r2 (gather_fin ih (j := ⟨old.renew N' [], nx', path, c, ops'⟩) act hrx (show ops'.length < N by omega) h2 h4 (hi.reach r2) p2 (par_own c2) t2
        (hw.keeps K2 (.own c2) fun _ => par_own c2) fun e _ => by rw [k2] at e; cases e)
    · right
      exact release_fin ih (by omega) h2 hi (hpc.trans h) (hw.grow h3)
end

/-! ## One attempt, and the loop -/

/-- The index that gives the weight of a gap. -/
def txIx : Tx n α → Fin n → Nat
  | .tree _ _ ops => ixOf ops
  | .single _ _ => fun _ => 0

theorem below_snoc {w : World n α} {a b c : Fin n} (h : w.below a b) (hc : w.kid b c = true) : w.below a c := by
  obtain ⟨l, h1, h2⟩ := h
  induction l generalizing a with
  | nil => cases h2; exact ⟨[c], ⟨hc, trivial⟩, rfl⟩
  | cons d l ih =>
    obtain ⟨l', h3, h4⟩ := ih h1.2 h2
    exact ⟨d :: l', ⟨h1.1, h3⟩, h4⟩

theorem Inv.nextE {L L1 : Live n α} {e} (h : Inv t w L) (hn : KameLive.next ord L = some (L1, e)) (he : ∀ tx, e ≠ .commit tx) : Inv t w L1 :=
  ⟨h.good.next' hn he, h.loc.next h.good hn⟩

section
variable (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a)
include hrk hord

open Classical in
/-- There is a rank for which the child to insert is below the root. -/
theorem acts_below {c x : Fin n} (h : ¬ w.below c x) : ∃ rk' : Fin n → Nat, Acts ord rk' t w c ∧ rk' c < rk' x := by
  let rk' : Fin n → Nat := fun b => if w.below c b then rk b else rk b + (rk c + 1)
  have hrk' : ∀ a d, w.kid a d = true → rk' d < rk' a := fun a d had => by
    have h1 := hrk a d had
    show (if w.below c d then rk d else rk d + (rk c + 1)) < if w.below c a then rk a else rk a + (rk c + 1)
    by_cases ha : w.below c a
    · rw [ite_eq_left ha, ite_eq_left (below_snoc ha had)]; exact h1
    · rw [ite_eq_right ha]; split <;> omega
  refine ⟨rk', acts_all hrk' hord _ c (Nat.le_refl _), ?_⟩
  show (if w.below c c then rk c else _) < if w.below c x then _ else rk x + (rk c + 1)
  rw [ite_eq_left ⟨[], trivial, rfl⟩, ite_eq_right h]; omega

/-- From where it has the `Snapshot`. -/
theorem begin_fin {tx : Tx n α} (hs : Sound w tx) {W0 : Nat} {L : Live n α} {q} (hi : Inv t w L) (hpc : L.pc = (begin tx q).1)
    (hq : Latest L.mem tx.node q) (hk : ∀ b, Kept L.mem b → ¬ L.tg b) (hW : wgt (txIx tx) L.mem ≤ W0) : L.pc = .idle ∨ Fins ord tx (txIx tx) W0 L := by
  cases tx with
  | single x f =>
    obtain ⟨L1, L2, r1, n1⟩ := commit_alone (ord := ord) hi.good hpc hq
    exact .inr ⟨L1, r1, .inl ⟨L2, _, n1, .inl rfl⟩⟩
  | tree x f ops =>
    exact cont_all (fun p c hm => acts_below hrk hord (hs p c hm)) _ L q _ ops [] (Nat.lt_succ_self _) rfl hi hpc
      ⟨hq, fun ⟨b, hb, ht⟩ => absurd ht (hk b hb), fun _ _ ⟨_, h⟩ => absurd h List.not_mem_nil, fun b hb ht => absurd ht (hk b hb), Nat.succ_le_succ hW⟩

end
end KameLive
