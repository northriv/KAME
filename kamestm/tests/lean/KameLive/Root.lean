import KameLive.Act
/-!
Proof (12): Phase 4 of the outermost `bundle()`, and one attempt after another.  No need to read this; Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α}

/-- The outermost one passes Phase 4 if the number of gaps has not decreased. -/
theorem Rdy.gate {tx : Tx n α} {outer : Caller n α} {x : Fin n} {ms} {L0 L : Live n α} {F : Frame n α}
    (h : Rdy ord rk t w tx outer x ms (fun _ => False) L0 L F) (h0 : ∀ b, L0.tg b → b = x) (hk : kap L.mem = kap L0.mem) :
    (F.new.mark false).gate F.node = true := by
  obtain ⟨g, hm, hF⟩ := h.good.phase3 h.pc
  have hnode := h.node; subst hnode
  have hxl : Latest L.mem F.node F.new := .own h.cont
  have hx : par L.mem F.node = none := par_own h.cont
  have htop : ∀ b, L.tg b → par L.mem b = none → b = F.node := fun b ht hp => Classical.byContradiction fun hne =>
    hne (h0 b ((h.rel.tags b ((h.rel.calm hk).tag b hne ht hp)).mp ht))
  have hcl : ∀ b, L.H b → Closed w L.mem L.tg b := fun b hb => (h.kk hk b hb).resolve_left id
  have ins : ∀ l r, F.new.get l = some r → Latest L.mem (dest F.node l) r ∧ (l = [] ∨ Inner L.mem (dest F.node l)) ∧ L.H (dest F.node l) := by
    intro l
    induction l using snoc_ind with
    | h0 => intro r h'; simp at h'; subst h'; exact ⟨hxl, .inl rfl, .own hx h.tag⟩
    | h1 l c ih =>
      intro r h'
      obtain ⟨r0, h1, h2⟩ := get_snoc_some h'
      obtain ⟨h3, h4, h5⟩ := ih r0 h1
      have hl : ∃ keep, (L.mem.link c).content = .ref (dest F.node l) keep := by
        rcases h4 with h4 | h4
        · subst h4; simp at h1; subst h1
          obtain ⟨w', _, _, k3⟩ := hF.kids c (kid_pkt h2)
          exact ((k3 r h2).2 (h.all c (kid_pkt h2)) h.sup).1
        · exact (hm.settled _ _ h3 (.inr h4) c r h2).1
      obtain ⟨keep, h6⟩ := hl
      rw [dest_snoc]
      refine ⟨.inside h6 h3 h2, .inr ⟨_, _, h6⟩, .up (par_ref h6) ?_ h5⟩
      rintro ⟨p, r', h7, h8, h9⟩
      rw [par_ref h6] at h7; cases h7; cases h8.det h3; exact h9 _ h2
  have fnd : ∀ c r, Und L.mem c r → r = F.node → ∃ l s, F.new.get l = some s ∧ dest F.node l = c := by
    intro c r hu
    induction hu with
    | refl => intro e; subst e; exact ⟨[], F.new, by simp, rfl⟩
    | @up b p _ h1 h2 _ ih =>
      intro e
      obtain ⟨l, r, h3, h4⟩ := ih e
      have h5 := (ins l r h3).1
      rw [h4] at h5
      have : ∃ s, r.sub b = .pkt s := Classical.byContradiction fun h => h2 ⟨p, r, h1, h5, fun s e => h ⟨s, e⟩⟩
      obtain ⟨s, h6⟩ := this
      exact ⟨l ++ [b], s, get_snoc h3 h6, dest_snoc⟩
  refine gate_of (Gate.of_sub (q := F.new) (fun l r c h1 h2 => ?_) rfl)
  obtain ⟨a1, _, a3⟩ := ins l r h1
  have hkc : w.kid (dest F.node l) c = true := by rw [← hm.kid a1, kid_iff, h2]; nofun
  obtain ⟨r', u, p, tt⟩ := (hcl _ a3 c hkc).und
  exact fnd c r' u (htop r' tt p)

/-- It does not pass Phase 4: gives up. -/
theorem next_shut {L : Live n α} {tx : Tx n α} {F : Frame n α} {ms} (hpc : L.pc = .phase3 tx .snapshot F)
    (hn : Frame.next ord F = none) (hmk : L.marks = L.moved :: ms) (hg : (F.new.mark false).gate F.node ≠ true) :
    ∃ L1, next ord L = some (L1, .silent) ∧ L1.pc = .snapshot tx ∧ SameBut L L1 := by
  have hc : choose ord L = .fail := by
    unfold choose; rw [hpc]; dsimp only
    rw [ite_eq_right (by rw [hmk]; simp)]
    simp only [hn]
    rw [ite_eq_right (by simp [Caller.inner])]; exact ite_eq_right hg
  have hs : step L.mem L.pc (choose ord L) = some (L.mem, .snapshot tx, .silent) := by rw [hc, hpc]; rfl
  refine ⟨_, next_eq (by rw [hpc]; nofun) hs, ?_⟩
  rw [hc]; unfold tick; rw [hpc]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- The state at the beginning of an attempt. -/
structure Start (t : Fin k) (w : World n α) (tx : Tx n α) (L : Live n α) : Prop where
  good : Good t w L
  ser : ∀ a, L.ser a < L.fresh
  pc : L.pc = .snapshot tx

/-- Just before it gets the `Snapshot`.  When it has it, there is no gap with a tag, and there are no more gaps than
there were at `Lb`. -/
def Done (ord : Fin n → List (Fin n)) (tx : Tx n α) (Lb L : Live n α) : Prop :=
  ∃ L1 q, next ord L = some (L1, .snapshot tx q) ∧ L1.pc = (begin tx q).1 ∧ Latest L1.mem tx.node q ∧
    ∀ b, Kept L1.mem b → Kept Lb.mem b ∧ ¬ L1.tg b

theorem T2.off {L : Live n α} (h : T2 L) {b} (hb : Kept L.mem b) : ¬ L.tg b := fun ht => by
  obtain ⟨p, _, h1, _⟩ := id hb
  exact (h b ht (by rw [h1]; nofun)).not_kept hb

/-- The first step. -/
theorem next_start {tx : Tx n α} {L : Live n α} (h : Start t w tx L) {pc' e}
    (hs : step L.mem (.snapshot tx) .ok = some (L.mem, pc', e)) : ∃ L1, next ord L = some (L1, e) ∧ L1.pc = pc' ∧ L1.mem = L.mem ∧
      SerOK L1 ∧ (∀ b, ¬ L1.tg b) ∧ L1.marks = [] := by
  have hc : choose ord L = .ok := by unfold choose; rw [h.pc]
  refine ⟨_, next_eq (by rw [h.pc]; nofun) (by rw [hc, h.pc]; exact hs), ?_⟩
  rw [hc]; unfold tick; rw [h.pc]
  refine ⟨rfl, rfl, ⟨fun b => Nat.lt_succ_of_lt (h.ser b), Nat.lt_succ_self _⟩, fun b e => ?_, rfl⟩
  have h1 := h.ser b
  have h2 : L.ser b = L.fresh := e
  omega

theorem step_start_own {m : Mem n α} {tx : Tx n α} {q} (h : (m.link tx.node).content = .own q) :
    step m (.snapshot tx) .ok = if (tx.isSingle || !q.missing) = true then some (m, (begin tx q).1, .snapshot tx q)
      else some (m, .enter tx .snapshot tx.node (m.link tx.node), .silent) := by
  simp only [step]; rw [h]; rfl
theorem step_start_ref {m : Mem n α} {tx : Tx n α} {p keep} (h : (m.link tx.node).content = .ref p keep) :
    step m (.snapshot tx) .ok = some (m, .climb (.snapshot tx) [(tx.node, m.link tx.node)], .silent) := by
  simp only [step]; rw [h]

/-- One attempt at the `Snapshot` of a node that has its own packet. -/
theorem try_own (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) {tx : Tx n α} {L : Live n α}
    (h : Start t w tx L) (hp : par L.mem tx.node = none) :
    ∃ L1, Reach ord L L1 ∧ (Done ord tx L L1 ∨ (Start t w tx L1 ∧ kap L1.mem < kap L.mem ∧ ∀ b, Kept L1.mem b → Kept L.mem b)) := by
  obtain ⟨q, hq⟩ := own_of_par hp
  have hs := step_start_own hq
  by_cases hm : (tx.isSingle || !q.missing) = true
  · rw [ite_eq_left hm] at hs
    obtain ⟨L1, h1, h2, h3, _, h5, _⟩ := next_start (ord := ord) h hs
    exact ⟨L, .refl, .inl ⟨L1, q, h1, h2, by rw [h3]; exact .own hq, fun b hb => ⟨h3 ▸ hb, h5 b⟩⟩⟩
  · rw [ite_eq_right hm] at hs
    have hmiss : q.missing = true := by
      cases e : q.missing with
      | true => rfl
      | false => rw [e] at hm; simp at hm
    obtain ⟨L1, h1, h2, h3, h4, h5, h6⟩ := next_start (ord := ord) h hs
    have hg1 := h.good.next h1
    obtain ⟨L2, e1, e2, e3, e4, e5, e6, e7, e8⟩ := next_enter (ord := ord) h2 (by rw [h3]) hq hmiss (by rw [h6]; rfl)
    have hg2 := hg1.next e1
    have e3 : L2.mem = L1.mem.set tx.node (.own q) := e3.resolve_right fun h => h5 _ h.2
    have hx2 : (L2.mem.link tx.node).content = .own q := by rw [e3, set_same]
    have htg : ∀ b, L2.tg b ↔ b = tx.node := fun b => by
      unfold Live.tg; rw [e4, e6]
      by_cases hb : b = tx.node
      · subst hb; rw [upd_same]; exact ⟨fun _ => rfl, fun _ => rfl⟩
      · rw [upd_ne _ _ hb]; exact ⟨fun h => absurd h (h5 b), fun h => absurd h hb⟩
    have hs2 : SerOK L2 := by
      refine ⟨fun b => ?_, by rw [e5, e6]; exact h4.2⟩
      rw [e4, e5]; by_cases hb : b = tx.node
      · subst hb; rw [upd_same]; exact h4.2
      · rw [upd_ne _ _ hb]; exact h4.1 b
    have hmo : Mono L.mem (fun _ => False) L2.mem (fun _ => False) := by
      have hcut : Cut L.mem L2.mem (fun b => b = tx.node) := by rw [e3, h3]; exact (Cut.refl.set (.own hq) rfl).congr fun b => by simp
      exact hcut.mono (tg := fun _ => False) (tg1 := fun _ => False) h.good.latest (fun b _ hb => by
        obtain ⟨_, _, _, h⟩ := hb.und; exact h) fun _ _ h => h
    have hk2 := hmo.kap
    obtain ⟨L3, r3, h7⟩ := act_all hrk hord _ _ (Nat.le_refl _) (S0 := fun _ => False) (ms := []) e2 hx2 ((htg _).mpr rfl) (by rw [e8, e7, h6])
      rfl hg2 hs2 (fun b hb hb' => absurd (by rw [(htg b).mp hb]; exact par_own hx2) hb') fun b hb => by
        obtain ⟨r, hu, _, ht⟩ := hb.und; exact .inr ((htg r).mp ht ▸ hu)
    have hr : Reach ord L L3 := .head h1 (.head e1 r3)
    rcases h7 with ⟨F, h7⟩ | h7
    · by_cases hgt : (F.new.mark false).gate F.node = true
      · obtain ⟨L4, q4, e, g1, g5, _, g3, g4, g2, g6, _, g8, _⟩ := next_phase4 (ord := ord) h7.pc h7.nxt h7.all h7.marks (by rw [h7.node]; exact h7.sup) fun _ => hgt
        have hx3 : Latest L3.mem F.node F.new := .own (by rw [h7.node]; exact h7.cont)
        have hcut : Cut L3.mem L4.mem (fun b => b = F.node) := by rw [g3]; exact (Cut.refl.set hx3 g5).congr fun b => by simp
        exact ⟨L3, hr, .inl ⟨L4, q4, by rw [g1, g2]; rfl, g4, .own (by rw [g3, h7.node, set_same]), fun b hb => by
          have hb3 := ((hcut.kept h7.good.latest).mp hb).1
          exact ⟨hmo.kept b (h7.rel.mono.kept b hb3), by unfold Live.tg; rw [g6, (g8 rfl).2]; exact Nat.ne_of_lt (h7.ser.1 b)⟩⟩⟩
      · obtain ⟨L4, g1, g2, g3⟩ := next_shut (ord := ord) h7.pc h7.nxt h7.marks hgt
        refine ⟨L4, hr.trans (.one g1), .inr ⟨⟨h7.good.next g1, (g3.serOK h7.ser).1, g2⟩, ?_, fun b hb =>
          hmo.kept b (h7.rel.mono.kept b (by rw [g3.mem] at hb; exact hb))⟩⟩
        have := h7.rel.kap
        have : kap L3.mem ≠ kap L2.mem := fun e => hgt (h7.gate (fun b hb => (htg b).mp hb) e)
        rw [g3.mem]; omega
    · exact ⟨L3, hr, .inr ⟨⟨h7.good, h7.ser.1, h7.pc⟩, Nat.lt_of_lt_of_le h7.less hk2, fun b hb => hmo.kept b (h7.core.mono.kept b hb)⟩⟩

/-- Goes up, to the step that checks the level at the bottom. -/
theorem reach_arrive {c : Fin n} {why : Why n α} {L : Live n α}
    (hg : Good t w L) (hpc : L.pc = .climb why [(c, L.mem.link c)]) (hp : par L.mem c ≠ none)
    (hl : L.marks.length = whyDepth why) :
    ∃ L1 up es q, Reach ord L L1 ∧ SameBut L L1 ∧ L1.marks = L.marks ∧ L1.pc = .check why up es [(c, L.mem.link c)] ∧ Latest L.mem c q ∧
      step L1.mem L1.pc (choose ord L1) =
        some (L1.mem, (arrive why (es ++ [up.entry]) ⟨c, L.mem.link c, q⟩).1, (arrive why (es ++ [up.entry]) ⟨c, L.mem.link c, q⟩).2) := by
  obtain ⟨q, hq⟩ := hg.latest c
  obtain ⟨d, hd⟩ := hq.depth
  obtain ⟨L1, l, todo, r1, r2, r3, r4, r5, r6, r7, r8, r9⟩ := reach_top (ord := ord) hd hpc hp trivial hl
  have hg1 := hg.reach r1
  rw [← r2.mem] at r5 r7
  obtain ⟨L2, up, ls, a, s1, s2, s3, s4, s5, s6, s7, _⟩ := reach_last (ord := ord) (ls := []) hg1 r4 r5 r7 r8 (by rw [r3]; exact hl)
  rw [r2.mem] at s4 s5 s6 s7
  have ha : a = c := by rw [r9] at s7; simp at s7; exact s7.1.symm
  subst ha
  have hsb := r2.trans s2
  have hc : choose ord L2 = .ok := by unfold choose; rw [s4]
  refine ⟨L2, up, _, q, r1.trans s1, hsb, s3.trans r3, s4, hq, ?_⟩
  rw [hc, s4, ← hsb.mem]
  rw [← hsb.mem] at s5 s6 hq
  rw [step_check s5.me s6 hq, ite_eq_right (by simp)]

theorem step_unb_last {m : Mem n α} {tx : Tx n α} {me : Level n α} (h : m.link me.node = me.wrap) :
    step m (.unbundle (.promote tx) [] me) .ok = some (m.set me.node (.own me.pkt), .snapshot tx, .silent) := by
  simp only [step]; exact ite_eq_left h

theorem tick_check_tg {L : Live n α} {why : Why n α} {up es todo ch m' pc'} (h : L.pc = .check why up es todo) : (tick L ch m' pc').tg = L.tg := by
  funext b; unfold tick; rw [h]; dsimp only
  cases pc' with
  | unbundle why es me => cases es <;> rfl
  | _ => rfl

/-- If the root is in another parent: it can read the value, or it takes the root out of the parent and tries again.
-/
theorem try_ref {tx : Tx n α} {L : Live n α} (h : Start t w tx L) (hp : par L.mem tx.node ≠ none) :
    ∃ L1, Reach ord L L1 ∧ (Done ord tx L L1 ∨ (Start t w tx L1 ∧ (∀ b, Kept L1.mem b → Kept L.mem b) ∧ par L1.mem tx.node = none)) := by
  obtain ⟨p, hp'⟩ : ∃ p, par L.mem tx.node = some p := by
    cases e : par L.mem tx.node with
    | none => exact absurd e hp
    | some p => exact ⟨p, rfl⟩
  obtain ⟨keep, hq⟩ := ref_of_par hp'
  obtain ⟨L1, h1, h2, h3, h4, h5, h6⟩ := next_start (ord := ord) h (step_start_ref hq)
  have hg1 := h.good.next h1
  obtain ⟨L2, up, es, q, r2, s2, m2, p2, l2, e2⟩ := reach_arrive (ord := ord) hg1 (by rw [h2, h3]) (by rw [h3]; exact hp) (by rw [h6]; rfl)
  have hr2 : Reach ord L L2 := .head h1 r2
  by_cases hm : (tx.isSingle || !q.missing) = true
  · have : arrive (.snapshot tx) (es ++ [up.entry]) ⟨tx.node, L1.mem.link tx.node, q⟩ = begin tx q := ite_eq_left hm
    rw [this] at e2
    refine ⟨L2, hr2, .inl ⟨_, q, next_eq (by rw [p2]; nofun) e2, tick_pc, by rw [tick_mem, s2.mem]; exact l2, fun b hb => ⟨?_, ?_⟩⟩⟩
    · rw [tick_mem, s2.mem, h3] at hb; exact hb
    · rw [tick_check_tg p2, s2.tg]; exact h5 b
  · have : arrive (.snapshot tx) (es ++ [up.entry]) ⟨tx.node, L1.mem.link tx.node, q⟩ =
        (.climb (.promote tx) [(tx.node, L1.mem.link tx.node)], .silent) := ite_eq_right hm
    rw [this] at e2
    have hn := next_eq (ord := ord) (by rw [p2]; nofun) e2
    have hc2 : choose ord L2 = .ok := by unfold choose; rw [p2]
    generalize hL3 : tick L2 (choose ord L2) L2.mem (.climb (.promote tx) [(tx.node, L1.mem.link tx.node)]) = L3 at hn
    have h3' : SameBut L2 L3 ∧ L3.marks = [] ∧ L3.pc = .climb (.promote tx) [(tx.node, L1.mem.link tx.node)] := by
      subst hL3; rw [hc2]; unfold tick; rw [p2]; dsimp only
      exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, by rw [m2, h6]; rfl, rfl⟩
    obtain ⟨s3, m3, p3⟩ := h3'
    have hr3 : Reach ord L L3 := hr2.trans (.one hn)
    have hg3 := h.good.reach hr3
    have hsb := s2.trans s3
    have hs3 : SerOK L3 := hsb.serOK h4
    have hm3 : L3.mem = L.mem := hsb.mem.trans h3
    obtain ⟨L4, ls, me, r4, s4, m4, p4, hseq, hme, hne, htop, hnews, hcolv⟩ := reach_unbundle (ord := ord) (why := .promote tx)
      (fun _ _ _ => rfl) hg3 (by rw [p3, hsb.mem]) (by rw [hm3]; exact hp) (by rw [m3]; rfl)
    have hnd := hseq.nodup
    rw [List.map_append, List.nodup_append] at hnd
    have hcls : ∀ l ∈ ls, l.node ≠ me.node := fun l hl => hnd.2.2 _ (List.mem_map_of_mem hl) _ (by simp)
    have hnum : Num (fun _ v => v < L3.fresh) ls L4.news := by
      rw [hnews]
      cases ls with
      | nil => exact absurd rfl hne
      | cons l ls => exact ⟨hs3.1 _, num_renumber hseq fun l' _ => ⟨fun _ => hs3.1 _, fun _ => hs3.1 _⟩⟩
    obtain ⟨L5, ds, r5, i0, i2, i3, i4, i5, i6, i7, i8, i9, i10⟩ := walk (ord := ord) (m0 := L3.mem) (D := fun _ => False)
      p4 rfl hnum (by rw [s4.mem]; exact Cut.refl) (fun l hl => ⟨hseq.now l hl, id⟩) hnd.1 (by rw [m4, m3]; rfl) trivial hcolv
    rcases i10 with ⟨rfl, s, i11, _⟩ | ⟨i11, _⟩
    · have i7 : Cut L3.mem L5.mem (fun b => ∃ l ∈ ds, l.node = b) := i7.congr fun b => by simp
      have hw : L5.mem.link me.node = me.wrap := (i7.off _ fun ⟨l, h1, h2⟩ => hcls l h1 h2).trans hseq.me.1
      have i11 : L5.pc = .unbundle (.promote tx) [] me := i11
      have hc5 : choose ord L5 = .ok := by unfold choose; rw [i11]; exact ite_eq_right (by rw [i0]; nofun)
      have hs5 : step L5.mem L5.pc (choose ord L5) = some (L5.mem.set me.node (.own me.pkt), .snapshot tx, .silent) := by
        rw [hc5, i11]; exact step_unb_last hw
      have hn5 := next_eq (ord := ord) (by rw [i11]; nofun) hs5
      generalize hL6 : tick L5 (choose ord L5) (L5.mem.set me.node (.own me.pkt)) (.snapshot tx) = L6 at hn5
      have h6' : L6.mem = L5.mem.set me.node (.own me.pkt) ∧ L6.pc = .snapshot tx ∧ L6.ser = upd L5.ser me.node L5.fresh ∧
          L6.fresh = L5.fresh + 1 ∧ L6.me = L5.me := by
        subst hL6; rw [hc5]; unfold tick; rw [i11]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
      obtain ⟨j1, j2, j3, j4, j5⟩ := h6'
      have hr6 : Reach ord L L6 := ((hr3.trans r4).trans r5).trans (.one hn5)
      have hs6 : SerOK L6 := by
        have hf : L5.fresh = L3.fresh := i4.trans s4.fresh
        refine ⟨fun b => ?_, by rw [j4, j5, i2, s4.me, hf]; exact Nat.lt_succ_of_lt hs3.2⟩
        rw [j3, j4]
        by_cases hb : b = me.node
        · subst hb; rw [upd_same]; exact Nat.lt_succ_self _
        · rw [upd_ne _ _ hb, hf]
          by_cases hd : ∃ l ∈ ds, l.node = b
          · obtain ⟨l, h1, rfl⟩ := hd; exact Nat.lt_succ_of_lt (i9 l h1)
          · rw [i8 b fun l h1 h2 => hd ⟨l, h1, h2⟩, s4.ser]; exact Nat.lt_succ_of_lt (hs3.1 b)
      have hcut : Cut L3.mem L6.mem (fun b => (∃ l ∈ ds, l.node = b) ∨ b = me.node) := by rw [j1]; exact i7.set hseq.me.2 rfl
      refine ⟨L6, hr6, .inr ⟨⟨h.good.reach hr6, hs6.1, j2⟩, ?_, ?_⟩⟩
      · rw [← hm3]; exact fun b hb => ((hcut.kept hg3.latest).mp hb).1
      · rw [← hme]; exact hcut.par_on (.inr rfl)
    · exact absurd trivial i11

/-- From the beginning of an attempt, a thread alone gets the `Snapshot`. -/
theorem done_all (hrk : ∀ a c, w.kid a c = true → rk c < rk a) (hord : ∀ a c, w.kid a c = true → c ∈ ord a) {tx : Tx n α} :
    ∀ (N : Nat) {L : Live n α}, kap L.mem ≤ N → Start t w tx L → ∃ L1, Reach ord L L1 ∧ Done ord tx L L1 := by
  have back : ∀ {Lb L L1 : Live n α}, (∀ b, Kept L.mem b → Kept Lb.mem b) → Done ord tx L L1 → Done ord tx Lb L1 :=
    fun h ⟨L2, q, h1, h2, h3, h4⟩ => ⟨L2, q, h1, h2, h3, fun b hb => ⟨h b (h4 b hb).1, (h4 b hb).2⟩⟩
  intro N
  induction N using Nat.strongRecOn with
  | ind N IH =>
  have own : ∀ {L : Live n α}, kap L.mem ≤ N → Start t w tx L → par L.mem tx.node = none → ∃ L1, Reach ord L L1 ∧ Done ord tx L L1 := by
    intro L hN h hp
    obtain ⟨L1, r1, h1⟩ := try_own hrk hord h hp
    rcases h1 with h1 | ⟨h1, h2, h3⟩
    · exact ⟨L1, r1, h1⟩
    · obtain ⟨L2, r2, h4⟩ := IH (kap L1.mem) (by omega) (Nat.le_refl _) h1
      exact ⟨L2, r1.trans r2, back h3 h4⟩
  intro L hN h
  by_cases hp : par L.mem tx.node = none
  · exact own hN h hp
  · obtain ⟨L1, r1, h1⟩ := try_ref (ord := ord) h hp
    rcases h1 with h1 | ⟨h1, h2, h3⟩
    · exact ⟨L1, r1, h1⟩
    · obtain ⟨L2, r2, h4⟩ := own (Nat.le_trans (sum_le fun b _ => one_le (h2 b)) hN) h1 h3
      exact ⟨L2, r1.trans r2, back h2 h4⟩
end KameLive
