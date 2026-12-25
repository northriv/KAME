import KameLive.Resume
/-!
Proof (19): where an online insertion collects the child (`gather`).  No need to read this; Lean checks it.

A thread alone gets the packet `q` of the child and goes on to the commit, or leaves the slot null and goes on with
the rest of the changes.  By then the root `x` is as it was, or there is one gap without a tag less.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)} {rk : Fin n → Nat} {t : Fin k} {w : World n α} {Z : Prop}

/-- What may happen, as seen from the root `x`.  Does not say whether `x` is as it was. -/
structure Ry (x : Fin n) (L L' : Live n α) : Prop where
  next : L.mem.next ≤ L'.mem.next
  ids : ∀ b, L'.mem.link b = L.mem.link b ∨ L.mem.next ≤ (L'.mem.link b).id
  tags : ∀ b, L'.mem.link b = L.mem.link b → (L'.tg b ↔ L.tg b)
  own : par L.mem x = none → par L'.mem x = none
  kept : ∀ b, Kept L'.mem b → Kept L.mem b ∧ par L'.mem b = par L.mem b
  tagk : ∀ b, L.tg b → Kept L'.mem b → L'.tg b
  tn : Tn L L'
/-- If `x` is replaced, there is one gap without a tag less. -/
structure Rx (x : Fin n) (L L' : Live n α) : Prop extends Ry x L L' where
  root : par L.mem x = none → L.tg x → L'.mem.link x = L.mem.link x ∨ ∃ d, Kept L.mem d ∧ ¬ L.tg d ∧ ¬ Kept L'.mem d

theorem Ry.trans {x} {L L1 L2 : Live n α} (ho : ∀ a, (L.mem.link a).id < L.mem.next) (h : Ry x L L1) (h' : Ry x L1 L2) : Ry x L L2 where
  next := Nat.le_trans h.next h'.next
  ids b := by
    rcases h'.ids b with e | e
    · rw [e]; exact h.ids b
    · exact .inr (Nat.le_trans h.next e)
  tags b e := by
    obtain ⟨e1, e2⟩ := ids_back ho h.next h.ids h'.ids e
    exact (h'.tags b e2).trans (h.tags b e1)
  own h1 := h'.own (h.own h1)
  kept b hb := by
    obtain ⟨h1, h2⟩ := h'.kept b hb; obtain ⟨h3, h4⟩ := h.kept b h1
    exact ⟨h3, h2.trans h4⟩
  tagk b hb hk := h'.tagk b (h.tagk b hb (h'.kept b hk).1) hk
  tn b hb ht := h.tn b (h'.kept b hb).1 (h'.tn b hb ht)
/-- For the later moves, only the case where `x` was as it was matters. -/
theorem Rx.step {x} {L L1 L2 : Live n α} (ho : ∀ a, (L.mem.link a).id < L.mem.next) (h : Rx x L L1) (h' : Ry x L1 L2)
    (hr : L1.mem.link x = L.mem.link x → par L1.mem x = none → L1.tg x →
      L2.mem.link x = L1.mem.link x ∨ ∃ d, Kept L1.mem d ∧ ¬ L1.tg d ∧ ¬ Kept L2.mem d) : Rx x L L2 where
  toRy := h.toRy.trans ho h'
  root h1 h2 := by
    rcases h.root h1 h2 with h4 | ⟨d, h4, h5, h6⟩
    · rcases hr h4 (h.own h1) ((h.tags x h4).mpr h2) with h5 | ⟨d, h5, h6, h7⟩
      · exact .inl (h5.trans h4)
      · exact .inr ⟨d, (h.kept d h5).1, fun h8 => h6 (h.tagk d h8 h5), h7⟩
    · exact .inr ⟨d, h4, h5, fun h7 => h6 (h'.kept d h7).1⟩
theorem Rx.trans {x} {L L1 L2 : Live n α} (ho : ∀ a, (L.mem.link a).id < L.mem.next) (h : Rx x L L1) (h' : Rx x L1 L2) : Rx x L L2 :=
  h.step ho h'.toRy fun _ => h'.root
theorem Rx.of {R x} {L L' : Live n α} (hc : Core rk R L L') (hk : Tk rk R L L') (hn : Tn L L') (hx : R < rk x) : Rx x L L' :=
  ⟨⟨hc.mono.next, hc.mono.ids, hc.tags, fun h => by
    obtain ⟨q, h1⟩ := own_of_par h; obtain ⟨q', h2, _⟩ := hc.subs x q h1 hx; exact par_own h2, hk.kept, hk.tagk, hn⟩, fun h1 h2 => hk.topk x h1 h2 hx⟩
theorem Cut.ry {L L1 : Live n α} {D : Fin n → Prop} (hg : Good t w L) (h : Cut L.mem L1.mem D) (hoff : ∀ b, ¬ D b → (L1.tg b ↔ L.tg b)) {x} : Ry x L L1 where
  next := h.next
  ids := h.ids
  tags b e := hoff b fun hb => by have := h.new b hb; rw [e] at this; have := hg.old b; omega
  own h1 := by
    by_cases hd : D x
    · exact h.par_on hd
    · rw [h.par_off hd]; exact h1
  kept b hb := by
    obtain ⟨h1, h2⟩ := (h.kept hg.latest).mp hb
    exact ⟨h1, h.par_off h2⟩
  tagk b hb hk := (hoff b ((h.kept hg.latest).mp hk).2).mpr hb
  tn b hb := (hoff b ((h.kept hg.latest).mp hb).2).mp
theorem SameBut.rx {x} {L L' : Live n α} (h : SameBut L L') : Rx x L L' :=
  .of (rk := fun _ => 1) (R := 0) (h.rel (E := fun _ => False)).toCore h.tk h.tn Nat.one_pos
theorem Rx.refl {x} {L : Live n α} : Rx x L L := SameBut.refl.rx

/-- Takes out the child `c`, which still has a parent: another one, or the one to be. -/
theorem climb_online {L : Live n α} {tx : Tx n α} {j : Job n α}
    (hg : Good t w L) (hser : SerOK L)
    (hpc : L.pc = .climb (.online tx j) [(j.c, L.mem.link j.c)]) (hp : par L.mem j.c ≠ none) (hl : L.marks = []) :
    ∃ L1, Reach ord L L1 ∧ L1.marks = [] ∧
      ((SameBut L L1 ∧ L1.pc = .gather tx j ∧ L1.col = true ∧ (Kept L.mem j.c → L.tg j.c)) ∨
       ∃ D q, Cut L.mem L1.mem D ∧ D j.c ∧ CutSer L L1 D j.c ∧ Latest L.mem j.c q ∧ (L1.mem.link j.c).content = .own q ∧
          L1.ser j.c = L.fresh ∧ L1.fresh = L.fresh + 1 ∧ L1.me = L.me ∧ L1.moved = L.moved ∧
          L1.pc = gathered tx j (L1.mem.link j.c) q ∧
          (∀ r, D r → par L.mem r = none → L.tg r → (par L.mem j.c = some (dest tx.node j.path) ∨ ∃ d, D d ∧ Kept L.mem d ∧ ¬ L.tg d)) ∧
          (par L.mem j.c = some (dest tx.node j.path) ∨ ¬ L.H j.c)) := by
  let why : Why n α := .online tx j
  have hld : L.marks.length = whyDepth why := by rw [hl]; rfl
  obtain ⟨L1, ls, me, r1, r2, r3, r4, hseq, hmc, hne, htop, hnews, hcolv⟩ := reach_unbundle (ord := ord) (why := why)
    (fun _ _ _ => rfl) hg hpc hp hld
  have hm := r2.mem
  have hH : ∀ a, Home L.mem (fun a => L.tag a = true) a ↔ L.H a := by
    have : (fun a => L.tag a = true) = L.tg := funext fun a => propext tag_iff
    rw [this]; exact fun _ => .rfl
  have hcolv : L1.col = (par L.mem j.c ≠ some (dest tx.node j.path) && hit L.tag me.node (ls.map Level.entry) false) := by rw [hmc]; exact hcolv
  by_cases hcol : L1.col = true
  · -- `COLLIDED`
    have hchoose : choose ord L1 = .collide := by unfold choose; rw [r4]; exact ite_eq_left hcol
    have hcol1 := hcol
    rw [hcolv] at hcol
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hcol
    have h0 : step L1.mem L1.pc (choose ord L1) = none := by rw [hchoose, r4]; cases ls <;> rfl
    have hs : step L1.mem L1.pc .fail = some (L1.mem, .gather tx j, .silent) := by rw [r4]; cases ls <;> rfl
    have hn := next_fail (by rw [r4]; nofun) h0 hs
    refine ⟨_, r1.trans (.one hn), ?_, .inl ⟨r2.trans ?_, tick_pc, ?_, fun hk => tag_iff.mp ?_⟩⟩
    · unfold tick; rw [r4]; cases ls <;> (dsimp only [why]; rw [r3, hl]; rfl)
    · unfold tick; rw [r4]; cases ls <;> exact ⟨rfl, rfl, rfl, rfl, rfl⟩
    · unfold tick; rw [r4]; cases ls <;> exact hcol1
    · rw [← hmc] at hk ⊢; exact hit_kept hseq false hne hcol.2 hk
  · -- takes out from the top down
    have hcol : L1.col = false := by simpa using hcol
    have hcol' : par L.mem j.c = some (dest tx.node j.path) ∨ ¬ L.H j.c := by
      by_cases h : par L.mem j.c = some (dest tx.node j.path)
      · exact .inl h
      · refine .inr fun h' => ?_
        obtain ⟨l0, h0⟩ : ∃ l0, ls.head? = some l0 := by
          cases ls with
          | nil => exact absurd rfl hne
          | cons l0 ls => exact ⟨l0, rfl⟩
        rw [hcolv, hit_of_home hseq ((hH _).mpr (hmc ▸ h')) false (.inr ⟨l0, h0, htop l0 h0⟩)] at hcol
        simp [h] at hcol
    have hnd := hseq.nodup
    rw [List.map_append, List.nodup_append] at hnd
    have hcls : ∀ l ∈ ls, l.node ≠ me.node := fun l hl => hnd.2.2 _ (List.mem_map_of_mem hl) _ (by simp)
    let Φ : Fin n → Nat → Prop := fun b v => (L.H b → v = L.me) ∧ v < L.fresh
    have hnum : Num Φ ls L1.news := by
      rw [hnews]
      cases ls with
      | nil => exact absurd rfl hne
      | cons l ls =>
        have hown := htop l rfl
        have h0 : L.H l.node → L.ser l.node = L.me := fun h => h.tag hown
        refine ⟨⟨h0, hser.1 _⟩, num_renumber hseq fun l' hl => ⟨fun _ => ⟨fun h => ?_, hser.1 _⟩, fun hk => ⟨fun h => absurd hk h.not_kept, hser.1 _⟩⟩⟩
        exact h0 (hseq.home_top l' (by simp [hl]) h)
    obtain ⟨L2, ds, s1, s0, s2, s3, s4, s5, s6, s7, s8, s9, s10⟩ := walk (ord := ord) (D := fun _ => False) r4 rfl hnum (hm ▸ Cut.refl)
      (fun l hl => ⟨hseq.now l hl, id⟩) hnd.1 (by rw [r3]; exact hld) trivial hcol
    have s7 : Cut L.mem L2.mem (fun b => ∃ l ∈ ds, l.node = b) := s7.congr fun b => by simp
    rcases s10 with ⟨rfl, s, s11, _⟩ | ⟨s11, _⟩
    · have s11 : L2.pc = .unbundle why [] me := s11
      have hw : L2.mem.link me.node = me.wrap := (s7.off _ fun ⟨l, h1, h2⟩ => hcls l h1 h2).trans hseq.me.1
      have hc2 : choose ord L2 = .ok := by unfold choose; rw [s11]; exact ite_eq_right (by rw [s0]; nofun)
      let pc' : Pc n α := gathered tx j ((L2.mem.set me.node (.own me.pkt)).link j.c) me.pkt
      have hs : step L2.mem L2.pc (choose ord L2) = some (L2.mem.set me.node (.own me.pkt), pc', .silent) := by
        rw [hc2, s11]; simp only [step, why]; exact ite_eq_left hw
      have hd : Pc.depth pc' = 0 := by simp only [pc', gathered]; split <;> rfl
      have hn := next_eq (by rw [s11]; nofun) hs
      have hm3 : (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').mem = L2.mem.set me.node (.own me.pkt) := tick_mem
      have hp3 : (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').pc = pc' := tick_pc
      have hrest : (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').ser = upd L2.ser me.node L2.fresh ∧
          (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').fresh = L2.fresh + 1 ∧
          (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').me = L2.me ∧
          (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').marks = [] ∧
          (tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc').moved = L2.moved := by
        rw [hc2]; unfold tick; rw [s11]
        refine ⟨rfl, rfl, rfl, ?_, rfl⟩
        show L2.marks.drop _ = []
        rw [s5, r3, hl]; exact List.drop_nil
      generalize tick L2 (choose ord L2) (L2.mem.set me.node (.own me.pkt)) pc' = L3 at hn hm3 hp3 hrest
      obtain ⟨h1, h2, h3, h4, h5⟩ := hrest
      have hcut3 : Cut L.mem L3.mem (fun b => (∃ l ∈ ds, l.node = b) ∨ b = me.node) := by rw [hm3]; exact s7.set hseq.me.2 rfl
      have hser3 : ∀ b, b ≠ me.node → L3.ser b = L2.ser b := fun b hb => by rw [h1, upd_ne _ _ hb]
      refine ⟨L3, (r1.trans s1).trans (.one hn), h4, .inr ⟨_, me.pkt, hcut3, .inr hmc.symm, ?_, hmc ▸ hseq.me.2,
        by rw [hm3, ← hmc, set_same], by rw [h1, ← hmc, upd_same, s4, r2.fresh], by rw [h2, s4, r2.fresh], by rw [h3, s2, r2.me], by rw [h5, s3, r2.moved],
        by rw [hp3, hm3], ?_, hcol'⟩⟩
      · rw [← hmc]
        refine ⟨fun b hb hb' => ?_, fun b hb hb' => ?_, fun b hb hb' => ?_⟩
        · rw [hser3 b hb', s8 b fun l h1 h2 => hb (.inl ⟨l, h1, h2⟩), r2.ser]
        · obtain ⟨l, h1, rfl⟩ := hb.resolve_right hb'; rw [hser3 _ hb']; exact (s9 l h1).2
        · obtain ⟨l, h1, rfl⟩ := hb.resolve_right hb'; rw [hser3 _ hb']; exact (s9 l h1).1
      · intro r hr hrp hrt
        by_cases hpx : par L.mem j.c = some (dest tx.node j.path)
        · exact .inl hpx
        · right
          have hrl : ∃ l ∈ ds, l.node = r := hr.resolve_right fun e => hp (by rw [← hmc, ← e]; exact hrp)
          obtain ⟨l, h1, rfl⟩ := hrl
          have hhd := hseq.top_only l h1 hrp
          have h2 : hit L.tag me.node (ds.map Level.entry) false = false := by rw [hcolv] at hcol; simpa [hpx] using hcol
          obtain ⟨l', h3, h4, h5⟩ := hit_gap hseq false h2 (.inr ⟨l, hhd, tag_iff.mpr hrt⟩)
          refine ⟨l'.node, ?_, h4, fun e => by rw [tag_iff.mpr e] at h5; cases h5⟩
          rcases List.mem_append.mp h3 with h3 | h3
          · exact .inl ⟨l', List.mem_of_mem_tail h3, rfl⟩
          · simp at h3; subst h3; exact .inr rfl
    · exact absurd trivial s11

/-- Bundles the child, which has its own packet. -/
theorem enter_online {tx : Tx n α} {j : Job n α} (act : Acts ord rk t w j.c) {L : Live n α} {q}
    (hg : Good t w L) (hs : SerOK L) (hmk : L.marks = []) (hpc : L.pc = .enter tx (.online j) j.c (L.mem.link j.c))
    (hq : (L.mem.link j.c).content = .own q) (hm : q.missing = true) :
    ∃ Le L1 : Live n α, Reach ord L L1 ∧ (Le.mem = L.mem.set j.c (.own q) ∨ (Le.mem = L.mem ∧ L.tg j.c)) ∧ Le.ser = upd L.ser j.c L.me ∧ Le.me = L.me ∧
      Le.mu ≤ L.mu ∧ L1.marks = [] ∧ Good t w L1 ∧ SerOK L1 ∧ (∀ x, rk j.c < rk x → Rx x L L1) ∧
      ((∃ q', L1.pc = .commit tx j.old j.old (.attach j (L1.mem.link j.c) q')) ∨ (L1.pc = .gather tx j ∧ L1.col = false ∧ L1.mu < Le.mu)) := by
  obtain ⟨Le, e1, e2, e3, e4, e5, e6, e7, e8⟩ := next_enter (ord := ord) hpc rfl hq hm (by rw [hmk]; rfl)
  have hge := hg.next e1
  have hse : SerOK Le := by
    refine ⟨fun a => ?_, by rw [e6, e5]; exact hs.2⟩
    rw [e4, e5]; by_cases ha : a = j.c
    · subst ha; rw [upd_same]; exact hs.2
    · rw [upd_ne _ _ ha]; exact hs.1 a
  have hqe : (Le.mem.link j.c).content = .own q := by
    rcases e3 with e3 | ⟨e3, _⟩
    · rw [e3, set_same]
    · rw [e3]; exact hq
  have htc : Le.tg j.c := by unfold Live.tg; rw [e4, upd_same, e6]
  have hS : Core rk (rk j.c) L Le ∧ Tk rk (rk j.c) L Le ∧ Tn L Le := by
    rcases e3 with e3 | ⟨e3, e3'⟩
    · have hcut : Cut L.mem Le.mem (fun b => b = j.c) := by rw [e3]; exact (Cut.refl.set (.own hq) rfl).congr fun b => by simp
      have S := hcut.rl (rk := rk) (R := rk j.c) (x := j.c) hg rfl ⟨fun b hb _ => by rw [e4, upd_ne _ _ hb], fun b hb hb' => absurd hb hb', fun b hb hb' => absurd hb hb'⟩
        ⟨fun _ _ b hb hb' => absurd hb hb', fun _ b hb hb' => absurd hb hb'⟩ (par_own hq) e6 (.inl ⟨e7, htc, .inr (par_own hq)⟩)
      obtain ⟨h1, h2⟩ := Tk.own (rk := rk) S.mono hqe hcut.off (fun b e => by unfold Live.tg; rw [e4, upd_ne _ _ e, e6]) (Nat.le_refl _)
      exact ⟨S.toCore, h1, h2⟩
    · have htg : Le.tg = L.tg := by
        funext b; unfold Live.tg; rw [e4, e6]
        by_cases hb : b = j.c
        · subst hb; rw [upd_same]; exact propext ⟨fun _ => e3', fun _ => rfl⟩
        · rw [upd_ne _ _ hb]
      exact ⟨⟨by rw [e3, htg]; exact .refl, e6, fun _ _ => by rw [htg], by omega, fun e => absurd e7 e,
        fun b q h1 _ => ⟨q, by rw [e3]; exact h1, rfl⟩⟩, .low (by rw [e3, htg]; exact .refl) (fun _ _ => ⟨by rw [e3], by rw [htg]; exact id⟩) (fun _ _ => by rw [e3]),
        fun _ _ => by rw [htg]; exact id⟩
  obtain ⟨S, T, N⟩ := hS
  obtain ⟨L2, r2, h2⟩ := act (ms := []) e2 hqe htc (by rw [e8, e7, hmk]) rfl hge hse
  rcases h2 with ⟨G, h2⟩ | h2
  · obtain ⟨L3, q3, r3, f1, f2, f3, f4, f5, f6, f8, f9, f10⟩ := h2.finish_in rfl rfl hge.old
    exact ⟨Le, L3, .head e1 (r2.trans r3), e3, e4, e6, S.mu, f4, f5, f6,
      fun x hx => .of (S.trans hg.old f8.toCore (Nat.le_refl _)) (T.trans S f9 (Nat.le_refl _)) (N.trans (f10 trivial) f9) hx, .inl ⟨q3, f1⟩⟩
  · exact ⟨Le, L2, .head e1 r2, e3, e4, e6, S.mu, h2.marks, h2.good, h2.ser,
      fun x hx => .of (S.trans hg.old h2.core (Nat.le_refl _)) (T.trans S h2.tk (Nat.le_refl _)) (N.trans (h2.tn trivial) h2.tk) hx, .inr ⟨h2.pc, h2.col, h2.less⟩⟩

/-! ## `gather`, one time after another -/

theorem next_gather {L : Live n α} {tx : Tx n α} {j : Job n α} {pc'} (hpc : L.pc = .gather tx j) (hmk : L.marks = [])
    (hs : step L.mem (.gather tx j) (choose ord L) = some (L.mem, pc', .silent)) :
    ∃ L1, next ord L = some (L1, .silent) ∧ L1.pc = pc' ∧ SameBut L L1 ∧ L1.marks = [] := by
  refine ⟨_, next_eq (by rw [hpc]; nofun) (by rw [hpc]; exact hs), tick_pc, ?_, ?_⟩
  · unfold tick; rw [hpc]; exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  · unfold tick; rw [hpc]; show L.marks.drop _ = []; rw [hmk]; exact List.drop_nil

/-- How `gather` can end. -/
def Goes (ord : Fin n → List (Fin n)) (tx : Tx n α) (j : Job n α) (L1 : Live n α) : Prop :=
  (∃ q, L1.pc = .commit tx j.old j.old (.attach j (L1.mem.link j.c) q)) ∨
  (L1.pc = .gather tx j ∧ ∃ L2, next ord L1 = some (L2, .silent) ∧ SameBut L1 L2 ∧ L2.marks = [] ∧
    ((L2.pc = edit tx j.old j.new j.ops ∧
        ((∃ s, j.old.slot j.path j.c = .pkt s) ∨ (Kept L1.mem j.c → L1.tg j.c))) ∨
     (L2.pc = .idle ∧ (L1.mem.link j.c).content = .ref (dest tx.node j.path) none ∧ ∀ s, j.old.slot j.path j.c ≠ .pkt s)))

theorem step_gather {m : Mem n α} {tx : Tx n α} {j : Job n α} (h : ∀ s, j.old.slot j.path j.c ≠ .pkt s) :
    step m (.gather tx j) .ok = match (m.link j.c).content with
      | .own q => some (m, gathered tx j (m.link j.c) q, .silent)
      | .ref p keep => if p = dest tx.node j.path then
            match keep with
            | some q => some (m, if q.missing then .climb (.online tx j) [(j.c, m.link j.c)] else gathered tx j (m.link j.c) q, .silent)
            | none => some (m, .idle, .silent)
          else some (m, .climb (.online tx j) [(j.c, m.link j.c)], .silent) := by
  simp only [step]
  cases e : j.old.slot j.path j.c with
  | pkt s => exact absurd e (h s)
  | no | null => cases e' : (m.link j.c).content <;> rfl

/-- For a thread alone, `gather` ends.  With `Z`, it says something about the root `x`, too. -/
theorem gather_all {tx : Tx n α} {j : Job n α} {x : Fin n} (act : Acts ord rk t w j.c) {L0 : Live n α} (ho0 : ∀ a, (L0.mem.link a).id < L0.mem.next)
    (hx : Z → rk j.c < rk x)
    (hd : Z → ∀ L, Reach ord L0 L → Rx x L0 L → L.pc = .gather tx j → L.mem.link x = L0.mem.link x → par L.mem x = none →
      (∃ q, (L.mem.link j.c).content = .ref (dest tx.node j.path) (some q)) → (∀ s, j.old.slot j.path j.c ≠ .pkt s) → Kept L.mem j.c ∧ ¬ L.tg j.c) :
    ∀ (N : Nat) {L : Live n α}, L.mu ≤ N → Reach ord L0 L → (Z → Rx x L0 L) → Good t w L → SerOK L → L.marks = [] → L.pc = .gather tx j →
      (L.col = true → Kept L.mem j.c → L.tg j.c) →
      ∃ L1, Reach ord L0 L1 ∧ (Z → Rx x L0 L1) ∧ Good t w L1 ∧ SerOK L1 ∧ L1.marks = [] ∧ Goes ord tx j L1 := by
  intro N
  induction N using Nat.strongRecOn with
  | ind N IH =>
  intro L hN hr hR hg hs hmk hpc hcol
  -- leaves the slot null
  have nul : ∀ {L : Live n α}, Reach ord L0 L → (Z → Rx x L0 L) → Good t w L → SerOK L → L.marks = [] → L.pc = .gather tx j →
      L.col = true → (Kept L.mem j.c → L.tg j.c) →
      ∃ L1, Reach ord L0 L1 ∧ (Z → Rx x L0 L1) ∧ Good t w L1 ∧ SerOK L1 ∧ L1.marks = [] ∧ Goes ord tx j L1 := by
    intro L hr hR hg hs hmk hpc h hcol
    have hc : choose ord L = .collide := by unfold choose; rw [hpc]; exact ite_eq_left h
    obtain ⟨L1, h1, h2, h3, h4⟩ := next_gather (ord := ord) hpc hmk (by rw [hc]; rfl)
    exact ⟨L, hr, hR, hg, hs, hmk, .inr ⟨hpc, L1, h1, h3, h4, .inl ⟨h2, .inr hcol⟩⟩⟩
  by_cases hch : L.col = true
  · exact nul hr hR hg hs hmk hpc hch (hcol hch)
  have hc : choose ord L = .ok := by unfold choose; rw [hpc]; exact ite_eq_right hch
  by_cases hsl : ∃ s, j.old.slot j.path j.c = .pkt s
  · obtain ⟨s, hsl⟩ := hsl
    obtain ⟨L1, h1, h2, h3, h4⟩ := next_gather (ord := ord) hpc hmk (pc' := edit tx j.old j.new j.ops) (by rw [hc]; simp only [step]; rw [hsl])
    exact ⟨L, hr, hR, hg, hs, hmk, .inr ⟨hpc, L1, h1, h3, h4, .inl ⟨h2, .inl ⟨s, hsl⟩⟩⟩⟩
  have hsl : ∀ s, j.old.slot j.path j.c ≠ .pkt s := fun s e => hsl ⟨s, e⟩
  have hst := step_gather (m := L.mem) (tx := tx) hsl
  -- after the entry of `bundle()`
  have ent : ∀ {La : Live n α} {q}, Reach ord L La → Good t w La → SerOK La → La.marks = [] → La.pc = .enter tx (.online j) j.c (La.mem.link j.c) →
      (La.mem.link j.c).content = .own q → q.missing = true → (Z → Rx x L0 La) →
      (∀ Le : Live n α, (Le.mem = La.mem.set j.c (.own q) ∨ (Le.mem = La.mem ∧ La.tg j.c)) → Le.ser = upd La.ser j.c La.me → Le.me = La.me → Le.mu ≤ La.mu → Le.mu ≤ L.mu) →
      ∃ L1, Reach ord L0 L1 ∧ (Z → Rx x L0 L1) ∧ Good t w L1 ∧ SerOK L1 ∧ L1.marks = [] ∧ Goes ord tx j L1 := by
    intro La q r1 g1 s1 m1 p1 c1 hq hR1 hmu
    obtain ⟨Le, L1, r2, a1, a2, a3, a4, a5, a6, a7, a8, a9⟩ := enter_online act g1 s1 m1 p1 c1 hq
    have hRz : Z → Rx x L0 L1 := fun z => (hR1 z).trans ho0 (a8 x (hx z))
    have hr1 := (hr.trans r1).trans r2
    rcases a9 with ⟨q', a9⟩ | ⟨a9, a10, a11⟩
    · exact ⟨L1, hr1, hRz, a6, a7, a5, .inl ⟨q', a9⟩⟩
    · have := hmu Le a1 a2 a3 a4
      exact IH L1.mu (by omega) (Nat.le_refl _) hr1 hRz a6 a7 a5 a9 fun e => by rw [a10] at e; cases e
  -- the child has its own packet, or the one there is complete
  have got : ∀ {q}, (q.missing = true → (L.mem.link j.c).content = .own q) → step L.mem (.gather tx j) (choose ord L) = some (L.mem, gathered tx j (L.mem.link j.c) q, .silent) →
      ∃ L1, Reach ord L0 L1 ∧ (Z → Rx x L0 L1) ∧ Good t w L1 ∧ SerOK L1 ∧ L1.marks = [] ∧ Goes ord tx j L1 := by
    intro q hq h
    obtain ⟨L1, h1, h2, h3, h4⟩ := next_gather (ord := ord) hpc hmk h
    have hR1 : Z → Rx x L0 L1 := fun z => (hR z).trans ho0 h3.rx
    rw [← h3.mem] at h2
    cases hqm : q.missing with
    | true =>
      simp only [gathered, hqm, ite_true] at h2
      refine ent (.one h1) (hg.next h1) (h3.serOK hs) h4 h2 (by rw [h3.mem]; exact hq hqm) hqm hR1 fun Le _ _ _ e => Nat.le_trans e (Nat.le_of_eq ?_)
      unfold Live.mu; rw [h3.mem, h3.tg]
    | false =>
      simp only [gathered, hqm, Bool.false_eq_true, ite_false] at h2
      exact ⟨L1, hr.trans (.one h1), hR1, hg.next h1, h3.serOK hs, h4, .inl ⟨q, h2⟩⟩
  -- where it is taken out
  have detach : par L.mem j.c ≠ none → (par L.mem j.c = some (dest tx.node j.path) → ∃ q, (L.mem.link j.c).content = .ref (dest tx.node j.path) (some q)) →
      step L.mem (.gather tx j) (choose ord L) = some (L.mem, .climb (.online tx j) [(j.c, L.mem.link j.c)], .silent) →
      ∃ L1, Reach ord L0 L1 ∧ (Z → Rx x L0 L1) ∧ Good t w L1 ∧ SerOK L1 ∧ L1.marks = [] ∧ Goes ord tx j L1 := by
    intro hp hpd h
    obtain ⟨L1, h1, h2, h3, h4⟩ := next_gather (ord := ord) hpc hmk h
    have hg1 := hg.next h1
    obtain ⟨L2, r2, m2, h5⟩ := climb_online (ord := ord) hg1 (h3.serOK hs) (by rw [h2, h3.mem]) (by rw [h3.mem]; exact hp) h4
    have hr2 : Reach ord L L2 := .head h1 r2
    have hg2 := hg.reach hr2
    rcases h5 with ⟨b1, b2, b3, b4⟩ | ⟨D, q, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, _⟩
    · have hsb := h3.trans b1
      exact nul (hr.trans hr2) (fun z => (hR z).trans ho0 hsb.rx) hg2 (hsb.serOK hs) m2 b2 b3 fun hk => by
        rw [b1.mem] at hk; rw [b1.tg]; exact b4 hk
    · rw [h3.mem] at b1 b4 b11; rw [h3.fresh] at b6 b7; rw [h3.me] at b8; rw [h3.tg] at b11
      have b3 := h3.cutSer b3
      have hoff : ∀ b, ¬ D b → (L2.tg b ↔ L.tg b) := fun b hb => by
        unfold Live.tg; rw [b3.off b hb fun e => hb (e ▸ b2), b8]
      have hs2 : SerOK L2 := by
        refine ⟨fun b => ?_, by rw [b7, b8]; exact Nat.lt_succ_of_lt hs.2⟩
        rw [b7]
        by_cases hb : b = j.c
        · subst hb; rw [b6]; exact Nat.lt_succ_self _
        · by_cases hd : D b
          · exact Nat.lt_succ_of_lt (b3.old b hd hb)
          · rw [b3.off b hd hb]; exact Nat.lt_succ_of_lt (hs.1 b)
      have hnt : ¬ L2.tg j.c := fun e => by unfold Live.tg at e; rw [b6, b8] at e; have := hs.2; omega
      have hR2 : Z → Rx x L0 L2 := fun z => (hR z).step ho0 (b1.ry hg hoff) fun e1 e2 e3 => by
        by_cases hdx : D x
        · refine .inr ?_
          have fin : ∀ d, D d → Kept L.mem d → ¬ L.tg d → ∃ d, Kept L.mem d ∧ ¬ L.tg d ∧ ¬ Kept L2.mem d :=
            fun d c1 c2 c3 => ⟨d, c2, c3, fun h => ((b1.kept hg.latest).mp h).2 c1⟩
          rcases b11 x hdx e2 e3 with h6 | ⟨d, c1, c2, c3⟩
          · obtain ⟨c2, c3⟩ := hd z L hr (hR z) hpc e1 e2 (hpd h6) hsl
            exact fin _ b2 c2 c3
          · exact fin d c1 c2 c3
        · exact .inl (b1.off x hdx)
      cases hqm : q.missing with
      | false =>
        simp only [gathered, hqm, Bool.false_eq_true, ite_false] at b10
        exact ⟨L2, hr.trans hr2, hR2, hg2, hs2, m2, .inl ⟨q, b10⟩⟩
      | true =>
        simp only [gathered, hqm, ite_true] at b10
        refine ent hr2 hg2 hs2 m2 b10 b5 hqm hR2 fun Le e3 e4 e5 _ => ?_
        have e3 := e3.resolve_right fun h => hnt h.2
        have hcut : Cut L.mem Le.mem D := by
          rw [e3]; exact (b1.set b4 rfl).congr fun b => ⟨fun h => h.elim id fun e => by subst e; exact b2, .inl⟩
        refine (hcut.mono (tg := L.tg) (tg1 := Le.tg) hg.latest (fun b hb hh => ?_) fun b hb hb' => ?_).mu
        · unfold Live.tg; rw [e4, e5]
          by_cases e : b = j.c
          · subst e; rw [upd_same]
          · rw [upd_ne _ _ e, b8]; exact b3.home b hb e hh
        · unfold Live.tg; have hbc : b ≠ j.c := fun e => hb (by rw [e]; exact b2)
          rw [e4, e5, upd_ne _ _ hbc]; exact (hoff b hb).mpr hb'
  rw [← hc] at hst
  cases hcc : (L.mem.link j.c).content with
  | own q => rw [hcc] at hst; exact got (fun _ => hcc) hst
  | ref p keep =>
    have hp : par L.mem j.c = some p := par_ref hcc
    rw [hcc] at hst
    by_cases hpd : p = dest tx.node j.path
    · have hst := hst.trans (ite_eq_left hpd)
      cases keep with
      | none =>
        obtain ⟨L1, h1, h2, h3, h4⟩ := next_gather (ord := ord) hpc hmk hst
        exact ⟨L, hr, hR, hg, hs, hmk, .inr ⟨hpc, L1, h1, h3, h4, .inr ⟨h2, by rw [hcc, hpd], hsl⟩⟩⟩
      | some q =>
        cases hqm : q.missing with
        | true =>
          simp only [hqm, ite_true] at hst
          exact detach (by rw [hp]; nofun) (fun _ => ⟨q, by rw [hcc, hpd]⟩) hst
        | false =>
          simp only [hqm, Bool.false_eq_true, ite_false] at hst
          exact got (fun e => by rw [hqm] at e; cases e) hst
    · have hst := hst.trans (ite_eq_right hpd)
      exact detach (by rw [hp]; nofun) (fun e => by rw [hp] at e; exact absurd (Option.some.inj e) hpd) hst
end KameLive
