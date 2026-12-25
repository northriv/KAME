import KameLive.Climb
/-!
Proof (4): the steps up to the end of the walk up, and those that take out from the top down.  No need to read this;
Lean checks it.
-/
set_option linter.unusedSectionVars false
namespace KameLive
open KameDag

variable {n k : Nat} {α : Type} [DecidableEq α] {ord : Fin n → List (Fin n)}

/-- The number of `bundle()`s in progress during the walk. -/
def whyDepth (why : Why n α) : Nat := Pc.depth (.climb why [])
theorem depth_climb {why : Why n α} {path} : Pc.depth (.climb why path) = whyDepth why := by cases why <;> rfl
theorem depth_check {why : Why n α} {up es todo} : Pc.depth (.check why up es todo) = whyDepth why := by cases why <;> rfl
theorem depth_unbundle {why : Why n α} {es me} : Pc.depth (.unbundle why es me) = whyDepth why := by cases why <;> rfl

/-- Linked from `p` downwards by the present wrappers. -/
def Down (m : Mem n α) : Fin n → List (Fin n × Wrap n α) → Prop
  | _, [] => True
  | p, (a, w) :: rest => w = m.link a ∧ par m a = some p ∧ Down m a rest

theorem step_climb_own {m : Mem n α} {why : Why n α} {a i p keep rest q} (e : (m.link p).content = .own q) :
    step m (.climb why ((a, ⟨i, .ref p keep⟩) :: rest)) .ok =
      some (m, .check why ⟨p, m.link p, q⟩ [] ((a, ⟨i, .ref p keep⟩) :: rest), .silent) := by
  simp only [step]; rw [e]
theorem step_climb_ref {m : Mem n α} {why : Why n α} {a i p keep rest p' keep'} (e : (m.link p).content = .ref p' keep') :
    step m (.climb why ((a, ⟨i, .ref p keep⟩) :: rest)) .ok =
      some (m, .climb why ((p, m.link p) :: (a, ⟨i, .ref p keep⟩) :: rest), .silent) := by
  simp only [step]; rw [e]

section
variable {L : Live n α} {why : Why n α}

/-- Goes up to the node that has its own packet. -/
theorem reach_top : ∀ {d a rest} {L : Live n α}, Depth L.mem a d → L.pc = .climb why ((a, L.mem.link a) :: rest) →
    par L.mem a ≠ none → Down L.mem a rest → L.marks.length = whyDepth why → ∃ L1 l todo, Reach ord L L1 ∧ SameBut L L1 ∧
      L1.marks = L.marks ∧ L1.pc = .check why l [] todo ∧ Now L.mem l ∧ par L.mem l.node = none ∧ Down L.mem l.node todo ∧
      todo ≠ [] ∧ todo.getLast? = ((a, L.mem.link a) :: rest).getLast? := by
  intro d
  induction d with
  | zero => intro a rest L hd _ h; cases hd with | own hd => exact absurd (par_own hd) h
  | succ d ih =>
    intro a rest L hd hpc hp hdn hl
    cases hd with
    | @up _ p keep _ h1 h2 =>
      have hc : choose ord L = .ok := by unfold choose; rw [hpc]
      obtain ⟨i, hw⟩ : ∃ i, L.mem.link a = ⟨i, .ref p keep⟩ := ⟨(L.mem.link a).id, by rw [← h1]⟩
      cases e : (L.mem.link p).content with
      | own q =>
        have hs : step L.mem L.pc (choose ord L) =
            some (L.mem, .check why ⟨p, L.mem.link p, q⟩ [] ((a, L.mem.link a) :: rest), .silent) := by
          rw [hc, hpc, hw]; exact step_climb_own e
        refine ⟨_, ⟨p, L.mem.link p, q⟩, (a, L.mem.link a) :: rest, .one (next_eq (by rw [hpc]; nofun) hs), ?_⟩
        rw [hc]; unfold tick; rw [hpc]; dsimp only
        exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, by rw [depth_check]; exact drop_same hl, rfl, ⟨rfl, .own e⟩, par_own e,
          ⟨rfl, par_ref h1, hdn⟩, by simp, rfl⟩
      | ref p' keep' =>
        have hs : step L.mem L.pc (choose ord L) =
            some (L.mem, .climb why ((p, L.mem.link p) :: (a, L.mem.link a) :: rest), .silent) := by
          rw [hc, hpc, hw]; exact step_climb_ref e
        have hn := next_eq (ord := ord) (by rw [hpc]; nofun) hs
        generalize hL1 : tick L (choose ord L) L.mem (.climb why ((p, L.mem.link p) :: (a, L.mem.link a) :: rest)) = L1 at hn
        have h3 : SameBut L L1 ∧ L1.marks = L.marks ∧ L1.pc = .climb why ((p, L.mem.link p) :: (a, L.mem.link a) :: rest) := by
          subst hL1; rw [hc]; unfold tick; rw [hpc]; dsimp only
          exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, by rw [depth_climb]; exact drop_same hl, rfl⟩
        obtain ⟨h4, h5, h6⟩ := h3
        rw [← h4.mem] at h2 h6 hdn
        obtain ⟨L2, l, todo, r1, r2, r3, r4, r5, r6, r7, r8, r9⟩ := ih (rest := (a, L1.mem.link a) :: rest) h2 h6
          (by rw [h4.mem, par_ref e]; nofun) ⟨rfl, by rw [h4.mem]; exact par_ref h1, hdn⟩ (by rw [h5]; exact hl)
        rw [h4.mem] at r5 r6 r7 r9
        exact ⟨L2, l, todo, .head hn r1, h4.trans r2, r3.trans h5, r4, r5, r6, r7, r8, by rw [r9]; simp⟩

/-- The step that checks the level just below. -/
theorem step_check {m : Mem n α} {up : Level n α} {es a rest q} (h1 : Now m up) (h2 : par m a = some up.node)
    (h3 : Latest m a q) : step m (.check why up es ((a, m.link a) :: rest)) .ok =
      if rest ≠ [] then some (m, .check why ⟨a, m.link a, q⟩ (es ++ [up.entry]) rest, .silent)
      else some (m, (arrive why (es ++ [up.entry]) ⟨a, m.link a, q⟩).1, (arrive why (es ++ [up.entry]) ⟨a, m.link a, q⟩).2) := by
  obtain ⟨keep, h4⟩ := ref_of_par h2
  simp only [step, ite_true]
  rcases h3.of_ref h4 h1.2 with h5 | ⟨h5, h6⟩
  · rw [h5]; rfl
  · subst h6; rw [h4]
    rcases slot_cases (up.pkt.sub a) with h | h | ⟨s, h⟩
    · rw [h]; rfl
    · rw [h]; rfl
    · exact absurd h (h5 s)

/-- Checks down to just before the last level. -/
theorem reach_last {t : Fin k} {w : World n α} : ∀ {todo} {up : Level n α} {ls} {L : Live n α}, Good t w L →
    L.pc = .check why up (ls.map Level.entry) todo →
    Seq L.mem ls up → Down L.mem up.node todo → todo ≠ [] → L.marks.length = whyDepth why →
    ∃ L1 up' ls' a, Reach ord L L1 ∧ SameBut L L1 ∧ L1.marks = L.marks ∧
      L1.pc = .check why up' (ls'.map Level.entry) [(a, L.mem.link a)] ∧ Seq L.mem ls' up' ∧ par L.mem a = some up'.node ∧
      todo.getLast? = some (a, L.mem.link a) ∧ (ls' ++ [up']).head? = (ls ++ [up]).head? := by
  intro todo
  induction todo with
  | nil => intro _ _ _ _ _ _ _ h; exact absurd rfl h
  | cons x rest ih =>
    obtain ⟨a, wa⟩ := x
    intro up ls L hg hpc hseq hdn _ hl
    obtain ⟨rfl, h1, h2⟩ := hdn
    by_cases hr : rest = []
    · subst hr; exact ⟨L, up, ls, a, .refl, .refl, rfl, hpc, hseq, h1, rfl, rfl⟩
    · obtain ⟨q, hq⟩ := hg.latest a
      have hc : choose ord L = .ok := by unfold choose; rw [hpc]
      have hs : step L.mem L.pc (choose ord L) =
          some (L.mem, .check why ⟨a, L.mem.link a, q⟩ (ls.map Level.entry ++ [up.entry]) rest, .silent) := by
        rw [hc, hpc, step_check hseq.me h1 hq, ite_eq_left hr]
      have hn := next_eq (ord := ord) (by rw [hpc]; nofun) hs
      generalize hL1 : tick L (choose ord L) L.mem (.check why ⟨a, L.mem.link a, q⟩ (ls.map Level.entry ++ [up.entry]) rest) = L1 at hn
      have h3 : SameBut L L1 ∧ L1.marks = L.marks ∧
          L1.pc = .check why ⟨a, L.mem.link a, q⟩ ((ls ++ [up]).map Level.entry) rest := by
        subst hL1; rw [hc]; unfold tick; rw [hpc]; dsimp only
        exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, by rw [depth_check]; exact drop_same hl, by simp⟩
      obtain ⟨h4, h5, h6⟩ := h3
      have hseq' : Seq L.mem (ls ++ [up]) ⟨a, L.mem.link a, q⟩ := hseq.snoc ⟨rfl, hq⟩ h1
      have hg1 := hg.next hn
      rw [← h4.mem] at h6 hseq' h2
      obtain ⟨L2, up', ls', a', r1, r2, r3, r4, r5, r6, r7, r8⟩ := ih hg1 h6 hseq' h2 hr (by rw [h5]; exact hl)
      rw [h4.mem] at r4 r5 r6 r7
      refine ⟨L2, up', ls', a', .head hn r1, h4.trans r2, r3.trans h5, r4, r5, r6, ?_, r8.trans ?_⟩
      · cases rest with
        | nil => exact absurd rfl hr
        | cons y rest => rw [← r7]; rfl
      · cases ls <;> rfl

/-- The new serials for the nodes taken out. -/
def newsOf (ser : Fin n → Nat) : List (Level n α) → List Nat
  | [] => []
  | l :: ls => ser l.node :: renumber ser (ser l.node) ((l :: ls).map Level.entry)

/-- To the end of the walk, where the taking out begins. -/
theorem reach_unbundle {t : Fin k} {w : World n α} {c : Fin n}
    (hw : ∀ es q, Latest L.mem c q → arrive why es ⟨c, L.mem.link c, q⟩ = (.unbundle why es ⟨c, L.mem.link c, q⟩, .silent))
    (hg : Good t w L) (hpc : L.pc = .climb why [(c, L.mem.link c)]) (hp : par L.mem c ≠ none)
    (hl : L.marks.length = whyDepth why) :
    ∃ L1 ls me, Reach ord L L1 ∧ SameBut L L1 ∧ L1.marks = L.marks ∧ L1.pc = .unbundle why (ls.map Level.entry) me ∧
      Seq L.mem ls me ∧ me.node = c ∧ ls ≠ [] ∧ (∀ l0, ls.head? = some l0 → par L.mem l0.node = none) ∧
      L1.news = newsOf L.ser ls ∧ L1.col = collided L why (ls.map Level.entry) := by
  obtain ⟨q, hq⟩ := hg.latest c
  obtain ⟨d, hd⟩ := hq.depth
  obtain ⟨L1, l, todo, r1, r2, r3, r4, r5, r6, r7, r8, r9⟩ := reach_top (ord := ord) hd hpc hp trivial hl
  have hg1 := hg.reach r1
  rw [← r2.mem] at r5 r7
  obtain ⟨L2, up, ls, a, s1, s2, s3, s4, s5, s6, s7, s8⟩ := reach_last (ord := ord) (ls := []) hg1 r4 r5 r7 r8 (by rw [r3]; exact hl)
  rw [r2.mem] at s4 s5 s6 s7
  have ha : a = c := by rw [r9] at s7; simp at s7; exact s7.1.symm
  subst ha
  have hg2 := hg1.reach s1
  have hsb := r2.trans s2
  have hc : choose ord L2 = .ok := by unfold choose; rw [s4]
  rw [← hsb.mem] at s4 s5 s6 hq
  have hs : step L2.mem L2.pc (choose ord L2) =
      some (L2.mem, .unbundle why (ls.map Level.entry ++ [up.entry]) ⟨a, L2.mem.link a, q⟩, .silent) := by
    rw [hc, s4, step_check s5.me s6 hq, ite_eq_right (by simp), hsb.mem, hw _ _ (hsb.mem ▸ hq)]
  have hn := next_eq (ord := ord) (by rw [s4]; nofun) hs
  generalize hL3 : tick L2 (choose ord L2) L2.mem (.unbundle why (ls.map Level.entry ++ [up.entry]) ⟨a, L2.mem.link a, q⟩) = L3 at hn
  have h3 : SameBut L2 L3 ∧ L3.marks = L2.marks ∧
      L3.pc = .unbundle why ((ls ++ [up]).map Level.entry) ⟨a, L2.mem.link a, q⟩ ∧ L3.news = newsOf L2.ser (ls ++ [up]) ∧
      L3.col = collided L2 why ((ls ++ [up]).map Level.entry) := by
    subst hL3; rw [hc]; unfold tick; rw [s4]; dsimp only
    have : L2.marks.drop (L2.marks.length - Pc.depth (.unbundle why (ls.map Level.entry ++ [up.entry]) ⟨a, L2.mem.link a, q⟩)) = L2.marks := by
      rw [depth_unbundle]; exact drop_same (by rw [s3, r3]; exact hl)
    cases ls with
    | nil => exact ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, this, rfl, rfl, rfl⟩
    | cons l0 ls =>
      refine ⟨⟨rfl, rfl, rfl, rfl, rfl⟩, this, by simp, ?_, by simp only [List.map_append]; rfl⟩
      show _ = newsOf _ (l0 :: (ls ++ [up]))
      simp only [newsOf, List.map_cons, List.map_append, List.map_nil]; rfl
  obtain ⟨h4, h5, h6, h7, h8⟩ := h3
  refine ⟨L3, ls ++ [up], _, (r1.trans s1).trans (.one hn), hsb.trans h4, h5.trans (s3.trans r3), h6, ?_, rfl, by simp, ?_, ?_, ?_⟩
  · rw [← hsb.mem]; exact s5.snoc ⟨rfl, hq⟩ s6
  · intro l0 h0; rw [s8] at h0; simp at h0; subst h0; exact r6
  · rw [h7, hsb.ser]
  · rw [h8, hsb.collided]

end
end KameLive
