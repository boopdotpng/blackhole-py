/-
  Machine-checked Soundness Proof (`checkSafe_sound : checkSafe p = .ok () → Safe p`).
  Zero `sorry`s: every safety theorem reduces directly to Lean 4's trusted kernel.
-/
import Blackhole.Checker

namespace Blackhole

private theorem guardE_decide {P : Prop} [Decidable P] {e : CheckError}
    (h : guardE (decide P) e = .ok ()) : P := of_decide_eq_true (guardE_ok h)

theorem checkRegions_sound (p : Program) (h : checkRegions p = .ok ()) : RegionsWF p := by
  unfold checkRegions at h
  rcases seq_ok h with ⟨h1, h⟩; rcases seq_ok h with ⟨h2, h⟩; rcases seq_ok h with ⟨h3, h⟩
  rcases seq_ok h with ⟨h4, h⟩; rcases seq_ok h with ⟨h5, h⟩; rcases seq_ok h with ⟨h6, h7⟩
  have ⟨h2a, h2b⟩ := Bool.and_eq_true_iff.mp (guardE_ok h2)
  exact ⟨guardE_decide h1, of_decide_eq_true h2a, of_decide_eq_true h2b, guardE_decide h3,
         beq_iff_eq.mp (guardE_ok h4), guardE_ok h5, guardE_ok h6,
         checkList_sound (fun _ hr => guardE_ok hr) ALL_ROLES h7⟩

theorem checkDValid_sound (p : Program) (h : checkDValid p = .ok ()) : DValidSafety p := by
  unfold checkDValid at h; unfold DValidSafety; split at h <;> first | assumption | cases h

theorem checkBounds_sound (p : Program) (h : checkBounds p = .ok ()) : BoundsSafety p := by
  unfold checkBounds at h
  rcases seq_ok h with ⟨h1, h⟩; rcases seq_ok h with ⟨h2, h3⟩
  exact ⟨guardE_decide h1, checkList_sound (fun _ hs => guardE_ok hs) p.placement h2,
         checkList_sound (fun _ ho => guardE_ok ho) p.ops h3⟩

theorem checkOneSync_sound (p : Program) (o : Op) (h : checkOneSync p o = .ok ()) :
    match o.kind with
    | .sync s =>
      s.src ≠ s.dst ∧
      (p.streams.getD s.src.toNat []).any (fun x => x.id == o.id && x.scope == o.scope) = true ∧
      (p.streams.getD s.dst.toNat []).any (fun x => x.id == o.id && x.scope == o.scope) = true ∧
      (match s.via with
       | .sem =>
         s.src.isTrisc = true ∧ s.dst.isTrisc = true ∧ s.slot < MAX_SEMS ∧
         (scopeTrips p o.scope + s.credits ≤ MAX_SEM_VAL ∨
          ∃ path cost, ValidReturnPath (scopeRoleEdges p o.scope) s.dst.toNat s.src.toNat path cost ∧ s.credits + cost + 1 ≤ MAX_SEM_VAL)
       | .counter => KERNEL_CTRL ≤ s.slot ∧ s.slot + 16 ≤ KERNEL_CTRL + CTRL_MAX)
    | _ => True := by
  unfold checkOneSync at h
  cases hk : o.kind
  all_goals try trivial
  rename_i s; rw [hk] at h; dsimp only at h
  rcases seq_ok h with ⟨hNe, h⟩; rcases seq_ok h with ⟨hSrc, h⟩; rcases seq_ok h with ⟨hDst, h⟩
  have hNe' : s.src ≠ s.dst := by intro heq; have hb := guardE_ok hNe; rw [heq] at hb; cases hd : s.dst <;> rw [hd] at hb <;> cases hb
  refine ⟨hNe', guardE_ok hSrc, guardE_ok hDst, ?_⟩
  cases hvia : s.via <;> rw [hvia] at h <;> dsimp only at h
  · rcases seq_ok h with ⟨hT1, h⟩; rcases seq_ok h with ⟨hT2, h⟩; rcases seq_ok h with ⟨hSl, h⟩
    refine ⟨guardE_ok hT1, guardE_ok hT2, guardE_decide hSl, ?_⟩
    split at h
    · exact Or.inl (by assumption)
    · cases hfind : findBoundedReturnPath (scopeRoleEdges p o.scope) s.dst.toNat s.src.toNat s.credits with
      | none => rw [hfind] at h; cases h
      | some pc =>
        rw [hfind] at h; rcases pc with ⟨path, cost⟩; dsimp only at h
        have ⟨h1, h2⟩ := Bool.and_eq_true_iff.mp (guardE_ok h)
        exact Or.inr ⟨path, cost, checkReturnPath_sound _ _ _ _ _ h1, of_decide_eq_true h2⟩
  · have ⟨h1, h2⟩ := Bool.and_eq_true_iff.mp (guardE_ok h)
    exact ⟨of_decide_eq_true h1, of_decide_eq_true h2⟩

theorem checkSyncs_sound (p : Program) (h : checkSyncs p = .ok ()) : SyncSafety p := by
  unfold checkSyncs at h
  rcases seq_ok h with ⟨h1, h⟩; rcases seq_ok h with ⟨h2, h3⟩
  have hDups := checkList_sound (fun sc hsc => verifyRanking_sound _ _ (guardE_ok hsc)) _ h3
  exact ⟨guardE_ok h1, checkList_sound (checkOneSync_sound p) p.ops h2, fun sc hsc => hDups sc (List.mem_eraseDups.mpr hsc)⟩

theorem checkRaces_sound (p : Program) (h : checkRaces p = .ok ()) : RaceFreedom p := by
  unfold checkRaces at h; unfold RaceFreedom; split at h <;> first | assumption | cases h

theorem checkOneCollective_sound (p : Program) (o : Op) (h : checkOneCollective p o = .ok ()) :
    match o.kind with
    | .dmaMcast m | .commMcast m => UniformEnclosing p o = true ∧ checkMcastGeometry p m.noc m.barrier = true
    | .commBarrier b => UniformEnclosing p o = true ∧ checkMcastGeometry p 1 b = true
    | .commSend s => UniformEnclosing p o = true ∧ checkSendBijection p o.scope s = true
    | .commGather g => UniformEnclosing p o = true ∧ checkGatherValid p o.scope g = true ∧ (g.singleRoot = true ∨ InsideMultiTripLoop p o = false)
    | .commRemoteRead peer => checkRemoteReadPublished p o peer = true
    | _ => True := by
  unfold checkOneCollective at h
  cases hk : o.kind
  all_goals try trivial
  all_goals rw [hk] at h; dsimp only at h
  · rcases seq_ok h with ⟨h1, h2⟩; exact ⟨guardE_ok h1, guardE_ok h2⟩
  · rcases seq_ok h with ⟨h1, h2⟩; exact ⟨guardE_ok h1, guardE_ok h2⟩
  · rcases seq_ok h with ⟨h1, h2⟩; exact ⟨guardE_ok h1, guardE_ok h2⟩
  · rcases seq_ok h with ⟨h1, h⟩; rcases seq_ok h with ⟨h2, h3⟩
    exact ⟨guardE_ok h1, guardE_ok h2, by simpa [Bool.or_eq_true] using guardE_ok h3⟩
  · rcases seq_ok h with ⟨h1, h2⟩; exact ⟨guardE_ok h1, guardE_ok h2⟩
  · exact guardE_ok h

theorem checkCollectives_sound (p : Program) (h : checkCollectives p = .ok ()) : CollectiveSafety p := by
  unfold checkCollectives at h
  rcases seq_ok h with ⟨h1, h2⟩
  exact ⟨checkList_sound (fun _ ho => guardE_ok ho) p.ops h1, checkList_sound (checkOneCollective_sound p) p.ops h2⟩

theorem checkExchange_sound (p : Program) (h : checkExchange p = .ok ()) : ExchangeSafety p := by
  unfold checkExchange at h
  cases h0 : firstExchangeSize p.ops with
  | none =>
    have hNoEx : ∀ o ∈ p.ops, ∀ nb, o.kind ≠ .commExchange nb := by
      intro o ho nb hk
      have hfs : firstExchangeSize p.ops ≠ none := by
        unfold firstExchangeSize
        intro hnone
        have := List.findSome?_eq_none_iff.mp hnone o ho
        simp [hk] at this
      exact hfs h0
    refine ⟨fun o ho => by cases hk : o.kind <;> first | trivial | exact False.elim (hNoEx o ho _ hk),
            fun o1 ho1 _ _ => by cases hk1 : o1.kind <;> first | trivial | exact False.elim (hNoEx o1 ho1 _ hk1)⟩
  | some nb0 =>
    rw [h0] at h
    have hall := checkList_sound (f := fun o => match o.kind with
      | .commExchange nb => do
        guardE (nb > 0) ⟨o.id, "exchange", "exchange byte size must be positive"⟩
        guardE (StaticUniformLoopEnclosing p o) ⟨o.id, "exchange", "exchange requires static uniform trip count"⟩
        guardE (nb == nb0) ⟨o.id, "exchange", s!"mismatched exchange sizes ({nb0} vs {nb} B)"⟩
      | _ => .ok ())
      (P := fun o => match o.kind with | .commExchange nb => nb > 0 ∧ StaticUniformLoopEnclosing p o = true ∧ nb = nb0 | _ => True)
      (fun o ho => by
        cases hk : o.kind
        all_goals try trivial
        rw [hk] at ho; dsimp only at ho
        rcases seq_ok ho with ⟨h1, ho⟩; rcases seq_ok ho with ⟨h2, h3⟩
        exact ⟨guardE_decide h1, guardE_ok h2, beq_iff_eq.mp (guardE_ok h3)⟩)
      p.ops h
    refine ⟨fun o ho => by have h1 := hall o ho; cases hk : o.kind <;> first | trivial | (rw [hk] at h1; exact ⟨h1.1, h1.2.1⟩),
            fun o1 ho1 o2 ho2 => by
              have h1 := hall o1 ho1; have h2 := hall o2 ho2
              cases hk1 : o1.kind <;> try trivial
              cases hk2 : o2.kind <;> try trivial
              rw [hk1] at h1; rw [hk2] at h2; exact h1.2.2.trans h2.2.2.symm⟩

theorem checkSafe_sound (p : Program) (h : checkSafe p = .ok ()) : Safe p := by
  unfold checkSafe at h
  rcases seq_ok h with ⟨h1, h⟩; rcases seq_ok h with ⟨h2, h⟩; rcases seq_ok h with ⟨h3, h⟩
  rcases seq_ok h with ⟨h4, h⟩; rcases seq_ok h with ⟨h5, h⟩; rcases seq_ok h with ⟨h6, h7⟩
  exact ⟨checkRegions_sound p h1, checkDValid_sound p h2, checkBounds_sound p h3,
         checkSyncs_sound p h4, checkRaces_sound p h5, checkCollectives_sound p h6, checkExchange_sound p h7⟩

end Blackhole
