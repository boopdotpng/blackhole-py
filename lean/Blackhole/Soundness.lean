/-
  Machine-checked Soundness Proof (`checkSafe_sound : checkSafe p = .ok () → Safe p`).
  Zero `sorry`s: every safety theorem is reduced directly to Lean 4's trusted kernel.
-/
import Blackhole.Checker

namespace Blackhole

-- **** 1. RegionsWF Soundness ****

theorem checkRegions_sound (p : Program) (h : checkRegions p = .ok ()) : RegionsWF p := by
  unfold checkRegions at h
  split at h <;> try cases h
  split at h <;> try cases h
  split at h <;> try cases h
  split at h <;> try cases h
  split at h <;> try cases h
  split at h <;> try cases h
  rename_i hCores hGrid hFits hStreams hUniq hOps
  simp only [beq_iff_eq] at hCores
  simp only [Bool.or_eq_true, beq_iff_eq, not_or] at hGrid
  simp only [bne_iff_ne, ne_eq, Decidable.not_not] at hStreams
  simp only [Bool.not_eq_true', Bool.not_eq_false] at hUniq hOps
  have h1 : p.cores > 0 := by omega
  have h2 : p.gridCols > 0 := by omega
  have h3 : p.gridRows > 0 := by omega
  have h4 : p.cores ≤ p.gridCols * p.gridRows := by omega
  have h7 : ∀ r ∈ ALL_ROLES, checkRegionStack [] (p.streams.getD r.toNat []) = true :=
    checkList_sound (fun r hr => by
      unfold checkOneStreamRegion at hr
      split at hr
      · assumption
      · cases hr) ALL_ROLES h
  exact ⟨h1, h2, h3, h4, hStreams, hUniq, hOps, h7⟩

-- **** 2. DValidSafety Soundness ****

theorem checkDValid_sound (p : Program) (h : checkDValid p = .ok ()) : DValidSafety p := by
  unfold checkDValid at h
  unfold DValidSafety
  split at h <;> try cases h
  assumption

-- **** 3. BoundsSafety Soundness ****

theorem checkSlotBoundsBool_sound (p : Program) (s : Slot) (h : checkSlotBoundsBool p s = true) :
    SlotInBounds p s := by
  unfold checkSlotBoundsBool at h
  unfold SlotInBounds
  cases hs : s.space
  · trivial
  · rw [hs] at h
    simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with hOut | ⟨⟨hlo, hhi⟩, hlim⟩
    · exact Or.inl hOut
    · exact Or.inr ⟨hlo, hhi, hlim⟩
  · rw [hs] at h; simpa using h
  · trivial
  · trivial

theorem checkMemRefBoundsBool_sound (p : Program) (m : MemRef) (h : checkMemRefBoundsBool p m = true) :
    MemRefInBounds p m := by
  unfold checkMemRefBoundsBool at h
  unfold MemRefInBounds
  cases hr : p.rootNbytes? m.id with
  | none => rw [hr] at h; cases h
  | some rootNb =>
    rw [hr] at h
    dsimp only at h ⊢
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    rcases h with ⟨⟨⟨⟨hf, hnb⟩, hmod⟩, hlo⟩, hhi⟩
    exact ⟨hf, hnb, hmod, hlo, hhi⟩

theorem checkScalarStoreBool_sound (p : Program) (o : Op) (h : checkScalarStoreBool p o = true) :
    ScalarStoreInBounds p o := by
  unfold checkScalarStoreBool at h
  unfold ScalarStoreInBounds
  cases hk : o.kind
  all_goals try trivial
  rename_i idx val
  rw [hk] at h
  dsimp only at h ⊢
  cases hd : o.dst with
  | nil => rw [hd] at h; cases h
  | cons d ds =>
    rw [hd] at h
    dsimp only at h ⊢
    cases hr : p.rootNbytes? d.id with
    | none => rw [hr] at h; cases h
    | some nb =>
      rw [hr] at h
      dsimp only at h ⊢
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      rcases h with ⟨⟨⟨⟨⟨hsp, hf⟩, hnb⟩, hdlo⟩, hilo⟩, hhi⟩
      have hsp' : d.space = .l1 := by cases hds : d.space <;> rw [hds] at hsp <;> first | rfl | cases hsp
      exact ⟨hsp', hf, hnb, hdlo, hilo, hhi⟩

theorem checkBounds_sound (p : Program) (h : checkBounds p = .ok ()) : BoundsSafety p := by
  unfold checkBounds at h
  dsimp only at h
  split at h
  · cases h
  · have hCtrl : computeCtrlEnd p ≤ KERNEL_CTRL + CTRL_MAX := by omega
    cases hSlot : checkList (checkOneSlot p) p.placement with
    | error e => rw [hSlot] at h; cases h
    | ok u =>
      cases u
      rw [hSlot] at h
      have hSlots : ∀ s ∈ p.placement, SlotInBounds p s :=
        checkList_sound (fun s hs => by
          unfold checkOneSlot at hs
          split at hs
          · exact checkSlotBoundsBool_sound p s (by assumption)
          · cases hs) p.placement hSlot
      have hOps : ∀ o ∈ p.ops,
          checkOpValsSound p o = true ∧
          (∀ m ∈ o.src, MemRefInBounds p m) ∧
          (∀ m ∈ o.dst, MemRefInBounds p m) ∧
          (∀ lv ∈ opLoadVals o, checkLoadValBounds p lv = true) ∧
          ScalarStoreInBounds p o :=
        checkList_sound (fun o ho => by
          unfold checkOneOpBounds at ho
          split at ho
          · rename_i hbool
            unfold checkOpBoundsBool at hbool
            simp only [Bool.and_eq_true] at hbool
            rcases hbool with ⟨⟨⟨⟨hvals, hsrc⟩, hdst⟩, hlv⟩, hstore⟩
            refine ⟨hvals, ?_, ?_, ?_, checkScalarStoreBool_sound p o hstore⟩
            · intro m hm
              exact checkMemRefBoundsBool_sound p m (List.all_eq_true.mp hsrc m hm)
            · intro m hm
              exact checkMemRefBoundsBool_sound p m (List.all_eq_true.mp hdst m hm)
            · intro lv hmem
              exact List.all_eq_true.mp hlv lv hmem
          · cases ho) p.ops h
      exact ⟨hCtrl, hSlots, hOps⟩

-- **** 4. SyncSafety Soundness ****

theorem checkOneSync_sound (p : Program) (o : Op) (h : checkOneSync p o = .ok ()) :
    match o.kind with
    | .sync s =>
      s.src ≠ s.dst ∧
      ((p.streams.getD s.src.toNat []).any (fun x => x.id == o.id && x.scope == o.scope) = true) ∧
      ((p.streams.getD s.dst.toNat []).any (fun x => x.id == o.id && x.scope == o.scope) = true) ∧
      (match s.via with
       | .sem =>
         s.src.isTrisc = true ∧ s.dst.isTrisc = true ∧ s.slot < MAX_SEMS ∧
         (scopeTrips p o.scope + s.credits ≤ MAX_SEM_VAL ∨
          ∃ path cost, ValidReturnPath (scopeRoleEdges p o.scope) s.dst.toNat s.src.toNat path cost ∧
                       s.credits + cost + 1 ≤ MAX_SEM_VAL)
       | .counter => KERNEL_CTRL ≤ s.slot ∧ s.slot + 16 ≤ KERNEL_CTRL + CTRL_MAX)
    | _ => True := by
  unfold checkOneSync at h
  cases hk : o.kind
  all_goals try trivial
  rename_i s
  rw [hk] at h
  dsimp only at h
  split at h
  · cases h
  · rename_i hne
    have hSrcDst : s.src ≠ s.dst := by
      intro heq; apply hne; rw [heq]; cases s.dst <;> rfl
    split at h
    · cases h
    · rename_i hStreams
      simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hStreams
      rcases hStreams with ⟨hHasSrc, hHasDst⟩
      refine ⟨hSrcDst, hHasSrc, hHasDst, ?_⟩
      cases hvia : s.via
      · rw [hvia] at h
        dsimp only at h
        split at h
        · cases h
        · rename_i hTrisc
          simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hTrisc
          rcases hTrisc with ⟨hSrcT, hDstT⟩
          split at h
          · cases h
          · rename_i hSlotLt
            refine ⟨hSrcT, hDstT, by omega, ?_⟩
            split at h
            · exact Or.inl (by assumption)
            · cases hfind : findBoundedReturnPath (scopeRoleEdges p o.scope) s.dst.toNat s.src.toNat s.credits with
              | none => rw [hfind] at h; cases h
              | some pc =>
                rw [hfind] at h
                rcases pc with ⟨path, cost⟩
                dsimp only at h
                split at h
                · rename_i hchk
                  have ⟨h1, h2⟩ := Bool.and_eq_true_iff.mp hchk
                  exact Or.inr ⟨path, cost, checkReturnPath_sound _ _ _ _ _ h1, of_decide_eq_true h2⟩
                · cases h
      · rw [hvia] at h
        dsimp only at h
        split at h
        · cases h
        · rename_i hCnt
          simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hCnt
          omega

theorem checkSyncs_sound (p : Program) (h : checkSyncs p = .ok ()) : SyncSafety p := by
  unfold checkSyncs at h
  split at h
  · cases h
  · rename_i hDisj
    have hDisj' : syncSlotsDisjoint p.ops = true := by simpa using hDisj
    cases hSync : checkList (checkOneSync p) p.ops with
    | error e => rw [hSync] at h; cases h
    | ok u =>
      cases u
      rw [hSync] at h
      have hOps := checkList_sound (checkOneSync_sound p) p.ops hSync
      have hScopesDups : ∀ sc ∈ (p.ops.map (·.scope)).eraseDups, DeadlockFreeGraph (buildSyncGraph p sc) :=
        checkList_sound (fun sc hsc => by
          unfold checkOneScopeDeadlock at hsc
          dsimp only at hsc
          split at hsc
          · exact verifyRanking_sound _ _ (by assumption)
          · cases hsc) (p.ops.map (·.scope)).eraseDups h
      have hScopes : ∀ sc ∈ p.ops.map (·.scope), DeadlockFreeGraph (buildSyncGraph p sc) := by
        intro sc hsc
        exact hScopesDups sc (List.mem_eraseDups.mpr hsc)
      exact ⟨hDisj', hOps, hScopes⟩

-- **** 5. RaceFreedom Soundness ****

theorem checkRaces_sound (p : Program) (h : checkRaces p = .ok ()) : RaceFreedom p := by
  unfold checkRaces at h
  unfold RaceFreedom
  split at h
  · assumption
  · cases h

-- **** 6. CollectiveSafety Soundness ****

theorem checkOneCollective_sound (p : Program) (o : Op) (h : checkOneCollective p o = .ok ()) :
    match o.kind with
    | .dmaMcast m | .commMcast m =>
      UniformEnclosing p o = true ∧ checkMcastGeometry p m.noc m.leader m.target m.rect m.peers = true
    | .commBarrier b =>
      UniformEnclosing p o = true ∧ checkMcastGeometry p 1 b.leader b.target b.rect b.peers = true
    | .commRoute r =>
      UniformEnclosing p o = true ∧
      checkMcastGeometry p 1 r.barrier.leader r.barrier.target r.barrier.rect r.barrier.peers = true ∧
      r.capacity > 0 ∧
      checkRoutePeerValid p o r = true
    | .commSend s =>
      UniformEnclosing p o = true ∧ checkSendBijection p o.scope s = true
    | .commGather g =>
      UniformEnclosing p o = true ∧ checkGatherValid p o.scope g = true ∧ (g.singleRoot = true ∨ InsideMultiTripLoop p o = false)
    | .commRemoteRead rr =>
      checkRemoteReadPublished p o rr = true
    | _ => True := by
  unfold checkOneCollective at h
  cases hk : o.kind
  all_goals try trivial
  · -- dmaMcast
    rw [hk] at h; dsimp only at h
    split at h <;> try cases h
    split at h <;> try cases h
    rename_i h1 h2
    exact ⟨by simpa using h1, by simpa using h2⟩
  · -- commMcast
    rw [hk] at h; dsimp only at h
    split at h <;> try cases h
    split at h <;> try cases h
    rename_i h1 h2
    exact ⟨by simpa using h1, by simpa using h2⟩
  · -- commSend
    rw [hk] at h; dsimp only at h
    split at h <;> try cases h
    split at h <;> try cases h
    rename_i h1 h2
    exact ⟨by simpa using h1, by simpa using h2⟩
  · -- commGather
    rename_i g
    rw [hk] at h; dsimp only at h
    split at h <;> try cases h
    split at h <;> try cases h
    split at h <;> try cases h
    rename_i hUnif hGath hMulti
    refine ⟨by simpa using hUnif, by simpa using hGath, ?_⟩
    cases hsr : g.singleRoot <;> simp_all
  · -- commBarrier
    rw [hk] at h; dsimp only at h
    split at h <;> try cases h
    split at h <;> try cases h
    rename_i h1 h2
    exact ⟨by simpa using h1, by simpa using h2⟩
  · -- commRoute
    rename_i r
    rw [hk] at h; dsimp only at h
    split at h <;> try cases h
    split at h <;> try cases h
    split at h <;> try cases h
    split at h <;> try cases h
    rename_i hUnif hPart hCap hPeer
    simp only [beq_iff_eq] at hCap
    exact ⟨by simpa using hUnif, by simpa using hPart, by omega, by simpa using hPeer⟩
  · -- commRemoteRead
    rw [hk] at h; dsimp only at h
    split at h <;> try cases h
    rename_i h1
    simpa using h1

theorem checkCollectives_sound (p : Program) (h : checkCollectives p = .ok ()) : CollectiveSafety p := by
  unfold checkCollectives at h
  cases hNoc : checkList (checkOneNocOp p) p.ops with
  | error e => rw [hNoc] at h; cases h
  | ok u =>
    cases u
    rw [hNoc] at h
    have hNocAll : ∀ o ∈ p.ops, checkNocOpSafe p o = true :=
      checkList_sound (fun o ho => by
        unfold checkOneNocOp at ho
        split at ho
        · assumption
        · cases ho) p.ops hNoc
    exact ⟨hNocAll, checkList_sound (checkOneCollective_sound p) p.ops h⟩

-- **** 7. ChannelSafety Soundness ****

theorem checkChannels_sound (p : Program) (h : checkChannels p = .ok ()) : ChannelSafety p := by
  unfold checkChannels at h
  unfold ChannelSafety
  split at h
  · assumption
  · cases h

-- **** 8. ExchangeSafety Soundness ****

theorem checkExchangeLoop_sound (p : Program) :
    ∀ (exp : Option Nat) (ops : List Op) (res : Option Nat),
      checkExchangeLoop p exp ops = .ok res →
      (∀ n, exp = some n → res = some n) ∧
      (∀ o ∈ ops, match o.kind with
        | .commExchange nb => nb > 0 ∧ StaticUniformLoopEnclosing p o = true ∧ res = some nb
        | _ => True) := by
  intro exp ops
  induction ops generalizing exp with
  | nil =>
    intro res h
    simp only [checkExchangeLoop, Except.ok.injEq] at h
    subst h
    exact ⟨fun _ hn => hn, fun _ hm => by cases hm⟩
  | cons o rest ih =>
    intro res h
    simp only [checkExchangeLoop] at h
    cases h1 : checkOneExchange p exp o with
    | error e => rw [h1] at h; cases h
    | ok exp' =>
      rw [h1] at h
      rcases ih exp' res h with ⟨hKeep, hRest⟩
      unfold checkOneExchange at h1
      cases hk : o.kind
      all_goals try (
        rw [hk] at h1
        simp only [Except.ok.injEq] at h1
        subst h1
        refine ⟨hKeep, ?_⟩
        intro x hx
        cases hx with
        | head => simp [hk]
        | tail _ hm => exact hRest x hm)
      -- commExchange nb
      rename_i nb
      rw [hk] at h1
      dsimp only at h1
      split at h1
      · cases h1
      · rename_i hNbPos
        simp only [beq_iff_eq] at hNbPos
        split at h1
        · cases h1
        · rename_i hStat
          cases exp with
          | none =>
            dsimp only at h1
            simp only [Except.ok.injEq] at h1
            subst h1
            have hResNb : res = some nb := hKeep nb rfl
            refine ⟨?_, ?_⟩
            · intro _ hnone; cases hnone
            · intro x hx
              cases hx with
              | head => simp [hk]; exact ⟨by omega, by simpa using hStat, hResNb⟩
              | tail _ hm => exact hRest x hm
          | some prev =>
            dsimp only at h1
            split at h1
            · rename_i hEq
              simp only [Except.ok.injEq] at h1
              subst h1
              have hEq' : prev = nb := beq_iff_eq.mp hEq
              have hResPrev : res = some prev := hKeep prev rfl
              refine ⟨?_, ?_⟩
              · intro n hn; cases hn; exact hResPrev
              · intro x hx
                cases hx with
                | head => simp [hk]; exact ⟨by omega, by simpa using hStat, by rw [← hEq']; exact hResPrev⟩
                | tail _ hm => exact hRest x hm
            · cases h1

theorem checkExchange_sound (p : Program) (h : checkExchange p = .ok ()) : ExchangeSafety p := by
  unfold checkExchange at h
  cases hl : checkExchangeLoop p none p.ops with
  | error e => rw [hl] at h; cases h
  | ok res =>
    have ⟨_, hall⟩ := checkExchangeLoop_sound p none p.ops res hl
    refine ⟨?_, ?_⟩
    · intro o ho
      have h1 := hall o ho
      cases hk : o.kind
      all_goals try trivial
      rw [hk] at h1
      exact ⟨h1.1, h1.2.1⟩
    · intro o1 ho1 o2 ho2
      have h1 := hall o1 ho1
      have h2 := hall o2 ho2
      cases hk1 : o1.kind
      all_goals try trivial
      cases hk2 : o2.kind
      all_goals try trivial
      rw [hk1] at h1
      rw [hk2] at h2
      have hEq : some _ = some _ := h1.2.2.symm.trans h2.2.2
      exact Option.some.inj hEq

-- **** Master Soundness Theorem ****

/-- If the executable verifier `checkSafe p` returns `.ok ()`, then `p` mathematically satisfies
    all 8 Blackhole Stage-4 safety and no-hang invariants (`Safe p`). -/
theorem checkSafe_sound (p : Program) (h : checkSafe p = .ok ()) : Safe p := by
  unfold checkSafe at h
  cases h1 : checkRegions p with
  | error e => rw [h1] at h; cases h
  | ok u1 =>
  cases u1; rw [h1] at h
  cases h2 : checkDValid p with
  | error e => rw [h2] at h; cases h
  | ok u2 =>
  cases u2; rw [h2] at h
  cases h3 : checkBounds p with
  | error e => rw [h3] at h; cases h
  | ok u3 =>
  cases u3; rw [h3] at h
  cases h4 : checkSyncs p with
  | error e => rw [h4] at h; cases h
  | ok u4 =>
  cases u4; rw [h4] at h
  cases h5 : checkRaces p with
  | error e => rw [h5] at h; cases h
  | ok u5 =>
  cases u5; rw [h5] at h
  cases h6 : checkCollectives p with
  | error e => rw [h6] at h; cases h
  | ok u6 =>
  cases u6; rw [h6] at h
  cases h7 : checkChannels p with
  | error e => rw [h7] at h; cases h
  | ok u7 =>
  cases u7; rw [h7] at h
  exact {
    regions     := checkRegions_sound p h1
    dvalid      := checkDValid_sound p h2
    bounds      := checkBounds_sound p h3
    syncs       := checkSyncs_sound p h4
    races       := checkRaces_sound p h5
    collectives := checkCollectives_sound p h6
    channels    := checkChannels_sound p h7
    exchange    := checkExchange_sound p h
  }

end Blackhole
