/-
  Decidable Stage-4 IR safety checker (`checkSafe : Program → Except CheckError Unit`).
  Uses witness-finder + verified-certificate-checker design so `Soundness.lean` proves
  `checkSafe p = .ok () → Safe p` with zero `sorry`s and without unfolding imperative search loops.
-/
import Blackhole.Semantics

namespace Blackhole

structure CheckError where
  opId : Int
  rule : String
  msg  : String
  deriving Repr

/-- Untrusted Bellman-Ford witness finder computing candidate topological ranks for 0-credit edges. -/
def computeZeroCreditRanking (edges : List WEdge) : Array Nat := Id.run do
  let zeroEdges := edges.filter (fun e => e.w == 0)
  if zeroEdges.isEmpty then return #[]
  let maxNode := zeroEdges.foldl (fun m e => max m (max e.u e.v)) 0
  let n := maxNode + 1
  let mut rank : Array Nat := Array.replicate n 0
  let mut changed := true
  let mut step := 0
  while changed && step < n do
    changed := false
    step := step + 1
    for e in zeroEdges do
      if rank[e.v]! ≤ rank[e.u]! then
        rank := rank.set! e.v (rank[e.u]! + 1)
        changed := true
  return rank

/-- Pure verifiable certificate checker: confirms `rank` strictly increases on every 0-credit edge. -/
def verifyRanking (edges : List WEdge) (rank : Array Nat) : Bool :=
  edges.all fun e => e.w != 0 || rank.getD e.u 0 < rank.getD e.v 0

theorem verifyRanking_sound (edges : List WEdge) (rank : Array Nat)
    (h : verifyRanking edges rank = true) :
    DeadlockFreeGraph edges := by
  apply deadlockFree_of_rank edges (fun x => rank.getD x 0)
  intro e he hw
  have hall := List.all_eq_true.mp h e he
  simp only [hw, bne_self_eq_false, Bool.false_or, decide_eq_true_eq] at hall
  exact hall

/-- Untrusted BFS/Bellman-Ford witness finder for a bounded return path (`credits + cost + 1 ≤ 15`). -/
def findBoundedReturnPath (edges : List WEdge) (dst src credits : Nat) : Option (List WEdge × Nat) := Id.run do
  let mut best : Array (Option (Nat × List WEdge)) := Array.replicate 5 none
  best := best.set! dst (some (0, []))
  for _ in [:5] do
    for e in edges do
      if e.u < 5 && e.v < 5 then
        if let some (du, pu) := best[e.u]! then
          let cand := du + e.w
          let better := match best[e.v]! with
            | none => true
            | some (dv, _) => cand < dv
          if better then
            best := best.set! e.v (some (cand, e :: pu))
  match best[src]! with
  | some (cost, revPath) =>
    if credits + cost + 1 ≤ MAX_SEM_VAL then some (revPath.reverse, cost) else none
  | none => none

/-- Pure verifiable certificate checker for `ValidReturnPath`. -/
def checkReturnPath (edges : List WEdge) : Nat → Nat → List WEdge → Nat → Bool
  | u, v, [], 0 => u == v
  | u, v, e :: es, cost =>
    edges.contains e && e.u == u && e.w ≤ cost && checkReturnPath edges e.v v es (cost - e.w)
  | _, _, [], _ + 1 => false

theorem checkReturnPath_sound (edges : List WEdge) :
    ∀ u v es cost, checkReturnPath edges u v es cost = true → ValidReturnPath edges u v es cost := by
  intro u v es
  induction es generalizing u with
  | nil =>
    intro cost h
    cases cost with
    | zero => simpa [checkReturnPath, ValidReturnPath] using h
    | succ _ => simp [checkReturnPath] at h
  | cons e es ih =>
    intro cost h
    simp only [checkReturnPath, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with ⟨⟨⟨he, hu⟩, hle⟩, hrest⟩
    have hmem : e ∈ edges := List.contains_iff_mem.mp he
    have hu' : e.u = u := beq_iff_eq.mp hu
    refine ⟨hmem, hu', cost - e.w, ?_, ih e.v (cost - e.w) hrest⟩
    omega

/-- Generic `List` checking combinator whose soundness is a 3-line induction. -/
def checkList {α : Type} (f : α → Except CheckError Unit) : List α → Except CheckError Unit
  | [] => .ok ()
  | x :: xs =>
    match f x with
    | .ok () => checkList f xs
    | .error e => .error e

theorem checkList_sound {α : Type} {f : α → Except CheckError Unit} {P : α → Prop}
    (hf : ∀ a, f a = .ok () → P a) :
    ∀ xs, checkList f xs = .ok () → ∀ a ∈ xs, P a := by
  intro xs
  induction xs with
  | nil => intro _ a ha; cases ha
  | cons x xs ih =>
    intro h a ha
    simp only [checkList] at h
    cases hfx : f x with
    | error e => rw [hfx] at h; cases h
    | ok u =>
      cases u
      rw [hfx] at h
      cases ha with
      | head => exact hf x hfx
      | tail _ hmem => exact ih h a hmem

-- **** 1. RegionsWF Checker ****

def checkOneStreamRegion (p : Program) (r : Role) : Except CheckError Unit :=
  if checkRegionStack [] (p.streams.getD r.toNat []) then .ok ()
  else .error ⟨-1, "regions", s!"unbalanced RANGE/IF/ELSE/END in {r.name} stream"⟩

def checkRegions (p : Program) : Except CheckError Unit :=
  if p.cores == 0 then .error ⟨-1, "regions", "kernel must have at least 1 active worker core"⟩
  else if p.gridCols == 0 || p.gridRows == 0 then .error ⟨-1, "regions", "invalid empty grid dimensions"⟩
  else if p.cores > p.gridCols * p.gridRows then .error ⟨-1, "regions", s!"cores={p.cores} exceeds grid {p.gridCols}x{p.gridRows}"⟩
  else if p.streams.size != 5 then .error ⟨-1, "regions", s!"expected 5 RISC streams, got {p.streams.size}"⟩
  else if !opIdsUnique p.ops then .error ⟨-1, "regions", "duplicate op ID detected in unified ops"⟩
  else if !checkRegionStack [] p.ops then
    .error ⟨-1, "regions", "unbalanced RANGE/IF/ELSE/END or negative/unbounded loop trip count in unified ops"⟩
  else checkList (checkOneStreamRegion p) ALL_ROLES

-- **** 2. DValidSafety Checker ****

def checkDValid (p : Program) : Except CheckError Unit :=
  match dvalidRun {} p.ops with
  | some { bankA := none, bankB := none } => .ok ()
  | some _ => .error ⟨-1, "dvalid", "unconsumed SrcA/SrcB DValid token at kernel exit"⟩
  | none => .error ⟨-1, "dvalid", "invalid SrcA/SrcB DValid transition (overwrite, missing unpack, or bank held across region boundary)"⟩

-- **** 3. BoundsSafety Checker ****

def checkSlotBoundsBool (p : Program) (s : Slot) : Bool :=
  match s.space with
  | .l1 => s.outputIdx.isSome || (DATA_BASE ≤ s.atAddr && s.endAddr ≤ p.l1Limit && p.l1Limit ≤ L1_END)
  | .dst => s.endAddr ≤ DST_ROWS
  | .dram | .srcA | .srcB => true

def checkMemRefBoundsBool (p : Program) (m : MemRef) : Bool :=
  match p.rootNbytes? m.id with
  | some rootNb =>
    m.faces > 0 && m.nbytes > 0 && m.nbytes % m.faces == 0 &&
    0 ≤ m.offset.vmin &&
    (m.offset.vmax + (m.faces : Int)) * ((m.nbytes / m.faces : Nat) : Int) ≤ (rootNb : Int)
  | none => false

def checkScalarStoreBool (p : Program) (o : Op) : Bool :=
  match o.kind with
  | .scalarStore idx _ =>
    match o.dst with
    | d :: _ =>
      match p.rootNbytes? d.id with
      | some nb =>
        d.space == .l1 && d.faces > 0 && nb ≥ 4 &&
        0 ≤ d.offset.vmin && 0 ≤ idx.vmin &&
        d.offset.vmax * ((d.nbytes / d.faces / 4 : Nat) : Int) + idx.vmax < ((nb / 4 : Nat) : Int)
      | none => false
    | [] => false
  | _ => true

def checkOpBoundsBool (p : Program) (o : Op) : Bool :=
  checkOpValsSound p o &&
  o.src.all (checkMemRefBoundsBool p) &&
  o.dst.all (checkMemRefBoundsBool p) &&
  (opLoadVals o).all (checkLoadValBounds p) &&
  checkScalarStoreBool p o

def checkOneSlot (p : Program) (s : Slot) : Except CheckError Unit :=
  if checkSlotBoundsBool p s then .ok ()
  else .error ⟨-1, "bounds", s!"slot for %{s.valId} ({repr s.space} [{s.atAddr}..{s.endAddr})) exceeds hardware limit"⟩

def checkOneOpBounds (p : Program) (o : Op) : Except CheckError Unit :=
  if checkOpBoundsBool p o then .ok ()
  else .error ⟨o.id, "bounds", s!"unsound scalar bounds or out-of-bounds memory/load/store on op #{o.id}"⟩

def checkBounds (p : Program) : Except CheckError Unit :=
  let ctrlEnd := computeCtrlEnd p
  if ctrlEnd > KERNEL_CTRL + CTRL_MAX then
    .error ⟨-1, "bounds", s!"KERNEL_CTRL usage {ctrlEnd} exceeds {KERNEL_CTRL + CTRL_MAX}"⟩
  else
    match checkList (checkOneSlot p) p.placement with
    | .error e => .error e
    | .ok () => checkList (checkOneOpBounds p) p.ops

-- **** 4. SyncSafety Checker ****

def checkOneSync (p : Program) (o : Op) : Except CheckError Unit :=
  match o.kind with
  | .sync s =>
    if s.src == s.dst then
      .error ⟨o.id, "sync", s!"self-sync on {s.src.name}"⟩
    else if !((p.streams.getD s.src.toNat []).any (fun x => x.id == o.id && x.scope == o.scope)) ||
            !((p.streams.getD s.dst.toNat []).any (fun x => x.id == o.id && x.scope == o.scope)) then
      .error ⟨o.id, "sync", s!"SYNC #{o.id} ({s.src.name}->{s.dst.name}) missing from producer or consumer stream in matching scope"⟩
    else
      match s.via with
      | .sem =>
        if !s.src.isTrisc || !s.dst.isTrisc then
          .error ⟨o.id, "sync", s!"hardware semaphore {s.slot} used by non-TRISC ({s.src.name}->{s.dst.name})"⟩
        else if s.slot ≥ MAX_SEMS then
          .error ⟨o.id, "sync", s!"hardware semaphore slot {s.slot} ≥ {MAX_SEMS}"⟩
        else if scopeTrips p o.scope + s.credits ≤ MAX_SEM_VAL then
          .ok ()
        else
          let rEdges := scopeRoleEdges p o.scope
          match findBoundedReturnPath rEdges s.dst.toNat s.src.toNat s.credits with
          | some (path, cost) =>
            if checkReturnPath rEdges s.dst.toNat s.src.toNat path cost && s.credits + cost + 1 ≤ MAX_SEM_VAL then
              .ok ()
            else
              .error ⟨o.id, "sync", s!"hardware semaphore {s.slot} can overflow 15 (no bounded return path)"⟩
          | none =>
            .error ⟨o.id, "sync", s!"hardware semaphore {s.slot} ({s.src.name}->{s.dst.name}) can overflow 15"⟩
      | .counter =>
        if s.slot < KERNEL_CTRL || s.slot + 16 > KERNEL_CTRL + CTRL_MAX then
          .error ⟨o.id, "sync", s!"L1 counter slot {s.slot} outside KERNEL_CTRL"⟩
        else .ok ()
  | _ => .ok ()

def checkOneScopeDeadlock (p : Program) (sc : List Int) : Except CheckError Unit :=
  let edges := buildSyncGraph p sc
  let rank := computeZeroCreditRanking edges
  if verifyRanking edges rank then .ok ()
  else .error ⟨-1, "deadlock", s!"zero-credit SYNC/DValid deadlock cycle detected in scope {repr sc}"⟩

def checkSyncs (p : Program) : Except CheckError Unit :=
  if !syncSlotsDisjoint p.ops then
    .error ⟨-1, "sync", "duplicate hardware semaphore slot or overlapping L1 counter slot across SYNCs"⟩
  else
    match checkList (checkOneSync p) p.ops with
    | .error e => .error e
    | .ok () => checkList (checkOneScopeDeadlock p) (p.ops.map (·.scope)).eraseDups

-- **** 5. RaceFreedom Checker ****

def checkRaces (p : Program) : Except CheckError Unit :=
  match checkRaceFreedomRun p with
  | none => .ok ()
  | some (oid, msg) => .error ⟨oid, "race", msg⟩

-- **** 6. CollectiveSafety & NoC Geometry / Overlap Checker ****

def checkOneNocOp (p : Program) (o : Op) : Except CheckError Unit :=
  if checkNocOpSafe p o then .ok ()
  else .error ⟨o.id, "noc", s!"invalid NoC ownership, zero-byte transfer, or overlapping L1 copy on op #{o.id}"⟩

def checkOneCollective (p : Program) (o : Op) : Except CheckError Unit :=
  match o.kind with
  | .dmaMcast m | .commMcast m =>
    if !UniformEnclosing p o then .error ⟨o.id, "collective", "multicast requires uniform control flow"⟩
    else if !checkMcastGeometry p m.noc m.leader m.target m.rect m.peers then
      .error ⟨o.id, "collective", "invalid or overlapping multicast rectangle / leader / partition"⟩
    else .ok ()
  | .commBarrier b =>
    if !UniformEnclosing p o then .error ⟨o.id, "collective", "barrier requires uniform control flow"⟩
    else if !checkMcastGeometry p 1 b.leader b.target b.rect b.peers then
      .error ⟨o.id, "collective", "invalid or overlapping barrier rectangle / leader / partition"⟩
    else .ok ()
  | .commRoute r =>
    if !UniformEnclosing p o then .error ⟨o.id, "collective", "route requires uniform control flow"⟩
    else if !checkMcastGeometry p 1 r.barrier.leader r.barrier.target r.barrier.rect r.barrier.peers then
      .error ⟨o.id, "collective", "invalid or overlapping route barrier rectangle / leader / partition"⟩
    else if r.capacity == 0 then .error ⟨o.id, "collective", "route capacity must be positive"⟩
    else if !checkRoutePeerValid p o r then
      .error ⟨o.id, "collective", "route peer must encode a valid active worker inside its barrier group whenever valid != 0"⟩
    else .ok ()
  | .commSend s =>
    if !UniformEnclosing p o then .error ⟨o.id, "collective", "send requires uniform control flow"⟩
    else if !checkSendBijection p o.scope s then .error ⟨o.id, "collective", "send to/source must form a statically verified bijection across active workers"⟩
    else .ok ()
  | .commGather g =>
    if !UniformEnclosing p o then .error ⟨o.id, "collective", "gather requires uniform control flow"⟩
    else if !checkGatherValid p o.scope g then .error ⟨o.id, "collective", "gather slots/roots must statically match active senders"⟩
    else if !g.singleRoot && InsideMultiTripLoop p o then .error ⟨o.id, "collective", "multi-root gather inside a loop is not supported"⟩
    else .ok ()
  | .commRemoteRead rr =>
    if !checkRemoteReadPublished p o rr then
      .error ⟨o.id, "collective", "remote_read needs shared L1 published by a prior top-level barrier and valid active worker peer"⟩
    else .ok ()
  | _ => .ok ()

def checkCollectives (p : Program) : Except CheckError Unit :=
  match checkList (checkOneNocOp p) p.ops with
  | .error e => .error e
  | .ok () => checkList (checkOneCollective p) p.ops

-- **** 7. ChannelSafety Checker ****

def checkChannels (p : Program) : Except CheckError Unit :=
  match checkChannelReplay p with
  | .ok () => .ok ()
  | .error msg => .error ⟨-1, "channel", msg⟩

-- **** 8. ExchangeSafety Checker ****

def checkOneExchange (p : Program) (expected : Option Nat) (o : Op) : Except CheckError (Option Nat) :=
  match o.kind with
  | .commExchange nb =>
    if nb == 0 then .error ⟨o.id, "exchange", "exchange byte size must be positive"⟩
    else if !StaticUniformLoopEnclosing p o then
      .error ⟨o.id, "exchange", "exchange requires static uniform trip count (cannot run inside IF or dynamic loop)"⟩
    else match expected with
      | none => .ok (some nb)
      | some prev =>
        if prev == nb then .ok (some prev)
        else .error ⟨o.id, "exchange", s!"mismatched exchange sizes ({prev} vs {nb} B)"⟩
  | _ => .ok expected

def checkExchangeLoop (p : Program) : Option Nat → List Op → Except CheckError (Option Nat)
  | exp, [] => .ok exp
  | exp, o :: rest =>
    match checkOneExchange p exp o with
    | .ok exp' => checkExchangeLoop p exp' rest
    | .error e => .error e

def checkExchange (p : Program) : Except CheckError Unit :=
  match checkExchangeLoop p none p.ops with
  | .ok _ => .ok ()
  | .error e => .error e

-- **** Top-level executable verifier ****

def checkSafe (p : Program) : Except CheckError Unit :=
  match checkRegions p with
  | .error e => .error e
  | .ok () =>
  match checkDValid p with
  | .error e => .error e
  | .ok () =>
  match checkBounds p with
  | .error e => .error e
  | .ok () =>
  match checkSyncs p with
  | .error e => .error e
  | .ok () =>
  match checkRaces p with
  | .error e => .error e
  | .ok () =>
  match checkCollectives p with
  | .error e => .error e
  | .ok () =>
  match checkChannels p with
  | .error e => .error e
  | .ok () =>
  checkExchange p

end Blackhole
