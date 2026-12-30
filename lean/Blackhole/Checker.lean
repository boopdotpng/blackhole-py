/-
  Decidable Stage-4 IR safety checker (`checkSafe : Program → Except CheckError Unit`).
  Witness-finder + verified-certificate-checker design with `guardE`/`checkList` combinators.
-/
import Blackhole.Semantics

namespace Blackhole

structure CheckError where
  opId : Int
  rule : String
  msg : String
  deriving Repr

def guardE (b : Bool) (e : CheckError) : Except CheckError Unit :=
  if b then .ok () else .error e

def checkList {α : Type} (f : α → Except CheckError Unit) : List α → Except CheckError Unit
  | [] => .ok ()
  | x :: xs => do f x; checkList f xs

theorem guardE_ok {b : Bool} {e : CheckError} (h : guardE b e = .ok ()) : b = true := by
  unfold guardE at h; split at h <;> first | assumption | cases h

theorem bind_ok {α β : Type} {x : Except CheckError α} {f : α → Except CheckError β} {y : β}
    (h : (x >>= f) = .ok y) : ∃ a, x = .ok a ∧ f a = .ok y := by
  cases hx : x with
  | error e => rw [hx] at h; cases h
  | ok a => rw [hx] at h; exact ⟨a, rfl, h⟩

theorem seq_ok {x y : Except CheckError Unit} (h : (do x; y) = .ok ()) : x = .ok () ∧ y = .ok () := by
  rcases bind_ok h with ⟨⟨⟩, hx, hy⟩; exact ⟨hx, hy⟩

theorem checkList_sound {α : Type} {f : α → Except CheckError Unit} {P : α → Prop}
    (hf : ∀ a, f a = .ok () → P a) : ∀ xs, checkList f xs = .ok () → ∀ a ∈ xs, P a := by
  intro xs; induction xs with
  | nil => intro _ a ha; cases ha
  | cons x xs ih =>
    intro h a ha
    rcases seq_ok h with ⟨hx, hxs⟩
    cases ha with | head => exact hf x hx | tail _ hm => exact ih hxs a hm

-- **** KPN Deadlock & Semaphore Return-Path Witness Finders + Verified Checkers ****

def computeZeroCreditRanking (edges : List WEdge) : Array Nat := Id.run do
  let zs := edges.filter (·.w == 0)
  if zs.isEmpty then return #[]
  let n := zs.foldl (fun m e => max m (max e.u e.v)) 0 + 1
  let mut rank := Array.replicate n 0
  let mut changed := true; let mut step := 0
  while changed && step < n do
    changed := false; step := step + 1
    for e in zs do
      if rank[e.v]! ≤ rank[e.u]! then rank := rank.set! e.v (rank[e.u]! + 1); changed := true
  return rank

def verifyRanking (edges : List WEdge) (rank : Array Nat) : Bool :=
  edges.all fun e => e.w != 0 || rank.getD e.u 0 < rank.getD e.v 0

theorem verifyRanking_sound (edges : List WEdge) (rank : Array Nat) (h : verifyRanking edges rank = true) :
    DeadlockFreeGraph edges := by
  apply deadlockFree_of_rank edges (fun x => rank.getD x 0)
  intro e he hw
  have hall := List.all_eq_true.mp h e he
  simp only [hw, bne_self_eq_false, Bool.false_or, decide_eq_true_eq] at hall
  exact hall

def findBoundedReturnPath (edges : List WEdge) (dst src credits : Nat) : Option (List WEdge × Nat) := Id.run do
  let mut best : Array (Option (Nat × List WEdge)) := (Array.replicate 5 none).set! dst (some (0, []))
  for _ in [:5] do
    for e in edges do
      if e.u < 5 && e.v < 5 then
        if let some (du, pu) := best[e.u]! then
          let cand := du + e.w
          if match best[e.v]! with | none => true | some (dv, _) => cand < dv then
            best := best.set! e.v (some (cand, e :: pu))
  best[src]!.bind fun (cost, revPath) => if credits + cost + 1 ≤ MAX_SEM_VAL then some (revPath.reverse, cost) else none

def checkReturnPath (edges : List WEdge) : Nat → Nat → List WEdge → Nat → Bool
  | u, v, [], 0 => u == v
  | u, v, e :: es, cost => edges.contains e && e.u == u && e.w ≤ cost && checkReturnPath edges e.v v es (cost - e.w)
  | _, _, [], _ + 1 => false

theorem checkReturnPath_sound (edges : List WEdge) :
    ∀ u v es cost, checkReturnPath edges u v es cost = true → ValidReturnPath edges u v es cost := by
  intro u v es; induction es generalizing u with
  | nil => intro cost h; cases cost with | zero => simpa [checkReturnPath, ValidReturnPath] using h | succ _ => simp [checkReturnPath] at h
  | cons e es ih =>
    intro cost h
    simp only [checkReturnPath, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases h with ⟨⟨⟨he, hu⟩, hle⟩, hrest⟩
    exact ⟨List.contains_iff_mem.mp he, beq_iff_eq.mp hu, cost - e.w, by omega, ih e.v (cost - e.w) hrest⟩

-- **** 1..7 Individual Safety Checkers ****

def checkRegions (p : Program) : Except CheckError Unit := do
  guardE (p.cores > 0) ⟨-1, "regions", "kernel must have at least 1 active worker core"⟩
  guardE (p.gridCols > 0 && p.gridRows > 0) ⟨-1, "regions", "invalid empty grid dimensions"⟩
  guardE (p.cores ≤ p.gridCols * p.gridRows) ⟨-1, "regions", s!"cores={p.cores} exceeds grid {p.gridCols}x{p.gridRows}"⟩
  guardE (p.streams.size == 5) ⟨-1, "regions", s!"expected 5 RISC streams, got {p.streams.size}"⟩
  guardE (opIdsUnique p.ops) ⟨-1, "regions", "duplicate op ID detected in unified ops"⟩
  guardE (checkRegionStack [] p.ops) ⟨-1, "regions", "unbalanced RANGE/IF/ELSE/END or invalid loop bound in unified ops"⟩
  checkList (fun r => guardE (checkRegionStack [] (p.streams.getD r.toNat [])) ⟨-1, "regions", s!"unbalanced regions in {r.name}"⟩) ALL_ROLES

def checkDValid (p : Program) : Except CheckError Unit :=
  match dvalidRun {} p.ops with
  | some { bankA := none, bankB := none } => .ok ()
  | some _ => .error ⟨-1, "dvalid", "unconsumed SrcA/SrcB DValid token at kernel exit"⟩
  | none => .error ⟨-1, "dvalid", "invalid SrcA/SrcB DValid transition"⟩

def checkBounds (p : Program) : Except CheckError Unit := do
  guardE (computeCtrlEnd p ≤ KERNEL_CTRL + CTRL_MAX) ⟨-1, "bounds", "KERNEL_CTRL usage exceeds limit"⟩
  checkList (fun s => guardE (slotInBounds p s) ⟨-1, "bounds", s!"slot for %{s.valId} exceeds hardware limit"⟩) p.placement
  checkList (fun o => guardE (opBoundsOk p o) ⟨o.id, "bounds", s!"unsound scalar bounds or OOB access on op #{o.id}"⟩) p.ops

def checkOneSync (p : Program) (o : Op) : Except CheckError Unit :=
  match o.kind with
  | .sync s => do
    guardE (s.src != s.dst) ⟨o.id, "sync", s!"self-sync on {s.src.name}"⟩
    guardE ((p.streams.getD s.src.toNat []).any (fun x => x.id == o.id && x.scope == o.scope)) ⟨o.id, "sync", s!"SYNC #{o.id} missing from producer stream"⟩
    guardE ((p.streams.getD s.dst.toNat []).any (fun x => x.id == o.id && x.scope == o.scope)) ⟨o.id, "sync", s!"SYNC #{o.id} missing from consumer stream"⟩
    match s.via with
    | .sem => do
      guardE s.src.isTrisc ⟨o.id, "sync", s!"hardware semaphore {s.slot} used by non-TRISC {s.src.name}"⟩
      guardE s.dst.isTrisc ⟨o.id, "sync", s!"hardware semaphore {s.slot} used by non-TRISC {s.dst.name}"⟩
      guardE (s.slot < MAX_SEMS) ⟨o.id, "sync", s!"hardware semaphore slot {s.slot} ≥ {MAX_SEMS}"⟩
      if scopeTrips p o.scope + s.credits ≤ MAX_SEM_VAL then .ok ()
      else
        let rEdges := scopeRoleEdges p o.scope
        match findBoundedReturnPath rEdges s.dst.toNat s.src.toNat s.credits with
        | some (path, cost) =>
          guardE (checkReturnPath rEdges s.dst.toNat s.src.toNat path cost && s.credits + cost + 1 ≤ MAX_SEM_VAL)
            ⟨o.id, "sync", s!"hardware semaphore {s.slot} can overflow 15"⟩
        | none => .error ⟨o.id, "sync", s!"hardware semaphore {s.slot} can overflow 15"⟩
    | .counter =>
      guardE (KERNEL_CTRL ≤ s.slot && s.slot + 16 ≤ KERNEL_CTRL + CTRL_MAX) ⟨o.id, "sync", s!"L1 counter slot {s.slot} outside KERNEL_CTRL"⟩
  | _ => .ok ()

def checkSyncs (p : Program) : Except CheckError Unit := do
  guardE (syncSlotsDisjoint p.ops) ⟨-1, "sync", "duplicate hardware semaphore slot or overlapping L1 counter slot"⟩
  checkList (checkOneSync p) p.ops
  checkList (fun sc =>
    let edges := buildSyncGraph p sc
    guardE (verifyRanking edges (computeZeroCreditRanking edges)) ⟨-1, "deadlock", s!"zero-credit deadlock cycle in scope {repr sc}"⟩)
    (p.ops.map (·.scope)).eraseDups

def checkRaces (p : Program) : Except CheckError Unit :=
  match checkRaceFreedomRun p with | none => .ok () | some (oid, msg) => .error ⟨oid, "race", msg⟩

def checkOneCollective (p : Program) (o : Op) : Except CheckError Unit :=
  match o.kind with
  | .dmaMcast m | .commMcast m => do
    guardE (UniformEnclosing p o) ⟨o.id, "collective", "multicast requires uniform control flow"⟩
    guardE (checkMcastGeometry p m.noc m.barrier) ⟨o.id, "collective", "invalid or overlapping multicast geometry"⟩
  | .commBarrier b => do
    guardE (UniformEnclosing p o) ⟨o.id, "collective", "barrier requires uniform control flow"⟩
    guardE (checkMcastGeometry p 1 b) ⟨o.id, "collective", "invalid or overlapping barrier geometry"⟩
  | .commSend s => do
    guardE (UniformEnclosing p o) ⟨o.id, "collective", "send requires uniform control flow"⟩
    guardE (checkSendBijection p o.scope s) ⟨o.id, "collective", "send to/source must form a static bijection"⟩
  | .commGather g => do
    guardE (UniformEnclosing p o) ⟨o.id, "collective", "gather requires uniform control flow"⟩
    guardE (checkGatherValid p o.scope g) ⟨o.id, "collective", "gather slots/roots must statically match senders"⟩
    guardE (g.singleRoot || !InsideMultiTripLoop p o) ⟨o.id, "collective", "multi-root gather inside a loop is not supported"⟩
  | .commRemoteRead peer =>
    guardE (checkRemoteReadPublished p o peer) ⟨o.id, "collective", "remote_read needs published shared L1 and valid peer"⟩
  | _ => .ok ()

def checkCollectives (p : Program) : Except CheckError Unit := do
  checkList (fun o => guardE (checkNocOpSafe p o) ⟨o.id, "noc", s!"invalid NoC ownership, zero-byte transfer, or overlapping L1 copy on op #{o.id}"⟩) p.ops
  checkList (checkOneCollective p) p.ops

def firstExchangeSize (ops : List Op) : Option Nat :=
  ops.findSome? fun o => match o.kind with | .commExchange nb => some nb | _ => none

def checkExchange (p : Program) : Except CheckError Unit :=
  match firstExchangeSize p.ops with
  | none => .ok ()
  | some nb0 => checkList (fun o => match o.kind with
    | .commExchange nb => do
      guardE (nb > 0) ⟨o.id, "exchange", "exchange byte size must be positive"⟩
      guardE (StaticUniformLoopEnclosing p o) ⟨o.id, "exchange", "exchange requires static uniform trip count"⟩
      guardE (nb == nb0) ⟨o.id, "exchange", s!"mismatched exchange sizes ({nb0} vs {nb} B)"⟩
    | _ => .ok ()) p.ops

def checkSafe (p : Program) : Except CheckError Unit := do
  checkRegions p
  checkDValid p
  checkBounds p
  checkSyncs p
  checkRaces p
  checkCollectives p
  checkExchange p

end Blackhole
