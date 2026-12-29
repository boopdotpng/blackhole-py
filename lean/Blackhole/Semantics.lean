/-
  Formal operational semantics & safety specification (`Safe p : Prop`) for Blackhole Stage-4 IR.
  Defines the 8 mathematical invariants that guarantee a kernel terminates, never deadlocks across
  the 5 RISCs / NoC / collectives / channels / ERISC, never overflows hardware semaphores or leaks
  SrcA/SrcB DValid, and never accesses L1 / Dst / DRAM / KERNEL_CTRL out of bounds or races.
-/
import Blackhole.IR

namespace Blackhole

/-- Tag representing the `else` arm of an `IF` opener (matches Python's `~opener = -opener - 1`). -/
def elseTag (k : Int) : Int := -k - 1

-- **** 1. Marked-Graph / KPN Deadlock-Freedom Theory ****

/-- A directed weighted edge in the 5-RISC synchronization graph (credits ≥ 0). -/
structure WEdge where
  u : Nat
  v : Nat
  w : Nat
  deriving DecidableEq, Repr

/-- Non-empty directed path from `u` to `v` in `edges` with total credit weight `cost`. -/
inductive NonEmptyPath (edges : List WEdge) : Nat → Nat → Nat → Prop where
  | single {e : WEdge} :
      e ∈ edges → NonEmptyPath edges e.u e.v e.w
  | cons {e : WEdge} {z cost : Nat} :
      e ∈ edges → NonEmptyPath edges e.v z cost → NonEmptyPath edges e.u z (e.w + cost)

/-- A synchronization graph is KPN-deadlock-free iff every non-empty cycle has strictly positive credits. -/
def DeadlockFreeGraph (edges : List WEdge) : Prop :=
  ∀ v cost, NonEmptyPath edges v v cost → cost > 0

/-- Key lemma: if a ranking `rank` strictly increases along every 0-credit edge, then any 0-credit path strictly increases `rank`. -/
theorem rank_increases_on_zero_path {edges : List WEdge} {rank : Nat → Nat}
    (hRank : ∀ e ∈ edges, e.w = 0 → rank e.u < rank e.v)
    {u v cost : Nat} (hp : NonEmptyPath edges u v cost) (h0 : cost = 0) :
    rank u < rank v := by
  induction hp with
  | single he => exact hRank _ he h0
  | cons he _ ih =>
    have hw : _ = 0 := Nat.eq_zero_of_add_eq_zero_right h0
    have hc : _ = 0 := Nat.eq_zero_of_add_eq_zero_left h0
    exact Nat.lt_trans (hRank _ he hw) (ih hc)

/-- Fundamental Marked-Graph Deadlock-Freedom Theorem:
    A valid topological ranking on 0-credit edges guarantees every non-empty cycle has `cost > 0`. -/
theorem deadlockFree_of_rank (edges : List WEdge) (rank : Nat → Nat)
    (hRank : ∀ e ∈ edges, e.w = 0 → rank e.u < rank e.v) :
    DeadlockFreeGraph edges := by
  intro v cost hcyc
  cases h : cost with
  | zero =>
    have hlt := rank_increases_on_zero_path hRank hcyc h
    exact False.elim (Nat.lt_irrefl (rank v) hlt)
  | succ k => exact Nat.succ_pos k

/-- Explicit return-path witness bounding hardware semaphore producer lead (`≤ MAX_SEM_VAL`). -/
def ValidReturnPath (edges : List WEdge) : Nat → Nat → List WEdge → Nat → Prop
  | u, v, [], 0 => u = v
  | u, v, e :: es, cost =>
      e ∈ edges ∧ e.u = u ∧ ∃ rest, cost = e.w + rest ∧ ValidReturnPath edges e.v v es rest
  | _, _, [], _ + 1 => False

/-- A valid return path implies the existence of a directed path of total weight `cost` (or equality when empty). -/
theorem validReturnPath_sound {edges : List WEdge} {u v : Nat} {es : List WEdge} {cost : Nat}
    (h : ValidReturnPath edges u v es cost) :
    (u = v ∧ cost = 0) ∨ NonEmptyPath edges u v cost := by
  induction es generalizing u cost with
  | nil =>
    cases cost with
    | zero => exact Or.inl ⟨h, rfl⟩
    | succ _ => exact False.elim h
  | cons e es ih =>
    rcases h with ⟨he, hu, rest, rfl, hrest⟩
    subst hu
    cases ih hrest with
    | inl hEq =>
      rcases hEq with ⟨rfl, rfl⟩
      rw [Nat.add_zero]
      exact Or.inr (NonEmptyPath.single he)
    | inr hp => exact Or.inr (NonEmptyPath.cons he hp)

-- **** 2. Exact SrcA / SrcB DValid State Machine ****

/-- Active SrcA/SrcB token IDs held in the hardware register banks. -/
structure DValidState where
  bankA : Option Int := none
  bankB : Option Int := none
  deriving DecidableEq, Repr

/-- Single-step transition of the hardware SrcA/SrcB DValid register banks on op `o`. -/
def dvalidStep (st : DValidState) (o : Op) : Option DValidState :=
  match o.kind with
  | .unpack .srcA _ =>
    match st.bankA, o.dst with
    | none, d :: _ => some { st with bankA := some d.id }
    | _, _ => none
  | .unpack .srcB _ =>
    match st.bankB, o.dst with
    | none, d :: _ => some { st with bankB := some d.id }
    | _, _ => none
  | .fpu "widen" _ =>
    match st.bankA, o.src with
    | some bid, s :: _ => if bid == s.id then some { st with bankA := none } else none
    | _, _ => none
  | .fpu "widen_b" _ =>
    match st.bankB, o.src with
    | some bid, s :: _ => if bid == s.id then some { st with bankB := none } else none
    | _, _ => none
  | .fpu "movd2a" _ =>
    match st.bankA, o.src, o.dst with
    | some bid, _ :: empty :: _, d :: _ => if bid == empty.id then some { st with bankA := some d.id } else none
    | _, _, _ => none
  | .fpu "movd2b" _ =>
    match st.bankB, o.src, o.dst with
    | some bid, _ :: empty :: _, d :: _ => if bid == empty.id then some { st with bankB := some d.id } else none
    | _, _, _ => none
  | .fpu _ rel =>
    let okSrc := o.src.all fun s =>
      match s.space with
      | .srcA => st.bankA == some s.id
      | .srcB => st.bankB == some s.id
      | _ => true
    if okSrc then
      some {
        bankA := if (rel &&& 1) != 0 then none else st.bankA
        bankB := if (rel &&& 2) != 0 then none else st.bankB
      }
    else none
  | .range _ | .ifOp _ | .elseOp _ | .endOp _ =>
    if st.bankA.isNone && st.bankB.isNone then some st else none
  | _ => some st

/-- Multi-step execution of the DValid state machine over an op list. -/
def dvalidRun : DValidState → List Op → Option DValidState
  | st, [] => some st
  | st, o :: os =>
    match dvalidStep st o with
    | some st' => dvalidRun st' os
    | none => none

/-- DValid safety: starting empty, every op transitions validly and exits with both banks empty. -/
def DValidSafety (p : Program) : Prop :=
  dvalidRun {} p.ops = some {}

-- **** 3. Structured Control Flow & Region Balance ****

/-- Stack-based region balance checker for a single op sequence. -/
def checkRegionStack : List (Int × Bool) → List Op → Bool
  | stack, [] => stack.isEmpty
  | stack, o :: os =>
    match o.kind with
    | .range r =>
      if r.bound.vmin ≥ 0 && r.bound.vmin ≤ r.bound.vmax && r.bound.vmax < (2147483648 : Int) then
        checkRegionStack ((r.opener, true) :: stack) os
      else false
    | .ifOp r => checkRegionStack ((r.opener, false) :: stack) os
    | .elseOp op =>
      match stack with
      | (top, false) :: rest => if top == op then checkRegionStack ((elseTag op, false) :: rest) os else false
      | _ => false
    | .endOp op =>
      match stack with
      | (top, _) :: rest => if openerOf top == op then checkRegionStack rest os else false
      | _ => false
    | _ => checkRegionStack stack os

/-- Every op in `ops` has a distinct ID (preventing ID shadowing in region/loop lookups). -/
def opIdsUnique (ops : List Op) : Bool :=
  let ids := ops.map (·.id)
  ids.eraseDups.length == ids.length

/-- Every stream and the unified op list have balanced regions, unique op IDs, and finite non-negative loop bounds. -/
def RegionsWF (p : Program) : Prop :=
  p.cores > 0 ∧
  p.gridCols > 0 ∧
  p.gridRows > 0 ∧
  p.cores ≤ p.gridCols * p.gridRows ∧
  p.streams.size = 5 ∧
  opIdsUnique p.ops = true ∧
  checkRegionStack [] p.ops = true ∧
  (∀ r ∈ ALL_ROLES, checkRegionStack [] (p.streams.getD r.toNat []) = true)

-- **** 4. Memory & Control Region Bounds Safety (Lean-Derived `Val` Intervals, `ctrlEnd`, & `load_l1`) ****

/-- Compute exact `KERNEL_CTRL` high-water mark directly in Lean (matching `emit.py`), never trusting Python. -/
def computeCtrlEnd (p : Program) : Nat := Id.run do
  let mut ctrl : Nat := KERNEL_CTRL
  for o in p.ops do
    if let .sync s := o.kind then
      if s.via == .counter then ctrl := max ctrl (s.slot + 16)
  let hasPull := p.ops.any fun o =>
    match o.kind with | .commPort _ | .commRemoteRead _ => true | _ => false
  if hasPull then ctrl := ctrl + 16
  let mut ports : List Int := []
  for o in p.ops do
    match o.kind with
    | .commPort pt =>
      if !ports.contains pt.bufId then
        ports := pt.bufId :: ports
        ctrl := ctrl + 16 * max pt.sources.length pt.targets.length
    | .commRoute _ => ctrl := ctrl + 48
    | .commBarrier _ => ctrl := ctrl + 32
    | .commMcast _ | .commSend _ | .commGather _ => ctrl := ctrl + 32
    | .dmaMcast _ =>
      let depth := match o.dst with
        | d :: _ => (p.slotOf? d.id).map (·.depth) |>.getD 1
        | [] => 1
      ctrl := ctrl + 16 * (1 + depth)
    | _ => pure ()
  return ctrl

def RV32_MIN : Int := -2147483648
def RV32_MAX : Int := 2147483647

/-- Smallest `(2^k - 1)` ≥ `n` (matches Python `(1 << n.bit_length()) - 1`). -/
def bitMaskHi (n : Nat) : Int :=
  let rec go : Nat → Nat → Nat
    | 0, p => p - 1
    | fuel + 1, p => if p > n then p - 1 else go fuel (p * 2)
  Int.ofNat (go 33 1)

/-- If `bufId` is written solely as the count output (`dst[1]`) of a `.commRoute r`, return `min r.capacity p.cores`. -/
def routeCountBound? (p : Program) (bufId : Int) : Option Nat := Id.run do
  let mut found : Option Nat := none
  for o in p.ops do
    match o.kind with
    | .commRoute r =>
      if o.dst.any (fun m => m.id == bufId) then
        match o.dst with
        | _ :: cnt :: _ =>
          if cnt.id == bufId then
            let b := min r.capacity p.cores
            found := match found with | none => some b | some prev => some (max prev b)
          else return none
        | _ => return none
    | _ =>
      if o.dst.any (fun m => m.id == bufId) then return none
  return found

/-- Collect every `Val` expression evaluated in `o.scope` (excluding `while_loop`'s `r.test`, which runs in `o.scope ++ [r.opener]`). -/
def opValsOuter (o : Op) : List Val :=
  let memVals := (o.src ++ o.dst).map (·.offset)
  let kindVals := match o.kind with
    | .dmaMcast m | .commMcast m =>
      [m.leader, m.target, m.rect, m.peers] ++
      (match m.rootX with | some v => [v] | none => []) ++
      (match m.rootY with | some v => [v] | none => [])
    | .commSend s => [s.peerX, s.peerY, s.fromX, s.fromY, s.sendPred, s.recvPred]
    | .commGather g => [g.rootX, g.rootY, g.atSlot, g.pred, g.isRoot]
    | .commBarrier b => [b.leader, b.target, b.rect, b.peers]
    | .commRoute r =>
      [r.barrier.leader, r.barrier.target, r.barrier.rect, r.barrier.peers, r.peer, r.valid] ++
      (match r.peerX with | some v => [v] | none => []) ++
      (match r.peerY with | some v => [v] | none => [])
    | .commPort pt => [pt.peer]
    | .commRemoteRead rr => [rr.peer]
    | .scalarStore idx val => [idx, val]
    | .scalarStep _ vals => vals
    | .sfpu sc => match sc with | some v => [v] | none => []
    | .pack acc => match acc with | some v => [v] | none => []
    | .range r => r.bound :: r.scalars
    | .ifOp r => r.bound :: r.scalars
    | _ => []
  memVals ++ kindVals

/-- Collect every `Val` expression appearing anywhere in `o` (including `while_loop`'s `r.test`). -/
def opVals (o : Op) : List Val :=
  let testVals := match o.kind with
    | .range r => match r.test with | some tv => [tv] | none => []
    | _ => []
  opValsOuter o ++ testVals

/-- All L1 buffer IDs read via `load_l1` inside `o`, derived directly in Lean from `Val` ASTs. -/
def opLoadRefs (o : Op) : List Int :=
  (opVals o).flatMap Val.loadRefs

/-- All `LoadVal` reads inside `o`, derived directly in Lean from `Val` ASTs. -/
def opLoadVals (o : Op) : List LoadVal :=
  (opVals o).flatMap Val.loadVals

/-- Evaluate all active workers for a core-only `Val` to obtain its exact `[lo, hi]` interval. -/
private def evalCoreRange (p : Program) (v : Val) : Option (Int × Int) := Id.run do
  let mut first := true
  let mut lo : Int := 0
  let mut hi : Int := 0
  for (cid, cx, cy) in p.activeCoords do
    match v.evalCore cid cx cy with
    | none => return none
    | some x =>
      if first then
        lo := x; hi := x; first := false
      else
        lo := min lo x; hi := max hi x
  if first then none else some (lo, hi)

/-- Exact range of `coreExpr + index(opener)` (e.g. `g.shard`) over all active workers with `bound > 0`. -/
private def evalShardAddRange (p : Program) (coreExpr boundExpr : Val) : Option (Int × Int) := Id.run do
  let mut first := true
  let mut lo : Int := 0
  let mut hi : Int := 0
  for (cid, cx, cy) in p.activeCoords do
    match coreExpr.evalCore cid cx cy, boundExpr.evalCore cid cx cy with
    | some s, some b =>
      if b > 0 then
        let x0 := s
        let x1 := s + b - 1
        if first then
          lo := x0; hi := x1; first := false
        else
          lo := min lo x0; hi := max hi x1
    | _, _ => return none
  if first then none else some (lo, hi)

private def applyEnvConstraints (env : List (Val × Int × Int)) (v : Val) (lo hi : Int) : Int × Int :=
  env.foldl (fun (cLo, cHi) (ev, eLo, eHi) =>
    if ev.sameExpr v then (max cLo eLo, min cHi eHi) else (cLo, cHi)) (lo, hi)

/-- Compute exact `[min, max]` of a core-only `Val` over active workers reachable under core-only `IF` constraints in `env`. -/
private def evalCoreRangeUnder (p : Program) (env : List (Val × Int × Int)) (v : Val) : Option (Int × Int) := Id.run do
  let coreConds := env.filter (fun (ev, _, _) => ev.isCoreOnly)
  let mut lo? : Option Int := none
  let mut hi? : Option Int := none
  let mut anyReachable := false
  for (cid, cx, cy) in p.activeCoords do
    let reachable := coreConds.all fun (ev, eLo, eHi) =>
      match ev.evalCore cid cx cy with
      | some x => eLo ≤ x && x ≤ eHi
      | none => true
    if reachable then
      anyReachable := true
      match v.evalCore cid cx cy with
      | none => return none
      | some x =>
        lo? := some (match lo? with | none => x | some lo => min lo x)
        hi? := some (match hi? with | none => x | some hi => max hi x)
  if !anyReachable then return evalCoreRange p v
  match lo?, hi? with
  | some lo, some hi => return some (lo, hi)
  | _, _ => return none

mutual

/-- Soundly compute `[lo, hi]` for `v` from `p.params`, grid dimensions, enclosing `RANGE` bounds,
    and enclosing `IF` path constraints — never trusting `Val.vmin`/`Val.vmax` from JSON. -/
def evalValInterval (p : Program) (idxB : List (Int × Int × Int)) (rangeBounds : List (Int × Val))
    (env : List (Val × Int × Int)) : Nat → Val → Option (Int × Int)
  | 0, _ => none
  | fuel + 1, v =>
    let raw? : Option (Int × Int) :=
      if v.isCoreOnly then evalCoreRangeUnder p env v
      else match v with
      | .const n _ _ => some (n, n)
      | .special "id" _ _ => if p.cores > 0 then some (0, (p.cores : Int) - 1) else none
      | .special "x" _ _ => if p.cores > 0 && p.gridRows > 0 then some (0, Int.ofNat ((p.cores - 1) / p.gridRows)) else none
      | .special "y" _ _ => if p.cores > 0 && p.gridRows > 0 then some (0, Int.ofNat (min p.gridRows p.cores - 1)) else none
      | .special _ _ _ => none
      | .param idx _ _ _ =>
        match p.params[idx]? with
        | some (lo, hi) => if lo ≤ hi && RV32_MIN ≤ lo && hi ≤ RV32_MAX then some (lo, hi) else none
        | none => none
      | .index opener _ _ =>
        match idxB.find? (fun x => x.1 == opener) with
        | some (_, lo, hi) => some (lo, hi)
        | none => none
      | .loadL1 bufId bufOff idx _ _ _ => do
        let _ ← evalValInterval p idxB rangeBounds env fuel bufOff
        let _ ← evalValInterval p idxB rangeBounds env fuel idx
        match bufOff, idx, routeCountBound? p bufId with
        | .const 0 _ _, .const 0 _ _, some cap => some (0, Int.ofNat cap)
        | _, _, _ => some (RV32_MIN, RV32_MAX)
      | .state opener _ _ _ =>
        if idxB.any (fun x => x.1 == opener) then some (RV32_MIN, RV32_MAX) else none
      | .result _ _ _ _ => some (RV32_MIN, RV32_MAX)
      | .clamp x lo hi _ _ => do
        let (xLo, xHi) ← evalValInterval p idxB rangeBounds env fuel x
        let (lLo, lHi) ← evalValInterval p idxB rangeBounds env fuel lo
        let (hLo, hHi) ← evalValInterval p idxB rangeBounds env fuel hi
        if lHi > hLo then none
        else some (max lLo (min hHi xLo), min hHi (max lLo xHi))
      | .select cond t f _ _ => do
        let (cLo, cHi) ← evalValInterval p idxB rangeBounds env fuel cond
        if cLo == cHi then
          if cLo != 0 then evalValInterval p idxB rangeBounds env fuel t
          else evalValInterval p idxB rangeBounds env fuel f
        else
          let envT := env ++ extractValConstraints p idxB rangeBounds env fuel cond false
          let envF := env ++ extractValConstraints p idxB rangeBounds env fuel cond true
          let (tLo, tHi0) ← evalValInterval p idxB rangeBounds envT fuel t
          let (fLo, fHi) ← evalValInterval p idxB rangeBounds envF fuel f
          -- Handle `ir.py` select upper-bound tightening for `(cond & (t < b))` when `t = x * step`.
          let rec stripAnd : Val → Val
            | .binop "and" _ r _ _ => stripAnd r
            | other => other
          let tHi := match stripAnd cond with
            | .binop "slt" lhs rhs _ _ =>
              if lhs.sameExpr t then
                match evalValInterval p idxB rangeBounds envT fuel rhs with
                | some (_, rhsHi) =>
                  let step : Int := match t with
                    | .binop "mul" _ (.const s _ _) _ _ => if s > 0 then s else 1
                    | _ => 1
                  min tHi0 (((rhsHi - 1).fdiv step) * step)
                | none => tHi0
              else tHi0
            | _ => tHi0
          some (min tLo fLo, max tHi fHi)
      | .binop op a b _ _ => do
        let (aLo, aHi) ← evalValInterval p idxB rangeBounds env fuel a
        let (bLo, bHi) ← evalValInterval p idxB rangeBounds env fuel b
        let rawBin? : Option (Int × Int) := match op with
          | "add" =>
            let (lo0, hi0) := (aLo + bLo, aHi + bHi)
            -- Exact `g.shard` range: `coreExpr + index(opener)` with core-only loop bound
            let shard? : Option (Int × Int) :=
              match a, b with
              | coreE, .index opener _ _ =>
                if coreE.isCoreOnly then
                  match rangeBounds.find? (fun x => x.1 == opener) with
                  | some (_, bnd) => if bnd.isCoreOnly then evalShardAddRange p coreE bnd else none
                  | none => none
                else none
              | .index opener _ _, coreE =>
                if coreE.isCoreOnly then
                  match rangeBounds.find? (fun x => x.1 == opener) with
                  | some (_, bnd) => if bnd.isCoreOnly then evalShardAddRange p coreE bnd else none
                  | none => none
                else none
              | _, _ => none
            let (lo1, hi1) := match shard? with
              | some (sLo, sHi) => (max lo0 sLo, min hi0 sHi)
              | none => (lo0, hi0)
            -- `_within` pattern: `base + index(opener)` where `bound = sub(m, base)`
            let hi2 := match a, b with
              | base, .index opener _ _ =>
                match rangeBounds.find? (fun x => x.1 == opener) with
                | some (_, .binop "sub" m subBase _ _) =>
                  if subBase.sameExpr base then
                    match evalValInterval p idxB rangeBounds env fuel m with
                    | some (_, mHi) => min hi1 (mHi - 1)
                    | none => hi1
                  else hi1
                | _ => hi1
              | _, _ => hi1
            some (lo1, hi2)
          | "sub" => some (aLo - bHi, aHi - bLo)
          | "mul" =>
            let xs := [aLo * bLo, aLo * bHi, aHi * bLo, aHi * bHi]
            some (xs.foldl min (aLo * bLo), xs.foldl max (aLo * bLo))
          | "div" =>
            if aLo < 0 || bLo ≤ 0 then none
            else some (aLo.fdiv bHi, aHi.fdiv bLo)
          | "rem" =>
            if aLo < 0 || bLo ≤ 0 then none
            else some (0, min aHi (bHi - 1))
          | "slt" =>
            if aHi < bLo then some (1, 1)
            else if aLo ≥ bHi then some (0, 0)
            else some (0, 1)
          | "eq" =>
            if aLo == aHi && bLo == bHi && aLo == bLo then some (1, 1)
            else if aHi < bLo || bHi < aLo then some (0, 0)
            else some (0, 1)
          | "ne" =>
            if aLo == aHi && bLo == bHi && aLo == bLo then some (0, 0)
            else if aHi < bLo || bHi < aLo then some (1, 1)
            else some (0, 1)
          | "and" =>
            if aLo < 0 || bLo < 0 then some (RV32_MIN, RV32_MAX)
            else some (0, min aHi bHi)
          | "or" | "xor" =>
            if aLo < 0 || bLo < 0 then some (RV32_MIN, RV32_MAX)
            else some (0, bitMaskHi (max aHi bHi).toNat)
          | "sll" =>
            if bLo < 0 || bHi ≥ 32 then none
            else
              let pLo : Int := (2 ^ bLo.toNat : Int)
              let pHi : Int := (2 ^ bHi.toNat : Int)
              let xs := [aLo * pLo, aLo * pHi, aHi * pLo, aHi * pHi]
              some (xs.foldl min (aLo * pLo), xs.foldl max (aLo * pLo))
          | "sra" =>
            if bLo < 0 || bHi ≥ 32 then none
            else
              let pLo : Int := (2 ^ bLo.toNat : Int)
              let pHi : Int := (2 ^ bHi.toNat : Int)
              let xs := [aLo.fdiv pLo, aLo.fdiv pHi, aHi.fdiv pLo, aHi.fdiv pHi]
              some (xs.foldl min (aLo.fdiv pLo), xs.foldl max (aLo.fdiv pLo))
          | _ => none
        match rawBin? with
        | none => none
        | some (lo, hi) =>
          if lo < RV32_MIN || hi > RV32_MAX then
            if v.hasState then some (RV32_MIN, RV32_MAX) else none
          else some (lo, hi)
    match raw? with
    | none => none
    | some (lo, hi) =>
      let (lo', hi') := applyEnvConstraints env v lo hi
      if lo' ≤ hi' then some (lo', hi') else some (lo, hi)

/-- Extract sound scalar interval constraints implied by `pred != 0` (`neg = false`) or `pred == 0` (`neg = true`). -/
def extractValConstraints (p : Program) (idxB : List (Int × Int × Int)) (rangeBounds : List (Int × Val))
    (env : List (Val × Int × Int)) : Nat → Val → Bool → List (Val × Int × Int)
  | 0, _, _ => []
  | fuel + 1, pred, false =>
    match pred with
    | .binop "and" a b _ _ =>
      extractValConstraints p idxB rangeBounds env fuel a false ++
      extractValConstraints p idxB rangeBounds env fuel b false
    | .binop "slt" a b _ _ =>
      match evalValInterval p idxB rangeBounds env fuel a, evalValInterval p idxB rangeBounds env fuel b with
      | some (aLo, _), some (_, bHi) => [(a, aLo, bHi - 1), (b, aLo + 1, bHi)]
      | _, _ => []
    | .binop "eq" a b _ _ =>
      match evalValInterval p idxB rangeBounds env fuel a, evalValInterval p idxB rangeBounds env fuel b with
      | some (aLo, aHi), some (bLo, bHi) =>
        let base := [(a, bLo, bHi), (b, aLo, aHi)]
        if bLo == 0 && bHi == 0 then
          match a with
          | .special "x" _ _ =>
            if p.gridRows > 0 then base ++ [(.special "id" 0 0, 0, Int.ofNat (p.gridRows - 1))] else base
          | .binop "div" u d _ _ =>
            match evalValInterval p idxB rangeBounds env fuel d with
            | some (_, dHi) => base ++ [(u, 0, dHi - 1)]
            | none => base
          | _ => base
        else base
      | _, _ => []
    | .binop "xor" (.binop "slt" a b _ _) (.const 1 _ _) _ _ =>
      extractValConstraints p idxB rangeBounds env fuel (.binop "slt" a b 0 1) true
    | _ => []
  | fuel + 1, pred, true =>
    match pred with
    | .binop "slt" a b _ _ =>
      match evalValInterval p idxB rangeBounds env fuel a, evalValInterval p idxB rangeBounds env fuel b with
      | some (_, aHi), some (bLo, _) => [(a, bLo, aHi), (b, bLo, aHi)]
      | _, _ => []
    | .binop "xor" (.binop "slt" a b _ _) (.const 1 _ _) _ _ =>
      extractValConstraints p idxB rangeBounds env fuel (.binop "slt" a b 0 1) false
    | .binop "ne" a b _ _ =>
      match evalValInterval p idxB rangeBounds env fuel a, evalValInterval p idxB rangeBounds env fuel b with
      | some (aLo, aHi), some (bLo, bHi) => [(a, bLo, bHi), (b, aLo, aHi)]
      | _, _ => []
    | _ => []

end

/-- Build verified enclosing loop-index bounds and `IF` path constraints for `scope` (outer-to-inner). -/
def scopeValContext (p : Program) (scope : List Int) :
    Option (List (Int × Int × Int) × List (Int × Val) × List (Val × Int × Int)) := Id.run do
  let mut idxB : List (Int × Int × Int) := []
  let mut rBnds : List (Int × Val) := []
  let mut env : List (Val × Int × Int) := []
  for k in scope do
    let opId := openerOf k
    match p.ops.find? (fun o => o.id == opId) with
    | some { kind := .range r, .. } =>
      if k < 0 then return none
      match evalValInterval p idxB rBnds env 64 r.bound with
      | none => return none
      | some (bLo, bHi) =>
        if bLo < 0 || bLo > bHi || bHi > RV32_MAX then return none
        idxB := (r.opener, 0, max 0 (bHi - 1)) :: idxB
        rBnds := (r.opener, r.bound) :: rBnds
    | some { kind := .ifOp r, .. } =>
      let neg := k < 0
      env := env ++ extractValConstraints p idxB rBnds env 64 r.bound neg
    | _ => return none
  return some (idxB, rBnds, env)

/-- Verify that every `Val` (and every nested `load_l1` offset/idx) in `o` has sound `[vmin, vmax]`
    bounds derived in Lean under its evaluation scope, and that `while_loop` tests never read buffers
    mutated by their own loop body. -/
def checkOpValsSound (p : Program) (o : Op) : Bool :=
  let checkVal (idxB : List (Int × Int × Int)) (rBnds : List (Int × Val)) (env : List (Val × Int × Int)) (v : Val) : Bool :=
    let selfOk := match evalValInterval p idxB rBnds env 64 v with
      | some (lo, hi) => v.vmin ≤ lo && hi ≤ v.vmax && v.vmin ≤ v.vmax
      | none => false
    let loadsOk := v.loadVals.all fun lv =>
      (match evalValInterval p idxB rBnds env 64 lv.offset with
       | some (lo, hi) => lv.offset.vmin ≤ lo && hi ≤ lv.offset.vmax && lv.offset.vmin ≤ lv.offset.vmax
       | none => false) &&
      (match evalValInterval p idxB rBnds env 64 lv.idx with
       | some (lo, hi) => lv.idx.vmin ≤ lo && hi ≤ lv.idx.vmax && lv.idx.vmin ≤ lv.idx.vmax
       | none => false)
    selfOk && loadsOk
  match scopeValContext p o.scope with
  | none => false
  | some (idxB, rBnds, env) =>
    let outerOk := (opValsOuter o).all (checkVal idxB rBnds env)
    let testOk := match o.kind with
      | .range r =>
        match r.test with
        | none => !r.hasTest
        | some tv =>
          match evalValInterval p idxB rBnds env 64 r.bound with
          | none => false
          | some (bLo, bHi) =>
            if bLo < 0 || bLo > bHi || bHi > RV32_MAX then false
            else
              let idxB' := (r.opener, 0, max 0 (bHi - 1)) :: idxB
              let rBnds' := (r.opener, r.bound) :: rBnds
              let tvReads := tv.loadRefs
              let immutable := p.ops.all fun o2 =>
                !o2.scope.contains r.opener || o2.dst.all (fun d => !tvReads.contains d.id)
              checkVal idxB' rBnds' env tv && immutable
      | _ => true
    outerOk && testOk

/-- Verify that a `load_l1` scalar read stays strictly inside its root L1 buffer word extent. -/
def checkLoadValBounds (p : Program) (lv : LoadVal) : Bool :=
  match p.rootNbytes? lv.bufId with
  | none => false
  | some nb =>
    let extWords := nb / 4
    extWords > 0 &&
    0 ≤ lv.offset.vmin && 0 ≤ lv.idx.vmin &&
    lv.offset.vmax * (lv.strideWords : Int) + lv.idx.vmax < (extWords : Int)

/-- A slot's byte/row range is strictly inside its hardware region bounds. -/
def SlotInBounds (p : Program) (s : Slot) : Prop :=
  match s.space with
  | .l1 => s.outputIdx.isSome ∨ (DATA_BASE ≤ s.atAddr ∧ s.endAddr ≤ p.l1Limit ∧ p.l1Limit ≤ L1_END)
  | .dst => s.endAddr ≤ DST_ROWS
  | .dram | .srcA | .srcB => True

/-- Every MemRef offset statically fits inside its Lean-computed root buffer byte extent (never trusting Python `extent_faces`). -/
def MemRefInBounds (p : Program) (m : MemRef) : Prop :=
  match p.rootNbytes? m.id with
  | some rootNb =>
    m.faces > 0 ∧ m.nbytes > 0 ∧ m.nbytes % m.faces = 0 ∧
    0 ≤ m.offset.vmin ∧ (m.offset.vmax + (m.faces : Int)) * ((m.nbytes / m.faces : Nat) : Int) ≤ (rootNb : Int)
  | none => False

/-- Scalar store destination is a valid L1 buffer and `offset * strideWords + index < rootWords`. -/
def ScalarStoreInBounds (p : Program) (o : Op) : Prop :=
  match o.kind with
  | .scalarStore idx _ =>
    match o.dst with
    | d :: _ =>
      match p.rootNbytes? d.id with
      | some nb =>
        d.space = .l1 ∧ d.faces > 0 ∧ nb ≥ 4 ∧
        0 ≤ d.offset.vmin ∧ 0 ≤ idx.vmin ∧
        d.offset.vmax * ((d.nbytes / d.faces / 4 : Nat) : Int) + idx.vmax < ((nb / 4 : Nat) : Int)
      | none => False
    | [] => False
  | _ => True

/-- All slots, Lean-computed KERNEL_CTRL allocation, Lean-derived `Val` bounds, MemRef offsets, `load_l1` reads, and scalar L1 stores are in bounds. -/
def BoundsSafety (p : Program) : Prop :=
  computeCtrlEnd p ≤ KERNEL_CTRL + CTRL_MAX ∧
  (∀ s ∈ p.placement, SlotInBounds p s) ∧
  (∀ o ∈ p.ops,
    checkOpValsSound p o = true ∧
    (∀ m ∈ o.src, MemRefInBounds p m) ∧
    (∀ m ∈ o.dst, MemRefInBounds p m) ∧
    (∀ lv ∈ opLoadVals o, checkLoadValBounds p lv = true) ∧
    ScalarStoreInBounds p o)

-- **** 5. Intra-Core SYNC Safety (Matching Pairs, Disjoint Slots, Semaphore Limits, KPN Acyclicity) ****

/-- Build the 0-credit + positive-credit dependency graph for one scope across all 5 streams.
    Each op in `p.streams[r]` gets unique node ID `r * stride + pos`. -/
def buildSyncGraph (p : Program) (targetScope : List Int) : List WEdge :=
  let stride := p.ops.length + 1
  let nodeId (r : Role) (idx : Nat) : Nat := r.toNat * stride + idx
  let progEdges : List WEdge := ALL_ROLES.flatMap fun r =>
    let st := p.streams.getD r.toNat []
    let indexed := st.zipIdx.filter (fun (o, _) => o.scope == targetScope)
    let rec link : List (Op × Nat) → List WEdge
      | (_, i) :: (o2, j) :: rest => { u := nodeId r i, v := nodeId r j, w := 0 } :: link ((o2, j) :: rest)
      | _ => []
    link indexed
  let syncEdges : List WEdge := p.ops.flatMap fun o =>
    if o.scope != targetScope then []
    else match o.kind with
    | .sync s =>
      let srcPos? := (p.streams.getD s.src.toNat []).zipIdx.find? (fun (x, _) => x.id == o.id)
      let dstPos? := (p.streams.getD s.dst.toNat []).zipIdx.find? (fun (x, _) => x.id == o.id)
      match srcPos?, dstPos? with
      | some (_, sp), some (_, dp) => [{ u := nodeId s.src sp, v := nodeId s.dst dp, w := s.credits }]
      | _, _ => []
    | _ => []
  let dvalidEdges : List WEdge := p.ops.flatMap fun o =>
    if o.scope != targetScope then []
    else match o.kind with
    | .fpu _ _ =>
      let dstPos? := (p.streams.getD Role.trisc1.toNat []).zipIdx.find? (fun (x, _) => x.id == o.id)
      match dstPos? with
      | none => []
      | some (_, dp) =>
        o.src.flatMap fun m =>
          if m.space != .srcA && m.space != .srcB then []
          else
            let prod? := (p.streams.getD Role.trisc0.toNat []).zipIdx.find? (fun (x, _) =>
              x.scope == targetScope && x.dst.any (fun d => d.id == m.id))
            match prod? with
            | some (_, sp) =>
              [ { u := nodeId .trisc0 sp, v := nodeId .trisc1 dp, w := 0 }
              , { u := nodeId .trisc1 dp, v := nodeId .trisc0 sp, w := DVALID_SKEW } ]
            | none => []
    | _ => []
  progEdges ++ syncEdges ++ dvalidEdges

/-- Role-level credit graph in a scope (used for hardware semaphore lead bound ≤ 15). -/
def scopeRoleEdges (p : Program) (targetScope : List Int) : List WEdge :=
  p.ops.flatMap fun o =>
    if o.scope != targetScope then []
    else match o.kind with
    | .sync s => [{ u := s.src.toNat, v := s.dst.toNat, w := s.credits }]
    | .unpack .srcA _ | .unpack .srcB _ =>
      [ { u := Role.trisc0.toNat, v := Role.trisc1.toNat, w := 0 }
      , { u := Role.trisc1.toNat, v := Role.trisc0.toNat, w := DVALID_SKEW } ]
    | _ => []

/-- Product of `bound.vmax` for all enclosing `RANGE` openers in `scope`. -/
def scopeTrips (p : Program) (scope : List Int) : Nat :=
  scope.foldl (fun acc k =>
    if k < 0 then acc
    else match p.ops.find? (fun o => o.id == k) with
      | some { kind := .range r, .. } => acc * r.bound.vmax.toNat
      | _ => acc) 1

/-- Two SYNC channels collide if they share the same hardware semaphore or overlapping 16-byte counter slots. -/
def syncSlotsCollide (a b : SyncInfo) : Bool :=
  match a.via, b.via with
  | .sem, .sem => a.slot == b.slot
  | .counter, .counter => a.slot < b.slot + 16 && b.slot < a.slot + 16
  | _, _ => false

/-- Every distinct pair of SYNC ops uses disjoint hardware semaphore / counter slots. -/
def syncSlotsDisjoint : List Op → Bool
  | [] => true
  | o :: rest =>
    (match o.kind with
     | .sync s1 =>
       rest.all fun o2 =>
         match o2.kind with
         | .sync s2 => !syncSlotsCollide s1 s2
         | _ => true
     | _ => true) && syncSlotsDisjoint rest

/-- Every SYNC is matched across streams, uses disjoint slots, hardware semaphores never overflow 15,
    and every scope's 5-RISC SYNC+DValid graph is KPN-deadlock-free. -/
def SyncSafety (p : Program) : Prop :=
  syncSlotsDisjoint p.ops = true ∧
  (∀ o ∈ p.ops, match o.kind with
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
    | _ => True) ∧
  (∀ sc ∈ (p.ops.map (·.scope)), DeadlockFreeGraph (buildSyncGraph p sc))

-- **** 6. Cross-RISC Shared-Memory Race Freedom (Sound Vector-Clock Abstract Interpretation) ****

/-- Two slots overlap in physical L1 or Dst addresses. -/
def slotsOverlap (a b : Slot) : Bool :=
  a.space == b.space && (a.space == .l1 || a.space == .dst) &&
  a.outputIdx == b.outputIdx &&
  a.atAddr < b.endAddr && b.atAddr < a.endAddr

/-- True iff two scopes diverge into opposite arms (`opener` vs `elseTag opener`) of a common `IF`. -/
def mutuallyExclusive : List Int → List Int → Bool
  | x :: xs, y :: ys => if x == y then mutuallyExclusive xs ys else (x == elseTag y)
  | _, _ => false

/-- 5×5 vector clock: `vc[r][s]` is the latest op index of role `s` guaranteed to have happened-before
    role `r`'s current program point across ALL runtime execution paths. -/
abbrev VClock := Array (Array Int)

def vcInit : VClock := Array.replicate 5 (Array.replicate 5 (-1))

def vcGet (vc : VClock) (r s : Nat) : Int :=
  (vc.getD r #[]).getD s (-1)

def vcSet (vc : VClock) (r s : Nat) (v : Int) : VClock :=
  let row := vc.getD r (Array.replicate 5 (-1))
  vc.set! r (row.set! s v)

def vcJoinSync (vc : VClock) (src dst : Role) : VClock :=
  let sRow := vc.getD src.toNat (Array.replicate 5 (-1))
  let dRow := vc.getD dst.toNat (Array.replicate 5 (-1))
  let merged := (Array.range 5).map fun k => max (dRow.getD k (-1)) (sRow.getD k (-1))
  vc.set! dst.toNat merged

def vcMeet (a b : VClock) (curIdx : Int) : VClock :=
  (Array.range 5).map fun r =>
    (Array.range 5).map fun s =>
      if r == s then curIdx
      else min (vcGet a r s) (vcGet b r s)

def vcBumpSelf (vc : VClock) (curIdx : Int) : VClock :=
  (Array.range 5).map fun r =>
    (Array.range 5).map fun s =>
      if r == s then curIdx else vcGet vc r s

structure AccRec where
  idx : Int
  role : Role
  slot : Slot
  isWrite : Bool
  scope : List Int
  deriving Repr

structure VcFrame where
  opener : Int
  isLoop : Bool
  runsOnce : Bool
  vmax : Int
  startIdx : Int
  bodyScope : List Int
  preVc : VClock
  thenVc : Option VClock

structure LoopSyncRec where
  idx : Int
  scope : List Int
  src : Role
  dst : Role
  credits : Nat
  deriving Repr

private def minOpt : Option Nat → Option Nat → Option Nat
  | none, b => b
  | a, none => a
  | some a, some b => some (min a b)

/-- Minimum iteration lag `d ≥ 1` such that `(bRole, bIdx)` in iter `k` is guaranteed to happen-before
    `(aRole, aIdx)` in iter `k + d` via unconditional `edges` in ascending `idx` order. -/
def minCrossIterLag (edges : List LoopSyncRec) (bIdx : Int) (bRole : Role) (aIdx : Int) (aRole : Role) : Option Nat := Id.run do
  let mut cur : Array (Option Nat) := (Array.replicate 5 none).set! bRole.toNat (some 0)
  for e in edges do
    if e.idx > bIdx then
      if let some d := cur[e.src.toNat]! then
        cur := cur.set! e.dst.toNat (minOpt cur[e.dst.toNat]! (some (d + e.credits)))
  let mut atEnd := cur
  let mut atA : Option Nat := none
  for _ in [:5] do
    let mut c : Array (Option Nat) := atEnd.map (fun x => x.map (· + 1))
    let mut snapDone := false
    for e in edges do
      if !snapDone && e.idx ≥ aIdx then
        atA := minOpt atA c[aRole.toNat]!
        snapDone := true
      if let some d := c[e.src.toNat]! then
        c := c.set! e.dst.toNat (minOpt c[e.dst.toNat]! (some (d + e.credits)))
    if !snapDone then
      atA := minOpt atA c[aRole.toNat]!
    for r in [:5] do
      atEnd := atEnd.set! r (minOpt atEnd[r]! c[r]!)
  return atA

/-- Roles that execute at least one op inside the region opened by `opener`. -/
def regionRoles (p : Program) (opener : Int) : List Role :=
  ALL_ROLES.filter fun r =>
    (p.streams.getD r.toNat []).any fun o =>
      match o.kind with
      | .range reg => reg.opener == opener
      | .ifOp reg => reg.opener == opener
      | _ => false

/-- Check whether a new access `(role, slot, isWrite, scope)` is causally ordered after all
    earlier conflicting cross-RISC accesses in `hist` according to the sound vector clock `vc`. -/
def accessSafe (vc : VClock) (hist : List AccRec) (role : Role) (slot : Slot) (isWrite : Bool) (scope : List Int) : Bool :=
  hist.all fun prev =>
    if prev.role == role then true
    else if !prev.isWrite && !isWrite then true
    else if mutuallyExclusive prev.scope scope then true
    else if slotsOverlap prev.slot slot || (prev.isWrite && isWrite && prev.slot.space == .dst && slot.space == .dst) then
      vcGet vc role.toNat prev.role.toNat ≥ prev.idx
    else true

/-- Sound forward + cross-iteration loop-backedge vector-clock verification of cross-RISC shared-memory race freedom. -/
def checkRaceFreedomRun (p : Program) : Option (Int × String) := Id.run do
  let mut vc := vcInit
  let mut stack : List VcFrame := []
  let mut hist : List AccRec := []
  let mut syncRecsRev : List LoopSyncRec := []
  let mut idx : Int := 0
  for o in p.ops do
    let loadRefs := opLoadRefs o
    match o.kind with
    | .range r =>
      if !loadRefs.isEmpty then
        for role in regionRoles p r.opener do
          for bid in loadRefs do
            if let some sl := p.slotOf? bid then
              if !accessSafe vc hist role sl false o.scope then
                return some (o.id, s!"unsynchronized L1 load %{bid} in RANGE bound/test for {role.name}")
              hist := { idx, role, slot := sl, isWrite := false, scope := o.scope } :: hist
      stack := {
        opener := r.opener, isLoop := true, runsOnce := r.bound.vmin ≥ 1,
        vmax := r.bound.vmax, startIdx := idx, bodyScope := o.scope ++ [r.opener],
        preVc := vc, thenVc := none
      } :: stack
    | .ifOp r =>
      if !loadRefs.isEmpty then
        for role in regionRoles p r.opener do
          for bid in loadRefs do
            if let some sl := p.slotOf? bid then
              if !accessSafe vc hist role sl false o.scope then
                return some (o.id, s!"unsynchronized L1 load %{bid} in IF condition for {role.name}")
              hist := { idx, role, slot := sl, isWrite := false, scope := o.scope } :: hist
      stack := {
        opener := r.opener, isLoop := false, runsOnce := false,
        vmax := 1, startIdx := idx, bodyScope := o.scope ++ [r.opener],
        preVc := vc, thenVc := none
      } :: stack
    | .elseOp _ =>
      match stack with
      | f :: rest =>
        stack := { f with thenVc := some vc } :: rest
        vc := f.preVc
      | [] => pure ()
    | .endOp _ =>
      match stack with
      | f :: rest =>
        stack := rest
        if f.isLoop then
          -- Cross-iteration loop backedge check (`credits ≤ depth - 1` for ring slots, `0-credit` otherwise).
          if f.vmax > 1 then
            let loopAccs := hist.filter (fun a => a.idx ≥ f.startIdx)
            let loopEdges := (syncRecsRev.filter (fun e => e.idx ≥ f.startIdx && e.scope == f.bodyScope)).reverse
            for a in loopAccs do
              for b in loopAccs do
                if a.role != b.role && (a.isWrite || b.isWrite) then
                  let conflict := slotsOverlap a.slot b.slot || (a.isWrite && b.isWrite && a.slot.space == .dst && b.slot.space == .dst)
                  let mutEx := mutuallyExclusive a.scope b.scope
                  if conflict && (a.idx < b.idx || mutEx) then
                    let sameRingSlot :=
                      a.slot.space == b.slot.space &&
                      a.slot.outputIdx == b.slot.outputIdx &&
                      a.slot.atAddr == b.slot.atAddr &&
                      a.slot.size == b.slot.size &&
                      a.slot.depth == b.slot.depth &&
                      a.slot.ring == b.slot.ring
                    let allowed? : Option Nat :=
                      if !mutEx && sameRingSlot && a.slot.ring.contains f.opener && a.slot.depth > 1 then
                        if a.slot.ring.getLast? != some f.opener then none
                        else if scopeTrips p a.slot.ring ≤ a.slot.depth then none
                        else some a.slot.depth
                      else some 1
                    if let some lim := allowed? then
                      match minCrossIterLag loopEdges b.idx b.role a.idx a.role with
                      | some lag =>
                        if lag > lim then
                          return some (f.opener, s!"cross-iteration data race / excessive ring credits (lag {lag} > depth {lim}) between {b.role.name} and {a.role.name} in loop #{f.opener}")
                      | none =>
                        return some (f.opener, s!"missing loop backedge SYNC between {b.role.name} and {a.role.name} in loop #{f.opener}")
          vc := if f.runsOnce then vcBumpSelf vc idx else vcMeet f.preVc vc idx
        else
          let other := f.thenVc.getD f.preVc
          vc := vcMeet other vc idx
      | [] => pure ()
    | .sync s =>
      syncRecsRev := { idx, scope := o.scope, src := s.src, dst := s.dst, credits := s.credits } :: syncRecsRev
      if s.credits == 0 then
        vc := vcJoinSync vc s.src s.dst
    | .commBarrier _ =>
      pure ()
    | _ =>
      match o.kind with
      | .unpack .srcA _ | .unpack .srcB _ =>
        syncRecsRev := { idx, scope := o.scope, src := .trisc0, dst := .trisc1, credits := 0 } :: syncRecsRev
      | .fpu _ rel =>
        if rel != 0 then
          syncRecsRev := { idx, scope := o.scope, src := .trisc1, dst := .trisc0, credits := DVALID_SKEW } :: syncRecsRev
      | _ => pure ()
      if let some role := o.role then
        let portSkip : Option Int := match o.kind with | .commPort pt => some pt.bufId | _ => none
        let mut newAccs : List (Slot × Bool) := []
        for m in o.src do
          if portSkip != some m.id then
            if let some sl := p.slotOf? m.id then
              if sl.space == .l1 || sl.space == .dst then
                newAccs := (sl, false) :: newAccs
        for bid in loadRefs do
          if let some sl := p.slotOf? bid then
            if sl.space == .l1 || sl.space == .dst then
              newAccs := (sl, false) :: newAccs
        for m in o.dst do
          if portSkip != some m.id then
            if let some sl := p.slotOf? m.id then
              if sl.space == .l1 || sl.space == .dst then
                newAccs := (sl, true) :: newAccs
        for (sl, isW) in newAccs do
          if !accessSafe vc hist role sl isW o.scope then
            return some (o.id, s!"cross-RISC data race on {repr sl.space} [0x{String.ofList (Nat.toDigits 16 sl.atAddr)}..0x{String.ofList (Nat.toDigits 16 sl.endAddr)}) in {role.name} op #{o.id}")
        for (sl, isW) in newAccs do
          hist := { idx, role, slot := sl, isWrite := isW, scope := o.scope } :: hist
        vc := vcSet vc role.toNat role.toNat idx
    idx := idx + 1
  return none

/-- Formal Race-Freedom specification: every cross-RISC conflicting L1/Dst access pair (within a trip
    and across loop backedges, including ring-credit bounds `credits ≤ depth - 1`, scalar `load_l1`
    region bounds, and Dst port serialization) is ordered by a sound synchronization chain. -/
def RaceFreedom (p : Program) : Prop :=
  checkRaceFreedomRun p = none

-- **** 7. Multi-Core Collectives, Channels & ERISC Exchange Safety ****

/-- Every enclosing region of op `o` has uniform control flow (fail-closed: unknown openers return `false`). -/
def UniformEnclosing (p : Program) (o : Op) : Bool :=
  o.scope.all fun k =>
    let opId := openerOf k
    match p.ops.find? (fun x => x.id == opId) with
    | some { kind := .range r, .. } => k ≥ 0 && !r.hasTest && r.bound.isUniform
    | some { kind := .ifOp r, .. } => r.bound.isUniform
    | _ => false

/-- True iff `o` is inside any loop whose maximum trip count exceeds 1. -/
def InsideMultiTripLoop (p : Program) (o : Op) : Bool :=
  o.scope.any fun k =>
    if k < 0 then false
    else match p.ops.find? (fun x => x.id == k) with
      | some { kind := .range r, .. } => r.bound.vmax > 1
      | _ => false

/-- Every enclosing region of `exchange` has static constant trip count (no IF, no while, vmin == vmax). -/
def StaticUniformLoopEnclosing (p : Program) (o : Op) : Bool :=
  o.scope.all fun k =>
    if k < 0 then false
    else match p.ops.find? (fun x => x.id == k) with
      | some { kind := .range r, .. } => !r.hasTest && r.bound.isUniform && (r.bound.vmin == r.bound.vmax)
      | _ => false

/-- Hardware constants for NoC multicast encoding (`tinybh/runtime/abi.py`, `fw/noc.hpp`). -/
def NIU_BIT  : Int := 16777216  -- 1 << 24 (NoC 1 selector)
def RECT_ALL : Int := 33554432  -- 1 << 25 (all active workers with quadrant exclusion)

/-- Decode a Blackhole physical Tensix coordinate `((y + 2) << 6) + x + (if x < 7 then 1 else 3)`
    back to logical `(x, y)`, rejecting DRAM columns (0, 9), L2CPU/ARC column (8), non-worker rows,
    and any inactive/harvested worker outside `[0, p.cores)`. -/
def decodePhysCoord (p : Program) (coord : Int) : Option (Nat × Nat) :=
  if coord < 0 || coord ≥ 4096 then none
  else
    let c := coord.toNat
    let px := c % 64
    let py := c / 64
    if py < 2 || py ≥ 2 + p.gridRows then none
    else
      let y := py - 2
      let x? :=
        if 1 ≤ px && px ≤ 7 then some (px - 1)
        else if 10 ≤ px && px ≤ 16 then some (px - 3)
        else none
      match x? with
      | none => none
      | some x =>
        if x < p.gridCols && x * p.gridRows + y < p.cores then some (x, y)
        else none

/-- Exact geometric verification of a Blackhole NoC multicast / barrier topology across all active workers:
    1. Valid NoC ID (`0` or `1`) matching the NIU bit in both `rect` and `target`
    2. Non-wrapping rectangles (`x0 ≤ x1 ∧ y0 ≤ y1`) containing ONLY active Tensix worker tiles
       (never touching DRAM/ARC/Ethernet/PCIe/harvested/inactive tiles, which hang broadcasts)
    3. Exact disjoint partition: NO overlapping multicast rectangles, every active worker is inside
       its own rectangle, and every tile in every rectangle agrees on `(rect, target, peers)`
    4. Exact peer count (`peers == width * height - 1` or `cores - 1` for `RECT_ALL`)
    5. Exact unique leader inside each rectangle matching `target` on every participant. -/
def checkMcastGeometry (p : Program) (noc : Nat) (leader target rect peers : Val) : Bool :=
  if noc > 1 then false
  else if !(leader.isCoreOnly && target.isCoreOnly && rect.isCoreOnly && peers.isCoreOnly) then false
  else Id.run do
    -- Store (rect, target, peers) per active worker cid
    let mut assigned : Array (Int × Int × Int) := Array.replicate p.cores (0, 0, -1)
    let mut boxes : List (Option (Nat × Nat × Nat × Nat) × Int × Int × Int) := []
    for (cid, cx, cy) in p.activeCoords do
      match leader.evalCore cid cx cy, target.evalCore cid cx cy, rect.evalCore cid cx cy, peers.evalCore cid cx cy with
      | some lv, some tv, some rv, some pv =>
        if tv < 0 || rv < 0 || pv < 0 then return false
        let tNiu := (tv / NIU_BIT) % 2
        let rNiu := (rv / NIU_BIT) % 2
        if tNiu != (noc : Int) || rNiu != (noc : Int) then return false
        -- Reject stray bits in target (only bits 0..11 + bit 24)
        if tv != (tv % 4096) + (noc : Int) * NIU_BIT then return false
        match decodePhysCoord p (tv % 4096) with
        | none => return false
        | some (tx, ty) =>
          -- Exact unique leader agreement: worker is leader iff it equals target
          let isMe := (cx == tx) && (cy == ty)
          if (lv != 0) != isMe then return false
          assigned := assigned.set! cid (rv, tv, pv)
          if rv == RECT_ALL + (noc : Int) * NIU_BIT then
            if pv != (p.cores : Int) - 1 then return false
            if !boxes.any (fun b => b.2 == (rv, tv, pv)) then
              boxes := (none, rv, tv, pv) :: boxes
          else
            -- Custom rectangle: bits 0..11 = lo, bits 12..23 = hi, bit 24 = noc, no bits >= 25
            let base := rv - (noc : Int) * NIU_BIT
            if base < 0 || base ≥ NIU_BIT then return false
            let lo := base % 4096
            let hi := base / 4096
            match decodePhysCoord p lo, decodePhysCoord p hi with
            | some (x0, y0), some (x1, y1) =>
              -- No wraparound (Start > End wraps around the torus!)
              if x0 > x1 || y0 > y1 then return false
              -- Every tile in [x0..x1] x [y0..y1] must be an active worker (x1*gridRows + y1 < cores)
              if x1 * p.gridRows + y1 ≥ p.cores then return false
              -- Current worker AND group leader must lie inside the rectangle
              if !(x0 ≤ cx && cx ≤ x1 && y0 ≤ cy && cy ≤ y1) then return false
              if !(x0 ≤ tx && tx ≤ x1 && y0 ≤ ty && ty ≤ y1) then return false
              let area : Int := ((x1 - x0 + 1) * (y1 - y0 + 1) : Nat)
              if pv != area - 1 then return false
              if !boxes.any (fun b => b.2 == (rv, tv, pv)) then
                boxes := (some (x0, y0, x1, y1), rv, tv, pv) :: boxes
            | _, _ => return false
      | _, _, _, _ => return false
    -- Verify disjoint partition: every tile inside every box agrees on that exact (rect, target, peers)
    for (box?, rv, tv, pv) in boxes do
      match box? with
      | none =>
        for cid in [:p.cores] do
          if assigned[cid]! != (rv, tv, pv) then return false
      | some (x0, y0, x1, y1) =>
        for x in [x0 : x1 + 1] do
          for y in [y0 : y1 + 1] do
            let cid := x * p.gridRows + y
            if cid ≥ p.cores || assigned[cid]! != (rv, tv, pv) then return false
    return true

/-- Check strict NIU / RISC ownership (BRISC owns NoC 0, NCRISC owns NoC 1), expected memory spaces,
    non-zero NoC transfer length (`NOC_AT_LEN_BE == 0` read hang guard), and `dmaL1Copy` physical non-overlap. -/
def checkNocOpSafe (p : Program) (o : Op) : Bool :=
  let nonEmpty (ms : List MemRef) : Bool := ms.all (fun m => m.nbytes > 0)
  let allSpace (sp : Space) (ms : List MemRef) : Bool := ms.all (fun m => m.space == sp)
  match o.kind with
  | .dmaRead =>
    o.role == some .brisc && !o.src.isEmpty && !o.dst.isEmpty &&
    allSpace .dram o.src && allSpace .l1 o.dst && nonEmpty o.src && nonEmpty o.dst
  | .dmaWrite =>
    o.role == some .ncrisc && !o.src.isEmpty && !o.dst.isEmpty &&
    allSpace .l1 o.src && allSpace .dram o.dst && nonEmpty o.src && nonEmpty o.dst
  | .dmaL1Copy =>
    o.role == some .ncrisc && nonEmpty o.src && nonEmpty o.dst &&
    match o.src, o.dst with
    | s :: _, d :: _ =>
      if s.space != .l1 || d.space != .l1 then false
      else
        let slicesDisjoint (base1 base2 : Nat) : Bool :=
          let st1 := if s.faces == 0 then 0 else s.nbytes / s.faces
          let st2 := if d.faces == 0 then 0 else d.nbytes / d.faces
          if s.offset.vmin < 0 || d.offset.vmin < 0 then false
          else
            let lo1 := base1 + s.offset.vmin.toNat * st1
            let hi1 := base1 + (s.offset.vmax.toNat + s.faces) * st1
            let lo2 := base2 + d.offset.vmin.toNat * st2
            let hi2 := base2 + (d.offset.vmax.toNat + d.faces) * st2
            hi1 ≤ lo2 || hi2 ≤ lo1
        if s.id == d.id then slicesDisjoint 0 0
        else match p.slotOf? s.id, p.slotOf? d.id with
        | some sl1, some sl2 =>
          if sl1.space != .l1 || sl2.space != .l1 || sl1.outputIdx != sl2.outputIdx then true
          else if sl1.outputIdx.isSome then true  -- distinct L1 output buffers have distinct runtime base addresses
          else if sl1.endAddr ≤ sl2.atAddr || sl2.endAddr ≤ sl1.atAddr then true
          else slicesDisjoint sl1.atAddr sl2.atAddr
        | _, _ => true  -- distinct input/scratch L1 buffers have disjoint addresses
    | _, _ => false
  | .dmaMcast m =>
    ((m.noc == 0 && o.role == some .brisc) || (m.noc == 1 && o.role == some .ncrisc)) &&
    !o.src.isEmpty && !o.dst.isEmpty && allSpace .dram o.src && allSpace .l1 o.dst && nonEmpty o.src && nonEmpty o.dst
  | .commMcast m =>
    ((m.noc == 0 && o.role == some .brisc) || (m.noc == 1 && o.role == some .ncrisc)) &&
    !o.src.isEmpty && !o.dst.isEmpty && allSpace .l1 o.src && allSpace .l1 o.dst && nonEmpty o.src && nonEmpty o.dst
  | .commBarrier _ => o.role == some .ncrisc
  | .commRoute r =>
    o.role == some .ncrisc && r.capacity > 0 &&
    match o.src, o.dst with
    | s :: _, inbox :: cnt :: _ =>
      s.space == .l1 && inbox.space == .l1 && cnt.space == .l1 &&
      s.nbytes > 0 && inbox.nbytes ≥ r.capacity * s.nbytes && cnt.nbytes ≥ 4
    | _, _ => false
  | .commSend _ | .commGather _ =>
    o.role == some .ncrisc && !o.src.isEmpty && !o.dst.isEmpty &&
    allSpace .l1 o.src && allSpace .l1 o.dst && nonEmpty o.src && nonEmpty o.dst
  | .commRemoteRead _ =>
    o.role == some .brisc && !o.src.isEmpty && !o.dst.isEmpty &&
    allSpace .l1 o.src && allSpace .l1 o.dst && nonEmpty o.src && nonEmpty o.dst
  | .commPort pt => o.role == some (if pt.isPush then .ncrisc else .brisc)
  | .commExchange _ =>
    o.role == some .ncrisc && !o.src.isEmpty && !o.dst.isEmpty &&
    allSpace .l1 o.src && allSpace .l1 o.dst && nonEmpty o.src && nonEmpty o.dst
  | _ => true

/-- Verify that `peer` structurally equals Blackhole's physical coordinate encoding
    `((py + 2) << 6) + px + (if px < 7 then 1 else 3)` (allowing constant-folded subterms). -/
private def matchesPhysEncoding (p : Program) (idxB : List (Int × Int × Int)) (rBnds : List (Int × Val))
    (env : List (Val × Int × Int)) (peer px py : Val) : Bool :=
  let physVal (x y : Int) : Int := (y + 2) * 64 + x + (if x < 7 then 1 else 3)
  if peer.isCoreOnly && px.isCoreOnly && py.isCoreOnly then
    p.activeCoords.all fun (cid, cx, cy) =>
      match peer.evalCore cid cx cy, px.evalCore cid cx cy, py.evalCore cid cx cy with
      | some pv, some xv, some yv => pv == physVal xv yv
      | _, _, _ => false
  else
    let matchYShift (v : Val) : Bool :=
      match v with
      | .binop "sll" (.binop "add" y (.const 2 _ _) _ _) (.const 6 _ _) _ _ => y.sameExpr py
      | .binop "sll" (.const y2 _ _) (.const 6 _ _) _ _ =>
        match py with | .const yv _ _ => y2 == yv + 2 | _ => false
      | .const c _ _ =>
        match py with | .const yv _ _ => c == (yv + 2) * 64 | _ => false
      | _ => false
    let matchBias (v : Val) : Bool :=
      match evalValInterval p idxB rBnds env 64 px with
      | none => false
      | some (pxLo, pxHi) =>
        match v with
        | .select (.binop "slt" x (.const 7 _ _) _ _) (.const 1 _ _) (.const 3 _ _) _ _ => x.sameExpr px
        | .const 1 _ _ => pxHi < 7
        | .const 3 _ _ => pxLo ≥ 7
        | _ => false
    let matchYPlusX (v : Val) : Bool :=
      match v with
      | .binop "add" ys x _ _ => matchYShift ys && x.sameExpr px
      | .const c _ _ =>
        match px, py with
        | .const xv _ _, .const yv _ _ => c == (yv + 2) * 64 + xv
        | _, _ => false
      | ys =>
        match px with
        | .const 0 _ _ => matchYShift ys
        | _ => false
    match peer with
    | .binop "add" yx bias _ _ => matchYPlusX yx && matchBias bias
    | _ => false

/-- Check that a `Route`'s `peer` always encodes a valid active Tensix worker inside its barrier group
    whenever `valid != 0` (covering both static core-only and dynamic `to_core` routing). -/
def checkRoutePeerValid (p : Program) (o : Op) (r : RouteInfo) : Bool :=
  if r.peer.isCoreOnly && r.valid.isCoreOnly then
    p.activeCoords.all fun (cid, cx, cy) =>
      match r.valid.evalCore cid cx cy, r.peer.evalCore cid cx cy, r.barrier.rect.evalCore cid cx cy with
      | some vv, some pv, some rv =>
        if vv == 0 then true
        else match decodePhysCoord p pv with
        | none => false
        | some (px, py) =>
          if rv == RECT_ALL + NIU_BIT then true
          else
            let base := rv - NIU_BIT
            if base < 0 || base ≥ NIU_BIT then false
            else match decodePhysCoord p (base % 4096), decodePhysCoord p (base / 4096) with
            | some (x0, y0), some (x1, y1) => x0 ≤ px && px ≤ x1 && y0 ≤ py && py ≤ y1
            | _, _ => false
      | _, _, _ => false
  else
    match r.peerX, r.peerY, scopeValContext p o.scope with
    | some px, some py, some (idxB, rBnds, env) =>
      let envValid := env ++ extractValConstraints p idxB rBnds env 64 r.valid false
      if !matchesPhysEncoding p idxB rBnds envValid r.peer px py then false
      else match evalValInterval p idxB rBnds envValid 64 px, evalValInterval p idxB rBnds envValid 64 py with
      | some (pxLo, pxHi), some (pyLo, pyHi) =>
        if pxLo < 0 || pxHi ≥ p.gridCols || pyLo < 0 || pyHi ≥ p.gridRows then false
        else
          let activeFit : Bool :=
            if pxHi * p.gridRows + pyHi < p.cores then true
            else
              let divRemFit := match px, py with
                | .binop "div" c1 (.const d1 _ _) _ _, .binop "rem" c2 (.const d2 _ _) _ _ =>
                  d1 == p.gridRows && d2 == p.gridRows && c1.sameExpr c2 &&
                  match evalValInterval p idxB rBnds envValid 64 c1 with
                  | some (cLo, cHi) => 0 ≤ cLo && cHi < p.cores
                  | none => false
                | _, _ => false
              if divRemFit then true
              else
                let flatExpr := Val.binop "add" (Val.binop "mul" px (Val.const p.gridRows 0 0) 0 0) py 0 0
                match evalValInterval p idxB rBnds envValid 64 flatExpr with
                | some (_, fHi) => fHi < p.cores
                | none => false
          if !activeFit then false
          else
            -- Verify `(px, py)` lies inside each active worker's barrier rectangle when `valid != 0`.
            p.activeCoords.all fun (cid, cx, cy) =>
              match r.barrier.rect.evalCore cid cx cy with
              | none => false
              | some rv =>
                if rv == RECT_ALL + NIU_BIT then true
                else
                  let base := rv - NIU_BIT
                  if base < 0 || base ≥ NIU_BIT then false
                  else match decodePhysCoord p (base % 4096), decodePhysCoord p (base / 4096) with
                  | some (x0, y0), some (x1, y1) =>
                    let envCore := env ++ [(Val.special "id" 0 0, Int.ofNat cid, Int.ofNat cid), (Val.special "x" 0 0, Int.ofNat cx, Int.ofNat cx), (Val.special "y" 0 0, Int.ofNat cy, Int.ofNat cy)]
                    let envCoreV := envCore ++ extractValConstraints p idxB rBnds envCore 64 r.valid false
                    match evalValInterval p idxB rBnds envCoreV 64 px, evalValInterval p idxB rBnds envCoreV 64 py with
                    | some (xLo, xHi), some (yLo, yHi) =>
                      x0 ≤ xLo && xHi ≤ x1 && y0 ≤ yLo && yHi ≤ y1
                    | _, _ => false
                  | _, _ => false
      | _, _ => false
    | _, _, _ => false

/-- Evaluate a static `Val` (core coords + enclosing static loop indices) under `env`. -/
private def evalValWithEnv (cid cx cy : Nat) (env : List (Int × Int)) : Val → Option Int
  | .const n .. => some n
  | .special "id" .. => some cid
  | .special "x" .. => some cx
  | .special "y" .. => some cy
  | .index opId .. => (env.find? (fun kv => kv.1 == opId)).map (·.2)
  | .binop op a b .. => do
    let av ← evalValWithEnv cid cx cy env a
    let bv ← evalValWithEnv cid cx cy env b
    match op with
    | "add" => some (av + bv) | "sub" => some (av - bv) | "mul" => some (av * bv)
    | "div" => if bv == 0 then none else some (av.fdiv bv)
    | "rem" => if bv == 0 then none else some (av.fmod bv)
    | "slt" => some (if av < bv then 1 else 0)
    | "eq" => some (if av == bv then 1 else 0)
    | "ne" => some (if av != bv then 1 else 0)
    | "and" => some (if av != 0 && bv != 0 then Int.ofNat (av.toNat &&& bv.toNat) else 0)
    | "or" => some (Int.ofNat (av.toNat ||| bv.toNat))
    | "xor" => some (Int.ofNat (av.toNat ^^^ bv.toNat))
    | "sll" => if bv ≥ 0 then some (av * (2 ^ bv.toNat : Int)) else none
    | "sra" => if bv ≥ 0 then some (av.fdiv (2 ^ bv.toNat : Int)) else none
    | _ => none
  | .select pr t f .. => do
    let pv ← evalValWithEnv cid cx cy env pr
    if pv != 0 then evalValWithEnv cid cx cy env t else evalValWithEnv cid cx cy env f
  | .clamp x lo hi .. => do
    let xv ← evalValWithEnv cid cx cy env x
    let lv ← evalValWithEnv cid cx cy env lo
    let hv ← evalValWithEnv cid cx cy env hi
    some (max lv (min hv xv))
  | _ => none

/-- Enumerate all static loop-index assignments for `openers` inside `scope` (bounded by `maxIters`). -/
private def enumStaticEnvs (p : Program) (scope : List Int) (openers : List Int) (maxIters : Nat := 1024) :
    Option (List (List (Int × Int))) := Id.run do
  let mut envs : List (List (Int × Int)) := [[]]
  for opId in openers.eraseDups do
    if !scope.contains opId then return none
    match p.ops.find? (fun o => o.id == opId) with
    | some { kind := .range r, .. } =>
      if r.hasTest || r.bound.vmin < 0 || r.bound.vmin != r.bound.vmax then return none
      let n := r.bound.vmin.toNat
      if envs.length * n > maxIters then return none
      let mut next : List (List (Int × Int)) := []
      for env in envs do
        for i in [:n] do
          next := ((opId, (i : Int)) :: env) :: next
      envs := next
    | _ => return none
  return some envs

/-- Check that `Send` forms an exact sender/receiver bijection across active workers on every static iteration.
    Rejects non-static (param / load_l1 / state / dynamic-loop) routing where bijection & valid coords cannot be verified. -/
def checkSendBijection (p : Program) (scope : List Int) (s : SendInfo) : Bool :=
  let validXY (x y : Int) : Bool :=
    0 ≤ x && x < p.gridCols && 0 ≤ y && y < p.gridRows && x * p.gridRows + y < p.cores
  let checkOne (env : List (Int × Int)) : Bool := Id.run do
    let mut sent : List ((Int × Int) × (Int × Int)) := []
    let mut recvd : List ((Int × Int) × (Int × Int)) := []
    for (cid, cx, cy) in p.activeCoords do
      match evalValWithEnv cid cx cy env s.sendPred, evalValWithEnv cid cx cy env s.recvPred with
      | some sp, some rp =>
        if sp != 0 then
          match evalValWithEnv cid cx cy env s.peerX, evalValWithEnv cid cx cy env s.peerY with
          | some tx, some ty =>
            if !validXY tx ty then return false
            if sent.any (fun kv => kv.1 == (tx, ty)) then return false
            sent := ((tx, ty), (cx, cy)) :: sent
          | _, _ => return false
        if rp != 0 then
          match evalValWithEnv cid cx cy env s.fromX, evalValWithEnv cid cx cy env s.fromY with
          | some sx, some sy =>
            if !validXY sx sy then return false
            recvd := ((cx, cy), (sx, sy)) :: recvd
          | _, _ => return false
      | _, _ => return false
    return sent.length == recvd.length && sent.all (fun kv => recvd.contains kv)
  if s.peerX.isCoreOnly && s.peerY.isCoreOnly && s.fromX.isCoreOnly && s.fromY.isCoreOnly &&
     s.sendPred.isCoreOnly && s.recvPred.isCoreOnly then
    checkOne []
  else
    let openers := s.peerX.indexRefs ++ s.peerY.indexRefs ++ s.fromX.indexRefs ++
                   s.fromY.indexRefs ++ s.sendPred.indexRefs ++ s.recvPred.indexRefs
    match enumStaticEnvs p scope openers with
    | none => false
    | some envs => envs.all checkOne

/-- Check that `Gather` delivers exact `count` distinct slots `0..count-1` to every active root on every static iteration.
    Rejects non-static (param / load_l1 / state / dynamic-loop) routing where counts, roots, & valid coords cannot be verified. -/
def checkGatherValid (p : Program) (scope : List Int) (g : GatherInfo) : Bool :=
  if g.count == 0 then false
  else
    let validXY (x y : Int) : Bool :=
      0 ≤ x && x < p.gridCols && 0 ≤ y && y < p.gridRows && x * p.gridRows + y < p.cores
    let checkOne (env : List (Int × Int)) : Bool := Id.run do
      let mut targets : List ((Int × Int) × List Int) := []
      for (cid, cx, cy) in p.activeCoords do
        match evalValWithEnv cid cx cy env g.pred with
        | none => return false
        | some pv =>
          if pv != 0 then
            match evalValWithEnv cid cx cy env g.rootX, evalValWithEnv cid cx cy env g.rootY, evalValWithEnv cid cx cy env g.atSlot with
            | some rx, some ry, some sl =>
              if !validXY rx ry || sl < 0 || sl ≥ g.count then return false
              let key := (rx, ry)
              match targets.find? (fun kv => kv.1 == key) with
              | some (_, slots) =>
                if slots.contains sl then return false
                targets := (key, sl :: slots) :: targets.filter (fun kv => kv.1 != key)
              | none => targets := (key, [sl]) :: targets
            | _, _, _ => return false
      if !targets.all (fun (_, slots) => slots.length == g.count) then return false
      let mut roots : List (Int × Int) := []
      for (cid, cx, cy) in p.activeCoords do
        match evalValWithEnv cid cx cy env g.isRoot with
        | none => return false
        | some rv => if rv != 0 then roots := (cx, cy) :: roots
      let tkeys := targets.map (·.1)
      return roots.length == tkeys.length && roots.all (fun r => tkeys.contains r)
    if g.rootX.isCoreOnly && g.rootY.isCoreOnly && g.atSlot.isCoreOnly && g.pred.isCoreOnly && g.isRoot.isCoreOnly then
      checkOne []
    else
      let openers := g.rootX.indexRefs ++ g.rootY.indexRefs ++ g.atSlot.indexRefs ++ g.pred.indexRefs ++ g.isRoot.indexRefs
      match enumStaticEnvs p scope openers with
      | none => false
      | some envs => envs.all checkOne

/-- Check that a `RemoteRead` op reads a buffer published by a prior top-level `Barrier`
    and targets a valid active Tensix worker coordinate inside that publishing barrier's group on NoC 0. -/
def checkRemoteReadPublished (p : Program) (targetOp : Op) (rr : RemoteReadInfo) : Bool :=
  if !rr.peer.isCoreOnly then false
  else
    let peerInBarrier (b : BarrierInfo) : Bool :=
      p.activeCoords.all fun (cid, cx, cy) =>
        match rr.peer.evalCore cid cx cy, b.rect.evalCore cid cx cy with
        | some pv, some rv =>
          match decodePhysCoord p pv with
          | none => false
          | some (px, py) =>
            if rv == RECT_ALL + NIU_BIT then true
            else
              let base := rv - NIU_BIT
              if base < 0 || base ≥ NIU_BIT then false
              else match decodePhysCoord p (base % 4096), decodePhysCoord p (base / 4096) with
              | some (x0, y0), some (x1, y1) => x0 ≤ px && px ≤ x1 && y0 ≤ py && py ≤ y1
              | _, _ => false
        | _, _ => false
    match targetOp.src with
    | [] => false
    | x :: _ =>
      let rec seenBarrierBefore : List Op → Bool
        | [] => false
        | o :: rest =>
          if o.id == targetOp.id then false
          else
            let publishes := match o.kind with
              | .commBarrier b => o.scope.isEmpty && o.src.any (fun m => m.id == x.id) && peerInBarrier b
              | _ => false
            publishes || seenBarrierBefore rest
      seenBarrierBefore p.ops

/-- Symbolic Petri-net replay for bounded FIFO channels (`Push`/`Pop`) + collective rendezvous across all workers. -/
private inductive ChanEvent where
  | rendezvous (opId : Int)
  | port (bufId : Int) (srcCid dstCid : Nat) (isPush : Bool) (depth : Nat)
  deriving BEq, Repr

private def isCollectiveOrPort : OpKind → Bool
  | .commPort _ | .commBarrier _ | .dmaMcast _ | .commMcast _
  | .commSend _ | .commGather _ | .commRoute _ | .commExchange _ => true
  | _ => false

/-- Check that the declared channel topology (`sources → targets`) across all ports is a DAG. -/
def checkChannelTopologyAcyclic (p : Program) : Bool := Id.run do
  let mut edges : List (Nat × Nat) := []
  for o in p.ops do
    if let .commPort pt := o.kind then
      for s in pt.sources do
        for t in pt.targets do
          if !edges.contains (s, t) then
            edges := (s, t) :: edges
  if edges.isEmpty then return true
  let n := p.cores
  let mut rank : Array Nat := Array.replicate n 0
  let mut changed := true
  let mut step := 0
  while changed && step < n do
    changed := false
    step := step + 1
    for (u, v) in edges do
      if u ≥ n || v ≥ n then return false
      if rank[v]! ≤ rank[u]! then
        rank := rank.set! v (rank[u]! + 1)
        changed := true
  return edges.all fun (u, v) => u < n && v < n && rank.getD u 0 < rank.getD v 0

private def splitRangeBody (depth : Nat) (acc : List Op) : List Op → Option (List Op × List Op)
  | [] => none
  | x :: xs' =>
    match x.kind with
    | .range _ | .ifOp _ => splitRangeBody (depth + 1) (x :: acc) xs'
    | .endOp _ =>
      if depth == 0 then some (acc.reverse, xs')
      else splitRangeBody (depth - 1) (x :: acc) xs'
    | _ => splitRangeBody depth (x :: acc) xs'

private def splitIfBody (depth : Nat) (inElse : Bool) (tAcc eAcc : List Op) : List Op → Option (List Op × List Op × List Op)
  | [] => none
  | x :: xs' =>
    match x.kind with
    | .range _ | .ifOp _ =>
      if inElse then splitIfBody (depth + 1) true tAcc (x :: eAcc) xs'
      else splitIfBody (depth + 1) false (x :: tAcc) eAcc xs'
    | .elseOp _ =>
      if depth == 0 then splitIfBody 0 true tAcc eAcc xs'
      else if inElse then splitIfBody depth true tAcc (x :: eAcc) xs'
      else splitIfBody depth false (x :: tAcc) eAcc xs'
    | .endOp _ =>
      if depth == 0 then some (tAcc.reverse, eAcc.reverse, xs')
      else if inElse then splitIfBody (depth - 1) true tAcc (x :: eAcc) xs'
      else splitIfBody (depth - 1) false (x :: tAcc) eAcc xs'
    | _ =>
      if inElse then splitIfBody depth true tAcc (x :: eAcc) xs'
      else splitIfBody depth false (x :: tAcc) eAcc xs'

/-- Collect per-worker sequence of channel & collective events by symbolically unrolling constant-bounded scopes. -/
def collectWorkerEvents (p : Program) (cid : Nat) : Except String (List ChanEvent) :=
  let (cx, cy) := p.coreCoord cid
  let rec walkOps (fuel : Nat) (ops : List Op) (env : List (Int × Int)) : Except String (List ChanEvent) :=
    match fuel with
    | 0 => .error "channel loop nesting exceeded verification depth"
    | fuel' + 1 => Id.run do
      let mut xs := ops
      let mut out : List ChanEvent := []
      while !xs.isEmpty do
        match xs with
        | [] => break
        | o :: rest =>
          match o.kind with
          | .range r =>
            match splitRangeBody 0 [] rest with
            | none => return .error "unbalanced RANGE around channel"
            | some (body, after) =>
              xs := after
              let hasChan := body.any (fun x => isCollectiveOrPort x.kind)
              if hasChan then
                if r.hasTest then return .error "channel control flow must be static per worker"
                match evalValWithEnv cid cx cy env r.bound with
                | none => return .error "channel control flow must be static per worker"
                | some n =>
                  if n < 0 then return .error "negative channel loop bound"
                  for i in [:n.toNat] do
                    match walkOps fuel' body ((r.opener, (i : Int)) :: env) with
                    | .ok sub => out := out ++ sub
                    | .error e => return .error e
          | .ifOp r =>
            match splitIfBody 0 false [] [] rest with
            | none => return .error "unbalanced IF around channel"
            | some (tBody, eBody, after) =>
              xs := after
              let hasChan := (tBody ++ eBody).any (fun x => isCollectiveOrPort x.kind)
              if hasChan then
                match evalValWithEnv cid cx cy env r.bound with
                | none => return .error "channel control flow must be static per worker"
                | some pv =>
                  let chosen := if pv != 0 then tBody else eBody
                  match walkOps fuel' chosen env with
                  | .ok sub => out := out ++ sub
                  | .error e => return .error e
          | .commPort pt =>
            xs := rest
            match evalValWithEnv cid cx cy env pt.peer with
            | none => return .error "channel peers must be static per worker and iteration"
            | some peerVal =>
              if peerVal < 0 then return .error "channel peer outside the declared roles"
              let peerCid := peerVal.toNat
              let allowed := if pt.isPush then pt.sources.contains cid && pt.targets.contains peerCid
                             else pt.targets.contains cid && pt.sources.contains peerCid
              if !allowed then return .error s!"channel {cid} <-> {peerCid} outside the declared roles"
              let (sCid, dCid) := if pt.isPush then (cid, peerCid) else (peerCid, cid)
              out := out ++ [ChanEvent.port pt.bufId sCid dCid pt.isPush pt.depth]
          | k =>
            xs := rest
            if isCollectiveOrPort k then
              out := out ++ [ChanEvent.rendezvous o.id]
      return .ok out
  walkOps 64 p.ops []

/-- Petri-net replay of all workers' channel + collective traces proving DAG topology, no deadlock,
    no underflow/overflow, and complete drain. -/
def checkChannelReplay (p : Program) : Except String Unit :=
  let hasPorts := p.ops.any fun o => match o.kind with | .commPort _ => true | _ => false
  if !hasPorts then .ok ()
  else if !checkChannelTopologyAcyclic p then .error "cyclic channel graph"
  else Id.run do
    let mut queues : Array (List ChanEvent) := #[]
    for cid in [:p.cores] do
      match collectWorkerEvents p cid with
      | .ok evs => queues := queues.push evs
      | .error e => return .error e
    let mut counts : List ((Int × Nat × Nat) × Nat) := []
    let getCnt (cs : List ((Int × Nat × Nat) × Nat)) (k : Int × Nat × Nat) : Nat :=
      (cs.find? (fun kv => kv.1 == k)).map (·.2) |>.getD 0
    let setCnt (cs : List ((Int × Nat × Nat) × Nat)) (k : Int × Nat × Nat) (v : Nat) :=
      (k, v) :: cs.filter (fun kv => kv.1 != k)
    let mut fuel := (queues.foldl (fun acc q => acc + q.length) 0) + 1
    while fuel > 0 && queues.any (fun q => !q.isEmpty) do
      fuel := fuel - 1
      let allRendezvous : Bool :=
        match queues[0]? with
        | some (ChanEvent.rendezvous bid :: _) =>
          queues.all fun q => match q with | ChanEvent.rendezvous b :: _ => b == bid | _ => false
        | _ => false
      if allRendezvous == true then
        queues := queues.map fun q => q.tail
      else
        let mut progress := false
        for cid in [:queues.size] do
          match queues[cid]! with
          | ChanEvent.port bid sc dc isPush depth :: rest =>
            let key := (bid, sc, dc)
            let c := getCnt counts key
            if isPush && c < depth then
              counts := setCnt counts key (c + 1)
              queues := queues.set! cid rest
              progress := true
            else if !isPush && c > 0 then
              counts := setCnt counts key (c - 1)
              queues := queues.set! cid rest
              progress := true
          | _ => pure ()
        if !progress then return .error "unmatched push/pop or channel deadlock"
    if !queues.all (fun q => q.isEmpty) then return .error "unmatched push/pop or channel deadlock"
    if !counts.all (fun kv => kv.2 == 0) then return .error "unmatched channel push"
    return .ok ()

def CollectiveSafety (p : Program) : Prop :=
  (∀ o ∈ p.ops, checkNocOpSafe p o = true) ∧
  (∀ o ∈ p.ops,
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
    | _ => True)

def ChannelSafety (p : Program) : Prop :=
  checkChannelReplay p = .ok ()

def ExchangeSafety (p : Program) : Prop :=
  (∀ o ∈ p.ops, match o.kind with
    | .commExchange nb => nb > 0 ∧ StaticUniformLoopEnclosing p o = true
    | _ => True) ∧
  (∀ o1 ∈ p.ops, ∀ o2 ∈ p.ops, match o1.kind, o2.kind with
    | .commExchange n1, .commExchange n2 => n1 = n2
    | _, _ => True)

/-- Complete formal safety predicate for a Stage-4 Blackhole KernelProgram. -/
structure Safe (p : Program) : Prop where
  regions     : RegionsWF p
  dvalid      : DValidSafety p
  bounds      : BoundsSafety p
  syncs       : SyncSafety p
  races       : RaceFreedom p
  collectives : CollectiveSafety p
  channels    : ChannelSafety p
  exchange    : ExchangeSafety p

end Blackhole
