/-
  Formal operational semantics & safety specification (`Safe p : Prop`) for Blackhole Stage-4 IR.
-/
import Blackhole.IR

namespace Blackhole

def elseTag (k : Int) : Int := -k - 1

-- **** 1. Marked-Graph / KPN Deadlock-Freedom Theory ****

structure WEdge where
  u : Nat
  v : Nat
  w : Nat
  deriving DecidableEq, Repr

inductive NonEmptyPath (edges : List WEdge) : Nat → Nat → Nat → Prop where
  | single {e : WEdge} : e ∈ edges → NonEmptyPath edges e.u e.v e.w
  | cons {e : WEdge} {z cost : Nat} : e ∈ edges → NonEmptyPath edges e.v z cost → NonEmptyPath edges e.u z (e.w + cost)

def DeadlockFreeGraph (edges : List WEdge) : Prop :=
  ∀ v cost, NonEmptyPath edges v v cost → cost > 0

theorem rank_increases_on_zero_path {edges : List WEdge} {rank : Nat → Nat}
    (hRank : ∀ e ∈ edges, e.w = 0 → rank e.u < rank e.v)
    {u v cost : Nat} (hp : NonEmptyPath edges u v cost) (h0 : cost = 0) :
    rank u < rank v := by
  induction hp with
  | single he => exact hRank _ he h0
  | cons he _ ih =>
    exact Nat.lt_trans (hRank _ he (Nat.eq_zero_of_add_eq_zero_right h0)) (ih (Nat.eq_zero_of_add_eq_zero_left h0))

theorem deadlockFree_of_rank (edges : List WEdge) (rank : Nat → Nat)
    (hRank : ∀ e ∈ edges, e.w = 0 → rank e.u < rank e.v) :
    DeadlockFreeGraph edges := by
  intro v cost hcyc
  cases h : cost with
  | zero => exact False.elim (Nat.lt_irrefl (rank v) (rank_increases_on_zero_path hRank hcyc h))
  | succ k => exact Nat.succ_pos k

def ValidReturnPath (edges : List WEdge) : Nat → Nat → List WEdge → Nat → Prop
  | u, v, [], 0 => u = v
  | u, v, e :: es, cost => e ∈ edges ∧ e.u = u ∧ ∃ rest, cost = e.w + rest ∧ ValidReturnPath edges e.v v es rest
  | _, _, [], _ + 1 => False

-- **** 2. Exact SrcA / SrcB DValid State Machine ****

structure DValidState where
  bankA : Option Int := none
  bankB : Option Int := none
  deriving DecidableEq, Repr

def dvalidStep (st : DValidState) (o : Op) : Option DValidState :=
  match o.kind with
  | .unpack .srcA _ => match st.bankA, o.dst with | none, d :: _ => some { st with bankA := some d.id } | _, _ => none
  | .unpack .srcB _ => match st.bankB, o.dst with | none, d :: _ => some { st with bankB := some d.id } | _, _ => none
  | .fpu "widen" _ => match st.bankA, o.src with | some b, s :: _ => if b == s.id then some { st with bankA := none } else none | _, _ => none
  | .fpu "widen_b" _ => match st.bankB, o.src with | some b, s :: _ => if b == s.id then some { st with bankB := none } else none | _, _ => none
  | .fpu _ rel =>
    let ok := o.src.all fun s => match s.space with | .srcA => st.bankA == some s.id | .srcB => st.bankB == some s.id | _ => true
    if ok then some ⟨if (rel &&& 1) != 0 then none else st.bankA, if (rel &&& 2) != 0 then none else st.bankB⟩ else none
  | .range _ | .ifOp _ | .elseOp _ | .endOp _ => if st.bankA.isNone && st.bankB.isNone then some st else none
  | _ => some st

def dvalidRun : DValidState → List Op → Option DValidState
  | st, [] => some st
  | st, o :: os => dvalidStep st o >>= fun st' => dvalidRun st' os

def DValidSafety (p : Program) : Prop := dvalidRun {} p.ops = some {}

-- **** 3. Structured Control Flow & Region Balance ****

def checkRegionStack : List (Int × Bool) → List Op → Bool
  | stack, [] => stack.isEmpty
  | stack, o :: os =>
    match o.kind with
    | .range r => r.bound.vmin ≥ 0 && r.bound.vmin ≤ r.bound.vmax && r.bound.vmax < 2147483648 && checkRegionStack ((r.opener, true) :: stack) os
    | .ifOp r => checkRegionStack ((r.opener, false) :: stack) os
    | .elseOp op => match stack with | (top, false) :: rest => top == op && checkRegionStack ((elseTag op, false) :: rest) os | _ => false
    | .endOp op => match stack with | (top, _) :: rest => openerOf top == op && checkRegionStack rest os | _ => false
    | _ => checkRegionStack stack os

def opIdsUnique (ops : List Op) : Bool :=
  let ids := ops.map (·.id); ids.eraseDups.length == ids.length

def RegionsWF (p : Program) : Prop :=
  p.cores > 0 ∧ p.gridCols > 0 ∧ p.gridRows > 0 ∧ p.cores ≤ p.gridCols * p.gridRows ∧
  p.streams.size = 5 ∧ opIdsUnique p.ops = true ∧ checkRegionStack [] p.ops = true ∧
  (∀ r ∈ ALL_ROLES, checkRegionStack [] (p.streams.getD r.toNat []) = true)

-- **** 4. Memory & Control Region Bounds Safety ****

def computeCtrlEnd (p : Program) : Nat := Id.run do
  let mut ctrl : Nat := KERNEL_CTRL
  for o in p.ops do
    if let .sync s := o.kind then if s.via == .counter then ctrl := max ctrl (s.slot + 16)
  if p.ops.any (fun o => match o.kind with | .commRemoteRead _ => true | _ => false) then ctrl := ctrl + 16
  for o in p.ops do
    match o.kind with
    | .commBarrier _ | .commMcast _ | .commSend _ | .commGather _ => ctrl := ctrl + 32
    | .dmaMcast _ =>
      let depth := (o.dst.head?.bind fun d => p.slotOf? d.id).map (·.depth) |>.getD 1
      ctrl := ctrl + 16 * (1 + depth)
    | _ => pure ()
  return ctrl

def RV32_MIN : Int := -2147483648
def RV32_MAX : Int := 2147483647

def bitMaskHi (n : Nat) : Int :=
  let rec go : Nat → Nat → Nat | 0, p => p - 1 | fuel + 1, p => if p > n then p - 1 else go fuel (p * 2)
  Int.ofNat (go 33 1)

def opValsOuter (o : Op) : List Val :=
  let bVals (b : BarrierInfo) := [b.leader, b.target, b.rect, b.peers]
  (o.src ++ o.dst).map (·.offset) ++ match o.kind with
    | .dmaMcast m | .commMcast m => bVals m.barrier
    | .commSend s => [s.peerX, s.peerY, s.fromX, s.fromY, s.sendPred, s.recvPred]
    | .commGather g => [g.rootX, g.rootY, g.atSlot, g.pred, g.isRoot]
    | .commBarrier b => bVals b
    | .commRemoteRead peer => [peer]
    | .scalarStore idx val => [idx, val]
    | .scalarStep _ vals => vals
    | .sfpu sc => sc.toList
    | .pack acc => acc.toList
    | .range r | .ifOp r => r.bound :: r.scalars
    | _ => []

def opVals (o : Op) : List Val :=
  opValsOuter o ++ match o.kind with | .range r => r.test.toList | _ => []

def opLoadRefs (o : Op) : List Int := (opVals o).flatMap Val.loadRefs
def opLoadVals (o : Op) : List LoadVal := (opVals o).flatMap Val.loadVals

private def evalShardAddRange (p : Program) (coreExpr boundExpr : Val) : Option (Int × Int) := Id.run do
  let mut res : Option (Int × Int) := none
  for (cid, cx, cy) in p.activeCoords do
    match coreExpr.eval cid cx cy, boundExpr.eval cid cx cy with
    | some s, some b =>
      if b > 0 then
        let (x0, x1) := (s, s + b - 1)
        res := some (match res with | none => (x0, x1) | some (lo, hi) => (min lo x0, max hi x1))
    | _, _ => return none
  return res

private def applyEnvConstraints (env : List (Val × Int × Int)) (v : Val) (lo hi : Int) : Int × Int :=
  env.foldl (fun (cLo, cHi) (ev, eLo, eHi) => if ev.sameExpr v then (max cLo eLo, min cHi eHi) else (cLo, cHi)) (lo, hi)

private def evalCoreRangeUnder (p : Program) (env : List (Val × Int × Int)) (v : Val) : Option (Int × Int) := Id.run do
  let coreConds := env.filter (fun (ev, _, _) => ev.isCoreOnly)
  let mut condRes : Option (Int × Int) := none
  let mut allRes : Option (Int × Int) := none
  let ext (cur : Option (Int × Int)) (x : Int) := some (match cur with | none => (x, x) | some (lo, hi) => (min lo x, max hi x))
  for (cid, cx, cy) in p.activeCoords do
    let ok := coreConds.all fun (ev, eLo, eHi) => match ev.eval cid cx cy with | some x => eLo ≤ x && x ≤ eHi | none => true
    match v.eval cid cx cy with
    | none => return none
    | some x =>
      allRes := ext allRes x
      if ok then condRes := ext condRes x
  return condRes.orElse (fun _ => allRes)

private def minMax4 (a b c d : Int) : Int × Int := (min (min a b) (min c d), max (max a b) (max c d))

mutual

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
      | .param idx _ _ _ => p.params[idx]?.bind fun (lo, hi) => if lo ≤ hi && RV32_MIN ≤ lo && hi ≤ RV32_MAX then some (lo, hi) else none
      | .index opener _ _ => (idxB.find? (·.1 == opener)).map (·.2)
      | .loadL1 _ bufOff idx _ _ _ => do
        let _ ← evalValInterval p idxB rangeBounds env fuel bufOff
        let _ ← evalValInterval p idxB rangeBounds env fuel idx
        some (RV32_MIN, RV32_MAX)
      | .state opener _ _ _ => if idxB.any (·.1 == opener) then some (RV32_MIN, RV32_MAX) else none
      | .result _ _ _ _ => some (RV32_MIN, RV32_MAX)
      | .clamp x lo hi _ _ => do
        let (xLo, xHi) ← evalValInterval p idxB rangeBounds env fuel x
        let (lLo, lHi) ← evalValInterval p idxB rangeBounds env fuel lo
        let (hLo, hHi) ← evalValInterval p idxB rangeBounds env fuel hi
        if lHi > hLo then none else some (max lLo (min hHi xLo), min hHi (max lLo xHi))
      | .select cond t f _ _ => do
        let (cLo, cHi) ← evalValInterval p idxB rangeBounds env fuel cond
        if cLo == cHi then evalValInterval p idxB rangeBounds env fuel (if cLo != 0 then t else f)
        else
          let envT := env ++ extractValConstraints p idxB rangeBounds env fuel cond false
          let envF := env ++ extractValConstraints p idxB rangeBounds env fuel cond true
          let (tLo, tHi0) ← evalValInterval p idxB rangeBounds envT fuel t
          let (fLo, fHi) ← evalValInterval p idxB rangeBounds envF fuel f
          let rec stripAnd : Val → Val | .binop "and" _ r _ _ => stripAnd r | x => x
          let tHi := match stripAnd cond with
            | .binop "slt" lhs rhs _ _ =>
              if lhs.sameExpr t then
                match evalValInterval p idxB rangeBounds envT fuel rhs with
                | some (_, rhsHi) =>
                  let step : Int := match t with | .binop "mul" _ (.const s _ _) _ _ => if s > 0 then s else 1 | _ => 1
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
            let shardFor (coreE : Val) (opener : Int) :=
              if coreE.isCoreOnly then (rangeBounds.find? (·.1 == opener)).bind fun (_, bnd) => if bnd.isCoreOnly then evalShardAddRange p coreE bnd else none else none
            let shard? := match a, b with
              | coreE, .index op _ _ => shardFor coreE op
              | .index op _ _, coreE => shardFor coreE op
              | _, _ => none
            let (lo1, hi1) := match shard? with | some (sLo, sHi) => (max (aLo + bLo) sLo, min (aHi + bHi) sHi) | none => (aLo + bLo, aHi + bHi)
            let hi2 := match a, b with
              | base, .index opener _ _ =>
                match rangeBounds.find? (·.1 == opener) with
                | some (_, .binop "sub" m subBase _ _) =>
                  if subBase.sameExpr base then (evalValInterval p idxB rangeBounds env fuel m).map (fun (_, mHi) => min hi1 (mHi - 1)) |>.getD hi1 else hi1
                | _ => hi1
              | _, _ => hi1
            some (lo1, hi2)
          | "sub" => some (aLo - bHi, aHi - bLo)
          | "mul" => some (minMax4 (aLo * bLo) (aLo * bHi) (aHi * bLo) (aHi * bHi))
          | "div" => if aLo < 0 || bLo ≤ 0 then none else some (aLo.fdiv bHi, aHi.fdiv bLo)
          | "rem" => if aLo < 0 || bLo ≤ 0 then none else some (0, min aHi (bHi - 1))
          | "slt" => some (if aHi < bLo then (1, 1) else if aLo ≥ bHi then (0, 0) else (0, 1))
          | "eq" => some (if aLo == aHi && bLo == bHi && aLo == bLo then (1, 1) else if aHi < bLo || bHi < aLo then (0, 0) else (0, 1))
          | "ne" => some (if aLo == aHi && bLo == bHi && aLo == bLo then (0, 0) else if aHi < bLo || bHi < aLo then (1, 1) else (0, 1))
          | "and" => some (if aLo < 0 || bLo < 0 then (RV32_MIN, RV32_MAX) else (0, min aHi bHi))
          | "or" | "xor" => some (if aLo < 0 || bLo < 0 then (RV32_MIN, RV32_MAX) else (0, bitMaskHi (max aHi bHi).toNat))
          | "sll" =>
            if bLo < 0 || bHi ≥ 32 then none
            else let (pLo, pHi) := ((2 ^ bLo.toNat : Int), (2 ^ bHi.toNat : Int)); some (minMax4 (aLo * pLo) (aLo * pHi) (aHi * pLo) (aHi * pHi))
          | "sra" =>
            if bLo < 0 || bHi ≥ 32 then none
            else let (pLo, pHi) := ((2 ^ bLo.toNat : Int), (2 ^ bHi.toNat : Int)); some (minMax4 (aLo.fdiv pLo) (aLo.fdiv pHi) (aHi.fdiv pLo) (aHi.fdiv pHi))
          | _ => none
        rawBin?.bind fun (lo, hi) => if lo < RV32_MIN || hi > RV32_MAX then (if v.hasState then some (RV32_MIN, RV32_MAX) else none) else some (lo, hi)
    raw?.map fun (lo, hi) => let (lo', hi') := applyEnvConstraints env v lo hi; if lo' ≤ hi' then (lo', hi') else (lo, hi)

def extractValConstraints (p : Program) (idxB : List (Int × Int × Int)) (rangeBounds : List (Int × Val))
    (env : List (Val × Int × Int)) : Nat → Val → Bool → List (Val × Int × Int)
  | 0, _, _ => []
  | fuel + 1, .binop "xor" (.binop "slt" a b _ _) (.const 1 _ _) _ _, neg =>
    extractValConstraints p idxB rangeBounds env fuel (.binop "slt" a b 0 1) (!neg)
  | fuel + 1, pred, false =>
    match pred with
    | .binop "and" a b _ _ => extractValConstraints p idxB rangeBounds env fuel a false ++ extractValConstraints p idxB rangeBounds env fuel b false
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
          | .special "x" _ _ => if p.gridRows > 0 then base ++ [(.special "id" 0 0, 0, Int.ofNat (p.gridRows - 1))] else base
          | .binop "div" u d _ _ => (evalValInterval p idxB rangeBounds env fuel d).map (fun (_, dHi) => base ++ [(u, 0, dHi - 1)]) |>.getD base
          | _ => base
        else base
      | _, _ => []
    | _ => []
  | fuel + 1, pred, true =>
    match pred with
    | .binop "slt" a b _ _ =>
      match evalValInterval p idxB rangeBounds env fuel a, evalValInterval p idxB rangeBounds env fuel b with
      | some (_, aHi), some (bLo, _) => [(a, bLo, aHi), (b, bLo, aHi)]
      | _, _ => []
    | .binop "ne" a b _ _ =>
      match evalValInterval p idxB rangeBounds env fuel a, evalValInterval p idxB rangeBounds env fuel b with
      | some (aLo, aHi), some (bLo, bHi) => [(a, bLo, bHi), (b, aLo, aHi)]
      | _, _ => []
    | _ => []

end

def scopeValContext (p : Program) (scope : List Int) :
    Option (List (Int × Int × Int) × List (Int × Val) × List (Val × Int × Int)) := Id.run do
  let mut idxB : List (Int × Int × Int) := []
  let mut rBnds : List (Int × Val) := []
  let mut env : List (Val × Int × Int) := []
  for k in scope do
    match p.ops.find? (·.id == openerOf k) with
    | some { kind := .range r, .. } =>
      if k < 0 then return none
      match evalValInterval p idxB rBnds env 64 r.bound with
      | some (bLo, bHi) =>
        if bLo < 0 || bLo > bHi || bHi > RV32_MAX then return none
        idxB := (r.opener, 0, max 0 (bHi - 1)) :: idxB
        rBnds := (r.opener, r.bound) :: rBnds
      | none => return none
    | some { kind := .ifOp r, .. } => env := env ++ extractValConstraints p idxB rBnds env 64 r.bound (k < 0)
    | _ => return none
  return some (idxB, rBnds, env)

def checkOpValsSound (p : Program) (o : Op) : Bool :=
  let okOne (idxB : List (Int × Int × Int)) (rBnds : List (Int × Val)) (env : List (Val × Int × Int)) (v : Val) : Bool :=
    match evalValInterval p idxB rBnds env 64 v with
    | some (lo, hi) => v.vmin ≤ lo && hi ≤ v.vmax && v.vmin ≤ v.vmax
    | none => false
  let checkVal (idxB : List (Int × Int × Int)) (rBnds : List (Int × Val)) (env : List (Val × Int × Int)) (v : Val) : Bool :=
    okOne idxB rBnds env v && v.loadVals.all (fun lv => okOne idxB rBnds env lv.offset && okOne idxB rBnds env lv.idx)
  match scopeValContext p o.scope with
  | none => false
  | some (idxB, rBnds, env) =>
    (opValsOuter o).all (checkVal idxB rBnds env) && match o.kind with
      | .range r => match r.test with
        | none => !r.hasTest
        | some tv => match evalValInterval p idxB rBnds env 64 r.bound with
          | some (bLo, bHi) =>
            if bLo < 0 || bLo > bHi || bHi > RV32_MAX then false
            else
              let tvReads := tv.loadRefs
              let immutable := p.ops.all fun o2 => !o2.scope.contains r.opener || o2.dst.all (fun d => !tvReads.contains d.id)
              checkVal ((r.opener, 0, max 0 (bHi - 1)) :: idxB) ((r.opener, r.bound) :: rBnds) env tv && immutable
          | none => false
      | _ => true

def checkLoadValBounds (p : Program) (lv : LoadVal) : Bool :=
  match p.rootNbytes? lv.bufId with
  | none => false
  | some nb =>
    let extWords := nb / 4
    extWords > 0 && 0 ≤ lv.offset.vmin && 0 ≤ lv.idx.vmin && lv.offset.vmax * (lv.strideWords : Int) + lv.idx.vmax < (extWords : Int)

def slotInBounds (p : Program) (s : Slot) : Bool :=
  match s.space with
  | .l1 => s.outputIdx.isSome || (DATA_BASE ≤ s.atAddr && s.endAddr ≤ p.l1Limit && p.l1Limit ≤ L1_END)
  | .dst => s.endAddr ≤ DST_ROWS
  | .dram | .srcA | .srcB => true

def memRefInBounds (p : Program) (m : MemRef) : Bool :=
  match p.rootNbytes? m.id with
  | some rootNb =>
    m.faces > 0 && m.nbytes > 0 && m.nbytes % m.faces == 0 && 0 ≤ m.offset.vmin &&
    (m.offset.vmax + (m.faces : Int)) * ((m.nbytes / m.faces : Nat) : Int) ≤ (rootNb : Int)
  | none => false

def scalarStoreInBounds (p : Program) (o : Op) : Bool :=
  match o.kind, o.dst with
  | .scalarStore idx _, d :: _ =>
    match p.rootNbytes? d.id with
    | some nb =>
      d.space == .l1 && d.faces > 0 && nb ≥ 4 && 0 ≤ d.offset.vmin && 0 ≤ idx.vmin &&
      d.offset.vmax * ((d.nbytes / d.faces / 4 : Nat) : Int) + idx.vmax < ((nb / 4 : Nat) : Int)
    | none => false
  | .scalarStore _ _, [] => false
  | _, _ => true

def opBoundsOk (p : Program) (o : Op) : Bool :=
  checkOpValsSound p o && o.src.all (memRefInBounds p) && o.dst.all (memRefInBounds p) &&
  (opLoadVals o).all (checkLoadValBounds p) && scalarStoreInBounds p o

def BoundsSafety (p : Program) : Prop :=
  computeCtrlEnd p ≤ KERNEL_CTRL + CTRL_MAX ∧
  (∀ s ∈ p.placement, slotInBounds p s = true) ∧
  (∀ o ∈ p.ops, opBoundsOk p o = true)

-- **** 5. Intra-Core SYNC Safety ****

def buildSyncGraph (p : Program) (targetScope : List Int) : List WEdge :=
  let stride := p.ops.length + 1
  let nodeId (r : Role) (idx : Nat) : Nat := r.toNat * stride + idx
  let progEdges := ALL_ROLES.flatMap fun r =>
    let rec link : List (Op × Nat) → List WEdge
      | (_, i) :: (o2, j) :: rest => ⟨nodeId r i, nodeId r j, 0⟩ :: link ((o2, j) :: rest)
      | _ => []
    link ((p.streams.getD r.toNat []).zipIdx.filter (fun (o, _) => o.scope == targetScope))
  let syncEdges := p.ops.flatMap fun o =>
    if o.scope != targetScope then [] else match o.kind with
    | .sync s =>
      match (p.streams.getD s.src.toNat []).zipIdx.find? (·.1.id == o.id),
            (p.streams.getD s.dst.toNat []).zipIdx.find? (·.1.id == o.id) with
      | some (_, sp), some (_, dp) => [⟨nodeId s.src sp, nodeId s.dst dp, s.credits⟩]
      | _, _ => []
    | _ => []
  let dvalidEdges := p.ops.flatMap fun o =>
    if o.scope != targetScope then [] else match o.kind with
    | .fpu _ _ =>
      match (p.streams.getD Role.trisc1.toNat []).zipIdx.find? (·.1.id == o.id) with
      | none => []
      | some (_, dp) =>
        o.src.flatMap fun m =>
          if m.space != .srcA && m.space != .srcB then []
          else match (p.streams.getD Role.trisc0.toNat []).zipIdx.find? (fun (x, _) => x.scope == targetScope && x.dst.any (·.id == m.id)) with
            | some (_, sp) => [⟨nodeId .trisc0 sp, nodeId .trisc1 dp, 0⟩, ⟨nodeId .trisc1 dp, nodeId .trisc0 sp, DVALID_SKEW⟩]
            | none => []
    | _ => []
  progEdges ++ syncEdges ++ dvalidEdges

def scopeRoleEdges (p : Program) (targetScope : List Int) : List WEdge :=
  p.ops.flatMap fun o =>
    if o.scope != targetScope then [] else match o.kind with
    | .sync s => [⟨s.src.toNat, s.dst.toNat, s.credits⟩]
    | .unpack .srcA _ | .unpack .srcB _ => [⟨Role.trisc0.toNat, Role.trisc1.toNat, 0⟩, ⟨Role.trisc1.toNat, Role.trisc0.toNat, DVALID_SKEW⟩]
    | _ => []

def scopeTrips (p : Program) (scope : List Int) : Nat :=
  scope.foldl (fun acc k =>
    if k < 0 then acc else match p.ops.find? (·.id == k) with
      | some { kind := .range r, .. } => acc * r.bound.vmax.toNat | _ => acc) 1

def syncSlotsCollide (a b : SyncInfo) : Bool :=
  match a.via, b.via with
  | .sem, .sem => a.slot == b.slot
  | .counter, .counter => a.slot < b.slot + 16 && b.slot < a.slot + 16
  | _, _ => false

def syncSlotsDisjoint : List Op → Bool
  | [] => true
  | o :: rest =>
    (match o.kind with | .sync s1 => rest.all (fun o2 => match o2.kind with | .sync s2 => !syncSlotsCollide s1 s2 | _ => true) | _ => true) &&
    syncSlotsDisjoint rest

def SyncSafety (p : Program) : Prop :=
  syncSlotsDisjoint p.ops = true ∧
  (∀ o ∈ p.ops, match o.kind with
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
    | _ => True) ∧
  (∀ sc ∈ (p.ops.map (·.scope)), DeadlockFreeGraph (buildSyncGraph p sc))

-- **** 6. Cross-RISC Shared-Memory Race Freedom ****

def slotsOverlap (a b : Slot) : Bool :=
  a.space == b.space && (a.space == .l1 || a.space == .dst) && a.outputIdx == b.outputIdx && a.atAddr < b.endAddr && b.atAddr < a.endAddr

def mutuallyExclusive : List Int → List Int → Bool
  | x :: xs, y :: ys => if x == y then mutuallyExclusive xs ys else x == elseTag y
  | _, _ => false

abbrev VClock := Array (Array Int)
def vcInit : VClock := Array.replicate 5 (Array.replicate 5 (-1))
def vcGet (vc : VClock) (r s : Nat) : Int := (vc.getD r #[]).getD s (-1)
def vcSet (vc : VClock) (r s : Nat) (v : Int) : VClock := vc.set! r ((vc.getD r (Array.replicate 5 (-1))).set! s v)

def vcJoinSync (vc : VClock) (src dst : Role) : VClock :=
  let (sR, dR) := (vc.getD src.toNat (Array.replicate 5 (-1)), vc.getD dst.toNat (Array.replicate 5 (-1)))
  vc.set! dst.toNat ((Array.range 5).map fun k => max (dR.getD k (-1)) (sR.getD k (-1)))

def vcMeet (a b : VClock) (curIdx : Int) : VClock :=
  (Array.range 5).map fun r => (Array.range 5).map fun s => if r == s then curIdx else min (vcGet a r s) (vcGet b r s)

def vcBumpSelf (vc : VClock) (curIdx : Int) : VClock :=
  (Array.range 5).map fun r => (Array.range 5).map fun s => if r == s then curIdx else vcGet vc r s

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

private def minOpt : Option Nat → Option Nat → Option Nat | none, b => b | a, none => a | some a, some b => some (min a b)

def minCrossIterLag (edges : List LoopSyncRec) (bIdx : Int) (bRole : Role) (aIdx : Int) (aRole : Role) : Option Nat := Id.run do
  let mut cur : Array (Option Nat) := (Array.replicate 5 none).set! bRole.toNat (some 0)
  for e in edges do
    if e.idx > bIdx then
      if let some d := cur[e.src.toNat]! then cur := cur.set! e.dst.toNat (minOpt cur[e.dst.toNat]! (some (d + e.credits)))
  let mut atEnd := cur; let mut atA : Option Nat := none
  for _ in [:5] do
    let mut c := atEnd.map (·.map (· + 1))
    let mut snapDone := false
    for e in edges do
      if !snapDone && e.idx ≥ aIdx then atA := minOpt atA c[aRole.toNat]!; snapDone := true
      if let some d := c[e.src.toNat]! then c := c.set! e.dst.toNat (minOpt c[e.dst.toNat]! (some (d + e.credits)))
    if !snapDone then atA := minOpt atA c[aRole.toNat]!
    for r in [:5] do atEnd := atEnd.set! r (minOpt atEnd[r]! c[r]!)
  return atA

def regionRoles (p : Program) (opener : Int) : List Role :=
  ALL_ROLES.filter fun r => (p.streams.getD r.toNat []).any fun o =>
    match o.kind with | .range reg => reg.opener == opener | .ifOp reg => reg.opener == opener | _ => false

def accessSafe (vc : VClock) (hist : List AccRec) (role : Role) (slot : Slot) (isWrite : Bool) (scope : List Int) : Bool :=
  hist.all fun prev =>
    if prev.role == role || (!prev.isWrite && !isWrite) || mutuallyExclusive prev.scope scope then true
    else if slotsOverlap prev.slot slot || (prev.isWrite && isWrite && prev.slot.space == .dst && slot.space == .dst) then
      vcGet vc role.toNat prev.role.toNat ≥ prev.idx
    else true

def checkRaceFreedomRun (p : Program) : Option (Int × String) := Id.run do
  let mut vc := vcInit; let mut stack : List VcFrame := []; let mut hist : List AccRec := []
  let mut syncRecsRev : List LoopSyncRec := []; let mut idx : Int := 0
  for o in p.ops do
    let loadRefs := opLoadRefs o
    match o.kind with
    | .range r | .ifOp r =>
      let isLoop := match o.kind with | .range _ => true | _ => false
      for role in regionRoles p r.opener do
        for bid in loadRefs do
          if let some sl := p.slotOf? bid then
            if !accessSafe vc hist role sl false o.scope then
              return some (o.id, s!"unsynchronized L1 load %{bid} in region header for {role.name}")
            hist := ⟨idx, role, sl, false, o.scope⟩ :: hist
      stack := ⟨r.opener, isLoop, isLoop && r.bound.vmin ≥ 1, if isLoop then r.bound.vmax else 1, idx, o.scope ++ [r.opener], vc, none⟩ :: stack
    | .elseOp _ =>
      if let f :: rest := stack then stack := { f with thenVc := some vc } :: rest; vc := f.preVc
    | .endOp _ =>
      if let f :: rest := stack then
        stack := rest
        if f.isLoop then
          if f.vmax > 1 then
            let loopAccs := hist.filter (·.idx ≥ f.startIdx)
            let loopEdges := (syncRecsRev.filter (fun e => e.idx ≥ f.startIdx && e.scope == f.bodyScope)).reverse
            for a in loopAccs do
              for b in loopAccs do
                if a.role != b.role && (a.isWrite || b.isWrite) then
                  let conflict := slotsOverlap a.slot b.slot || (a.isWrite && b.isWrite && a.slot.space == .dst && b.slot.space == .dst)
                  let mutEx := mutuallyExclusive a.scope b.scope
                  if conflict && (a.idx < b.idx || mutEx) then
                    let sameRing := a.slot.space == b.slot.space && a.slot.outputIdx == b.slot.outputIdx &&
                      a.slot.atAddr == b.slot.atAddr && a.slot.size == b.slot.size && a.slot.depth == b.slot.depth && a.slot.ring == b.slot.ring
                    let allowed? :=
                      if !mutEx && sameRing && a.slot.ring.contains f.opener && a.slot.depth > 1 then
                        if a.slot.ring.getLast? != some f.opener || scopeTrips p a.slot.ring ≤ a.slot.depth then none else some a.slot.depth
                      else some 1
                    if let some lim := allowed? then
                      match minCrossIterLag loopEdges b.idx b.role a.idx a.role with
                      | some lag => if lag > lim then return some (f.opener, s!"cross-iteration data race / excessive ring credits (lag {lag} > depth {lim}) between {b.role.name} and {a.role.name} in loop #{f.opener}")
                      | none => return some (f.opener, s!"missing loop backedge SYNC between {b.role.name} and {a.role.name} in loop #{f.opener}")
          vc := if f.runsOnce then vcBumpSelf vc idx else vcMeet f.preVc vc idx
        else vc := vcMeet (f.thenVc.getD f.preVc) vc idx
    | .sync s =>
      syncRecsRev := ⟨idx, o.scope, s.src, s.dst, s.credits⟩ :: syncRecsRev
      if s.credits == 0 then vc := vcJoinSync vc s.src s.dst
    | .commBarrier _ => pure ()
    | _ =>
      match o.kind with
      | .unpack .srcA _ | .unpack .srcB _ => syncRecsRev := ⟨idx, o.scope, .trisc0, .trisc1, 0⟩ :: syncRecsRev
      | .fpu _ rel => if rel != 0 then syncRecsRev := ⟨idx, o.scope, .trisc1, .trisc0, DVALID_SKEW⟩ :: syncRecsRev
      | _ => pure ()
      if let some role := o.role then
        let slotOf (bid : Int) := (p.slotOf? bid).filter (fun sl => sl.space == .l1 || sl.space == .dst)
        let newAccs :=
          (o.src.filterMap (fun m => (slotOf m.id).map (·, false))) ++
          (loadRefs.filterMap (fun bid => (slotOf bid).map (·, false))) ++
          (o.dst.filterMap (fun m => (slotOf m.id).map (·, true)))
        for (sl, isW) in newAccs do
          if !accessSafe vc hist role sl isW o.scope then
            return some (o.id, s!"cross-RISC data race on {repr sl.space} [0x{String.ofList (Nat.toDigits 16 sl.atAddr)}..0x{String.ofList (Nat.toDigits 16 sl.endAddr)}) in {role.name} op #{o.id}")
        for (sl, isW) in newAccs do hist := ⟨idx, role, sl, isW, o.scope⟩ :: hist
        vc := vcSet vc role.toNat role.toNat idx
    idx := idx + 1
  return none

def RaceFreedom (p : Program) : Prop := checkRaceFreedomRun p = none

-- **** 7. Multi-Core Collectives & ERISC Exchange Safety ****

def UniformEnclosing (p : Program) (o : Op) : Bool :=
  o.scope.all fun k => match p.ops.find? (·.id == openerOf k) with
    | some { kind := .range r, .. } => k ≥ 0 && !r.hasTest && r.bound.isUniform
    | some { kind := .ifOp r, .. } => r.bound.isUniform
    | _ => false

def InsideMultiTripLoop (p : Program) (o : Op) : Bool :=
  o.scope.any fun k => k ≥ 0 && match p.ops.find? (·.id == k) with
    | some { kind := .range r, .. } => r.bound.vmax > 1 | _ => false

def StaticUniformLoopEnclosing (p : Program) (o : Op) : Bool :=
  o.scope.all fun k => k ≥ 0 && match p.ops.find? (·.id == k) with
    | some { kind := .range r, .. } => !r.hasTest && r.bound.isUniform && r.bound.vmin == r.bound.vmax | _ => false

def NIU_BIT  : Int := 16777216
def RECT_ALL : Int := 33554432

def decodePhysCoord (p : Program) (coord : Int) : Option (Nat × Nat) :=
  if coord < 0 || coord ≥ 4096 then none
  else
    let (px, py) := (coord.toNat % 64, coord.toNat / 64)
    if py < 2 || py ≥ 2 + p.gridRows then none
    else
      let y := py - 2
      let x? := if 1 ≤ px && px ≤ 7 then some (px - 1) else if 10 ≤ px && px ≤ 16 then some (px - 3) else none
      x?.bind fun x => if x < p.gridCols && x * p.gridRows + y < p.cores then some (x, y) else none

/-- Decode a multicast/barrier `rect` value on `noc` into `none` (`RECT_ALL`) or `some (x0, y0, x1, y1)`. -/
def decodeRect (p : Program) (noc : Nat) (rv : Int) : Option (Option (Nat × Nat × Nat × Nat)) :=
  let niuOff : Int := (noc : Int) * NIU_BIT
  if rv == RECT_ALL + niuOff then some none
  else
    let base := rv - niuOff
    if base < 0 || base ≥ NIU_BIT then none
    else match decodePhysCoord p (base % 4096), decodePhysCoord p (base / 4096) with
      | some (x0, y0), some (x1, y1) =>
        if x0 ≤ x1 && y0 ≤ y1 && x1 * p.gridRows + y1 < p.cores then some (some (x0, y0, x1, y1)) else none
      | _, _ => none

private def inBox (box? : Option (Nat × Nat × Nat × Nat)) (x y : Nat) : Bool :=
  match box? with | none => true | some (x0, y0, x1, y1) => x0 ≤ x && x ≤ x1 && y0 ≤ y && y ≤ y1

def checkMcastGeometry (p : Program) (noc : Nat) (b : BarrierInfo) : Bool :=
  if noc > 1 || !(b.leader.isCoreOnly && b.target.isCoreOnly && b.rect.isCoreOnly && b.peers.isCoreOnly) then false
  else Id.run do
    let niuOff : Int := (noc : Int) * NIU_BIT
    let mut assigned : Array (Int × Int × Int) := Array.replicate p.cores (0, 0, -1)
    let mut boxes : List (Option (Nat × Nat × Nat × Nat) × Int × Int × Int) := []
    for (cid, cx, cy) in p.activeCoords do
      match b.leader.eval cid cx cy, b.target.eval cid cx cy, b.rect.eval cid cx cy, b.peers.eval cid cx cy with
      | some lv, some tv, some rv, some pv =>
        if tv < 0 || rv < 0 || pv < 0 || tv != (tv % 4096) + niuOff then return false
        match decodePhysCoord p (tv % 4096), decodeRect p noc rv with
        | some (tx, ty), some box? =>
          if (lv != 0) != (cx == tx && cy == ty) then return false
          if !inBox box? cx cy || !inBox box? tx ty then return false
          let area : Int := match box? with | none => p.cores | some (x0, y0, x1, y1) => ((x1 - x0 + 1) * (y1 - y0 + 1) : Nat)
          if pv != area - 1 then return false
          assigned := assigned.set! cid (rv, tv, pv)
          if !boxes.any (·.2 == (rv, tv, pv)) then boxes := (box?, rv, tv, pv) :: boxes
        | _, _ => return false
      | _, _, _, _ => return false
    for (box?, rv, tv, pv) in boxes do
      match box? with
      | none => for cid in [:p.cores] do if assigned[cid]! != (rv, tv, pv) then return false
      | some (x0, y0, x1, y1) =>
        for x in [x0 : x1 + 1] do for y in [y0 : y1 + 1] do
          let cid := x * p.gridRows + y
          if cid ≥ p.cores || assigned[cid]! != (rv, tv, pv) then return false
    return true

def checkNocOpSafe (p : Program) (o : Op) : Bool :=
  let bufsOk (sSp dSp : Space) : Bool :=
    !o.src.isEmpty && !o.dst.isEmpty && o.src.all (fun m => m.space == sSp && m.nbytes > 0) && o.dst.all (fun m => m.space == dSp && m.nbytes > 0)
  let nocRole (noc : Nat) := (noc == 0 && o.role == some .brisc) || (noc == 1 && o.role == some .ncrisc)
  match o.kind with
  | .dmaRead => o.role == some .brisc && bufsOk .dram .l1
  | .dmaWrite => o.role == some .ncrisc && bufsOk .l1 .dram
  | .dmaMcast m => nocRole m.noc && bufsOk .dram .l1
  | .commMcast m => nocRole m.noc && bufsOk .l1 .l1
  | .commBarrier _ => o.role == some .ncrisc
  | .commSend _ | .commGather _ | .commExchange _ => o.role == some .ncrisc && bufsOk .l1 .l1
  | .commRemoteRead _ => o.role == some .brisc && bufsOk .l1 .l1
  | .dmaL1Copy =>
    o.role == some .ncrisc && bufsOk .l1 .l1 && match o.src, o.dst with
    | s :: _, d :: _ =>
      let slicesDisjoint (b1 b2 : Nat) : Bool :=
        let (st1, st2) := (if s.faces == 0 then 0 else s.nbytes / s.faces, if d.faces == 0 then 0 else d.nbytes / d.faces)
        s.offset.vmin ≥ 0 && d.offset.vmin ≥ 0 &&
        (b1 + (s.offset.vmax.toNat + s.faces) * st1 ≤ b2 + d.offset.vmin.toNat * st2 ||
         b2 + (d.offset.vmax.toNat + d.faces) * st2 ≤ b1 + s.offset.vmin.toNat * st1)
      if s.id == d.id then slicesDisjoint 0 0
      else match p.slotOf? s.id, p.slotOf? d.id with
      | some sl1, some sl2 =>
        sl1.space != .l1 || sl2.space != .l1 || sl1.outputIdx != sl2.outputIdx || sl1.outputIdx.isSome ||
        sl1.endAddr ≤ sl2.atAddr || sl2.endAddr ≤ sl1.atAddr || slicesDisjoint sl1.atAddr sl2.atAddr
      | _, _ => true
    | _, _ => false
  | _ => true

private def enumStaticEnvs (p : Program) (scope : List Int) (vals : List Val) (maxIters : Nat := 1024) :
    Option (List (List (Int × Int))) :=
  if vals.all Val.isCoreOnly then some [[]]
  else Id.run do
    let mut envs : List (List (Int × Int)) := [[]]
    for opId in (vals.flatMap Val.indexRefs).eraseDups do
      if !scope.contains opId then return none
      match p.ops.find? (·.id == opId) with
      | some { kind := .range r, .. } =>
        if r.hasTest || r.bound.vmin < 0 || r.bound.vmin != r.bound.vmax then return none
        let n := r.bound.vmin.toNat
        if envs.length * n > maxIters then return none
        let mut next : List (List (Int × Int)) := []
        for env in envs do for i in [:n] do next := ((opId, (i : Int)) :: env) :: next
        envs := next
      | _ => return none
    return some envs

private def validXY (p : Program) (x y : Int) : Bool :=
  0 ≤ x && x < p.gridCols && 0 ≤ y && y < p.gridRows && x * p.gridRows + y < p.cores

def checkSendBijection (p : Program) (scope : List Int) (s : SendInfo) : Bool :=
  match enumStaticEnvs p scope [s.peerX, s.peerY, s.fromX, s.fromY, s.sendPred, s.recvPred] with
  | none => false
  | some envs => envs.all fun env => Id.run do
    let mut sent : List ((Int × Int) × (Int × Int)) := []
    let mut recvd : List ((Int × Int) × (Int × Int)) := []
    for (cid, cx, cy) in p.activeCoords do
      match s.sendPred.eval cid cx cy env, s.recvPred.eval cid cx cy env with
      | some sp, some rp =>
        if sp != 0 then
          match s.peerX.eval cid cx cy env, s.peerY.eval cid cx cy env with
          | some tx, some ty =>
            if !validXY p tx ty || sent.any (·.1 == (tx, ty)) then return false
            sent := ((tx, ty), (cx, cy)) :: sent
          | _, _ => return false
        if rp != 0 then
          match s.fromX.eval cid cx cy env, s.fromY.eval cid cx cy env with
          | some sx, some sy =>
            if !validXY p sx sy then return false
            recvd := ((cx, cy), (sx, sy)) :: recvd
          | _, _ => return false
      | _, _ => return false
    return sent.length == recvd.length && sent.all (recvd.contains ·)

def checkGatherValid (p : Program) (scope : List Int) (g : GatherInfo) : Bool :=
  if g.count == 0 then false
  else match enumStaticEnvs p scope [g.rootX, g.rootY, g.atSlot, g.pred, g.isRoot] with
  | none => false
  | some envs => envs.all fun env => Id.run do
    let mut targets : List ((Int × Int) × List Int) := []
    for (cid, cx, cy) in p.activeCoords do
      match g.pred.eval cid cx cy env with
      | none => return false
      | some pv =>
        if pv != 0 then
          match g.rootX.eval cid cx cy env, g.rootY.eval cid cx cy env, g.atSlot.eval cid cx cy env with
          | some rx, some ry, some sl =>
            if !validXY p rx ry || sl < 0 || sl ≥ g.count then return false
            let key := (rx, ry)
            match targets.find? (·.1 == key) with
            | some (_, slots) =>
              if slots.contains sl then return false
              targets := (key, sl :: slots) :: targets.filter (·.1 != key)
            | none => targets := (key, [sl]) :: targets
          | _, _, _ => return false
    if !targets.all (fun (_, slots) => slots.length == g.count) then return false
    let mut roots : List (Int × Int) := []
    for (cid, cx, cy) in p.activeCoords do
      match g.isRoot.eval cid cx cy env with
      | none => return false
      | some rv => if rv != 0 then roots := (cx, cy) :: roots
    let tkeys := targets.map (·.1)
    return roots.length == tkeys.length && roots.all (tkeys.contains ·)

def checkRemoteReadPublished (p : Program) (targetOp : Op) (peer : Val) : Bool :=
  if !peer.isCoreOnly then false
  else match targetOp.src with
  | [] => false
  | x :: _ =>
    let peerInBarrier (b : BarrierInfo) : Bool :=
      p.activeCoords.all fun (cid, cx, cy) =>
        match peer.eval cid cx cy, b.rect.eval cid cx cy with
        | some pv, some rv =>
          match decodePhysCoord p pv, decodeRect p 1 rv with
          | some (px, py), some box? => inBox box? px py
          | _, _ => false
        | _, _ => false
    let rec seenBefore : List Op → Bool
      | [] => false
      | o :: rest =>
        if o.id == targetOp.id then false
        else (match o.kind with | .commBarrier b => o.scope.isEmpty && o.src.any (·.id == x.id) && peerInBarrier b | _ => false) || seenBefore rest
    seenBefore p.ops

def CollectiveSafety (p : Program) : Prop :=
  (∀ o ∈ p.ops, checkNocOpSafe p o = true) ∧
  (∀ o ∈ p.ops, match o.kind with
    | .dmaMcast m | .commMcast m => UniformEnclosing p o = true ∧ checkMcastGeometry p m.noc m.barrier = true
    | .commBarrier b => UniformEnclosing p o = true ∧ checkMcastGeometry p 1 b = true
    | .commSend s => UniformEnclosing p o = true ∧ checkSendBijection p o.scope s = true
    | .commGather g => UniformEnclosing p o = true ∧ checkGatherValid p o.scope g = true ∧ (g.singleRoot = true ∨ InsideMultiTripLoop p o = false)
    | .commRemoteRead peer => checkRemoteReadPublished p o peer = true
    | _ => True)

def ExchangeSafety (p : Program) : Prop :=
  (∀ o ∈ p.ops, match o.kind with | .commExchange nb => nb > 0 ∧ StaticUniformLoopEnclosing p o = true | _ => True) ∧
  (∀ o1 ∈ p.ops, ∀ o2 ∈ p.ops, match o1.kind, o2.kind with | .commExchange n1, .commExchange n2 => n1 = n2 | _, _ => True)

structure Safe (p : Program) : Prop where
  regions     : RegionsWF p
  dvalid      : DValidSafety p
  bounds      : BoundsSafety p
  syncs       : SyncSafety p
  races       : RaceFreedom p
  collectives : CollectiveSafety p
  exchange    : ExchangeSafety p

end Blackhole
