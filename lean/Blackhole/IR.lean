/-
  Exhaustive Lean 4 ADT for Blackhole Stage-4 (`streams`) KernelProgram IR.
-/
import Blackhole.Json

namespace Blackhole

def DATA_BASE   : Nat := 0x16000
def L1_END      : Nat := 0x180000
def KERNEL_CTRL : Nat := 0x5000
def CTRL_MAX    : Nat := 0xC00
def DST_ROWS    : Nat := 256
def MAX_SEMS    : Nat := 8
def MAX_SEM_VAL : Nat := 15
def DVALID_SKEW : Nat := 2

inductive Role where
  | brisc | ncrisc | trisc0 | trisc1 | trisc2
  deriving DecidableEq, Repr, Inhabited, BEq, Hashable

def Role.toNat : Role → Nat | .brisc => 0 | .ncrisc => 1 | .trisc0 => 2 | .trisc1 => 3 | .trisc2 => 4
def Role.ofNat? : Nat → Option Role | 0 => some .brisc | 1 => some .ncrisc | 2 => some .trisc0 | 3 => some .trisc1 | 4 => some .trisc2 | _ => none
def Role.isTrisc : Role → Bool | .trisc0 | .trisc1 | .trisc2 => true | _ => false
def Role.name : Role → String | .brisc => "BRISC" | .ncrisc => "NCRISC" | .trisc0 => "TRISC0" | .trisc1 => "TRISC1" | .trisc2 => "TRISC2"
def ALL_ROLES : List Role := [.brisc, .ncrisc, .trisc0, .trisc1, .trisc2]

inductive Space where
  | dram | l1 | dst | srcA | srcB
  deriving DecidableEq, Repr, Inhabited, BEq

def Space.ofStr? : String → Option Space
  | "DRAM" => some .dram | "L1" => some .l1 | "Dst" => some .dst | "A" => some .srcA | "B" => some .srcB | _ => none

inductive Val where
  | const (n : Int) (vmin vmax : Int)
  | special (kind : String) (vmin vmax : Int)
  | param (idx : Nat) (name : String) (vmin vmax : Int)
  | index (opener : Int) (vmin vmax : Int)
  | loadL1 (bufId : Int) (bufOffset : Val) (idx : Val) (strideWords : Nat) (vmin vmax : Int)
  | state (opener : Int) (slot : Nat) (vmin vmax : Int)
  | result (opener : Int) (slot : Nat) (vmin vmax : Int)
  | binop (op : String) (a b : Val) (vmin vmax : Int)
  | select (p t f : Val) (vmin vmax : Int)
  | clamp (x lo hi : Val) (vmin vmax : Int)
  deriving Repr, Inhabited

structure LoadVal where
  bufId : Int
  offset : Val
  idx : Val
  strideWords : Nat
  deriving Repr, Inhabited

namespace Val

def vmin : Val → Int
  | .const _ lo _ | .special _ lo _ | .param _ _ lo _ | .index _ lo _ | .loadL1 _ _ _ _ lo _
  | .state _ _ lo _ | .result _ _ lo _ | .binop _ _ _ lo _ | .select _ _ _ lo _ | .clamp _ _ _ lo _ => lo

def vmax : Val → Int
  | .const _ _ hi | .special _ _ hi | .param _ _ _ hi | .index _ _ hi | .loadL1 _ _ _ _ _ hi
  | .state _ _ _ hi | .result _ _ _ hi | .binop _ _ _ _ hi | .select _ _ _ _ hi | .clamp _ _ _ _ hi => hi

def children : Val → List Val
  | .loadL1 _ off idx .. => [off, idx]
  | .binop _ a b .. => [a, b]
  | .select p t f .. => [p, t, f]
  | .clamp x lo hi .. => [x, lo, hi]
  | _ => []

def isCoreOnly : Val → Bool
  | .const .. | .special .. => true
  | .binop _ a b .. => a.isCoreOnly && b.isCoreOnly
  | .select p t f .. => p.isCoreOnly && t.isCoreOnly && f.isCoreOnly
  | .clamp x lo hi .. => x.isCoreOnly && lo.isCoreOnly && hi.isCoreOnly
  | _ => false

def isUniform : Val → Bool
  | .const .. | .param .. | .index .. => true
  | .binop _ a b .. => a.isUniform && b.isUniform
  | .select p t f .. => p.isUniform && t.isUniform && f.isUniform
  | .clamp x lo hi .. => x.isUniform && lo.isUniform && hi.isUniform
  | _ => false

def hasState : Val → Bool
  | .state .. | .result .. => true
  | .binop _ a b .. => a.hasState || b.hasState
  | .select p t f .. => p.hasState || t.hasState || f.hasState
  | .clamp x lo hi .. => x.hasState || lo.hasState || hi.hasState
  | _ => false

def sameExpr : Val → Val → Bool
  | .const n1 _ _, .const n2 _ _ => n1 == n2
  | .special k1 _ _, .special k2 _ _ => k1 == k2
  | .param i1 _ _ _, .param i2 _ _ _ => i1 == i2
  | .index o1 _ _, .index o2 _ _ => o1 == o2
  | .loadL1 b1 o1 i1 s1 _ _, .loadL1 b2 o2 i2 s2 _ _ => b1 == b2 && s1 == s2 && o1.sameExpr o2 && i1.sameExpr i2
  | .state o1 s1 _ _, .state o2 s2 _ _ => o1 == o2 && s1 == s2
  | .result o1 s1 _ _, .result o2 s2 _ _ => o1 == o2 && s1 == s2
  | .binop op1 a1 b1 _ _, .binop op2 a2 b2 _ _ => op1 == op2 && a1.sameExpr a2 && b1.sameExpr b2
  | .select p1 t1 f1 _ _, .select p2 t2 f2 _ _ => p1.sameExpr p2 && t1.sameExpr t2 && f1.sameExpr f2
  | .clamp x1 l1 h1 _ _, .clamp x2 l2 h2 _ _ => x1.sameExpr x2 && l1.sameExpr l2 && h1.sameExpr h2
  | _, _ => false

partial def collect (f : Val → List α) (v : Val) : List α :=
  f v ++ v.children.flatMap (collect f)

def indexRefs (v : Val) : List Int := v.collect fun | .index op .. => [op] | _ => []
def loadRefs (v : Val) : List Int := v.collect fun | .loadL1 bid .. => [bid] | _ => []
def loadVals (v : Val) : List LoadVal := v.collect fun | .loadL1 bid off idx sw .. => [⟨bid, off, idx, sw⟩] | _ => []

/-- Concrete evaluation for core/static-loop expressions given `(cid, cx, cy)` and loop `env`. -/
def eval (cid cx cy : Int) (env : List (Int × Int) := []) : Val → Option Int
  | .const n .. => some n
  | .special "id" .. => some cid
  | .special "x" .. => some cx
  | .special "y" .. => some cy
  | .index opId .. => (env.find? (fun kv => kv.1 == opId)).map (·.2)
  | .binop op a b .. => do
    let av ← a.eval cid cx cy env
    let bv ← b.eval cid cx cy env
    match op with
    | "add" => some (av + bv) | "sub" => some (av - bv) | "mul" => some (av * bv)
    | "div" => if bv == 0 then none else some (av.fdiv bv)
    | "rem" => if bv == 0 then none else some (av.fmod bv)
    | "slt" => some (if av < bv then 1 else 0)
    | "eq"  => some (if av == bv then 1 else 0)
    | "ne"  => some (if av != bv then 1 else 0)
    | "and" => some (if av != 0 && bv != 0 then Int.ofNat (av.toNat &&& bv.toNat) else 0)
    | "or"  => some (Int.ofNat (av.toNat ||| bv.toNat))
    | "xor" => some (Int.ofNat (av.toNat ^^^ bv.toNat))
    | "sll" => if bv ≥ 0 then some (av * (2 ^ bv.toNat : Int)) else none
    | "sra" => if bv ≥ 0 then some (av.fdiv (2 ^ bv.toNat : Int)) else none
    | _ => none
  | .select p t f .. => do
    if (← p.eval cid cx cy env) != 0 then t.eval cid cx cy env else f.eval cid cx cy env
  | .clamp x lo hi .. => do
    let xv ← x.eval cid cx cy env; let lv ← lo.eval cid cx cy env; let hv ← hi.eval cid cx cy env
    some (max lv (min hv xv))
  | _ => none

end Val

structure MemRef where
  id : Int
  space : Space
  faces : Nat
  nbytes : Nat
  offset : Val
  deriving Repr, Inhabited

structure Slot where
  valId : Int
  space : Space
  atAddr : Nat
  size : Nat
  depth : Nat
  outputIdx : Option Nat
  ring : List Int
  deriving Repr, Inhabited

def Slot.endAddr (s : Slot) : Nat := s.atAddr + s.size

inductive SyncVia where | sem | counter deriving DecidableEq, Repr, Inhabited, BEq

structure SyncInfo where
  src : Role
  dst : Role
  via : SyncVia
  slot : Nat
  credits : Nat
  reason : String
  deriving Repr, Inhabited, BEq

structure RegionInfo where
  opener : Int
  bound : Val
  hasTest : Bool
  test : Option Val := none
  scalars : List Val := []
  isLoop : Bool
  deriving Repr, Inhabited

structure BarrierInfo where
  leader : Val
  target : Val
  rect : Val
  peers : Val
  deriving Repr, Inhabited

structure McastInfo where
  noc : Nat
  barrier : BarrierInfo
  deriving Repr, Inhabited

structure SendInfo where
  peerX : Val
  peerY : Val
  fromX : Val
  fromY : Val
  sendPred : Val
  recvPred : Val
  deriving Repr, Inhabited

structure GatherInfo where
  rootX : Val
  rootY : Val
  atSlot : Val
  count : Nat
  pred : Val
  isRoot : Val
  singleRoot : Bool
  deriving Repr, Inhabited

inductive OpKind where
  | dmaRead | dmaWrite | dmaL1Copy
  | dmaMcast (m : McastInfo) | commMcast (m : McastInfo)
  | commSend (s : SendInfo) | commGather (g : GatherInfo)
  | commBarrier (b : BarrierInfo) | commRemoteRead (peer : Val) | commExchange (nbytes : Nat)
  | scalarStore (index : Val) (value : Val) | scalarStep (opener : Int) (values : List Val)
  | unpack (dstSpace : Space) (isEmpty : Bool)
  | fpu (planKind : String) (releaseMask : Nat)
  | sfpu (scalar : Option Val := none) | pack (accumulate : Option Val := none)
  | range (r : RegionInfo) | ifOp (r : RegionInfo) | elseOp (opener : Int) | endOp (opener : Int)
  | sync (s : SyncInfo)
  deriving Repr, Inhabited

structure Op where
  id : Int
  kind : OpKind
  role : Option Role
  scope : List Int
  src : List MemRef
  dst : List MemRef
  origin : String
  deriving Repr, Inhabited

def openerOf (k : Int) : Int := if k < 0 then -k - 1 else k

structure Program where
  name : String
  gridCols : Nat
  gridRows : Nat
  cores : Nat
  l1Limit : Nat
  params : List (Int × Int) := []
  inputs : List MemRef
  outputs : List MemRef
  scratch : List MemRef
  placement : List Slot
  ops : List Op
  streams : Array (List Op)
  deriving Repr, Inhabited

namespace Program

def slotOf? (p : Program) (vid : Int) : Option Slot := p.placement.find? (·.valId == vid)

def rootNbytes? (p : Program) (vid : Int) : Option Nat :=
  match (p.inputs ++ p.outputs ++ p.scratch).find? (·.id == vid) with
  | some m => some m.nbytes
  | none => p.ops.findSome? fun o => ((o.dst ++ o.src).find? (·.id == vid)).map (·.nbytes)

def coreCoord (p : Program) (cid : Nat) : Nat × Nat := (cid / p.gridRows, cid % p.gridRows)

def activeCoords (p : Program) : List (Nat × Nat × Nat) :=
  (List.range p.cores).map fun cid => let (x, y) := p.coreCoord cid; (cid, x, y)

end Program

-- **** JSON Decoder ****

section Decode
open Blackhole.Json

private partial def decodeVal (j : Value) : Except String Val := do
  let op ← j.reqStr "op"; let lo ← j.reqInt "vmin"; let hi ← j.reqInt "vmax"
  match op with
  | "const" => return .const (← j.reqInt "arg") lo hi
  | "special" => return .special (← j.reqStr "arg") lo hi
  | "param" => return .param (← j.reqNat "idx") (← j.reqStr "name") lo hi
  | "index" => return .index (← j.reqInt "opener") lo hi
  | "load_l1" =>
    return .loadL1 (← j.reqInt "buf") (← decodeVal (← j.req "buf_offset")) (← decodeVal (← j.req "idx")) (← j.reqNat "stride_words") lo hi
  | "state" => return .state (← j.reqInt "opener") (← j.reqNat "slot") lo hi
  | "result" => return .result (← j.reqInt "opener") (← j.reqNat "slot") lo hi
  | "select" | "clamp" =>
    let a ← j.reqArr "src"
    if a.size ≠ 3 then throw s!"{op} expects 3 operands"
    let v0 ← decodeVal a[0]!; let v1 ← decodeVal a[1]!; let v2 ← decodeVal a[2]!
    return if op == "select" then .select v0 v1 v2 lo hi else .clamp v0 v1 v2 lo hi
  | _ =>
    let a ← j.reqArr "src"
    if a.size ≠ 2 then throw s!"binop '{op}' expects 2 operands"
    return .binop op (← decodeVal a[0]!) (← decodeVal a[1]!) lo hi

private def optVal (j : Value) (k : String) : Except String (Option Val) :=
  match j.get? k with | some v@(.obj _) => some <$> decodeVal v | _ => pure none

private def reqVal (j : Value) (k : String) : Except String Val := j.req k >>= decodeVal
private def decodeSpace (s : String) : Except String Space := Value.toExcept (Space.ofStr? s) s!"unknown space '{s}'"
private def decodeRole (n : Nat) : Except String Role := Value.toExcept (Role.ofNat? n) s!"invalid role {n}"

private def decodeMemRef (j : Value) : Except String MemRef := do
  return ⟨← j.reqInt "id", ← decodeSpace (← j.reqStr "space"), ← j.reqNat "faces", ← j.reqNat "nbytes", ← reqVal j "offset"⟩

private def decodeSlot (j : Value) : Except String Slot := do
  let outIdx := match j.get? "output" with | some (.int n) => if n ≥ 0 then some n.toNat else none | _ => none
  let ring ← (← j.reqArr "ring").toList.mapM fun v => Value.toExcept v.asInt? "ring id must be int"
  return ⟨← j.reqInt "id", ← decodeSpace (← j.reqStr "space"), ← j.reqNat "at", ← j.reqNat "size", ← j.reqNat "depth", outIdx, ring⟩

private def decodeBarrier (j : Value) : Except String BarrierInfo := do
  return ⟨← reqVal j "leader", ← reqVal j "target", ← reqVal j "rect", ← reqVal j "peers"⟩

private def decodeOpKind (j : Value) : Except String OpKind := do
  match ← j.reqStr "kind" with
  | "dma_read" => return .dmaRead | "dma_write" => return .dmaWrite | "dma_l1_copy" => return .dmaL1Copy
  | "dma_mcast" => return .dmaMcast ⟨← j.reqNat "noc", ← decodeBarrier j⟩
  | "comm_mcast" => return .commMcast ⟨← j.reqNat "noc", ← decodeBarrier j⟩
  | "comm_send" => return .commSend ⟨← reqVal j "peer_x", ← reqVal j "peer_y", ← reqVal j "from_x", ← reqVal j "from_y", ← reqVal j "send_pred", ← reqVal j "recv_pred"⟩
  | "comm_gather" => return .commGather ⟨← reqVal j "root_x", ← reqVal j "root_y", ← reqVal j "at", ← j.reqNat "count", ← reqVal j "pred", ← reqVal j "is_root", j.optBool "single_root" true⟩
  | "comm_barrier" => return .commBarrier (← decodeBarrier j)
  | "comm_remote_read" => return .commRemoteRead (← reqVal j "peer")
  | "comm_exchange" => return .commExchange (← j.reqNat "nbytes")
  | "scalar_store" => return .scalarStore (← reqVal j "index") (← reqVal j "value")
  | "scalar_step" => return .scalarStep (← j.reqInt "opener") (← (← j.reqArr "values").toList.mapM decodeVal)
  | "unpack" => return .unpack (← decodeSpace (← j.reqStr "dst_space")) (j.optBool "is_empty" false)
  | "fpu" => return .fpu (← j.reqStr "plan_kind") (← j.reqNat "release")
  | "sfpu" => return .sfpu (← optVal j "scalar")
  | "pack" => return .pack (← optVal j "accumulate")
  | "range" =>
    let test ← optVal j "test"
    let scalars ← match j.get? "scalars" with | some (.arr xs) => xs.toList.mapM decodeVal | _ => pure []
    return .range ⟨← j.reqInt "opener", ← reqVal j "bound", j.optBool "has_test" test.isSome, test, scalars, true⟩
  | "if" =>
    let scalars ← match j.get? "scalars" with | some (.arr xs) => xs.toList.mapM decodeVal | _ => pure []
    return .ifOp ⟨← j.reqInt "opener", ← reqVal j "bound", false, none, scalars, false⟩
  | "else" => return .elseOp (← j.reqInt "opener")
  | "end" => return .endOp (← j.reqInt "opener")
  | "sync" =>
    let via : SyncVia ← match ← j.reqStr "via" with | "sem" => pure .sem | "counter" => pure .counter | s => throw s!"unknown sync transport '{s}'"
    return .sync ⟨← decodeRole (← j.reqNat "src"), ← decodeRole (← j.reqNat "dst"), via, ← j.reqNat "slot", ← j.reqNat "credits", j.optStr "reason" ""⟩
  | other => throw s!"unknown op kind '{other}'"

private def decodeOp (j : Value) : Except String Op := do
  let role ← match j.get? "role" with | some (.int n) => if n ≥ 0 then some <$> decodeRole n.toNat else pure none | _ => pure none
  let scope ← (← j.reqArr "scope").toList.mapM fun v => Value.toExcept v.asInt? "scope must be int"
  return ⟨← j.reqInt "id", ← decodeOpKind (← j.req "op"), role, scope,
          ← (← j.reqArr "src").toList.mapM decodeMemRef, ← (← j.reqArr "dst").toList.mapM decodeMemRef, j.optStr "origin" ""⟩

private def decodeParamBounds (j : Value) : Except String (Int × Int) := do
  let xs ← Value.toExcept j.asArr? "param bounds must be array"
  if xs.size ≠ 2 then throw "param bounds must be [lo, hi]"
  return (← Value.toExcept xs[0]!.asInt? "param bounds must be ints", ← Value.toExcept xs[1]!.asInt? "param bounds must be ints")

def decodeProgram (j : Value) : Except String Program := do
  let streamsArr ← j.reqArr "streams"
  if streamsArr.size ≠ 5 then throw s!"expected 5 streams, got {streamsArr.size}"
  let streams ← streamsArr.mapM fun s => Value.toExcept s.asArr? "stream must be array" >>= fun xs => xs.toList.mapM decodeOp
  return {
    name := ← j.reqStr "name", gridCols := ← j.reqNat "grid_cols", gridRows := ← j.reqNat "grid_rows",
    cores := ← j.reqNat "cores", l1Limit := ← j.reqNat "l1_limit",
    params := ← (← j.reqArr "params").toList.mapM decodeParamBounds,
    inputs := ← (← j.reqArr "inputs").toList.mapM decodeMemRef,
    outputs := ← (← j.reqArr "outputs").toList.mapM decodeMemRef,
    scratch := ← (← j.reqArr "scratch").toList.mapM decodeMemRef,
    placement := ← (← j.reqArr "placement").toList.mapM decodeSlot,
    ops := ← (← j.reqArr "ops").toList.mapM decodeOp, streams
  }

end Decode
end Blackhole
