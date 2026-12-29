/-
  Exhaustive Lean 4 ADT for Blackhole Stage-4 (`streams`) KernelProgram IR.
  No permissive fall-throughs: every Op, Sync, Slot, Val, and Collective constructor is explicit.
-/
import Blackhole.Json

namespace Blackhole

/-- Hardware constants matching `fw/abi.hpp` and `tinybh/runtime/abi.py`. -/
def DATA_BASE   : Nat := 0x16000
def L1_END      : Nat := 0x180000
def KERNEL_CTRL : Nat := 0x5000
def CTRL_MAX    : Nat := 0xC00
def DST_ROWS    : Nat := 256     -- 16 FP32 faces × 16 rows
def MAX_SEMS    : Nat := 8       -- Hardware semaphores 0..7
def MAX_SEM_VAL : Nat := 15      -- 4-bit hardware semaphore capacity
def DVALID_SKEW : Nat := 2       -- Double-buffered SrcA/SrcB banks

/-- The 5 Baby-RISC threads per Tensix worker core. -/
inductive Role where
  | brisc  -- 0: DRAM reads, L1 remote_read, channel pop, scalar store
  | ncrisc -- 1: DRAM writes, mcast, send, gather, barrier, route, channel push, exchange
  | trisc0 -- 2: UNPACK (L1 -> SrcA / SrcB / Dst)
  | trisc1 -- 3: MATH (FPU + SFPU)
  | trisc2 -- 4: PACK (Dst -> L1)
  deriving DecidableEq, Repr, Inhabited, BEq, Hashable

def Role.toNat : Role → Nat
  | .brisc => 0 | .ncrisc => 1 | .trisc0 => 2 | .trisc1 => 3 | .trisc2 => 4

def Role.ofNat? : Nat → Option Role
  | 0 => some .brisc | 1 => some .ncrisc | 2 => some .trisc0
  | 3 => some .trisc1 | 4 => some .trisc2 | _ => none

def Role.isTrisc : Role → Bool
  | .trisc0 | .trisc1 | .trisc2 => true
  | .brisc | .ncrisc => false

def Role.name : Role → String
  | .brisc => "BRISC" | .ncrisc => "NCRISC" | .trisc0 => "TRISC0"
  | .trisc1 => "TRISC1" | .trisc2 => "TRISC2"

def ALL_ROLES : List Role := [.brisc, .ncrisc, .trisc0, .trisc1, .trisc2]

/-- Memory / register address spaces in Stage-4 IR. -/
inductive Space where
  | dram
  | l1
  | dst
  | srcA
  | srcB
  deriving DecidableEq, Repr, Inhabited, BEq

def Space.ofStr? : String → Option Space
  | "DRAM" => some .dram | "L1" => some .l1 | "Dst" => some .dst
  | "A" => some .srcA | "B" => some .srcB | _ => none

/-- Symbolic RV32 integer expression (`Val` in `tinybh/compiler/ir.py`). -/
inductive Val where
  | const (n : Int) (vmin vmax : Int)
  | special (kind : String) (vmin vmax : Int)        -- "id" | "x" | "y"
  | param (idx : Nat) (name : String) (vmin vmax : Int)
  | index (opener : Int) (vmin vmax : Int)
  | loadL1 (bufId : Int) (bufOffset : Val) (idx : Val) (strideWords : Nat) (vmin vmax : Int)
  | state (opener : Int) (slot : Nat) (vmin vmax : Int)
  | result (opener : Int) (slot : Nat) (vmin vmax : Int)
  | binop (op : String) (a b : Val) (vmin vmax : Int)
  | select (p t f : Val) (vmin vmax : Int)
  | clamp (x lo hi : Val) (vmin vmax : Int)
  deriving Repr, Inhabited

/-- One `load_l1` scalar read extracted directly from `Val` ASTs in Lean. -/
structure LoadVal where
  bufId : Int
  offset : Val
  idx : Val
  strideWords : Nat
  deriving Repr, Inhabited

namespace Val

def vmin : Val → Int
  | .const _ lo _ | .special _ lo _ | .param _ _ lo _ | .index _ lo _
  | .loadL1 _ _ _ _ lo _ | .state _ _ lo _ | .result _ _ lo _
  | .binop _ _ _ lo _ | .select _ _ _ lo _ | .clamp _ _ _ lo _ => lo

def vmax : Val → Int
  | .const _ _ hi | .special _ _ hi | .param _ _ _ hi | .index _ _ hi
  | .loadL1 _ _ _ _ _ hi | .state _ _ _ hi | .result _ _ _ hi
  | .binop _ _ _ _ hi | .select _ _ _ _ hi | .clamp _ _ _ _ hi => hi

/-- True iff `v` depends only on constants and worker coordinates (`id`, `x`, `y`). -/
def isCoreOnly : Val → Bool
  | .const .. | .special .. => true
  | .binop _ a b .. => a.isCoreOnly && b.isCoreOnly
  | .select p t f .. => p.isCoreOnly && t.isCoreOnly && f.isCoreOnly
  | .clamp x lo hi .. => x.isCoreOnly && lo.isCoreOnly && hi.isCoreOnly
  | _ => false

/-- True iff `v` has the same value on every worker (no `special`, `loadL1`, `state`, `result`). -/
def isUniform : Val → Bool
  | .const .. | .param .. | .index .. => true
  | .binop _ a b .. => a.isUniform && b.isUniform
  | .select p t f .. => p.isUniform && t.isUniform && f.isUniform
  | .clamp x lo hi .. => x.isUniform && lo.isUniform && hi.isUniform
  | _ => false

/-- True iff `v` contains a loop-carried `state` or `result` (which wraps mod 2^32 in RV32). -/
def hasState : Val → Bool
  | .state .. | .result .. => true
  | .binop _ a b .. => a.hasState || b.hasState
  | .select p t f .. => p.hasState || t.hasState || f.hasState
  | .clamp x lo hi .. => x.hasState || lo.hasState || hi.hasState
  | _ => false

/-- Structural equality on `Val` expressions ignoring untrusted `(vmin, vmax)` annotations. -/
def sameExpr : Val → Val → Bool
  | .const n1 _ _, .const n2 _ _ => n1 == n2
  | .special k1 _ _, .special k2 _ _ => k1 == k2
  | .param i1 _ _ _, .param i2 _ _ _ => i1 == i2
  | .index o1 _ _, .index o2 _ _ => o1 == o2
  | .loadL1 b1 off1 idx1 sw1 _ _, .loadL1 b2 off2 idx2 sw2 _ _ =>
    b1 == b2 && sw1 == sw2 && off1.sameExpr off2 && idx1.sameExpr idx2
  | .state o1 s1 _ _, .state o2 s2 _ _ => o1 == o2 && s1 == s2
  | .result o1 s1 _ _, .result o2 s2 _ _ => o1 == o2 && s1 == s2
  | .binop op1 a1 b1 _ _, .binop op2 a2 b2 _ _ => op1 == op2 && a1.sameExpr a2 && b1.sameExpr b2
  | .select p1 t1 f1 _ _, .select p2 t2 f2 _ _ => p1.sameExpr p2 && t1.sameExpr t2 && f1.sameExpr f2
  | .clamp x1 l1 h1 _ _, .clamp x2 l2 h2 _ _ => x1.sameExpr x2 && l1.sameExpr l2 && h1.sameExpr h2
  | _, _ => false

/-- Collect all loop opener IDs referenced by `.index opener` inside `v`. -/
def indexRefs : Val → List Int
  | .index opener .. => [opener]
  | .loadL1 _ off idx .. => off.indexRefs ++ idx.indexRefs
  | .binop _ a b .. => a.indexRefs ++ b.indexRefs
  | .select p t f .. => p.indexRefs ++ t.indexRefs ++ f.indexRefs
  | .clamp x lo hi .. => x.indexRefs ++ lo.indexRefs ++ hi.indexRefs
  | _ => []

/-- Collect all `loadL1` buffer IDs referenced inside `v` (including nested buffer offsets). -/
def loadRefs : Val → List Int
  | .loadL1 bid off idx .. => bid :: (off.loadRefs ++ idx.loadRefs)
  | .binop _ a b .. => a.loadRefs ++ b.loadRefs
  | .select p t f .. => p.loadRefs ++ t.loadRefs ++ f.loadRefs
  | .clamp x lo hi .. => x.loadRefs ++ lo.loadRefs ++ hi.loadRefs
  | _ => []

/-- Collect all `LoadVal` descriptors embedded inside `v` directly in Lean. -/
def loadVals : Val → List LoadVal
  | .loadL1 bid off idx sw .. => { bufId := bid, offset := off, idx := idx, strideWords := sw } :: (off.loadVals ++ idx.loadVals)
  | .binop _ a b .. => a.loadVals ++ b.loadVals
  | .select p t f .. => p.loadVals ++ t.loadVals ++ f.loadVals
  | .clamp x lo hi .. => x.loadVals ++ lo.loadVals ++ hi.loadVals
  | _ => []

/-- Exact concrete evaluation for core-only expressions given `(cid, cx, cy)`. -/
def evalCore (cid cx cy : Int) : Val → Option Int
  | .const n .. => some n
  | .special "id" .. => some cid
  | .special "x" .. => some cx
  | .special "y" .. => some cy
  | .binop op a b .. => do
    let av ← a.evalCore cid cx cy
    let bv ← b.evalCore cid cx cy
    match op with
    | "add" => some (av + bv)
    | "sub" => some (av - bv)
    | "mul" => some (av * bv)
    | "div" => if bv == 0 then none else some (av.fdiv bv)
    | "rem" => if bv == 0 then none else some (av.fmod bv)
    | "slt" => some (if av < bv then 1 else 0)
    | "eq"  => some (if av == bv then 1 else 0)
    | "ne"  => some (if av != bv then 1 else 0)
    | "and" => some (if av != 0 && bv != 0 then (Int.ofNat (av.toNat &&& bv.toNat)) else 0)
    | "or"  => some (Int.ofNat (av.toNat ||| bv.toNat))
    | "xor" => some (Int.ofNat (av.toNat ^^^ bv.toNat))
    | "sll" => if bv ≥ 0 then some (av * (2 ^ bv.toNat : Int)) else none
    | "sra" => if bv ≥ 0 then some (av.fdiv (2 ^ bv.toNat : Int)) else none
    | _ => none
  | .select p t f .. => do
    let pv ← p.evalCore cid cx cy
    if pv != 0 then t.evalCore cid cx cy else f.evalCore cid cx cy
  | .clamp x lo hi .. => do
    let xv ← x.evalCore cid cx cy
    let lv ← lo.evalCore cid cx cy
    let hv ← hi.evalCore cid cx cy
    some (max lv (min hv xv))
  | _ => none

end Val

/-- A typed memory/register reference (`MemRef`). -/
structure MemRef where
  id : Int
  space : Space
  faces : Nat
  nbytes : Nat
  offset : Val
  deriving Repr, Inhabited

/-- Placement slot assigned by Stage-3 `place()` (`Slot`). -/
structure Slot where
  valId : Int
  space : Space
  atAddr : Nat
  size : Nat
  depth : Nat
  outputIdx : Option Nat
  ring : List Int    -- Loop opener IDs along which this slot ring-buffers
  deriving Repr, Inhabited

def Slot.endAddr (s : Slot) : Nat := s.atAddr + s.size

/-- Synchronization channel transport kind. -/
inductive SyncVia where
  | sem
  | counter
  deriving DecidableEq, Repr, Inhabited, BEq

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
  hasTest : Bool       -- true for `while_loop`
  test : Option Val := none
  scalars : List Val := []
  isLoop : Bool        -- true for RANGE, false for IF
  deriving Repr, Inhabited

structure McastInfo where
  noc : Nat
  leader : Val
  target : Val
  rect : Val
  peers : Val
  rootX : Option Val
  rootY : Option Val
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

structure BarrierInfo where
  leader : Val
  target : Val
  rect : Val
  peers : Val
  deriving Repr, Inhabited

structure RouteInfo where
  barrier : BarrierInfo
  peer : Val
  peerX : Option Val := none
  peerY : Option Val := none
  valid : Val
  capacity : Nat
  deriving Repr, Inhabited

structure PortInfo where
  isPush : Bool
  bufId : Int
  peer : Val
  sources : List Nat
  targets : List Nat
  depth : Nat
  deriving Repr, Inhabited

structure RemoteReadInfo where
  peer : Val
  deriving Repr, Inhabited

/-- Exhaustive Stage-4 Op kinds (every IR op must match one constructor). -/
inductive OpKind where
  | dmaRead
  | dmaWrite
  | dmaL1Copy
  | dmaMcast (m : McastInfo)
  | commMcast (m : McastInfo)
  | commSend (s : SendInfo)
  | commGather (g : GatherInfo)
  | commBarrier (b : BarrierInfo)
  | commRoute (r : RouteInfo)
  | commPort (p : PortInfo)
  | commRemoteRead (rr : RemoteReadInfo)
  | commExchange (nbytes : Nat)
  | scalarStore (index : Val) (value : Val)
  | scalarStep (opener : Int) (values : List Val)
  | unpack (dstSpace : Space) (isEmpty : Bool)
  | fpu (planKind : String) (releaseMask : Nat)  -- bit0 = A, bit1 = B; movd2a/movd2b occupy bank
  | sfpu (scalar : Option Val := none)
  | pack (accumulate : Option Val := none)
  | range (r : RegionInfo)
  | ifOp (r : RegionInfo)
  | elseOp (opener : Int)
  | endOp (opener : Int)
  | sync (s : SyncInfo)
  deriving Repr, Inhabited

/-- One Stage-4 IR operation. -/
structure Op where
  id : Int
  kind : OpKind
  role : Option Role
  scope : List Int      -- Enclosing opener IDs (negative = else arm ~opener)
  src : List MemRef
  dst : List MemRef
  origin : String
  deriving Repr, Inhabited

def openerOf (k : Int) : Int := if k < 0 then -k - 1 else k

/-- Whole Stage-4 (`streams`) KernelProgram handed to Lean `checkSafe`. -/
structure Program where
  name : String
  gridCols : Nat
  gridRows : Nat
  cores : Nat
  l1Limit : Nat
  params : List (Int × Int) := [] -- Declared host-checked `[lo, hi]` bounds for each launch scalar
  inputs : List MemRef
  outputs : List MemRef
  scratch : List MemRef
  placement : List Slot
  ops : List Op                  -- Unified post-split op list
  streams : Array (List Op)      -- Exactly 5 per-RISC streams (BRISC..TRISC2)
  deriving Repr, Inhabited

namespace Program

def slotOf? (p : Program) (vid : Int) : Option Slot :=
  p.placement.find? (fun s => s.valId == vid)

def rootNbytes? (p : Program) (vid : Int) : Option Nat :=
  match (p.inputs ++ p.outputs ++ p.scratch).find? (fun m => m.id == vid) with
  | some m => some m.nbytes
  | none =>
    let rec findOps : List Op → Option Nat
      | [] => none
      | o :: rest =>
        match (o.dst ++ o.src).find? (fun m => m.id == vid) with
        | some m => some m.nbytes
        | none => findOps rest
    findOps p.ops

def coreCoord (p : Program) (cid : Nat) : Nat × Nat :=
  (cid / p.gridRows, cid % p.gridRows)

def activeCoords (p : Program) : List (Nat × Nat × Nat) :=
  (List.range p.cores).map fun cid =>
    let (x, y) := p.coreCoord cid
    (cid, x, y)

end Program

-- **** JSON Decoder: Python Stage-4 KernelProgram -> Lean Program ****

section Decode
open Blackhole.Json

private partial def decodeVal (j : Value) : Except String Val := do
  let op ← j.reqStr "op"
  let lo ← j.reqInt "vmin"
  let hi ← j.reqInt "vmax"
  match op with
  | "const" => return .const (← j.reqInt "arg") lo hi
  | "special" => return .special (← j.reqStr "arg") lo hi
  | "param" => return .param (← j.reqNat "idx") (← j.reqStr "name") lo hi
  | "index" => return .index (← j.reqInt "opener") lo hi
  | "load_l1" =>
    let bufOffset ← decodeVal (← j.req "buf_offset")
    let idx ← decodeVal (← j.req "idx")
    let sw ← j.reqNat "stride_words"
    return .loadL1 (← j.reqInt "buf") bufOffset idx sw lo hi
  | "state" => return .state (← j.reqInt "opener") (← j.reqNat "slot") lo hi
  | "result" => return .result (← j.reqInt "opener") (← j.reqNat "slot") lo hi
  | "select" =>
    let args ← j.reqArr "src"
    if args.size ≠ 3 then throw "select expects 3 operands"
    return .select (← decodeVal args[0]!) (← decodeVal args[1]!) (← decodeVal args[2]!) lo hi
  | "clamp" =>
    let args ← j.reqArr "src"
    if args.size ≠ 3 then throw "clamp expects 3 operands"
    return .clamp (← decodeVal args[0]!) (← decodeVal args[1]!) (← decodeVal args[2]!) lo hi
  | _ =>
    let args ← j.reqArr "src"
    if args.size ≠ 2 then throw s!"binop '{op}' expects 2 operands"
    return .binop op (← decodeVal args[0]!) (← decodeVal args[1]!) lo hi

private def decodeSpace (s : String) : Except String Space :=
  match Space.ofStr? s with
  | some sp => .ok sp
  | none => .error s!"unknown space '{s}'"

private def decodeRole (n : Nat) : Except String Role :=
  match Role.ofNat? n with
  | some r => .ok r
  | none => .error s!"invalid role {n}"

private def decodeMemRef (j : Value) : Except String MemRef := do
  let id ← j.reqInt "id"
  let space ← decodeSpace (← j.reqStr "space")
  let faces ← j.reqNat "faces"
  let nbytes ← j.reqNat "nbytes"
  let offset ← decodeVal (← j.req "offset")
  return { id, space, faces, nbytes, offset }

private def decodeSlot (j : Value) : Except String Slot := do
  let valId ← j.reqInt "id"
  let space ← decodeSpace (← j.reqStr "space")
  let atAddr ← j.reqNat "at"
  let size ← j.reqNat "size"
  let depth ← j.reqNat "depth"
  let outputIdx := match j.get? "output" with
    | some (.int n) => if n ≥ 0 then some n.toNat else none
    | _ => none
  let ringArr ← j.reqArr "ring"
  let ring ← ringArr.toList.mapM (fun v => match v.asInt? with | some n => .ok n | none => .error "ring id must be int")
  return { valId, space, atAddr, size, depth, outputIdx, ring }

private def decodeMcast (j : Value) : Except String McastInfo := do
  let noc ← j.reqNat "noc"
  let leader ← decodeVal (← j.req "leader")
  let target ← decodeVal (← j.req "target")
  let rect ← decodeVal (← j.req "rect")
  let peers ← decodeVal (← j.req "peers")
  let rootX ← match j.get? "root_x" with | some (.obj _) => some <$> decodeVal (j.get? "root_x" |>.get!) | _ => pure none
  let rootY ← match j.get? "root_y" with | some (.obj _) => some <$> decodeVal (j.get? "root_y" |>.get!) | _ => pure none
  return { noc, leader, target, rect, peers, rootX, rootY }

private def decodeBarrier (j : Value) : Except String BarrierInfo := do
  return {
    leader := ← decodeVal (← j.req "leader")
    target := ← decodeVal (← j.req "target")
    rect := ← decodeVal (← j.req "rect")
    peers := ← decodeVal (← j.req "peers")
  }

private def decodeOpKind (j : Value) : Except String OpKind := do
  let k ← j.reqStr "kind"
  match k with
  | "dma_read" => return .dmaRead
  | "dma_write" => return .dmaWrite
  | "dma_l1_copy" => return .dmaL1Copy
  | "dma_mcast" => return .dmaMcast (← decodeMcast j)
  | "comm_mcast" => return .commMcast (← decodeMcast j)
  | "comm_send" =>
    return .commSend {
      peerX := ← decodeVal (← j.req "peer_x")
      peerY := ← decodeVal (← j.req "peer_y")
      fromX := ← decodeVal (← j.req "from_x")
      fromY := ← decodeVal (← j.req "from_y")
      sendPred := ← decodeVal (← j.req "send_pred")
      recvPred := ← decodeVal (← j.req "recv_pred")
    }
  | "comm_gather" =>
    return .commGather {
      rootX := ← decodeVal (← j.req "root_x")
      rootY := ← decodeVal (← j.req "root_y")
      atSlot := ← decodeVal (← j.req "at")
      count := ← j.reqNat "count"
      pred := ← decodeVal (← j.req "pred")
      isRoot := ← decodeVal (← j.req "is_root")
      singleRoot := j.optBool "single_root" true
    }
  | "comm_barrier" => return .commBarrier (← decodeBarrier j)
  | "comm_route" =>
    let peerX ← match j.get? "peer_x" with | some (.obj _) => some <$> decodeVal (j.get? "peer_x" |>.get!) | _ => pure none
    let peerY ← match j.get? "peer_y" with | some (.obj _) => some <$> decodeVal (j.get? "peer_y" |>.get!) | _ => pure none
    return .commRoute {
      barrier := ← decodeBarrier j
      peer := ← decodeVal (← j.req "peer")
      peerX
      peerY
      valid := ← decodeVal (← j.req "valid")
      capacity := ← j.reqNat "capacity"
    }
  | "comm_port" =>
    let srcs ← (← j.reqArr "sources").toList.mapM (fun v => match v.asNat? with | some n => .ok n | none => .error "port src must be nat")
    let dsts ← (← j.reqArr "targets").toList.mapM (fun v => match v.asNat? with | some n => .ok n | none => .error "port dst must be nat")
    return .commPort {
      isPush := ← j.reqBool "is_push"
      bufId := ← j.reqInt "buf_id"
      peer := ← decodeVal (← j.req "peer")
      sources := srcs
      targets := dsts
      depth := ← j.reqNat "depth"
    }
  | "comm_remote_read" => return .commRemoteRead { peer := ← decodeVal (← j.req "peer") }
  | "comm_exchange" => return .commExchange (← j.reqNat "nbytes")
  | "scalar_store" => return .scalarStore (← decodeVal (← j.req "index")) (← decodeVal (← j.req "value"))
  | "scalar_step" =>
    let opener ← j.reqInt "opener"
    let vals ← (← j.reqArr "values").toList.mapM decodeVal
    return .scalarStep opener vals
  | "unpack" => return .unpack (← decodeSpace (← j.reqStr "dst_space")) (j.optBool "is_empty" false)
  | "fpu" => return .fpu (← j.reqStr "plan_kind") (← j.reqNat "release")
  | "sfpu" =>
    let sc ← match j.get? "scalar" with | some (.obj _) => some <$> decodeVal (j.get? "scalar" |>.get!) | _ => pure none
    return .sfpu sc
  | "pack" =>
    let acc ← match j.get? "accumulate" with | some (.obj _) => some <$> decodeVal (j.get? "accumulate" |>.get!) | _ => pure none
    return .pack acc
  | "range" =>
    let test ← match j.get? "test" with | some (.obj _) => some <$> decodeVal (j.get? "test" |>.get!) | _ => pure none
    let scalars ← match j.get? "scalars" with
      | some (.arr xs) => xs.toList.mapM decodeVal
      | _ => pure []
    return .range {
      opener := ← j.reqInt "opener"
      bound := ← decodeVal (← j.req "bound")
      hasTest := j.optBool "has_test" test.isSome
      test
      scalars
      isLoop := true
    }
  | "if" =>
    let scalars ← match j.get? "scalars" with
      | some (.arr xs) => xs.toList.mapM decodeVal
      | _ => pure []
    return .ifOp {
      opener := ← j.reqInt "opener"
      bound := ← decodeVal (← j.req "bound")
      hasTest := false
      test := none
      scalars
      isLoop := false
    }
  | "else" => return .elseOp (← j.reqInt "opener")
  | "end" => return .endOp (← j.reqInt "opener")
  | "sync" =>
    let via ← match (← j.reqStr "via") with
      | "sem" => pure SyncVia.sem
      | "counter" => pure SyncVia.counter
      | other => throw s!"unknown sync transport '{other}'"
    return .sync {
      src := ← decodeRole (← j.reqNat "src")
      dst := ← decodeRole (← j.reqNat "dst")
      via
      slot := ← j.reqNat "slot"
      credits := ← j.reqNat "credits"
      reason := j.optStr "reason" ""
    }
  | other => throw s!"unknown op kind '{other}'"

private def decodeOp (j : Value) : Except String Op := do
  let id ← j.reqInt "id"
  let kind ← decodeOpKind (← j.req "op")
  let role ← match j.get? "role" with
    | some (.int n) => if n ≥ 0 then some <$> decodeRole n.toNat else pure none
    | _ => pure none
  let scope ← (← j.reqArr "scope").toList.mapM (fun v => match v.asInt? with | some n => .ok n | none => .error "scope must be int")
  let src ← (← j.reqArr "src").toList.mapM decodeMemRef
  let dst ← (← j.reqArr "dst").toList.mapM decodeMemRef
  let origin := j.optStr "origin" ""
  return { id, kind, role, scope, src, dst, origin }

private def decodeParamBounds (j : Value) : Except String (Int × Int) := do
  match j.asArr? with
  | some xs =>
    if xs.size ≠ 2 then throw "param bounds must be [lo, hi]"
    match xs[0]!.asInt?, xs[1]!.asInt? with
    | some lo, some hi => .ok (lo, hi)
    | _, _ => throw "param bounds must be ints"
  | none => throw "param bounds must be array"

def decodeProgram (j : Value) : Except String Program := do
  let name ← j.reqStr "name"
  let gridCols ← j.reqNat "grid_cols"
  let gridRows ← j.reqNat "grid_rows"
  let cores ← j.reqNat "cores"
  let l1Limit ← j.reqNat "l1_limit"
  let params ← (← j.reqArr "params").toList.mapM decodeParamBounds
  let inputs ← (← j.reqArr "inputs").toList.mapM decodeMemRef
  let outputs ← (← j.reqArr "outputs").toList.mapM decodeMemRef
  let scratch ← (← j.reqArr "scratch").toList.mapM decodeMemRef
  let placement ← (← j.reqArr "placement").toList.mapM decodeSlot
  let ops ← (← j.reqArr "ops").toList.mapM decodeOp
  let streamsArr ← j.reqArr "streams"
  if streamsArr.size ≠ 5 then throw s!"expected 5 streams, got {streamsArr.size}"
  let mut streams : Array (List Op) := #[]
  for s in streamsArr do
    match s.asArr? with
    | some xs => streams := streams.push (← xs.toList.mapM decodeOp)
    | none => throw "stream must be array"
  return { name, gridCols, gridRows, cores, l1Limit, params, inputs, outputs, scratch, placement, ops, streams }

end Decode

end Blackhole
