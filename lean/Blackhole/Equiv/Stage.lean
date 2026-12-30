import Blackhole.Equiv.KernelMath

/- Denotational semantics of the value-carrying projection of a streams program.
   Each binding denotes a tile at *any* worker and iteration. A peer read
   changes the evaluation point, so no replay of a program prefix is necessary. -/
namespace Blackhole.Equiv.Stage
open BHField

structure Point where
  cid : Nat
  rows : Nat
  card : Bool
  iter : Nat → Nat := fun _ => 0

def Point.atLoop (p : Point) (id i : Nat) : Point :=
  { p with iter := fun j => if j = id then i else p.iter j }

inductive Idx where
  | const (n : Nat)
  | id | coreX | coreY | index (id : Nat)
  | add (a b : Idx) | sub (a b : Idx) | mul (a b : Idx) | div (a b : Idx) | rem (a b : Idx)
  | slt (a b : Idx) | eq (a b : Idx) | ne (a b : Idx)
  | and (a b : Idx) | or (a b : Idx) | xor : Idx → Idx → Idx
  | select (a b c : Idx) | clamp : Idx → Idx → Idx → Idx

def Idx.eval (p : Point) : Idx → Nat
  | .const n => n
  | .id => p.cid
  | .coreX => p.cid / p.rows
  | .coreY => p.cid % p.rows
  | .index k => p.iter k
  | .add x y => eval p x + eval p y
  | .sub x y => eval p x - eval p y
  | .mul x y => eval p x * eval p y
  | .div x y => eval p x / eval p y
  | .rem x y => eval p x % eval p y
  | .slt x y => if eval p x < eval p y then 1 else 0
  | .eq x y => if eval p x = eval p y then 1 else 0
  | .ne x y => if eval p x ≠ eval p y then 1 else 0
  | .and x y => eval p x &&& eval p y
  | .or x y => eval p x ||| eval p y
  | .xor x y => eval p x ^^^ eval p y
  | .select x y z => if eval p x = 0 then eval p z else eval p y
  | .clamp x y z => Nat.max (eval p y) (Nat.min (eval p z) (eval p x))

structure Ref where
  id : Nat
  off : Idx := .const 0
  faces : Nat := 1
  rows : Nat := 16
  pitch : Nat := 1
  width : Nat := 0
  rowPitch : Nat := 0

abbrev Value (R : Type) := Point → TileFn R
abbrev Regs (R : Type) := Nat → Value R
abbrev Env (R : Type) := Nat → List Nat → R

@[simp] theorem sliceTile_zero_one {R : Type} (x : TileFn R) : sliceTile x 0 1 = x := by
  funext f r c
  simp [sliceTile]

variable {R : Type} [BHField R]

def readRef (m : Regs R) (v : Ref) (p : Point) : TileFn R :=
  if v.rowPitch = 0 then sliceTile (m v.id p) (v.off.eval p) v.pitch
  else sliceTile2D (m v.id p) (v.off.eval p) v.width v.rowPitch

def put (m : Regs R) (id : Nat) (v : Value R) : Regs R := fun k => if k = id then v else m k

inductive Lane (R : Type) where
  | lit (x : R)
  | arg (i : Nat)
  | row | col
  | unary (op : UnaryOp) (x : Lane R)
  | binary (op : BinaryOp) (x y : Lane R)
  | choose (lt : Bool) (x y t f : Lane R)

def Lane.eval (args : Nat → R) (r c : Nat) : Lane R → R
  | .lit x => x
  | .arg i => args i
  | .row => ofRat r 1
  | .col => ofRat c 1
  | .unary op x => evalUnary op (eval args r c x)
  | .binary op x y => evalBinary op (eval args r c x) (eval args r c y)
  | .choose lt x y t f =>
    if (if lt then BHField.lt else BHField.eq) (eval args r c x) (eval args r c y)
    then eval args r c t else eval args r c f

inductive Plan (R : Type) where
  | copy | transpose | ones | zero
  | lanes (expr : Lane R)
  | stack
  | bcast (r c : Option Nat)
  | mma | add (bc : Nat) | sub (bc : Nat) | mul (bc : Nat)
  | row (op : ReduceOp) | col (op : ReduceOp) | total (op : ReduceOp) (valid : Option Nat)
  | swap_adjacent | rotate_pairs | shift_rows (n : Int) | shift_cols (n : Int)
  | sort_step (dist size : Nat) (desc : Bool)
  | pack (mask : Option (Nat × Nat × Nat × Nat × R)) (relu : Option (Option R)) (accumulate : Option Idx)
  | peer (x y : Idx)
  | exchange
  | gather (isRoot : Idx)
  | pool (op : ReduceOp)

def Plan.eval (m : Regs R) (dst : Ref) (src : List Ref) (p : Point) (op : Plan R) : TileFn R :=
  let ref := fun i => src.getD i ⟨0, .const 0, 1, 16, 1, 0, 0⟩
  let a := fun i => readRef m (ref i) p
  let bc := fun i b => fpuBcastSrc (a i) (ref i).faces b
  match op with
  | .copy => a 0
  | .transpose => unpackTranspose (a 0)
  | .ones => fun _ _ _ => one
  | .zero => fun _ _ _ => BHField.zero
  | .lanes e => fun f r c =>
      e.eval (fun i => a i (if (ref i).faces = 1 ∧ dst.faces > 1 then 0 else f) r c) r c
  | .stack => sfpuStack (src.map fun v => readRef m v p) (ref 0).faces
  | .bcast r c => sfpuBcast (a 0) r c
  | .mma => fpuMma (a 0) (a 1) (a 2) (ref 2).faces
  | .add b => fpuAdd (bc 0 b) (a 1)
  | .sub b => fpuSub (a 0) (bc 1 b)
  | .mul b => fpuMulAcc (a 0) (bc 1 b) (a 2)
  | .row op => sfpuRowReduce op (a 0)
  | .col op => sfpuColReduce op (ref 0).rows (a 0)
  | .total op valid => sfpuAllReduce op (ref 0).faces valid (a 0)
  | .swap_adjacent => sfpuSwapAdjacent (a 0)
  | .rotate_pairs => sfpuRotatePairs (a 0)
  | .shift_rows n => sfpuShiftRows n (ref 0).rows (a 0)
  | .shift_cols n => sfpuShiftCols n (a 0)
  | .sort_step d s b => sfpuSortStep d s b (a 0)
  | .pack mask relu accumulate =>
    let x := match mask with
      | none => a 0
      | some (nr, nc, h, w, fill) => packMask (a 0) nr nc (ref 0).rows h w fill
    let y := match relu with
      | none => x
      | some none => packRelu x
      | some (some t) => packReluThresh x t
    match accumulate with
    | none => y
    | some pred => fun f r c =>
      if 0 < pred.eval p then BHField.add (readRef m dst p f r c) (y f r c) else y f r c
  | .peer x y => readRef m (ref 0) {p with cid := x.eval p * p.rows + y.eval p}
  | .exchange => readRef m (ref 0) {p with card := !p.card}
  | .gather root => fun f r c =>
    if root.eval p = 0 then readRef m dst p f r c
    else commGather (fun cid => readRef m (ref 0) {p with cid}) id (ref 0).faces f r c
  | .pool op => sfpuColReduce op (ref 2).rows (a 2)

structure Write (R : Type) where
  faces : Nat
  trips : Point → Nat
  active : Point → Nat → Bool
  offset : Point → Nat → Nat
  value : Point → Nat → TileFn R

structure Frame (R : Type) where
  regs : Regs R
  writes : List (Write R) := []

abbrev Step (R : Type) := Nat → Frame R → Frame R

def run (ops : List (Step R)) (out : Nat) (s : Frame R) := ops.foldl (fun t op => op out t) s

def input (id slot : Nat) (layout : TileLayout) (shape : List Nat) (env : TwoCardEnv R) : Step R :=
  fun _ s => { s with regs := put s.regs id fun p => readTiledInput (env p.card) slot layout shape }

-- External L1 tensors have a leading worker axis. Do not silently identify two
-- workers' inputs, even when both workers read the same local address.
def workerInput (id slot : Nat) (layout : TileLayout) (shape : List Nat) (env : TwoCardEnv R) : Step R :=
  let localEnv := fun (p : Point) i (cs : List Nat) => env p.card i [p.cid * shape.foldl (· * ·) 1 + cs.getD 0 0]
  fun _ s => { s with regs := put s.regs id fun p => readTiledInput (localEnv p) slot layout shape }

def instr (dst : Ref) (src : List Ref) (op : Plan R) : Step R := fun out s =>
  let v := fun p => op.eval s.regs dst src p
  let w : Write R := ⟨dst.faces, fun _ => 1, fun _ _ => true, fun p _ => dst.off.eval p, fun p _ => v p⟩
  { regs := put s.regs dst.id v, writes := if dst.id = out then s.writes ++ [w] else s.writes }

-- Partial writes to worker-local scratch must not replace the entire register.
-- Evaluate the instruction (including any pack accumulation) in the old version.
def scratchInstr (dst : Ref) (src : List Ref) (op : Plan R) : Step R := fun out s =>
  let t := instr dst src op out s
  { t with regs := put s.regs dst.id fun p =>
      patchTile (s.regs dst.id p) (dst.off.eval p) dst.faces (t.regs dst.id p) }

def guardWrite (b : Point → Bool) (w : Write R) : Write R :=
  {w with active := fun p i => b p && w.active p i}

def branch (pred : Idx) (yes no : List (Step R)) : Step R := fun out s =>
  let t := run yes out ⟨s.regs, []⟩
  let e := run no out ⟨s.regs, []⟩
  let b := fun p => decide (pred.eval p ≠ 0)
  { regs := fun k p f r c => if b p then t.regs k p f r c else e.regs k p f r c
    writes := s.writes ++ t.writes.map (guardWrite b) ++ e.writes.map (guardWrite (fun p => !b p)) }

-- Rectangular loop nests. The bridge rejects bounds depending on outer indices.
def nest (id : Nat) (bound : Idx) (w : Write R) : Write R :=
  let point := fun p i => Point.atLoop p id (i / w.trips p)
  { faces := w.faces, trips := fun p => bound.eval p * w.trips p
    active := fun p i => w.active (point p i) (i % w.trips p)
    offset := fun p i => w.offset (point p i) (i % w.trips p)
    value := fun p i => w.value (point p i) (i % w.trips p) }

def rangeOp (id : Nat) (bound : Idx) (body : List (Step R)) : Step R := fun out s =>
  { s with writes := s.writes ++ (run body out ⟨s.regs, []⟩).writes.map (nest id bound) }

-- Products keep the state of a recurrence typed, regardless of carry count.
structure Carries (R S : Type) where
  init : Regs R → Point → S
  bind : Regs R → (Point → S) → Regs R
  next : Regs R → Point → S
  save : Regs R → (Point → S) → Regs R

def carry (init : Ref) (arg : Nat) (next : Ref) (dst : Nat) : Carries R (TileFn R) :=
  ⟨fun m => readRef m init, fun m => put m arg, fun m => readRef m next, fun m => put m dst⟩

def pair {A B : Type} (a : Carries R A) (b : Carries R B) : Carries R (A × B) where
  init m p := (a.init m p, b.init m p)
  bind m v := b.bind (a.bind m fun p => (v p).1) fun p => (v p).2
  next m p := (a.next m p, b.next m p)
  save m v := b.save (a.save m fun p => (v p).1) fun p => (v p).2

def recur {S : Type} (id : Nat) (bound : Idx) (cs : Carries R S) (body : List (Step R)) : Step R := fun out s =>
  let stateAt := fun p => loopFold (cs.init s.regs p) (fun i acc =>
    let regs := cs.bind s.regs (fun _ => acc)
    cs.next (run body out ⟨regs, []⟩).regs (p.atLoop id i))
  -- At iteration i, writes in the body see the prefix of length i, not the
  -- final carry. As with rangeOp, nest enumerates the actual active writes.
  let regs := cs.bind s.regs fun p => stateAt (p.atLoop id 0) (p.iter id)
  let ws := (run body out ⟨regs, []⟩).writes
  { regs := cs.save s.regs fun p => stateAt p (bound.eval p)
    writes := s.writes ++ ws.map (nest id bound) }

def stmtAt (defaultW : Write R) : List (Write R) → Nat → Write R
  | [], _ => defaultW
  | [w], _ => w
  | w :: v :: ws, i => if i = 0 then w else stmtAt defaultW (v :: ws) (i - 1)

def writes (ops : List (Step R)) (out cores rows : Nat) (card : Bool) (layout : TileLayout)
    (unknown : Regs R) : MultiWrites R :=
  let ws := (run ops out ⟨unknown, []⟩).writes
  let pt := fun cid => Point.mk cid rows card (fun _ => 0)
  let stmt := stmtAt ⟨0, fun _ => 0, fun _ _ => false, fun _ _ => 0, fun _ _ => unknown 0 (pt 0)⟩ ws
  { outLayout := layout, cores, numStmts := ws.length
    trips := fun i cid => (stmt i).trips (pt cid)
    active := fun i cid => (stmt i).active (pt cid)
    localFaces := fun i => (stmt i).faces
    writeOff := fun i cid => (stmt i).offset (pt cid)
    writeVal := fun i cid => (stmt i).value (pt cid) }

end Blackhole.Equiv.Stage
