/-
  Tiny zero-dependency JSON parser for Blackhole Stage-4 IR transport.
  Keeps `bh_check` free of `libLean` so `lake build` compiles in ~2s and runs in <2ms.
-/
namespace Blackhole.Json

inductive Value where
  | null | bool (b : Bool) | int (n : Int) | str (s : String)
  | arr (xs : Array Value) | obj (kvs : Array (String × Value))
  deriving Repr, Inhabited

namespace Value

def get? : Value → String → Option Value
  | .obj kvs, k => (kvs.find? (fun p => p.1 == k)).map (·.2)
  | _, _ => none

def asInt? : Value → Option Int | .int n => some n | _ => none
def asNat? : Value → Option Nat | .int n => if n ≥ 0 then some n.toNat else none | _ => none
def asBool? : Value → Option Bool | .bool b => some b | _ => none
def asStr? : Value → Option String | .str s => some s | _ => none
def asArr? : Value → Option (Array Value) | .arr xs => some xs | _ => none

def toExcept (o : Option α) (msg : String) : Except String α := match o with | some a => .ok a | none => .error msg

def req (v : Value) (k : String) : Except String Value :=
  toExcept (v.get? k) s!"missing field '{k}'"

private def reqAs (v : Value) (k ty : String) (f : Value → Option α) : Except String α := do
  toExcept (f (← v.req k)) s!"field '{k}' must be {ty}"

def reqInt (v : Value) (k : String) := v.reqAs k "int" asInt?
def reqNat (v : Value) (k : String) := v.reqAs k "non-negative int" asNat?
def reqBool (v : Value) (k : String) := v.reqAs k "bool" asBool?
def reqStr (v : Value) (k : String) := v.reqAs k "string" asStr?
def reqArr (v : Value) (k : String) := v.reqAs k "array" asArr?
def optBool (v : Value) (k : String) (d : Bool := false) : Bool := (v.get? k >>= asBool?).getD d
def optStr (v : Value) (k : String) (d : String := "") : String := (v.get? k >>= asStr?).getD d

end Value

private structure State where
  chars : Array Char
  pos : Nat

private def skipWs (st : State) : State := Id.run do
  let mut p := st.pos
  while p < st.chars.size && " \t\n\r".contains st.chars[p]! do p := p + 1
  return { st with pos := p }

private def parseString (st : State) : Except String (String × State) := Id.run do
  if st.pos ≥ st.chars.size || st.chars[st.pos]! != '"' then return .error s!"expected '\"' at {st.pos}"
  let mut p := st.pos + 1
  let mut out : Array Char := #[]
  while p < st.chars.size do
    let c := st.chars[p]!
    if c == '"' then return .ok (String.ofList out.toList, { st with pos := p + 1 })
    if c == '\\' then
      p := p + 1
      if p ≥ st.chars.size then return .error "unterminated escape"
      let e := st.chars[p]!
      out := out.push (match e with | 'n' => '\n' | 'r' => '\r' | 't' => '\t' | _ => e)
    else out := out.push c
    p := p + 1
  return .error "unterminated string"

private def parseInt (st : State) : Except String (Int × State) := Id.run do
  let mut p := st.pos
  let neg := p < st.chars.size && st.chars[p]! == '-'
  if neg then p := p + 1
  let start := p
  let mut acc : Nat := 0
  while p < st.chars.size && '0' ≤ st.chars[p]! && st.chars[p]! ≤ '9' do
    acc := acc * 10 + (st.chars[p]!.toNat - '0'.toNat)
    p := p + 1
  if p == start then return .error s!"expected integer at {st.pos}"
  if p < st.chars.size && ".eE".contains st.chars[p]! then
    while p < st.chars.size && ("0123456789.eE+-".contains st.chars[p]!) do p := p + 1
  return .ok (if neg then -(acc : Int) else (acc : Int), { st with pos := p })

private def matchWord (st : State) (w : String) : Option State :=
  let cs := w.toList.toArray
  if st.pos + cs.size > st.chars.size then none
  else if (List.range cs.size).all (fun i => st.chars[st.pos + i]! == cs[i]!) then some { st with pos := st.pos + cs.size }
  else none

private def parseSeq (st : State) (close : Char) (item : State → Except String (α × State)) : Except String (Array α × State) := do
  let mut st := skipWs { st with pos := st.pos + 1 }
  let mut xs : Array α := #[]
  if st.pos < st.chars.size && st.chars[st.pos]! == close then return (xs, { st with pos := st.pos + 1 })
  repeat
    let (v, st') ← item (skipWs st)
    xs := xs.push v
    st := skipWs st'
    if st.pos ≥ st.chars.size then throw "unterminated sequence"
    let sep := st.chars[st.pos]!
    if sep == close then return (xs, { st with pos := st.pos + 1 })
    else if sep == ',' then st := { st with pos := st.pos + 1 }
    else throw s!"expected ',' or '{close}' at {st.pos}"

private partial def parseValue (st : State) : Except String (Value × State) := do
  let st := skipWs st
  if st.pos ≥ st.chars.size then throw "unexpected EOF"
  let c := st.chars[st.pos]!
  if c == '"' then let (s, st) ← parseString st; return (.str s, st)
  if c == '-' || ('0' ≤ c && c ≤ '9') then let (n, st) ← parseInt st; return (.int n, st)
  if c == '[' then let (xs, st) ← parseSeq st ']' parseValue; return (.arr xs, st)
  if c == '{' then
    let (kvs, st) ← parseSeq st '}' fun st => do
      let (k, st) ← parseString st
      let st := skipWs st
      if st.pos ≥ st.chars.size || st.chars[st.pos]! != ':' then throw s!"expected ':' at {st.pos}"
      let (v, st) ← parseValue { st with pos := st.pos + 1 }
      return ((k, v), st)
    return (.obj kvs, st)
  if let some st' := matchWord st "true" then return (.bool true, st')
  if let some st' := matchWord st "false" then return (.bool false, st')
  if let some st' := matchWord st "null" then return (.null, st')
  throw s!"unexpected character '{c}' at {st.pos}"

def parse (s : String) : Except String Value := do
  let (v, st') ← parseValue { chars := s.toList.toArray, pos := 0 }
  let st'' := skipWs st'
  if st''.pos ≠ st''.chars.size then throw s!"trailing data at {st''.pos}"
  return v

def escapeStr (s : String) : String :=
  s.foldl (fun acc c => match c with | '"' => acc ++ "\\\"" | '\\' => acc ++ "\\\\" | '\n' => acc ++ "\\n" | '\r' => acc ++ "\\r" | '\t' => acc ++ "\\t" | _ => acc.push c) ""

end Blackhole.Json
