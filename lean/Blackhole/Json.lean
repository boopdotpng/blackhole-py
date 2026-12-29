/-
  Tiny zero-dependency JSON parser for Blackhole Stage-4 IR transport.
  Keeps `bh_check` free of `libLean` so `lake build` compiles in ~2s and runs in <2ms.
-/
namespace Blackhole.Json

inductive Value where
  | null
  | bool (b : Bool)
  | int (n : Int)
  | str (s : String)
  | arr (xs : Array Value)
  | obj (kvs : Array (String × Value))
  deriving Repr, Inhabited

namespace Value

def get? (v : Value) (k : String) : Option Value :=
  match v with
  | .obj kvs => (kvs.find? (fun p => p.1 == k)).map (·.2)
  | _ => none

def asInt? : Value → Option Int
  | .int n => some n
  | _ => none

def asNat? : Value → Option Nat
  | .int n => if n ≥ 0 then some n.toNat else none
  | _ => none

def asBool? : Value → Option Bool
  | .bool b => some b
  | _ => none

def asStr? : Value → Option String
  | .str s => some s
  | _ => none

def asArr? : Value → Option (Array Value)
  | .arr xs => some xs
  | _ => none

def req (v : Value) (k : String) : Except String Value :=
  match v.get? k with
  | some x => .ok x
  | none => .error s!"missing field '{k}'"

def reqInt (v : Value) (k : String) : Except String Int := do
  match (← v.req k).asInt? with
  | some n => .ok n
  | none => .error s!"field '{k}' must be int"

def reqNat (v : Value) (k : String) : Except String Nat := do
  match (← v.req k).asNat? with
  | some n => .ok n
  | none => .error s!"field '{k}' must be non-negative int"

def reqBool (v : Value) (k : String) : Except String Bool := do
  match (← v.req k).asBool? with
  | some b => .ok b
  | none => .error s!"field '{k}' must be bool"

def reqStr (v : Value) (k : String) : Except String String := do
  match (← v.req k).asStr? with
  | some s => .ok s
  | none => .error s!"field '{k}' must be string"

def reqArr (v : Value) (k : String) : Except String (Array Value) := do
  match (← v.req k).asArr? with
  | some xs => .ok xs
  | none => .error s!"field '{k}' must be array"

def optInt (v : Value) (k : String) (d : Int := 0) : Int :=
  match v.get? k with
  | some (.int n) => n
  | _ => d

def optNat (v : Value) (k : String) (d : Nat := 0) : Nat :=
  match v.get? k with
  | some (.int n) => if n ≥ 0 then n.toNat else d
  | _ => d

def optBool (v : Value) (k : String) (d : Bool := false) : Bool :=
  match v.get? k with
  | some (.bool b) => b
  | _ => d

def optStr (v : Value) (k : String) (d : String := "") : String :=
  match v.get? k with
  | some (.str s) => s
  | _ => d

end Value

private structure State where
  chars : Array Char
  pos : Nat

private abbrev Parser (α : Type) := State → Except String (α × State)

private def skipWs (st : State) : State := Id.run do
  let mut p := st.pos
  while p < st.chars.size do
    let c := st.chars[p]!
    if c == ' ' || c == '\t' || c == '\n' || c == '\r' then p := p + 1
    else break
  return { st with pos := p }

private def parseString (st : State) : Except String (String × State) := Id.run do
  if st.pos ≥ st.chars.size || st.chars[st.pos]! != '"' then
    return .error s!"expected '\"' at {st.pos}"
  let mut p := st.pos + 1
  let mut out : Array Char := #[]
  while p < st.chars.size do
    let c := st.chars[p]!
    if c == '"' then
      return .ok (String.ofList out.toList, { st with pos := p + 1 })
    else if c == '\\' then
      p := p + 1
      if p ≥ st.chars.size then return .error "unterminated escape"
      let e := st.chars[p]!
      let ch := match e with
        | '"' => '"' | '\\' => '\\' | '/' => '/'
        | 'n' => '\n' | 'r' => '\r' | 't' => '\t'
        | _ => e
      out := out.push ch
      p := p + 1
    else
      out := out.push c
      p := p + 1
  return .error "unterminated string"

private def parseInt (st : State) : Except String (Int × State) := Id.run do
  let mut p := st.pos
  let mut neg := false
  if p < st.chars.size && st.chars[p]! == '-' then
    neg := true
    p := p + 1
  let start := p
  let mut acc : Nat := 0
  while p < st.chars.size do
    let c := st.chars[p]!
    if '0' ≤ c && c ≤ '9' then
      acc := acc * 10 + (c.toNat - '0'.toNat)
      p := p + 1
    else break
  if p == start then return .error s!"expected integer at {st.pos}"
  -- Skip optional fractional/exponent part if a float sneaks in
  if p < st.chars.size && (st.chars[p]! == '.' || st.chars[p]! == 'e' || st.chars[p]! == 'E') then
    while p < st.chars.size do
      let c := st.chars[p]!
      if ('0' ≤ c && c ≤ '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-' then p := p + 1
      else break
  let n : Int := if neg then -(acc : Int) else (acc : Int)
  return .ok (n, { st with pos := p })

private def matchWord (st : State) (w : String) : Option State :=
  let cs := w.toList.toArray
  if st.pos + cs.size > st.chars.size then none
  else Id.run do
    for i in [:cs.size] do
      if st.chars[st.pos + i]! != cs[i]! then return none
    return some { st with pos := st.pos + cs.size }

private partial def parseValue (st : State) : Except String (Value × State) := do
  let st := skipWs st
  if st.pos ≥ st.chars.size then throw "unexpected EOF"
  let c := st.chars[st.pos]!
  if c == '"' then
    let (s, st) ← parseString st
    return (.str s, st)
  else if c == '-' || ('0' ≤ c && c ≤ '9') then
    let (n, st) ← parseInt st
    return (.int n, st)
  else if c == '[' then
    let mut st := skipWs { st with pos := st.pos + 1 }
    let mut xs : Array Value := #[]
    if st.pos < st.chars.size && st.chars[st.pos]! == ']' then
      return (.arr xs, { st with pos := st.pos + 1 })
    repeat
      let (v, st') ← parseValue st
      xs := xs.push v
      st := skipWs st'
      if st.pos ≥ st.chars.size then throw "unterminated array"
      let sep := st.chars[st.pos]!
      if sep == ']' then return (.arr xs, { st with pos := st.pos + 1 })
      else if sep == ',' then st := { st with pos := st.pos + 1 }
      else throw s!"expected ',' or ']' at {st.pos}"
  else if c == '{' then
    let mut st := skipWs { st with pos := st.pos + 1 }
    let mut kvs : Array (String × Value) := #[]
    if st.pos < st.chars.size && st.chars[st.pos]! == '}' then
      return (.obj kvs, { st with pos := st.pos + 1 })
    repeat
      st := skipWs st
      let (k, st') ← parseString st
      st := skipWs st'
      if st.pos ≥ st.chars.size || st.chars[st.pos]! != ':' then throw s!"expected ':' at {st.pos}"
      let (v, st'') ← parseValue { st with pos := st.pos + 1 }
      kvs := kvs.push (k, v)
      st := skipWs st''
      if st.pos ≥ st.chars.size then throw "unterminated object"
      let sep := st.chars[st.pos]!
      if sep == '}' then return (.obj kvs, { st with pos := st.pos + 1 })
      else if sep == ',' then st := { st with pos := st.pos + 1 }
      else throw s!"expected ',' or '}}' at {st.pos}"
  else if let some st' := matchWord st "true" then return (.bool true, st')
  else if let some st' := matchWord st "false" then return (.bool false, st')
  else if let some st' := matchWord st "null" then return (.null, st')
  else throw s!"unexpected character '{c}' at {st.pos}"

def parse (s : String) : Except String Value := do
  let st : State := { chars := s.toList.toArray, pos := 0 }
  let (v, st') ← parseValue st
  let st'' := skipWs st'
  if st''.pos ≠ st''.chars.size then
    throw s!"trailing data at {st''.pos}"
  return v

def escapeStr (s : String) : String :=
  s.foldl (fun acc c =>
    match c with
    | '"' => acc ++ "\\\""
    | '\\' => acc ++ "\\\\"
    | '\n' => acc ++ "\\n"
    | '\r' => acc ++ "\\r"
    | '\t' => acc ++ "\\t"
    | _ => acc.push c) ""

end Blackhole.Json
