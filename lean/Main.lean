/-
  `bh_check`: Native Lean 4 Stage-4 IR safety & no-hang verifier CLI.
  Modes:
    - Default (no args): reads one JSON Program from stdin, prints JSON result, exits 0 (ok) / 1 (unsafe) / 2 (parse error).
    - `--serve`: persistent line-delimited JSON server (one Program JSON per line -> one Result JSON per line) for <1ms latency.
-/
import Blackhole

open Blackhole
open Blackhole.Json

private def formatResult (res : Except String (Except CheckError Unit)) : String :=
  match res with
  | .error parseErr =>
    s!"\{\"ok\":false,\"op_id\":-1,\"rule\":\"decode\",\"msg\":\"{escapeStr parseErr}\"}"
  | .ok (.ok ()) =>
    "{\"ok\":true}"
  | .ok (.error err) =>
    s!"\{\"ok\":false,\"op_id\":{err.opId},\"rule\":\"{escapeStr err.rule}\",\"msg\":\"{escapeStr err.msg}\"}"

private def verifyJsonLine (input : String) : Except String (Except CheckError Unit) := do
  let j ← parse input
  let p ← decodeProgram j
  return checkSafe p

private def serveLoop : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat do
    let line ← stdin.getLine
    if line.isEmpty then break
    let trimmed := line.trimAscii.toString
    if trimmed.isEmpty then continue
    let res := verifyJsonLine trimmed
    stdout.putStrLn (formatResult res)
    stdout.flush
  return 0

def main (args : List String) : IO UInt32 := do
  if args.contains "--serve" then
    serveLoop
  else
    let stdin ← IO.getStdin
    let input ← stdin.readToEnd
    let res := verifyJsonLine input
    IO.println (formatResult res)
    match res with
    | .ok (.ok ()) => return 0
    | .ok (.error _) => return 1
    | .error _ => return 2
