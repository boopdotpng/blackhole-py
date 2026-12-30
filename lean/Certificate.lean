/- The submitter controls Proof.lean (including arbitrary elaborator code). Only the
   exporter runs in that environment. The checker receives *data*, not an .olean:
   replay the submitted definitions with Lean's kernel against a fresh import of
   the generated Problem, never the submitter's environment or axiom report. -/
import Lean.Replay
import LeanExport.Basic
import LeanExport.Parse

open Lean

-- Keep references to the library and Problem by name. Export only local dependencies.
private partial def importsOf (env : Environment) (idx : ModuleIdx) (n : Name) :
    StateT NameHashSet IO Unit := do
  if (← get).contains n then return
  modify (·.insert n)
  if env.getModuleIdxFor? n != some idx then return
  let some c := env.find? n | throw <| IO.userError s!"missing {n}"
  for dep in c.getUsedConstantsAsSet do importsOf env idx dep

private def exportProof : IO Unit := do
  let env ← importModules #[{module := `Proof}] {}
  let some idx := env.getModuleIdx? `Proof | throw <| IO.userError "missing module Proof"
  let (_, deps) ← (importsOf env idx `certificate).run {}
  let imports := deps.fold (init := ({} : NameHashSet)) fun s n =>
    if env.getModuleIdxFor? n == some idx then s else s.insert n
  -- The exporter also discovers these indirectly via literals.
  let imports := [``Nat, ``String.ofList, ``Char.ofNat, ``Eq].foldl (·.insert ·) imports
  let st : LeanExport.State := { visitedConstants := imports, visitedExprs := {} }
  let act : LeanExport.M Unit := do
    LeanExport.dumpMetadata
    LeanExport.dumpConstant `certificate
  discard <| ((ReaderT.run act {env}) : StateT LeanExport.State IO Unit).run st

-- Traverse actual kernel constants, including theorem bodies and opaque definitions.
private partial def audit (env : Kernel.Environment) (n : Name) : StateT NameHashSet IO Unit := do
  if (← get).contains n then return
  modify (·.insert n)
  let some c := env.find? n | throw <| IO.userError s!"missing dependency {n}"
  if c.isAxiom && ![``propext, ``Classical.choice, ``Quot.sound].contains n then
    throw <| IO.userError s!"disallowed axiom {n}"
  for dep in c.getUsedConstantsAsSet do audit env dep

private def checkProof : IO Unit := do
  let base := (← importModules #[{module := `Problem}] {}).toKernelEnv
  let data ← LeanExport.parseStream (← IO.getStdin)
  for (n, c) in data.constMap do
    if n != c.name || (base.find? n).isSome || c.isUnsafe || c.isPartial then
      throw <| IO.userError s!"invalid declaration {n}"
    match c with
    | .thmInfo _ | .defnInfo _ | .opaqueInfo _ => pure ()
    | _ => throw <| IO.userError s!"only definitions and proofs are allowed: {n}"
  let env ← base.replay data.constMap
  let some (.thmInfo thm) := env.find? `certificate | throw <| IO.userError "missing theorem certificate"
  unless thm.levelParams.isEmpty && thm.type == mkConst `Obligation do
    throw <| IO.userError "expected theorem certificate : Obligation"
  discard <| (audit env `certificate).run {}
  IO.println "verified"

def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  match args with
  | ["export"] => exportProof
  | ["check"] => checkProof
  | _ => throw <| IO.userError "usage: bh_cert export|check"
