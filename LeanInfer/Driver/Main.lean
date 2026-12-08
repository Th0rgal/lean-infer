import LeanInfer

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Models
open LeanInfer.Lint

private def runPlanCmd : IO UInt32 := do
  let target := TargetProfile.sm8750HexagonV79
  match planQwen4HexagonVtcm target, planVaBanks target qwen4WeightDescriptors with
  | some sram, some va =>
    let engramOk :=
      match qwen4_35b_a3b.engram? with
      | some hook => (planEngramPageRead hook qwen4EngramFileBytes 4096 0 42).isSome
      | none => false
    IO.println s!"[linfer plan] model={qwen4_35b_a3b.name} target={target.name}"
    IO.println s!"  layers={qwen4_35b_a3b.numLayers} vocab={qwen4_35b_a3b.vocabSize} hidden={qwen4_35b_a3b.hiddenDim} hc_streams={qwen4_35b_a3b.residualStreams}"
    IO.println s!"  vtcm_total_bytes={sram.totalBytes}/{target.sramBytes} guard_bytes={sram.guardBytes} ping_pong_steps={sram.pingPongSteps.length}"
    IO.println s!"  va_banks={va.banks.length} total_weight_bytes={va.totalBytes} pinned_rpcmem_bytes={va.pinnedBytes}"
    IO.println s!"  engram_file_bytes={qwen4EngramFileBytes} engram_4k_probe_ok={engramOk}"
    return if engramOk then 0 else 1
  | _, _ =>
    IO.eprintln "[linfer plan] static planner failed closed"
    return 1

def main (args : List String) : IO UInt32 := do
  match args with
  | ["hash-tcb", relPath] =>
    let txt ← IO.FS.readFile relPath
    IO.println s!"`{relPath}`, {countFileLines txt} lines, fnv1a64={ppHex64 (fnv1a64 txt)}"
    return 0
  | ["lint"] =>
    let errs ← runLintGates "."
    if errs.isEmpty then
      IO.println "[linfer lint] PASS (TRUSTED.md line+FNV1a64 locked, 0 forbidden axioms/FFI, Core layering clean)"
      return 0
    else
      for e in errs do
        IO.eprintln s!"[linfer lint] ERROR: {e}"
      return 1
  | ["plan"] =>
    runPlanCmd
  | ["self-test"] =>
    let errs ← runLintGates "."
    if !errs.isEmpty then
      for e in errs do IO.eprintln s!"[linfer self-test] LINT ERROR: {e}"
      return 1
    if !qwen4_35b_a3b.isValid then
      IO.eprintln "[linfer self-test] ERROR: qwen4_35b_a3b.isValid = false"
      return 1
    let rc ← runPlanCmd
    if rc == 0 then
      IO.println "[linfer self-test] PASS"
    return rc
  | _ =>
    IO.println "Usage: linfer <lint | plan | self-test | hash-tcb <path>>"
    return 0
