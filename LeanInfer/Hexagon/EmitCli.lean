import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Contracts.VtcmMoe
import LeanInfer.Hexagon.Lower
import LeanNative.Backend.LLVMAst.PP

namespace LeanInfer.Hexagon

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Contracts
open LeanNative.Backend.LLVMAst.PP

/-- Render the freestanding Hexagon CDSP v79 LLVM IR (`.ll`) for a canonical
    `Qwen4-35B-A3B` fused decoder layer step (`decodeTree 4`, `H = 2048`, `4` HC streams,
    `expertIntermDim = 512`, `expertBytes = 1277952`). -/
def renderQwen4HexagonLayerLL : Option String := do
  let arena ← planQwen4HexagonVtcm TargetProfile.sm8750HexagonV79
  let mod ← lowerFusedLayerModule
    TargetProfile.sm8750HexagonV79
    arena
    (.decodeTree 4)
    2048
    4
    512
    1277952
  pure (ppModule mod)

/-- Qwen4 MoE geometry: 8 MB VTCM, two 2 MB slots, top-8, hidden 2048, interm 512.
    `maxBatchTokens = 1`: the review footprint
    `alignUp128 (maxBatchTokens * dim * 2)` at batch 8 is `917504` and does not fit in the
    4 MB scratch, while batch 1 is `5 * 4096 = 20480` and does. The schedule contract still
    allows batches up to 8; this emitter only claims the geometry that lowers. -/
def qwen4MoeCfg : MoePingPongConfig :=
  { vtcmTotalBytes := 8 * 1024 * 1024
    slotABase := 0
    slotBBase := 2 * 1024 * 1024
    slotBytes := 2 * 1024 * 1024
    actScratchBase := 4 * 1024 * 1024
    actScratchBytes := 4 * 1024 * 1024
    numExperts := 256
    topK := 8
    maxBatchTokens := 1
    expertWeightBytes := 128 }

def qwen4MoeIds : List Nat := [0, 1, 2, 3, 4, 5, 6, 7]

def qwen4MoeHidden : Nat := 2048

def qwen4MoeInterm : Nat := 512

def renderQwen4MoePingPongLL : Option String := do
  let mod ← lowerMoePingPongModule TargetProfile.sm8750HexagonV79 qwen4MoeCfg qwen4MoeIds
    qwen4MoeHidden qwen4MoeInterm
  if !isFreestandingHexagonModule TargetProfile.sm8750HexagonV79 cdspLeafExterns mod then
    none
  else
    pure (ppModule mod)

end LeanInfer.Hexagon

def main (args : List String) : IO UInt32 := do
  match args with
  | ["moe"] =>
    match LeanInfer.Hexagon.renderQwen4MoePingPongLL with
    | some ll =>
      IO.println ll
      return 0
    | none =>
      IO.eprintln "[linfer hexagon-emit] MoE ping-pong lowering failed the freestanding gate"
      return 1
  | [] =>
    match LeanInfer.Hexagon.renderQwen4HexagonLayerLL with
    | some ll =>
      IO.println ll
      return 0
    | none =>
      IO.eprintln "[linfer hexagon-emit] lowerFusedLayerModule failed closed"
      return 1
  | _ =>
    IO.eprintln "Usage: linfer-hexagon-emit [moe]"
    return 1
