import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.SramArena
import LeanInfer.Hexagon.Lower
import LeanNative.Backend.LLVMAst.PP

namespace LeanInfer.Hexagon

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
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

end LeanInfer.Hexagon

def main : IO UInt32 := do
  match LeanInfer.Hexagon.renderQwen4HexagonLayerLL with
  | some ll =>
    IO.println ll
    return 0
  | none =>
    IO.eprintln "[linfer hexagon-emit] lowerFusedLayerModule failed closed"
    return 1
