import LeanInfer.Cpu.TileRef
import LeanInfer.Cpu.SwizzleParity
import LeanInfer.Cpu.MoePingPongRef
import LeanInfer.Cpu.DeltaNetRef
import LeanInfer.Cpu.QsaFlashRef
import LeanInfer.Cpu.MtpTreeRef

/-- Entry point for the `linfer-cpu-test` executable (root-namespace `main` required by `lean_exe`). -/
def main (args : List String) : IO UInt32 := do
  match args with
  | [] =>
    let tiles ← LeanInfer.Cpu.runCpuTileSelfTests
    let swizzle ← LeanInfer.Cpu.testSwizzleScheduleParity
    let codec ← LeanInfer.Cpu.testCodecDifferential
    let hvx ← LeanInfer.Cpu.testHvxGemvCosine
    let moe := !LeanInfer.Cpu.moePingPongDiffers
    let deltanet := LeanInfer.Cpu.deltaNetAgrees && LeanInfer.Cpu.deltaNetBranchDiffers &&
      LeanInfer.Cpu.deltaNetFutureRefused && LeanInfer.Cpu.deltaNetFinite
    let qsa := LeanInfer.Cpu.qsaFlashAgrees && LeanInfer.Cpu.qsaSparsityIsolated &&
      LeanInfer.Cpu.qsaNonCausalRefused && LeanInfer.Cpu.qsaHistoryAgrees
    let mtp := LeanInfer.Cpu.mtpMatchAgrees && LeanInfer.Cpu.mtpRollbackAgrees &&
      LeanInfer.Cpu.mtpGarbageDrafterAgrees && LeanInfer.Cpu.mtpBranchAgrees &&
      LeanInfer.Cpu.mtpShortDraftRefused
    if tiles && swizzle && codec && hvx && moe && deltanet && qsa && mtp then
      IO.println "[linfer-cpu-test] PASS"
      return 0
    else
      IO.println "[linfer-cpu-test] FAIL"
      return 1
  | _ =>
    IO.println "Usage: linfer-cpu-test"
    return 1
