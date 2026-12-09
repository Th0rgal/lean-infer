import LeanInfer.Cpu.TileRef
import LeanInfer.Cpu.SwizzleParity

/-- Entry point for the `linfer-cpu-test` executable (root-namespace `main` required by `lean_exe`). -/
def main (args : List String) : IO UInt32 := do
  match args with
  | [] =>
    let tiles ← LeanInfer.Cpu.runCpuTileSelfTests
    let swizzle ← LeanInfer.Cpu.testSwizzleScheduleParity
    if tiles && swizzle then
      IO.println "[linfer-cpu-test] PASS"
      return 0
    else
      IO.println "[linfer-cpu-test] FAIL"
      return 1
  | _ =>
    IO.println "Usage: linfer-cpu-test"
    return 1
