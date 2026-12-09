import LeanInfer.Cpu.TileRef

/-- Entry point for the `linfer-cpu-test` executable (root-namespace `main` required by `lean_exe`). -/
def main (args : List String) : IO UInt32 := do
  match args with
  | [] => LeanInfer.Cpu.cpuTestCli
  | _ =>
    IO.println "Usage: linfer-cpu-test"
    return 1
