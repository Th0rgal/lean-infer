import LeanInfer.Cpu.CpuTestCli
import LeanInferCpu
import LeanInferMetal
import LeanInferCuda
import LeanInfer.Proofs.AuditCore

/-! Axiom audit of the `linfer-cpu-test` closure plus the CPU, Metal and CUDA backend libraries. -/

#verify_lean_infer_axioms_closure
