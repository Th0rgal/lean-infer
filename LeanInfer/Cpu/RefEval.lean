import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile

namespace LeanInfer.Cpu

open LeanInfer.IR
open LeanInfer.Targets

/-- Reference Walsh-Hadamard butterfly step over fixed-point / float vectors for differential validation
    against HVX `linfer_hvx_rmsnorm_fwht`. -/
def fwhtStage (xs : Array Float) (stride : Nat) : Array Float :=
  if stride == 0 || xs.size < 2 * stride then
    xs
  else
    Id.run do
      let mut out := xs
      let mut base := 0
      while base + 2 * stride ≤ out.size do
        for j in [0:stride] do
          let i0 := base + j
          let i1 := i0 + stride
          let a := out[i0]!
          let b := out[i1]!
          out := out.set! i0 (a + b)
          out := out.set! i1 (a - b)
        base := base + 2 * stride
      return out

/-- Normalized orthogonal Fast Walsh-Hadamard Transform (`H^2 = I` up to IEEE-754 rounding)
    on power-of-two vector lengths. -/
def fwhtNormalized (xs : Array Float) : Array Float :=
  if !ModelArchSpec.isPowerOfTwo xs.size then
    xs
  else
    Id.run do
      let mut cur := xs
      let mut stride := 1
      while stride < cur.size do
        cur := fwhtStage cur stride
        stride := stride * 2
      let scale := 1.0 / Float.sqrt (Float.ofNat cur.size)
      return cur.map (fun v => v * scale)

/-- Reference RMSNorm (`x / sqrt(mean(x^2) + eps) * w`). -/
def rmsNormRef (xs weights : Array Float) (eps : Float := 1.0e-6) : Array Float :=
  if xs.isEmpty || xs.size != weights.size then
    xs
  else
    let sumSq := xs.foldl (fun acc v => acc + v * v) 0.0
    let invRms := 1.0 / Float.sqrt (sumSq / Float.ofNat xs.size + eps)
    Array.ofFn (n := xs.size) fun i =>
      xs[i.val]! * invRms * weights[i.val]!

end LeanInfer.Cpu
