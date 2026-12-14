import LeanInfer.Host.Runtime
open LeanInfer.Host.Qwen4Runtime
def main : IO Unit := do
  for n in [511, 2048, 2049, 2051, 2052, 2053, 2055, 2056, 4096, 8195] do
    for mul in [1, 37] do
      let scores := (Array.range (n / 4)).map fun i => Float.ofNat ((i * mul) % 4099)
      let chosen := qsaSelectedGroups scores 512
      let ids := (Array.range (n + 4)).filter (qsaVisible chosen 4 n)
      IO.println s!"{n} {mul} {ids.toList}"
