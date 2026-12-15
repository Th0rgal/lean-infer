import LeanInfer.Packer.Packer

/-!
# `LeanInfer.Packer.PackCli` — `linfer-pack` (Wave 2 offline packer CLI)

```
linfer-pack selftest
linfer-pack pack <plan.json> <model.safetensors> <imatrix|-> <out.linfer>
linfer-pack inspect <file.linfer>
linfer-pack verify <plan.json> <model.safetensors> <file.linfer> <minCos>  (explicit floor in (0, 1])
```

`selftest` is fully synthetic: it builds a `safetensors` buffer and an importance-matrix buffer in
memory, round-trips both readers, checks the rotated-Hessian closed form against a brute-force
`R diag(h) R`, checks weighted-vs-unweighted equivalence, then emits a complete `.linfer` container
through the production path and re-validates it with the frozen decoder
(`decodeAndValidateLinferDirectory?` + `verifyLinferPayloadsBool`) before dequantizing one tensor and
scoring its cosine similarity.

`verify` closes the loop on real artifacts: it re-validates an emitted container with the frozen
decoder, then dequantizes every quantized tensor *straight out of the file* and scores it against the
source `safetensors` weights, reporting per-tensor cosines and the worst case.
-/

namespace LeanInfer.Packer

open LeanInfer.IR
open LeanInfer.Cpu
open LeanInfer.Pack
open LeanInfer.Targets

private def check (name : String) (ok : Bool) (detail : String := "") : IO Bool := do
  IO.println s!"[linfer-pack] {if ok then "ok  " else "FAIL"} {name}{if detail.isEmpty then "" else " — " ++ detail}"
  return ok

/-! ## Synthetic container builders -/

private def pushU32 (b : ByteArray) (v : UInt32) : ByteArray :=
  let b := b.push v.toUInt8
  let b := b.push (v >>> 8).toUInt8
  let b := b.push (v >>> 16).toUInt8
  b.push (v >>> 24).toUInt8

private def encodeFloats (dtype : String) (vs : Array Float) : ByteArray := Id.run do
  let mut b := ByteArray.emptyWithCapacity (vs.size * 4)
  if dtype == "BF16" then
    for v in vs do
      let bits := bf16Bits v
      b := b.push bits.toUInt8
      b := b.push (bits >>> 8).toUInt8
  else
    for v in vs do
      b := pushU32 b (f32Bits v)
  return b

private def buildSafetensorsFile
    (entries : Array (String × String × Array Nat × Array Float)) : ByteArray := Id.run do
  let mut json := "{"
  let mut data : ByteArray := ByteArray.empty
  let mut first := true
  for (name, dtype, shape, vs) in entries do
    let payload := encodeFloats dtype vs
    let begin := data.size
    let stop := begin + payload.size
    if !first then json := json ++ ","
    first := false
    let shapeStr := "[" ++ String.intercalate "," (shape.toList.map (fun d => toString d)) ++ "]"
    json := json ++
      s!"\"{name}\":\{\"dtype\":\"{dtype}\",\"shape\":{shapeStr},\"data_offsets\":[{begin},{stop}]}"
    data := data ++ payload
  json := json ++ "}"
  let hdr := json.toUTF8
  let mut out : ByteArray := ByteArray.empty
  for i in [0:8] do
    out := out.push (UInt8.ofNat ((hdr.size >>> (8 * i)) % 256))
  out := out ++ hdr
  out := out ++ data
  return out

private def pushU64 (b : ByteArray) (v : UInt64) : ByteArray := Id.run do
  let mut out := b
  for i in [0:8] do
    out := out.push (UInt8.ofNat ((v.toNat >>> (8 * i)) % 256))
  return out

private def pushStr (b : ByteArray) (s : String) : ByteArray :=
  pushU64 b (UInt64.ofNat s.toUTF8.size) ++ s.toUTF8

/-- Build a legacy `llama.cpp` importance-matrix file with the trailer variant selected by
    `withTrailer` / `withCalls` (`n_calls` + dataset path, dataset path only, or no trailer). -/
private def buildImatrixLegacyFile
    (entries : Array (String × Nat × Array Float)) (dataset : String)
    (withTrailer : Bool := true) (withCalls : Bool := true) : ByteArray := Id.run do
  let mut out := pushU32 ByteArray.empty (UInt32.ofNat entries.size)
  for (name, ncall, vals) in entries do
    let nb := name.toUTF8
    out := pushU32 out (UInt32.ofNat nb.size)
    out := out ++ nb
    out := pushU32 out (UInt32.ofNat ncall)
    out := pushU32 out (UInt32.ofNat vals.size)
    for v in vals do
      out := pushU32 out (f32Bits v)
  if withTrailer then
    if withCalls then
      out := pushU32 out (UInt32.ofNat entries.size)
    let db := dataset.toUTF8
    out := pushU32 out (UInt32.ofNat db.size)
    out := out ++ db
  return out

/-- Build a GGUF importance-matrix file (`general.type`, `imatrix.chunk_count`,
    `imatrix.datasets`, and one `<name>.in_sum2` / `<name>.counts` F32 tensor pair per entry).
    `withCounts = false` omits the `.counts` tensors to exercise the fail-closed path.

    `llama.cpp` allocates `in_sum2` as `[cols, nmat]`, `counts` as `[1, nmat]` and `in_sum` as
    `[cols, nmat]`, and the GGUF writer stores `ggml_n_dims` dimensions, i.e. it drops trailing
    singleton dimensions. `ggmlNDims = true` reproduces that: a dense weight (`nmat = 1`) is written
    `[cols]` / `[1]`, a merged MoE weight stays `[cols, nmat]` / `[1, nmat]`. The default writes the
    uncollapsed logical 2-D shapes; `flatDims = true` writes `[cols * nmat]` / `[nmat]`, a shape
    real files never contain for `nmat > 1` but which the reader accepts (same row-major payload).
    `realistic = true` additionally writes `imatrix.chunk_size` (u32) and `imatrix.stats_schema`
    (array of 12 strings) plus the per-weight `.in_sum` / `.stats` (`[12]`) filler tensors, i.e. the
    5-KV / 4-tensors-per-weight shape of `qwen3asr.imatrix.*.gguf`; `withNextn = true` adds the
    conditional sixth KV `imatrix.n_layer_nextn` (u32).
    `sumDimsOverride` / `cntDimsOverride` inject arbitrary dims for fail-closed coverage. -/
private def buildImatrixGgufFile
    (entries : Array (String × Array (Array Float) × Array Float))
    (typeStr : String := "imatrix") (version : Nat := 3) (withCounts : Bool := true)
    (sumType : Nat := 0) (kvType : Nat := 8)
    (flatDims : Bool := false) (realistic : Bool := false) (chunkCount : Nat := 3)
    (ggmlNDims : Bool := false) (withNextn : Bool := false)
    (sumDimsOverride : Option (Array Nat) := none)
    (cntDimsOverride : Option (Array Nat) := none) : ByteArray :=
  Id.run do
    let mut kv : ByteArray := ByteArray.empty
    kv := pushStr kv "general.type"
    kv := pushU32 kv (UInt32.ofNat kvType)
    kv := pushStr kv typeStr
    kv := pushStr kv "imatrix.chunk_count"
    kv := pushU32 kv 4
    kv := pushU32 kv (UInt32.ofNat chunkCount)
    kv := pushStr kv "imatrix.datasets"
    kv := pushU32 kv 9
    kv := pushU32 kv 8
    kv := pushU64 kv 2
    kv := pushStr kv "dataset-a"
    kv := pushStr kv "dataset-b"
    let mut kvCount := 3
    if realistic then
      kv := pushStr kv "imatrix.chunk_size"
      kv := pushU32 kv 4
      kv := pushU32 kv 4096
      kv := pushStr kv "imatrix.stats_schema"
      kv := pushU32 kv 9
      kv := pushU32 kv 8
      kv := pushU64 kv 12
      for schema in ["sum_sq", "mean", "elements", "std_deviation", "skewness", "kurtosis",
                     "gain", "h_norm", "l2_dist", "cossim", "pearson", "covariance"] do
        kv := pushStr kv schema
      kvCount := 5
    if withNextn then
      kv := pushStr kv "imatrix.n_layer_nextn"
      kv := pushU32 kv 4
      kv := pushU32 kv 1
      kvCount := kvCount + 1
    let collapse := fun (d : Array Nat) =>
      if ggmlNDims && d.size == 2 && d[1]! == 1 then #[d[0]!] else d
    -- real GGUF aligns every tensor payload to `general.alignment` (32 B by default)
    let padTo32 := fun (b : ByteArray) => Id.run do
      let mut padded := b
      for _ in [0:(32 - b.size % 32) % 32] do
        padded := padded.push 0
      return padded
    let mut infos : ByteArray := ByteArray.empty
    let mut data : ByteArray := ByteArray.empty
    let mut tensorCount := 0
    for (name, blocks, counts) in entries do
      let nmat := blocks.size
      let cols := if nmat == 0 then 0 else blocks[0]!.size
      let sumDims := sumDimsOverride.getD (if flatDims then #[cols * nmat] else collapse #[cols, nmat])
      let cntDims := cntDimsOverride.getD (if flatDims then #[nmat] else collapse #[1, nmat])
      let inSumDims := if flatDims then #[cols * nmat] else collapse #[cols, nmat]
      data := padTo32 data
      let sumOff := data.size
      infos := pushStr infos (name ++ ".in_sum2")
      infos := pushU32 infos (UInt32.ofNat sumDims.size)
      for d in sumDims do
        infos := pushU64 infos (UInt64.ofNat d)
      infos := pushU32 infos (UInt32.ofNat sumType)
      infos := pushU64 infos (UInt64.ofNat sumOff)
      for blk in blocks do
        for v in blk do
          data := pushU32 data (f32Bits v)
      tensorCount := tensorCount + 1
      if withCounts then
        data := padTo32 data
        let cntOff := data.size
        infos := pushStr infos (name ++ ".counts")
        infos := pushU32 infos (UInt32.ofNat cntDims.size)
        for d in cntDims do
          infos := pushU64 infos (UInt64.ofNat d)
        infos := pushU32 infos 0
        infos := pushU64 infos (UInt64.ofNat cntOff)
        for c in counts do
          data := pushU32 data (f32Bits c)
        tensorCount := tensorCount + 1
      if realistic then
        data := padTo32 data
        let inSumOff := data.size
        infos := pushStr infos (name ++ ".in_sum")
        infos := pushU32 infos (UInt32.ofNat inSumDims.size)
        for d in inSumDims do
          infos := pushU64 infos (UInt64.ofNat d)
        infos := pushU32 infos 0
        infos := pushU64 infos (UInt64.ofNat inSumOff)
        for _ in [0:cols * nmat] do
          data := pushU32 data (f32Bits 1.0)
        tensorCount := tensorCount + 1
        data := padTo32 data
        let statsOff := data.size
        infos := pushStr infos (name ++ ".stats")
        infos := pushU32 infos 1
        infos := pushU64 infos 12
        infos := pushU32 infos 0
        infos := pushU64 infos (UInt64.ofNat statsOff)
        for _ in [0:12] do
          data := pushU32 data (f32Bits 0.5)
        tensorCount := tensorCount + 1
    let mut out : ByteArray := ByteArray.empty
    out := pushU32 out 0x46554747
    out := pushU32 out (UInt32.ofNat version)
    out := pushU64 out (UInt64.ofNat tensorCount)
    out := pushU64 out (UInt64.ofNat kvCount)
    out := out ++ kv ++ infos
    let pad := (32 - out.size % 32) % 32
    for _ in [0:pad] do
      out := out.push 0
    out := out ++ data
    return out

/-! ## Reader self-tests -/

/-- Values that survive a bfloat16 round-trip exactly: `±k·2^e` with `k ≤ 255` (8 significant bits)
    and `e ≥ -3` (no subnormals). -/
private def bf16Exact (n : Nat) (seed : UInt64) : Array Float :=
  let g := gaussians seed n
  Array.ofFn (n := n) fun i =>
    let v := g[i.val]!
    let k := (Float.round (Float.abs v * 16.0)).toUInt64.toNat % 256
    let e : Int := (Int.ofNat (i.val % 6)) - 3
    let mag := Float.scaleB (Float.ofNat k) e
    if v < 0.0 then -mag else mag

private def testSafetensors : IO Bool := do
  let aVals := bf16Exact (64 * 64) 11
  let bVals := gaussians 12 (64 * 128)
  let buf := buildSafetensorsFile #[
    ("blk.0.attn_q", "BF16", #[64, 64], aVals),
    ("blk.0.attn_k", "F32", #[64, 128], bVals)
  ]
  let mut ok := true
  match parseSafetensorsIndex? buf with
  | .error e => ok := (← check "safetensors index parses" false e) && ok
  | .ok (index, dataStart) =>
    ok := (← check "safetensors index parses" (index.size == 2 && dataStart > 8)
      s!"{index.size} tensors, data at {dataStart}") && ok
    let a := index.find? (fun t => t.name == "blk.0.attn_q")
    let b := index.find? (fun t => t.name == "blk.0.attn_k")
    match a, b with
    | some ta, some tb =>
      match readSafetensorFloats? buf dataStart ta, readSafetensorFloats? buf dataStart tb with
      | some fa, some fb =>
        ok := (← check "BF16 decode round-trips exactly" (maxAbsDiff fa aVals == 0.0)
          s!"Δ∞={maxAbsDiff fa aVals}") && ok
        ok := (← check "F32 decode matches binary32 rounding" (maxAbsDiff fb bVals < 1.0e-6)
          s!"Δ∞={maxAbsDiff fb bVals}") && ok
        ok := (← check "F32 encoder/decoder are bit-idempotent"
          (bVals.all fun v => f32Bits (f32BitsToFloat (f32Bits v)) == f32Bits v)) && ok
        ok := (← check "BF16 encoder/decoder are bit-idempotent"
          (aVals.all fun v => bf16Bits (bf16ToFloat (bf16Bits v)) == bf16Bits v)) && ok
      | _, _ => ok := (← check "safetensors tensor decode" false) && ok
    | _, _ => ok := (← check "safetensors index names" false) && ok
  -- Fail-closed rejections.
  let truncated := buf.extract 0 (buf.size - 8)
  ok := (← check "safetensors rejects truncated payload"
    (match parseSafetensorsIndex? truncated with | .error _ => true | .ok _ => false)) && ok
  let badJson := "{\"x\":{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":[0,4]}}".toUTF8
  let mut badBuf : ByteArray := ByteArray.empty
  for i in [0:8] do
    badBuf := badBuf.push (UInt8.ofNat ((badJson.size >>> (8 * i)) % 256))
  badBuf := badBuf ++ badJson ++ ByteArray.mk (Array.replicate 4 (0 : UInt8))
  ok := (← check "safetensors rejects shape/span mismatch"
    (match parseSafetensorsIndex? badBuf with | .error _ => true | .ok _ => false)) && ok
  ok := (← check "JSON rejects trailing content"
    (match parseJson "{\"a\":1} x" with | .error _ => true | .ok _ => false)) && ok
  ok := (← check "JSON rejects duplicate keys"
    (match parseJson "{\"a\":1,\"a\":2}" with | .error _ => true | .ok _ => false)) && ok
  ok := (← check "JSON rejects non-integer numbers"
    (match parseJson "{\"a\":1.5}" with | .error _ => true | .ok _ => false)) && ok
  return ok

private def testImatrix : IO Bool := do
  let vals := gaussians 21 64
  let vals2 := gaussians 22 64
  let mut ok := true
  -- legacy `.dat` layout: values are stored as (sum2 / count) × ncall and followed by a trailer
  let legacy :=
    buildImatrixLegacyFile #[("blk.0.attn_q", 7, vals.map (fun v => v * 7.0))] "dataset-a"
  match parseImatrix legacy with
  | .error e => ok := (← check "legacy imatrix parses" false e) && ok
  | .ok entries =>
    match entries[0]? with
    | none => ok := (← check "legacy imatrix entry present" false) && ok
    | some e =>
      ok := (← check "legacy imatrix normalizes by ncall"
        (entries.size == 1 && e.name == "blk.0.attn_q" && e.ncall == 7 && e.blocks.size == 1 &&
         e.blocks[0]!.size == 64 && maxAbsDiff e.blocks[0]! vals < 1.0e-5)
        s!"Δ∞={maxAbsDiff e.blocks[0]! vals}") && ok
  ok := (← check "legacy imatrix accepts a trailer-less file"
    (match parseImatrix (buildImatrixLegacyFile #[("blk.0.attn_q", 7, vals)] "" (withTrailer := false)) with
     | .error _ => false
     | .ok es => match es[0]? with
       | some e => e.blocks.size == 1 && maxAbsDiff e.blocks[0]! (vals.map (fun v => v / 7.0)) < 1.0e-5
       | none => false)) && ok
  ok := (← check "legacy imatrix accepts a trailer without n_calls"
    (match parseImatrix
        (buildImatrixLegacyFile #[("blk.0.attn_q", 7, vals)] "dataset-a" (withCalls := false)) with
     | .error _ => false
     | .ok es => match es[0]? with
       | some e => e.blocks.size == 1 && maxAbsDiff e.blocks[0]! (vals.map (fun v => v / 7.0)) < 1.0e-5
       | none => false)) && ok
  ok := (← check "legacy imatrix rejects trailing bytes"
    (match parseImatrix (legacy.push 0) with | .error _ => true | .ok _ => false)) && ok
  ok := (← check "legacy imatrix rejects truncation"
    (match parseImatrix (legacy.extract 0 (legacy.size - 4)) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "legacy imatrix maps ncall = 0 to uniform weights"
    (match parseImatrix (buildImatrixLegacyFile #[("blk.0.attn_q", 0, vals)] "dataset-a") with
     | .error _ => false
     | .ok es => match es[0]? with
       | some e => e.blocks.size == 1 && e.blocks[0]!.size == 64 && e.blocks[0]!.all (fun v => v == 1.0)
       | none => false)) && ok
  -- GGUF layout (the current `llama.cpp` default)
  let gguf := buildImatrixGgufFile
    #[("blk.0.attn_q", #[vals.map (fun v => v * 5.0)], #[5.0]),
      ("blk.0.ffn_gate_exps",
        #[vals.map (fun v => v * 2.0), vals2.map (fun v => v * 4.0)], #[2.0, 4.0])]
  match parseImatrix gguf with
  | .error e => ok := (← check "gguf imatrix parses" false e) && ok
  | .ok entries =>
    match entries.find? (fun e => e.name == "blk.0.attn_q"),
          entries.find? (fun e => e.name == "blk.0.ffn_gate_exps") with
    | some d, some m =>
      ok := (← check "gguf imatrix normalizes in_sum2 by counts"
        (d.blocks.size == 1 && d.blocks[0]!.size == 64 && d.ncall == 3 &&
         maxAbsDiff d.blocks[0]! vals < 1.0e-5)
        s!"Δ∞={maxAbsDiff d.blocks[0]! vals}") && ok
      ok := (← check "gguf imatrix splits merged MoE blocks"
        (m.blocks.size == 2 && maxAbsDiff m.blocks[0]! vals < 1.0e-5 &&
         maxAbsDiff m.blocks[1]! vals2 < 1.0e-5)
        s!"Δ∞₀={maxAbsDiff m.blocks[0]! vals} Δ∞₁={maxAbsDiff m.blocks[1]! vals2}") && ok
    | _, _ => ok := (← check "gguf imatrix entries present" false) && ok
  ok := (← check "gguf imatrix rejects truncation"
    (match parseImatrix (gguf.extract 0 (gguf.size - 4)) with | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix rejects a missing .counts tensor"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])] (withCounts := false)) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix rejects a non-imatrix general.type"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])] (typeStr := "model")) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix rejects an unsupported version"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])] (version := 1)) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix rejects a non-F32 in_sum2"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])] (sumType := 1)) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix rejects an unknown metadata value type"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])] (kvType := 99)) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix maps zero counts to uniform weights"
    (match parseImatrix (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[0.0])]) with
     | .error _ => false
     | .ok es => match es[0]? with
       | some e => e.blocks.size == 1 && e.blocks[0]!.size == 64 && e.blocks[0]!.all (fun v => v == 1.0)
       | none => false)) && ok
  -- Real `llama.cpp` layout (`ggml_n_dims` trailing-singleton collapse), as read from
  -- `qwen3asr.imatrix.audio+text-bilingual.gguf` on `dgx-spark`: dense `[cols]` / `[1]`, MoE
  -- `[cols, nmat]` / `[1, nmat]`, 6 KVs, and four tensors per weight.
  let real := buildImatrixGgufFile
    #[("blk.0.attn_q", #[vals.map (fun v => v * 5.0)], #[5.0]),
      ("blk.0.ffn_gate_exps",
        #[vals.map (fun v => v * 2.0), vals2.map (fun v => v * 4.0)], #[2.0, 4.0])]
    (ggmlNDims := true) (realistic := true) (withNextn := true) (chunkCount := 38)
  match parseImatrix real with
  | .error e => ok := (← check "gguf imatrix parses the ggml_n_dims-collapsed layout" false e) && ok
  | .ok entries =>
    match entries.find? (fun e => e.name == "blk.0.attn_q"),
          entries.find? (fun e => e.name == "blk.0.ffn_gate_exps") with
    | some d, some m =>
      ok := (← check "collapsed gguf imatrix: dense [cols]/[1] and MoE [cols, nmat]/[1, nmat]"
        (entries.size == 2 && d.blocks.size == 1 && d.ncall == 38 &&
         maxAbsDiff d.blocks[0]! vals < 1.0e-5 && m.blocks.size == 2 &&
         maxAbsDiff m.blocks[0]! vals < 1.0e-5 && maxAbsDiff m.blocks[1]! vals2 < 1.0e-5)
        s!"Δ∞={maxAbsDiff d.blocks[0]! vals}") && ok
    | _, _ => ok := (← check "collapsed gguf imatrix entries present" false) && ok
  -- Flat `[cols * nmat]` / `[nmat]` for `nmat > 1` does not occur in real files; accepted because
  -- the payload is the same row-major array.
  let flat := buildImatrixGgufFile
    #[("blk.0.attn_q", #[vals.map (fun v => v * 5.0)], #[5.0]),
      ("blk.0.ffn_gate_exps",
        #[vals.map (fun v => v * 2.0), vals2.map (fun v => v * 4.0)], #[2.0, 4.0])]
    (flatDims := true) (realistic := true) (chunkCount := 38)
  match parseImatrix flat with
  | .error e => ok := (← check "gguf imatrix parses the flat 1-D layout" false e) && ok
  | .ok entries =>
    match entries.find? (fun e => e.name == "blk.0.attn_q"),
          entries.find? (fun e => e.name == "blk.0.ffn_gate_exps") with
    | some d, some m =>
      ok := (← check "flat 1-D gguf imatrix normalizes in_sum2 by counts"
        (entries.size == 2 && d.blocks.size == 1 && d.blocks[0]!.size == 64 && d.ncall == 38 &&
         maxAbsDiff d.blocks[0]! vals < 1.0e-5)
        s!"Δ∞={maxAbsDiff d.blocks[0]! vals}") && ok
      ok := (← check "flat 1-D gguf imatrix splits merged MoE blocks and ignores .in_sum/.stats"
        (m.blocks.size == 2 && maxAbsDiff m.blocks[0]! vals < 1.0e-5 &&
         maxAbsDiff m.blocks[1]! vals2 < 1.0e-5)
        s!"Δ∞₀={maxAbsDiff m.blocks[0]! vals} Δ∞₁={maxAbsDiff m.blocks[1]! vals2}") && ok
    | _, _ => ok := (← check "flat 1-D gguf imatrix entries present" false) && ok
  ok := (← check "gguf imatrix accepts mixed generations (2-D in_sum2 with flat counts)"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals.map (fun v => v * 5.0)], #[5.0])]
          (cntDimsOverride := some #[1])) with
     | .error _ => false
     | .ok es => match es[0]? with
       | some e => e.blocks.size == 1 && maxAbsDiff e.blocks[0]! vals < 1.0e-5
       | none => false)) && ok
  ok := (← check "gguf imatrix rejects nval that is not a multiple of nmat"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])]
          (flatDims := true) (cntDimsOverride := some #[7])) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix rejects 3-D in_sum2 dims"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])]
          (sumDimsOverride := some #[2, 2, 2])) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix rejects transposed counts dims"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])]
          (cntDimsOverride := some #[2, 1])) with
     | .error _ => true | .ok _ => false)) && ok
  ok := (← check "gguf imatrix rejects an nmat mismatch between in_sum2 and counts"
    (match parseImatrix
        (buildImatrixGgufFile #[("blk.0.attn_q", #[vals], #[5.0])]
          (sumDimsOverride := some #[64, 2]) (cntDimsOverride := some #[3])) with
     | .error _ => true | .ok _ => false)) && ok
  return ok

/-! ## Quantizer self-tests -/

private def bruteRotatedHessian (h : Array Float) (off n : Nat) : Array (Array Float) := Id.run do
  let N := h.size
  let mut cols : Array (Array Float) := Array.mkEmpty N
  for j in [0:N] do
    let e := Array.ofFn (n := N) fun i => if i.val == j then 1.0 else 0.0
    cols := cols.push ((fwhtNormalized? e).getD #[])
  let mut out : Array (Array Float) := Array.mkEmpty n
  for a in [0:n] do
    let mut row : Array Float := Array.mkEmpty n
    for b in [0:n] do
      let mut acc := 0.0
      for k in [0:N] do
        acc := acc + h[k]! * cols[off + a]![k]! * cols[off + b]![k]!
      row := row.push acc
    out := out.push row
  return out

private def testRotatedHessian : IO Bool := do
  let mut ok := true
  for N in [64, 128] do
    let h := (gaussians (UInt64.ofNat N) N).map (fun v => Float.abs v + 0.1)
    match rotatedHessianGroup? h 0 64 with
    | none => ok := (← check s!"rotated Hessian block N={N}" false) && ok
    | some H =>
      let brute := bruteRotatedHessian h 0 64
      let mut worst := 0.0
      for a in [0:64] do
        for b in [0:64] do
          let d := Float.abs (H[a]![b]! - brute[a]![b]!)
          if d > worst then worst := d
      ok := (← check s!"rotated Hessian closed form matches R·diag(h)·R (N={N})" (worst < 1.0e-9)
        s!"Δ∞={worst}") && ok
      -- Constant diagonal: H'ₐₐ = mean(h) for a normalized Hadamard transform.
      let mean := (h.foldl (fun acc x => acc + x) 0.0) / Float.ofNat N
      let mut diagErr := 0.0
      for a in [0:64] do
        let d := Float.abs (H[a]![a]! - mean)
        if d > diagErr then diagErr := d
      ok := (← check s!"rotated Hessian diagonal is constant (N={N})" (diagErr < 1.0e-9)
        s!"Δ∞={diagErr}, mean={mean}") && ok
  ok := (← check "rotated Hessian rejects non-power-of-two blocks"
    ((rotatedHessianGroup? (gaussians 1 48) 0 48).isNone)) && ok
  ok := (← check "rotated Hessian rejects out-of-range groups"
    ((rotatedHessianGroup? (gaussians 2 64) 32 64).isNone)) && ok
  return ok

private def testWeightedQuantizer : IO Bool := do
  let mut ok := true
  for fmt in [TileFmt.hq4, TileFmt.hq8, TileFmt.hq3Had, TileFmt.hq2Had] do
    let vs := gaussians 31 64
    let ones := Array.replicate 64 1.0
    let (s0, c0) := fmt.grid.quantizeGroup vs fp16Round
    let (s1, c1) := quantizeGroupWeighted fmt.grid vs ones
    ok := (← check s!"{fmt.name}: uniform weights reproduce unweighted search" (s0 == s1 && c0 == c1)
      s!"s={s0}/{s1}") && ok
    let skewed := (Array.ofFn (n := 64) fun i => if i.val < 8 then 100.0 else 1.0)
    let (s2, c2) := quantizeGroupWeighted fmt.grid vs skewed
    ok := (← check s!"{fmt.name}: skewed weights stay on the grid"
      (fmt.grid.sse vs s2 c2 ≥ 0.0 && c2.size == 64 && c2.all (fun u => u < fmt.grid.levels))) && ok
    ok := (← check s!"{fmt.name}: degenerate weights fall back to unweighted"
      (let (s3, c3) := quantizeGroupWeighted fmt.grid vs (Array.replicate 64 0.0)
       s3 == s0 && c3 == c0)) && ok
  -- Super-tile rotated Hessian checks (`HQ3_HAD`, `HQ2_HAD`, and `HQ4` with `hadBlock = 64`):
  -- uniform and zero importance blocks must reproduce unweighted bytes identically, while skewed
  -- input importance must strictly lower the activation-weighted output error `tr(ΔW H ΔWᵀ)`.
  let wTile := gaussians 911 (64 * 64)
  let hwOnes := Array.replicate (64 * 64) 1.0
  let hwZero := Array.replicate (64 * 64) 0.0
  let hCol : Array Float := Array.ofFn (n := 64) fun i => if i.val < 4 then 120.0 else 1.0
  let hwSkew : Array Float := Array.ofFn (n := 64 * 64) fun idx => hCol[idx.val % 64]!
  let tileWeightedErr (t : PackedTile) : Option Float := do
    let wd ← t.dequantizeOriginal?
    let mut err := 0.0
    for r in [0:64] do
      for c in [0:64] do
        let d := wTile[r * 64 + c]! - wd[r * 64 + c]!
        err := err + hCol[c]! * d * d
    return err
  for (fmt, hb) in [(TileFmt.hq3Had, 64), (TileFmt.hq2Had, 64), (TileFmt.hq4, 64)] do
    match quantizeTile? fmt wTile 64 64 hb,
          quantizeTileWeighted? fmt wTile hwOnes 64 64 hb,
          quantizeTileWeighted? fmt wTile hwZero 64 64 hb,
          quantizeTileWeighted? fmt wTile hwSkew 64 64 hb with
    | some tUnw, some tOnes, some tZero, some tSkew =>
      ok := (← check s!"{fmt.name} (had={hb}): uniform/zero tile weights match unweighted bytes"
        (tOnes.bytes == tUnw.bytes && tZero.bytes == tUnw.bytes)) && ok
      match tileWeightedErr tUnw, tileWeightedErr tSkew with
      | some eUnw, some eSkew =>
        ok := (← check s!"{fmt.name} (had={hb}): rotated Hessian strictly reduces weighted output error"
          (eSkew < 0.65 * eUnw) s!"weighted={eSkew} unweighted={eUnw} ratio={eSkew / eUnw}") && ok
      | _, _ =>
        ok := (← check s!"{fmt.name} (had={hb}): dequantized error evaluation" false) && ok
    | _, _, _, _ =>
      ok := (← check s!"{fmt.name} (had={hb}): rotated tile quantization" false) && ok
  return ok

/-! ## End-to-end emission self-test -/

private def selftestPath : System.FilePath := "/tmp/linfer-pack-selftest.linfer"

/-- Qwen4 HC bridge `hc_down_inject [8192, 260]` (`hq8Tile`; `LeanInfer.Models.Qwen4.hcBridgeBytes`
    charges 2 per bridge x 43 bridges = 86 model-wide, a planner count not yet checked against the
    real GGUF tensor list): the true
    shape is recorded, the payload is zero-padded to `[8192, 320]` = `128 x 5` super-tiles, and the
    padded columns dequantize to exactly zero. -/
private def testHcDownInject : IO Bool := do
  let target := TargetProfile.sm8750HexagonV79
  let rows := 8192
  let cols := 260
  let mut ok := true
  ok := (← check "tiledBytes hq8 [8192, 260] = 128 x 5 super-tiles = 2703360 B"
    (QuantFormat.hq8Tile.tiledBytes rows cols == 2703360)
    s!"{QuantFormat.hq8Tile.tiledBytes rows cols} B") && ok
  ok := (← check "tiledBytes counts true 2 x 2 super-tiles for odd 32-tile counts"
    (QuantFormat.hq4Tile.tiledBytes 96 96 == 4 * 2176 &&
     QuantFormat.hq4Tile.tiledBytes 32 32 == 2176 &&
     QuantFormat.hq4Tile.tiledBytes 64 64 == 2176)) && ok
  let entries : Array PackLayoutEntry := #[
    { name := "blk.0.hc_attn_down_inject", layerIdx := 0, fmt := .hq8Tile, hadBlock := 0,
      rows := rows, cols := cols },
    { name := "blk.0.hc_ffn_down_inject", layerIdx := 0, fmt := .hq8Tile, hadBlock := 0,
      rows := rows, cols := cols } ]
  match planLinferLayout? target entries with
  | none => ok := (← check "hc_down_inject [8192, 260] layout plans" false) && ok
  | some layout =>
    ok := (← check "hc_down_inject [8192, 260] layout plans with the true shape recorded"
      (layout.manifest.tensors.all fun t =>
        t.rows == rows && t.cols == cols && t.byteLen == 2703360)) && ok
    let w := gaussians 260 (rows * cols)
    let hw := Array.replicate (rows * cols) 1.0
    let packed? := quantizeTilePadded? .hq8 w hw rows cols 0
    match packed? with
    | none => ok := (← check "hc_down_inject [8192, 260] packs" false) && ok
    | some t =>
      ok := (← check "hc_down_inject payload is exactly tiledBytes"
        (t.bytes.size == 2703360 && t.rows == 8192 && t.cols == 320) s!"{t.bytes.size} B") && ok
      match t.dequantizeOriginal? with
      | none => ok := (← check "hc_down_inject dequantizes" false) && ok
      | some deq =>
        let padZero := (List.range rows).all fun r =>
          (List.range 60).all fun j => deq[r * 320 + 260 + j]! == 0.0
        ok := (← check "hc_down_inject padded columns dequantize to zero" padZero) && ok
        let cos := cosineSim (cropMatrix deq 320 rows cols) w
        ok := (← check "hc_down_inject cropped HQ8 cosine ≥ 0.999" (cos ≥ 0.999) s!"cos={cos}") && ok
    let gen (e : PackLayoutEntry) : IO ByteArray := do
      match packed? with
      | some t => pure t.bytes
      | none => throw (IO.userError s!"selftest: hc pack failed for `{e.name}`")
    let path : System.FilePath := "/tmp/linfer-pack-selftest-hc.linfer"
    let _ ← emitLinferFile target path layout gen
    let fileBytes ← IO.FS.readBinFile path
    match decodeAndValidateLinferDirectory? target fileBytes with
    | none => ok := (← check "hc_down_inject container decodes + validates" false) && ok
    | some m =>
      ok := (← check "hc_down_inject container decodes + validates + CRCs verify"
        (verifyLinferPayloadsBool m fileBytes &&
         m.tensors.all fun t => t.rows == rows && t.cols == cols)) && ok
    IO.FS.removeFile path
  return ok

private def testEmit : IO Bool := do
  let target := TargetProfile.sm8750HexagonV79
  let entries : Array PackLayoutEntry := #[
    { name := "blk.0.attn_qkv_gate", layerIdx := 0, fmt := .hq4Tile, hadBlock := 0, rows := 64, cols := 64 },
    { name := "blk.0.routed_exps.0.w_gate", layerIdx := 0, fmt := .hq2Had, hadBlock := 64, rows := 64, cols := 64 },
    { name := "blk.0.attn_output", layerIdx := 0, fmt := .hq3Had, hadBlock := 64, rows := 128, cols := 64 },
    { name := "blk.0.router", layerIdx := 0, fmt := .f32, hadBlock := 0, rows := 1, cols := 64 },
    { name := "blk.0.ssm_beta_alpha", layerIdx := 0, fmt := .bf16, hadBlock := 0, rows := 1, cols := 64 },
    { name := "blk.1.engram", layerIdx := 1, fmt := .hqPage4K, hadBlock := 0, rows := 128, cols := 128 }
  ]
  let mut ok := true
  match planLinferLayout? target entries with
  | none => ok := (← check "layout planning" false) && ok
  | some layout =>
    ok := (← check "layout planning"
      (layout.manifest.tensors.length == 6 && layout.manifest.banks.length ≥ 1 &&
       layout.dataOffset % 4096 == 0 && layout.totalBytes > layout.dataOffset)
      s!"{layout.manifest.banks.length} bank(s), dataOffset={layout.dataOffset}, total={layout.totalBytes}") && ok
    let weights : Array (String × Array Float) := entries.map fun e =>
      (e.name, gaussians (UInt64.ofNat (e.rows * e.cols + e.name.length)) (e.rows * e.cols))
    let hess : Array Float := (gaussians 77 64).map (fun v => Float.abs v + 0.25)
    let gen (e : PackLayoutEntry) : IO ByteArray := do
      let w ← match weights.find? (fun p => p.1 == e.name) with
        | some p => pure p.2
        | none => throw (IO.userError s!"selftest: missing weights for `{e.name}`")
      match e.fmt with
      | .bf16 => match packBf16Payload? w e.rows e.cols with
          | some b => pure b
          | none => throw (IO.userError s!"selftest: bf16 payload failed for `{e.name}`")
      | .f32 => match packF32Payload? w e.rows e.cols with
          | some b => pure b
          | none => throw (IO.userError s!"selftest: f32 payload failed for `{e.name}`")
      | .hqPage4K => match packHqPagePayload? w e.rows e.cols with
          | some b => pure b
          | none => throw (IO.userError s!"selftest: hqPage payload failed for `{e.name}`")
      | _ =>
        let tf ← match tileFmtOfQuantFormat? e.fmt with
          | some t => pure t
          | none => throw (IO.userError s!"selftest: no tile format for `{e.name}`")
        let hw : Array Float := Id.run do
          let mut out := Array.mkEmpty w.size
          for _ in [0:e.rows] do
            for c in [0:e.cols] do
              out := out.push hess[c % hess.size]!
          return out
        match quantizeTilePadded? tf w hw e.rows e.cols e.hadBlock with
        | some t => pure t.bytes
        | none => throw (IO.userError s!"selftest: tile quantization failed for `{e.name}`")
    let manifest ← emitLinferFile target selftestPath layout gen
    let fileBytes ← IO.FS.readBinFile selftestPath
    ok := (← check "emitted file size matches the layout"
      (fileBytes.size == layout.totalBytes) s!"{fileBytes.size} B") && ok
    match decodeAndValidateLinferDirectory? target fileBytes with
    | none => ok := (← check "emitted directory decodes + validates" false) && ok
    | some decoded =>
      ok := (← check "emitted directory decodes + validates"
        (decoded.dataOffset == manifest.dataOffset && decoded.tensors.length == 6)) && ok
      ok := (← check "emitted payload CRC-32s verify" (verifyLinferPayloadsBool decoded fileBytes)) && ok
      -- Dequantize the HQ4 tensor straight from the emitted container.
      match decoded.tensors.find? (fun t => t.name == "blk.0.attn_qkv_gate") with
      | none => ok := (← check "HQ4 tensor present in directory" false) && ok
      | some t =>
        match decoded.banks.find? (fun b => b.bankId == t.bankId) with
        | none => ok := (← check "HQ4 tensor bank present" false) && ok
        | some bank =>
          let lo := bank.hostFileOffset + t.inBankOffset
          let tile : PackedTile := { fmt := .hq4, rows := 64, cols := 64, hadBlock := 0,
                                     bytes := fileBytes.extract lo (lo + t.byteLen) }
          let src := match weights.find? (fun p => p.1 == t.name) with
            | some p => p.2
            | none => #[]
          let cos := match tile.dequantizeOriginal? with
            | some wd => cosineSim wd src
            | none => 0.0
          ok := (← check "HQ4 dequantized cosine ≥ 0.99" (cos ≥ 0.99) s!"cos={cos}") && ok
    -- Fail-closed layout rejections.
    let dup : Array PackLayoutEntry := #[entries[0]!, entries[0]!]
    ok := (← check "layout rejects duplicate tensor names"
      (planLinferLayout? target dup).isNone) && ok
    let badHad : Array PackLayoutEntry := #[{ entries[1]! with hadBlock := 32 }]
    ok := (← check "layout rejects non-power-of-two hadBlock"
      (planLinferLayout? target badHad).isNone) && ok
    let badRot : Array PackLayoutEntry := #[{ entries[1]! with cols := 96 }]
    ok := (← check "layout rejects rotated shapes whose cols are not a hadBlock multiple"
      (planLinferLayout? target badRot).isNone) && ok
  ok := (← testHcDownInject) && ok
  return ok

/-! ## Commands -/

private def runSelfTest : IO UInt32 := do
  let mut ok := true
  ok := (← testSafetensors) && ok
  ok := (← testImatrix) && ok
  ok := (← testRotatedHessian) && ok
  ok := (← testWeightedQuantizer) && ok
  ok := (← testEmit) && ok
  if ok then
    IO.println "[linfer-pack] PASS"
    return 0
  else
    IO.println "[linfer-pack] FAIL"
    return 1

private def loadImatrix? (path : String) : IO (Option (Array ImatrixEntry) × String) := do
  if path == "-" then
    return (none, "none")
  let b ← IO.FS.readBinFile path
  match parseImatrix b with
  | .ok es => return (some es, if looksLikeGguf b then "gguf" else "legacy")
  | .error e => throw (IO.userError s!"linfer-pack: {e}")

private def runPack (planPath modelPath imatrixPath outPath : String) : IO UInt32 := do
  let target := TargetProfile.sm8750HexagonV79
  let planTxt ← IO.FS.readFile planPath
  let plan ←
    match parsePackPlan planTxt with
    | .ok p => pure p
    | .error e => throw (IO.userError s!"linfer-pack: {e}")
  let modelBuf ← IO.FS.readBinFile modelPath
  let (index, dataStart) ←
    match parseSafetensorsIndex? modelBuf with
    | .ok x => pure x
    | .error e => throw (IO.userError s!"linfer-pack: {e}")
  let (imatrix?, imatrixLayout) ← loadImatrix? imatrixPath
  if imatrixPath != "-" then
    let entryCount := match imatrix? with | some es => es.size | none => 0
    IO.println s!"[linfer-pack] importance matrix: {imatrixLayout} layout, {entryCount} entr(ies)"
  let entries : Array PackLayoutEntry := plan.map fun p => {
    name := p.name, layerIdx := p.layerIdx, fmt := p.fmt, hadBlock := p.hadBlock,
    rows := p.rows, cols := p.cols }
  let layout ←
    match planLinferLayout? target entries with
    | some l => pure l
    | none => throw (IO.userError "linfer-pack: layout planning failed (target invariants)")
  let gen (e : PackLayoutEntry) : IO ByteArray := do
    let pe := (plan.find? (fun p => p.name == e.name)).getD
      { src := e.name, name := e.name, layerIdx := e.layerIdx, fmt := e.fmt, hadBlock := e.hadBlock,
        rows := e.rows, cols := e.cols }
    let info ←
      match index.find? (fun t => t.name == pe.src) with
      | some t => pure t
      | none => throw (IO.userError s!"linfer-pack: source tensor `{pe.src}` not found in {modelPath}")
    if info.shape != #[e.rows, e.cols] then
      throw (IO.userError
        s!"linfer-pack: `{pe.src}` has shape {info.shape} but the plan expects [{e.rows}, {e.cols}]")
    let w ←
      match readSafetensorFloats? modelBuf dataStart info with
      | some v => pure v
      | none => throw (IO.userError s!"linfer-pack: cannot decode `{pe.src}` (dtype {info.dtype})")
    let hw ←
      match imatrix? with
      | none => pure (Array.replicate w.size 1.0)
      | some es =>
        match es.find? (fun x => x.name == pe.src) with
        | none => pure (Array.replicate w.size 1.0)
        | some im =>
          let blk ←
            match pe.expert with
            | none =>
              if im.blocks.size == 1 then pure im.blocks[0]!
              else throw (IO.userError
                s!"linfer-pack: importance-matrix entry `{pe.src}` carries {im.blocks.size} expert \
blocks; add `\"expert\": <index>` to its plan entry")
            | some k =>
              if k < im.blocks.size then pure im.blocks[k]!
              else throw (IO.userError
                s!"linfer-pack: importance-matrix entry `{pe.src}` has {im.blocks.size} blocks but the \
plan selects expert {k}")
          if blk.size != e.cols then
            throw (IO.userError
              s!"linfer-pack: importance-matrix entry `{pe.src}` has {blk.size} values, expected {e.cols}")
          else
            pure (Id.run do
              let mut out := Array.mkEmpty w.size
              for _ in [0:e.rows] do
                for c in [0:e.cols] do
                  out := out.push blk[c]!
              return out)
    match e.fmt with
    | .bf16 =>
      match packBf16Payload? w e.rows e.cols with
      | some b => pure b
      | none => throw (IO.userError s!"linfer-pack: bf16 payload failed for `{e.name}`")
    | .f32 =>
      match packF32Payload? w e.rows e.cols with
      | some b => pure b
      | none => throw (IO.userError s!"linfer-pack: f32 payload failed for `{e.name}`")
    | .hqPage4K =>
      match packHqPagePayload? w e.rows e.cols with
      | some b => pure b
      | none => throw (IO.userError s!"linfer-pack: HQ_PAGE payload failed for `{e.name}`")
    | _ =>
      let tf ←
        match tileFmtOfQuantFormat? e.fmt with
        | some t => pure t
        | none => throw (IO.userError s!"linfer-pack: unsupported format for `{e.name}`")
      match quantizeTilePadded? tf w hw e.rows e.cols e.hadBlock with
      | some t => pure t.bytes
      | none => throw (IO.userError s!"linfer-pack: tile quantization failed for `{e.name}`")
  let manifest ← emitLinferFile target outPath layout gen
  IO.println s!"[linfer-pack] wrote {outPath}"
  IO.println s!"  banks={manifest.banks.length} tensors={manifest.tensors.length} \
dataOffset={manifest.dataOffset} bytes={layout.totalBytes}"
  return 0

private def runInspect (path : String) : IO UInt32 := do
  let target := TargetProfile.sm8750HexagonV79
  let buf ← IO.FS.readBinFile path
  match decodeAndValidateLinferDirectory? target buf with
  | none =>
    IO.eprintln s!"[linfer-pack] {path}: not a valid .linfer v2 container for this target"
    return 1
  | some m =>
    IO.println s!"[linfer-pack] {path}: {buf.size} B, dataOffset={m.dataOffset}, \
banks={m.banks.length}, tensors={m.tensors.length}"
    for b in m.banks do
      IO.println s!"  bank {b.bankId}: layers {b.firstLayer}..{b.lastLayer} \
offset={b.hostFileOffset} bytes={b.totalBytes} residency={repr b.residency}"
    for t in m.tensors do
      IO.println s!"  {t.name}: layer={t.layerIdx} fmt={repr t.fmt} rows={t.rows} cols={t.cols} \
hadBlock={t.hadBlock} bank={t.bankId} off={t.inBankOffset} bytes={t.byteLen}"
    IO.println s!"  payloads verify: {verifyLinferPayloadsBool m buf}"
    return if verifyLinferPayloadsBool m buf then 0 else 1


/-- Minimal unsigned decimal parser for CLI thresholds (`"0.98"`, `"1"`, `"0.9995"`); fails closed. -/
private def parseDecimal? (s : String) : Option Float :=
  if s.startsWith "-" then
    none
  else
    match s.splitOn "." with
    | [intPart] => (String.toNat? intPart).map Float.ofNat
    | [intPart, fracPart] =>
      if fracPart.isEmpty || !fracPart.all Char.isDigit then
        none
      else
        match String.toNat? intPart, String.toNat? fracPart with
        | some i, some f =>
          some (Float.ofNat i + Float.ofNat f / Float.ofNat (10 ^ fracPart.length))
        | _, _ => none
    | _ => none

/-- Packing-quality report: re-validate an emitted container with the frozen decoder, then dequantize
    every quantized tensor straight out of the file and score it against the source weights. -/
private def runVerify (planPath modelPath linferPath : String) (minCos : Float) : IO UInt32 := do
  let target := TargetProfile.sm8750HexagonV79
  let planTxt ← IO.FS.readFile planPath
  let plan ←
    match parsePackPlan planTxt with
    | .ok p => pure p
    | .error e => throw (IO.userError s!"linfer-pack: {e}")
  let modelBuf ← IO.FS.readBinFile modelPath
  let (index, dataStart) ←
    match parseSafetensorsIndex? modelBuf with
    | .ok x => pure x
    | .error e => throw (IO.userError s!"linfer-pack: {e}")
  let buf ← IO.FS.readBinFile linferPath
  let manifest ←
    match decodeAndValidateLinferDirectory? target buf with
    | some m => pure m
    | none => throw (IO.userError s!"linfer-pack: cannot decode `{linferPath}`")
  if !verifyLinferPayloadsBool manifest buf then
    throw (IO.userError s!"linfer-pack: payload CRC-32 mismatch in `{linferPath}`")
  for te in manifest.tensors do
    if !(plan.any fun pe => pe.name == te.name) then
      throw (IO.userError s!"linfer-pack: `{te.name}` in `{linferPath}` is not covered by the plan (every tensor must be verified)")
  if manifest.tensors.length != plan.size then
    throw (IO.userError s!"linfer-pack: plan lists {plan.size} tensors but `{linferPath}` holds {manifest.tensors.length}")
  let mut worst := 1.0
  let mut allOk := true
  for pe in plan do
    let info ←
      match index.find? (fun t => t.name == pe.src) with
      | some t => pure t
      | none => throw (IO.userError s!"linfer-pack: source tensor `{pe.src}` not found in {modelPath}")
    let src ←
      match readSafetensorFloats? modelBuf dataStart info with
      | some v => pure v
      | none => throw (IO.userError s!"linfer-pack: cannot decode `{pe.src}` (dtype {info.dtype})")
    let te ←
      match manifest.tensors.find? (fun t => t.name == pe.name) with
      | some t => pure t
      | none => throw (IO.userError s!"linfer-pack: `{pe.name}` missing from `{linferPath}`")
    let bank ←
      match manifest.banks.find? (fun b => b.bankId == te.bankId) with
      | some b => pure b
      | none => throw (IO.userError s!"linfer-pack: bank {te.bankId} missing from `{linferPath}`")
    if te.rows != pe.rows || te.cols != pe.cols || te.fmt != pe.fmt || te.hadBlock != pe.hadBlock then
      throw (IO.userError
        s!"linfer-pack: `{pe.name}` directory entry [{te.rows},{te.cols}] {quantFormatName te.fmt} hadBlock={te.hadBlock} does not match plan [{pe.rows},{pe.cols}] {quantFormatName pe.fmt} hadBlock={pe.hadBlock}")
    let lo := bank.hostFileOffset + te.inBankOffset
    let payload := buf.extract lo (lo + te.byteLen)
    if src.size != pe.rows * pe.cols then
      throw (IO.userError s!"linfer-pack: `{pe.src}` decoded {src.size} values, expected {pe.rows * pe.cols}")
    match pe.fmt with
    | .bf16 | .f32 =>
      let want := pe.fmt.tiledBytes pe.rows pe.cols
      if payload.size != want then
        throw (IO.userError s!"linfer-pack: `{pe.name}` payload is {payload.size} B, expected {want} B")
      let expected? := if pe.fmt == .bf16 then packBf16Payload? src pe.rows pe.cols
        else packF32Payload? src pe.rows pe.cols
      match expected? with
      | some e =>
        if e.data != payload.data then
          throw (IO.userError s!"linfer-pack: `{pe.name}` {quantFormatName pe.fmt} payload differs from the re-encoded source")
      | none => throw (IO.userError s!"linfer-pack: cannot re-encode `{pe.src}` as {quantFormatName pe.fmt}")
      IO.println s!"[linfer-pack] {pe.name}: lossless {quantFormatName pe.fmt} payload, {payload.size} B (byte-identical to re-encoded source)"
    | .hqPage4K =>
      if payload.size != HqPage.pageBytes then
        throw (IO.userError s!"linfer-pack: `{pe.name}` page is {payload.size} B, expected {HqPage.pageBytes} B")
      if !HqPage.verify payload none then
        throw (IO.userError s!"linfer-pack: `{pe.name}` page failed header/CRC verification")
      let rows? := (List.range pe.rows).mapM (fun k => HqPage.extractRow? payload k none)
      let deq ←
        match rows?.map (fun rows => rows.foldl (fun acc r => acc ++ r) #[]) with
        | some v => pure v
        | none => throw (IO.userError s!"linfer-pack: `{pe.name}` page row extraction failed")
      let cos := cosineSim deq src
      if cos < worst then worst := cos
      if cos < minCos then allOk := false
      IO.println s!"[linfer-pack] {pe.name}: {quantFormatName pe.fmt} rows={pe.rows} cols={pe.cols} cos={cos}"
    | _ =>
      let tf ←
        match tileFmtOfQuantFormat? pe.fmt with
        | some t => pure t
        | none => throw (IO.userError s!"linfer-pack: unsupported format for `{pe.name}`")
      let want := pe.fmt.tiledBytes pe.rows pe.cols
      if payload.size != want then
        throw (IO.userError s!"linfer-pack: `{pe.name}` payload is {payload.size} B, expected {want} B")
      let pc := QuantFormat.padTo64 pe.cols
      let tile : PackedTile := { fmt := tf, rows := QuantFormat.padTo64 pe.rows, cols := pc,
                                 hadBlock := pe.hadBlock, bytes := payload }
      let deq ←
        match tile.dequantizeOriginal? with
        | some v => pure (cropMatrix v pc pe.rows pe.cols)
        | none => throw (IO.userError s!"linfer-pack: `{pe.name}` dequantization failed")
      let cos := cosineSim deq src
      if cos < worst then worst := cos
      if cos < minCos then allOk := false
      IO.println s!"[linfer-pack] {pe.name}: {tf.name} rows={pe.rows} cols={pe.cols} hadBlock={pe.hadBlock} cos={cos}"
  IO.println s!"[linfer-pack] worst cosine = {worst} (floor {minCos})"
  if allOk then
    IO.println "[linfer-pack] VERIFY PASS"
    return 0
  else
    IO.println "[linfer-pack] VERIFY FAIL"
    return 1

def runCliUnchecked (args : List String) : IO UInt32 := do
  match args with
  | ["selftest"] => runSelfTest
  | ["pack", planPath, modelPath, imatrixPath, outPath] =>
    runPack planPath modelPath imatrixPath outPath
  | ["inspect", path] => runInspect path
  | ["verify", _, _, _] =>
    IO.eprintln "linfer-pack: verify requires an explicit minCos floor (e.g. 0.99)"
    return 1
  | ["verify", planPath, modelPath, linferPath, minCos] =>
    match parseDecimal? minCos with
    | some v =>
      if v ≤ 0.0 || v > 1.0 then
        IO.eprintln s!"linfer-pack: minCos must be in (0, 1], got `{minCos}`"
        return 1
      runVerify planPath modelPath linferPath v
    | none =>
      IO.eprintln s!"linfer-pack: cannot parse minCos `{minCos}`"
      return 1
  | _ =>
    IO.println "Usage: linfer-pack <selftest | pack <plan.json> <model.safetensors> <imatrix|-> <out.linfer> | inspect <file.linfer> | verify <plan.json> <model.safetensors> <file.linfer> <minCos>>"
    return (if args.isEmpty || args == ["--help"] then 0 else 1)

/-- CLI entry point: every failure surfaces as a one-line error and exit code 1. -/
def runCli (args : List String) : IO UInt32 := do
  try runCliUnchecked args
  catch e =>
    IO.eprintln s!"{e}"
    return 1

end LeanInfer.Packer

/-- Entry point for the `linfer-pack` executable (root-namespace `main` required by `lean_exe`). -/
def main (args : List String) : IO UInt32 := LeanInfer.Packer.runCli args
