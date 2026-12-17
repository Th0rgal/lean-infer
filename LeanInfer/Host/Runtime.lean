import LeanInfer.Contracts.BankPreload
import LeanInfer.Pack.LinferFormat
import LeanInfer.Models.Qwen4
import LeanInfer.Contracts.MtpTree
import LeanInfer.Contracts.TuneReceipts
import LeanInfer.Host.OdirectFfi
import LeanInfer.Host.EngramIo
import LeanInfer.Host.CdspFastrpc
import LeanInfer.Host.Tokenizer
import LeanInfer.Host.OpProfile

/-!
# End-to-End `.linfer` Qwen4-35B-A3B + 20B Engram + `blk.40` MTP Runtime

100% pure Lean 4 (`Init` + `LeanSys` + locked `OdirectFfi`) model execution engine:
- Validates `.linfer` v2 containers via `decodeAndValidateLinferDirectory?` over 4096 B `O_DIRECT` reads (`0 MB` page cache).
- Loads VA banks via `bankOpen` (`O_DIRECT` preloaded `rpcmem`/RAM or `--paged-moe` on-demand `O_DIRECT` expert streaming).
- Keeps inter-layer activations, recurrent DeltaNet state, and QSA KV caches in unboxed IEEE-754 F32 `ByteArray`s (zero boxed `Float` heap churn across the 40 layers).
- Executes the exact `Qwen4Moe` equations (`modeling_qwen4_moe.py` + `mtp.go`):
  * 4-stream gated residual Hyper-Connections (`hc_norm` group-`H` `(1+w)`, `silu(down/4)`, `sigmoid(up)` stream mean, `2*sigmoid(inject/4)`).
  * Layer-1 PLE 20.48B Engram (SplitMix64 `seed=1234` 16-head prime-modulo N-gram hashing, parallel `O_DIRECT` `HQ_PAGE` CRC32 fetch, signed-sqrt sigmoid gate, `dilation=3` causal SiLU `conv1d`).
  * 30-layer Gated DeltaNet (`causal_conv1d` + SiLU, `l2norm` QK, `A_log`/`dt_bias` log-decay, recurrent `[NV, D, D]` state, `RMSNormGated` with `sigmoid(z)`).
  * 10-layer Qwen Sparse Attention (per-head `[Q_h, Gate_h]`, `(1+w)` QK-Norm, `rope_theta = 1e7` half-split `rotate_half`, block-4 ReLU compressed-key indexer, causal online-softmax attention, `sigmoid(gate)`).
  * 256-expert Top-8 softmax-renormalized MoE + sigmoid-gated shared expert.
  * Batched `M`-token forward pass (`pp512` prefill & single-pass `blk.40` MTP tree verification with immutable state rollback), exact cross-entropy WikiText-2 perplexity (`evalPerplexity`), and live 11-run `receipts.json` auto-tuning (`runLiveTuneCampaign`).
-/

namespace LeanInfer.Host

open LeanInfer.IR
open LeanInfer.Pack
open LeanInfer.Targets
open LeanInfer.Models
open LeanInfer.Contracts

/-- Live server telemetry updated via C11 atomics during prefill and decode (`GET /health`). -/
structure LiveTelemetry where
  state           : String := "ready"
  phase           : String := "idle"
  tokPerSecTenths : Nat := 0
  tokensGenerated : Nat := 0
  deriving Repr, Inhabited

/-- Read the current C11-atomic server telemetry snapshot (`GET /health`). -/
def readLiveTelemetry : IO LiveTelemetry := do
  let ba ← telemetryGet 0
  let n0 := if ba.size ≥ 4 then
    ((ba.get! 0).toUInt32 ||| ((ba.get! 1).toUInt32 <<< 8) |||
     ((ba.get! 2).toUInt32 <<< 16) ||| ((ba.get! 3).toUInt32 <<< 24)).toNat else 0
  let n1 := if ba.size ≥ 8 then
    ((ba.get! 4).toUInt32 ||| ((ba.get! 5).toUInt32 <<< 8) |||
     ((ba.get! 6).toUInt32 <<< 16) ||| ((ba.get! 7).toUInt32 <<< 24)).toNat else 0
  let n2 := if ba.size ≥ 12 then
    ((ba.get! 8).toUInt32 ||| ((ba.get! 9).toUInt32 <<< 8) |||
     ((ba.get! 10).toUInt32 <<< 16) ||| ((ba.get! 11).toUInt32 <<< 24)).toNat else 0
  let ph := match n0 with
    | 1 => "prefilling"
    | 2 => "decoding"
    | _ => "idle"
  return { state := "ready", phase := ph, tokPerSecTenths := n1, tokensGenerated := n2 }

/-- Runtime geometry (defaults to full `Qwen4-35B-A3B`, auto-adapts to miniature `.linfer` test containers). -/
structure Qwen4RuntimeDims where
  vocabSize    : Nat := 248320
  hiddenDim    : Nat := 2048
  numLayers    : Nat := 40
  hcCount      : Nat := 4
  hcLowRank    : Nat := 256
  numExperts   : Nat := 256
  topK         : Nat := 8
  moeInterm    : Nat := 512
  sharedInterm : Nat := 512
  numQHeads    : Nat := 16
  numKvHeads   : Nat := 2
  attnHeadDim  : Nat := 256
  ropeDim      : Nat := 64
  idxNHeads    : Nat := 4
  idxHeadDim   : Nat := 128
  idxBudget    : Nat := 2048
  idxCompress  : Nat := 4
  numVHeads    : Nat := 32
  numKHeads    : Nat := 16
  linHeadDim   : Nat := 128
  convKernel   : Nat := 4
  pleLayerIdx? : Option Nat := some 1
  pleNgramSize : Nat := 3
  pleHeadsPerN : Nat := 8
  pleVocabBase : Nat := 10000000
  pleSeed      : UInt64 := 1234
  eosTokenId   : Nat := 248044
  ropeTheta    : Float := 10000000.0
  rmsEps       : Float := 1.0e-6
  deriving Repr, Inhabited

/-! ## Hardware IEEE-754 Binary32 `ByteArray ↔ Array Float` Helpers -/

@[inline] def floatsToByteArray (xs : Array Float) : ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity (xs.size * 4)
  for x in xs do
    let u := x.toFloat32.toBits
    out := out.push u.toUInt8
    out := out.push (u >>> 8).toUInt8
    out := out.push (u >>> 16).toUInt8
    out := out.push (u >>> 24).toUInt8
  return out

@[inline] def byteArrayToFloats (ba : ByteArray) : Array Float := Id.run do
  let n := ba.size / 4
  let mut out : Array Float := Array.mkEmpty n
  for i in [:n] do
    let o := i * 4
    let u := (ba.get! o).toUInt32 ||| ((ba.get! (o + 1)).toUInt32 <<< 8) |||
             ((ba.get! (o + 2)).toUInt32 <<< 16) ||| ((ba.get! (o + 3)).toUInt32 <<< 24)
    out := out.push (Float32.ofBits u).toFloat
  return out

@[inline] private def u32ArrayToByteArray (xs : Array UInt32) : ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity (xs.size * 4)
  for u in xs do
    out := out.push u.toUInt8
    out := out.push (u >>> 8).toUInt8
    out := out.push (u >>> 16).toUInt8
    out := out.push (u >>> 24).toUInt8
  return out

@[inline] private def byteArrayToNatsU32 (ba : ByteArray) : Array Nat := Id.run do
  let n := ba.size / 4
  let mut out : Array Nat := Array.mkEmpty n
  for i in [:n] do
    let o := i * 4
    let u := (ba.get! o).toUInt32 ||| ((ba.get! (o + 1)).toUInt32 <<< 8) |||
             ((ba.get! (o + 2)).toUInt32 <<< 16) ||| ((ba.get! (o + 3)).toUInt32 <<< 24)
    out := out.push u.toNat
  return out

@[inline] private def readF64LE (ba : ByteArray) : Float :=
  let lo := (ba.get! 0).toUInt64 ||| ((ba.get! 1).toUInt64 <<< 8) |||
            ((ba.get! 2).toUInt64 <<< 16) ||| ((ba.get! 3).toUInt64 <<< 24)
  let hi := ((ba.get! 4).toUInt64 <<< 32) ||| ((ba.get! 5).toUInt64 <<< 40) |||
            ((ba.get! 6).toUInt64 <<< 48) ||| ((ba.get! 7).toUInt64 <<< 56)
  Float.ofBits (lo ||| hi)

/-! ## Open-Addressed String → Tensor Entry Lookup (`Init`-only) -/

structure TensorEntryMap where
  mask  : Nat
  keys  : Array String
  vals  : Array LinferTensorEntry
  used  : Array Bool
  deriving Inhabited

namespace TensorEntryMap

def ofList (ts : List LinferTensorEntry) : TensorEntryMap := Id.run do
  let mut cap := 16
  while cap < ts.length * 2 + 8 do cap := cap * 2
  let mask := cap - 1
  let mut keys := Array.replicate cap ""
  let mut vals := Array.replicate cap (default : LinferTensorEntry)
  let mut used := Array.replicate cap false
  for t in ts do
    let mut idx := (fnv1aBytes t.name.toUTF8).toNat &&& mask
    let mut placed := false
    for _ in [:cap] do
      if !placed then
        if !used[idx]! || keys[idx]! == t.name then
          keys := keys.set! idx t.name
          vals := vals.set! idx t
          used := used.set! idx true
          placed := true
        else
          idx := (idx + 1) &&& mask
  return { mask, keys, vals, used }

def get? (m : TensorEntryMap) (name : String) : Option LinferTensorEntry := Id.run do
  if m.used.isEmpty then return none
  let mut idx := (fnv1aBytes name.toUTF8).toNat &&& m.mask
  for _ in [:m.used.size] do
    if !m.used[idx]! then return none
    if m.keys[idx]! == name then return some m.vals[idx]!
    idx := (idx + 1) &&& m.mask
  return none

end TensorEntryMap

/-! ## SplitMix64 & Prime-Modulo 20.48B Engram N-Gram Indexer (`modeling_qwen4_moe.py:746-898`) -/

private def splitMix64 (v0 : UInt64) : UInt64 :=
  let v1 := v0 + 0x9E3779B97F4A7C15
  let v2 := (v1 ^^^ (v1 >>> 30)) * 0xBF58476D1CE4E5B9
  let v3 := (v2 ^^^ (v2 >>> 27)) * 0x94D049BB133111EB
  v3 ^^^ (v3 >>> 31)

private def isPrimeNat (n : Nat) : Bool := Id.run do
  if n < 2 then return false
  if n % 2 == 0 then return n == 2
  let mut d := 3
  while d * d ≤ n do
    if n % d == 0 then return false
    d := d + 2
  return true

private def findNthPrimeAfter (start count : Nat) : Nat := Id.run do
  let mut p := start
  for _ in [:count] do
    p := p + 1
    while !isPrimeNat p do
      p := p + 1
  return p

structure PleHashTables where
  multipliers : Array UInt64
  vocabSizes  : Array UInt64
  offsets     : Array UInt64
  deriving Repr, Inhabited

def buildPleHashTables (d : Qwen4RuntimeDims) (pleLayerIndex : Nat := 0) : PleHashTables := Id.run do
  let maxLong : UInt64 := 0x7FFFFFFFFFFFFFFF
  let uVocab : UInt64 := (max d.vocabSize 1).toUInt64
  let multMax : UInt64 := maxLong / uVocab
  let halfBound : UInt64 := max 1 (multMax / 2)
  let baseSeed : UInt64 := d.pleSeed + (10007 : UInt64) * pleLayerIndex.toUInt64
  let mut mults : Array UInt64 := Array.mkEmpty d.pleNgramSize
  for idx in [:d.pleNgramSize] do
    let v := baseSeed + 0x9E3779B97F4A7C15 * (idx + 1).toUInt64
    mults := mults.push (2 * (splitMix64 v % halfBound) + 1)
  let nHeads := (d.pleNgramSize - 1) * d.pleHeadsPerN
  let mut sizes : Array UInt64 := Array.mkEmpty nHeads
  let mut offs : Array UInt64 := Array.mkEmpty nHeads
  let mut total : UInt64 := 0
  for h in [:nHeads] do
    let gh := pleLayerIndex * nHeads + h
    let sz := (findNthPrimeAfter (d.pleVocabBase - 1) (gh + 1)).toUInt64
    sizes := sizes.push sz
    offs := offs.push total
    total := total + sz
  return { multipliers := mults, vocabSizes := sizes, offsets := offs }

/-- Compute the `16` global Engram row IDs for token step `(prev2, prev1, curTok)` with EOS reset. -/
def pleRowIdsForStep (d : Qwen4RuntimeDims) (tbl : PleHashTables) (prev2 prev1 curTok : Nat) : Array (Nat × Nat) := Id.run do
  let eos := d.eosTokenId
  let s0 : UInt64 := curTok.toUInt64
  let s1 : UInt64 := (if prev1 == eos then eos else prev1).toUInt64
  let s2 : UInt64 := (if prev1 == eos || prev2 == eos then eos else prev2).toUInt64
  let shifts : Array UInt64 := #[s0, s1, s2]
  let mut out : Array (Nat × Nat) := Array.mkEmpty ((d.pleNgramSize - 1) * d.pleHeadsPerN)
  for ngram in [2 : d.pleNgramSize + 1] do
    let startIdx := (ngram - 2) * d.pleHeadsPerN
    let mut mixed : UInt64 := shifts[0]! * tbl.multipliers[0]!
    for p in [1 : ngram] do
      mixed := mixed ^^^ (shifts[p]! * tbl.multipliers[p]!)
    for k in [:d.pleHeadsPerN] do
      let h := startIdx + k
      let row := ((mixed % tbl.vocabSizes[h]!) + tbl.offsets[h]!).toNat
      out := out.push (h, row)
  return out

/-! ## Immutable Unboxed Layer Recurrent & KV Caches (O(1) MTP Snapshot/Rollback) -/

structure DeltaNetLayerState where
  convHist : ByteArray           -- up to `(convKernel - 1) * convDim * 4` bytes (IEEE F32)
  recState : ByteArray           -- `numVHeads * linHeadDim * linHeadDim * 4` bytes (IEEE F32)
  deriving Inhabited

structure QsaLayerState where
  seqLen   : Nat := 0
  kCache   : ByteArray           -- `seqLen * numKvHeads * attnHeadDim * 4` bytes (IEEE F32)
  vCache   : ByteArray           -- `seqLen * numKvHeads * attnHeadDim * 4` bytes (IEEE F32)
  idxTail  : Array (Array Float) -- `< idxCompress` raw `[idxHeadDim]` keys + `(cos, sin)`
  idxKComp : Array (Array Float) -- compressed block-4 keys (`[idxHeadDim]` each)
  deriving Inhabited

structure PleLayerState where
  prevTokens : Array Nat
  convHist   : ByteArray
  deriving Inhabited

structure Qwen4CacheState where
  seqLen    : Nat := 0
  deltaNet  : Array DeltaNetLayerState
  qsa       : Array QsaLayerState
  ple       : PleLayerState
  mtpQsa    : QsaLayerState
  lastHyper : ByteArray := ByteArray.empty
  deriving Inhabited

def Qwen4CacheState.empty (d : Qwen4RuntimeDims) : Qwen4CacheState :=
  let recBytes := d.numVHeads * d.linHeadDim * d.linHeadDim * 4
  let hyperBytes := d.hcCount * d.hiddenDim * 4
  let dnEmpty : DeltaNetLayerState := {
    convHist := ByteArray.empty
    recState := ByteArray.mk (Array.replicate recBytes 0) }
  let qsaEmpty : QsaLayerState := {
    seqLen := 0, kCache := ByteArray.empty, vCache := ByteArray.empty, idxTail := #[], idxKComp := #[] }
  let pleEmpty : PleLayerState := { prevTokens := #[d.eosTokenId, d.eosTokenId], convHist := ByteArray.empty }
  { seqLen := 0
    deltaNet := Array.replicate d.numLayers dnEmpty
    qsa := Array.replicate d.numLayers qsaEmpty
    ple := pleEmpty
    mtpQsa := qsaEmpty
    lastHyper := ByteArray.mk (Array.replicate hyperBytes 0) }

/-! ## Open Runtime Handle -/

structure Qwen4Runtime where
  dims       : Qwen4RuntimeDims
  manifest   : LinferManifest
  tensorMap  : TensorEntryMap
  bankIds    : Array (Nat × UInt64)
  cachedBanks : Array (Nat × UInt64) := #[]
  cdspH64    : UInt64
  expertCdsp : UInt64 := 0
  engram?    : Option EngramShard
  pleTables  : PleHashTables
  hasMtp     : Bool
  smallCache : Array (String × Array Float × ByteArray)
  profile?   : Option OpProfile := none

instance : Inhabited Qwen4Runtime where
  default := {
    dims := {}
    manifest := { flags := 0, dataOffset := 4096, banks := [], tensors := [] }
    tensorMap := default
    bankIds := #[]
    cdspH64 := 0
    engram? := none
    pleTables := default
    hasMtp := false
    smallCache := #[]
  }

namespace Qwen4Runtime

private def profilePhase (rt : Qwen4Runtime) (phase : String) : Qwen4Runtime :=
  match rt.profile? with
  | none => rt
  | some p => { rt with profile? := some { p with phase } }

@[inline] private def tic (rt : Qwen4Runtime) : BaseIO Nat :=
  if rt.profile?.isSome then IO.monoNanosNow else pure 0

@[inline] private def toc (rt : Qwen4Runtime) (start rows : Nat) (kind : String)
    (name : String := "") : BaseIO Unit := do
  if let some p := rt.profile? then p.finish start rows kind name

private def lookupBankHandle? (bankIds : Array (Nat × UInt64)) (bid : Nat) : Option UInt64 :=
  (bankIds.find? (fun p => p.1 == bid)).map (·.2)

private def findSmallCached? (rt : Qwen4Runtime) (name : String) : Option (Array Float × ByteArray) :=
  (rt.smallCache.find? (fun p => p.1 == name)).map (·.2)

/-- Cache telemetry is per open bank generation. Read before releasing the mapping. -/
def logExpertCache (rt : Qwen4Runtime) : IO Unit := do
  for (bid, h) in rt.cachedBanks do
    if (← bankCacheGet h 6) == 0 then continue
    let mut fields := #[]
    for (name, i) in [("pairs", 0), ("hits", 1), ("misses", 2), ("evictions", 3),
                      ("bypasses", 4), ("logical_bytes_saved", 5), ("reserved_bytes", 6)] do
      let n ← bankCacheGet h i
      fields := fields.push s!"{name}={n}"
    IO.eprintln s!"[expert-cache] bank={bid} {String.intercalate " " fields.toList}"

/-- Close all open `O_DIRECT` VA banks and optional Engram shard. -/
def close (rt : Qwen4Runtime) : IO Unit := do
  try rt.logExpertCache catch _ => pure ()
  for (_, h) in rt.bankIds do
    try bankClose h catch _ => pure ()
  if let some sh := rt.engram? then
    try sh.close catch _ => pure ()

private def readParamBytesAndFloats (_manifest : LinferManifest) (tmap : TensorEntryMap)
    (bankIds : Array (Nat × UInt64)) (name : String) : IO (Array Float × ByteArray) := do
  let some t := tmap.get? name
    | throw (IO.userError s!"Qwen4Runtime: missing parameter tensor `{name}`")
  let some bh := lookupBankHandle? bankIds t.bankId
    | throw (IO.userError s!"Qwen4Runtime: unopened bank {t.bankId}")
  let count := t.rows * t.cols
  let tag := quantFormatToTag t.fmt
  if tag != 5 && tag != 6 then
    throw (IO.userError s!"Qwen4Runtime: parameter `{name}` must be BF16 or F32 (got tag {tag})")
  let ba ← bankReadF32 bh t.inBankOffset.toUInt64 count.toUInt32 tag.toUInt32
  return (byteArrayToFloats ba, ba)

/-- Auto-detect miniature vs full `Qwen4-35B-A3B` dimensions from the validated `.linfer` directory. -/
private def detectDims (tmap : TensorEntryMap) : Qwen4RuntimeDims := Id.run do
  let mut d : Qwen4RuntimeDims := {}
  if let some emb := tmap.get? "tok_embd" then
    d := { d with vocabSize := emb.rows, hiddenDim := emb.cols }
    if d.eosTokenId ≥ emb.rows then
      d := { d with eosTokenId := emb.rows - 1 }
  let mut nLayers := 0
  while (tmap.get? s!"b.{nLayers}.ahc.norm").isSome do
    nLayers := nLayers + 1
  if nLayers > 0 then d := { d with numLayers := nLayers }
  if let some ahcN := tmap.get? "b.0.ahc.norm" then
    let hc := (ahcN.rows * ahcN.cols) / max d.hiddenDim 1
    if hc > 0 then d := { d with hcCount := hc }
  if let some ahcD := tmap.get? "b.0.ahc.down" then
    d := { d with hcLowRank := ahcD.rows }
  if let some rtr := tmap.get? "b.0.moe.gate" then
    d := { d with numExperts := rtr.rows, topK := min d.topK rtr.rows }
  if let some shg := tmap.get? "b.0.moe.sh_g" then
    d := { d with sharedInterm := shg.rows }
  if let some egu := tmap.get? "b.0.moe.exp_gu" then
    let twoI := egu.rows / max d.numExperts 1
    if twoI >= 2 then d := { d with moeInterm := twoI / 2 }
  if let some dnq := tmap.get? "b.0.dn.qkv" then
    if let some dnz := tmap.get? "b.0.dn.z" then
      if let some dna := tmap.get? "b.0.dn.a" then
        if let some dnn := tmap.get? "b.0.dn.norm" then
          let nv := dna.rows
          let hd := dnn.rows * dnn.cols
          let twoKd := dnq.rows - dnz.rows
          let nk := if hd > 0 then (twoKd / 2) / hd else d.numKHeads
          d := { d with numVHeads := nv, numKHeads := max nk 1, linHeadDim := hd }
  if let some dnc := tmap.get? "b.0.dn.conv" then
    d := { d with convKernel := dnc.cols }
  let saLayer? := (List.range d.numLayers).find? fun l => (tmap.get? s!"b.{l}.sa.q").isSome
  if let some sl := saLayer? then
    if let some qn := tmap.get? s!"b.{sl}.sa.qn" then
      let ahd := qn.rows * qn.cols
      if let some qp := tmap.get? s!"b.{sl}.sa.q" then
        let nqh := qp.rows / max (2 * ahd) 1
        let rd := min d.ropeDim (ahd - ahd % 2)
        d := { d with attnHeadDim := ahd, numQHeads := max nqh 1, ropeDim := max rd 2 }
      if let some kp := tmap.get? s!"b.{sl}.sa.k" then
        let nkvh := kp.rows / max ahd 1
        d := { d with numKvHeads := max nkvh 1 }
    if let some iqn := tmap.get? s!"b.{sl}.sa.iqn" then
      let ihd := iqn.rows * iqn.cols
      if let some iqk := tmap.get? s!"b.{sl}.sa.iqk" then
        let totH := iqk.rows / max ihd 1
        d := { d with idxHeadDim := ihd, idxNHeads := if totH > 1 then totH - 1 else 1 }
  let pleL? := (List.range d.numLayers).find? fun l => (tmap.get? s!"b.{l}.ple.v_proj").isSome
  d := { d with pleLayerIdx? := pleL? }
  return d

/-- Read `/proc/meminfo` `MemAvailable:` and any active Linux cgroup v2 `memory.high`/`memory.max`
    headroom in MiB so 16 GiB mobile targets and memory-capped systemd/container slices auto-page
    tail MoE expert banks via `O_DIRECT` before hitting `lmkd` or `memory.high` reclaim throttling. -/
private def parseStrictNat? (s : String) : Option Nat :=
  let t := s.trimAscii.toString
  if t.isEmpty then none else t.toNat?

private def readCgroupAvailMiB : IO (Option Nat) := do
  try
    let cgTxt ← IO.FS.readFile "/proc/self/cgroup"
    let mut rel := ""
    for ln in cgTxt.splitOn "\n" do
      if ln.startsWith "0::" then
        rel := (ln.drop 3).trimAscii.toString
    let dir := s!"/sys/fs/cgroup{rel}"
    let curRaw ← IO.FS.readFile s!"{dir}/memory.current"
    let some curB := parseStrictNat? curRaw | return none
    let mut bestAvail? : Option Nat := none
    for limFile in ["memory.high", "memory.max"] do
      try
        let limRaw ← IO.FS.readFile s!"{dir}/{limFile}"
        if let some limB := parseStrictNat? limRaw then
          let remMiB := (limB - min limB curB) / 1048576
          bestAvail? := match bestAvail? with
            | none => some remMiB
            | some prev => some (min prev remMiB)
      catch _ => pure ()
    return bestAvail?
  catch _ =>
    return none

private def readMemAvailableMiB : IO (Option Nat) := do
  let procAvail? ← try
    let txt ← IO.FS.readFile "/proc/meminfo"
    let mut found? : Option Nat := none
    for ln in txt.splitOn "\n" do
      if found?.isNone && ln.startsWith "MemAvailable:" then
        let digits := String.ofList (ln.toList.filter fun c => '0' ≤ c && c ≤ '9')
        if let some kb := digits.toNat? then
          found? := some (kb / 1024)
    pure found?
  catch _ =>
    pure none
  let cgAvail? ← readCgroupAvailMiB
  return match procAvail?, cgAvail? with
    | some a, some b => some (min a b)
    | some a, none   => some a
    | none,   some b => some b
    | none,   none   => none

private def routedPairNames (layers i : Nat) : String × String :=
  let pfx := if i == layers then "mtp.l.moe" else s!"b.{i}.moe"
  (pfx ++ ".exp_gu", pfx ++ ".exp_dn")

/-- Classify by exact runtime lookup keys. A bank may hold just one side of a pair.
    Shared experts, routers, unknown names and empty banks stay preload candidates. -/
def routedExpertBank (layers bank : Nat) (tensors : List LinferTensorEntry) : Bool :=
  let names := (List.range (layers + 1)).flatMap fun i =>
    let (gu, dn) := routedPairNames layers i
    [gu, dn]
  expertOnlyBank tensors (·.bankId == bank) (fun t => names.contains t.name)

/-- Cache shares are assigned only to paged pairs. Heterogeneous pair sizes
    within one bank fall back to ordinary reads on a size mismatch. -/
private def enableExpertCaches (dims : Qwen4RuntimeDims) (tmap : TensorEntryMap)
    (paged : Array (Nat × UInt64)) (used request : Nat) (limit : Option Nat) :
    IO (Array (Nat × UInt64)) := do
  if request == 0 then return #[]
  let mut eligible : Array (Nat × UInt64 × Nat × Nat) := #[]
  let count := dims.numExperts
  if count == 0 then return #[]
  for i in [:dims.numLayers + 1] do
    let (guName, dnName) := routedPairNames dims.numLayers i
    let some gu := tmap.get? guName | continue
    let some dn := tmap.get? dnName | continue
    let some h := lookupBankHandle? paged gu.bankId | continue
    if (lookupBankHandle? paged dn.bankId).isNone || eligible.any (·.1 == gu.bankId) then continue
    if gu.byteLen % count != 0 || dn.byteLen % count != 0 then continue
    eligible := eligible.push (gu.bankId, h, gu.byteLen / count, dn.byteLen / count)
  if eligible.isEmpty then return #[]
  let available ← readMemAvailableMiB
  let budget := expertBudgetMiB used request available limit * 1048576
  let share := budget / eligible.size
  if share == 0 then return #[]
  let mut caches := #[]
  for (bid, h, gu, dn) in eligible do
    let reserved ← bankCacheSet h share.toUInt64 gu.toUInt64 dn.toUInt64
    if reserved.toNat > share then throw (IO.userError "expert cache exceeded its share")
    if reserved != 0 then
      caches := caches.push (bid, h)
      IO.eprintln s!"[expert-cache] bank={bid} budget_bytes={share} reserved_bytes={reserved}"
  return caches

/-- Release all cache mappings between requests if headroom is low or unknown. -/
private def trimExpertCaches (rt : Qwen4Runtime) : IO Unit := do
  if rt.cachedBanks.isEmpty then return
  let free ← readMemAvailableMiB
  if free.getD 0 < 2568 then
    rt.logExpertCache
    for (_, h) in rt.cachedBanks do
      if (← bankCacheGet h 6) != 0 then discard <| bankCacheSet h 0 0 0

/-- Open a `.linfer` v2 model. A PLE layer requires its matching `HQ_PAGE` Engram shard. -/
def openModel (modelPath : String) (engramPath? : Option String := none)
    (cdspH64 : UInt64 := 0) (pagedMoe : Bool := false)
    (preloadLimitMiB : Option Nat := none) (expertCacheMiB : Nat := 0)
    (pageExpertBanks : Bool := false) : IO Qwen4Runtime := do
  if pageExpertBanks && (pagedMoe || preloadLimitMiB.isNone) then
    throw (IO.userError "expert-only paging requires a cumulative preload limit and excludes paged-moe")
  if expertCacheMiB > 0 && preloadLimitMiB.isNone then
    throw (IO.userError "expert cache requires a cumulative preload limit")
  let expertCdsp ← match ← IO.getEnv "LINFER_CDSP_EXPERTS" with
    | none | some "0" => pure (0 : UInt64)
    | some "1" =>
      if cdspH64 == 0 then throw (IO.userError "LINFER_CDSP_EXPERTS=1 requires a live CDSP handle")
      pure cdspH64
    | _ => throw (IO.userError "LINFER_CDSP_EXPERTS must be 0 or 1")
  let fd ← odirectOpen modelPath
  let (manifest, fileSize) ← try
    let fsz := (← odirectSize fd).toNat
    if fsz < 4096 then
      throw (IO.userError s!"Qwen4Runtime: {modelPath} ({fsz} B) smaller than 4096 B page")
    let hdrPage ← odirectPread fd 0 (4096 : USize)
    if (readU32LE hdrPage 0) != linferMagicLo || (readU32LE hdrPage 4) != linferMagicHi then
      throw (IO.userError "Qwen4Runtime: bad .linfer magic")
    let dataOff := (readU64LE hdrPage 24).toNat
    if dataOff == 0 || dataOff % 4096 != 0 || dataOff > fsz || dataOff > (16 * 1024 * 1024) then
      throw (IO.userError s!"Qwen4Runtime: invalid dataOffset {dataOff}")
    let mut dirBuf := ByteArray.emptyWithCapacity dataOff
    let mut pos := 0
    while pos < dataOff do
      let chunk := min (1024 * 1024) (dataOff - pos)
      let part ← odirectPread fd pos.toUInt64 chunk.toUSize
      dirBuf := dirBuf ++ part
      pos := pos + chunk
    match decodeAndValidateLinferDirectory? TargetProfile.arm64HostRef dirBuf with
    | none => throw (IO.userError "Qwen4Runtime: .linfer directory failed LinferManifestSound validation")
    | some m => pure (m, fsz)
  finally
    odirectClose fd

  -- The portable container format also admits larger rotations. The current kernels
  -- implement FWHT-64 only, so reject unsupported sizes before opening a bank.
  for t in manifest.tensors do
    if t.hadBlock != 0 && t.hadBlock != 64 then
      throw (IO.userError s!"Qwen4Runtime: unsupported Hadamard block {t.hadBlock} for {t.name}")

  let tmap := TensorEntryMap.ofList manifest.tensors
  let detected := detectDims tmap
  let hook? ← match qwen4EngramHookFor detected.numLayers detected.hiddenDim detected.vocabSize
      detected.numExperts detected.pleLayerIdx? with
    | .error msg => throw (IO.userError msg)
    | .ok hook => pure hook
  let dims := if hook?.any (·.numHashHeads == 4) then
      { detected with pleVocabBase := 3, pleHeadsPerN := 2 }
    else detected
  let mut residentMiB := 0
  let mut openedBanks : Array (Nat × UInt64) := #[]
  let mut pagedBanks := #[]
  let mut openedEngram? : Option EngramShard := none
  try
    -- Validate coverage on the retained descriptor before allocating any weight bank.
    openedEngram? ← match hook?, engramPath? with
      | some hook, some path => some <$> EngramShard.openPath hook path
      | some _, none => throw (IO.userError "Qwen4Runtime: PLE requires --engram PATH.hqpage")
      | none, some _ => throw (IO.userError "Qwen4Runtime: --engram supplied for a model without PLE")
      | none, none => pure none
    for b in manifest.banks do
      if b.hostFileOffset + b.totalBytes > fileSize then
        throw (IO.userError s!"Qwen4Runtime: bank {b.bankId} exceeds file size")
      let forceExpert := pageExpertBanks && routedExpertBank dims.numLayers b.bankId manifest.tensors
      if forceExpert then IO.eprintln s!"[Qwen4Runtime] paging routed expert bank {b.bankId}"
      let forcePaged := forceExpert || (pagedMoe && (b.residency == .pagedOdirectRing || b.bankId > 0))
      let mut usePaged : UInt32 := 1
      unless forcePaged do
        let available ← readMemAvailableMiB
        match preloadTotal? residentMiB b.totalBytes available preloadLimitMiB with
        | some total =>
          residentMiB := total
          usePaged := 0
        | none =>
          IO.eprintln s!"[Qwen4Runtime] auto-paging bank {b.bankId} (resident={residentMiB} MiB, available={available}, limit={preloadLimitMiB})"
      let cdspForBank : UInt64 := if b.residency == .pinnedRpcmem && usePaged == 0 then cdspH64 else 0
      let bh ← bankOpen modelPath b.hostFileOffset.toUInt64 b.totalBytes.toUInt64 cdspForBank usePaged
      openedBanks := openedBanks.push (b.bankId, bh)
      if usePaged != 0 then pagedBanks := pagedBanks.push (b.bankId, bh)

    if preloadLimitMiB.isSome then
      IO.eprintln s!"[Qwen4Runtime] preloaded bank payload charge: {residentMiB} MiB"
    let hasMtp := (tmap.get? "mtp.fc_hid").isSome && (tmap.get? "mtp.l.ahc.norm").isSome

    let mut smalls : Array (String × Array Float × ByteArray) := #[]
    for t in manifest.tensors do
      let tag := quantFormatToTag t.fmt
      if (tag == 5 || tag == 6) && t.rows * t.cols ≤ 65536 &&
         !(t.name.endsWith ".gate") && !(t.name.endsWith ".iqk") then
        let pair ← readParamBytesAndFloats manifest tmap openedBanks t.name
        smalls := smalls.push (t.name, pair.1, pair.2)

    let cachedBanks ← enableExpertCaches dims tmap pagedBanks residentMiB expertCacheMiB preloadLimitMiB
    if expertCacheMiB > 0 && cachedBanks.isEmpty then
      IO.eprintln "[expert-cache] disabled (no eligible pair or insufficient budget)"
    return {
      cachedBanks := cachedBanks
      dims := dims
      manifest := manifest
      tensorMap := tmap
      bankIds := openedBanks
      cdspH64 := cdspH64
      expertCdsp := expertCdsp
      engram? := openedEngram?
      pleTables := buildPleHashTables dims 0
      hasMtp := hasMtp
      smallCache := smalls
    }
  catch e =>
    if let some sh := openedEngram? then
      try sh.close catch _ => pure ()
    for (_, bh) in openedBanks do
      try bankClose bh catch _ => pure ()
    throw e

/-! ## Core Tensor & Math Primitives -/

private def getSmall (rt : Qwen4Runtime) (name : String) : IO (Array Float) := do
  if let some v := rt.findSmallCached? name then return v.1
  return (← readParamBytesAndFloats rt.manifest rt.tensorMap rt.bankIds name).1

private def getSmallBa (rt : Qwen4Runtime) (name : String) : IO ByteArray := do
  if let some v := rt.findSmallCached? name then return v.2
  return (← readParamBytesAndFloats rt.manifest rt.tensorMap rt.bankIds name).2

private def runGemmEntryBa (rt : Qwen4Runtime) (t : LinferTensorEntry) (extraOff : Nat)
    (rowsOverride : Nat) (mTokens : Nat) (xBa : ByteArray) : IO ByteArray := do
  let some bh := lookupBankHandle? rt.bankIds t.bankId
    | throw (IO.userError s!"Qwen4Runtime: missing bank {t.bankId}")
  let tag := quantFormatToTag t.fmt
  bankGemm rt.cdspH64 bh (t.inBankOffset + extraOff).toUInt64
    tag.toUInt32 mTokens.toUInt32 rowsOverride.toUInt32 t.cols.toUInt32 t.hadBlock.toUInt32 xBa

private def runGemmBa (rt : Qwen4Runtime) (name : String) (mTokens : Nat) (xBa : ByteArray) : IO ByteArray := do
  let some t := rt.tensorMap.get? name
    | throw (IO.userError s!"Qwen4Runtime: missing weight tensor `{name}`")
  let start ← rt.tic
  let out ← runGemmEntryBa rt t 0 t.rows mTokens xBa
  rt.toc start mTokens "gemm" name
  return out

private def embedTokensBa (rt : Qwen4Runtime) (tokIds : Array Nat) (repCount : Nat := 1) : IO ByteArray := do
  let start ← rt.tic
  let some t := rt.tensorMap.get? "tok_embd"
    | throw (IO.userError "Qwen4Runtime: missing `tok_embd`")
  let some bh := lookupBankHandle? rt.bankIds t.bankId
    | throw (IO.userError "Qwen4Runtime: missing `tok_embd` bank")
  let tag := quantFormatToTag t.fmt
  let mut out := ByteArray.emptyWithCapacity (tokIds.size * repCount * t.cols * 4)
  for tid in tokIds do
    let clamped := if tid < t.rows then tid else 0
    let ba ← bankEmbedRow bh t.inBankOffset.toUInt64 tag.toUInt32
      t.rows.toUInt32 t.cols.toUInt32 t.hadBlock.toUInt32 clamped.toUInt32
    for _ in [:repCount] do
      out := out ++ ba
  rt.toc start tokIds.size "embedding"
  return out

@[inline] private def sigmoidF (x : Float) : Float := 1.0 / (1.0 + Float.exp (-x))

/-- `Qwen4MoeTextRMSNorm`: `(1 + weight) * x / sqrt(mean(x^2) + eps)` per group of `groupSize`. -/
private def qwen4RmsNormOffset (x w : Array Float) (groupSize : Nat) (eps : Float) : Array Float := Id.run do
  let n := x.size
  if n == 0 || groupSize == 0 then return x
  let mut out := Array.mkEmpty n
  let groups := n / groupSize
  for g in [:groups] do
    let base := g * groupSize
    let mut ss := 0.0
    for i in [:groupSize] do
      let v := x[base + i]!
      ss := ss + v * v
    let inv := 1.0 / Float.sqrt (ss / Float.ofNat groupSize + eps)
    for i in [:groupSize] do
      out := out.push (x[base + i]! * inv * (1.0 + w[base + i]!))
  return out

private def ropeCosSin (d : Qwen4RuntimeDims) (pos : Nat) : Array Float × Array Float := Id.run do
  let half := d.ropeDim / 2
  let mut cs := Array.mkEmpty half
  let mut sn := Array.mkEmpty half
  let pF := Float.ofNat pos
  let dimF := Float.ofNat d.ropeDim
  for k in [:half] do
    let invFreq := 1.0 / Float.pow d.ropeTheta (Float.ofNat (2 * k) / dimF)
    let ang := pF * invFreq
    cs := cs.push (Float.cos ang)
    sn := sn.push (Float.sin ang)
  return (cs, sn)

private def applyHalfSplitRope (vec cosHalf sinHalf : Array Float) (ropeDim : Nat) : Array Float := Id.run do
  let half := ropeDim / 2
  let mut out := vec
  for k in [:half] do
    let x1 := vec[k]!
    let x2 := vec[k + half]!
    let c := cosHalf[k]!
    let s := sinHalf[k]!
    out := out.set! k (x1 * c - x2 * s)
    out := out.set! (k + half) (x2 * c + x1 * s)
  return out

/-! ## Sub-Block Forward Passes (Batched `M` Tokens) -/

/-- `Qwen4MoeTextGatedResidual` (`useCombine = true` returns `(mixedBa [M*H*4 B], injBa [M*hcCount*4 B])`). -/
private def forwardHyperConn (rt : Qwen4Runtime) (pfx : String) (mTokens : Nat)
    (hyperBa : ByteArray) (useCombine : Bool) : IO (ByteArray × ByteArray) := do
  let d := rt.dims
  let start ← rt.tic
  let normWBa ← getSmallBa rt s!"{pfx}.norm"
  let normedBa ← hyperOp 0 mTokens.toUInt32 d.hcCount.toUInt32 d.hiddenDim.toUInt32
    d.rmsEps hyperBa normWBa ByteArray.empty
  let downBa ← runGemmBa rt s!"{pfx}.down" mTokens normedBa
  let downActBa ← hyperOp 3 mTokens.toUInt32 d.hcCount.toUInt32 d.hcLowRank.toUInt32
    0.0 downBa ByteArray.empty ByteArray.empty
  let upBa ← runGemmBa rt s!"{pfx}.up" mTokens downActBa
  let mixedBa ← hyperOp 1 mTokens.toUInt32 d.hcCount.toUInt32 d.hiddenDim.toUInt32
    0.0 normedBa upBa ByteArray.empty
  let injBa ← if useCombine then runGemmBa rt s!"{pfx}.inj" mTokens normedBa else pure ByteArray.empty
  rt.toc start mTokens "hyper" pfx
  return (mixedBa, injBa)

private def applyHyperInjectBa (d : Qwen4RuntimeDims) (mTokens : Nat) (hyperBa branchBa injBa : ByteArray) :
    IO ByteArray :=
  hyperOp 2 mTokens.toUInt32 d.hcCount.toUInt32 d.hiddenDim.toUInt32 0.0 hyperBa branchBa injBa

/-- Exact `histNeed`-row causal Conv1d history after `k` rows of `xBa`, matching `linfer_causal_conv1d`. -/
private def convHistPrefix (hist xBa : ByteArray) (rowBytes histNeed k : Nat) : ByteArray :=
  let hSteps := if rowBytes == 0 then 0 else hist.size / rowBytes
  let padRows := histNeed - min hSteps histNeed
  let kept := if hSteps > histNeed then hist.extract ((hSteps - histNeed) * rowBytes) (hSteps * rowBytes) else hist
  let seq := ByteArray.mk (Array.replicate (padRows * rowBytes) 0) ++ kept ++ xBa.extract 0 (k * rowBytes)
  seq.extract (k * rowBytes) ((k + histNeed) * rowBytes)

/-- Layer-1 PLE 20.48B Engram (`Qwen4MoeTextPLELayer`, `modeling_qwen4_moe.py:908-988`). -/
private def forwardPle (rt : Qwen4Runtime) (l : Nat) (tokIds : Array Nat)
    (hyperBa : ByteArray) (st : PleLayerState) (prefetchWorkers : Nat := 8)
    (capturePrefixes : Bool := false) :
    IO (ByteArray × PleLayerState × Array PleLayerState) := do
  let d := rt.dims
  let mTokens := tokIds.size
  let hcW := d.hcCount * d.hiddenDim
  let start ← rt.tic
  let some sh := rt.engram? | throw (IO.userError "Qwen4Runtime: missing Engram shard in PLE")
  let pleDim := (d.pleNgramSize - 1) * d.pleHeadsPerN * 128
  let mut p2 := st.prevTokens.getD 0 d.eosTokenId
  let mut p1 := st.prevTokens.getD 1 d.eosTokenId
  let mut embFlat : Array Float := Array.mkEmpty (mTokens * d.hiddenDim)
  let mut prevSnaps : Array (Array Nat) := #[]
  for m in [:mTokens] do
    let cur := tokIds[m]!
    let headReqs := pleRowIdsForStep d rt.pleTables p2 p1 cur
    let rows ← sh.prefetchDecodedRows headReqs (max prefetchWorkers 1)
    let mut flat := Array.mkEmpty pleDim
    for r in rows do flat := flat ++ r
    if flat.size < d.hiddenDim then
      throw (IO.userError s!"Qwen4Runtime: Engram returned {flat.size} of {d.hiddenDim} features")
    embFlat := embFlat ++ flat.extract 0 d.hiddenDim
    p2 := p1
    p1 := cur
    if capturePrefixes && m + 1 < mTokens then
      prevSnaps := prevSnaps.push #[p2, p1]
  let pfx := s!"b.{l}.ple"
  rt.toc start mTokens "engram" pfx
  let embBa := floatsToByteArray embFlat
  let kProjBa ← runGemmBa rt s!"{pfx}.k_proj" mTokens embBa
  let vProjFlat := byteArrayToFloats (← runGemmBa rt s!"{pfx}.v_proj" mTokens embBa)
  let nKeyWBa ← getSmallBa rt s!"{pfx}.n_key"
  let nQryWBa ← getSmallBa rt s!"{pfx}.n_qry"
  let nCnvWBa ← getSmallBa rt s!"{pfx}.n_cnv"
  let convWBa ← getSmallBa rt s!"{pfx}.conv"
  let kNormFlat := byteArrayToFloats (← hyperOp 0 mTokens.toUInt32 d.hcCount.toUInt32 d.hiddenDim.toUInt32
    d.rmsEps kProjBa nKeyWBa ByteArray.empty)
  let qNormFlat := byteArrayToFloats (← hyperOp 0 mTokens.toUInt32 d.hcCount.toUInt32 d.hiddenDim.toUInt32
    d.rmsEps hyperBa nQryWBa ByteArray.empty)
  let invSqrtH := 1.0 / Float.sqrt (Float.ofNat d.hiddenDim)
  let mut gvFlat : Array Float := Array.mkEmpty (mTokens * hcW)
  for m in [:mTokens] do
    let hBase := m * hcW
    let vBase := m * d.hiddenDim
    for s in [:d.hcCount] do
      let sOff := hBase + s * d.hiddenDim
      let mut dot := 0.0
      for i in [:d.hiddenDim] do
        dot := dot + kNormFlat[sOff + i]! * qNormFlat[sOff + i]!
      let g0 := dot * invSqrtH
      let ag := if g0 < 0.0 then -g0 else g0
      let sgn := if g0 < 0.0 then -1.0 else if g0 > 0.0 then 1.0 else 0.0
      let gComp := Float.sqrt (max ag 1.0e-6) * sgn
      let sig := sigmoidF gComp
      for i in [:d.hiddenDim] do
        gvFlat := gvFlat.push (sig * vProjFlat[vBase + i]!)
  let gvBa := floatsToByteArray gvFlat
  let gvNormBa ← hyperOp 0 mTokens.toUInt32 d.hcCount.toUInt32 d.hiddenDim.toUInt32
    d.rmsEps gvBa nCnvWBa ByteArray.empty
  let convAndHist ← causalConv1d mTokens.toUInt32 hcW.toUInt32 d.convKernel.toUInt32
    d.pleNgramSize.toUInt32 1 st.convHist gvNormBa convWBa
  let convBytes := mTokens * hcW * 4
  let convOutBa := convAndHist.extract 0 convBytes
  let newHist := convAndHist.extract convBytes convAndHist.size
  let mut plePrefixes : Array PleLayerState := #[]
  if capturePrefixes && mTokens > 1 then
    let rowBytes := hcW * 4
    let histNeed := (d.convKernel - 1) * d.pleNgramSize
    for m in [:mTokens - 1] do
      plePrefixes := plePrefixes.push {
        prevTokens := prevSnaps[m]!
        convHist := convHistPrefix st.convHist gvNormBa rowBytes histNeed (m + 1) }
  let sum1 ← hyperOp 5 mTokens.toUInt32 1 hcW.toUInt32 0.0 hyperBa gvBa ByteArray.empty
  let outHyperBa ← hyperOp 5 mTokens.toUInt32 1 hcW.toUInt32 0.0 sum1 convOutBa ByteArray.empty
  rt.toc start mTokens "ple" pfx
  return (outHyperBa, { prevTokens := #[p2, p1], convHist := newHist }, plePrefixes)

/-- Gated DeltaNet (`Qwen4MoeTextGatedDeltaNet`, `modeling_qwen4_moe.py:384-644`). -/
private def forwardDeltaNet (rt : Qwen4Runtime) (pfx : String) (mTokens : Nat)
    (xBa : ByteArray) (st : DeltaNetLayerState) (capturePrefixes : Bool := false) :
    IO (ByteArray × DeltaNetLayerState × Array DeltaNetLayerState) := do
  let d := rt.dims
  let start ← rt.tic
  let keyDim := d.numKHeads * d.linHeadDim
  let valDim := d.numVHeads * d.linHeadDim
  let convDim := 2 * keyDim + valDim
  let qkvBa ← runGemmBa rt s!"{pfx}.qkv" mTokens xBa
  let zBa ← runGemmBa rt s!"{pfx}.z" mTokens xBa
  let aBa ← runGemmBa rt s!"{pfx}.a" mTokens xBa
  let bBa ← runGemmBa rt s!"{pfx}.b" mTokens xBa
  let convWBa ← getSmallBa rt s!"{pfx}.conv"
  let aLogBa ← getSmallBa rt s!"{pfx}.alog"
  let dtBiasBa ← getSmallBa rt s!"{pfx}.dtb"
  let normWBa ← getSmallBa rt s!"{pfx}.norm"

  let convAndHist ← causalConv1d mTokens.toUInt32 convDim.toUInt32 d.convKernel.toUInt32
    1 1 st.convHist qkvBa convWBa
  let convOutBytes := mTokens * convDim * 4
  let convOutBa := convAndHist.extract 0 convOutBytes
  let newHist := convAndHist.extract convOutBytes convAndHist.size

  let core ← rt.tic
  let wantSnaps := capturePrefixes && mTokens > 1 && mTokens ≤ 8
  let hdArg := if wantSnaps then d.linHeadDim + 65536 else d.linHeadDim
  let stepBa ← deltanetStep mTokens.toUInt32 d.numKHeads.toUInt32 d.numVHeads.toUInt32
    hdArg.toUInt32 d.rmsEps convOutBa aBa bBa zBa aLogBa dtBiasBa normWBa st.recState
  rt.toc core mTokens "recurrent" pfx
  let coreBytes := mTokens * valDim * 4
  let recBytes := d.numVHeads * d.linHeadDim * d.linHeadDim * 4
  let coreBa := stepBa.extract 0 coreBytes
  let mut dnPrefixes : Array DeltaNetLayerState := #[]
  let nextRecBa :=
    if wantSnaps then
      stepBa.extract (coreBytes + (mTokens - 1) * recBytes) (coreBytes + mTokens * recBytes)
    else
      stepBa.extract coreBytes stepBa.size
  if wantSnaps then
    let convRowBytes := convDim * 4
    let histNeed := d.convKernel - 1
    for m in [:mTokens - 1] do
      dnPrefixes := dnPrefixes.push {
        convHist := convHistPrefix st.convHist qkvBa convRowBytes histNeed (m + 1)
        recState := stepBa.extract (coreBytes + m * recBytes) (coreBytes + (m + 1) * recBytes) }
  let outBa ← runGemmBa rt s!"{pfx}.out" mTokens coreBa
  rt.toc start mTokens "deltanet" pfx
  return (outBa, { convHist := newHist, recState := nextRecBa }, dnPrefixes)

/-- Rank complete compression groups. The partial tail has a separate
    allowance and never consumes a ranked group. Prefer earlier groups on ties. -/
def qsaSelectedGroups (scores : Array Float) (maxBlocks : Nat) : Array Bool := Id.run do
  let ranked := (Array.range scores.size).qsort fun i j =>
    scores[i]! > scores[j]! || (scores[i]! == scores[j]! && i < j)
  let mut chosen := Array.replicate scores.size false
  for i in [:min maxBlocks scores.size] do
    chosen := chosen.set! ranked[i]! true
  return chosen

/-- A causal row includes all visible positions after the last complete group. -/
def qsaVisible (chosen : Array Bool) (groupSize curLen p : Nat) : Bool :=
  if p >= curLen then false
  else if p >= chosen.size * groupSize then true
  else chosen[p / groupSize]!

theorem qsaFutureHidden (chosen : Array Bool) (groupSize curLen p : Nat)
    (future : curLen ≤ p) : qsaVisible chosen groupSize curLen p = false := by
  simp [qsaVisible, future]

theorem qsaTailVisible (chosen : Array Bool) (groupSize curLen p : Nat)
    (tail : chosen.size * groupSize ≤ p) (past : p < curLen) :
    qsaVisible chosen groupSize curLen p = true := by
  simp [qsaVisible, tail, Nat.not_le.mpr past]

theorem qsaCompleteGroup (chosen : Array Bool) (groupSize curLen p : Nat)
    (complete : p < chosen.size * groupSize) (past : p < curLen) :
    qsaVisible chosen groupSize curLen p = chosen[p / groupSize]! := by
  simp [qsaVisible, Nat.not_le.mpr complete, Nat.not_le.mpr past]

/-- Qwen Sparse Attention + MQA Block-4 Indexer (`modeling_qwen4_moe.py:1291-1488`). -/
private def forwardQsa (rt : Qwen4Runtime) (pfx : String) (startPos mTokens : Nat)
    (xBa : ByteArray) (st : QsaLayerState) (warmOnly : Bool := false)
    (capturePrefixes : Bool := false) :
    IO (ByteArray × QsaLayerState × Array QsaLayerState) := do
  let d := rt.dims
  let hd := d.attnHeadDim
  let kvTot := d.numKvHeads * hd
  let start ← rt.tic
  let qgBa ← if warmOnly then pure ByteArray.empty else runGemmBa rt s!"{pfx}.q" mTokens xBa
  let kFlat := byteArrayToFloats (← runGemmBa rt s!"{pfx}.k" mTokens xBa)
  let vBa ← runGemmBa rt s!"{pfx}.v" mTokens xBa
  let iqkFlat := byteArrayToFloats (← runGemmBa rt s!"{pfx}.iqk" mTokens xBa)
  let kNormW ← getSmall rt s!"{pfx}.kn"
  let iknW ← getSmall rt s!"{pfx}.ikn"

  let mut idxTail := st.idxTail
  let mut idxKComp := st.idxKComp
  let mut cosArr : Array (Array Float) := Array.mkEmpty mTokens
  let mut sinArr : Array (Array Float) := Array.mkEmpty mTokens
  let mut cosSinFlat : Array Float := Array.mkEmpty (if warmOnly then 0 else mTokens * d.ropeDim)
  let mut newKFlat : Array Float := Array.mkEmpty (mTokens * kvTot)
  let mut idxSnaps : Array (Array (Array Float) × Array (Array Float)) := #[]

  let iQDim := d.idxNHeads * d.idxHeadDim
  let iTot := iQDim + d.idxHeadDim
  for m in [:mTokens] do
    let (cs, sn) := ropeCosSin d (startPos + m)
    unless warmOnly do
      cosArr := cosArr.push cs
      sinArr := sinArr.push sn
      cosSinFlat := cosSinFlat ++ cs ++ sn
    for hkv in [:d.numKvHeads] do
      let kRaw := kFlat.extract (m * kvTot + hkv * hd) (m * kvTot + (hkv + 1) * hd)
      let kN := qwen4RmsNormOffset kRaw kNormW hd d.rmsEps
      newKFlat := newKFlat ++ applyHalfSplitRope kN cs sn d.ropeDim
    let ikRaw := iqkFlat.extract (m * iTot + iQDim) (m * iTot + iTot)
    idxTail := idxTail.push (ikRaw ++ cs ++ sn)
    if idxTail.size == d.idxCompress then
      let mut meanK := Array.replicate d.idxHeadDim 0.0
      let invG := 1.0 / Float.ofNat d.idxCompress
      for g in [:d.idxCompress] do
        let tk := idxTail[g]!
        for i in [:d.idxHeadDim] do
          meanK := meanK.set! i (meanK[i]! + tk[i]! * invG)
      let half := d.ropeDim / 2
      let cs0 := idxTail[0]!.extract d.idxHeadDim (d.idxHeadDim + half)
      let sn0 := idxTail[0]!.extract (d.idxHeadDim + half) (d.idxHeadDim + 2 * half)
      let kCompN := qwen4RmsNormOffset meanK iknW d.idxHeadDim d.rmsEps
      idxKComp := idxKComp.push (applyHalfSplitRope kCompN cs0 sn0 d.ropeDim)
      idxTail := #[]
    if capturePrefixes && m + 1 < mTokens then
      idxSnaps := idxSnaps.push (idxTail, idxKComp)

  let kCache := st.kCache ++ floatsToByteArray newKFlat
  let vCache := st.vCache ++ vBa
  let totKv := st.seqLen + mTokens
  let nextSt : QsaLayerState := { seqLen := totKv, kCache, vCache, idxTail, idxKComp }
  let mut qsaPrefixes : Array QsaLayerState := #[]
  if capturePrefixes && mTokens > 1 then
    let kvRowBytes := kvTot * 4
    for m in [:mTokens - 1] do
      let pSeq := st.seqLen + m + 1
      let snap := idxSnaps[m]!
      qsaPrefixes := qsaPrefixes.push {
        seqLen := pSeq
        kCache := kCache.extract 0 (pSeq * kvRowBytes)
        vCache := vCache.extract 0 (pSeq * kvRowBytes)
        idxTail := snap.1
        idxKComp := snap.2 }
  if warmOnly then
    rt.toc start mTokens "qsa" pfx
    return (ByteArray.empty, nextSt, qsaPrefixes)

  let qNormBa ← getSmallBa rt s!"{pfx}.qn"
  let iqnW ← getSmall rt s!"{pfx}.iqn"
  let maxBlocks := max (d.idxBudget / max d.idxCompress 1) 1
  let mut maskBytes := ByteArray.emptyWithCapacity (mTokens * totKv)

  for m in [:mTokens] do
    let curLen := startPos + m + 1
    let fullBlocks := min (curLen / d.idxCompress) idxKComp.size
    if curLen ≤ d.idxBudget || fullBlocks ≤ maxBlocks then
      for p in [:totKv] do
        maskBytes := maskBytes.push (if p < curLen then 1 else 0)
    else
      let cs := cosArr[m]!
      let sn := sinArr[m]!
      let mut iqHeads : Array (Array Float) := Array.mkEmpty d.idxNHeads
      for ih in [:d.idxNHeads] do
        let off := m * iTot + ih * d.idxHeadDim
        let qn := qwen4RmsNormOffset (iqkFlat.extract off (off + d.idxHeadDim)) iqnW d.idxHeadDim d.rmsEps
        iqHeads := iqHeads.push (applyHalfSplitRope qn cs sn d.ropeDim)
      let mut scWork : Array Float := Array.mkEmpty fullBlocks
      for bi in [:fullBlocks] do
        let kc := idxKComp[bi]!
        let mut ssum := 0.0
        for ih in [:d.idxNHeads] do
          let qh := iqHeads[ih]!
          let mut dot := 0.0
          for i in [:d.idxHeadDim] do dot := dot + qh[i]! * kc[i]!
          if dot > 0.0 then ssum := ssum + dot
        scWork := scWork.push ssum
      let chosen := qsaSelectedGroups scWork maxBlocks
      for p in [:totKv] do
        let vis := qsaVisible chosen d.idxCompress curLen p
        maskBytes := maskBytes.push (if vis then 1 else 0)

  let core ← rt.tic
  let attnBa ← qsaAttend mTokens.toUInt32 d.numQHeads.toUInt32 d.numKvHeads.toUInt32
    hd.toUInt32 d.ropeDim.toUInt32 totKv.toUInt32 d.rmsEps
    qgBa qNormBa (floatsToByteArray cosSinFlat) kCache vCache maskBytes
  rt.toc core mTokens "attend" pfx
  let outBa ← runGemmBa rt s!"{pfx}.o" mTokens attnBa
  rt.toc start mTokens "qsa" pfx
  return (outBa, nextSt, qsaPrefixes)

/-- Sparse Top-K MoE + Sigmoid-Gated Shared Expert (`modeling_qwen4_moe.py:664-744`). -/
private def forwardMoe (rt : Qwen4Runtime) (pfx : String) (mTokens : Nat)
    (xBa : ByteArray) : IO ByteArray := do
  let d := rt.dims
  let h := d.hiddenDim
  let si := d.sharedInterm
  let ei := d.moeInterm
  let start ← rt.tic
  let shGBa ← runGemmBa rt s!"{pfx}.sh_g" mTokens xBa
  let shUBa ← runGemmBa rt s!"{pfx}.sh_u" mTokens xBa
  let shMidBa ← hyperOp 4 mTokens.toUInt32 1 si.toUInt32 0.0 shGBa shUBa ByteArray.empty
  let shOutBa ← runGemmBa rt s!"{pfx}.sh_d" mTokens shMidBa
  let shGateBa ← runGemmBa rt s!"{pfx}.sh_w" mTokens xBa
  let rLogitsBa ← runGemmBa rt s!"{pfx}.gate" mTokens xBa
  let some tGu := rt.tensorMap.get? s!"{pfx}.exp_gu"
    | throw (IO.userError s!"Qwen4Runtime: missing `{pfx}.exp_gu`")
  let some tDn := rt.tensorMap.get? s!"{pfx}.exp_dn"
    | throw (IO.userError s!"Qwen4Runtime: missing `{pfx}.exp_dn`")
  let some guBh := lookupBankHandle? rt.bankIds tGu.bankId
    | throw (IO.userError s!"Qwen4Runtime: missing bank {tGu.bankId}")
  let some dnBh := lookupBankHandle? rt.bankIds tDn.bankId
    | throw (IO.userError s!"Qwen4Runtime: missing bank {tDn.bankId}")
  let fmtTag := quantFormatToTag tGu.fmt
  if tGu.fmt != tDn.fmt || tGu.hadBlock != tDn.hadBlock || fmtTag > 3 then
    throw (IO.userError s!"Qwen4Runtime: unsupported expert format mismatch in `{pfx}`")
  let routed ← rt.tic
  let out ← moeRouted guBh tGu.inBankOffset.toUInt64 dnBh tDn.inBankOffset.toUInt64
    fmtTag.toUInt32 tGu.hadBlock.toUInt32 mTokens.toUInt32 h.toUInt32
    d.numExperts.toUInt32 d.topK.toUInt32 ei.toUInt32
    xBa rLogitsBa shOutBa shGateBa rt.expertCdsp
  rt.toc routed mTokens "routed" pfx
  rt.toc start mTokens "moe" pfx
  return out

/-! ## Full 40-Layer Forward Pass, `blk.40` MTP Speculative Decode, & WikiText-2 PPL -/

private def argmaxBatchBa (vocabSize mRows : Nat) (logitsBa : ByteArray) : IO (Array Nat) := do
  let idsBa ← logitsEval mRows.toUInt32 vocabSize.toUInt32 0 logitsBa ByteArray.empty
  return byteArrayToNatsU32 idsBa

/-- Diagnostic only. Append one chunk without retaining a corpus-sized buffer. -/
private def appendTrace (file : System.FilePath) (bytes : ByteArray) : IO Unit :=
  IO.FS.withFile file .append fun h => do
    h.write bytes
    h.flush

private def layerFile (dir : System.FilePath) (layer : Nat) : System.FilePath :=
  let n := toString layer
  dir / ("layer-" ++ String.ofList (List.replicate (3 - n.length) '0') ++ n ++ ".f32")

/-- Advance the backbone and optionally capture causal prefix cache states `1 .. mTokens - 1`
    so `blk.40` MTP partial draft acceptance rolls back in `O(1)` without re-running the backbone. -/
private def forwardBackboneCore (rt : Qwen4Runtime) (tokIds : Array Nat) (cache0 : Qwen4CacheState)
    (engramWorkers : Nat := 8) (traceDir : Option System.FilePath := none)
    (capturePrefixes : Bool := false) :
    IO (ByteArray × Qwen4CacheState × Array Qwen4CacheState) := do
  if tokIds.isEmpty then return (ByteArray.empty, cache0, #[])
  let d := rt.dims
  let mTokens := tokIds.size
  let wantPre := capturePrefixes && mTokens > 1 && mTokens ≤ 8
  let hyperStepBytes := d.hcCount * d.hiddenDim * 4
  let mut hyperBa ← embedTokensBa rt tokIds d.hcCount

  let mut dnArr := cache0.deltaNet
  let mut qsaArr := cache0.qsa
  let mut pleSt := cache0.ple
  let mut prefixDn := if wantPre then Array.replicate (mTokens - 1) cache0.deltaNet else #[]
  let mut prefixQsa := if wantPre then Array.replicate (mTokens - 1) cache0.qsa else #[]
  let mut prefixPle := if wantPre then Array.replicate (mTokens - 1) cache0.ple else #[]
  let startPos := cache0.seqLen

  for l in [:d.numLayers] do
    let layerStart ← rt.tic
    if d.pleLayerIdx? == some l then
      let (h1, p1, pSnaps) ← forwardPle rt l tokIds hyperBa pleSt engramWorkers wantPre
      hyperBa := h1
      pleSt := p1
      if wantPre then prefixPle := pSnaps
    let (attnInBa, attnInjBa) ← forwardHyperConn rt s!"b.{l}.ahc" mTokens hyperBa true
    let attnOutBa ←
      if (rt.tensorMap.get? s!"b.{l}.sa.q").isSome then
        let (o, q1, qSnaps) ← forwardQsa rt s!"b.{l}.sa" startPos mTokens attnInBa qsaArr[l]! false wantPre
        qsaArr := qsaArr.set! l q1
        if wantPre then
          for k in [:mTokens - 1] do
            prefixQsa := prefixQsa.set! k (prefixQsa[k]!.set! l qSnaps[k]!)
        pure o
      else
        let (o, d1, dSnaps) ← forwardDeltaNet rt s!"b.{l}.dn" mTokens attnInBa dnArr[l]! wantPre
        dnArr := dnArr.set! l d1
        if wantPre then
          for k in [:mTokens - 1] do
            prefixDn := prefixDn.set! k (prefixDn[k]!.set! l dSnaps[k]!)
        pure o
    hyperBa ← applyHyperInjectBa d mTokens hyperBa attnOutBa attnInjBa

    let (mlpInBa, mlpInjBa) ← forwardHyperConn rt s!"b.{l}.mhc" mTokens hyperBa true
    let mlpOutBa ← forwardMoe rt s!"b.{l}.moe" mTokens mlpInBa
    hyperBa ← applyHyperInjectBa d mTokens hyperBa mlpOutBa mlpInjBa
    if let some p := rt.profile? then p.finish layerStart mTokens "layer" (toString l)
    if let some dir := traceDir then appendTrace (layerFile dir l) hyperBa

  let lastHyperBa := hyperBa.extract ((mTokens - 1) * hyperStepBytes) (mTokens * hyperStepBytes)
  let nextCache : Qwen4CacheState := {
    seqLen := startPos + mTokens
    deltaNet := dnArr
    qsa := qsaArr
    ple := pleSt
    mtpQsa := cache0.mtpQsa
    lastHyper := lastHyperBa
  }
  let mut prefixes : Array Qwen4CacheState := #[]
  if wantPre then
    for k in [:mTokens - 1] do
      let pLen := k + 1
      prefixes := prefixes.push {
        seqLen := startPos + pLen
        deltaNet := prefixDn[k]!
        qsa := prefixQsa[k]!
        ple := prefixPle[k]!
        mtpQsa := cache0.mtpQsa
        lastHyper := hyperBa.extract (k * hyperStepBytes) (pLen * hyperStepBytes)
      }
  return (hyperBa, nextCache, prefixes)

/-- Advance the backbone and return all hidden streams without projecting logits. -/
private def forwardBackbone (rt : Qwen4Runtime) (tokIds : Array Nat) (cache0 : Qwen4CacheState)
    (engramWorkers : Nat := 8) (traceDir : Option System.FilePath := none) :
    IO (ByteArray × Qwen4CacheState) := do
  let (h, c, _) ← rt.forwardBackboneCore tokIds cache0 engramWorkers traceDir false
  return (h, c)

private def projectLogits (rt : Qwen4Runtime) (count : Nat) (hidden : ByteArray) : IO ByteArray := do
  let (finalBa, _) ← forwardHyperConn rt "hc_mix" count hidden false
  runGemmBa rt "lm_head" count finalBa

/-- Run `tokIds` (`M >= 1` tokens starting at `cache0.seqLen`) through all `numLayers` backbone layers,
    returning `(logitsF32Ba, multiStreamHyperBa [M * hcCount * H * 4 B], updatedCache)`. -/
def forwardBatch (rt : Qwen4Runtime) (tokIds : Array Nat) (cache0 : Qwen4CacheState)
    (computeAllLogits : Bool := true) (engramWorkers : Nat := 8) :
    IO (ByteArray × ByteArray × Qwen4CacheState) := do
  if tokIds.isEmpty then return (ByteArray.empty, ByteArray.empty, cache0)
  let (hidden, nextCache) ← rt.forwardBackbone tokIds cache0 engramWorkers
  let logits ← if computeAllLogits then rt.projectLogits tokIds.size hidden
               else rt.projectLogits 1 nextCache.lastHyper
  return (logits, hidden, nextCache)

/-- Batched MTP QSA cache warmup over `m` pairs `(prevHypersBa [m*hc*H], nextToks[0..m-1])` at `mtpQsa0.seqLen`. -/
private def mtpWarmBatch (rt : Qwen4Runtime) (nextToks : Array Nat) (prevHypersBa : ByteArray)
    (mtpQsa0 : QsaLayerState) : IO QsaLayerState := do
  let d := rt.dims
  let h := d.hiddenDim
  let hyperStepBytes := d.hcCount * h * 4
  let m := min nextToks.size (prevHypersBa.size / max hyperStepBytes 1)
  if m == 0 then return mtpQsa0
  let start ← rt.tic
  let embBa ← embedTokensBa rt (nextToks.extract 0 m) 1
  let nEmbWBa ← getSmallBa rt "mtp.n_emb"
  let nHidWBa ← getSmallBa rt "mtp.n_hid"
  let embNormBa ← hyperOp 0 m.toUInt32 1 h.toUInt32 d.rmsEps embBa nEmbWBa ByteArray.empty
  let hidSliceBa := prevHypersBa.extract 0 (m * hyperStepBytes)
  let hidNormBa ← hyperOp 0 m.toUInt32 d.hcCount.toUInt32 h.toUInt32 d.rmsEps hidSliceBa nHidWBa ByteArray.empty
  let embProjBa ← runGemmBa rt "mtp.fc_emb" m embNormBa
  let hidProjBa ← runGemmBa rt "mtp.fc_hid" (m * d.hcCount) hidNormBa
  let hyperBa ← hyperOp 5 m.toUInt32 d.hcCount.toUInt32 h.toUInt32 0.0 hidProjBa embProjBa ByteArray.empty
  let (attnInBa, _) ← forwardHyperConn rt "mtp.l.ahc" m hyperBa false
  let (_, mtpQsa1, _) ← forwardQsa rt "mtp.l.sa" mtpQsa0.seqLen m attnInBa mtpQsa0 (warmOnly := true)
  rt.toc start m "mtp_warm"
  return mtpQsa1

/-- One `blk.40` MTP (`mtp.*`) draft step (`mtp.go:75-100`). -/
def mtpDraftOne (rt : Qwen4Runtime) (pos curTok : Nat) (prevHyperBa : ByteArray)
    (mtpQsa0 : QsaLayerState) : IO (Nat × ByteArray × QsaLayerState) := do
  let d := rt.dims
  let h := d.hiddenDim
  let start ← rt.tic
  let embBa ← embedTokensBa rt #[curTok] 1
  let nEmbWBa ← getSmallBa rt "mtp.n_emb"
  let nHidWBa ← getSmallBa rt "mtp.n_hid"
  let embNormBa ← hyperOp 0 1 1 h.toUInt32 d.rmsEps embBa nEmbWBa ByteArray.empty
  let embProjBa ← runGemmBa rt "mtp.fc_emb" 1 embNormBa
  let hidNormBa ← hyperOp 0 1 d.hcCount.toUInt32 h.toUInt32 d.rmsEps prevHyperBa nHidWBa ByteArray.empty
  let hidProjBa ← runGemmBa rt "mtp.fc_hid" d.hcCount hidNormBa
  let mut hyperBa ← hyperOp 5 1 d.hcCount.toUInt32 h.toUInt32 0.0 hidProjBa embProjBa ByteArray.empty
  let (attnInBa, attnInjBa) ← forwardHyperConn rt "mtp.l.ahc" 1 hyperBa true
  let (attnOutBa, mtpQsa1, _) ← forwardQsa rt "mtp.l.sa" pos 1 attnInBa mtpQsa0
  hyperBa ← applyHyperInjectBa d 1 hyperBa attnOutBa attnInjBa
  let (mlpInBa, mlpInjBa) ← forwardHyperConn rt "mtp.l.mhc" 1 hyperBa true
  let mlpOutBa ← forwardMoe rt "mtp.l.moe" 1 mlpInBa
  hyperBa ← applyHyperInjectBa d 1 hyperBa mlpOutBa mlpInjBa
  let (sampleBa, _) ← forwardHyperConn rt "mtp.mix" 1 hyperBa false
  let logitsBa ← runGemmBa rt "lm_head" 1 sampleBa
  let bestIds ← argmaxBatchBa d.vocabSize 1 logitsBa
  rt.toc start 1 "mtp_draft"
  return (bestIds[0]!, hyperBa, mtpQsa1)

/-- Telemetry receipt for one `generateTokens` call. -/
structure RuntimeGenStats where
  promptTokens   : Nat
  emittedTokens  : Nat
  prefillMs      : Nat
  decodeMs       : Nat
  mtpSteps       : Nat
  mtpAccepted    : Nat
  /-- Completed draft predictions, excluding the anchor and cache warmup. -/
  mtpDrafted     : Nat := 0
  deriving Repr, Inhabited

/-- The first output comes from prefill. A sub-millisecond interval has no measurable rate. -/
def decodeRateTenths (emitted elapsedMs : Nat) : Nat :=
  if elapsedMs == 0 then 0 else (emitted - 1) * 10000 / elapsedMs

/-- Prefill `promptIds` in `prefillChunk` batches, then decode up to `maxNewTokens` using
    lossless `blk.40` MTP speculative tree verification (`mtpWidth = 1..8`). -/
def generateTokens (rt : Qwen4Runtime) (promptIds : Array UInt32) (maxNewTokens : Nat)
    (mtpWidth : Nat := 1) (tok? : Option Qwen4Tokenizer := none) (prefillChunk : Nat := 64)
    (engramWorkers : Nat := 8) (publishTelemetry : Bool := false) :
    IO (List Nat × RuntimeGenStats) := do
  rt.trimExpertCaches
  let d := rt.dims
  let rt := rt.profilePhase "prefill"
  let pIds : Array Nat := if promptIds.isEmpty then #[d.eosTokenId] else promptIds.map (·.toNat)
  let isStop (id : Nat) : Bool :=
    match tok? with
    | some t => isQwen4StopToken t id.toUInt32
    | none => id == qwen4ImEndId.toNat || id == qwen4EndOfTextId.toNat
  let prevTelem ← if publishTelemetry then readLiveTelemetry else pure {}
  if publishTelemetry then
    telemetrySet 1 0 prevTelem.tokensGenerated.toUInt32
  let t0 ← IO.monoMsNow
  let mut cache := Qwen4CacheState.empty d
  let mut pos := 0
  let mut carryHyper? : Option ByteArray := none
  let hyperStepBytes := d.hcCount * d.hiddenDim * 4
  let stepSz := max prefillChunk 1
  while pos < pIds.size do
    let stop := min pIds.size (pos + stepSz)
    let chunk := pIds.extract pos stop
    let (hypAllBa, c1) ← rt.forwardBackbone chunk cache engramWorkers
    let mut mqNext := c1.mtpQsa
    if rt.hasMtp && mtpWidth > 1 then
      let mut warmToks : Array Nat := #[]
      let mut warmHypsBa : ByteArray := ByteArray.empty
      if let some prevH := carryHyper? then
        warmToks := warmToks.push chunk[0]!
        warmHypsBa := warmHypsBa ++ prevH
      if chunk.size >= 2 then
        for k in [:chunk.size - 1] do
          warmToks := warmToks.push chunk[k + 1]!
          warmHypsBa := warmHypsBa ++ hypAllBa.extract (k * hyperStepBytes) ((k + 1) * hyperStepBytes)
      if !warmToks.isEmpty then
        mqNext ← rt.mtpWarmBatch warmToks warmHypsBa mqNext
      carryHyper? := some (hypAllBa.extract ((chunk.size - 1) * hyperStepBytes) (chunk.size * hyperStepBytes))
    cache := { c1 with mtpQsa := mqNext }
    pos := stop
  -- Only the final prompt position supplies the first output. Charge it to prefill.
  let lastLogitsBa ← if maxNewTokens == 0 then pure ByteArray.empty
                     else rt.projectLogits 1 cache.lastHyper
  let t1 ← IO.monoMsNow

  if maxNewTokens == 0 then
    if publishTelemetry then
      telemetrySet 0 0 prevTelem.tokensGenerated.toUInt32
    return ([], { promptTokens := pIds.size, emittedTokens := 0, prefillMs := t1 - t0,
                  decodeMs := 0, mtpSteps := 0, mtpAccepted := 0 })

  if publishTelemetry then
    telemetrySet 2 0 prevTelem.tokensGenerated.toUInt32

  let rt := rt.profilePhase "decode"
  let firstIds ← argmaxBatchBa d.vocabSize 1 lastLogitsBa
  let firstTok := firstIds[0]!
  if isStop firstTok then
    let t2 ← IO.monoMsNow
    if publishTelemetry then
      telemetrySet 0 0 prevTelem.tokensGenerated.toUInt32
    return ([], { promptTokens := pIds.size, emittedTokens := 0, prefillMs := t1 - t0,
                  decodeMs := t2 - t1, mtpSteps := 0, mtpAccepted := 0 })

  let baseGen := prevTelem.tokensGenerated
  let mut emitted : Array Nat := #[firstTok]
  let mut curAnchor := firstTok
  let mut steps := 0
  let mut acceptedExtra := 0
  let mut drafted := 0
  let effWidth := if rt.hasMtp then (max 1 (min mtpWidth mtpMaxTreeNodes)) else 1

  while emitted.size < maxNewTokens do
    steps := steps + 1
    let rem := maxNewTokens - emitted.size
    let w := min effWidth (rem + 1)
    if w ≤ 1 then
      let prevH := cache.lastHyper
      let (lgBa, _, c1) ← rt.forwardBatch #[curAnchor] cache (computeAllLogits := false) engramWorkers
      let mq1 ← if rt.hasMtp && effWidth > 1 then rt.mtpWarmBatch #[curAnchor] prevH c1.mtpQsa else pure c1.mtpQsa
      cache := { c1 with mtpQsa := mq1 }
      let nxtIds ← argmaxBatchBa d.vocabSize 1 lgBa
      let nxt := nxtIds[0]!
      if isStop nxt then break
      emitted := emitted.push nxt
      curAnchor := nxt
    else
      -- Invariant entering every MTP step: `cache.mtpQsa.seqLen == cache.seqLen - 1`, with exact `idxTail` intact.
      let mut draftChain : Array Nat := #[curAnchor]
      let mut mHyp := cache.lastHyper
      let mut mQsa := cache.mtpQsa
      let mut mQsaFirstSnap := cache.mtpQsa
      let mut dTok := curAnchor
      for k in [:w - 1] do
        let (pred, hNext, qNext) ← rt.mtpDraftOne mQsa.seqLen dTok mHyp mQsa
        drafted := drafted + 1
        if k == 0 then mQsaFirstSnap := qNext
        draftChain := draftChain.push pred
        mHyp := hNext
        mQsa := qNext
        dTok := pred
      let savedCache := cache
      let verifyStart ← rt.tic
      let (hypAll, cFull, cPrefixes) ← rt.forwardBackboneCore draftChain cache engramWorkers none (capturePrefixes := true)
      let lgAllBa ← rt.projectLogits w hypAll
      let targetPredsArr ← argmaxBatchBa d.vocabSize w lgAllBa
      let targetPreds := targetPredsArr.toList
      let tree : MtpTreeSpec :=
        { nodes := w, parentIdx := List.range w |>.map fun i => if i == 0 then 0 else i - 1 }
      let stepEmitted : List Nat := match verifyMtpDraft tree draftChain.toList targetPreds with
        | some r => r.emittedTokens
        | none => [targetPreds.headD d.eosTokenId]
      rt.toc verifyStart w "mtp_verify"
      let nAcc := stepEmitted.length
      acceptedExtra := acceptedExtra + (nAcc - 1)

      -- `mQsaFirstSnap` already consumed `(savedCache.lastHyper, draftChain[0])` (`seqLen == savedCache.seqLen`).
      -- For `nAcc > 1`, warm the remaining `nAcc - 1` accepted tokens with their true target hidden states!
      if nAcc == w then
        let mQsaFull ← rt.mtpWarmBatch (draftChain.extract 1 w) (hypAll.extract 0 ((w - 1) * hyperStepBytes)) mQsaFirstSnap
        cache := { cFull with mtpQsa := mQsaFull }
      else
        let rollbackStart ← rt.tic
        let (hypRolled, cRolled) ←
          if 0 < nAcc && nAcc - 1 < cPrefixes.size then
            pure (hypAll.extract 0 (nAcc * hyperStepBytes), cPrefixes[nAcc - 1]!)
          else
            rt.forwardBackbone (draftChain.extract 0 nAcc) savedCache engramWorkers
        let mQsaRolled ←
          if nAcc ≤ 1 then pure mQsaFirstSnap
          else rt.mtpWarmBatch (draftChain.extract 1 nAcc) (hypRolled.extract 0 ((nAcc - 1) * hyperStepBytes)) mQsaFirstSnap
        cache := { cRolled with mtpQsa := mQsaRolled }
        rt.toc rollbackStart nAcc "mtp_rollback"

      let mut hitStop := false
      for tok in stepEmitted do
        if !hitStop && emitted.size < maxNewTokens then
          if isStop tok then
            hitStop := true
          else
            emitted := emitted.push tok
            curAnchor := tok
      if hitStop then break

    if publishTelemetry then
      let nowMs ← IO.monoMsNow
      let tenths := decodeRateTenths emitted.size (nowMs - t1)
      telemetrySet 2 tenths.toUInt32 (baseGen + emitted.size).toUInt32

  let t2 ← IO.monoMsNow
  if publishTelemetry then
    let tenths := decodeRateTenths emitted.size (t2 - t1)
    telemetrySet 0 tenths.toUInt32 (baseGen + emitted.size).toUInt32
  return (emitted.toList, {
    promptTokens  := pIds.size
    emittedTokens := emitted.size
    prefillMs     := t1 - t0
    decodeMs      := t2 - t1
    mtpSteps      := steps
    mtpAccepted   := acceptedExtra
    mtpDrafted    := drafted })

private def checkedPpl (nllSum : Float) (count : Nat) : IO Float := do
  if count == 0 then throw (IO.userError "evalPerplexity scored no tokens")
  let ppl := Float.exp (nllSum / Float.ofNat count)
  if !ppl.isFinite || ppl < 1.0 then throw (IO.userError "evalPerplexity invalid perplexity")
  return ppl

/-- Exact teacher-forced cross-entropy perplexity `exp(-1/N ∑ log P(tok_{t+1} | tok_{≤t}))`.
    When `tokenIds.size >= win` and `win >= 64`, evaluates standard `llama-perplexity` non-overlapping
    `win`-token windows, prefilling the first `win / 2` context tokens without projecting logits and
    scoring second-half predictions `pos ∈ [win / 2, win - 2]` so every scored token has `>= win / 2`
    left context. For shorter sequences, scores all `tokenIds.size - 1` next-token transitions. -/
def evalPerplexity (rt : Qwen4Runtime) (tokenIds : Array Nat) (chunkSz : Nat := 64)
    (contextWindow : Nat := 512) (traceDir : Option System.FilePath := none) : IO Float := do
  let rt := rt.profilePhase "ppl"
  rt.trimExpertCaches
  if tokenIds.size < 2 then
    throw (IO.userError "evalPerplexity requires at least 2 tokens")
  let d := rt.dims
  if tokenIds.any (· ≥ d.vocabSize) then
    throw (IO.userError "evalPerplexity token outside vocabulary")
  let win := max contextWindow 2
  let step := max chunkSz 1
  if let some dir := traceDir then
    if win < 64 || tokenIds.size % win != 0 || tokenIds.size > 2^32 then
      throw (IO.userError "PPL trace requires complete windows of at least 64 tokens and UInt32 positions")
    IO.FS.createDir dir
    appendTrace (dir / "tokens.u32") (u32ArrayToByteArray (tokenIds.map Nat.toUInt32))
  if tokenIds.size ≥ win && win ≥ 64 then
    let nChunks := tokenIds.size / win
    let first := win / 2
    let nPred := win - 1
    let mut nllSum : Float := 0.0
    let mut scoredCount : Nat := 0
    for ci in [:nChunks] do
      let base := ci * win
      let mut cache := Qwen4CacheState.empty d
      let mut pos := 0
      while pos < first do
        let stop := min first (pos + step)
        let warm := tokenIds.extract (base + pos) (base + stop)
        let (_, c1) ← rt.forwardBackbone warm cache (traceDir := traceDir)
        cache := c1
        pos := stop
      while pos < nPred do
        let stop := min nPred (pos + step)
        let chunk := tokenIds.extract (base + pos) (base + stop)
        let targets := (tokenIds.extract (base + pos + 1) (base + stop + 1)).map (·.toUInt32)
        let (hidden, c1) ← rt.forwardBackbone chunk cache (traceDir := traceDir)
        let lgBa ← rt.projectLogits chunk.size hidden
        let targetBytes := u32ArrayToByteArray targets
        let mode : UInt32 := if traceDir.isSome then 2 else 1
        let nllBa ← logitsEval chunk.size.toUInt32 d.vocabSize.toUInt32 mode lgBa targetBytes
        if let some dir := traceDir then
          let offsets := (Array.range chunk.size).map fun i => (base + pos + i + 1).toUInt32
          appendTrace (dir / "targets.u32") (u32ArrayToByteArray offsets)
          appendTrace (dir / "scored_ids.u32") targetBytes
          appendTrace (dir / "nll.f64") (nllBa.extract 8 nllBa.size)
          appendTrace (dir / "logits.f32") lgBa
        cache := c1
        nllSum := nllSum + readF64LE nllBa
        scoredCount := scoredCount + chunk.size
        pos := stop
      if nChunks ≥ 2 then
        let curPpl ← checkedPpl nllSum scoredCount
        IO.eprintln s!"[evalPerplexity] [{ci + 1}/{nChunks}] scored={scoredCount} ppl={curPpl}"
    let result ← checkedPpl nllSum scoredCount
    if let some dir := traceDir then
      appendTrace (dir / "complete") s!"{scoredCount}\n".toUTF8
    return result
  else
    let totalPred := tokenIds.size - 1
    let mut nllSum : Float := 0.0
    let mut scoredCount : Nat := 0
    let mut winStart := 0
    while winStart < totalPred do
      let winEnd := min tokenIds.size (winStart + win)
      if winEnd - winStart ≥ 2 then
        let mut cache := Qwen4CacheState.empty d
        let nLocal := winEnd - winStart - 1
        let mut pos := 0
        while pos < nLocal do
          let stop := min nLocal (pos + step)
          let chunk := tokenIds.extract (winStart + pos) (winStart + stop)
          let targets := (tokenIds.extract (winStart + pos + 1) (winStart + stop + 1)).map (·.toUInt32)
          let (lgBa, _, c1) ← rt.forwardBatch chunk cache (computeAllLogits := true)
          cache := c1
          let nllBa ← logitsEval chunk.size.toUInt32 d.vocabSize.toUInt32 1 lgBa (u32ArrayToByteArray targets)
          nllSum := nllSum + readF64LE nllBa
          scoredCount := scoredCount + chunk.size
          pos := stop
      winStart := winStart + win - 1
    checkedPpl nllSum scoredCount

/-! ## Live 11-Run `receipts.json` Auto-Tuning Sweep (`TuneCampaign`) -/

/-- Observations from a single host. Event counters are monotonic totals since boot. -/
structure TuneSample where
  adspSsr : Nat
  lmkdKills : Nat
  cachedKiB : Nat
  highWaterMiB : Nat
  tempC : Nat

private def procKiB (path key : String) : IO Nat := do
  for line in (← IO.FS.readFile path).splitOn "\n" do
    if line.startsWith key then
      let fields := ((line.drop key.length).trimAscii.toString.splitOn " ").filter (· != "")
      if let [value, "kB"] := fields then
        if let some n := value.toNat? then return n
  throw (IO.userError s!"missing or malformed {key} in {path}")

private def readCounter (key : String) : IO Nat := do
  let some path ← IO.getEnv key | throw (IO.userError s!"--tune-out requires {key} counter path")
  let some n := parseStrictNat? (← IO.FS.readFile path)
    | throw (IO.userError s!"invalid {key} counter at {path}")
  return n

/-- Fail closed on missing telemetry. A device-specific collector must expose the
    two cumulative Android event counters and the peak temperature in millidegrees. -/
def readTuneSample : IO TuneSample := do
  let ssr ← readCounter "LINFER_ADSP_SSR_COUNT"
  let kills ← readCounter "LINFER_LMKD_KILL_COUNT"
  let peak ← readCounter "LINFER_PEAK_TEMP_MC"
  if peak == 0 then throw (IO.userError "missing peak temperature")
  let cached ← procKiB "/proc/meminfo" "Cached:"
  let rss ← procKiB "/proc/self/status" "VmHWM:"
  return ⟨ssr, kills, cached, (rss + 1023) / 1024, (peak + 999) / 1000⟩

/-- Execute all 11 `(mtpWidth, chunkTokens, engramPrefetchDepth)` configurations (`runId = 0..10`)
    against `rt` (`decodeCount` tokens per run) and return a `TuneCampaign` satisfying `TuneCampaign.valid`. -/
def runLiveTuneCampaign (rt : Qwen4Runtime) (promptIds : Array UInt32) (decodeCount : Nat := 16)
    (limits : TuneGateLimits := { maxRssMiB := 14336, maxTempC := 90 })
    (sample : IO TuneSample := readTuneSample) : IO TuneCampaign := do
  let configs : List (Nat × Nat × Nat) :=
    [ (1, 16, 1), (1, 64, 2), (2, 16, 2), (2, 32, 2), (2, 64, 4),
      (4, 16, 2), (4, 32, 3), (4, 64, 4), (6, 32, 3), (8, 32, 4), (8, 64, 4) ]
  let mut runs : List TuneRunReceipt := []
  let mut rid := 0
  for (w, ch, dep) in configs do
    let before ← sample
    let (emitted, stats) ← rt.generateTokens promptIds (max decodeCount 2) w none ch dep false
    let after ← sample
    if after.adspSsr < before.adspSsr || after.lmkdKills < before.lmkdKills then
      throw (IO.userError s!"tuning counters reset during run {rid}")
    -- The first token comes from prefill. Never round a stalled run up to 1 tok/s.
    let tps := decodeRateTenths emitted.length stats.decodeMs / 10
    IO.eprintln s!"[tune] run={rid} width={w} prompt={stats.promptTokens} prefill_ms={stats.prefillMs} decoded={emitted.length - 1} decode_ms={stats.decodeMs} mtp_steps={stats.mtpSteps} mtp_accepted={stats.mtpAccepted}"
    runs := runs ++ [{
      runId := rid
      mtpWidth := w
      chunkTokens := ch
      engramPrefetchDepth := dep
      adspSsrCount := after.adspSsr - before.adspSsr
      lmkdKillCount := after.lmkdKills - before.lmkdKills
      pageCacheDeltaKb := after.cachedKiB - before.cachedKiB
      peakRssMiB := max before.highWaterMiB after.highWaterMiB
      peakTempC := max before.tempC after.tempC
      effectiveTokPerSec := tps
      measurements := some {
        promptTokens := stats.promptTokens
        prefillMs := stats.prefillMs
        decodedTokens := emitted.length - 1
        decodeMs := stats.decodeMs
        mtpSteps := stats.mtpSteps
        mtpAccepted := stats.mtpAccepted
        cachedBeforeKiB := before.cachedKiB
        cachedAfterKiB := after.cachedKiB
      }
    }]
    rid := rid + 1
  return { limits := limits, runs := runs }

end Qwen4Runtime
end LeanInfer.Host
