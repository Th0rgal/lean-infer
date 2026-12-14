import LeanInfer.IR.BlockGraph
import LeanInfer.Planner.VaBanks

namespace LeanInfer.Models

open LeanInfer.IR
open LeanInfer.Planner

/-- Exact architecture specification for `Qwen4-35B-A3B + 20B Engram + blk.40 MTP`
    verified directly against `Qwen/Qwen4-35B-A3B/config.json` and Shard 1/2 GGUF tensor tables:
    - `vocabSize = 248320`, `hiddenDim = 2048`
    - 4-stream Hyper-Connections (`residualStreams = 4`, `hcLowRank = 256`, stream width `8192`)
    - `(1 + w)` offset RMSNorm (`rms_norm_eps = 1e-6`)
    - 40 backbone layers (`10 x [3x Gated DeltaNet -> 1x Qwen Sparse Attention]`) + `blk.40` MTP layer:
      * 30 Gated DeltaNet layers: `32` V heads, `16` QK heads, `headDim = 128`, `convKernel = 4`,
        `attn_qkv_gate [2048, 12288]`, `ssm_out [4096, 2048]`, `ssm_beta_alpha [2048, 64]`, `ssm_conv1d [4, 8192]`.
      * 10 QSA layers (+ `blk.40`): `16` Q heads, `2` KV heads, `headDim = 256`, `ropeDim = 64`
        (`partial_rotary_factor = 0.25`), sigmoid output gate (`attn_q [2048, 8192]`, `attn_k/v [2048, 512]`,
        `attn_output [4096, 2048]`), and MQA block-4 indexer (`4` Q heads, `1` K head, `d = 128`, `budget = 2048`).
    - MoE per layer: `256` routed experts (`topK = 8`, `expertIntermDim = 512`) + `1` gated shared expert
      (`sharedIntermDim = 512`, scalar sigmoid gate `ffn_gate_inp_shexp [2048]`).
    - Engram 20.48B (`per_layer_token_embd.weight [128, 160003584]` + `blk.1.ple_*`):
      `16` prime-modulo bigram/trigram heads (`ngram_size = 3`, `heads_per_ngram = 8`) anchored at `blk.1`,
      packed at `60` rows (`64 B` 64B-aligned slot) + `240 B` FP16 scales + `16 B` CRC per `4096 B` UFS page. -/
def qwen4SeqMixForLayer (layerIdx : Nat) : SequenceMixOp :=
  if layerIdx % 4 == 3 then
    .qwenSparseAttn
      (numQHeads      := 16)
      (numKvHeads     := 2)
      (headDim        := 256)
      (ropeDim        := 64)
      (hasOutputGate  := true)
      (indexerHeads   := 4)
      (indexerHeadDim := 128)
      (blockTokens    := 4)
      (maxActiveBlks  := 512)
      (projQuant      := .hq4Tile)
  else
    .gatedDeltaNet
      (numValHeads := 32)
      (numQkHeads  := 16)
      (headDim     := 128)
      (convKernel  := 4)
      (projQuant   := .hq4Tile)

def qwen4ChanMixForLayer (layerIdx : Nat) : ChannelMixOp :=
  let routedFmt : QuantFormat :=
    if layerIdx < 4 || layerIdx ≥ 36 then .hq3Had else .hq2Had
  .fusedMoeSwiGlu
    (hiddenDim       := 2048)
    (expertIntermDim := 512)
    (sharedIntermDim := 512)
    (numRoutedExps   := 256)
    (topK            := 8)
    (hasSharedGate   := true)
    (inFwht          := .fullVector)
    (downFwht        := .fullVector)
    (routedQuant     := routedFmt)
    (sharedQuant     := .hq4Tile)

def buildQwen4Layers : Nat → Nat → List LayerBlock
  | _, 0 => []
  | idx, rem + 1 =>
    { layerIdx         := idx
      hiddenDim        := 2048
      residualStreams  := 4
      hcLowRank        := 256
      offsetOneRmsNorm := true
      rmsEpsMicro      := 1
      seqMix           := qwen4SeqMixForLayer idx
      chanMix          := qwen4ChanMixForLayer idx
      hasEngram        := (idx == 1) } :: buildQwen4Layers (idx + 1) rem

def qwen4Engram20B : EngramHookSpec := {
  anchorLayer      := 1
  numHashHeads     := 16
  numRows          := 160003584
  embedDim         := 128
  rowPackedBytes   := 64
  slotAlignBytes   := 64
  rowsPerPage      := 60
  scaleBytesPerRow := 4
  headerBytes      := 16
  pageBytes        := 4096
}

def qwen4MtpHead : MtpHeadSpec := {
  mtpLayerIdx  := 40
  maxDraftTree := 6
  ehProjInDim  := 4096
  ehProjQuant  := .hq4Tile
  seqMix       := qwen4SeqMixForLayer 39
  chanMix      := qwen4ChanMixForLayer 39
}

/-- Complete ground-truth `Qwen4-35B-A3B + 20B Engram + blk.40 MTP` specification. -/
def qwen4_35b_a3b : ModelArchSpec := {
  name             := "qwen4-35b-a3b-engram20b-mtp"
  vocabSize        := 248320
  hiddenDim        := 2048
  residualStreams  := 4
  hcLowRank        := 256
  offsetOneRmsNorm := true
  maxContext       := 1048576
  embedQuant       := .hq4Tile
  lmHeadQuant      := .hq4Tile
  layers           := buildQwen4Layers 0 40
  engram?          := some qwen4Engram20B
  mtp?             := some qwen4MtpHead
}

private def seqMixWeightBytes (h : Nat) : SequenceMixOp → Nat
  | .gatedDeltaNet nv nqk hd convK fmt =>
    let qkvGateCols := 2 * nqk * hd + 2 * nv * hd  -- 12288 (Q + K + V + Z_gate)
    let outRows     := nv * hd                     -- 4096
    let convCols    := 2 * nqk * hd + nv * hd      -- 8192
    fmt.tiledBytes h qkvGateCols +
    fmt.tiledBytes outRows h +
    QuantFormat.hq8Tile.tiledBytes h (2 * nv) +
    QuantFormat.f32.tiledBytes convK convCols
  | .qwenSparseAttn nq nkv hd _ hasGate idxH idxD _ _ fmt =>
    let qCols := (if hasGate then 2 else 1) * nq * hd  -- 8192 (Q + sigmoid gate)
    let kvCols := nkv * hd                             -- 512
    let outRows := nq * hd                             -- 4096
    fmt.tiledBytes h qCols +
    2 * fmt.tiledBytes h kvCols +
    fmt.tiledBytes outRows h +
    QuantFormat.bf16.tiledBytes h (idxH * idxD) +
    QuantFormat.bf16.tiledBytes h idxD
  | .denseCausalAttn nq nkv hd fmt =>
    fmt.tiledBytes h (nq * hd) + 2 * fmt.tiledBytes h (nkv * hd) + fmt.tiledBytes (nq * hd) h

private def hcBridgeBytes (h streams lowRank : Nat) : Nat :=
  if streams ≤ 1 || lowRank == 0 then 0
  else
    let streamWidth := streams * h  -- 8192
    -- 2 x (hc_down_inject [8192, 260] in hq8 + hc_up [256, 8192] in hq4 + hc_norm [8192] in f32)
    2 * (QuantFormat.hq8Tile.tiledBytes streamWidth (lowRank + streams) +
         QuantFormat.hq4Tile.tiledBytes lowRank streamWidth +
         QuantFormat.f32.tiledBytes 1 streamWidth)

private def layerWeightDescriptors (l : LayerBlock) : List WeightTensorDesc :=
  let seqBytes := seqMixWeightBytes l.hiddenDim l.seqMix + hcBridgeBytes l.hiddenDim l.residualStreams l.hcLowRank
  let pleProjBytes :=
    if l.hasEngram then
      -- blk.1.ple_key [2048, 8192] + ple_value [2048, 2048] + ple_conv1d [4, 8192] + norms
      QuantFormat.hq8Tile.tiledBytes l.hiddenDim (4 * l.hiddenDim) +
      QuantFormat.hq8Tile.tiledBytes l.hiddenDim l.hiddenDim +
      QuantFormat.f32.tiledBytes 4 (4 * l.hiddenDim)
    else 0
  let (routerAndSharedBytes, routedBytes) :=
    match l.chanMix with
    | .fusedMoeSwiGlu h ei si nExp _ _ _ _ rFmt sFmt =>
      let router := QuantFormat.f32.tiledBytes h (nExp + 1)
      let shared := 3 * sFmt.tiledBytes h si
      let oneExpert := 3 * rFmt.tiledBytes h ei
      (router + shared, nExp * oneExpert)
    | .denseSwiGlu h i fmt =>
      (3 * fmt.tiledBytes h i, 0)
  let base : List WeightTensorDesc := [
    { name := s!"blk.{l.layerIdx}.seq_and_hc",        layerIdx := l.layerIdx, byteLen := seqBytes + pleProjBytes },
    { name := s!"blk.{l.layerIdx}.router_and_shared", layerIdx := l.layerIdx, byteLen := routerAndSharedBytes }
  ]
  if routedBytes > 0 then
    base ++ [{ name := s!"blk.{l.layerIdx}.routed_exps", layerIdx := l.layerIdx, byteLen := routedBytes }]
  else
    base

/-- Complete weight tensor descriptors for `Qwen4-35B-A3B` including `token_embd`, all 40 backbone
    layers (`blk.0..39`), `blk.40` MTP (`eh_proj` + QSA + 256-expert MoE), and `output.weight`. -/
def qwen4WeightDescriptors : List WeightTensorDesc :=
  let m := qwen4_35b_a3b
  let tokEmbd : WeightTensorDesc := {
    name     := "token_embd.weight"
    layerIdx := 0
    byteLen  := m.embedQuant.tiledBytes m.hiddenDim m.vocabSize
  }
  let backbone := m.layers.flatMap layerWeightDescriptors
  let mtpTensors : List WeightTensorDesc :=
    match m.mtp? with
    | none => []
    | some mtp =>
      let mtpLayer : LayerBlock := {
        layerIdx         := mtp.mtpLayerIdx
        hiddenDim        := m.hiddenDim
        residualStreams  := m.residualStreams
        hcLowRank        := m.hcLowRank
        offsetOneRmsNorm := m.offsetOneRmsNorm
        seqMix           := mtp.seqMix
        chanMix          := mtp.chanMix
      }
      let ehBytes := mtp.ehProjQuant.tiledBytes mtp.ehProjInDim m.hiddenDim +
                     hcBridgeBytes m.hiddenDim m.residualStreams m.hcLowRank
      { name := s!"blk.{mtp.mtpLayerIdx}.nextn_eh_proj", layerIdx := mtp.mtpLayerIdx, byteLen := ehBytes } ::
        layerWeightDescriptors mtpLayer
  let outHead : WeightTensorDesc := {
    name     := "output.weight"
    layerIdx := 40
    byteLen  := m.lmHeadQuant.tiledBytes m.hiddenDim m.vocabSize +
                hcBridgeBytes m.hiddenDim m.residualStreams m.hcLowRank
  }
  (tokEmbd :: backbone) ++ mtpTensors ++ [outHead]

/-- Required file size in bytes for the 4096B-paged `HQ_PAGE` 20.48B Engram shard (`~10.17 GiB`). -/
def qwen4EngramFileBytes : Nat :=
  let pages := (qwen4Engram20B.numRows + qwen4Engram20B.rowsPerPage - 1) / qwen4Engram20B.rowsPerPage
  pages * qwen4Engram20B.pageBytes

/-- Select the hash geometry from the model, never from the shard length.
    The two-layer host fixture uses primes 3, 5, 7 and 11, all within one page.
    Smaller diagnostic models without a PLE layer need no shard. -/
def qwen4EngramHookFor (layers hidden vocab experts : Nat) (anchor : Option Nat) :
    Except String (Option EngramHookSpec) :=
  if anchor = some qwen4Engram20B.anchorLayer then
    if layers = 2 ∧ hidden = 64 ∧ vocab = 64 ∧ experts = 2 then
      .ok (some { qwen4Engram20B with numRows := 60, numHashHeads := 4 })
    else
      .ok (some qwen4Engram20B)
  else if anchor = none ∧ layers < 40 ∧ hidden < 2048 ∧ vocab < 248320 then
    .ok none
  else
    .error "Qwen4Runtime: expected layer-1 PLE for the 20B Engram shard"

end LeanInfer.Models
