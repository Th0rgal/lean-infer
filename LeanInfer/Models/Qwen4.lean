import LeanInfer.IR.BlockGraph
import LeanInfer.Planner.VaBanks

namespace LeanInfer.Models

open LeanInfer.IR
open LeanInfer.Planner

/-- Declarative architecture plugin for `Qwen4-35B-A3B + 20B Engram + blk.40 MTP`:
    - 40 decoder layers repeating `10 x [3x Gated DeltaNet -> 1x Qwen Sparse Attention (QSA)]`
    - Hidden dimension `d = 2048` (power-of-two, enabling fast `< 3 us` 11-stage HVX Walsh-Hadamard rotation)
    - 256 routed experts (`topK = 8`) + 1 shared expert per MoE block
    - 20.5B Engram n-gram lookup anchored at decoder layer 2 (`3` rows per `4096`-byte UFS flash page)
    - Built-in `blk.40` Multi-Token Prediction (MTP) speculative draft-tree head (`M <= 8`). -/
def qwen4SeqMixForLayer (layerIdx : Nat) : SequenceMixOp :=
  if layerIdx % 4 == 3 then
    -- Layers 3, 7, 11, ..., 39 (10 layers): Qwen Sparse Attention (block-4, up to 512 active blocks = 2,048 tokens)
    .qwenSparseAttn
      (numQHeads     := 16)
      (numKvHeads    := 4)
      (headDim       := 128)
      (blockTokens   := 4)
      (maxActiveBlks := 512)
      (projQuant     := .hq4Tile)
  else
    -- 30 layers: Gated DeltaNet (32 V heads, 16 QK heads, headDim = 128 -> 1 MiB FP16 recurrent state)
    .gatedDeltaNet
      (numValHeads := 32)
      (numQkHeads  := 16)
      (headDim     := 128)
      (convKernel  := 4)
      (projQuant   := .hq4Tile)

/-- Outer sensitivity layers (`0..3` and `36..39`) receive `hq3Had` (3-bit Hadamard bit-planes),
    while interior layers (`4..35`) use `hq2Had` (2-bit Hadamard bit-planes) for clean-slate Pareto accuracy/bandwidth. -/
def qwen4ChanMixForLayer (layerIdx : Nat) : ChannelMixOp :=
  let routedFmt : QuantFormat :=
    if layerIdx < 4 || layerIdx ≥ 36 then .hq3Had else .hq2Had
  .fusedMoeSwiGlu
    (hiddenDim       := 2048)
    (expertIntermDim := 512)
    (sharedIntermDim := 1024)
    (numRoutedExps   := 256)
    (topK            := 8)
    (useFwhtRotation := true)
    (routedQuant     := routedFmt)
    (sharedQuant     := .hq4Tile)

def buildQwen4Layers : Nat → Nat → List LayerBlock
  | _, 0 => []
  | idx, rem + 1 =>
    { layerIdx    := idx
      hiddenDim   := 2048
      rmsEpsMicro := 1
      seqMix      := qwen4SeqMixForLayer idx
      chanMix     := qwen4ChanMixForLayer idx
      hasEngram   := (idx == 2) } :: buildQwen4Layers (idx + 1) rem

def qwen4Engram20B : EngramHookSpec := {
  anchorLayer := 2
  numRows     := 10000000
  embedDim    := 2048
  rowsPerPage := 3
  pageBytes   := 4096
}

def qwen4MtpHead : MtpHeadSpec := {
  mtpLayerIdx  := 40
  maxDraftTree := 6
  seqMix       := qwen4SeqMixForLayer 39
  chanMix      := qwen4ChanMixForLayer 39
}

/-- Complete declarative `Qwen4-35B-A3B + 20B Engram + blk.40 MTP` specification. -/
def qwen4_35b_a3b : ModelArchSpec := {
  name        := "qwen4-35b-a3b-engram20b-mtp"
  vocabSize   := 151936
  hiddenDim   := 2048
  maxContext  := 1048576
  embedQuant  := .hq4Tile
  lmHeadQuant := .hq4Tile
  layers      := buildQwen4Layers 0 40
  engram?     := some qwen4Engram20B
  mtp?        := some qwen4MtpHead
}

/-- Synthesize concrete per-layer weight tensor descriptors for `Qwen4-35B-A3B`
    so `planVaBanks` statically schedules the exact 32-bit CDSP `rpcmem` banks. -/
def qwen4WeightDescriptors : List WeightTensorDesc :=
  let layerTensors (l : LayerBlock) : List WeightTensorDesc :=
    let seqBytes :=
      match l.seqMix with
      | .gatedDeltaNet nv nqk hd _ fmt =>
        fmt.rawBytes (l.hiddenDim * (nv * hd * 2 + nqk * hd * 2))
      | .qwenSparseAttn nq nkv hd _ _ fmt =>
        fmt.rawBytes (l.hiddenDim * ((nq + 2 * nkv) * hd + l.hiddenDim))
      | .denseCausalAttn nq nkv hd fmt =>
        fmt.rawBytes (l.hiddenDim * ((nq + 2 * nkv) * hd + l.hiddenDim))
    let (routedBytes, sharedBytes) :=
      match l.chanMix with
      | .fusedMoeSwiGlu h ei si nExp _ _ rFmt sFmt =>
        (rFmt.rawBytes (nExp * 3 * h * ei), sFmt.rawBytes (3 * h * si))
      | .denseSwiGlu h i fmt =>
        (fmt.rawBytes (3 * h * i), 0)
    let base := [
      { name := s!"blk.{l.layerIdx}.seq_proj",    layerIdx := l.layerIdx, byteLen := seqBytes },
      { name := s!"blk.{l.layerIdx}.routed_exps", layerIdx := l.layerIdx, byteLen := routedBytes }
    ]
    if sharedBytes > 0 then
      base ++ [{ name := s!"blk.{l.layerIdx}.shared_exp", layerIdx := l.layerIdx, byteLen := sharedBytes }]
    else
      base
  let headAndEmbed : List WeightTensorDesc := [
    { name := "token_embd.weight", layerIdx := 0,  byteLen := QuantFormat.hq4Tile.rawBytes (151936 * 2048) },
    { name := "output.weight",     layerIdx := 40, byteLen := QuantFormat.hq4Tile.rawBytes (151936 * 2048) }
  ]
  headAndEmbed.head! :: (qwen4_35b_a3b.layers.flatMap layerTensors) ++ [headAndEmbed.getLast!]

end LeanInfer.Models
