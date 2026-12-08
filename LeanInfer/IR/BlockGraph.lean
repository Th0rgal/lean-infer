namespace LeanInfer.IR

/-- Hardware-native clean-slate weight and lookup representations.
    Deliberately free of legacy GGUF block constraints:
    - `hq2Had` / `hq3Had`: Walsh-Hadamard rotated, 128-byte bit-plane interleaved 32x32 HMX tiles
      unpacked in single-cycle HVX `vlut32` passes with FP16 group-64 scales.
    - `hq4Tile` / `hq8Tile`: Pre-swizzled 4-bit / 8-bit 32x32 HMX crouton tiles.
    - `hqPage4K`: 4096-byte UFS 4.0 flash-page-aligned n-gram records (zero sector straddling). -/
inductive QuantFormat where
  | hq2Had
  | hq3Had
  | hq4Tile
  | hq8Tile
  | hqPage4K
  | bf16
  | f32
  deriving Repr, DecidableEq, Inhabited, BEq

namespace QuantFormat

/-- Bits per weight numerator & denominator `(num, den)` for exact integer byte sizing. -/
def bitsRatio : QuantFormat → Nat × Nat
  | .hq2Had   => (9, 4)    -- 2.0 bpw bit-planes + FP16 scale per 64 weights (0.25 bpw) = 2.25 bpw
  | .hq3Had   => (13, 4)   -- 3.0 bpw bit-planes + FP16 scale per 64 weights (0.25 bpw) = 3.25 bpw
  | .hq4Tile  => (17, 4)   -- 4.0 bpw HMX tile   + FP16 scale per 64 weights (0.25 bpw) = 4.25 bpw
  | .hq8Tile  => (33, 4)   -- 8.0 bpw HMX tile   + FP16 scale per 64 weights (0.25 bpw) = 8.25 bpw
  | .hqPage4K => (17, 4)   -- Packed inside 4096-byte UFS page containers
  | .bf16     => (16, 1)
  | .f32      => (32, 1)

/-- Exact packed byte length (before outer tile/page alignment) for `numElems` elements. -/
def rawBytes (fmt : QuantFormat) (numElems : Nat) : Nat :=
  let (num, den) := fmt.bitsRatio
  let totalBits := numElems * num
  let roundedBits := (totalBits + den - 1) / den
  (roundedBits + 7) / 8

end QuantFormat

/-- Micro-batch regime:
    - `decodeTree m`: `1 ≤ m ≤ 8` tokens (single-token decode or `blk.40` MTP draft-tree verification,
      sharing one weight-bandwidth-bound MoE pass inside on-chip SRAM/VTCM).
    - `prefillChunk b`: chunked prefill batch `1 ≤ b ≤ 512`. -/
inductive MicroBatch where
  | decodeTree   : (numTokens : Nat) → MicroBatch
  | prefillChunk : (chunkTokens : Nat) → MicroBatch
  deriving Repr, DecidableEq, Inhabited, BEq

namespace MicroBatch

def tokens : MicroBatch → Nat
  | .decodeTree m   => m
  | .prefillChunk b => b

def isWellFormed : MicroBatch → Bool
  | .decodeTree m   => decide (1 ≤ m ∧ m ≤ 8)
  | .prefillChunk b => decide (1 ≤ b ∧ b ≤ 512)

end MicroBatch

/-- Attention / token-mixing operator kind inside a decoder block. -/
inductive SequenceMixOp where
  | gatedDeltaNet
      (numValHeads : Nat)
      (numQkHeads  : Nat)
      (headDim     : Nat)
      (convKernel  : Nat)
      (projQuant   : QuantFormat)
  | qwenSparseAttn
      (numQHeads     : Nat)
      (numKvHeads    : Nat)
      (headDim       : Nat)
      (blockTokens   : Nat)
      (maxActiveBlks : Nat)
      (projQuant     : QuantFormat)
  | denseCausalAttn
      (numQHeads  : Nat)
      (numKvHeads : Nat)
      (headDim    : Nat)
      (projQuant  : QuantFormat)
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Feed-forward / Mixture-of-Experts operator kind inside a decoder block. -/
inductive ChannelMixOp where
  | fusedMoeSwiGlu
      (hiddenDim       : Nat)
      (expertIntermDim : Nat)
      (sharedIntermDim : Nat)
      (numRoutedExps   : Nat)
      (topK            : Nat)
      (useFwhtRotation : Bool)
      (routedQuant     : QuantFormat)
      (sharedQuant     : QuantFormat)
  | denseSwiGlu
      (hiddenDim : Nat)
      (intermDim : Nat)
      (quant     : QuantFormat)
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Auxiliary external-memory n-gram lookup (e.g., 20B Engram table anchored at layer 2). -/
structure EngramHookSpec where
  anchorLayer : Nat
  numRows     : Nat
  embedDim    : Nat
  rowsPerPage : Nat
  pageBytes   : Nat := 4096
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Built-in Multi-Token Prediction (`blk.40` MTP) speculative verification head. -/
structure MtpHeadSpec where
  mtpLayerIdx  : Nat
  maxDraftTree : Nat
  seqMix       : SequenceMixOp
  chanMix      : ChannelMixOp
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Declarative single decoder layer in `BlockGraph`. -/
structure LayerBlock where
  layerIdx    : Nat
  hiddenDim   : Nat
  rmsEpsMicro : Nat
  seqMix      : SequenceMixOp
  chanMix     : ChannelMixOp
  hasEngram   : Bool := false
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Complete declarative model plugin contract (`LeanInfer/Models/*.lean`).
    Adding a new LLM architecture requires only defining a `ModelArchSpec` value—zero C edits. -/
structure ModelArchSpec where
  name         : String
  vocabSize    : Nat
  hiddenDim    : Nat
  maxContext   : Nat
  embedQuant   : QuantFormat
  lmHeadQuant  : QuantFormat
  layers       : List LayerBlock
  engram?      : Option EngramHookSpec := none
  mtp?         : Option MtpHeadSpec := none
  deriving Repr, DecidableEq, Inhabited, BEq

namespace ModelArchSpec

def numLayers (m : ModelArchSpec) : Nat :=
  m.layers.length

def isPowerOfTwo (n : Nat) : Bool :=
  decide (0 < n) && (n &&& (n - 1) == 0)

/-- Structural sanity check for a declarative model specification. -/
def isValid (m : ModelArchSpec) : Bool :=
  decide (0 < m.vocabSize) &&
  isPowerOfTwo m.hiddenDim &&
  decide (0 < m.layers.length) &&
  m.layers.all (fun l => l.hiddenDim == m.hiddenDim)

end ModelArchSpec

end LeanInfer.IR
