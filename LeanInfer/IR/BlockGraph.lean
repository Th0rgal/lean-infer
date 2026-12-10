namespace LeanInfer.IR

/-- Hardware-native clean-slate weight and lookup representations.
    Uses 4-tile HMX super-tiles (`4 x 32x32 = 4096` weights = `64` groups of `64`):
    - Bit-planes per 4-tile super-tile: `1024 B` (`hq2Had`), `1536 B` (`hq3Had`),
      `2048 B` (`hq4Tile`), `4096 B` (`hq8Tile`).
    - Scales per 4-tile super-tile: `64 x 2 B = 128 B` (one exact 1024-bit HVX vector).
    - Total super-tile sizes: `1152 / 1664 / 2176 / 4224 B` — every single one is an
      exact multiple of 128 bytes with 0% alignment padding waste. -/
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

/-- Exact byte size of one 4-tile HMX super-tile (`4096` weights = `4` tiles of `32x32`)
    for tiled formats, or per-element bytes for unquantized formats. -/
def superTileBytes : QuantFormat → Nat
  | .hq2Had   => 1152  -- 1024 B bit-planes + 128 B FP16 group-64 scales (1152 % 128 = 0)
  | .hq3Had   => 1664  -- 1536 B bit-planes + 128 B FP16 group-64 scales (1664 % 128 = 0)
  | .hq4Tile  => 2176  -- 2048 B nibbles    + 128 B FP16 group-64 scales (2176 % 128 = 0)
  | .hq8Tile  => 4224  -- 4096 B int8 tiles + 128 B FP16 group-64 scales (4224 % 128 = 0)
  | .hqPage4K => 4096  -- 1 UFS 4.0 flash page container
  | .bf16     => 2
  | .f32      => 4

/-- Round `n` up to the next multiple of the `64 x 64` super-tile edge. -/
def padTo64 (n : Nat) : Nat := ((n + 63) / 64) * 64

/-- Exact 128-byte-aligned 2D packed byte count for a `[rows, cols]` matrix (`0` bytes iff
    `rows = 0` or `cols = 0`). Tiled formats zero-pad both dimensions to multiples of `64` and
    store one `64 x 64` super-tile (a true `2 x 2` block of `32 x 32` HMX tiles) per
    `(rowBlock, colBlock)` pair, so a `[8192, 260]` matrix occupies `128 x 5` super-tiles. -/
def tiledBytes (fmt : QuantFormat) (rows cols : Nat) : Nat :=
  if rows == 0 || cols == 0 then
    0
  else
    match fmt with
    | .hq2Had | .hq3Had | .hq4Tile | .hq8Tile =>
      (padTo64 rows / 64) * (padTo64 cols / 64) * fmt.superTileBytes
    | .hqPage4K =>
      let rowSlots := (cols + 127) / 128
      let pages := (rows * rowSlots + 59) / 60
      pages * 4096
    | .bf16 =>
      let raw := rows * cols * 2
      ((raw + 127) / 128) * 128
    | .f32 =>
      let raw := rows * cols * 4
      ((raw + 127) / 128) * 128

end QuantFormat

/-- Walsh-Hadamard outlier rotation mode applied prior to bit-plane quantization. -/
inductive FwhtMode where
  | none
  | fullVector
  | block128
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Micro-batch regime:
    - `decodeTree m`: `1 ≤ m ≤ 8` tokens (single-token decode or `blk.40` MTP draft-tree verification).
    - `prefillChunk b`: chunked prefill batch `1 ≤ b ≤ 64` (fits `64 x 4 x 2048 x 2 B = 1 MiB`
      4-stream Hyper-Connection residual inside on-chip VTCM). -/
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
  | .prefillChunk b => decide (1 ≤ b ∧ b ≤ 64)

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
      (numQHeads      : Nat)
      (numKvHeads     : Nat)
      (headDim        : Nat)
      (ropeDim        : Nat)
      (hasOutputGate  : Bool)
      (indexerHeads   : Nat)
      (indexerHeadDim : Nat)
      (blockTokens    : Nat)
      (maxActiveBlks  : Nat)
      (projQuant      : QuantFormat)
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
      (hasSharedGate   : Bool)
      (inFwht          : FwhtMode)
      (downFwht        : FwhtMode)
      (routedQuant     : QuantFormat)
      (sharedQuant     : QuantFormat)
  | denseSwiGlu
      (hiddenDim : Nat)
      (intermDim : Nat)
      (quant     : QuantFormat)
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Auxiliary external-memory n-gram lookup (`per_layer_token_embd.weight`, 20.48B Engram):
    16 independent prime-modulo hash heads x `~10M` rows of `embedDim = 128` vectors,
    packed into 4096-byte UFS 4.0 flash pages (`60` rows x `64 B` slot = `3840 B` + `240 B`
    FP16 group-64 scales + `16 B` header/CRC = `4096 B`, 64-byte slot alignment, zero page straddling). -/
structure EngramHookSpec where
  anchorLayer      : Nat
  numHashHeads     : Nat
  numRows          : Nat
  embedDim         : Nat
  rowPackedBytes   : Nat
  slotAlignBytes   : Nat
  rowsPerPage      : Nat
  scaleBytesPerRow : Nat := 4
  headerBytes      : Nat := 16
  pageBytes        : Nat := 4096
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Built-in Multi-Token Prediction (`blk.40` MTP) speculative verification head
    with `[RMSNorm_enorm(embed) || RMSNorm_hnorm(h_39)] -> eh_proj (2*d -> d)`. -/
structure MtpHeadSpec where
  mtpLayerIdx  : Nat
  maxDraftTree : Nat
  ehProjInDim  : Nat
  ehProjQuant  : QuantFormat
  seqMix       : SequenceMixOp
  chanMix      : ChannelMixOp
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Declarative single decoder layer in `BlockGraph`. -/
structure LayerBlock where
  layerIdx         : Nat
  hiddenDim        : Nat
  residualStreams  : Nat := 1
  hcLowRank        : Nat := 0
  offsetOneRmsNorm : Bool := false
  rmsEpsMicro      : Nat := 1
  seqMix           : SequenceMixOp
  chanMix          : ChannelMixOp
  hasEngram        : Bool := false
  deriving Repr, DecidableEq, Inhabited, BEq

/-- Complete declarative model plugin contract (`LeanInfer/Models/*.lean`). -/
structure ModelArchSpec where
  name             : String
  vocabSize        : Nat
  hiddenDim        : Nat
  residualStreams  : Nat := 1
  hcLowRank        : Nat := 0
  offsetOneRmsNorm : Bool := false
  maxContext       : Nat
  embedQuant       : QuantFormat
  lmHeadQuant      : QuantFormat
  layers           : List LayerBlock
  engram?          : Option EngramHookSpec := none
  mtp?             : Option MtpHeadSpec := none
  deriving Repr, DecidableEq, Inhabited, BEq

namespace ModelArchSpec

def numLayers (m : ModelArchSpec) : Nat :=
  m.layers.length

def isPowerOfTwo (n : Nat) : Bool :=
  decide (0 < n) && (n &&& (n - 1) == 0)

def isValid (m : ModelArchSpec) : Bool :=
  decide (0 < m.vocabSize) &&
  decide (0 < m.residualStreams) &&
  isPowerOfTwo m.hiddenDim &&
  decide (0 < m.layers.length) &&
  m.layers.all (fun l =>
    l.hiddenDim == m.hiddenDim &&
    l.residualStreams == m.residualStreams &&
    l.hcLowRank == m.hcLowRank)

end ModelArchSpec

end LeanInfer.IR
