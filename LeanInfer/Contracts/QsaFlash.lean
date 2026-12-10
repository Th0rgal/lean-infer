/-!
# VTCM block-4 top-512 causal QSA FlashAttention

One Qwen Sparse Attention step keeps four disjoint VTCM regions: packed Q plus the sigmoid
output gate, the new K/V tokens, an FP32 online-softmax scratch for the top-512 tokens, and
the BF16 attention output. Active KV is a list of block-4 indices. The MTP tree mask is
causal: position `j` is visible to query `i` only when `j ≤ i`.

This file imports neither `Lean` nor any proof, CPU, Hexagon, host, or `LeanSys` module.
-/

namespace LeanInfer.Contracts

/-- HVX vector width. Every VTCM base and length in this contract is a multiple of it. -/
def qsaHvxAlign : Nat := 128

/-- Byte interval `[base, base + len)`. -/
structure QsaRegion where
  base : Nat
  len : Nat
  deriving Repr, DecidableEq, Inhabited

namespace QsaRegion

def endOff (r : QsaRegion) : Nat :=
  r.base + r.len

/-- Half-open intervals do not overlap. -/
def disjoint (a b : QsaRegion) : Prop :=
  a.endOff ≤ b.base ∨ b.endOff ≤ a.base

/-- 128-byte aligned, non-empty, and ending at or before `limit`. `endOff` is exclusive, so a
    region that ends exactly on `limit` is inside the VTCM. -/
def fits (r : QsaRegion) (limit : Nat) : Prop :=
  0 < r.len ∧ r.base % qsaHvxAlign = 0 ∧ r.len % qsaHvxAlign = 0 ∧ r.endOff ≤ limit

end QsaRegion

instance instDecidableQsaDisjoint (a b : QsaRegion) :
    Decidable (QsaRegion.disjoint a b) := by
  unfold QsaRegion.disjoint QsaRegion.endOff
  infer_instance

instance instDecidableQsaFits (r : QsaRegion) (limit : Nat) :
    Decidable (QsaRegion.fits r limit) := by
  unfold QsaRegion.fits QsaRegion.endOff
  infer_instance

/-- Static VTCM map for one Qwen Sparse Attention layer (10 layers on Qwen4). -/
structure QsaVtcmConfig where
  /-- Whole on-chip VTCM (`8 * 1024 * 1024`). -/
  vtcmTotalBytes : Nat
  /-- Base of packed Q and the sigmoid output gate (`vtcm_q_and_gate`). -/
  qAndGateBase : Nat
  qAndGateBytes : Nat
  /-- Base of the new K and V tokens (`vtcm_kv_new`). -/
  kvNewBase : Nat
  kvNewBytes : Nat
  /-- Base of the FP32 online-softmax scratch (`vtcm_scratch`). -/
  scratchBase : Nat
  scratchBytes : Nat
  /-- Base of the BF16 attention output (`vtcm_attn_out`). -/
  attnOutBase : Nat
  attnOutBytes : Nat
  /-- QSA layers (`10` on Qwen4). -/
  numLayers : Nat
  numQHeads : Nat
  numKvHeads : Nat
  headDim : Nat
  /-- Leading RoPE width (`64` on Qwen4, `partial_rotary_factor = 0.25`). -/
  ropeDim : Nat
  /-- KV block width. Fixed at `4`. -/
  blockSize : Nat
  /-- Largest number of selected blocks (`128`, so `4 * 128 = 512` top tokens). -/
  maxActiveBlocks : Nat
  /-- Largest query tile (`1 ≤ maxBatchTokens ≤ 64`: `M = 1..8` MTP and a 64-token prefill tile). -/
  maxBatchTokens : Nat
  /-- Largest KV cache length this config will accept. -/
  maxKvSeqLen : Nat
  deriving Repr, DecidableEq, Inhabited

namespace QsaVtcmConfig

def qAndGate (cfg : QsaVtcmConfig) : QsaRegion :=
  { base := cfg.qAndGateBase, len := cfg.qAndGateBytes }

def kvNew (cfg : QsaVtcmConfig) : QsaRegion :=
  { base := cfg.kvNewBase, len := cfg.kvNewBytes }

def scratch (cfg : QsaVtcmConfig) : QsaRegion :=
  { base := cfg.scratchBase, len := cfg.scratchBytes }

def attnOut (cfg : QsaVtcmConfig) : QsaRegion :=
  { base := cfg.attnOutBase, len := cfg.attnOutBytes }

end QsaVtcmConfig

/-- BF16 element (`elemBytes = 2`). -/
def qsaElemBytes : Nat := 2

/-- BF16 bytes of packed Q and the sigmoid output gate, one of each per query head.
    `qAndGateMinBytes cfg := cfg.maxBatchTokens * cfg.numQHeads * cfg.headDim * 2 * 2`. -/
def qsaQAndGateMinBytes (cfg : QsaVtcmConfig) : Nat :=
  cfg.maxBatchTokens * cfg.numQHeads * cfg.headDim * 2 * 2

/-- BF16 bytes of the new K and V tokens, one of each per KV head.
    `kvNewMinBytes cfg := cfg.maxBatchTokens * cfg.numKvHeads * cfg.headDim * 2 * 2`. -/
def qsaKvNewMinBytes (cfg : QsaVtcmConfig) : Nat :=
  cfg.maxBatchTokens * cfg.numKvHeads * cfg.headDim * 2 * 2

/-- FP32 scores, FP32 online-softmax accumulators and `(m, l)` stats, plus one BF16 block-4 KV tile.
    `scratchMinBytes cfg := maxBatchTokens * blockSize * maxActiveBlocks * 4
      + maxBatchTokens * (headDim + 2) * 4
      + blockSize * numKvHeads * headDim * 2 * 2`. -/
def qsaScratchMinBytes (cfg : QsaVtcmConfig) : Nat :=
  cfg.maxBatchTokens * cfg.blockSize * cfg.maxActiveBlocks * 4 +
    cfg.maxBatchTokens * (cfg.headDim + 2) * 4 +
    cfg.blockSize * cfg.numKvHeads * cfg.headDim * 2 * 2

/-- BF16 bytes of the attention output, one vector per query head.
    `attnOutMinBytes cfg := cfg.maxBatchTokens * cfg.numQHeads * cfg.headDim * 2`. -/
def qsaAttnOutMinBytes (cfg : QsaVtcmConfig) : Nat :=
  cfg.maxBatchTokens * cfg.numQHeads * cfg.headDim * 2

/-- Pairwise distinct block indices. -/
def qsaBlocksDistinct : List Nat → Bool
  | [] => true
  | b :: bs => !bs.contains b && qsaBlocksDistinct bs

/-- A rectangular `Bool` mask of shape `rows × cols`. -/
def qsaMaskShape (mask : List (List Bool)) (rows cols : Nat) : Bool :=
  mask.length == rows && mask.all (fun row => row.length == cols)

/-- Column `j` of one row, read against query index `i`.
    A column past the row is not a future read: the shape check already refused it. -/
def qsaCellCausal (row : List Bool) (i j : Nat) : Bool :=
  match row[j]? with
  | none => true
  | some vis => (decide (j > i) → !vis) && (decide (i = j) → vis)

/-- One row is causal against its own index: column `j > i` is hidden, column `i` is visible. -/
def qsaRowCausal (row : List Bool) (i : Nat) : Bool :=
  (List.range row.length).all fun j => qsaCellCausal row i j

/-- Causal MTP tree mask: the diagonal is visible and no query sees a later key. -/
def qsaMaskCausal (mask : List (List Bool)) : Bool :=
  (List.range mask.length).all fun i =>
    match mask[i]? with
    | none => false
    | some row => qsaRowCausal row i

theorem qsaCellCausal_future (row : List Bool) (i j : Nat)
    (h : qsaCellCausal row i j = true) (hj : j < row.length) (hgt : j > i) :
    row[j] = false := by
  have hsome : row[j]? = some (row[j]) := List.getElem?_eq_getElem hj
  rw [qsaCellCausal, hsome] at h
  simp [hgt, decide_eq_true_eq, Bool.and_eq_true] at h
  exact h.1

theorem qsaRowCausal_future (row : List Bool) (i j : Nat)
    (h : qsaRowCausal row i = true) (hj : j < row.length) (hgt : j > i) :
    row[j] = false := by
  rw [qsaRowCausal, List.all_eq_true] at h
  have hcell : qsaCellCausal row i j = true := h j (List.mem_range.mpr hj)
  exact qsaCellCausal_future row i j hcell hj hgt

/-- `true` iff the four VTCM regions are pairwise disjoint, 128-byte aligned, non-empty, and
    inside `vtcmTotalBytes` (`endOff` exclusive, `vtcmTotalBytes = 8 MiB`), each region meets its
    byte floor, and the Qwen4 QSA geometry holds (`blockSize = 4`, top-512, GQA, even RoPE). -/
def QsaVtcmConfig.valid (cfg : QsaVtcmConfig) : Prop :=
  cfg.vtcmTotalBytes = 8 * 1024 * 1024 ∧
  QsaRegion.fits cfg.qAndGate cfg.vtcmTotalBytes ∧
  QsaRegion.fits cfg.kvNew cfg.vtcmTotalBytes ∧
  QsaRegion.fits cfg.scratch cfg.vtcmTotalBytes ∧
  QsaRegion.fits cfg.attnOut cfg.vtcmTotalBytes ∧
  QsaRegion.disjoint cfg.qAndGate cfg.kvNew ∧
  QsaRegion.disjoint cfg.qAndGate cfg.scratch ∧
  QsaRegion.disjoint cfg.qAndGate cfg.attnOut ∧
  QsaRegion.disjoint cfg.kvNew cfg.scratch ∧
  QsaRegion.disjoint cfg.kvNew cfg.attnOut ∧
  QsaRegion.disjoint cfg.scratch cfg.attnOut ∧
  cfg.qAndGateBytes ≥ qsaQAndGateMinBytes cfg ∧
  cfg.kvNewBytes ≥ qsaKvNewMinBytes cfg ∧
  cfg.scratchBytes ≥ qsaScratchMinBytes cfg ∧
  cfg.attnOutBytes ≥ qsaAttnOutMinBytes cfg ∧
  0 < cfg.numLayers ∧
  0 < cfg.numKvHeads ∧
  cfg.numKvHeads ≤ cfg.numQHeads ∧
  cfg.numQHeads % cfg.numKvHeads = 0 ∧
  0 < cfg.ropeDim ∧
  cfg.ropeDim ≤ cfg.headDim ∧
  cfg.ropeDim % 2 = 0 ∧
  cfg.blockSize = 4 ∧
  0 < cfg.maxActiveBlocks ∧
  cfg.blockSize * cfg.maxActiveBlocks ≤ 512 ∧
  1 ≤ cfg.maxBatchTokens ∧
  cfg.maxBatchTokens ≤ 64 ∧
  0 < cfg.maxKvSeqLen ∧
  cfg.maxKvSeqLen % cfg.blockSize = 0

instance instDecidableQsaValid : DecidablePred QsaVtcmConfig.valid := fun cfg => by
  unfold QsaVtcmConfig.valid
  infer_instance

/-- One validated QSA step of one layer. -/
structure QsaStepPlan where
  layerIdx : Nat
  batchTokens : Nat
  kvSeqLen : Nat
  activeBlocks : List Nat
  treeMask : List (List Bool)
  deriving Repr, DecidableEq, Inhabited

/-- Every selected block starts inside the cache extended by the new tokens. -/
def qsaBlocksInRange (blocks : List Nat) (blockSize kvSeqLen batchTokens : Nat) : Bool :=
  blocks.all fun b => b * blockSize < kvSeqLen + batchTokens

/-- Accept a step iff `cfg` is valid, the layer and lengths are in range, the extended cache
    `kvSeqLen + batchTokens` fits in `maxKvSeqLen`, at least one block is selected, the active
    blocks are pairwise distinct and start inside the extended cache, and `treeMask` is a causal
    `batchTokens × batchTokens` matrix. -/
def planQsaStep (cfg : QsaVtcmConfig) (layerIdx batchTokens kvSeqLen : Nat)
    (activeBlocks : List Nat) (treeMask : List (List Bool)) : Option QsaStepPlan :=
  if decide cfg.valid && decide (layerIdx < cfg.numLayers) &&
      decide (1 ≤ batchTokens) && decide (batchTokens ≤ cfg.maxBatchTokens) &&
      decide (kvSeqLen + batchTokens ≤ cfg.maxKvSeqLen) &&
      decide (1 ≤ activeBlocks.length) &&
      decide (activeBlocks.length ≤ cfg.maxActiveBlocks) &&
      qsaBlocksDistinct activeBlocks &&
      qsaBlocksInRange activeBlocks cfg.blockSize kvSeqLen batchTokens &&
      qsaMaskShape treeMask batchTokens batchTokens &&
      qsaMaskCausal treeMask then
    some {
      layerIdx := layerIdx
      batchTokens := batchTokens
      kvSeqLen := kvSeqLen
      activeBlocks := activeBlocks
      treeMask := treeMask
    }
  else
    none

end LeanInfer.Contracts
