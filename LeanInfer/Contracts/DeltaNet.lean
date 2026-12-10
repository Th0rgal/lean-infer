/-!
# VTCM-pinned 1 MB HMX chunked WY Gated DeltaNet

One recurrent state of `1024 * 1024` bytes stays pinned in an 8 MB VTCM, next to a disjoint
`conv1d` ring, a QKV/gate scratch, and an attention output. A chunk is a causal MTP tree:
token `i` reads the state of `treeParentIdx[i]`, and that parent is never a future token.

This file imports neither `Lean` nor any proof, CPU, Hexagon, host, or `LeanSys` module.
-/

namespace LeanInfer.Contracts

/-- HVX vector width. Every VTCM base and length in this contract is a multiple of it. -/
def deltaNetHvxAlign : Nat := 128

/-- Byte interval `[base, base + len)`. -/
structure DeltaNetRegion where
  base : Nat
  len : Nat
  deriving Repr, DecidableEq, Inhabited

namespace DeltaNetRegion

def endOff (r : DeltaNetRegion) : Nat :=
  r.base + r.len

/-- Half-open intervals do not overlap. -/
def disjoint (a b : DeltaNetRegion) : Prop :=
  a.endOff ≤ b.base ∨ b.endOff ≤ a.base

/-- 128-byte aligned, non-empty, and ending at or before `limit`. `endOff` is exclusive, so a
    region that ends exactly on `limit` is inside the VTCM. `< 2^31` is checked on the config, so
    a region that fits is a legal signed-`i32` GEP. -/
def fits (r : DeltaNetRegion) (limit : Nat) : Prop :=
  0 < r.len ∧ r.base % deltaNetHvxAlign = 0 ∧ r.len % deltaNetHvxAlign = 0 ∧ r.endOff ≤ limit

end DeltaNetRegion

instance instDecidableDeltaNetDisjoint (a b : DeltaNetRegion) :
    Decidable (DeltaNetRegion.disjoint a b) := by
  unfold DeltaNetRegion.disjoint DeltaNetRegion.endOff
  infer_instance

instance instDecidableDeltaNetFits (r : DeltaNetRegion) (limit : Nat) :
    Decidable (DeltaNetRegion.fits r limit) := by
  unfold DeltaNetRegion.fits DeltaNetRegion.endOff
  infer_instance

/-- Static VTCM map for one Gated DeltaNet layer (30 layers on Qwen4). -/
structure DeltaNetVtcmConfig where
  /-- Whole on-chip VTCM (`8 * 1024 * 1024`). -/
  vtcmTotalBytes : Nat
  /-- Base of the pinned recurrent state (`state_1mb`). -/
  stateBase : Nat
  /-- Bytes of the pinned recurrent state (`1024 * 1024`). -/
  stateBytes : Nat
  /-- Base of the `conv1d` ring (`conv_state`). -/
  convStateBase : Nat
  convStateBytes : Nat
  /-- Base of the packed Q, K, V, Z, and decay/gate scratch (`qkv_z_ab`). -/
  qkvScratchBase : Nat
  qkvScratchBytes : Nat
  /-- Base of the attention output (`attn_out`). -/
  attnOutBase : Nat
  attnOutBytes : Nat
  /-- Backbone Gated DeltaNet layers (`30` on Qwen4). -/
  numLayers : Nat
  numValHeads : Nat
  numQkHeads : Nat
  headDim : Nat
  /-- Largest chunk this config will accept (`1 ≤ maxChunkTokens ≤ 512`). -/
  maxChunkTokens : Nat
  /-- `conv1d` kernel width (`4` on Qwen4). -/
  convKernelSize : Nat
  deriving Repr, DecidableEq, Inhabited

namespace DeltaNetVtcmConfig

def state (cfg : DeltaNetVtcmConfig) : DeltaNetRegion :=
  { base := cfg.stateBase, len := cfg.stateBytes }

def convState (cfg : DeltaNetVtcmConfig) : DeltaNetRegion :=
  { base := cfg.convStateBase, len := cfg.convStateBytes }

def qkvScratch (cfg : DeltaNetVtcmConfig) : DeltaNetRegion :=
  { base := cfg.qkvScratchBase, len := cfg.qkvScratchBytes }

def attnOut (cfg : DeltaNetVtcmConfig) : DeltaNetRegion :=
  { base := cfg.attnOutBase, len := cfg.attnOutBytes }

end DeltaNetVtcmConfig

/-- BF16 element (`elemBytes = 2`). -/
def deltaNetElemBytes : Nat := 2

/-- BF16 bytes of the `conv1d` rings: one length-`(convKernelSize - 1)` history per Q, K, and V head. -/
def convStateMinBytes (cfg : DeltaNetVtcmConfig) : Nat :=
  (2 * cfg.numQkHeads + cfg.numValHeads) * cfg.headDim * (cfg.convKernelSize - 1) * deltaNetElemBytes

/-- BF16 bytes of one chunk of packed Q, K, V, Z, and the two per-value-head scalars (decay, beta). -/
def qkvScratchMinBytes (cfg : DeltaNetVtcmConfig) : Nat :=
  cfg.maxChunkTokens *
    ((2 * cfg.numQkHeads + 2 * cfg.numValHeads) * cfg.headDim + 2 * cfg.numValHeads) *
    deltaNetElemBytes

/-- BF16 bytes of one chunk of value-head attention output. -/
def attnOutMinBytes (cfg : DeltaNetVtcmConfig) : Nat :=
  cfg.maxChunkTokens * cfg.numValHeads * cfg.headDim * deltaNetElemBytes

/-- BF16 bytes of the per-value-head `headDim × headDim` recurrent state. -/
def stateMinBytes (cfg : DeltaNetVtcmConfig) : Nat :=
  cfg.numValHeads * cfg.headDim * cfg.headDim * deltaNetElemBytes

/-- `true` iff the four VTCM regions are pairwise disjoint, 128-byte aligned, non-empty, and
    inside `vtcmTotalBytes` (`endOff` exclusive, `vtcmTotalBytes < 2^31`), and each region is at
    least its BF16 footprint (`state`, `conv_state`, `qkv_z_ab`, `attn_out`). -/
def DeltaNetVtcmConfig.valid (cfg : DeltaNetVtcmConfig) : Prop :=
  cfg.vtcmTotalBytes = 8 * 1024 * 1024 ∧
  cfg.vtcmTotalBytes < 2 ^ 31 ∧
  cfg.stateBytes = 1024 * 1024 ∧
  DeltaNetRegion.fits cfg.state cfg.vtcmTotalBytes ∧
  DeltaNetRegion.fits cfg.convState cfg.vtcmTotalBytes ∧
  DeltaNetRegion.fits cfg.qkvScratch cfg.vtcmTotalBytes ∧
  DeltaNetRegion.fits cfg.attnOut cfg.vtcmTotalBytes ∧
  DeltaNetRegion.disjoint cfg.state cfg.convState ∧
  DeltaNetRegion.disjoint cfg.state cfg.qkvScratch ∧
  DeltaNetRegion.disjoint cfg.state cfg.attnOut ∧
  DeltaNetRegion.disjoint cfg.convState cfg.qkvScratch ∧
  DeltaNetRegion.disjoint cfg.convState cfg.attnOut ∧
  DeltaNetRegion.disjoint cfg.qkvScratch cfg.attnOut ∧
  0 < cfg.numLayers ∧
  0 < cfg.numValHeads ∧
  0 < cfg.numQkHeads ∧
  cfg.numQkHeads ≤ cfg.numValHeads ∧
  cfg.numValHeads % cfg.numQkHeads = 0 ∧
  0 < cfg.headDim ∧
  1 ≤ cfg.maxChunkTokens ∧
  cfg.maxChunkTokens ≤ 512 ∧
  cfg.convKernelSize = 4 ∧
  cfg.stateBytes ≥ stateMinBytes cfg ∧
  cfg.convStateBytes ≥ convStateMinBytes cfg ∧
  cfg.qkvScratchBytes ≥ qkvScratchMinBytes cfg ∧
  cfg.attnOutBytes ≥ attnOutMinBytes cfg

instance instDecidableDeltaNetValid : DecidablePred DeltaNetVtcmConfig.valid := fun cfg => by
  unfold DeltaNetVtcmConfig.valid
  infer_instance

/-- Causal parent of each token in a chunk.
    Sequential prefill is `[0, 0, 1, 2, …]` (token 0 has no earlier parent).
    MTP decode is a tree of depth `M = 1..8`: token `i` may branch from any `p ≤ i`. -/
structure MtpTreeParents where
  chunkTokens : Nat
  treeParentIdx : List Nat
  deriving Repr, DecidableEq, Inhabited

/-- Every parent index is at most its own position. -/
def MtpTreeParents.causal (p : MtpTreeParents) : Prop :=
  p.treeParentIdx.length = p.chunkTokens ∧
  ∀ i, i < p.treeParentIdx.length → p.treeParentIdx[i]! ≤ i

instance instDecidableMtpCausal (p : MtpTreeParents) : Decidable p.causal := by
  unfold MtpTreeParents.causal
  infer_instance

/-- One validated chunk of one layer. -/
structure DeltaNetChunkPlan where
  chunkTokens : Nat
  treeParentIdx : List Nat
  layerIdx : Nat
  deriving Repr, DecidableEq, Inhabited

/-- Accept a chunk iff `cfg` is valid, `layerIdx < numLayers`, `1 ≤ chunkTokens ≤ maxChunkTokens`,
    and every parent is causal. Sequential prefill and an `M = 1..8` MTP tree both go through here. -/
def mtpTreeOf (parents : List Nat) : MtpTreeParents :=
  { chunkTokens := parents.length, treeParentIdx := parents }

def planDeltaNetChunk (cfg : DeltaNetVtcmConfig) (layerIdx : Nat) (parents : List Nat) :
    Option DeltaNetChunkPlan :=
  if decide cfg.valid && decide (layerIdx < cfg.numLayers) &&
      decide (1 ≤ parents.length) && decide (parents.length ≤ cfg.maxChunkTokens) &&
      decide (mtpTreeOf parents).causal then
    some { chunkTokens := parents.length, treeParentIdx := parents, layerIdx := layerIdx }
  else
    none

end LeanInfer.Contracts
